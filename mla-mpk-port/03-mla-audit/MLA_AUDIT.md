# Audit of Mirage's existing MLA implementation

Repository: `mirage`, branch `mpk`, HEAD `5c28cc6`.
Reference implementation audited: DeepSeek-V3 MLA on SM100 (B200).
Target model: DeepSeek-Coder-V2-Lite-Instruct.

Scope, per the task: cache layout, paging scheme, q_nope/q_rope handling,
latent-space attention computation, reductions, output handling, weight
absorption/decompression handling, architecture-specific SM100 assumptions.
Each is mapped to Coder-V2-Lite below, then rolled up into the reuse / adapt /
new table in the last section. Every claim cites `file:line`.

## Why the two models line up as closely as they do

MLA kernels operate on the *absorbed* form. After K folds into Q and V folds
into `o_proj`, attention only ever sees two numbers:

```
D_K = kv_lora_rank + qk_rope_head_dim = 512 + 64 = 576
D_V = kv_lora_rank                    = 512
```

Both are identical between the two models.

| | DeepSeek-V3 | Coder-V2-Lite | Same? |
|---|---|---|---|
| `kv_lora_rank` | 512 | 512 | yes |
| `qk_rope_head_dim` | 64 | 64 | yes |
| `qk_nope_head_dim` | 128 | 128 | yes |
| `v_head_dim` | 128 | 128 | yes |
| absorbed `D_K` / `D_V` | 576 / 512 | 576 / 512 | yes |
| `num_attention_heads` | 128 | 16 | no |
| `hidden_size` | 7168 | 2048 | no |
| `q_lora_rank` | 1536 | `None` | no |
| `mscale_all_dim` | 1.0 | 0.707 | no |
| checkpoint dtype | FP8 block-scaled | BF16 | no |

V3 values: `demo/deepseek_v3/models/convert.py:30-40`,
`python/mirage/mpk/models/deepseek_v3/builder.py:25-43`. Coder-V2-Lite values:
`config.json`, mirrored in the Task 1 harness.

## 1. Cache layout

One combined BF16 tensor per layer:

```python
# demo/deepseek_v3/demo.py:298-303
ckv_kpe_cache = torch.zeros(
    (num_layers, args.max_num_pages, args.page_size, ckv_kpe_dim),  # 576
    dtype=torch.bfloat16, device="cuda")
```

`ckv_kpe_dim = kv_lora_rank + qk_rope_head_dim` is read from config, not
hardcoded. Each row is `[c_latent(512) | k_pe(64)]`, written by the gather
kernel at offsets 0 and 512 (`mla_kv_cache_gather_sm100.cuh:88-105`).

**Reuse.** Row width and layout are model-independent.

## 2. Paging scheme

Four meta buffers (`demo.py:284-294`): `qo_indptr_buffer`,
`paged_kv_indptr_buffer`, `paged_kv_indices_buffer`,
`paged_kv_last_page_len_buffer`. Page size arrives as a compile-time macro,
`-DMPK_PAGE_SIZE={mpk.page_size}` (`persistent_kernel.py:260`).

Paging is resolved once, entirely inside the gather kernel, which walks the
page table and writes a dense `[seq_len, 576]` buffer
(`mla_kv_cache_gather_sm100.cuh:112-150`). Nothing downstream of gather ever
sees a page. The kernel is templated `<D_K, D_V, PAGE_SIZE, ...>`
(`:36-40`), all three values read from config.

**Reuse.** Task 1 already exercised `PAGE_SIZE=128` at a non-aligned length
(1000), so this is validated behavior, not just an untested code path.

## 3. q_nope / q_rope handling

After absorption, Q is one fused row per head, `[H, 576]`:

```python
# builder.py:270-274
self.q_nope_pe = self.mpk.new_tensor(
    dims=(mbt, self.num_local_q_heads * self.qk_head_dim), ...)  # H*576
```

The split is positional only. QK is a single 576-wide dot done as nine 64-wide
chunks (`mla_mtp_decode_sm100.cuh:44`); the rope lane is just the ninth chunk.
The chunked-prefill kernel wants `q_nope`/`q_pe` as two separate tensors
instead (`persistent_kernel.py:1402-1412`).

**RoPE itself is not applied anywhere in the MPK MLA path.** The builder
precomputes `rope_cos`/`rope_sin` (`builder.py:208-230`, called at `:2151`)
and attaches them, but nothing reads them: no MLA task name is a rotary task
(`graph.cc:740-839`), no MLA kernel signature takes cos/sin, and the sequence
q_a_proj -> q_a_layernorm -> q_b_proj -> kv_a_proj -> gather -> decode has no
rotation step between the projections and the gather. The precomputed tables
also use half-split rotation (`cat([cos,cos])`), where DeepSeek rotates
interleaved pairs, and use plain `theta=10000` with no YaRN correction, though
both models set `rope_scaling.type = "yarn"`.

**New.** This is the largest single gap. Cheapest correct fix: fold both the
interleave permutation and the YaRN frequency ramp into the precomputed
tables at load time, so the on-device kernel still only does half-split
rotation, and add one rotation task into the graph.

## 4. Latent-space attention computation

Two live kernel families exist for single-GPU decode:

- `mla_mtp_decode_sm100_task_impl` (`mla_mtp_decode_sm100.cuh:79`), reached by
  both `register_mla_mtp_decode_sm100_task` and, surprisingly,
  `register_mla_decode_sm100_task` (`task_register.cc:3896`). Constants:
  `NUM_HEADS=128, D_K=576, D_V=512` (`:38-57`), with head count passed as a
  defaulted parameter, `local_num_heads = mla_mtp::NUM_HEADS` (`:91`). Counting
  the arguments the registration actually emits (`task_register.cc:4157-4183`,
  twelve) shows that default is never overridden, so **this kernel always runs
  at 128 heads in MPK**, regardless of the model. Its Q TMA descriptor
  (`tma.cuh:1370-1392`) also assumes a `[B*Q_LEN*H, 576]` tensor shape, while
  the builder allocates Q flat as `[mbt, H*576]` with an unpartitioned
  `(-1,-1,-1)` map (`persistent_kernel.py:1481`) that keeps the full shape
  (`input_loader.cc:80-102`), so the descriptor's own dim recovery does not
  match what it is given.

- `mla_mtp_tp8_main` (`mla_mtp_decode_tp8_sm100.cuh:26-34`), with
  `NUM_HEADS=16, D_K=576, D_V=512` already hardcoded, and no NVSHMEM or rank
  logic anywhere in the file despite the "TP8" name. Its Q TMA descriptor
  (`tma.cuh:1302-1311`) correctly recovers the flat `[mbt, H*576]` shape. This
  kernel's head count is already exactly Coder-V2-Lite's.

**Adapt, using the TP8 kernel as the base rather than the nominal TP=1 path.**
The tensor-core math, tile sizes, and TMA/tcgen05 machinery need no shape
change at all; only the softmax scale constant does:

```cpp
// task_register.cc:3913, 4019, 4171, 4927, 5014, 5107 (identical expression)
float const _mscale = 0.1f * 1.0f * logf(40.0f) + 1.0f;   // 1.0f = mscale_all_dim
float const _sm = (1.0f / sqrtf(192.0f)) * _mscale * _mscale;
```

Substituting `mscale_all_dim = 0.707` gives `_sm = 0.1147213868`, which matches
HuggingFace's `softmax_scale` for Coder-V2-Lite exactly (V3's value is
0.1352337789). Six call sites carry this literal; a seventh
(`task_register.cc:4102`, prefill TP8) omits mscale entirely and should be
brought in line while this is touched.

## 5. Reductions

Split-KV, one 128-token KV tile per split
(`num_splits = ceil(kv_len/128)`, `persistent_kernel.py:1476`). Each decode
task writes a partial output plus a log-sum-exp; a separate merge task
combines them with online-softmax rescaling, because softmax is normalized
over the whole KV range and a single split cannot know the global denominator
on its own.

Two merge implementations exist. The TP=1 merge
(`mla_mtp_decode_sm100.cuh:678`) stages every split's LSE in static SMEM,
`__shared__ float la_smem[MAX_SK * 128]` with `MAX_SK=32` (`:57, 710`), which
caps `max_seq_length` at `32*128=4096` and costs 16 KB of static SMEM (the
dynamic SMEM budget was cut specifically to accommodate this,
`runtime_header.h:52-55`). The TP8 merge (`mla_mtp_decode_tp8_sm100.cuh:712`)
instead streams a single running max/sum pass with no SMEM staging and no
split ceiling.

**Reuse the TP8 merge.** Same reasoning as section 4: it is already built for
16 heads and it removes the 4096-token ceiling for free.

## 6. Output handling

The merge writes `[B*Q_LEN, heads, D_V]`
(`mla_mtp_decode_sm100.cuh:724, 744`), matching `attn_out` allocated as
`[mbt, H*512]` (`builder.py:379-383`). That tensor feeds `o_proj` directly,
because V un-absorption is fused into the `o_proj` weight offline
(`builder.py:776-778`; fusion itself in `demo.py:578-600`). For
Coder-V2-Lite the fused weight is `[2048, 16*512] = [2048, 8192]`.

**Reuse** the output shape and the fused-o_proj design; the fusion procedure
itself is covered under weight absorption below.

## 7. Weight absorption / decompression handling

Two independent, offline foldings:

**K into Q** (`demo/deepseek_v3/models/convert.py:150-233`):

```python
q_absorbed_nope = torch.bmm(k_nope.transpose(1, 2), q_nope)   # [H, 512, q_lora_rank]
q_absorbed = torch.cat([q_absorbed_nope, q_rope], dim=1)      # [H, 576, q_lora_rank]
```

K sits inside `Q @ K^T`, so it can fold into the Q projection; the rope rows
pass through untouched, which is what lets the 576-wide dot product work at
all. Neither this math nor the batched matmul depends on head count or hidden
size.

**V into o_proj** (`demo.py:578-600`): V sits *after* softmax, so it cannot
fold into Q. `(softmax @ Wv) @ Wo` is reassociated as `softmax @ (Wv @ Wo)`
and baked into the `o_proj` weight at load time.

**The absorption math itself: reuse**, parameterized correctly for either
model. **The builder wiring: adapt.** It assumes `q_lora_rank` exists
(`q_a_proj -> q_a_layernorm -> q_b_proj`, `builder.py:568-598`).
Coder-V2-Lite has `q_lora_rank = None` and a single `q_proj` of
`[H*192, hidden_size]`; substituting `q_lora_rank -> hidden_size` in the
absorption call is mathematically correct, but the builder graph currently
emits the multi-step Q path unconditionally.

One thing that does *not* need porting: `_fp8_linear` already falls back to a
plain BF16 linear when `weight_scale is None` (`builder.py:118-131`), and the
absorption code already branches on `is_fp8(...)` (`demo.py:477-484`). A BF16
checkpoint flows through the existing linear path unchanged.

## 8. Architecture-specific SM100 assumptions

All Blackwell-dependent, none model-dependent:

- **tcgen05 tensor memory and MMA.** `tcgen05.alloc.cta_group::1` of `D_V=512`
  columns, `tcgen05.mma.cta_group::1.kind::f16`, and
  `tcgen05.ld/st.sync.aligned.32x32b.x16.b32` read-back
  (`mla_mtp_decode_sm100.cuh:147-199`). The MMA's M of 128 is a consequence of
  this addressing, not a tunable.
- **TMA.** 3D `cp.async.bulk.tensor` with 128-byte swizzle, descriptors built
  host-side via `cuTensorMapEncodeTiled` (`tma.cuh:1440-1463`). `BK=64` exists
  because 64 bf16 elements is exactly the 128-byte swizzle width.
- **Warp specialization** across mbarrier phases, one warp producing TMA
  loads and one consuming into MMA.
- **SMEM budget.** ~160 KB dynamic against a ~201 KB cap on SM90+
  (`runtime_header.h:52-55`).
- **Task ID range.** MLA task types sit above `TASK_SM100_TMA_END_TASK`, so
  they need an explicit list at the TMA-descriptor-creation call site
  (`runtime.cc:1174-1180`) instead of falling into the generic range check.

**Reuse unchanged.** This also means the port has no path on SM90/SM80; it is
B200-only by construction, same as the V3 implementation it is built from.

---

# Reuse / adapt / new table

| Component | Verdict | Basis |
|---|---|---|
| Cache layout (`[layers, pages, page_size, 576]`) | **Reuse** | Row layout and width are model-independent; `ckv_kpe_dim` already read from config. |
| Paging scheme (indptr/indices buffers, page-table walk) | **Reuse** | Gather kernel is templated on `<D_K, D_V, PAGE_SIZE>`; paging never reaches the attention kernel. |
| q_nope / q_rope handling (post-absorption 576-wide Q) | **Reuse** | Positional split, 9x64 dot product; unaffected by head count or hidden size. |
| RoPE application | **New** | Not implemented anywhere in the MPK MLA path: tables precomputed but unused, no rotary task registered, no kernel takes cos/sin. Also needs interleaved-pair rotation and YaRN scaling, not the half-split/no-YaRN form currently precomputed. |
| Latent-space attention computation | **Adapt** | Use the TP8 kernel (`mla_mtp_decode_tp8_sm100.cuh`) as the base: already `NUM_HEADS=16`, correct Q descriptor recovery, no NVSHMEM dependency. Only the softmax-scale constant (`mscale_all_dim` 1.0 -> 0.707, six call sites) needs to change. |
| Reductions (split-KV merge) | **Reuse** | TP8 merge streams online-softmax with no SMEM staging and no context-length ceiling, unlike the TP=1 merge's 4096-token cap. |
| Output handling (merge output -> o_proj input) | **Reuse** | Shape `[B*Q_LEN, heads, D_V]` and fused-o_proj design are model-independent. |
| Weight absorption: K into Q | **Reuse** | `absorb_kv_into_q` math is parameterized; only needs `q_lora_rank -> hidden_size`. |
| Weight absorption: V into o_proj | **Reuse** | Post-softmax reassociation, head-count and hidden-size independent. |
| Builder Q projection path | **Adapt** | Assumes `q_a_proj -> q_a_layernorm -> q_b_proj` (`q_lora_rank`); Coder-V2-Lite needs a single absorbed `q_proj`. |
| FP8 / BF16 linear path | **Reuse** | `_fp8_linear` already falls back to BF16 automatically when no weight scale is present. |
| SM100-specific machinery (tcgen05, TMA, warp specialization, SMEM budget) | **Reuse** | Entirely architecture-dependent, not model-dependent. |
| Coder-V2-Lite model builder | **New** | 27 layers, `first_k_dense_replace=1`, 64 routed + 2 shared experts, `q_lora_rank=None`; no existing builder covers this shape. |
| Weight converter | **New** | BF16 checkpoint (no FP8 dequant stage), no `q_a_proj` split, different expert/shard layout. |

**Summary: no new CUDA kernel is required.** Every tensor-core kernel involved
(gather, decode, reduce) already exists in a form whose shapes match
Coder-V2-Lite exactly once the TP8 variant is used as the base. The three
"new" items are a rotation stage, a model builder, and a weight converter,
none of which touch the kernel layer.
