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

One detail here is easy to get wrong. `k_pe_out` is allocated
`[mbt, 128]`, padded up from the real 64, because the SM100 linear kernel tiles
output in 128 rows (`builder.py:301-307`, and the padding is applied in both the
FP8 and the BF16 weight branches, `:637-666`). Both gather registrations
hardcode a matching stride, `constexpr int k_pe_row_stride = 128`
(`task_register.cc:4602` for gather, `:4658` for the split variant), overriding
the template default of `D_K - D_V = 64`. Allocating `k_pe_out` as `[mbt, 64]`
because `qk_rope_head_dim` is 64 would look natural and would silently read the
wrong rows for every token after the first.

**Reuse**, provided the 128 padding and the two `k_pe_row_stride` constants stay
in agreement. Task 1 already exercised `PAGE_SIZE=128` at a non-aligned length
(1000), so the paging itself is validated behavior.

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

- `mla_mtp_decode_sm100_task_impl` (`mla_mtp_decode_sm100.cuh:79`). This is
  reached by `register_mla_mtp_decode_sm100_task`, and also by
  `register_mla_decode_sm100_task` (`task_register.cc:3896`), even though that
  second function's name suggests it has its own implementation. Constants:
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
  `NUM_HEADS=16, D_K=576, D_V=512` hardcoded from the start, and no NVSHMEM or
  rank logic anywhere in the file despite the "TP8" name. Its Q TMA descriptor
  (`tma.cuh:1302-1311`) correctly recovers the flat `[mbt, H*576]` shape. This
  kernel's head count matches Coder-V2-Lite's exactly, with no change needed.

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
0.1352337789). Six sites carry this literal, one per registration:
`register_mla_decode_sm100_task:3913`, `register_mla_prefill_sm100_task:4019`,
`register_mla_mtp_decode_sm100_task:4171`, and the tp2/tp4/tp8 decodes at
`:4927`, `:5014`, `:5107`. Only the sites for paths actually registered need to
change, so on the TP8 route the required set is two: `:5107` for decode and
`:4019` if prefill is used. A seventh site,
`register_mla_prefill_tp8_sm100_task:4102`, uses bare `1.0f / sqrtf(192.0f)`
with no mscale at all and matches neither model.

**One defect comes with the TP8 route.** TP8 pads `Q_LEN` up to even
(`persistent_kernel.py:1643`, `q_len = (q_len_real + 1) & ~1`). The decode
kernel masks the padding query correctly, `effective_len = 0` when
`actual_q_tid >= Q_LEN_real` (`mla_mtp_decode_tp8_sm100.cuh:346-356`), so it
contributes nothing. The merge does not: its signature carries no `Q_LEN_real`
(`:712-721`), the registration passes it only the padded value
(`task_register.cc:5150`), and it both bounds-checks and strides on that padded
value:

```cpp
// mla_mtp_decode_tp8_sm100.cuh:744, 770
if (actual_q >= Q_LEN || q_in_group >= qpg || d >= D_V) return;
int o_base = (bi * Q_LEN + actual_q) * NUM_HEADS * D_V + h * D_V;
```

`attn_out` is allocated `(mbt, num_local_q_heads * v_head_dim)` with no padding
and no world_size branch (`builder.py:379-383`). So at `mbt = 1`, the case that
matters for decode, `Q_LEN` is 2 and the merge writes query row 1 at byte offset
`8192 * 2` into an 8192-element buffer. The values written are zeros, but they
land past the end of the tensor. Any odd `mbt` hits this; even `mbt` happens to
fit. TP2 and TP4 do not pad and are unaffected.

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

**Reuse the TP8 merge**, with the padded-query fix from section 4 applied to it.
It is built for 16 heads from the start, and it removes the 4096-token ceiling for free.
The fix is small: either give the merge `Q_LEN_real` and use it for the bound
and the stride, or allocate `attn_out` with padded rows.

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

`_fp8_linear` already falls back to a plain BF16 linear when
`weight_scale is None` (`builder.py:118-131`), and the absorption code already
branches on `is_fp8(...)` (`demo.py:477-484`), so a BF16 checkpoint does reach
the existing linear path without new code. But it does not flow through
*unchanged*, because the grid clamp lives only in the FP8 branch:

```python
# builder.py:135-141, FP8 branch only
output_size = weight.dim(0)
max_grid = output_size // 128          # BLOCK_N / MMA_M
...
grid_dim = (min(max_grid, max(grid_dim[0], target_grid_x)), grid_dim[1], grid_dim[2])
```

The BF16 branch passes the caller's `grid_dim` straight through, and the caller
computes it with `grid_for_rmsnorm_linear_layer` (`models/utils.py:3-15`), which
only knows about divisibility by 96 or 64. Per-task output slices for
Coder-V2-Lite on the BF16 path come out as:

```
q_proj absorbed   out=9216  grid=96  ->  96 rows/task
kv_a_latent       out= 512  grid=64  ->   8 rows/task
o_proj_fused      out=2048  grid=64  ->  32 rows/task
kv_a_rope         out= 128  grid=1   -> 128 rows/task   (explicit grid, fine)
```

against `MMA_M = 128` in `register_linear_sm100_task:2016`. V3 never sees this
because the FP8 clamp lands every one of its MLA linears on exactly 128. Qwen3
does run BF16 linears at 64 rows per task, so slices below 128 evidently work to
some degree, but 8 is well outside anything currently exercised. The safe move
is to mirror the FP8 clamp in the BF16 branch, or pass explicit grids, rather
than assume it holds.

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

## 9. Operations in the layer that the component list does not name

Enumerating every call in `_build_mla_attention_layer` (`builder.py:563-792`)
turns up three more things that have to be accounted for.

**RMSNorm**, twice per layer: `q_a_layernorm` on the Q latent and
`kv_a_layernorm` on `c_latent` (`builder.py:579-583`, `:682-686`). The second is
specifically part of MLA. On B200 `rmsnorm_layer` dispatches to
`rmsnorm_hopper` (`persistent_kernel.py:667`), whose constraints are
`HIDDEN_DIM % NUM_THREADS == 0` with `NUM_THREADS = 256`, and
`HIDDEN_DIM % TILE_SIZE == 0`. Both Coder-V2-Lite sizes clear them: 2048 gives
`CHUNK_SIZE = 8`, `TILE_SIZE = 2048`; 512 gives `CHUNK_SIZE = 2`,
`TILE_SIZE = 512`. **Reuse.** `q_a_layernorm` disappears entirely, since
`q_lora_rank = None` means there is no Q latent to normalize.

**The prefill path**, `mla_kv_gather_split_layer` plus `mla_prefill_layer`
(`builder.py:705-731`), gated on `_use_prefill = mbt >= 32` (`:245`). Worth
checking because `mla_prefill_sm100.cuh` has no `NUM_HEADS` constant at all: its
constants are `PF_D_CKV=512, PF_D_KPE=64, PF_D_QK=576, PF_D_V=512, PF_BM=64,
PF_BN=64`, and head count arrives as `params[0]` plus a grid axis
(`register_mla_prefill_sm100_task:4005`, grid `(num_local_q_heads,
num_q_blocks, B)`). **Reuse**, head-count agnostic as written. It is also optional
for a first correct result: below `mbt = 32` prefill is never registered and
prompt tokens go through the decode path one at a time, which is slow but
correct.

**Partial-buffer sizing** (`builder.py:344-362`) branches on
`world_size > 1`, and only that branch accounts for the TP8 `Q_LEN` padding
(`_q_for_groups = mbt + (mbt % 2) if world_size == 8`). Driving TP8 kernels at
`world_size = 1` takes the other branch, which sizes from `_hpb = 128 // mbt`.
At `mbt = 1` both branches happen to produce 32 blocks, and at larger `mbt` the
single-GPU branch over-allocates rather than under-allocates, so this is not a
correctness hazard as it stands. **Adapt** so the sizing is deliberate rather
than coincidental.

---

# Reuse / adapt / new table

Verdicts assume the TP8 kernel pair as the decode base (section 4). "Required"
marks what must be done to get correct decode output; the rest is either already
correct or only needed for prefill throughput.

| # | Operation | Verdict | What it takes |
|---|---|---|---|
| 1 | Paged cache layout `[layers, pages, page_size, 576]` | **Reuse** | Nothing. `ckv_kpe_dim` already read from config. |
| 2 | Paging metadata and page-table walk | **Reuse** | Nothing. Gather is templated on `<D_K, D_V, PAGE_SIZE>`. |
| 3 | `k_pe` 128-padding and `k_pe_row_stride` | **Reuse** | Nothing, but load-bearing: keep `k_pe_out` at `[mbt, 128]` and both `k_pe_row_stride = 128` constants (`task_register.cc:4602, 4658`) in agreement. Allocating `[mbt, 64]` silently corrupts every token after the first. |
| 4 | KV gather kernel | **Reuse** | Nothing. |
| 5 | Split gather (prefill) | **Reuse** | Nothing. |
| 6 | q_nope / q_rope handling (fused 576-wide Q) | **Reuse** | Nothing. Positional split, unaffected by head count. |
| 7 | RoPE application | **New**, required | Not present anywhere in the MPK MLA path. Needs interleaved-pair rotation and YaRN scaling, plus one rotation task inserted between `kv_a_layernorm` and gather. |
| 8 | Decode kernel body | **Reuse** | Nothing. `mla_mtp_decode_tp8_sm100.cuh` is `NUM_HEADS=16, D_K=576, D_V=512` from the start, with no multi-GPU coupling (no nvshmem, rank or world_size reference in the file). |
| 9 | Q/KV TMA descriptors for TP8 | **Reuse** | Nothing. `tma.cuh:1302-1311` recovers the flat `[mbt, H*576]` shape correctly, with `num_heads = 16`. |
| 10 | Softmax scale constant | **Adapt**, required | `mscale_all_dim` 1.0 to 0.707, giving `_sm = 0.1147213868`. Two sites required on this route (`task_register.cc:5107` decode, `:4019` prefill); six carry the literal in total. `:4102` separately omits mscale and matches neither model. |
| 11 | Split-KV merge | **Adapt**, required | Body is reusable and removes the TP=1 merge's 4096-token ceiling, but the padded-query write must be fixed first: give `mla_mtp_tp8_reduce` `Q_LEN_real` for its bound and stride, or allocate `attn_out` with padded rows. At odd `mbt` it currently writes past the end of `attn_out`. |
| 12 | Output handling (merge output into o_proj) | **Reuse** | Nothing, once row 11 is fixed. Shape `[B*Q_LEN, heads, D_V]` matches `attn_out` by construction. |
| 13 | RMSNorm (`kv_a_layernorm`) | **Reuse** | Nothing. `rmsnorm_hopper` constraints hold at 512 and 2048. `q_a_layernorm` disappears with `q_lora_rank = None`. |
| 14 | Weight absorption: K into Q | **Reuse** | Call with `q_lora_rank -> hidden_size`; the bmm is unchanged. |
| 15 | Weight absorption: V into o_proj | **Reuse** | Same math, BF16 inputs, fused weight `[2048, 8192]`. |
| 16 | Builder Q projection path | **Adapt**, required | Drop `q_a_proj` and `q_a_layernorm`; single absorbed `q_proj` at `[H*576, 2048]`. |
| 17 | BF16 linear dispatch | **Reuse** | Nothing. `_fp8_linear` falls back to a plain BF16 linear when `weight_scale is None`. |
| 18 | Linear grid sizing on the BF16 path | **Adapt**, required | The 128-row clamp exists only in the FP8 branch (`builder.py:135-141`). Unclamped, `grid_for_rmsnorm_linear_layer` gives 8 rows per task for `kv_a_latent` and 32 for `o_proj_fused`, against `MMA_M = 128`. Mirror the clamp or pass explicit grids. |
| 19 | Partial-buffer sizing | **Adapt** | `builder.py:344-362` only handles TP8's `Q_LEN` padding in the `world_size > 1` branch. Not a correctness hazard at `world_size = 1` (the other branch over-allocates), but should be made deliberate. |
| 20 | Prefill path (`mla_prefill_sm100`) | **Reuse** | Nothing. No `NUM_HEADS` constant; head count is `params[0]` plus a grid axis. Optional for a first correct result, since below `mbt = 32` prompt tokens run through decode. |
| 21 | SM100 machinery (tcgen05, TMA, warp specialization, SMEM budget) | **Reuse** | Nothing. Architecture-dependent, not model-dependent. |
| 22 | Coder-V2-Lite model builder | **New**, required | 27 layers, `first_k_dense_replace=1`, 64 routed + 2 shared experts, `hidden_size=2048`, `num_heads=16`, `q_lora_rank=None`, and dispatch to the TP8 kernel pair at `world_size=1`. |
| 23 | Weight converter | **New**, required | BF16 checkpoint (no FP8 dequant stage), no `q_a_proj` split, different expert and shard layout. |

Totals: 14 reuse, 6 adapt, 3 new. Of these, 8 are required for correct decode
output: rows 7, 10, 11, 16, 18, 19 (advisory), 22, 23.

**No new CUDA kernel is required.** Every tensor-core kernel in the path
(gather, decode, merge, prefill) already exists at shapes that match
Coder-V2-Lite once the TP8 variant is the decode base. The three new items are a
rotation stage, a model builder and a weight converter, none of which touch the
kernel layer. The two changes most likely to be missed are rows 3 and 18, both
of which look like harmless simplifications and are not.
