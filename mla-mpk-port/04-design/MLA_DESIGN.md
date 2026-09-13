# MLA implementation design, DeepSeek-Coder-V2-Lite on MPK

Target: single GPU, B200/SM100, decode path. Config: H=16, hidden=2048,
kv_lora_rank=512, qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=128,
q_lora_rank=None, mscale_all_dim=0.707.

Symbols: B = max_num_batched_requests, T = max_num_batched_tokens,
S = max_seq_length, P = page size (128), NP = max_num_pages, L = layers (27).

## 1. Logical interface and shapes

```
mla_layer(q_nope, q_rope, latent_cache, rope_cache, page_table) -> attn_output
```

| tensor | shape | dtype | notes |
|---|---|---|---|
| `q_nope` | `[T, H, 512]` | bf16 | absorbed; W_UK already folded in |
| `q_rope` | `[T, H, 64]` | bf16 | rotated before entry |
| `latent_cache` | `[L, NP, P, 512]` | bf16 | view into the combined cache |
| `rope_cache` | `[L, NP, P, 64]` | bf16 | view into the combined cache |
| `page_table` | 4 int32 buffers | int32 | see section 3 |
| `attn_output` | `[T, H, 512]` | bf16 | absorbed; feeds fused `o_proj` |

Physical form differs from the logical one in two places, both deliberate.

`q_nope` and `q_rope` are one tensor, `[T, H*576]`, with the 512 and 64 parts
adjacent per head. The decode kernel reads a single 576-wide row per head and
computes one dot product across 9 chunks of 64. Keeping them separate would
require two TMA descriptors and two loads per tile. The split form is produced
only for the prefill kernel, which takes them as distinct arguments.

`latent_cache` and `rope_cache` are slices of one `[L, NP, P, 576]` tensor at
offsets 0 and 512. Same reason: one contiguous row per token, one descriptor.

## 2. Cache layout

`[L, NP, P, 576]` bf16, one row per cached token, `[c_latent(512) | k_pe(64)]`.
Per token per layer: 1152 bytes. Across 27 layers: 31104 bytes. At S=4096:
127 MB per request.

`k_pe` is written into the cache post-rotation. `c_latent` is written
post-`kv_a_layernorm`. Neither is re-expanded at read time.

Staging buffers that feed the cache are `c_latent_out [T, 512]` and
`k_pe_out [T, 128]`. The 128 is padding over the real 64, required because the
SM100 linear kernel tiles output in 128 rows. The gather task registration
carries a matching `k_pe_row_stride = 128`. Both values change together or
neither does.

## 3. Page-table layout

Four int32 buffers, all host-written per step:

| buffer | length | contents |
|---|---|---|
| `qo_indptr` | B+1 | prefix sum of new tokens per request |
| `paged_kv_indptr` | B+1 | prefix sum of pages per request |
| `paged_kv_indices` | NP | page ids, concatenated per request |
| `paged_kv_last_page_len` | B | fill level of each request's final page |

Sequence length is derived, not stored:
`seq_len = (num_pages - 1) * P + last_page_len`.

## 4. RoPE placement

Two insertion points, both before the cache write and before attention:

- `q_rope`: after the Q projection, on the trailing 64 dims per head.
- `k_pe`: after `kv_a_proj`, before `mla_kv_gather_layer` writes it to the cache.

`c_latent` and `q_nope` are never rotated.

Convention. HuggingFace's DeepSeek V2 `apply_rotary_emb` builds complex pairs
from adjacent elements (`reshape(..., -1, 2)` then `view_as_complex`), which is
interleaved-pair rotation. Mirage's existing rotary kernels use NeoX half-split
with duplicated cos/sin tables. The two are related by a permutation of the 64
rope dims: even indices first, then odd.

That permutation is applied offline to the weight rows that produce the rope
lanes, in both the Q projection and `kv_a_proj`. Runtime cost is zero, and
nothing downstream needs un-permuting: the rope lanes appear only inside the
Q·K^T dot product, which is invariant under a permutation applied to both
sides. The 512 latent dims, which do reach the output, are untouched.

Tables are built at load time from HuggingFace's own module rather than
reimplemented, which keeps the YaRN frequency ramp and `attention_scaling` out
of our code:

```python
freqs_cis = DeepseekV2RotaryEmbedding(cfg)(dummy, position_ids)  # [1, S, 32] complex
cos = torch.cat([freqs_cis.real, freqs_cis.real], dim=-1)        # [S, 64]
sin = torch.cat([freqs_cis.imag, freqs_cis.imag], dim=-1)        # [S, 64]
```

Both halves duplicated with no sign flip. The sign lives in the kernel's
`rot = (i < HALF) ? -nv[i+HALF] : nv[i-HALF]`. The current unused
`_precompute_rope_embeddings` emits `cat([-sin, sin])`, which matches a
different kernel convention and is wrong for this one.

## 5. Partial-page behavior

Only the last page of a request is partially filled; `paged_kv_last_page_len`
records how far. The gather task computes `seq_len` from it, then for each new
token writes at `page_indices[seq_pos / P]`, offset `seq_pos % P`, with
`seq_pos` starting at `seq_len - num_new_tokens`.

The dense buffer gather produces is exactly `seq_len` rows, so downstream
kernels never see page boundaries or padding. Split-KV chunking operates on
that dense length: `num_splits = ceil(seq_len / 128)`, and the final chunk is
short whenever `seq_len % 128 != 0`. The decode kernel masks it with
`effective_len`. No separate partial-page path exists or is needed.

Guard: gather exits early unless `num_pages > 0 && num_new_tokens > 0 &&
seq_len > 0`.

## 6. Weight-absorption math

Per head, offline, at checkpoint conversion.

K into Q. `W_UK` is the `qk_nope_head_dim` slice of `kv_b_proj`, shape
`[128, 512]`. With `q_nope = W_Q_nope · h` and `k_nope = W_UK · c`:

```
q_nope · k_nope = (W_Q_nope · h) · (W_UK · c) = ((W_UK^T W_Q_nope) · h) · c
```

so `W_Q_absorbed = W_UK^T · W_Q_nope`, shape `[512, hidden]` per head. The rope
rows are concatenated unchanged, giving `[H*576, 2048]`. Valid because K sits
inside the dot product, before the softmax.

V into o_proj. `W_UV` is the `v_head_dim` slice of `kv_b_proj`, shape
`[128, 512]`. With `o = W_O · (p · W_UV^T)` for attention weights `p`:

```
(p · W_UV^T) · W_O^T = p · (W_UV^T W_O^T)
```

so `W_O_fused = W_O · W_UV`, shape `[2048, H*512] = [2048, 8192]`. Valid
because V sits after the softmax and the product is associative across it.

Neither expression references head count or hidden size. For Lite,
`q_lora_rank=None` means the Q side folds into a single `q_proj` rather than
`q_b_proj`; substituting `q_lora_rank -> hidden_size` is the only change.

`kv_b_proj` is consumed entirely by these two foldings and is not shipped.

## 7. Task boundaries

Three MPK tasks per attention layer, in order:

| task | grid | count at B=1, T=1, S=4096 | reads | writes |
|---|---|---|---|---|
| `mla_kv_gather` | `(B,1,1)` | 1 | page table, `c_latent_out`, `k_pe_out`, paged cache | paged cache, `contiguous_kv [B*S, 576]` |
| `mla_mtp_decode_tp8` | `(groups*splits, B, 1)` | 32 | `q_nope_pe`, `contiguous_kv` | `partial_o`, `partial_lse` |
| `mla_mtp_decode_tp8_reduce` | `(D_V/2, groups, B)` | 256 | `partial_o`, `partial_lse` | `attn_out [T, H*512]` |

289 tasks per layer per step, 7803 across 27 layers. Ordering is by event
counter, not an explicit dependency walk: all 32 decode tasks must retire
before any reduce task starts.

Partials are `partial_o [blocks, 512*128]` bf16 and `partial_lse [blocks, 128]`
fp32, where `blocks = B * groups * ceil(S/128)`. The 128 row stride is fixed
regardless of head count, so at H=16 the buffers are 8x larger than the data in
them. Acceptable at 4 MB per layer-step.

Rotation adds a fourth task ahead of gather, or two if q and k_pe are rotated
separately.

## 8. Reusable Mirage components

| component | status |
|---|---|
| `mla_kv_cache_gather_sm100.cuh` | templated on `<D_K, D_V, PAGE_SIZE>`, no change |
| `mla_mtp_decode_tp8_sm100.cuh` | `NUM_HEADS=16` matches Lite, no multi-GPU code in it |
| its merge kernel | no context-length bound; needs the batch-1 bounds fix |
| `mla_prefill_sm100.cuh` | head count is a runtime param, no change |
| `rmsnorm_hopper` | constraints hold at 512 and 2048 |
| `linear_sm100` via `_fp8_linear` | bf16 fallback exists; needs the 128-row grid clamp |
| `absorb_kv_into_q` | parameterize `q_lora_rank -> hidden_size` |
| `dflash_norm_rope_sm100.cuh` | template `<T, NUM_HEADS, HEAD_DIM>`, NeoX, YaRN-baked tables. Fuses an RMSNorm the MLA rope lanes do not want; the rope half is the part to lift |

Softmax scale is a baked literal in the task registration, derived as
`(1/sqrt(192)) * mscale^2` with `mscale = 0.1 * mscale_all_dim * ln(40) + 1`.
At 0.707 this is 0.1147213868, matching HuggingFace.

## 9. SM90 and SM80 work

No MLA kernel exists outside `tasks/blackwell/`. A Hopper or Ampere port needs:

| piece | SM100 today | SM90/SM80 requirement |
|---|---|---|
| gather | plain `uint4` copies, `__syncthreads` | portable as-is, no change |
| decode | tcgen05 tensor memory, `tcgen05.mma`, 3D TMA, 128B swizzle | new kernel. wgmma on SM90, mma.sync on SM80. `tasks/hopper/multitoken_paged_attention_hopper.cuh` and `tasks/hopper/wgmma.cuh` are the templates |
| merge | streaming online softmax, no arch-specific ops | portable in principle; `tasks/ampere/merge_splitkv.cuh` already does this shape |
| rope | none wired for MLA | `tasks/hopper/rotary_embedding_hopper.cuh` and `tasks/ampere/rotary_embedding.cuh` exist |
| SMEM budget | 160 KB against ~201 KB | SM90 caps near 228 KB, SM80 at 164 KB. The 160 KB pipeline does not fit SM80 without reducing stage count |
| linear, rmsnorm | sm100 variants | hopper and ampere variants already registered |

The decode kernel is the whole of the work. Everything else either ports
unchanged or has an existing non-Blackwell variant.
