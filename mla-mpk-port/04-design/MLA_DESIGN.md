# MLA implementation design: DeepSeek-Coder-V2-Lite on MPK

Single GPU, B200 / SM100, decode path.

Config: 16 heads, hidden 2048, kv_lora_rank 512, qk_rope_head_dim 64, qk_nope_head_dim 128, v_head_dim 128, q_lora_rank None, mscale_all_dim 0.707.

Symbols: B requests (`max_num_batched_requests`), T batched tokens per step across the whole batch (`max_num_batched_tokens`), S max sequence length, P page size (128), NP pages, L layers (27), H heads (16). B and T are independent config knobs, T is not B times a per-request token count.

## Interface

`mla_layer(q_nope, q_rope, latent_cache, rope_cache, page_table) -> output`

| tensor | shape | dtype |
|---|---|---|
| q_nope | `[T, H, 512]` | bf16 |
| q_rope | `[T, H, 64]` | bf16 |
| latent_cache | `[L, NP, P, 512]` | bf16 |
| rope_cache | `[L, NP, P, 64]` | bf16 |
| page_table | 4 buffers | int32 |
| output | `[T, H, 512]` | bf16 |

`q_nope`/`q_rope` and `latent_cache`/`rope_cache` are each one physical 576-wide tensor, not two, one TMA load and one dot product per tile. Output is 512 wide per head because V's decompression is folded into `o_proj`.

## Cache layout

`[L, NP, P, 576]` bf16, 512 latent then 64 rope per row. `k_pe`'s staging buffer is padded to 128 (the SM100 linear kernel emits 128-row tiles); the gather task registration's stride has to match that padding.

## Page table

| buffer | length | contents |
|---|---|---|
| `qo_indptr` | B+1 | prefix sum of new tokens per request |
| `paged_kv_indptr` | B+1 | prefix sum of pages per request |
| `paged_kv_indices` | NP | page ids, concatenated per request |
| `paged_kv_last_page_len` | B | fill level of each request's last page |

Sequence length: `(num_pages - 1) * P + last_page_len`.

## RoPE

Two insertion points, before the cache write: `q_rope` after the Q projection, `k_pe` after `kv_a_proj`. `q_nope` and the latent are never rotated. Nothing on the current MLA path does this.

HuggingFace rotates interleaved pairs; Mirage's kernels rotate half-split. Fix offline: permute the 64 rope rows of both weight matrices, even indices then odd. Scores are unchanged, the permutation is invariant across `Q·K^T`. cos/sin tables come from HuggingFace's own rotary module, so YaRN isn't reimplemented, duplicated across both halves with no sign flip. The kernel applies the sign.

## Partial pages

Only the last page per request is partial, tracked by `paged_kv_last_page_len`. Gather always produces a dense `[seq_len, 576]` buffer, no separate partial-page path. The decode kernel masks the short last chunk when `seq_len % 128 != 0`.

## Weight absorption

Two foldings, offline, per head. `W_UK`/`W_UV` are the first/last 128 rows of `kv_b_proj`.

`W_Q_absorbed = W_UK^T @ W_Q_nope`, valid because K sits inside `Q·K^T`, before the softmax. `W_O_fused = W_O @ W_UV`, valid because V sits after the softmax.

`kv_b_proj` is fully consumed by these two and isn't shipped. Neither fold references head count or hidden size. Lite's Q side folds into a single `q_proj`, since `q_lora_rank` is None.

## Task boundaries

Per layer, in order: rope(q), rope(k_pe), gather, decode, merge. Ordered by event counter, not a DAG.

The rope tasks are per request, not per token, because the rotation angle depends on each token's absolute position in its own sequence and that comes from the request's page table entry (`pos_base = seq_len - num_new_tokens`). A block owning one token slot would have to search `qo_indptr` to find its request; a block owning one request reads `task_metadata.request_id` directly, the same way gather does.

| task | grid | count (B=1, T=1, S=4096) |
|---|---|---|
| rope (q) | `(B, 1, 1)` | 1 |
| rope (k_pe) | `(B, 1, 1)` | 1 |
| gather | `(B, 1, 1)` | 1 |
| decode | `(groups * splits, B, 1)` | 32 |
| merge | `(D_V/2, groups, B)` | 256 |

## Reusable components

| component | state |
|---|---|
| `mla_kv_cache_gather_sm100.cuh` | templated on D_K, D_V, PAGE_SIZE. No change |
| `mla_mtp_decode_tp8_sm100.cuh` | NUM_HEADS 16, no multi-GPU code. No change |
| its merge kernel | no context bound. Needs the batch-1 bounds fix |
| `mla_prefill_sm100.cuh` | head count is a runtime param. No change |
| `rmsnorm_hopper` | constraints hold at 512 and 2048 |
| `linear_sm100` | bf16 path needs the 128-row grid clamp the FP8 path has |
| `absorb_kv_into_q` | parameterize q_lora_rank to hidden_size |
| `dflash_norm_rope_sm100.cuh` | NeoX rotation with YaRN-baked tables, fused with an RMSNorm MLA doesn't want. Rotation half is reusable |

Softmax scale is a literal in the task registration: `(1/sqrt(192)) * mscale^2`, `mscale = 0.1 * mscale_all_dim * ln(40) + 1`. At 0.707 that's 0.1147213868.

## SM90 and SM80

No MLA kernel exists outside `tasks/blackwell/`.

| piece | today | elsewhere |
|---|---|---|
| gather | uint4 copies, `__syncthreads` | portable as-is |
| decode | tcgen05, 3D TMA, 128B swizzle | new kernel, wgmma on SM90, mma.sync on SM80 |
| merge | streaming online softmax | portable, `tasks/ampere/merge_splitkv.cuh` is the same shape |
| rope | none for MLA | `rotary_embedding_hopper.cuh`, `rotary_embedding.cuh` exist |
| SMEM | 160 KB against 201 KB | SM90 allows 228 KB, SM80 caps at 164 KB, fewer pipeline stages |
| linear, rmsnorm | sm100 variants | hopper and ampere variants registered |

Only decode has no existing non-Blackwell version.

## Work items

| item | file | change |
|---|---|---|
| RoPE task | new `.cuh`, `task_register.cc`, `persistent_kernel.py` | extract the rotation half of `dflash_norm_rope_sm100.cuh`, apply to `q_rope` after the Q projection and `k_pe` after `kv_a_proj` |
| merge bounds | `mla_mtp_decode_tp8_sm100.cuh` | fix the batch-1 output bounds, the padded query count leaks into the real bounds check and stride |
| softmax scale | `task_register.cc` | V3 and Lite share the same `register_mla_*` functions, so a literal edit would change V3. Route the six hardcoded sites through one helper and pass `mscale_all_dim` per task; Lite's value gives 0.1147213868 |
| linear grid clamp | `builder.py`, `_fp8_linear` | add the 128-row clamp to the bf16 branch, it only exists on the FP8 branch today |
| query path | new builder | emit Lite's single `q_proj`, not V3's three-step `q_a_proj -> q_a_layernorm -> q_b_proj` |
| model builder | new file, parallel to `deepseek_v3/builder.py` | wire the task order above |
| weight converter | new file, parallel to `demo/deepseek_v3/models/convert.py` | fold K into `q_proj`, fold V into `o_proj`, permute the rope rows even then odd, drop `kv_b_proj` |
| verify | Task 1 reference harness | run the ported path against it, bf16 tolerance already documented there |

Patches implementing six of these eight items, against Mirage `5c28cc6`, are in `../05-patches/`, one per file, with an explanation in that directory's README. The model builder and the on-device verification run are the two not covered.
