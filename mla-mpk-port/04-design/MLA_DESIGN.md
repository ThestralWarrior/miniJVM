# MLA implementation design: DeepSeek-Coder-V2-Lite on MPK

Single GPU, B200 / SM100, decode path.

Config: 16 heads, hidden 2048, kv_lora_rank 512, qk_rope_head_dim 64,
qk_nope_head_dim 128, v_head_dim 128, q_lora_rank None, mscale_all_dim 0.707.

Symbols: B requests, T tokens per step, S max sequence length, P page size
(128), NP pages, L layers (27), H heads (16).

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

Physical layout differs in two places. `q_nope` and `q_rope` are one tensor,
`[T, H*576]`, nope first, so the decode kernel reads one 576-wide row per head
and runs a single dot product. `latent_cache` and `rope_cache` are one tensor,
`[L, NP, P, 576]`, at offsets 0 and 512. Splitting either would cost two TMA
descriptors and two loads per tile.

Output is 512 wide per head rather than 128 because V's decompression is folded
into `o_proj`.

## Cache layout

`[L, NP, P, 576]` bf16. One row per cached token: 512 latent, then 64 rope.
127 MB per request at S=4096 across 27 layers.

`k_pe` is written after rotation, the latent after `kv_a_layernorm`. Neither is
expanded on read.

The staging buffer for `k_pe` is `[T, 128]`, padded from 64, because the SM100
linear kernel emits 128-row tiles. The gather task registration carries a
matching stride of 128. The two change together.

## Page table

Four int32 buffers, written by the host each step.

| buffer | length | contents |
|---|---|---|
| `qo_indptr` | B+1 | prefix sum of new tokens per request |
| `paged_kv_indptr` | B+1 | prefix sum of pages per request |
| `paged_kv_indices` | NP | page ids, concatenated per request |
| `paged_kv_last_page_len` | B | fill level of each request's last page |

Sequence length is derived: `(num_pages - 1) * P + last_page_len`.

## RoPE

Two insertion points, both before the cache write:

- `q_rope`, after the Q projection
- `k_pe`, after `kv_a_proj`, before gather

`q_nope` and the latent are not rotated.

Nothing in the current MLA path does this. At upstream HEAD, `builder.py` builds
cos/sin tables and nothing reads them, no MLA kernel takes a cos or sin
argument, and the only rotary task in the graph belongs to a different model.

HuggingFace rotates interleaved pairs: adjacent elements form one complex
number. Mirage's kernels rotate half-split: element `i` pairs with `i+32`.
Convert by permuting the 64 rope rows of both weight matrices offline, even
indices then odd. Attention scores are unchanged, because the rope lanes appear
only inside Q·K^T, which is invariant to the same permutation on both sides.
The 512 latent dims are untouched.

Tables come from HuggingFace's own rotary module, so YaRN is not reimplemented:

```python
freqs_cis = DeepseekV2RotaryEmbedding(cfg)(x, position_ids)   # [1, S, 32] complex
cos = torch.cat([freqs_cis.real, freqs_cis.real], dim=-1)     # [S, 64]
sin = torch.cat([freqs_cis.imag, freqs_cis.imag], dim=-1)
```

Both halves duplicated, no sign flip. The kernel applies the sign.

## Partial pages

Only a request's last page is partially filled. `paged_kv_last_page_len` records
how far.

Gather writes each new token at `page_indices[seq_pos / P]`, offset
`seq_pos % P`, starting from `seq_len - num_new_tokens`. It exits early unless
the request has at least one page, one new token, and nonzero length.

The dense buffer it produces is exactly `seq_len` rows, so nothing downstream
sees pages or padding. Chunking runs on that length, and the last chunk is
short whenever `seq_len % 128` is nonzero. The decode kernel masks it. There is
no separate partial-page path.

## Weight absorption

Two foldings, offline, per head.

K into Q. `W_UK` is the first 128 rows of `kv_b_proj`, shape `[128, 512]`.

```
q_nope · k_nope = (W_Q_nope h) · (W_UK c) = ((W_UK^T W_Q_nope) h) · c
```

So `W_Q_absorbed = W_UK^T W_Q_nope`, `[512, 2048]` per head. Rope rows
concatenate unchanged, giving `[H*576, 2048]`. Valid because K sits inside the
dot product, before the softmax.

V into o_proj. `W_UV` is the last 128 rows of `kv_b_proj`, shape `[128, 512]`.

```
(p W_UV^T) W_O^T = p (W_UV^T W_O^T)
```

So `W_O_fused = W_O W_UV`, `[2048, 8192]`. Valid because V sits after the
softmax and the product is associative across it.

`kv_b_proj` is fully consumed by these two and is not shipped. Neither
expression mentions head count or hidden size. For Lite the Q side folds into
`q_proj`, since `q_lora_rank` is None.

## Task boundaries

Per attention layer, in order.

| task | grid | count at B=1, T=1, S=4096 |
|---|---|---|
| rope (q) | `(T, 1, 1)` | 1 |
| rope (k_pe) | `(T, 1, 1)` | 1 |
| gather | `(B, 1, 1)` | 1 |
| decode | `(groups * splits, B, 1)` | 32 |
| merge | `(D_V/2, groups, B)` | 256 |

Ordering is by event counter: all 32 decode tasks retire before any merge task
starts.

Partials are `[blocks, 512*128]` bf16 and `[blocks, 128]` fp32. The 128 row
stride is fixed regardless of head count, so at 16 heads the buffers hold 8x
more space than data, 4 MB per layer per step.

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
| `dflash_norm_rope_sm100.cuh` | NeoX rotation with YaRN-baked tables. Fuses an RMSNorm the MLA rope lanes do not want. The rotation half is the reusable part |

The softmax scale is a literal in the task registration, computed as
`(1/sqrt(192)) * mscale^2` with `mscale = 0.1 * mscale_all_dim * ln(40) + 1`.
At 0.707 that is 0.1147213868.

## SM90 and SM80

No MLA kernel exists outside `tasks/blackwell/`.

| piece | today | elsewhere |
|---|---|---|
| gather | uint4 copies, `__syncthreads` | portable as-is |
| decode | tcgen05, 3D TMA, 128B swizzle | new kernel. wgmma on SM90, mma.sync on SM80 |
| merge | streaming online softmax | portable. `tasks/ampere/merge_splitkv.cuh` is the same shape |
| rope | none for MLA | `rotary_embedding_hopper.cuh`, `rotary_embedding.cuh` exist |
| SMEM | 160 KB against 201 KB | SM90 allows 228 KB. SM80 caps at 164 KB, so the pipeline needs fewer stages |
| linear, rmsnorm | sm100 variants | hopper and ampere variants registered |

Of these, only the decode kernel has no existing non-Blackwell version;
everything else in the table ports unchanged or already has one.
