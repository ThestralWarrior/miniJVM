# MLA audit notes

Went through Mirage's MLA path (`mirage`, `mpk` branch) end to end to see what carries over to Coder-V2-Lite. Short version: no new CUDA kernel needed for the attention math itself, but RoPE isn't implemented anywhere in this path, and there are two small bugs worth fixing before trusting the fast route. Table at the bottom.

## Cache layout

Mirage keeps one combined bf16 tensor per layer, one row per cached token: 512 numbers of compressed latent, 64 numbers of rope key, 576 total. Built in `demo.py`, filled in by `mla_kv_cache_gather_sm100.cuh`.

Lite's `kv_lora_rank` and `qk_rope_head_dim` are the same 512 and 64 as V3. Same row, same layout. Nothing to change here.

One thing to watch, tied to this but not really "layout": the rope part gets stored padded to 128 slots instead of 64, because the linear kernel that produces it wants 128-row tiles. Two places hardcode that 128, the cache allocation and the gather kernel's registration, and they have to agree. Don't shrink the padding to 64 without touching both.

## Paging

Standard paged-KV setup: index buffers per request (`qo_indptr`, `paged_kv_indptr`, `paged_kv_indices`, `paged_kv_last_page_len`), page size fixed at compile time. The gather kernel is the only place that ever looks at a page. It walks the table once per step and writes everything into one flat buffer. Nothing past gather knows pages exist.

Already exercised at page size 128 with a non-aligned sequence length in the Task 1 harness, so this part is validated, not just theoretical. No change needed for Lite.

## q_nope / q_rope handling

After the K weight gets folded into Q offline, query is one 576-wide row per head. The 512/64 split is positional, not a real tensor split. The attention kernel treats it as one long dot product done in chunks.

Same split for Lite, no change needed.

What isn't there: RoPE. `builder.py` builds a table of rotation angles (`rope_cos` / `rope_sin`) and hands it to the GPU, but nothing ever reads that table back. No task in the graph applies rotation, no kernel takes a cos/sin input. It's prepped and unused. This is the real gap, not a tweak, needs a new step in the graph and a new kernel behind it.

## Latent-space attention

Two candidate kernels for the actual softmax(QK^T)V math. `mla_mtp_decode_sm100.cuh` reads like the default single-GPU path and is hardcoded for 128 heads, never told otherwise even though it has a parameter for it. Its query descriptor also doesn't match the tensor shape the builder hands it, so that combination looks broken for anything other than V3's exact setup.

`mla_mtp_decode_tp8_sm100.cuh`, named like it's for 8-way multi-GPU, has no multi-GPU code in it at all, no cross-GPU communication of any kind. It's just a 16-head attention kernel that happens to share a naming convention with the real multi-GPU kernels. 16 heads is exactly Lite's head count.

Use that second one. The one real change is the softmax scale constant, computed from a YaRN scaling factor that differs between the models (1.0 for V3, 0.707 for Lite). Swap that number and the scale matches what HuggingFace computes for Lite.

## Reductions

Attention runs split across KV chunks (128 tokens per task) for parallelism. Each chunk produces a partial answer plus a running max/sum, and a separate merge step combines them, has to work this way because softmax needs the whole row before it's normalized.

Two merge kernels exist, one paired with each attention kernel above. The one next to `mla_mtp_decode_sm100.cuh` keeps every chunk's numbers in shared memory, which caps total context around 4096 tokens. The one next to `mla_mtp_decode_tp8_sm100.cuh` streams instead, no such cap.

Use the streaming one, matches the attention kernel choice above. Bug in it though: it rounds the query count up to an even number for its own bookkeeping, the attention kernel masks that padding correctly but the merge kernel doesn't, so at batch size 1 (the real decode case) it writes past the end of the output buffer. Small fix, needs doing before this path is trustworthy.

## Output handling

Merge writes directly into the shape the output projection expects. That only works because V's decompression weight already got folded into the output projection offline (see next section), so there's no separate decompress-V step to feed.

Same shape logic works for Lite once the reduction bug above is fixed. Nothing extra needed here specifically.

## Weight absorption / decompression

Two separate foldings happen when the checkpoint is converted, not at runtime, both in `convert.py` and `demo.py`. K's weight folds into the query projection (`absorb_kv_into_q` in `convert.py`), works because K sits before the softmax, inside the QK dot product. V's weight folds into the output projection at load time in `demo.py`, works because V sits after the softmax and the math still reassociates correctly through that chain. Neither folding cares about head count or hidden size, both carry over untouched.

What's different for Lite: V3 compresses its query through an extra small linear layer and a norm step before the main projection. Lite skips that, one projection straight from the hidden state. The absorption math doesn't change, but the part of `builder.py` that assumes the extra step always exists needs to skip it for Lite.

Separate issue: Lite's checkpoint is plain bf16, V3's is fp8. The linear-layer helper (`_fp8_linear` in `builder.py`) already has a bf16 fallback path, so that part isn't new work. But the fp8 path has a safety clamp on how work gets split across GPU tasks that the bf16 fallback is missing, so a couple of the smaller projections would get sliced thinner than the kernel's minimum tile size. Needs the same clamp added to the bf16 side.

## SM100 assumptions

Tensor-memory based matrix multiply, TMA descriptors with a fixed swizzle width, one warp loading data while another does the math, a shared-memory budget sized for what Blackwell has available. None of it reads a model-specific number anywhere.

Carries over untouched for Lite. Also means none of this runs on anything but B200-class hardware, same as today.

---

## Table

| component | keep / change / new | what to do |
|---|---|---|
| KV cache layout | keep | nothing |
| paging / gather | keep | nothing, just don't touch the k_pe padding without updating both hardcoded spots |
| q_nope / q_rope split | keep | nothing |
| RoPE | new | add a rotation step to the graph, plus the kernel behind it. doesn't exist today |
| attention kernel | change | switch to `mla_mtp_decode_tp8_sm100.cuh`, swap one softmax-scale constant |
| reduction / merge | change | switch to the matching merge kernel, fix the batch-size-1 out-of-bounds write first |
| output handling | keep | nothing, depends on the reduction fix |
| weight absorption (K, V) | keep | math carries over as-is |
| query projection path | change | drop the extra compression step Lite doesn't have |
| bf16 linear path | change | add the task-size clamp the fp8 path already has |
| SM100 kernel machinery | keep | nothing |
| model builder | new | no `deepseek_v3`-style builder exists for this model yet |
| weight converter | new | no `convert.py`-style script exists for this model yet |

Net: attention, reduction, gather, and the SM100 plumbing are all reusable once the two small bugs above are fixed. Real new work is RoPE, the builder, and the converter.
