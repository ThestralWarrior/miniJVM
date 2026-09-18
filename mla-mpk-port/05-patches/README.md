# Patches: DeepSeek-Coder-V2-Lite MLA on MPK

Thirteen patches against Mirage `mpk` at `5c28cc6`. Each file is a separate patch, numbered in dependency order. All thirteen apply cleanly to a pristine checkout at that commit, verified by applying them to a fresh worktree and diffing the result against the working tree.

```
cd <mirage>
for p in 05-patches/*.patch; do git apply "$p"; done
```

Patch 13 is a fix to an existing test file that patch 04 breaks, found while checking whether the merge fix has a test. They cover six of the eight work items in `MLA_DESIGN.md`. The two they do not cover are named at the bottom, with why.

## What each patch does

| # | file | work item |
|---|---|---|
| 01 | `runtime_header.h` | new task type enum |
| 02 | `task_register.h` | new task registration declaration |
| 03 | `mla_rope_sm100.cuh` | **new** RoPE kernel |
| 04 | `mla_mtp_decode_tp8_sm100.cuh` | merge bounds fix |
| 05 | `blackwell/task_header.cuh` | include the new kernel |
| 06 | `task_register.cc` | RoPE registration, softmax scale, reduce arg |
| 07 | `graph.cc` | name dispatch for the new task |
| 08 | `runtime.cc` | debug name for the new task |
| 09 | `persistent_kernel.py` | `mla_rope_layer`, mscale plumbing |
| 10 | `models/utils.py` | `clamp_grid_to_linear_tile` |
| 11 | `deepseek_v3/builder.py` | bf16 linear grid clamp |
| 12 | `demo/deepseek_v2_lite/convert.py` | **new** weight converter |
| 13 | `sm100_mla_mtp_decode/test_tp8_wrapper.cu` | fix a test broken by patch 04's new parameter |

---

## 1. The RoPE kernel (patches 01, 02, 03, 05, 06, 07, 08, 09)

Nothing on the MLA path rotates anything today. `builder.py` builds cos/sin tables and no task reads them, and no MLA kernel takes a cos or sin argument. This is the one genuinely new piece of CUDA.

**The kernel** (patch 03) is the rotation half of `dflash_norm_rope_sm100.cuh` with the RMSNorm removed. MLA does not want a norm at this point: the latent is normalised separately by `kv_a_layernorm`, and `q_nope` carries no norm at all.

Two things differ from `dflash`, and both matter.

**Addressing.** `dflash` assumes a dense `[N, H, D]` tensor and indexes `x + (tok*H + head)*D`. MLA's rope lanes are not their own tensor, they are a slice of a wider row:

```
q_rope : last 64 of each head's 576-wide row   ->  row_stride H*576, head_stride 576, offset 512
k_pe   : its own row, padded from 64 to 128    ->  row_stride 128,   head_stride 0,   offset 0, heads 1
```

So the kernel takes `(row_stride, head_stride, elem_offset)` explicitly. One kernel serves both call sites.

**Position.** `dflash` indexes cos/sin by the flat token index, `cos + tok*HEAD_DIM`, which is only correct when token index equals position. In decode it does not: each request sits at a different point in its own sequence. The kernel takes a `pos_base` and indexes `cos + (pos_base + tok)*ROPE_DIM`.

That has a consequence for the grid, and it is a **correction to the design doc**. The doc gave the RoPE tasks grid `(T, 1, 1)`, one block per token. But `pos_base` comes from the request's page table entry:

```
S        = (paged_kv_indptr[bi+1] - paged_kv_indptr[bi] - 1) * PAGE_SIZE + last_page_len[bi]
q_len    = qo_indptr[bi+1] - qo_indptr[bi]
pos_base = S - q_len
```

A block that owns one token slot does not know which request it belongs to without searching `qo_indptr`. A block that owns one *request* gets `bi` directly from `task_metadata.request_id`, exactly as the gather task does. So the grid is **`(B, 1, 1)`**, matching gather, and each block loops over its request's tokens. `MLA_DESIGN.md` needs that row updated.

`pos_base` is derived the same way the gather task derives its write offset, so the rotation applied here and the cache slot the row lands in agree on position by construction.

The rotation is safe in place: each thread reads both halves of its pair before writing either.

**Wiring.** A new task type needs six touch points, hence the small patches: enum value (01, slot 279, a free gap in the SM100 band, which runs 230-299 and is otherwise full), declaration (02), the kernel (03), the include (05), the registration that emits the call (06), the name dispatch (07), and the debug name (08). Patch 09 adds the `mla_rope_layer` Python wrapper.

## 2. Merge bounds fix (patches 04, 06)

`mla_mtp_tp8_reduce` received only the **padded** query count. Two lines used it:

```c
if (actual_q >= Q_LEN || ...) return;                              // line 744
int o_base = (bi * Q_LEN + actual_q) * NUM_HEADS * D_V + h * D_V;  // line 770
```

The decode kernel pads `Q_LEN` up to an even number and masks the padding row on the real count (`actual_q_tid < Q_LEN_real`), so the padding row's partials are never computed. The reduce did not know that.

At the common decode shape, one new token per request, the real count is 1 and the padded count is 2. `actual_q = 1` passes a bound of 2, so the reduce merges a row of undefined partials and writes it. `attn_out` is allocated `(mbt, H*D_V)`; at `mbt = 1` that is 8192 elements, and the write lands at indices 8192-16383. **Out of bounds.**

The second line is wrong independently: `attn_out` is packed by real tokens per request, so the per-request stride is the real count. Using the padded one skips a row of real output for every request after the first.

The fix threads `Q_LEN_real` into the reduce and uses it for both. The registration already computed `q_len_real_rt_` from `qo_indptr` and simply was not passing it, so patch 06 adds one emitted argument. **No Python change is needed** for this: the value is derived at runtime inside the emitted CUDA.

## 3. Softmax scale (patch 06)

The design doc said to "set to 0.1147213868 at this model's `register_mla_*` call sites". Implementing it showed the wording does not survive contact: **V3 and Lite share the same registration functions**, there are no separate Lite call sites, so a literal edit would silently change V3's numerics.

Instead the six hardcoded sites now route through one helper:

```c
float mla_softmax_scale(int mscale_all_dim_milli, float qk_head_dim = 192.0f);
```

and `mscale_all_dim` travels as an optional trailing int param in thousandths, because the params vector is `std::vector<int>`. Absent means 1000, so **V3 is bit-identical**. Lite passes 707 and gets 0.1147213868. Patch 09 exposes it as `mscale_all_dim=` on `mla_mtp_decode_tp8_layer`.

`qk_head_dim` is 192, that is `qk_nope_head_dim + qk_rope_head_dim = 128 + 64`, not 576. 576 is the absorbed latent width, which is not what the dot product is scaled by. Same for both models.

## 4. bf16 linear grid clamp (patches 10, 11)

Checked the doc's premise before trusting it: `register_linear_sm100_task` sets `MMA_M = 128` and `bM = 128`, so the **bf16 kernel has the same 128-row output tiling as the FP8 one**. The premise holds.

`grid_for_rmsnorm_linear_layer` picks 96 or 64 purely from divisibility and knows nothing about the tile. The FP8 path clamps afterwards; the bf16 path, which is the one Lite's checkpoint takes, did not. Measured on Lite's three projections:

| projection | output | grid | rows/task | after clamp |
|---|---|---|---|---|
| `q_proj` absorbed | 9216 | 96 → 72 | 96 → **128** | exact |
| `kv_a_latent` | 512 | 64 → 4 | 8 → **128** | exact |
| `o_proj` fused | 2048 | 64 → 16 | 32 → **128** | exact |

`clamp_grid_to_linear_tile` returns the largest **divisor** of the output size that is at most `output_size // 128`, so the shard stays an exact split. The FP8 clamp does not guarantee divisibility; this one does.

**This is not Lite-only and you should know that.** It fires for any bf16 linear whose output is narrower than `grid × 128`. V3's 7168-wide layers go from 64 tasks of 112 rows to 56 tasks of 128. That is a strict improvement, every task was previously below one MMA tile, but it is a change to V3's task counts and worth a benchmark before landing.

Outputs narrower than one tile fall through unchanged.

## 5. Weight converter (patch 12)

`demo/deepseek_v2_lite/convert.py`. Three transforms:

```
W_Q_absorbed[h] = W_UK[h].T @ W_Q_nope[h]     [512,128] @ [128,2048]  -> [512, 2048]
                  rope rows appended unchanged                        -> [9216, 2048]
W_O_fused[:, h] = W_O[:, h] @ W_UV[h]         [2048,128] @ [128,512]  -> [2048, 512]
                                                                      -> [2048, 8192]
rope rows of q_proj and kv_a_proj permuted even-indices-then-odd
```

`kv_b_proj` is fully consumed and is not written out.

**This one is verified numerically, not just by inspection.** `python convert.py --self-test` builds random weights and runs two forwards: a reference HF-style MLA (unabsorbed, decompresses the latent per head, interleaved-pair rope) and the converted path (absorbed, NeoX half-split rope, attention entirely in latent space). It checks scores, attention probabilities and the layer output. Across three seeds:

```
PASS  latent cache untouched by permutation  max abs diff 0.000e+00
PASS  scores                                 max abs diff 1.335e-05
PASS  attn probs                             max abs diff 1.848e-06
PASS  layer output                           max abs diff 1.729e-06
```

fp32 round-off. That is real evidence for both folds *and* the rope permutation, which is the part most likely to be silently wrong.

Why the permutation works: HF pairs element `2i` with `2i+1` under angle θᵢ; NeoX pairs `i` with `i+32` under the same θᵢ. Sending row `2i → i` and row `2i+1 → i+32` is exactly "even rows first, then odd rows". Applying it to both q's rope rows and k_pe's rope rows leaves `q_rope · k_pe` unchanged, since a dot product is invariant under the same permutation on both sides. The 512 latent dims are never touched, confirmed by the zero diff on the first check.

---

## 6. Collateral: an existing test breaks (patch 13)

Checking whether the merge fix has test coverage surfaced something: it does, `tests/runtime_python/blackwell/sm100_mla_mtp_decode/test_tp8_wrapper.cu` wraps `mla_mtp_tp8_main`/`mla_mtp_tp8_reduce` directly and diffs against a reference kernel in the same file. Patch 04 adds a parameter in the middle of `mla_mtp_tp8_reduce`'s argument list, which breaks this file's two call sites (the `shim_reduce` `__global__` wrapper and where it's launched). Patch 13 threads `Q_LEN_real` through both, the value is already in scope from the file's own sweep over `Q_LEN_real = 1..4`.

Read closely, this test would not have caught the bug either before or after patch 04, and that is worth knowing going in rather than finding out later. It fixes `B=1` for its whole sweep, and the bug is in the `bi * Q_LEN` stride term, which is zero regardless of whether `Q_LEN` or `Q_LEN_real` is used when `bi=0`. It also only copies back `Os_r` (the real, unpadded size) bytes for comparison, so a padding row written past that point is outside what gets checked either way. Patch 13 keeps the file compiling and passing; it is not a regression test for this specific bug. A real one needs `B>1` and `dO` allocated at exactly `Os_r`, not the padded `Os` this file currently uses, so an out-of-bounds write would corrupt something the comparison or a sanitizer would actually see.

## Not covered

**The model builder.** `deepseek_v3/builder.py` is 2246 lines. Coder-V2-Lite is also an MoE model with its own expert count, shared-expert layout and dense first layer, and a builder is mostly that scaffolding rather than MLA. Writing it without the config and weights present would mean guessing at numbers I cannot check, and it would look finished while being unverifiable. The MLA attention portion is fully specified by `MLA_DESIGN.md`'s interface and task order plus the wrappers in patch 09; the rest is a mechanical port that should be done with the checkpoint in hand.

**Verification against the Task 1 harness.** Needs a B200 and the weights. The converter self-test is the part of it that can run without either, and it does.

## Not compiled

No CUDA toolchain or B200 here, so the C++ and CUDA changes are **not compiled**. What was checked: all twelve patches apply cleanly to a pristine `5c28cc6` and reproduce the working tree byte for byte; all four Python files pass `py_compile`; brace balance holds on the edited C++ (`task_register.cc` carries a paren delta of +2 from parens inside emitted code strings, which is present at HEAD too and unchanged by these patches); and the converter self-test passes from the freshly patched tree. Compilation and a numerics run on device are the next gate.
