# DeepSeek-Coder-V2-Lite MLA on Mirage Persistent Kernel

Porting DeepSeek-Coder-V2-Lite-Instruct's Multi-head Latent Attention to the
Mirage Persistent Kernel (MPK) on B200 / SM100.

This directory holds the analysis phase. No kernel work has been done yet.

## Contents

| | What | Deliverable |
|---|---|---|
| `01-reference/` | PyTorch/HuggingFace decode reference and the BF16 tolerance it establishes | `mla_decode_reference.py`, `TOLERANCE.md` |
| `02-mpk-execution-flow/` | How one MPK operator is represented and executed, traced through RMSNorm | `mpk_execution_flow_notes.md` |
| `03-mla-audit/` | Audit of Mirage's existing SM100 MLA implementation, with the reuse / adapt / new table | `MLA_AUDIT.md` |

Read them in order. The audit assumes the execution-flow notes, and its
validation plan assumes the reference harness.

## 01: reference and tolerance

Builds a prefill of N tokens into a compressed KV cache, then decodes one token,
and runs the whole thing twice: once in float32, once in bfloat16. The gap
between the two is the BF16 error floor any kernel implementation has to be
allowed.

```bash
pip install "transformers==5.16.1" torch
cd 01-reference
python mla_decode_reference.py --seed 1234
```

Cache lengths 16, 128, 1000 and 1024. 1000 is deliberately not page-aligned
against the 128-token page size.

Before measuring anything, the harness checks itself: the cached decode is
compared against a cacheless recompute of the same position in float32. That
agrees to 1.79e-07 or better at every length, which is what makes the bf16
numbers meaningful rather than a measurement of a bug.

Recommended gate, from an 8-seed sweep (full tables in `TOLERANCE.md`):

```python
torch.testing.assert_close(mirage_out, ref_out, rtol=1e-2, atol=2.5e-3)   # layer output
```

`reference_data/*.pt` are the captured latent cache, RoPE cache, query tensors
and attention output. They are ~41 MB and deterministic from the seed, so they
are regenerated rather than tracked. The measured numbers themselves are kept:
`tolerance.json` and `seed_sweep.json`.

## 02: MPK execution flow

Traces RMSNorm from the Python declaration, through the C++ registration that
turns it into a string of CUDA source, through the pass that glues every
operator's generated source into one dispatcher, to the persistent kernel that
executes it.

The two things worth carrying into the audit: `grid_dim` is a task count and not
a launch grid, because there is exactly one kernel launch in the whole system;
and ordering between operators is event counters, not a graph walk.

## 03: MLA audit

Audits the existing DeepSeek-V3 MLA path against what Coder-V2-Lite needs.
Part 1 covers the runtime and call chain, Part 2 the component findings, Part 3
the reuse / adapt / new table, Part 4 what still needs hardware, Part 5 the
corrections to an earlier pass.

Headline results:

- **No new CUDA kernel is required.** 11 reuse, 7 adapt, 3 new; all three new
  items sit above the kernel layer. In absorbed form both models share
  `D_K = 576` and `D_V = 512`, so the tensor-core kernels need no new shape
  support.
- **`mla_mtp_decode_tp8_sm100.cuh` is already a 16-head MLA kernel.** `NUM_HEADS
  = 16`, `D_K = 576`, `D_V = 512`, no NVSHMEM and no rank id anywhere in it. The
  TP8 name only reflects V3's 128 heads over 8 ranks. Its head count is
  Coder-V2-Lite's total head count, so it is the base to build on rather than
  the TP=1 path.
- **RoPE is absent from the MPK MLA path.** `rope_cos` and `rope_sin` are
  precomputed and attached but never read; no registered MLA task applies
  rotation; no MLA kernel signature takes cos or sin. This is the largest single
  piece of new work.
- **The softmax scale needs one constant changed in six places.**
  `mscale_all_dim` goes 1.0 to 0.707, so the baked-in scale goes 0.1352337789
  to 0.1147213868, which matches HuggingFace for Coder-V2-Lite exactly.

Suggested order of work is Part 6.

## Status

Analysis complete. Nothing here modifies Mirage. Next step is the softmax
constant, then a Coder-V2-Lite builder and weight converter.
