# How a model decomposes into MPK operators, and how they execute

## Scope

`02-mpk-execution-flow/mpk_execution_flow_notes.md` traces one operator,
RMSNorm, end to end. This document extends that: the vocabulary MPK uses for
"operator" (four distinct things, easy to conflate), how an entire model —
not one operator — decomposes into the graph, and the full concrete
decomposition of one DeepSeek-Coder-V2-Lite decode layer, pulled directly
from the committed builder (`05-patches/15-deepseek_v2_lite_builder.py.patch`)
with every grid size and task count computed, not estimated. It closes with
the actual total: how many task instances one decode step of this model
schedules, from one CUDA launch.

## 1. Four things called "operator," kept separate

- **Kernel.** A `__device__` function that does math, e.g. `mla_rope_sm100`,
  `rms_norm_impl`. Written once, in a `.cuh` file, templated on compile-time
  constants. Model-agnostic.
- **Task type.** An enum value, e.g. `TASK_MLA_ROPE_SM100`, one per distinct
  *kind* of operator the runtime can dispatch. Declared in
  `runtime_header.h`. There are ~300 of these across all models MPK supports.
- **Task variant.** One specific *compiled instantiation* of a task type for
  a particular set of shapes and parameters. `register_task_variant`
  deduplicates by the generated C++ text: two calls that produce identical
  code share a variant id; two calls to the same kernel with different
  shapes get different variant ids under the same task type. Section 3 shows
  this concretely — one kernel, two call sites, two variants.
- **Task (instance).** One unit of scheduled work at runtime: a `TaskDesc`
  with real memory addresses, belonging to one (task type, variant) pair,
  occupying one slot in the task graph for one decode iteration.

A `grid_dim=(72,1,1)` operator call is *one* named operator, registered
*once*, producing *one* task type/variant — but it schedules *72* task
instances. That distinction is the whole of section 2.

## 2. Decomposition has two levels

**Level 1 — model to operator calls.** The model builder
(`DeepSeekV2LiteBuilder.build_layers`, `_build_attention`, `_build_moe_mlp`,
etc.) walks the network once, in Python, and for every mathematical step
calls one `self.mpk.*_layer(...)` method. This happens once, ahead of any
inference — it constructs the graph, it does not run the model.

**Level 2 — operator call to task instances.** Each call carries a
`grid_dim`, and `grid_dim.x * grid_dim.y * grid_dim.z` is how many parallel
task instances that one operator becomes. A `linear_layer` call with
`grid_dim=(72,1,1)` is one *named* matrix multiply in the model, and 72
*scheduled* units of work.

### The full decomposition of one Lite decode layer

Every row below is one call in the committed builder, with its exact
`grid_dim` and the task count that produces, at batch size 1 and a
4096-token cache (`S=4096`). Grid sizes for the linear layers are computed
from the actual helper functions (`grid_for_rmsnorm_linear_layer`,
`clamp_grid_to_linear_tile`), not estimated — see the arithmetic in
`05-patches/10-models_utils.py.patch`.

**Attention block** (`_build_attention`, every layer):

| step | `self.mpk.*` call | grid_dim | tasks |
|---|---|---|---|
| input layernorm | `rmsnorm_layer` | `(1,1,1)` | 1 |
| absorbed q_proj | `linear_layer` | `(72,1,1)` | 72 |
| rotate q's rope lanes | `mla_rope_layer` | `(1,1,1)` | 1 |
| kv_a_proj, latent | `linear_layer` | `(4,1,1)` | 4 |
| kv_a_proj, k_pe | `linear_layer` | `(1,1,1)` | 1 |
| kv_a_layernorm | `rmsnorm_layer` | `(1,1,1)` | 1 |
| rotate k_pe | `mla_rope_layer` | `(1,1,1)` | 1 |
| cache write + gather | `mla_kv_gather_layer` | `(1,1,1)` | 1 |
| split-K decode | `mla_mtp_decode_tp8_layer` | `(32,1,1)` | 32 |
| merge | `mla_mtp_decode_tp8_reduce_layer` | `(256,1,1)` | 256 |
| o_proj, fused, +residual | `linear_with_residual_layer` | `(16,1,1)` | 16 |
| **subtotal** | | | **386** |

**MLP block, MoE layers** (`_build_moe_mlp`, layers 1-26):

| step | call | grid_dim | tasks |
|---|---|---|---|
| post-attention layernorm | `rmsnorm_layer` | `(1,1,1)` | 1 |
| router gate | `linear_layer` | `(1,1,1)` | 1 |
| zero the accumulator | `tensor_init_layer` | `(1,1,1)` | 1 |
| route | `deepseek_v2_moe_router_layer` | `(1,1,1)` | 1 |
| expert up/gate GEMM | `moe_w13_linear_layer` | `(10,1,1)` | 10 |
| SiLU + multiply | `moe_silu_mul_layer` | `(1,8,1)` | 8 |
| expert down GEMM | `moe_w2_linear_layer` | `(8,1,1)` | 8 |
| weighted sum + residual | `moe_mul_sum_add_layer` | `(1,1,1)` | 1 |
| **subtotal** | | | **31** |

**MLP block, dense layer** (`_build_dense_mlp`, layer 0 only):

| step | call | grid_dim | tasks |
|---|---|---|---|
| post-attention layernorm | `rmsnorm_layer` | `(1,1,1)` | 1 |
| gate_up projection | `linear_layer` | `(96,1,1)` | 96 |
| SiLU + multiply | `silu_mul_layer` | `(76,1,1)` | 76 |
| down projection, +residual | `linear_with_residual_layer` | `(16,1,1)` | 16 |
| **subtotal** | | | **189** |

Layer 0: `386 + 189 = 575` tasks. Each of layers 1-26: `386 + 31 = 417`
tasks. **27 layers: `575 + 26*417 = 11,417` task instances.**

### One-time operators (`build_from_dict`, before and after the layer loop)

| step | call | grid_dim | tasks |
|---|---|---|---|
| token embedding lookup | `embed_layer` | `(1,1,1)` | 1 |
| final layernorm | `rmsnorm_layer` | `(1,1,1)` | 1 |
| lm_head projection | `linear_layer` | `(400,1,1)` | 400 |
| argmax, per-worker partial | `argmax_partial_layer` | `(num_workers,1,1)` | GPU-dependent |
| argmax, reduce | `argmax_reduce_layer` | `(1,1,1)` | 1 |

`num_workers` comes from `mi.get_configurations_from_gpu(rank)` at runtime —
it is a property of the physical GPU (SM count), not a model constant, so it
is not filled in here.

**Grand total, one decode step, batch size 1, 4096-token context:
`11,417 + 403 = 11,820` task instances, plus `num_workers` more for the
argmax partial step — from a single CUDA kernel launch.** That number is the
concrete meaning of "decomposition": one forward pass of one 27-layer model
is not one CUDA call, or even 27, it is on the order of twelve thousand
independent, differently-shaped units of scheduled work, each with its own
generated code path selected at runtime by an integer comparison.

## 3. Registration: one operator call becomes generated CUDA text, twice

Section 2 counted *how many* task instances each call produces. This section
is about what happens once, at registration time, to decide *what code* a
task instance runs. `register_mla_rope_sm100_task`
(`06-task_register.cc.patch`) is a good worked example because the same
kernel is called from two different places in the builder with different
arguments, which is exactly what produces two separate task variants under
one task type.

The Python side (`_build_attention`, two calls, same method, different
`rope_params`):

```python
# rotating the query's rope lanes — 16 heads, embedded in a wider row
mpk.mla_rope_layer(
    input=self.q_nope_pe, ..., output=self.q_nope_pe,
    rope_params=(64, 16, 9216, 576, 512), grid_dim=(1,1,1), ...)

# rotating k_pe — one shared vector, its own dense row
mpk.mla_rope_layer(
    input=self.k_pe_out, ..., output=self.k_pe_out,
    rope_params=(64, 1, 128, 0, 0), grid_dim=(1,1,1), ...)
```

`rope_params` is `(rope_dim, num_heads, row_stride, head_stride,
elem_offset)`. Both calls reach the same registration function,
`register_mla_rope_sm100_task`, which reads those five integers out of
`params` and writes them as literal numbers into the generated C++ — not as
runtime arguments, as text substituted into the source before it is ever
compiled. The two calls produce two different strings:

```cpp
// variant for the q_rope call (num_heads=16, row_stride=9216, head_stride=576, elem_offset=512)
{
  int bi_ = task_desc->task_metadata.request_id;
  ...
  auto *in_ptr_  = static_cast<const nv_bfloat16*>(task_desc->input_ptrs[0])  + (size_t)qo_fp_ * 9216;
  auto *out_ptr_ = static_cast<nv_bfloat16*>(task_desc->output_ptrs[0]) + (size_t)qo_fp_ * 9216;
  if (q_len_ > 0) {
    kernel::mla_rope_sm100<nv_bfloat16, 64>(
        in_ptr_, task_desc->input_ptrs[1], task_desc->input_ptrs[2], out_ptr_,
        q_len_, 16, pos_base_, 9216, 576, 512);
  }
}
```

```cpp
// variant for the k_pe call (num_heads=1, row_stride=128, head_stride=0, elem_offset=0)
{
  int bi_ = task_desc->task_metadata.request_id;
  ...
  auto *in_ptr_  = static_cast<const nv_bfloat16*>(task_desc->input_ptrs[0])  + (size_t)qo_fp_ * 128;
  auto *out_ptr_ = static_cast<nv_bfloat16*>(task_desc->output_ptrs[0]) + (size_t)qo_fp_ * 128;
  if (q_len_ > 0) {
    kernel::mla_rope_sm100<nv_bfloat16, 64>(
        in_ptr_, task_desc->input_ptrs[1], task_desc->input_ptrs[2], out_ptr_,
        q_len_, 1, pos_base_, 128, 0, 0);
  }
}
```

Same kernel (`mla_rope_sm100<nv_bfloat16, 64>`), same task type
(`TASK_MLA_ROPE_SM100`), two different generated bodies because the literal
numbers differ — `register_task_variant` sees two different strings and
assigns two different variant ids. At runtime, dispatch on `(task_type,
variant_id)` picks the right one; the kernel itself never branches on shape,
because there is no shape left to branch on by the time it runs, it was
baked into the text at registration.

The parts that stay symbolic in both variants — `task_desc->input_ptrs[0]`,
`bi_`, `qo_fp_` — are exactly the parts that can only be known once a real
request is in flight. Shapes are resolved when the graph is built. Addresses
and per-request lengths are resolved when a task actually runs.

## 4. From many generated strings to one dispatcher, one binary

Once every operator call in the whole model has gone through step 3, one
pass (`generate_task_graph`, traced in full in `02-mpk-execution-flow/`)
concatenates every generated variant into a single `_execute_task`
function — one large `if (task_type == X && variant_id == Y) { ...
} else if (...)` chain — appends the fixed Python-extension glue, writes the
result to one `.cu` file, and hands it to `nvcc` once. One `.so` comes out.
There is exactly one `<<<...>>>` launch in the whole system, described fully
in that document; nothing here changes about it. The one new fact this
document adds is the scale gap: `_execute_task` contains one branch per
distinct (task type, variant) pair the builder's calls produce — bounded by
how many genuinely different shapes appear in the model, and shrunk further
by `register_task_variant`'s string-level dedup (two calls that happen to
produce identical generated code, e.g. two linear layers with the same
batch size, output width and reduction width, collapse onto one branch) —
which is a small, fixed number of branches compared to the ~12,000 task
*instances* section 2 counted. An instance is cheap runtime dispatch into a
branch that already exists at compile time, not separately generated code;
the exact branch count depends on the pre-existing `linear`/`rmsnorm`
registration functions' dedup keys, which this document does not have
source access to re-derive precisely in this environment, so it is left
qualitative rather than given a specific number it cannot back.

## 5. Runtime scheduling, with this model's numbers

No task graph is walked at runtime. Every dependency is an atomic counter
(`EventDesc.num_triggers`) that a completed task decrements; hitting zero
releases a task-id range onto worker queues. Restated concretely for one
attention block:

```
rope(q)     [1 task]  \
rope(k_pe)  [1 task]   >  all 3 must finish  ->  releases decode's 32 tasks
gather      [1 task]  /
                                 all 32 decode tasks finish  ->  releases merge's 256 tasks
                                 all 256 merge tasks finish  ->  releases o_proj's 16 tasks
```

The event for "start decode" has `num_triggers = 3`. The event for "start
merge" has `num_triggers = 32`. Neither is a graph edge walked at runtime;
both are integers, decremented by whichever worker block happens to finish
the relevant task, checked once per decrement. A worker that finishes task
17 of the 32 decode tasks does not know or care which other 31 workers are
doing decode work — it decrements the counter and moves to its next queued
task, whatever operator that happens to belong to.

`TaskId` encodes `(iteration << 32) | position`. The ~11,820-task graph
above is built once; generating the next token replays the same positions
under the next iteration number, so nothing is rebuilt or re-registered per
token. Decomposition (sections 1-3) happens once, at graph-construction
time, in Python, before any inference. Execution (sections 4-5) happens
every decode step, entirely inside the one persistent kernel, with the CPU
issuing no further calls.
