# Audit of Mirage's existing MLA implementation

Repository: `mirage`, branch `mpk`, HEAD `5c28cc6`.
Reference implementation audited: DeepSeek-V3 MLA on SM100 (B200).
Target model: DeepSeek-Coder-V2-Lite-Instruct.

Every claim cites `file:line`. Line numbers are from the commit above.

This document has two jobs. Part 1 explains how an MLA operator actually exists
and runs inside MPK, because the audit findings in Part 2 only make sense once
that is clear. Part 3 is the reuse / adapt / new table. Part 4 lists what still
needs hardware to settle, and Part 5 corrects three things I got wrong on a
first pass.

---

# Part 1. How an MLA operator lives and runs

## 1.1 Five representations of the same operator

An MPK operator is not one thing. It exists in five forms, and confusion about
which form you are looking at is the main source of pain in this codebase.

| Form | Lives in | Created when |
|---|---|---|
| A Python method call | `persistent_kernel.py` | build |
| A `KNCustomizedOp` in the kernel graph | `src/kernel/graph.cc` | build |
| A **string of CUDA source** | `src/kernel/task_register.cc` | build |
| A JSON record plus a `TaskDesc` struct | generated loader | init |
| A device function invocation | `tasks/blackwell/mla_*.cuh` | every step |

The third one is the one that surprises people. `register_mla_mtp_decode_sm100_task`
(`task_register.cc:4126`) does not compute anything. It builds a string:

```cpp
code.e("  kernel::mla_mtp_decode_sm100_task_impl<false>(");
code.e("    static_cast<nv_bfloat16*>(task_desc->output_ptrs[0]),"); // Oa
...
code.e("    $f,", _sm);   // the softmax scale, baked in as a literal
```

`code.e` is a printf-like emitter (`transpiler/utils.h:137`) where `$` is the
substitution marker. The returned `variant_id` indexes into a table of these
strings. Later, `print_task_graph` pastes every registered variant into one
generated `_execute_task` function (`runtime.cc:1876-1893`):

```cpp
code.e("__device__ __forceinline__");
code.e("void _execute_task(TaskDesc const* task_desc,");
code.e("                   RuntimeConfig const &runtime_config) {");
for (auto const &task : task_register->all_task_variants) {
  for (size_t variant_id = 0; ...) {
    code.e("$ (task_desc->task_type == $ && task_desc->variant_id == $) {",
           cond, task_type_to_name[task.first], variant_id);
    code.e("$", task.second[variant_id]);   // <- the emitted string
    code.e("}");
  }
}
```

So the whole model becomes one `if / else if` chain over `(task_type, variant_id)`,
compiled once by nvcc. That is why anything shape-dependent that you want cheap
has to be a template argument or a baked literal, and anything genuinely dynamic
has to be read from `runtime_config` inside the emitted body.

## 1.2 The five phases

**Phase A, build (Python).** `builder.py` walks the model and calls methods like
`mpk.mla_kv_gather_layer(...)`. Each such method (`persistent_kernel.py:1290`
for gather, `:1460` for MTP decode, `:1490` for MTP reduce) does three things:

```python
tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
tb_graph.new_input(q_input, (-1, -1, -1), -1, True)   # partition map
...
self.kn_graph.customized([...], tb_graph)
self.kn_graph.register_task(tb_graph, "mla_mtp_decode_sm100", params)
```

`register_task` (`graph.cc:439`) grabs `operators.back()`, which is the op that
`customized()` just appended, dispatches on the name string, and records:

```cpp
task_config[op] = std::make_tuple(2, 2, TASK_MLA_MTP_DECODE_SM100, variant_id);
//                                 ^inputs ^outputs
```

The full MLA name table is `graph.cc:740-839`. Fourteen names, and it is worth
reading the tuple for each because the input/output split is positional and not
obvious. `mla_kv_gather_sm100` is `(4, 0)`: even the destination buffer
`contiguous_kv` is passed as an *input*, and the registration reaches it as
`task_desc->input_ptrs[3]` (`task_register.cc:4618`).

**Phase B, codegen (C++).** `generate_task_graph` (`runtime.cc:1906`) expands
each op's `grid_dim` into one `FullTaskDesc` per block. That expansion is
`build_tasks_bid_lex` (`runtime.cc:315`), a triple loop over `bid.x/y/z` in
lexicographic order. Inside it, each task type stamps its own meaning onto the
`task_metadata` union:

```cpp
// runtime.cc:393-398
if (task_type == TASK_MLA_MTP_DECODE_SM100) {
  task.task_metadata.kv_idx = bid.x;            // si (split_idx)
  task.task_metadata.request_id = bid.y;        // gi (head_group)
  task.task_metadata.merge_task_offset = bid.z; // batch
}
```

There is no universal convention. `TASK_MLA_DECODE_SM100` uses `request_id` for
batch and `kv_idx` for split (`:363-367`); the MTP variants use `request_id` for
head group; the TP variants pack `gi*sk+si` into `kv_idx` (`:408-413`). If you
add a task you must pick an assignment here and match it in the registration.

Per-task tensor descriptors come from the STensor, not the DTensor:

```cpp
// runtime.cc:278-289
tb::STensor stensor = tb_op->output_tensors[0];
desc.num_dims = stensor.num_dims;
for (int d = stensor.num_dims - 1; d >= 0; d--) {
  desc.dim[d] = stensor.dim[d];
  desc.stride[d] = dt.stride[d];
}
```

and the STensor is the DTensor with each partitioned dimension divided by the
corresponding grid extent (`threadblock/input_loader.cc:80-102`):

```cpp
for (int i = 0; i < tensor.num_dims; i++) tensor.dim[i] = dtensor.dim[i];
...
if (dim_idx >= 0) tensor.dim[dim_idx] /= dim_div;
```

**A partition map entry of `-1` means "do not divide", so the STensor keeps the
full DTensor shape.** Every MLA decode and reduce layer passes `(-1, -1, -1)`
for all inputs, so every MLA task sees the whole tensor and does its own offset
arithmetic from `task_metadata`. This matters in 2.9.

Phase B ends by emitting the `_execute_task` switch and serialising the task
graph to JSON.

**Phase C, compile.** nvcc compiles the generated file. Page size arrives as a
macro: `flags = flags + [f"-DMPK_PAGE_SIZE={mpk.page_size}"]`
(`persistent_kernel.py:260`). The demo default is 128 (`demo.py:61`).

**Phase D, init (host, once).** The generated loader reads the JSON back and
builds `TaskDesc` objects. For MLA it then builds TMA descriptors on the host
(`runtime.cc:1174-1180`):

```cpp
code.e("if (task.at(\"task_type\") == TASK_MLA_DECODE_SM100 || "
       "task.at(\"task_type\") == TASK_MLA_MTP_DECODE_SM100 || ...) {");
code.e("create_tma_desc_by_task(task_desc);");
```

The explicit list exists because MLA task IDs sit above
`TASK_SM100_TMA_END_TASK`, so the generic range check misses them.
`create_tma_desc_by_task` (`tma.cuh:1465`) picks which inputs get descriptors,
`create_tma_desc_for_tensor` (`:1440`) calls `cuTensorMapEncodeTiled`,
`cudaMalloc`s the 128-byte descriptor, copies it to device, and stores the
pointer in `tensor_desc.tma_desc_ptrs[...]`. The registration then reads it as
`task_desc->input_tma_desc_ptrs[0][0]`.

**The descriptor is built once, from the JSON dims, and never rebuilt.** Shape
is frozen here.

**Phase E, steady state.** One launch, sized by SM count. Each worker block runs
the loop at `persistent_kernel.cuh:857`:

1. Pull TaskIds from its queue when the local buffer empties (`:860-925`).
2. Thread 0 spins until the task's `dependent_event` counter reaches
   `num_triggers * iteration` (`:930-960`).
3. `_execute_task(task_desc, config)` (`:993`).
4. Thread 0 does `atom_add_release_gpu_u64(&config.all_event_counters[...], 1)`
   on `trigger_event` (`:1006`).

A `TaskId` is `(iteration << 32) | position`, which is how the same static graph
replays every decode step without rebuilding.

Sequence length is the one thing that genuinely varies per step, and it is read
inside the emitted body, not from a shape:

```cpp
// task_register.cc:4148-4150
int kv_len_ = (lp_ - fp_ - 1) * MPK_PAGE_SIZE
            + runtime_config.paged_kv_last_page_len_buffer[bi_];
```

## 1.3 The three tasks of one attention layer

For single-GPU decode, `_build_mla_attention_layer` (`builder.py:563-792`)
registers, per layer, in order:

```
q_a_proj -> q_a_layernorm -> q_b_proj(absorbed)     [Q side]
kv_a_proj(split) -> kv_a_layernorm on c_latent      [KV side]
mla_kv_gather_layer                                  builder.py:733
mla_mtp_decode_layer                                 builder.py:768
mla_mtp_reduce_layer                                 builder.py:772
o_proj (V un-absorption fused in)                    builder.py:789
```

Concrete task counts for Coder-V2-Lite at `mbr=1`, `mbt=1`, `max_seq_length=4096`:

| Task | grid_dim | count |
|---|---|---|
| gather | `(mbr, 1, 1)` | 1 |
| decode | `(num_splits, num_head_groups, mbr)` = `(32, 1, 1)` | 32 |
| reduce | `(D_V/rd_dv, num_head_groups, mbr)` = `(256, 1, 1)` | 256 |

289 tasks per layer per decode step, 7803 across 27 layers. The reduce dominates
the task count because `rd_dv = 2` gives one task per two output columns
(`persistent_kernel.py:1505`, with a TODO acknowledging this).

Ordering between the three is not expressed as a DAG walk. It comes from the
operator sequence plus data edges, turned into `EventDesc{num_triggers,
first_task_id, last_task_id}` records (`runtime.cc:98-161`). With `(-1,-1,-1)`
partition maps there is no sub-range overlap to exploit, so each stage becomes a
full barrier against the previous one: all 32 decode tasks must finish before
any of the 256 reduce tasks start.

---

# Part 2. Component-by-component findings

## 2.1 Cache layout

One combined BF16 tensor per layer, allocated by the driver:

```python
# demo/deepseek_v3/demo.py:298-303
ckv_kpe_cache = torch.zeros(
    (num_layers, args.max_num_pages, args.page_size, ckv_kpe_dim),  # 576
    dtype=torch.bfloat16, device="cuda")
```

`ckv_kpe_dim = kv_lora_rank + qk_rope_head_dim` is read from config
(`demo.py:161-162`), not hardcoded. Each row is `[c_latent(512) | k_pe(64)]`.
The gather kernel writes the two halves into the one row:

```cpp
// mla_kv_cache_gather_sm100.cuh:88-105
T *dst = paged_cache + (page_idx * PAGE_SIZE + pos_in_page) * D_K;
for (int d = tid * 8; d < D_V; d += NUM_THREADS * 8)          // latent at 0
  *reinterpret_cast<uint4 *>(dst + d) = ...;
for (int d = tid * 8; d < ROPE_DIM; d += NUM_THREADS * 8)      // rope at D_V
  *reinterpret_cast<uint4 *>(dst + D_V + d) = ...;
```

`uint4` moves 8 bf16 at a time, which is why 512 and 64 both being multiples of
8 matters.

**Coder-V2-Lite.** Identical row width. 1152 bytes per token per layer, 31104
bytes per token across 27 layers, so a 4096-token context costs about 127 MB per
request. Nothing here is head-count or hidden-size dependent. **Reuse.**

## 2.2 Paging scheme

Four meta buffers, allocated in `demo.py:284-294` and handed to MPK through
`meta_tensors` (`demo.py:322-333`):

- `qo_indptr_buffer`: prefix sums over new tokens per request
- `paged_kv_indptr_buffer`: prefix sums over pages per request
- `paged_kv_indices_buffer`: the page table itself
- `paged_kv_last_page_len_buffer`: fill level of each request's final page

The gather kernel is the only place page indirection is resolved:

```cpp
// mla_kv_cache_gather_sm100.cuh:64-70
int const first_page_pos = paged_kv_indptr_buffer_ptr[request_id];
int const last_page_pos  = paged_kv_indptr_buffer_ptr[request_id + 1];
int const num_pages      = last_page_pos - first_page_pos;
int const last_page_len  = paged_kv_last_page_len_buffer_ptr[request_id];
int const seq_len = (num_pages - 1) * PAGE_SIZE + last_page_len;
```

It then does two jobs. Step 1 appends the new token's latent and rope into the
right page slot. Step 2 copies the entire logical sequence into a dense
`[seq_len, 576]` buffer, flattening the page table away
(`mla_kv_cache_gather_sm100.cuh:112-150`). The step-2 loop is worth reading:
it flattens `(seq_pos, d)` into one index space and batches four `uint4` loads
before four stores, with a comment recording a measured 2.5x speedup over the
naive two-level loop.

Everything downstream reads that dense buffer. **The tensor-core kernel never
sees a page.** That single design choice is why paging costs nothing in the
port.

The kernel is already fully parameterised:

```cpp
// mla_kv_cache_gather_sm100.cuh:36-40
template <int D_K, int D_V, int PAGE_SIZE, int K_PE_ROW_STRIDE = D_K - D_V>
```

and `mla_kv_gather_layer` passes `(qk_head_dim, v_head_dim, page_size)` from
config (`persistent_kernel.py:1300-1301`, `builder.py:733-742`).

One coupling to record: the registration overrides the default fourth template
argument:

```cpp
// task_register.cc:4600-4602
// k_pe_out is allocated with a padded row stride of 128 (real ROPE dim is
// 64). Slice the per-request token window before appending/gathering.
constexpr int k_pe_row_stride = 128;
```

This is correct as written, and it exists because the builder pads `k_pe_out` to
`[mbt, 128]` (`builder.py:301-307`) to satisfy the FP8 GEMM's 128-row minimum.
If a BF16 build drops that padding, this constant must drop to 64 in the same
change. Two files, one invariant.

**Coder-V2-Lite.** Page size is model-independent. Task 1 already exercised
`PAGE_SIZE=128` including a non-aligned length of 1000. **Reuse**, with the
`k_pe_row_stride` coupling noted.

## 2.3 q_nope / q_rope handling

After absorption, Q is one fused row per head. The builder allocates it flat:

```python
# builder.py:270-274
self.q_nope_pe = self.mpk.new_tensor(
    dims=(mbt, self.num_local_q_heads * self.qk_head_dim),  # [mbt, H*576]
    dtype=bfloat16, name="q_nope_pe", io_category="cuda_tensor")
```

The nope/rope split is positional only. The decode kernel never separates them:
QK is a single 576-wide dot done as `K_ITERS = D_K / BK = 9` chunks of 64
(`mla_mtp_decode_sm100.cuh:44`, loop at `:220-256`). The rope lane rides along as
the ninth chunk.

The chunked-prefill kernel is the exception. It wants `q_nope [S,H,512]` and
`q_pe [S,H,64]` as separate tensors (`persistent_kernel.py:1402-1412`), which is
why the dual-dispatch build produces both forms (`builder.py:603-616`).

### RoPE is absent from the MPK MLA path

This is the largest finding and I checked it four ways.

The builder does precompute tables:

```python
# builder.py:208-230
def _precompute_rope_embeddings(self):
    rope_dim = QK_ROPE_HEAD_DIM  # 64
    theta = 10000.0
    half = rope_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    angles = torch.outer(positions, freqs)
    self._rope_cos_buf = torch.cat([angles.cos(), angles.cos()], dim=-1)...
    self._rope_sin_buf = torch.cat([-angles.sin(), angles.sin()], dim=-1)...
    self.cos_pos_embed = self.mpk.attach_input(..., name="rope_cos")
    self.sin_pos_embed = self.mpk.attach_input(..., name="rope_sin")
```

and calls it (`builder.py:2151`). But:

1. `grep -n "cos_pos_embed\|sin_pos_embed" builder.py` returns exactly two hits,
   lines 226 and 228, the assignments themselves. Nothing reads them. Compare
   `models/qwen3/builder.py:369-370`, which passes them into the attention
   layer, and `models/dflash/builder.py:261`, which calls
   `dflash_norm_rope_layer`.
2. None of the fourteen MLA task names in `graph.cc:740-839` is a rotary task.
   The only rope task in the tree is `dflash_norm_rope` (`graph.cc:462`).
3. No MLA kernel signature accepts a cos or sin pointer. Checked all twelve
   `mla_*.cuh` files.
4. Reading `_build_mla_attention_layer` end to end (`builder.py:563-792`), the
   sequence is q_a_proj, q_a_layernorm, q_b_proj, kv_a_proj, kv_a_layernorm,
   gather, decode, reduce, o_proj. There is no rotation step anywhere between
   the projections and the gather.

Two further problems with the tables even if they were wired:

- `cat([cos, cos])` with `cat([-sin, sin])` encodes **half-split** rotation
  (`out[i] = x[i]*cos[i] + x[(i+32)%64]*sin_buf[i]`). DeepSeek V2 and V3 rotate
  **interleaved pairs**, via the `view(b,h,s,d//2,2).transpose(4,3)` reshape
  inside `apply_rotary_pos_emb`.
- `theta = 10000.0` with no YaRN correction, but both models set
  `rope_scaling.type = "yarn"`, `factor = 40`,
  `original_max_position_embeddings = 4096`.

**Coder-V2-Lite.** This is a **new** build, not an adaptation. The cheapest
correct route is to fold both the interleave permutation and the YaRN frequency
ramp into the precomputed tables at load time, so the on-device kernel only ever
performs plain half-split rotation. Then a rotation task has to be added to the
graph between `kv_a_layernorm` and `mla_kv_gather_layer` for k_pe, and after
`q_b_proj` for the rope lane of q. Validate the k_pe cache against the Task 1
capture before touching attention at all.

## 2.4 Latent-space attention: which kernel actually runs

There are twelve `mla_*.cuh` files. Only some are live.

- `mla_decode_sm100.cuh` defines `mla_decode_sm100_task_impl`, but
  `register_mla_decode_sm100_task` calls **`mla_mtp_decode_sm100_task_impl<false>`**
  instead (`task_register.cc:3896`). So that file's device function is not the
  live TP=1 decode.
- `mla_dispatch_sm100.cuh` is included by `task_header.cuh:39`, but
  `mla_decode_dispatch` has no callers anywhere in the tree. Its
  `static_assert(mla_always_false<NUM_HEADS>::value, "unsupported config")` and
  its `template <> ... mla_decode_dispatch<128, 576, 512>` specialisation
  therefore never fire. **It is not a barrier to a 16-head port**, despite
  reading like one.
- `mla_mtp_decode_sm100.cuh` holds both the live TP=1 decode
  (`mla_mtp_decode_sm100_task_impl`, `:79`) and its merge
  (`mla_mtp_reduce_sm100_task_impl`, `:678`).
- `mla_mtp_decode_tp{2,4,8}_sm100.cuh` hold self-contained 64 / 32 / 16-head
  variants with their own merges.

### The TP=1 kernel

Constants (`mla_mtp_decode_sm100.cuh:38-57`):

```cpp
static constexpr int NUM_HEADS = 128;
static constexpr int D_K = 576;
static constexpr int D_V = 512;
static constexpr int TILE_S = 128;   // KV tokens per split
static constexpr int BK = 64;        // 128B swizzle tile width
static constexpr int K_ITERS = D_K / BK;   // 9
static constexpr int V_CHUNKS = D_V / BK;  // 8
static constexpr int TB = 128;             // threads the kernel actually uses
static constexpr int TILE_BYTES = 128 * BK * 2;              // 16384
static constexpr int MTP_SMEM_SIZE = NUM_QK_STAGES * 2 * TILE_BYTES; // 160 KB
static constexpr int MAX_SK = 32;    // merge kernel's split ceiling
```

Shape of the work. The tcgen05 MMA has a fixed M of 128, imposed by the tmem
addressing `taddr + (tid << 16) + c` with one M row per thread across 128
threads (`:176-199` for the QK read-back, `:640-655` for the epilogue). Those M
rows carry `Q_LEN * hpb` real queries, where

```cpp
// mla_mtp_decode_sm100.cuh:124
int const hpb = local_num_heads / num_head_groups;
```

Structure of one split. Warp 0 issues TMA loads, warp 1 issues MMAs, and they
hand off through mbarriers:

```cpp
// :227-246  producer side, per K chunk
mbar_tx(tma_bar + stage * 8, TILE_BYTES + hpb_bytes * Q_LEN);
asm volatile("cp.async.bulk.tensor.3d..." [k_stage], [KV_tm, {0, bi*kv_len+kvs, ki}] ...);
for (int q = 0; q < Q_LEN; q++) {
  int global_row = bi * Q_LEN * local_num_heads + q * local_num_heads + gi * hpb;
  asm volatile("cp.async.bulk.tensor.3d..." [q_stage + q*hpb_bytes], [Q_tm, {0, global_row, ki}] ...);
}
```

`mbar_tx` declares how many bytes the barrier should wait for. The two TMA
instructions then deliver against that count. **The declared count and the
descriptor box geometry must agree exactly**, or the barrier never flips. Keep
this in mind for 2.9.

Then softmax runs in two passes over the score tile held in tmem (max, then
exp-and-write-P), the P tile goes back to SMEM in swizzled bf16
(`:427-437`), and PV runs as eight 64-column chunks accumulating into the same
tmem allocation. Online-softmax rescaling across splits happens at `:461-497`
and `:604-620`.

Masking of unused M rows:

```cpp
// :304-315
int q_idx = tid / hpb;
int causal_limit = kv_len;
if (Q_LEN > 1) causal_limit = kv_len - Q_LEN + q_idx + 1;
int effective_len = min(tlen, causal_limit - kvs);
if (effective_len < 0) effective_len = 0;
if (q_idx >= Q_LEN) effective_len = 0;
```

With 16 heads and `Q_LEN = 1`, `hpb = 16`, so `q_idx = tid/16` runs 0..7 and
threads 16..127 get `effective_len = 0`, which forces `e = 0.0f` in pass two and
contributes nothing to P or PV. Stale Q rows in SMEM are harmless. **Correct at
16 heads, 12.5% of the MMA rows useful.**

Whether that matters: per split the kernel moves a 128-token KV tile of
`128 * 576 * 2 = 147456` bytes regardless of head count, plus Q of
`hpb * 576 * 2`, so 18432 bytes at 16 heads against 147456 at 128 heads. Bytes
drop 1.8x while MMA work stays flat at roughly 35.7 MFLOP per split. Decode is
bandwidth-bound here, so the idle rows cost far less than 8x in wall clock. Not
a blocker, and not worth fixing before correct output exists.

Thread-count guard. MPK workers are 256 threads, the kernel uses 128:

```cpp
// :96-98
// MPK workers have 256 threads but MLA kernel uses 128.
// Cannot return early — must participate in all __syncthreads().
bool const active = (tid < TB);
```

so the upper half is fenced out of every tmem and P-SMEM access by `if (active)`
rather than returning.

### The softmax scale

Not a runtime value. It is folded into the emitted string:

```cpp
// task_register.cc:4171-4174 (identical at 3913, 4927, 5014, 5107;
//                             same expression under a different name at 4019)
float const _mscale = 0.1f * 1.0f * logf(40.0f) + 1.0f;
float const _sm = (1.0f / sqrtf(192.0f)) * _mscale * _mscale;
code.e("    $f,", _sm);
```

The literal `1.0f` is `mscale_all_dim`, `40` is the YaRN `factor`, and `192` is
`qk_nope_head_dim + qk_rope_head_dim`, the pre-absorption dot dimension. 192 is
correct and stays 192 for Coder-V2-Lite; only the mscale changes. Six sites in
total. A seventh, `register_mla_prefill_tp8_sm100_task` at `task_register.cc:4102`,
uses bare `1.0f / sqrtf(192.0f)` with no mscale factor, which matches neither
model and is inconsistent with the other six.

```
mscale_all_dim = 1.000 -> _mscale = 1.3688879 -> _sm = 0.1352337789   (V3)
mscale_all_dim = 0.707 -> _mscale = 1.2608036 -> _sm = 0.1147213868   (Lite)
```

The second matches HuggingFace `DeepseekV2Attention.softmax_scale` for
Coder-V2-Lite exactly. Ratio 0.848. Getting it wrong does not crash; it silently
sharpens every attention distribution.

### The head count is not actually plumbed

`local_num_heads` is the last parameter and it is **defaulted**:

```cpp
// mla_mtp_decode_sm100.cuh:86-91
                                   int num_head_groups,
                                   int Q_LEN,
                                   int gi, int si, int bi,
                                   int local_num_heads = mla_mtp::NUM_HEADS) {
```

Counting the arguments the registration actually emits
(`task_register.cc:4157-4183`): Q_tm, KV_tm, Oa, La, ss, kv_len_, num_splits,
num_head_groups, q_len_rt_, request_id, kv_idx, bi_. That is twelve. The
thirteenth is never supplied, so **`local_num_heads` is always 128 in the MPK
path.** The same is true of the merge (`task_register.cc:4207-4218`, nine
arguments, default taken).

The kernel is head-count agnostic in its body. The wiring is not. Adding the
thirteenth argument, and a `num_heads` entry in `params`, is the actual change.

The Python side hardcodes it too:

```python
# persistent_kernel.py:1467-1472
hpb = 128 // q_len
while 128 % hpb != 0:
    hpb -= 1
num_head_groups = 128 // hpb
```

For `q_len = 1` this yields `num_head_groups = 1`, which happens to be right for
any head count. For `q_len = 2` it yields 2, where 1 would suffice at 16 heads.
`mla_mtp_reduce_layer` repeats the same block plus `d_v = 512`
(`:1497-1507`), and `builder.py:358-362` repeats it again to size the partial
buffers.

## 2.5 The TP=8 kernel is a 16-head MLA implementation

This is the finding that changes the plan.

```cpp
// mla_mtp_decode_tp8_sm100.cuh:26-34
static constexpr int NUM_HEADS = 16;
static constexpr int D_K = 576;
static constexpr int D_V = 512;
static constexpr int TILE_S = 128;
static constexpr int BK = 64;
```

and inside the kernel, `int const hpb = NUM_HEADS;` (`:163`). The name refers
only to the fact that V3's 128 heads over 8 ranks gives 16 per rank. There is no
NVSHMEM, no rank id, no cross-GPU communication anywhere in the file. It is a
single-block attention kernel whose head count happens to be **exactly
Coder-V2-Lite's total head count.**

It differs from the TP=1 kernel in four ways that all favour it:

**1. Its Q TMA descriptor handles the flat tensor.**

```cpp
// tma.cuh:1302-1311
// Q: may be flat [mbt, num_heads*D_K]; reinterpret as [B*Q*heads, D_K]
constexpr int D_K = 576;
int total_elements = tensor_desc.dim[0] * tensor_desc.dim[1];
int total_rows = total_elements / D_K;
int k_iters = D_K / BK;
uint64_t gd[3] = {(uint64_t)BK, (uint64_t)total_rows, (uint64_t)k_iters};
uint64_t gs[2] = {(uint64_t)D_K * 2, (uint64_t)BK * 2};
uint32_t bd[3] = {(uint32_t)BK, (uint32_t)num_heads, 1};
```

with `num_heads` selected from the task type (`:1298-1301`), 16 for TP8. The
TP=1 branch does not do this. See 2.9.

**2. It can return early.** It uses a named barrier over the 128 active threads
rather than `__syncthreads()`:

```cpp
// mla_mtp_decode_tp8_sm100.cuh:24
#define MLA_TP_SYNC_ACTIVE() asm volatile("bar.sync 12, 128;" ::: "memory")
```

so `if (threadIdx.x >= TB) return;` at `:131` is legal, and the whole `active`
guard dance disappears.

**3. Its merge has no split ceiling.** The TP=1 merge stages all LSEs in SMEM:

```cpp
// mla_mtp_decode_sm100.cuh:710
__shared__ float la_smem[MAX_SK * 128];   // MAX_SK = 32
```

which caps `max_splits`, and therefore caps `max_seq_length` at
`32 * 128 = 4096`. It also costs 16 KB of static SMEM, which is why the dynamic
budget was cut to 207 KB (`runtime_header.h:52-55`, comment cites exactly this).
The TP8 merge instead streams one pass with running max and sum
(`mla_mtp_decode_tp8_sm100.cuh:755-767`):

```cpp
for (int s = 0; s < sk; s++) {
  float localMax = la_ptr[s * 128];
  float oa_val = __bfloat162float(oa_ptr[(size_t)s * D_V * 128]);
  maxVal = fmaxf(maxVal, localMax);
  float corr0 = exp2f(oldMaxVal - maxVal);
  float corr1 = exp2f(localMax - maxVal);
  oldMaxVal = maxVal;
  sumVal = sumVal * corr0 + corr1;
  acc = acc * corr0 + oa_val * corr1;
}
```

No SMEM staging, no `MAX_SK`, no 4096 ceiling.

**4. It works in log2.** `ss_log2e = ss * 1.4426950408889634f` (`:359`),
`exp2f` in the softmax, `log2f` when writing La (`:699`), `exp2f` in the merge.
This is self-consistent and internal. The registration passes the same plain
`_sm` value as every other variant (`task_register.cc:5107-5110`), so the mscale
adaptation is identical.

Its one cost: `qpg` (queries per group) is fixed at 2, so `Q_LEN` is padded to
even (`persistent_kernel.py:1643`). At `Q_LEN = 1` that means 32 M rows are
addressed, of which 16 are real heads and 16 belong to a padding query. Same
12.5% utilisation as routing 16 heads through the TP=1 kernel, so nothing is
lost.

**Coder-V2-Lite.** This kernel pair, used on a single GPU, is the shortest path
to a correct decode. The work is renaming and rewiring, not writing CUDA.

## 2.6 Reductions

Split-KV, one KV tile per split:

```python
# persistent_kernel.py:1476
num_splits = (kv_len + 128 - 1) // 128
```

Each decode block writes a normalised partial output plus a log-sum-exp:

```cpp
// mla_mtp_decode_sm100.cuh:165-166, 651-661
int block_linear = bi * num_head_groups * sk + gi * sk + si;
nv_bfloat16 *Oout = Oa + block_linear * D_V * 128;
...
int base_d = (vc * BK + c) * 128 + tid;
Oout[base_d + i * 128] = val;
La[block_linear * 128 + tid] = logf(fmaxf(row_sum, 1e-30f)) + row_max;
```

The layout is `[block][D_V][128]`, with the M stride pinned at 128 regardless of
real head count. The builder sizes buffers to match (`builder.py:363-374`).

LSE is required, not optional: softmax normalises over the whole KV range, so a
block that saw only its own 128 tokens cannot know the global denominator. The
merge recovers it from the per-split maxima and sums.

At `mbr=1`, `max_seq_length=4096`, 16 heads: `_partial_blocks = 1*1*32 = 32`, so
`mla_partial_o` is `[32, 512*128]` bf16, 4 MB per layer. 87.5% of that is
padding from the fixed 128-row stride. Tolerable; worth revisiting only after
correctness.

`mla_reduce_sm100.cuh` is a third merge, templated `<NUM_HEADS, D_V>` and
reading fp32 partials. It pairs with `mla_decode_sm100.cuh`, which as established
is not the live path. Not used by the current builder.

**Coder-V2-Lite.** Reuse. Prefer the TP8 merge for the reasons in 2.5.

## 2.7 Output handling

The merge writes the final tensor:

```cpp
// mla_mtp_decode_sm100.cuh:724, 744  (TP8 equivalent at :770-772)
int o_base = (bi * Q_LEN + q) * local_num_heads * D_V + h_global * D_V;
O[o_base + d] = __float2bfloat16(acc);
```

so `[B*Q_LEN, heads, D_V]`, matching `attn_out` at `[mbt, H*512]`
(`builder.py:379-383`). That feeds `o_proj` directly, because V un-absorption is
folded into the weight at load time:

```python
# builder.py:776-778
# Step 7: O projection (V un-absorption fused into o_proj during conversion)
# o_proj_fused: [7168, H*kv_lora_rank] — directly takes attn_out [N, H*kv_lora_rank]
```

with the residual add fused in as well (`builder.py:789-792`, `residual=self.x`).

For Coder-V2-Lite the fused weight is `[2048, 16*512] = [2048, 8192]`.

`self.attn_unabsorbed` at `[mbt, H*128]` (`builder.py:388-392`) is left over from
the unfused design and is dead in the current path.

**Coder-V2-Lite.** Reuse the shape logic. The fusion itself is 2.8.

## 2.8 Weight absorption and decompression

Two independent foldings, both offline, both in the weight loader rather than
the graph.

**K into Q** (`demo/deepseek_v3/models/convert.py:150-233`):

```python
q_b  = q_b_proj_weight.float().reshape(num_heads, q_head_dim, q_lora_rank)
q_nope = q_b[:, :qk_nope_head_dim, :]
q_rope = q_b[:, qk_nope_head_dim:, :]
kv_b = kv_b_proj_weight.float().reshape(num_heads, kv_head_dim, kv_lora_rank)
k_nope = kv_b[:, :qk_nope_head_dim, :]

q_absorbed_nope = torch.bmm(k_nope.transpose(1, 2), q_nope)  # [H, 512, q_lora]
q_absorbed = torch.cat([q_absorbed_nope, q_rope], dim=1)     # [H, 576, q_lora]
```

The rope rows pass through untouched, which is what lets the 576-wide dot work.
This survives inside `Q·Kᵀ`, so it can be folded into the projection.

**V into o_proj** (`demo.py:578-600`):

```python
kv_b_reshaped = kv_bf16.reshape(num_heads_loc, kv_head_dim, kv_lora_rank)
W_UV = kv_b_reshaped[:, :v_dim, :]          # [H, v_dim, kv_lora_rank]
# o_proj [hidden, H*v_dim] -> o_proj_fused [hidden, H*kv_lora]
```

V sits *after* softmax, so it cannot fold into Q. `(softmax·Wv)·Wo` is
reassociated as `softmax·(Wv·Wo)` instead, and the product is baked into
`o_proj`. Two different foldings for two different reasons.

Neither depends on head count or hidden size. Both already handle non-FP8
checkpoints: `demo.py:477-484` branches on `is_fp8(...)` and falls back to
`q_w.cuda().float()`.

The one structural blocker is `q_lora_rank`. The whole path assumes
`q_a_proj -> q_a_layernorm -> q_b_proj`. Coder-V2-Lite has `q_lora_rank = None`
and a single `q_proj` of `[H*192, 2048]`. The absorption math is unchanged if
you substitute `q_lora_rank -> hidden_size`; what has to change is the builder
graph, where `q_a_proj` and `q_a_layernorm` are emitted unconditionally
(`builder.py:568-581`).

**Coder-V2-Lite.** Absorption math: **reuse**, parameterised. Builder Q path:
**adapt**.

### FP8 is less of a problem than it looks

I assumed the FP8 pipeline would need replacing. It does not.
`_attach_fp8_weight` returns `s = None` when there is no `_scale_inv` companion
(`builder.py:549-561`), and `_fp8_linear` branches on exactly that:

```python
# builder.py:118-131
def _fp8_linear(self, input_bf16, weight, weight_scale, output, ...):
    if weight_scale is None:
        # BF16 path (post-dequant weights)
        if residual is not None:
            self.mpk.linear_with_residual_layer(...)
        else:
            self.mpk.linear_layer(...)
        return
```

So a BF16 checkpoint flows through the existing builder unchanged. The residual
FP8 artefacts to clean up are the `[64, H] -> [128, H]` `kv_a_rope` padding
(`builder.py:637-666`) and its partner constant in `task_register.cc:4602`,
which exist only because the FP8 kernel refuses `output_size < 128`
(`builder.py:135-138`).

## 2.9 The TP=1 Q descriptor does not match the tensor it is given

`tma.cuh` builds Q descriptors three different ways for four MLA task types.

**`TASK_MLA_DECODE_SM100`** (`:1167-1198`) recovers heads from the hidden dim:

```cpp
int d_k = 576;
int total_elements = tensor_desc.dim[0] * tensor_desc.dim[1];
int total_rows = total_elements / d_k;
int num_heads = tensor_desc.dim[1] / d_k;
```

**`TASK_MLA_MTP_DECODE_TP{2,4,8}_SM100`** (`:1302-1311`) does the same
`total_elements / D_K`, with `num_heads` taken from the task type.

**`TASK_MLA_MTP_DECODE_SM100`** (`:1370-1392`) does neither:

```cpp
// Here we assume dim[0] carries rows directly (3D TMA format).
int total_rows = tensor_desc.dim[0];   // B * Q_LEN * NUM_HEADS
int d_k = tensor_desc.dim[1];
int k_iters = d_k / BK;
// Conservative: assume num_heads = min(NUM_H, total_rows) for single-query.
int num_heads = (total_rows <= NUM_H) ? total_rows : NUM_H;
int q_len = total_rows / num_heads;
int hpb = num_heads / q_len;
```

The tensor it receives is `q_nope_pe`, allocated `[mbt, H*576]`
(`builder.py:270`), passed with partition map `(-1,-1,-1)`
(`persistent_kernel.py:1481`), so the STensor keeps the full DTensor shape
(`input_loader.cc:80-102`), so the JSON dims are `[mbt, H*576]`
(`runtime.cc:1607-1617`), so the descriptor sees `dim[0] = mbt`,
`dim[1] = H*576`.

Tracing V3's own default configuration (`mbt=1`, `H=128`):
`total_rows = 1`, `d_k = 73728`, `k_iters = 1152`, `num_heads = 1`, `q_len = 1`,
`hpb = 1`. Box height 1, so one Q TMA delivers 128 bytes. The kernel meanwhile
declares `TILE_BYTES + hpb_bytes * Q_LEN` with its own `hpb = 128/1 = 128`, so
`16384 + 16384 = 32768` bytes (`mla_mtp_decode_sm100.cuh:227`). The arriving
count cannot reach the declared count and the mbarrier does not flip.

Meanwhile the standalone test for this same kernel reshapes first:

```cpp
// tests/runtime_python/blackwell/sm100_mla/runtime_kernel_wrapper_mla_mtp.cu:104-116
auto dQ = Q.view({g_B * g_Q_LEN * NUM_HEADS, D_K}).contiguous();
...
uint64_t gd[3] = {64, (uint64_t)g_B * g_Q_LEN * NUM_HEADS, (uint64_t)K_ITERS};
uint32_t bd[3] = {64, (uint32_t)g_hpb, 1};
```

That is the shape the `tma.cuh` MTP branch assumes, and it is what the test
supplies. So the kernel is validated (against PyTorch and FlashInfer,
`test_mla_mtp.py:44-90`) while the MPK glue for TP=1 is separate code that never
sees the reshaped form.

I cannot execute this, so I am stating it as a strong reading rather than a
confirmed runtime failure. Either way the conclusion for the port is the same:
**do not build on the TP=1 MTP branch.** Its two siblings already do the right
thing.

A second, independent limit lives in the same block: `num_heads = (total_rows <=
128) ? total_rows : 128` cannot separate batch from heads. Even after fixing the
flat-shape recovery, that heuristic holds only while `B * Q_LEN * heads <= 128`.
Passing head count as a task parameter removes the guess entirely.

## 2.10 SM100-specific assumptions

All Blackwell-dependent, none model-dependent.

- **tcgen05 and tmem.** `tcgen05.alloc.cta_group::1` of `D_V = 512` columns
  (`mla_mtp_decode_sm100.cuh:147-151`), `tcgen05.mma.cta_group::1.kind::f16`,
  and `tcgen05.ld/st.sync.aligned.32x32b.x16.b32` for read-back. The M of 128 is
  a consequence of that addressing, not a tunable.
- **TMA.** 3D `cp.async.bulk.tensor` with `CU_TENSOR_MAP_SWIZZLE_128B`,
  descriptors built host-side by `cuTensorMapEncodeTiled` (`tma.cuh:1440-1463`).
  `BK = 64` exists because 64 bf16 is exactly the 128-byte swizzle width.
- **Warp specialisation.** `elect_sync` plus mbarrier phase toggling; warp 0
  produces, warp 1 consumes.
- **SMEM.** 160 KB dynamic against a 201 KB budget
  (`MAX_DYNAMIC_SHARED_MEMORY_SIZE = 207*1024 - 6*1024` on SM90+,
  `runtime_header.h:52-55`), set once at launch
  (`persistent_kernel.cuh:1745-1752`).
- **Task ID range.** MLA types sit above `TASK_SM100_TMA_END_TASK = 256`, hence
  the explicit list at `runtime.cc:1174-1180`.

**Coder-V2-Lite.** Reuse unchanged. It also pins the port to B200-class
hardware; there is no SM90 or SM80 MLA path in this tree.

## 2.11 Two defects noticed in passing

Neither blocks the port. Recording them so they are not rediscovered.

**Always-true disjunct in the metadata assignment** (`runtime.cc:338`):

```cpp
(task_type == TASK_PAGED_ATTENTION_SPLIT_KV_SM100) ||
(TASK_PAGED_ATTENTION_SPLIT_KV_MERGE_SM100) ||          // missing task_type ==
(task_type == TASK_PAGED_ATTENTION_SPLIT_KV_HOPPER) ||
```

The bare enum constant is non-zero, so the whole condition is always true and
`task_metadata.request_id = bid.x` is written for every task of every type. MLA
is unaffected because its own branches run afterwards and overwrite the field,
but any task type that relies on `request_id` staying zero would not be.

**Dead `RD_DV`.** `mla_mtp_decode_sm100.cuh:55` defines `RD_DV = 4`, but the
merge derives its lane count from `NUM_THREADS_ / 128 = 2` and the Python side
passes `rd_dv = 2` (`persistent_kernel.py:1505`). The constant is unused and
misleading.

---

# Part 3. Reuse / adapt / new

Verdicts assume the **TP=8 kernel pair** as the decode base, per 2.5.

| # | Component | Where | Verdict | What it takes |
|---|---|---|---|---|
| 1 | Paged cache `[layers, pages, page_size, 576]` | `demo.py:298` | **Reuse** | Nothing. `ckv_kpe_dim` already read from config. |
| 2 | Paging metadata and runtime `kv_len` | `demo.py:284`, `task_register.cc:4148` | **Reuse** | Nothing. Model-independent. |
| 3 | KV gather kernel | `mla_kv_cache_gather_sm100.cuh` | **Reuse** | Nothing. Templated on `<D_K, D_V, PAGE_SIZE>`, all three unchanged. |
| 4 | Split-gather variant (prefill) | `mla_kv_cache_gather_split_sm100.cuh` | **Reuse** | Nothing. |
| 5 | Decode kernel body | `mla_mtp_decode_tp8_sm100.cuh` | **Reuse** | Nothing. `NUM_HEADS = 16`, `D_K = 576`, `D_V = 512` are already exactly right. |
| 6 | Merge kernel body | `mla_mtp_decode_tp8_sm100.cuh:712` | **Reuse** | Nothing. Streaming merge, no `MAX_SK`, no context ceiling. |
| 7 | Q/KV TMA descriptors for TP8 | `tma.cuh:1284-1350` | **Reuse** | Nothing. Already handles the flat `[mbt, H*576]` form with `num_heads = 16`. |
| 8 | tcgen05 / mbarrier / SMEM budget | `sm100_ptx.cuh`, `runtime_header.h:52` | **Reuse** | Nothing. 160 KB against a 201 KB budget. |
| 9 | Task registration scaffolding | `graph.cc:740-839` | **Reuse** | Nothing. Same fourteen names. |
| 10 | K-into-Q absorption math | `convert.py:150-233` | **Reuse** | Call with `q_lora_rank = hidden_size`. The bmm is unchanged. |
| 11 | BF16 linear fallback | `builder.py:118-131` | **Reuse** | Already automatic when `weight_scale is None`. |
| 12 | Softmax scale constant | `task_register.cc:3913, 4019, 4171, 4927, 5014, 5107` | **Adapt** | `mscale_all_dim` 1.0 to 0.707; `_sm` 0.1352337789 to 0.1147213868. Six sites. Better fixed once by threading it through `params`. Site `4102` separately omits mscale entirely and should be brought in line. |
| 13 | TP8 layer entry points | `persistent_kernel.py:1638-1655`, `builder.py:759-766` | **Adapt** | Currently reachable only via `world_size == 8`. Needs a path that selects them on head count instead of rank count. |
| 14 | `qpg = 2` padding | `persistent_kernel.py:1643`, `task_register.cc:5077` | **Adapt** | Harmless at `Q_LEN = 1` (one wasted M row group). Revisit only if MTP is wanted. |
| 15 | Q projection path | `builder.py:568-598` | **Adapt** | Drop `q_a_proj` and `q_a_layernorm`; single absorbed `q_proj` at `[H*576, 2048]`. |
| 16 | `k_pe` padding to 128 | `builder.py:637-666` + `task_register.cc:4602` | **Adapt** | Exists only for the FP8 GEMM's 128-row minimum. Drop to 64 in both files together, or keep both at 128. |
| 17 | V-into-`o_proj` fusion | `demo.py:578-600` | **Adapt** | Same math, BF16 inputs, output `[2048, 8192]`. The `is_fp8` branch already handles BF16. |
| 18 | Partial-buffer sizing | `builder.py:358-362` | **Adapt** | Uses the TP8 `_qpg`/`_num_groups` branch already; just needs the right `num_heads` in scope. |
| 19 | RoPE on the pe lanes | nowhere | **New** | No consumer of `rope_cos`/`rope_sin`, no rotary MLA task, no kernel signature takes cos/sin. Needs interleaved-pair rotation and YaRN frequency scaling. Cheapest correct form: fold both into the precomputed tables at load, keep half-split rotation on device, add one rotation task to the graph. |
| 20 | Coder-V2-Lite builder | `models/deepseek_v3/builder.py` as template | **New** | 27 layers, `first_k_dense_replace = 1`, 64 routed + 2 shared experts, `moe_intermediate_size = 1408`, `num_experts_per_tok = 6`, `topk_method = "greedy"`, `norm_topk_prob = False`, `hidden_size = 2048`. |
| 21 | Weight converter | `models/convert.py` as template | **New** | BF16 checkpoint, no FP8 dequant stage, no `q_a_proj` split, different expert count and shard map. |

Count: 11 reuse, 7 adapt, 3 new. **No new CUDA kernel is required.** All three
new items sit above the kernel layer, and the largest of them is RoPE.

Configuration deltas behind the table:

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
| `num_hidden_layers` | 61 | 27 | no |
| checkpoint dtype | FP8 block-scaled | BF16 | no |
| `n_routed_experts` / shared | 256 / 1 | 64 / 2 | no |
| `first_k_dense_replace` | 3 | 1 | no |

V3 values: `convert.py:30-40`, `builder.py:25-43`. Coder-V2-Lite values:
`config.json`, mirrored in the Task 1 harness.

---

# Part 4. Open items

**4.1 Confirm the TP=1 descriptor reading (2.9).** The chain is
`builder.py:270` -> `persistent_kernel.py:1481` -> `input_loader.cc:80-102` ->
`runtime.cc:1607-1617` -> `tma.cuh:1370-1392`, and it says the descriptor gets
`dim[0] = mbt`, `dim[1] = H*576` where the code expects `[B*Q_LEN*H, 576]`. One
`printf` of the four `gd`/`bd` values at descriptor build time settles it. Not
on the critical path if the port uses the TP8 pair.

**4.2 Whether the V3 MPK path is numerically validated at all.** Given 2.3, the
integrated path cannot be producing correct logits. Either the demo is a
throughput harness, or rotation happens somewhere outside the tree I searched.
The repo's own `dpskv3-logistic-review` skill hints at this: it exists precisely
because "regression PASS only proves it ran without crash and produced a latency
line". Confirm before treating any V3 output as a reference. The Task 1 harness
remains the only trustworthy numerical baseline.

**4.3 Head-count-to-M-row efficiency.** 16 of 128 MMA rows carry real work.
Bandwidth analysis in 2.4 says the wall-clock cost is well under 8x, but that is
an estimate, not a measurement. Measure before optimising; batching requests
into the M dimension is the obvious lever if it turns out to matter.

---

# Part 5. Corrections to my first pass

Recorded because the differences change what to build.

**Base kernel.** I first proposed adapting the TP=1 `mla_mtp_decode_sm100` path.
The TP=8 pair is strictly better: native 16 heads, a Q descriptor that already
handles the builder's flat tensor, no `MAX_SK` context ceiling, and a cleaner
thread guard. That moves items 5, 6, 7 from adapt to reuse and drops the
`MAX_SK` work item entirely.

**Head-count plumbing.** I said the TP=1 kernel was "head-count agnostic by
construction" and implied the wiring existed. The kernel body is; the wiring is
not. `local_num_heads` is a defaulted thirteenth parameter that the task
registration never supplies (`task_register.cc:4157-4183`, twelve arguments), so
it is always 128 in MPK.

**FP8.** I said the linear layers needed rerouting to a BF16 path. They do not.
`_fp8_linear` already falls back when `weight_scale is None`
(`builder.py:118-131`), and the absorption code already branches on `is_fp8`
(`demo.py:477-484`). What remains is only the `k_pe` padding artefact.

**One suspected bug that is not one.** I thought the gather kernel's default
`K_PE_ROW_STRIDE = D_K - D_V = 64` would mismatch the padded `[mbt, 128]`
`k_pe_out` buffer. The registration explicitly overrides it with 128
(`task_register.cc:4602`). No bug, but a hardcoded coupling across two files
that item 16 has to respect.

---

# Part 6. Suggested order

1. **Item 12**, the softmax constant. One value, six sites, already verified
   against HuggingFace.
2. **Items 15, 17, 20, 21**: a Coder-V2-Lite builder and converter producing
   absorbed BF16 weights and the right graph shape. Item 11 means the linear
   path needs no work.
3. **Item 19**, RoPE. Build tables with interleave and YaRN folded in, add the
   rotation task, then check the k_pe cache against the Task 1 capture before
   touching attention.
4. **Items 13, 14, 16, 18**: point the builder at the TP8 kernel pair on a single
   GPU and make the buffer sizing agree.
5. Validate the standalone kernel against the Task 1 tolerance gate
   (`rtol = 1e-2`, `atol = 2.5e-3` on layer output), reusing the rig in
   `tests/runtime_python/blackwell/sm100_mla/`.
6. Only then look at 4.3 and the reduce task count.
