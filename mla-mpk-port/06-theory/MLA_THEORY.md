# MLA: the theory, as it applies to DeepSeek-Coder-V2-Lite on this port

## Scope and how to check this

This covers the mathematics only: what MLA compresses, the reference
(unabsorbed) computation, the weight-absorption transform this port actually
runs, why RoPE has to be decoupled for that transform to be valid, and YaRN's
two distinct scale quantities. Implementation specifics (task graph, grid
sizes, file names) are in `04-design/MLA_DESIGN.md` and `03-mla-audit/`; this
document is the algebra underneath them.

Every derivation below is self-contained: it follows from the definitions of
matrix multiplication and does not depend on trusting a source. Section 7
gives the numerical proof that the algebra matches an independent reference
implementation, not just that it looks right on paper.

Symbols, DeepSeek-Coder-V2-Lite values:

```
H       hidden size                    2048
n_h     attention heads                16
d_c     kv_lora_rank (latent width)    512
d_r     qk_rope_head_dim               64
d_h     qk_nope_head_dim               128
d_v     v_head_dim                     128
q_lora_rank                            None (single q_proj, no bottleneck)
```

`t` indexes the query position (the current token being decoded), `s` indexes
a cached position being attended to.

## 1. What is actually compressed

A standard multi-head attention layer caches, per token, one K vector and one
V vector per head: `n_h * (d_h + d_v)` numbers. MLA instead caches one shared
low-rank vector per token, and reconstructs each head's K and V content from
it via two learned decompression matrices. The decompression matrices are
trained end to end with the rest of the model — this is not a post-hoc
factorization of an existing checkpoint, it is the architecture the model was
trained as.

Two projections happen at every token:

```
c_t   = W_DKV @ h_t              down-projection, shape [d_c]      "the latent"
k^R_t = RoPE(W_KR @ h_t)         down-projection, shape [d_r]      "the shared rope key"
```

`W_DKV` and `W_KR` are the same weight matrix's two row-blocks — this is
`kv_a_proj_with_mqa`, one linear layer producing `d_c + d_r = 576` values,
split by row position. `c_t` gets RMSNorm'd; `k^R_t` gets rotated. Nothing
else happens to them before they are cached.

`k^R_t` has no head index. It is one 64-wide vector, shared by every head —
the "mqa" in the projection's name is exactly this: multi-query-attention-style
sharing, applied only to the rope portion.

## 2. What is cached, and what is not

The cache row per token is `[c_t | k^R_t]`, 576 values, `d_c` then `d_r`.
Nothing per-head is ever stored. If a plain multi-head model with the same
head count and head dims cached K and V directly, it would need
`n_h * (d_h + d_r) + n_h * d_v = 16*192 + 16*128 = 5120` values per token
(K needs the full rotated head width, V needs its own). MLA caches 576. That
ratio, about 8.9x here, is the entire efficiency claim, and it is a cache-size
claim, not a compute-count claim — decompression still has to happen
somewhere; section 4 is about where.

## 3. Reference computation (unabsorbed form)

This is the form a plain forward pass runs: HuggingFace's implementation
decompresses explicitly. Per head `h`:

```
k^C_s,h = W_UK[h] @ c_s              decompressed key content,   [d_h]
v_s,h   = W_UV[h] @ c_s              decompressed value content, [d_v]
```

`W_UK` and `W_UV` together are `kv_b_proj`: stacked per head, shape
`[d_h+d_v, d_c] = [256, 512]` per head, `[4096, 512]` for all 16 heads —
matches the checkpoint's actual `kv_b_proj.weight` tensor shape exactly.

Query, per head, is `q_lora_rank=None` for Lite so it comes straight from one
`q_proj` (V3 has an extra bottleneck in between; the algebra below is
identical either way, only the query's own production differs):

```
q_t,h = [ q^C_t,h ; q^R_t,h ]         q^C: [d_h], q^R: RoPE'd, [d_r]
k_s,h = [ k^C_s,h ; k^R_s   ]         k^R is the SAME vector for every h
```

Score, a dot product over the concatenated vector, which splits into the sum
of the two sub-dot-products:

```
score(t,h,s) = q_t,h · k_s,h
             = q^C_t,h · k^C_s,h  +  q^R_t,h · k^R_s
             = q^C_t,h · (W_UK[h] @ c_s)  +  q^R_t,h · k^R_s          (*)
```

Attention weights `p(t,h,s) = softmax_s( score(t,h,s) * scale )` (the scale
constant is section 6). Output:

```
o_t,h = sum_s p(t,h,s) * v_s,h = sum_s p(t,h,s) * (W_UV[h] @ c_s)
y_t   = W_O @ concat_h(o_t,h)
```

This is what section 7's reference half computes, and it is what an
unmodified HuggingFace forward pass does. Nothing here is specific to the
port; this is the model.

## 4. Weight absorption (the form this port runs)

Equation `(*)` has two matrix products chained inside a dot product. Both
fold, by two independent algebraic moves — independent because one lives
before the softmax and one after it, and each move only needs associativity.

**K into Q.** For any vectors/matrices where the shapes compose,
`a · (M @ b) = a^T @ M @ b = (M^T @ a)^T @ b = (M^T @ a) · b`. Apply that to
the first term of `(*)`, with `a = q^C_t,h`, `M = W_UK[h]`, `b = c_s`:

```
q^C_t,h · (W_UK[h] @ c_s) = (W_UK[h]^T @ q^C_t,h) · c_s
```

Define `q̃_t,h := W_UK[h]^T @ q^C_t,h`, shape `[d_c] = [512]`. It doesn't
depend on `s`, so it is computed once per query, not once per cached
position. And since `q^C_t,h = W_QC[h] @ h_t`:

```
q̃_t,h = W_UK[h]^T @ (W_QC[h] @ h_t) = (W_UK[h]^T @ W_QC[h]) @ h_t
```

The parenthesized product can be precomputed **once, offline, at conversion
time**: `W_Q_absorbed[h] := W_UK[h]^T @ W_QC[h]`, shape
`[512,128] @ [128,2048] = [512,2048]`. Concatenating the untouched rope rows
(`W_QR[h]`, unaffected since `k^R` is never decompressed, there is nothing on
that side to fold into) gives the full absorbed query weight, `[576,2048]`
per head, `[9216,2048]` for 16 heads. This is exactly `q_proj_absorbed` in
`convert.py`.

The score becomes:

```
score(t,h,s) = q̃_t,h · c_s  +  q^R_t,h · k^R_s
```

Both terms are now dot products directly against **cached, never-decompressed**
values. `k^C` never gets materialized, at any point, for any cached position,
ever.

**V into O.** Substitute `v_s,h = W_UV[h] @ c_s` into the output:

```
o_t,h = sum_s p(t,h,s) * (W_UV[h] @ c_s) = W_UV[h] @ (sum_s p(t,h,s) * c_s)
```

`W_UV[h]` doesn't depend on `s`, pull it out of the sum by linearity. Define
`ã_t,h := sum_s p(t,h,s) * c_s`, shape `[d_c] = [512]` — a weighted average
of the raw cached latents, computed directly, with no decompression at all.

Now fold this into `o_proj`. Writing `W_O`'s column-block for head `h` as
`W_O_h` (shape `[2048,128]`, since `o_proj`'s input is the 128-wide
concatenation of `o_t,h` per head):

```
y_t = sum_h W_O_h @ o_t,h = sum_h W_O_h @ (W_UV[h] @ ã_t,h)
    = sum_h (W_O_h @ W_UV[h]) @ ã_t,h
```

Define `W_O_fused_h := W_O_h @ W_UV[h]`, shape `[2048,128]@[128,512] =
[2048,512]`. Concatenating across 16 heads along the input axis gives
`W_O_fused`, shape `[2048, 8192]` — exactly `o_proj_fused` in `convert.py`.
`y_t = W_O_fused @ concat_h(ã_t,h)`.

`ã_t,h` has the same shape as `q̃_t,h`, 512-wide, and neither ever contains
decompressed per-head content. The attention computation, from the moment
the cache is read to the moment `o_proj` runs, happens entirely in the
512-dimensional latent space. Decompression happens exactly twice per
decode step total, independent of how long the cached sequence is: once to
build `q̃_t,h` from the query (16 heads, `128→512`), once to build `y_t` from
the merged output (16 heads, `512→128`, folded into `o_proj`). Everything
else is a dot product or a weighted sum against raw cached numbers. That is
the entire efficiency argument for the absorbed form, and it is a compute
argument, distinct from section 2's cache-size argument.

`kv_b_proj` is fully consumed by these two folds (it supplies `W_UK` for the
first, `W_UV` for the second) and is not present in the converted checkpoint.

## 5. Why RoPE has to be decoupled for this to work

This is the part of the architecture that is easy to read as an arbitrary
implementation choice. It isn't; it's required by section 4's derivation.

RoPE works by applying a position-dependent rotation `R(pos)` to Q and K
before the dot product, so that `q'_t · k'_s = (R(t) q_t) · (R(s) k_s) =
q_t · (R(t)^T R(s)) k_s = q_t · R(s-t) k_s` — the rotation composes into a
function of the relative position `s - t` only, which is the entire point of
RoPE.

Now suppose, hypothetically, RoPE were applied to the full decompressed key
`k^C_s,h = R(s) @ W_UK[h] @ c_s` instead of being decoupled out. Redo the
K-into-Q fold from section 4 on this version:

```
q_t,h · k^C_s,h = q_t,h^T @ R(s) @ W_UK[h] @ c_s
```

The absorbed query would need to be `W_UK[h]^T @ R(s)^T @ q_t,h` — but `R(s)`
depends on `s`, the position of the cached token being scored against, which
is different for every row in the cache. There is no single fixed
`W_Q_absorbed[h]` that works for all `s` simultaneously; the fold from section
4 requires the matrix sandwiched between `q` and `c_s` to not depend on `s`.
Rotating the decompressed key breaks that. Doing the fold anyway would mean
re-decompressing and re-rotating every cached token, for every new query — the
exact per-step, per-context-length cost MLA exists to eliminate.

This is the reason MLA splits every head's query and key into a "nope" part
(no positional encoding, carries the compression, gets absorbed) and a
"rope" part (small, fixed 64 width, computed directly from the hidden state
rather than decompressed from a cache, rotated normally, never absorbed).
The rope part is cheap enough on its own, `O(n_h * d_r)` per token,
independent of context length either way, that decoupling it out costs
nothing while making the nope part's absorption mathematically valid. The
score's two-term sum in every equation above is not two independent design
choices bolted together; it is the direct consequence of only one of the two
terms being foldable.

## 6. YaRN: two different scale quantities, easy to conflate

DeepSeek-Coder-V2-Lite's rope config: `factor=40`, `mscale=0.707`,
`mscale_all_dim=0.707`, `beta_fast=32`, `beta_slow=1`,
`original_max_position_embeddings=4096`, `rope_theta=10000`. YaRN uses these
in two places that do different jobs and must not be confused with each
other.

**Rotary table frequency blend.** Standard RoPE frequency for lane `i` of
`d_r=64` is `θ_i = rope_theta^(-2i/d_r)`. YaRN blends the plain
("extrapolation") frequency with a `/factor`-interpolated one, ramped by a
correction range derived from `beta_fast`/`beta_slow` and the original
context length. High-frequency (short-wavelength) lanes stay close to plain
RoPE; low-frequency (long-wavelength) lanes get divided by `factor=40`. This
is the actual "let RoPE work past the pretraining context length" mechanism
and is what `_yarn_inv_freq` in the builder computes.

**Rotary table magnitude scale.** Separately, YaRN's embedding class
multiplies the resulting cos/sin values by
`mscale(factor, mscale) / mscale(factor, mscale_all_dim)`, where
`mscale(f, m) = 1` if `f <= 1` else `0.1*m*ln(f) + 1`. For this model
`mscale == mscale_all_dim == 0.707` numerically, so this ratio is exactly
`1.0` — **the rotary tables carry no magnitude scaling at all**, only the
frequency blend above. This is not a coincidence to rely on for other
models: it happens to hold for both V3 (`mscale=mscale_all_dim=1.0`) and Lite
(`0.707=0.707`) but is a property of the config, not of YaRN in general, and
must be re-checked if it is ever different.

**Softmax scale.** Fully independent of the above. The attention score gets
multiplied by a constant before softmax:

```
softmax_scale = (1 / sqrt(d_h + d_r)) * mscale(factor, mscale_all_dim)^2
              = (1 / sqrt(192))       * (0.1 * 0.707 * ln(40) + 1)^2
              = 0.1147213868
```

`d_h + d_r = 192`, not 576 — this is the original per-head query/key width
the dot product's variance scaling is calibrated to, not the absorbed
latent's width. For V3 (`mscale_all_dim=1.0`), the same formula gives
`0.1352337789`. This constant is a literal in the kernel registration, not
read from config, so it is a per-model value that has to be set explicitly;
`03-mla-audit/` already flagged this and the patches in `05-patches/` plumb
it through rather than hardcoding V3's value for both models.

## 7. Numerical verification, not just algebra

Section 4's derivation is checkable by hand, but the port does not rest on
that alone. `demo/deepseek_v2_lite/convert.py --self-test` builds random
weights and runs two independent forward passes on the same input:

- **Reference**: unabsorbed (section 3's equations exactly), HuggingFace's
  interleaved-pair RoPE convention, decompresses `k^C` and `v` explicitly
  per cached position.
- **Converted**: absorbed (section 4's equations exactly), Mirage's NeoX
  half-split RoPE convention (the rope-row permutation that reconciles the
  two conventions is a separate, smaller argument: a shared permutation
  applied to both operands of a dot product leaves the dot product
  unchanged, so permuting the same 64 rows of both the query-rope and
  key-rope weights is safe), never decompresses anything.

Across three random seeds, comparing the two forward passes at every stage:

```
PASS  latent cache untouched by permutation  max abs diff 0.000e+00
PASS  scores                                 max abs diff ~1e-5
PASS  attn probs                             max abs diff ~2e-6
PASS  layer output                           max abs diff ~2e-6
```

Zero diff on the latent cache confirms the rope permutation touches only
rope rows, as claimed. The remaining diffs are fp32 floating-point
round-off, not algorithmic disagreement — two genuinely different compute
paths (one decompresses per-head content 4096 times per step, the other
never does) produce the same numbers to the precision floating point
allows. This is reproducible on demand: `python convert.py --self-test`,
no checkpoint or GPU required.

## 8. One decode step, start to finish, Lite's actual numbers

```
hidden_states                                    [2048]
        |
        +-- kv_a_proj_with_mqa (576,2048) --> [576] --split--> c_t [512], k^R_t (pre-rope) [64]
        |                                              c_t -> RMSNorm -> c_t [512]  (cached)
        |                                              k^R_t -> RoPE -> k^R_t [64]  (cached)
        |
        +-- q_proj_absorbed (9216,2048) --> [9216] --reshape--> 16 x [576]
                                              per head: q̃[512] | q^R[64]
                                                          q^R -> RoPE -> q^R[64]

for each head h (16), for each cached position s (S total, S grows by 1/step):
    score(h,s) = q̃_h · c_s  +  q^R_h · k^R_s                      [scalar]
p(h,:) = softmax(score(h,:) * 0.1147213868)                        [S]
ã_h = sum_s p(h,s) * c_s                                            [512]

y = o_proj_fused (2048,8192) @ concat_h(ã_h)                        [2048]
```

`S` cached rows are read and never decompressed. Two decompressions happen
total, both independent of `S`: the query fold (16 x `128→512`, baked into
`q_proj_absorbed` offline) and the output fold (16 x `512→128`, baked into
`o_proj_fused` offline).

## 9. Reference table

| quantity | formula | Lite value | V3 value |
|---|---|---|---|
| cache row width | `d_c + d_r` | 576 | 576 |
| absorbed query width/head | `d_c + d_r` | 576 | 576 |
| absorbed query weight | `[n_h*(d_c+d_r), H]` | `[9216,2048]` | `[9216,7168]` |
| fused output weight | `[H, n_h*d_c]` | `[2048,8192]` | `[7168,8192]` |
| softmax scale dim | `d_h + d_r` | 192 | 192 |
| `mscale(factor, mscale_all_dim)` | `0.1*m*ln(40)+1` | 1.260803777 | 1.368887945 |
| softmax scale | `mscale^2 / sqrt(192)` | 0.1147213868 | 0.1352337789 |
| rotary table magnitude scale | `mscale(f,mscale)/mscale(f,mscale_all_dim)` | 1.0 | 1.0 |

Every number in this table either follows from a formula in this document or
is confirmed by the reference harness reproducing the softmax scale exactly
(`01-reference/TOLERANCE.md`).
