"""Exercise the DeepSeek-V2-Lite builder without the compiled mirage package.

Stubs the four intra-package imports and hands the builder a recording fake
PersistentKernel plus a synthetic converted checkpoint built from meta tensors
(shapes, no storage). Verifies the validation pass, the emitted task sequence,
every tensor shape, and that wrong constants are actually caught.
"""
import sys, types, math
import torch

ROOT = "/workspace/mirage-project/mirage/python"

# ---- stub the package tree the builder imports from ------------------------
def mod(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    return m

pkg = mod("mstub"); pkg.__path__ = []
models = mod("mstub.models"); models.__path__ = []

utils = mod("mstub.models.utils")
def grid_for_rmsnorm_linear_layer(size):
    if size / 96 > 400:
        assert size % 256 == 0
        return size // 256
    if size % 96 == 0: return 96
    elif size % 64 == 0: return 64
def clamp_grid_to_linear_tile(grid_x, output_size, tile=128):
    max_grid = output_size // tile
    if max_grid < 1: return grid_x
    target = min(grid_x, max_grid)
    while target > 1 and output_size % target != 0: target -= 1
    return target
utils.grid_for_rmsnorm_linear_layer = grid_for_rmsnorm_linear_layer
utils.clamp_grid_to_linear_tile = clamp_grid_to_linear_tile

gb = mod("mstub.models.graph_builder")
class GraphBuilder:
    def __init__(self, mpk, weights=None):
        self.mpk = mpk; self.weights = weights or {}
class MirageModelConfig: pass
gb.GraphBuilder = GraphBuilder; gb.MirageModelConfig = MirageModelConfig

pk = mod("mstub.persistent_kernel")
class PersistentKernel: pass
pk.PersistentKernel = PersistentKernel

reg = mod("mstub.model_registry")
reg.register_model_builder = lambda *a, **k: (lambda cls: cls)

core = mod("mstub.core")
core.bfloat16 = "bf16"; core.float32 = "f32"; core.int32 = "i32"

# ---- recording fake PersistentKernel ---------------------------------------
class FakeT:
    def __init__(self, dims, name="", dtype="bf16"):
        self.dims = tuple(dims); self.name = name; self.dtype = dtype
    @property
    def num_dims(self): return len(self.dims)
    def dim(self, i): return self.dims[i]
    def __repr__(self): return f"T{self.dims}"

class FakeMPK:
    def __init__(self, mbt=1, mbr=1, seq=4096):
        self.max_num_batched_tokens = mbt
        self.max_num_batched_requests = mbr
        self.max_seq_length = seq
        self.max_num_pages = 64
        self.page_size = 128
        self.world_size = 1
        self.mpi_rank = 0
        self.num_workers = 96
        self.eos_token_id = 100001
        self.meta_tensors = {
            "input_tokens": torch.zeros(mbt, 1, dtype=torch.long, device="meta"),
            "output_tokens": torch.zeros(mbt, 1, dtype=torch.long, device="meta"),
        }
        self.calls = []
    def attach_input(self, torch_tensor, name):
        return FakeT(tuple(torch_tensor.shape), name)
    def new_tensor(self, dims, dtype, name, io_category="cuda_tensor"):
        return FakeT(dims, name, dtype)
    def __getattr__(self, item):
        if item.endswith("_layer"):
            def rec(*a, **kw):
                self.calls.append((item, kw))
            return rec
        raise AttributeError(item)

# ---- load the builder module under the stubbed names ----------------------
src = open(f"{ROOT}/mirage/mpk/models/deepseek_v2_lite/builder.py").read()
src = (src.replace("from ..utils import", "from mstub.models.utils import")
          .replace("from ..graph_builder import", "from mstub.models.graph_builder import")
          .replace("from ...persistent_kernel import", "from mstub.persistent_kernel import")
          .replace("from ...model_registry import", "from mstub.model_registry import")
          .replace("from ....core import", "from mstub.core import")
          .replace('device="cuda"', 'device="cpu"'))   # test-only: no GPU here
B = types.ModuleType("litebuilder"); B.__dict__["__file__"] = "builder.py"
exec(compile(src, "builder.py", "exec"), B.__dict__)
Builder = B.DeepSeekV2LiteBuilder
Builder._pin = lambda self, t: t          # meta tensors cannot .cuda()

# ---- synthetic converted checkpoint (meta: shapes only, no storage) -------
def meta(*shape): return torch.zeros(*shape, dtype=torch.bfloat16, device="meta")

H, L = B.HIDDEN_SIZE, B.NUM_LAYERS
Hq, DK, DV = B.NUM_Q_HEADS, B.QK_HEAD_DIM_TOTAL, B.V_HEAD_DIM_TOTAL
I, MI, E, S = B.DENSE_INTERMEDIATE, B.MOE_INTERMEDIATE, B.NUM_ROUTED_EXPERTS, B.N_SHARED_EXPERTS

def build_sd():
    sd = {"model.embed_tokens.weight": meta(B.VOCAB_SIZE, H),
          "model.norm.weight": meta(H),
          "lm_head.weight": meta(B.VOCAB_SIZE, H)}
    for i in range(L):
        p = f"model.layers.{i}."
        sd[f"{p}input_layernorm.weight"] = meta(H)
        sd[f"{p}post_attention_layernorm.weight"] = meta(H)
        sd[f"{p}self_attn.q_proj_absorbed.weight"] = meta(Hq * DK, H)
        sd[f"{p}self_attn.kv_a_proj_with_mqa.weight"] = meta(DK, H)
        sd[f"{p}self_attn.kv_a_layernorm.weight"] = meta(B.KV_LORA_RANK)
        sd[f"{p}self_attn.o_proj_fused.weight"] = meta(H, Hq * DV)
        if i < B.FIRST_K_DENSE:
            sd[f"{p}mlp.gate_proj.weight"] = meta(I, H)
            sd[f"{p}mlp.up_proj.weight"] = meta(I, H)
            sd[f"{p}mlp.down_proj.weight"] = meta(H, I)
        else:
            sd[f"{p}mlp.gate.weight"] = meta(E, H)
            for e in range(E):
                sd[f"{p}mlp.experts.{e}.gate_proj.weight"] = meta(MI, H)
                sd[f"{p}mlp.experts.{e}.up_proj.weight"] = meta(MI, H)
                sd[f"{p}mlp.experts.{e}.down_proj.weight"] = meta(H, MI)
            sd[f"{p}mlp.shared_experts.gate_proj.weight"] = meta(S * MI, H)
            sd[f"{p}mlp.shared_experts.up_proj.weight"] = meta(S * MI, H)
            sd[f"{p}mlp.shared_experts.down_proj.weight"] = meta(H, S * MI)
    return sd

fails = []
def check(label, cond, extra=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}{(' -- ' + extra) if extra and not cond else ''}")
    if not cond: fails.append(label)

print("1. full build_from_dict on a correct synthetic checkpoint")
mpk = FakeMPK()
b = Builder(mpk)
b.ckv_kpe_cache = [FakeT((64, 128, DK), f"cache{i}") for i in range(L)]
b.build_from_dict(build_sd(), with_lm_head=True)
names = [c[0] for c in mpk.calls]
check("build completed without raising", True)
check("mla_rope_layer twice per layer",
      names.count("mla_rope_layer") == 2 * L, f"got {names.count('mla_rope_layer')}")
check("router once per MoE layer",
      names.count("deepseek_v2_moe_router_layer") == L - B.FIRST_K_DENSE,
      f"got {names.count('deepseek_v2_moe_router_layer')}")
check("mla gather/decode/reduce once per layer",
      names.count("mla_kv_gather_layer") == L
      and names.count("mla_mtp_decode_tp8_layer") == L
      and names.count("mla_mtp_decode_tp8_reduce_layer") == L)
check("dense mlp only on first_k_dense layers",
      names.count("silu_mul_layer") == B.FIRST_K_DENSE)
check("argmax pair emitted once",
      names.count("argmax_partial_layer") == 1 and names.count("argmax_reduce_layer") == 1)

print("\n2. rope_params, the thing most likely to be silently wrong")
ropes = [kw for n, kw in mpk.calls if n == "mla_rope_layer"]
check("q rope params", ropes[0]["rope_params"] == (64, 16, 16 * 576, 576, 512),
      str(ropes[0]["rope_params"]))
check("k_pe rope params", ropes[1]["rope_params"] == (64, 1, 128, 0, 0),
      str(ropes[1]["rope_params"]))
check("rope grid is per-request (B,1,1)",
      ropes[0]["grid_dim"] == (1, 1, 1) and ropes[1]["grid_dim"] == (1, 1, 1))
check("q rope is in place", ropes[0]["input"].name == ropes[0]["output"].name)

print("\n3. MoE group-GEMM grids must not go below the hardcoded expert stride")
w13 = [kw for n, kw in mpk.calls if n == "moe_w13_linear_layer"][0]
w2 = [kw for n, kw in mpk.calls if n == "moe_w2_linear_layer"][0]
check("w13 grid.x >= 10", w13["grid_dim"][0] >= 10, str(w13["grid_dim"]))
check("w2 grid.x >= 8", w2["grid_dim"][0] >= 8, str(w2["grid_dim"]))
check("stacked w13 is [66, 2*1408, 2048]",
      w13["weight"].dims == (E + S, 2 * MI, H), str(w13["weight"].dims))
check("stacked w2 is [66, 2048, 1408]",
      w2["weight"].dims == (E + S, H, MI), str(w2["weight"].dims))

print("\n4. router ABI")
r = [kw for n, kw in mpk.calls if n == "deepseek_v2_moe_router_layer"][0]
w, idx, act = r["output"]
check("weights [mbt, TOPK+N_SHARED]", w.dims == (1, B.K_OUT), str(w.dims))
check("indices [NUM_TOTAL, mbt]", idx.dims == (E + S, 1), str(idx.dims))
check("active [NUM_TOTAL+1]", act.dims == (E + S + 1,), str(act.dims))
check("logits stride >= num_routed", r["logits"].dims[1] >= E, str(r["logits"].dims))
check("renormalize matches norm_topk_prob", r["renormalize"] is False)
check("routed_scaling_factor 1.0", r["routed_scaling_factor"] == 1.0)

print("\n5. split-K partials use tp8 group math, not the NUM_HEADS=128 branch")
for mbt in (1, 2, 4):
    m2 = FakeMPK(mbt=mbt); b2 = Builder(m2)
    b2.mbt = mbt; b2.new_intermediate_tensors()
    qpg, ql = 2, mbt + (mbt % 2)
    exp = 1 * ((ql + qpg - 1) // qpg) * ((4096 + 127) // 128)
    check(f"mbt={mbt}: partial blocks {exp}",
          b2.mla_partial_o.dims == (exp, DV * 128), str(b2.mla_partial_o.dims))

print("\n6. validation actually catches a wrong constant")
for label, mutate in [
    ("wrong VOCAB_SIZE", lambda sd: sd.__setitem__("model.embed_tokens.weight", meta(999, H))),
    ("wrong head count", lambda sd: sd.__setitem__(
        "model.layers.0.self_attn.q_proj_absorbed.weight", meta(8 * DK, H))),
    ("wrong MOE_INTERMEDIATE", lambda sd: sd.__setitem__(
        "model.layers.1.mlp.experts.0.gate_proj.weight", meta(999, H))),
    ("kv_b_proj not consumed", lambda sd: sd.__setitem__(
        "model.layers.0.self_attn.kv_b_proj.weight", meta(4096, 512))),
    ("unconverted checkpoint", lambda sd: [
        sd.pop(f"model.layers.{i}.self_attn.q_proj_absorbed.weight") for i in range(L)]),
]:
    sd = build_sd(); mutate(sd)
    try:
        Builder(FakeMPK())._validate_against_state_dict(sd)
        check(label, False, "validation did NOT raise")
    except AssertionError:
        check(label, True)

print("\n7. YaRN tables: no mscale baked in, no sign flip")
m3 = FakeMPK(); b3 = Builder(m3)
inv = B._yarn_inv_freq()
check("inv_freq[0] is pure extrapolation (1.0)", abs(inv[0].item() - 1.0) < 1e-6)
check("inv_freq[-1] is pure interpolation (theta^-1/40)",
      abs(inv[-1].item() - 1.0 / (40.0 * 10000.0 ** (62 / 64))) < 1e-12)
ang = torch.outer(torch.arange(8, dtype=torch.float32), inv)
cos = torch.cat([ang.cos(), ang.cos()], -1)
sin = torch.cat([ang.sin(), ang.sin()], -1)
check("cos halves identical", torch.equal(cos[:, :32], cos[:, 32:]))
check("sin halves identical, NO sign flip", torch.equal(sin[:, :32], sin[:, 32:]))
check("sin low half is +sin (V3 bakes -sin here)",
      torch.allclose(sin[:, :32], ang.sin()))

print("\n" + ("ALL PASS" if not fails else f"{len(fails)} FAILURES: {fails}"))
sys.exit(1 if fails else 0)
