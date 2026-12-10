"""8-stage continuous zero-bubble pipeline trainer for deepseek-ai/DeepSeek-V4.1-Flash early routers.

Why this gives ~6-7x speedup with ZERO stale gradients and BIT-IDENTICAL math to router_deepseek_v41.py:
  1. The 552B backbone is 100% frozen (no backward pass through the backbone).
  2. Every layer L has its own independent LagRouter[L] and AdamW[L] optimizer.
  3. Launch 8 processes (torchrun --standalone --nproc_per_node=8), one per H200 GPU. Rank r owns
     backbone layers [5r .. 5r+4] and those same 5 layers of all router variants (~66 GB/GPU).
  4. Within each chunk of N steps (e.g. CHUNK_STEPS=250, 97.3% pipeline efficiency), at pipeline tick t:
       - Rank 0 executes layers 0..4  on step s = t      (full BATCH=8, 8192 tokens -> zero M-padding loss)
       - Rank 1 executes layers 5..9  on step s = t - 1
       - ...
       - Rank 7 executes layers 35..39 on step s = t - 7
     Stage outputs (h, pre_mix, emb, 8-layer hs window, needed shared_attn caches, 144-byte acc) are
     exchanged concurrently via NVLink dist.batch_isend_irecv (~1.5 ms vs ~2.3 s stage compute).
  5. Fully compatible with router_deepseek_v41.py's data cache, results.json, export/*.npz, and
     monolithic ckpt.pt (seamlessly imports existing ckpt.pt on first launch, then writes parallel
     per-rank 5.4 GB shards under RUN_DIR/ckpt_pp8/ in ~12 s).
"""
import atexit, concurrent.futures, gc, json, math, os, shutil, signal, sys, tempfile, threading, time, types, zlib

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402

_cli.parse(__doc__, __file__, [
    ("--repo", "REPO", None, "Hugging Face repository of the release (default deepseek-ai/DeepSeek-V4.1-Flash)"),
    ("--model-dir", "LOCAL_SRC", None, "a local copy of the release (config, tokenizer, inference/, encoding/, safetensors)"),
    ("--run", "RUN", None, "run name (default dsv41_r_main, or dsv41_r_smoke with SMOKE=1)"),
    ("--run-dir", "RUN_DIR", None, "where the data cache, checkpoints, exports and results.json go (default runs/RUN)"),
    ("--data-dir", "DATA_DIR", None, "another run's tokenized data cache, read only"),
    ("--work-dir", "LOCAL", None, "scratch space (default: temp dir, deleted at exit)"),
    ("--hf-cache", "HF_CACHE", None, "Hugging Face hub cache dir"),
    ("--results-copy", "OUT_COPY", None, "also copy results.json to this file after every save"),
    ("--done-file", "DONE_FILE", None, "file created atomically only after training, export and evaluation all succeed"),
])

t00 = time.time()
E = os.environ.get
REPO = E("REPO", "deepseek-ai/DeepSeek-V4.1-Flash")
SMOKE = bool(int(E("SMOKE", "0")))
TINY = bool(int(E("TINY", "0")))
DATA_SYNTH = bool(int(E("DATA_SYNTH", "1" if TINY else "0")))
RUN = E("RUN", "dsv41_r_smoke" if SMOKE else ("dsv41_r_tiny" if TINY else "dsv41_r_main"))
RUN_DIR = E("RUN_DIR", os.path.join("runs", RUN))
OUT_COPY = E("OUT_COPY", "")
DONE_FILE = E("DONE_FILE", "")
SEQ = int(E("SEQ", "64" if TINY else "1024"))
BATCH = int(E("BATCH", "4" if TINY else "8"))
EVAL_BATCH = int(E("EVAL_BATCH", "4" if TINY else "8"))
PARTS = E("PARTS", "wiki web chat code agent").split()
TRAIN_TOKENS = int(float(E("TRAIN_TOKENS", str(20 * BATCH * SEQ) if TINY else (str(200 * BATCH * SEQ) if SMOKE else "120e6"))))
N_HELD = int(E("N_HELD", "4" if TINY else ("8" if SMOKE else "64")))
RECALL_WINDOWS = int(E("RECALL_WINDOWS", "4" if TINY else ("8" if SMOKE else "16")))
GRID_WINDOWS = int(E("GRID_WINDOWS", "4" if TINY else ("8" if SMOKE else "32")))
HOLD_MOD = int(E("HOLD_MOD", "10" if SMOKE else "20"))
AGENT_CAP = int(E("AGENT_CAP", "8192"))
AGENT_MIX = {k: float(v) for k, v in (s.split(":") for s in E("AGENT_MIX", "hermes:0.4 openhands:0.3 swesmith:0.3").split())}
CODE_SHARDS = [int(s) for s in E("CODE_SHARDS", "73 77 81 91 93 50 57 0 9 87 86 34 18 20 38 28 65 85 89").split()]
CODE_MAX_CHARS = int(E("CODE_MAX_CHARS", "32000"))

FULL_LAGS = [int(k) for k in E("FULL_LAGS", "1 2" if TINY else "1 2 4 6 8").split()]
HID = int(E("HID", "64" if TINY else "512"))
LIN = [int(k) for k in E("LIN", "2" if TINY else "2 4 6 8").split()]
NOLAST = [int(k) for k in E("NOLAST", "").split()]
TRANSPLANT = [int(k) for k in E("TRANSPLANT", "1 2" if TINY else "1 2 4 6 8").split()]
PREVTOK = bool(int(E("PREVTOK", "1")))
DATA_DIR = E("DATA_DIR", "")
LR = float(E("LR", "1e-3"))
WARMUP = int(E("WARMUP", "10" if TINY else "200"))
REWARM = int(E("REWARM", "100"))
TF32 = bool(int(E("TF32", "1")))
SEED = int(E("SEED", "0"))
LOG_EVERY = int(E("LOG_EVERY", "5" if TINY else ("10" if SMOKE else "50")))
EVAL_EVERY = int(E("EVAL_EVERY", "10" if TINY else ("100" if SMOKE else "500")))
CKPT_EVERY = int(E("CKPT_EVERY", "10" if TINY else ("100" if SMOKE else "250")))
CHUNK_STEPS = int(E("CHUNK_STEPS", str(min(EVAL_EVERY, CKPT_EVERY)) if (TINY or SMOKE) else "250"))
CKPT_MINUTES = float(E("CKPT_MINUTES", "15"))
CKPT_OPT = bool(int(E("CKPT_OPT", "1")))
STOP_AFTER_STEP = int(E("STOP_AFTER_STEP", "0"))
STEPS_CAP = int(E("STEPS_CAP", "0"))
PLATEAU_TOL = float(E("PLATEAU_TOL", "0"))
PLATEAU_EVALS = int(E("PLATEAU_EVALS", "4"))
MIN_TOKENS = int(float(E("MIN_TOKENS", "100e6")))
K_LIST = tuple(int(v) for v in E("KLIST", "6 10 12 16").split())
RECORD_BYTES = int(E("RECORD_BYTES", "18808832"))
BASE_CELL = E("BASE_CELL", "4:3" if TINY else "10:3")
GRID_M = [int(v) for v in E("GRID_M", "6 10 12 16").split()]
GRID_W = [int(v) for v in E("GRID_W", "3 7 15").split()]
GRID_CAPS = E("GRID_CAPS", "none 16 32 64").split()
GRIDX = E("GRIDX", "4:3 6:3:c8" if TINY else ("10:3 12:3:c32" if SMOKE else ""))
GRID_VARS = E("GRID_VARS", "none" if SMOKE else "auto")
GRID_N_AUTO = int(E("GRID_N_AUTO", "1" if (SMOKE or TINY) else "2"))
GRID_LAG = int(E("GRID_LAG", str(max(FULL_LAGS or LIN or [4]))))
BASE_VARS = E("BASE_VARS", "lag_max" if SMOKE else "all")
EXPORT_VARS = E("EXPORT_VARS", "all")
KNOWN_CHECK = bool(int(E("KNOWN_CHECK", "0" if TINY else "1")))
PROBE_ONLY = bool(int(E("PROBE_ONLY", "0")))
EXPORT_DIR = E("EXPORT_DIR", "")
FINAL_CKPT = bool(int(E("FINAL_CKPT", "1")))
ENGRAM_CPU = bool(int(E("ENGRAM_CPU", "1")))

# ---------------------------------------------------------------- distributed setup
RANK = int(E("RANK", "0"))
LOCAL_RANK = int(E("LOCAL_RANK", "0"))
WORLD_SIZE = int(E("WORLD_SIZE", "1"))
USE_GPU = (not TINY) and torch.cuda.is_available()
BACKEND = "nccl" if USE_GPU else "gloo"
if USE_GPU:
    torch.cuda.set_device(LOCAL_RANK)
    DEV = torch.device(f"cuda:{LOCAL_RANK}")
    if TF32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
else:
    DEV = torch.device("cpu")
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 8) // max(1, WORLD_SIZE))))

if WORLD_SIZE > 1:
    dist.init_process_group(backend=BACKEND, timeout=torch.distributed.constants.default_pg_timeout)
IS_FIRST = RANK == 0
IS_LAST = RANK == WORLD_SIZE - 1

GOT_SIGTERM = False


def _on_sigterm(signum, frame):
    global GOT_SIGTERM
    GOT_SIGTERM = True
    if IS_FIRST:
        print("SIGTERM_RECEIVED will checkpoint and exit at chunk boundary", flush=True)


signal.signal(signal.SIGTERM, _on_sigterm)
os.makedirs(RUN_DIR, exist_ok=True)


def log(_tag, **kw):
    if IS_FIRST or _tag in ("STEP",):
        print(_tag + " " + json.dumps(kw), flush=True)


def sync_flag(flag: bool) -> bool:
    if WORLD_SIZE == 1:
        return flag
    t = torch.tensor([1 if flag else 0], dtype=torch.int64, device=DEV)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(int(t.item()))


def p2p_exchange(send_list, recv_list):
    if WORLD_SIZE == 1:
        return
    if USE_GPU:
        ops = []
        if send_list is not None:
            for t in send_list:
                ops.append(dist.P2POp(dist.isend, t.contiguous(), RANK + 1))
        if recv_list is not None:
            for t in recv_list:
                ops.append(dist.P2POp(dist.irecv, t, RANK - 1))
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
    else:
        if RANK % 2 == 0:
            if send_list is not None:
                for t in send_list:
                    dist.send(t.contiguous(), dst=RANK + 1)
            if recv_list is not None:
                for t in recv_list:
                    dist.recv(t, src=RANK - 1)
        else:
            if recv_list is not None:
                for t in recv_list:
                    dist.recv(t, src=RANK - 1)
            if send_list is not None:
                for t in send_list:
                    dist.send(t.contiguous(), dst=RANK + 1)


from huggingface_hub import get_token, snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

HF_TOKEN = get_token()
if IS_FIRST:
    log("START_PP", run=RUN, run_dir=RUN_DIR, world_size=WORLD_SIZE, backend=BACKEND, chunk_steps=CHUNK_STEPS,
        smoke=SMOKE, tiny=TINY, node=os.uname().nodename, pool_attempt=E("POOL_ATTEMPT", "0"),
        gpu=torch.cuda.get_device_name(LOCAL_RANK) if USE_GPU else "cpu")

# ---------------------------------------------------------------- release files & tokenizer
if os.path.isdir(E("LOCAL_SRC", "")):
    SRC = E("LOCAL_SRC")
else:
    local_tmp = E("LOCAL") or tempfile.mkdtemp(prefix="dsv41_pp_")
    if not E("LOCAL") and IS_FIRST:
        atexit.register(lambda: shutil.rmtree(local_tmp, ignore_errors=True))
    cache_dir = E("HF_CACHE") or os.path.join(local_tmp, "hf")
    if IS_FIRST:
        SRC = snapshot_download(REPO, cache_dir=cache_dir, token=HF_TOKEN,
                                allow_patterns=["*.json", "*.py", "*.jinja", "*.txt", "LICENSE"] if TINY else None)
    else:
        SRC = ""
    if WORLD_SIZE > 1:
        box = [SRC]
        dist.broadcast_object_list(box, src=0)
        SRC = box[0]

tok = AutoTokenizer.from_pretrained(SRC)
with open(os.path.join(SRC, "inference", "config.json"), encoding="utf-8") as fh:
    RAW_INF_CFG = json.load(fh)

if TINY:
    D, NL, NE, K, VOCAB_SIZE = 128, 6, 16, 4, 5000
else:
    D = int(RAW_INF_CFG["dim"])
    NL = int(RAW_INF_CFG["n_layers"])
    NE = int(RAW_INF_CFG["n_routed_experts"])
    K = int(RAW_INF_CFG["n_activated_experts"])
    VOCAB_SIZE = int(RAW_INF_CFG["vocab_size"])

assert NL % WORLD_SIZE == 0, f"n_layers={NL} must be divisible by world_size={WORLD_SIZE}"
L_PER_RANK = NL // WORLD_SIZE
L0 = RANK * L_PER_RANK
L1 = L0 + L_PER_RANK

# ---------------------------------------------------------------- variants
VARS = {}
for k in FULL_LAGS:
    VARS[f"full_k{k}_h{HID}"] = ("full", k, HID)
for k in LIN:
    VARS[f"lin_k{k}"] = ("full", k, 0)
for k in NOLAST:
    VARS[f"nolast_k{k}_h{HID}"] = ("nolast", k, HID)
for k in TRANSPLANT:
    VARS[f"transplant_k{k}"] = ("transplant", k, 0)
if PREVTOK:
    VARS["prevtok"] = ("prevtok", 0, 0)

NAMES = list(VARS)
ZERO = [n for n in NAMES if VARS[n][0] in ("transplant", "prevtok")]
TRAINED = [n for n in NAMES if n not in ZERO]
MAXLAG = max([0] + [k for _, k, _ in VARS.values()])


def n_blocks(feats, k, L):
    if feats in ("transplant", "prevtok"):
        return 1
    if feats == "full":
        return 3 if (k > 0 and L >= k) else 2
    return 2 if (k > 0 and L >= k) else 1


def var_cost(name):
    f, k, H = VARS[name]
    zero = name in ZERO
    params, flops = 0, 0
    for L in range(NL):
        n_in = n_blocks(f, k, L) * D
        if zero:
            fl, p = 2 * n_in * NE, 0
        else:
            p = D + n_in * NE + NE + ((n_in * H + H + H * NE + NE) if H else 0)
            fl = 2 * (n_in * NE + n_in * H + H * NE)
        params += p
        flops += fl
    return {"feats": f, "lag": k, "hidden": H, "params": params, "flops_per_token_fwd": flops,
            "fp32_mb": round(params * 4 / 1e6, 1), "bf16_mb": round(params * 2 / 1e6, 1), "trained": not zero}


VAR_INFO = {n: var_cost(n) for n in NAMES}
if IS_FIRST:
    log("VARIANTS", n=len(NAMES), trained=len(TRAINED), total_params=sum(v["params"] for v in VAR_INFO.values()),
        layers_per_rank=L_PER_RANK, params={n: v["params"] for n, v in VAR_INFO.items()})

# ---------------------------------------------------------------- cached data (must match router_deepseek_v41.py)
DATA_VERSION = 3
DCFG = {"version": DATA_VERSION, "repo": REPO, "seq": SEQ, "parts": PARTS, "train_tokens": TRAIN_TOKENS, "n_held": N_HELD,
        "hold_mod": HOLD_MOD, "agent_cap": AGENT_CAP, "agent_mix": AGENT_MIX, "code_shards": CODE_SHARDS,
        "code_max_chars": CODE_MAX_CHARS, "synth": DATA_SYNTH, "tiny": TINY}
N_TRAIN_PART = max(1, TRAIN_TOKENS // SEQ // len(PARTS))
DCACHE = os.path.join(DATA_DIR or RUN_DIR, "data")


def load_data():
    t0 = time.time()
    os.makedirs(DCACHE, exist_ok=True)
    if DATA_SYNTH:
        if IS_FIRST:
            for p in PARTS:
                path = os.path.join(DCACHE, f"{p}.pt")
                if not os.path.exists(path):
                    g = torch.Generator().manual_seed(zlib.crc32(p.encode()))
                    hi = min(5000, VOCAB_SIZE)
                    ev = torch.randint(0, hi, (N_HELD, SEQ), dtype=torch.int32, generator=g)
                    tr = torch.randint(0, hi, (N_TRAIN_PART, SEQ), dtype=torch.int32, generator=g)
                    torch.save({"cfg": DCFG, "eval": ev, "train": tr, "meta": {"synthetic": True}}, path + ".tmp")
                    os.replace(path + ".tmp", path)
        if WORLD_SIZE > 1:
            dist.barrier()
    evals, trains = {}, []
    for p in PARTS:
        path = os.path.join(DCACHE, f"{p}.pt")
        assert os.path.exists(path), f"Missing cached dataset {path}; build it first via DATA_ONLY=1 router_deepseek_v41.py"
        blob = torch.load(path, map_location="cpu", weights_only=False)
        assert blob.get("cfg") == DCFG, f"data cache {path} config mismatch"
        evals[p] = blob["eval"]
        trains.append(blob["train"])
    train = torch.cat(trains, dim=0)
    perm = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED))
    train = train[perm]
    meta = {"eval_tokens": {p: int(v.numel()) for p, v in evals.items()}, "train_tokens": int(train.numel())}
    if IS_FIRST:
        log("DATA", **meta, s=round(time.time() - t0))
    return evals, train, meta


EVALS, TRAIN, DATA_META = load_data()

# ---------------------------------------------------------------- model import & stage loading
def _install_cpu_kernel_stub():
    mod = types.ModuleType("kernel")

    def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        if inplace:
            return x
        return x, x.new_ones(*x.shape[:-1], x.shape[-1] // block_size, dtype=torch.float32)

    def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
        if inplace:
            return x
        return x, x.new_ones(*x.shape[:-1], x.shape[-1] // block_size, dtype=torch.float32)

    def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
        return F.linear(a.to(b.dtype), b)

    def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
        return F.linear(a.to(b.dtype), b)

    def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        b, s, _ = mixes.size()
        m = mixes.float()
        pre = torch.sigmoid(m[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
        post = 2.0 * torch.sigmoid(m[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
        c = (m[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]).view(b, s, hc_mult, hc_mult)
        c = c.softmax(-1) + eps
        c = c / (c.sum(-2, keepdim=True) + eps)
        for _ in range(sinkhorn_iters - 1):
            c = c / (c.sum(-1, keepdim=True) + eps)
            c = c / (c.sum(-2, keepdim=True) + eps)
        return pre, post, c

    def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        b, s, h, d = q.shape
        valid = topk_idxs >= 0
        safe_idx = topk_idxs.clamp_min(0)
        kv_g = kv.unsqueeze(1).expand(b, s, -1, d).gather(2, safe_idx.long().unsqueeze(-1).expand(-1, -1, -1, d))
        scores = torch.einsum("bshd,bskd->bshk", q.float(), kv_g.float()) * softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(2), -1e30)
        sink = attn_sink.float().view(1, 1, h, 1).expand(b, s, h, 1)
        probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
        probs = probs.masked_fill(~valid.unsqueeze(2), 0.0)
        return torch.einsum("bshk,bskd->bshd", probs, kv_g.float()).to(q.dtype)

    mod.act_quant = act_quant
    mod.fp4_act_quant = fp4_act_quant
    mod.fp8_gemm = fp8_gemm
    mod.fp4_gemm = fp4_gemm
    mod.hc_split_sinkhorn = hc_split_sinkhorn
    mod.sparse_attn = sparse_attn
    sys.modules["kernel"] = mod


sys.path.insert(0, os.path.join(SRC, "inference"))
if not USE_GPU:
    _install_cpu_kernel_stub()
import model as ds_model  # noqa: E402

_WIN_IDX_CACHE = {}


def _get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int):
    key = (window_size, bsz, seqlen, start_pos)
    res = _WIN_IDX_CACHE.get(key)
    if res is not None:
        return res
    if start_pos == 0:
        end = torch.arange(seqlen, device=DEV).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=DEV)
        idxs = torch.where(idxs > end, -1, idxs)
    else:
        oldest = start_pos % window_size + 1
        idxs = torch.cat([torch.arange(oldest, window_size, device=DEV), torch.arange(oldest, device=DEV)])
        idxs = torch.where(idxs > start_pos, -1, idxs)
    res = idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()
    if len(_WIN_IDX_CACHE) > 64:
        _WIN_IDX_CACHE.clear()
    _WIN_IDX_CACHE[key] = res
    return res


ds_model.get_window_topk_idxs = _get_window_topk_idxs


def make_model_args():
    if TINY:
        return ds_model.ModelArgs(
            max_batch_size=max(BATCH, EVAL_BATCH), max_seq_len=max(SEQ, 64),
            dtype="bf16", expert_dtype=None, vocab_size=VOCAB_SIZE,
            dim=D, moe_inter_dim=64, n_layers=NL, n_mtp_layers=0,
            n_heads=8, n_routed_experts=NE, n_shared_experts=1, n_activated_experts=K,
            score_func="sqrtsoftplus", route_scale=1.5, swiglu_limit=10.0,
            q_lora_rank=64, head_dim=64, rope_head_dim=32, o_groups=4, o_lora_rank=32,
            window_size=32, compress_ratios=(0, 0, 2, 2, 1, 1),
            kv_source_layers=(2, 4), index_source_layers=(2, 4),
            index_n_heads=4, index_head_dim=32, index_topk=16,
            candidate_source_layer=4, candidate_topk_blocks=8, candidate_block_size=4,
            hc_mult=4, hc_sinkhorn_iters=10, engram_layer_ids=(),
            vision_n_layers=0, dspark_block_size=0,
        )
    cfg = dict(RAW_INF_CFG)
    cfg["max_batch_size"] = max(BATCH, EVAL_BATCH)
    cfg["max_seq_len"] = SEQ
    cfg["vision_n_layers"] = 0
    cfg["n_mtp_layers"] = 0
    cfg["dspark_block_size"] = 0
    cfg["compress_ratios"] = tuple(cfg["compress_ratios"][: cfg["n_layers"]])
    for k_ in ("kv_source_layers", "index_source_layers", "engram_layer_ids", "engram_num_embeddings", "dspark_target_layer_ids"):
        if k_ in cfg and isinstance(cfg[k_], list):
            cfg[k_] = tuple(cfg[k_])
    return ds_model.ModelArgs(**cfg)


def dequant_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_b = weight.size(0) // scale.size(0)
    in_b = weight.size(1) // scale.size(1)
    assert (out_b, in_b) in ((32, 32), (128, 128)), (weight.shape, scale.shape)
    w = weight.unflatten(0, (-1, out_b)).unflatten(-1, (-1, in_b)).float() * scale[:, None, :, None].float()
    return w.flatten(2, 3).flatten(0, 1).bfloat16()


def reattach_scales(mod):
    for m in mod.modules():
        if isinstance(m, ds_model.Linear) and m.scale is not None:
            m.weight.scale = m.scale


def patch_engram_cpu(layer):
    emb = layer.engram.embed
    emb.to("cpu")

    def fwd_cpu(indices: torch.Tensor) -> torch.Tensor:
        idx_cpu = indices.cpu()
        vals = F.embedding(idx_cpu, emb.weight).to(DEV, non_blocking=True)
        scs = F.embedding(idx_cpu, emb.scale).to(DEV, non_blocking=True)
        out = vals.float().unflatten(-1, (-1, emb.block_size)) * scs.float().unsqueeze(-1)
        return out.flatten(-2).to(torch.bfloat16)

    emb.forward = fwd_cpu


def reinit_local_buffers(local_layers, args):
    ds_model.precompute_freqs_cis.cache_clear()
    for layer in local_layers:
        attn = layer.attn
        attn.window_kv_cache = torch.zeros(args.max_batch_size, args.window_size, attn.head_dim, dtype=torch.bfloat16, device=DEV)
        if attn.is_kv_source:
            attn.compress_kv_cache = torch.zeros(args.max_batch_size, args.max_seq_len // attn.compress_ratio, attn.head_dim,
                                                 dtype=torch.bfloat16, device=DEV)
            if attn.compressor.compress_ratio > 1:
                st = (args.max_batch_size, attn.compressor.compress_ratio, attn.head_dim)
                attn.compressor.kv_state = torch.zeros(st, dtype=torch.float32, device=DEV)
                attn.compressor.score_state = torch.full(st, -torch.inf, dtype=torch.float32, device=DEV)
        if attn.is_index_source and attn.indexer.owns_k:
            attn.indexer.k_cache = torch.zeros(args.max_batch_size, args.max_seq_len // attn.compress_ratio,
                                               args.index_head_dim, dtype=torch.bfloat16, device=DEV)
        orig_sl, rtheta = (args.original_seq_len, args.compress_rope_theta) if attn.compress_ratio else (0, args.rope_theta)
        attn.freqs_cis = ds_model.precompute_freqs_cis(
            attn.rope_head_dim, args.max_seq_len, orig_sl, rtheta, args.rope_factor, args.beta_fast, args.beta_slow
        ).to(DEV)
        if attn.indexer is not None:
            attn.indexer.freqs_cis = attn.freqs_cis


class StageModel(nn.Module):
    """Holds only this rank's layers [L0..L1-1], plus embed (rank 0) and norm/head (last rank)."""
    def __init__(self, args, embed, layers, norm, head, engram_hash):
        super().__init__()
        self.hc_mult = args.hc_mult
        self.embed = embed
        self.layers = nn.ModuleList(layers)
        self.norm = norm
        self.head = head
        self.engram_hash = engram_hash


def build_and_load_stage():
    t_ld = time.time()
    args = make_model_args()
    # Keep inference/model.py at TP=1 (world_size=1, rank=0): we use our own distributed group for PP!
    orig_ds_dist = ds_model.dist
    ds_model.dist = types.SimpleNamespace(is_initialized=lambda: False)
    try:
        with ds_model.set_dtype(torch.bfloat16):
            if TINY:
                torch.manual_seed(1)
                m = ds_model.Transformer(args, tokenizer=None)
                assert ds_model.world_size == 1 and ds_model.rank == 0
                with torch.no_grad():
                    for p_ in m.parameters():
                        p_.normal_(0, 0.05)
                    for layer in m.layers:
                        layer.ffn.gate.bias.zero_()
                        layer.attn.attn_sink.zero_()
                embed = m.embed.to(DEV) if IS_FIRST else None
                norm = m.norm.to(DEV) if IS_LAST else None
                head = m.head.to(DEV) if IS_LAST else None
                local_layers = [m.layers[L].to(DEV) for L in range(L0, L1)]
                reinit_local_buffers(local_layers, args)
                stage = StageModel(args, embed, local_layers, norm, head, None)
                stage.eval()
                for p_ in stage.parameters():
                    p_.requires_grad_(False)
                return stage, args

            # Real model: construct on meta, materialize ONLY this rank's slice!
            orig_hash_cls = ds_model.NgramHashState
            ds_model.NgramHashState = lambda *a, **kw: None
            try:
                with torch.device("meta"):
                    m = ds_model.Transformer(args, tokenizer=None)
            finally:
                ds_model.NgramHashState = orig_hash_cls
            assert ds_model.world_size == 1 and ds_model.rank == 0
    finally:
        ds_model.dist = orig_ds_dist
    with ds_model.set_dtype(torch.bfloat16):

        has_local_engram = any(m.layers[L].engram is not None for L in range(L0, L1))
        engram_hash = ds_model.NgramHashState(args, m.engram_layout, tok) if (has_local_engram and m.engram_layout is not None) else None

        embed = m.embed if IS_FIRST else None
        norm = m.norm if IS_LAST else None
        head = m.head if IS_LAST else None
        if embed is not None:
            embed.to_empty(device=DEV)
        if norm is not None:
            norm.to_empty(device=DEV)
        if head is not None:
            head.to_empty(device=DEV)

        local_layers = []
        for L in range(L0, L1):
            layer = m.layers[L]
            engram_mod = layer.engram
            engram_emb = engram_mod.embed if engram_mod is not None else None
            if engram_emb is not None and ENGRAM_CPU:
                engram_mod.embed = None
            layer.to_empty(device=DEV)
            if engram_emb is not None and ENGRAM_CPU:
                engram_emb.to_empty(device="cpu")
                engram_mod.embed = engram_emb
                patch_engram_cpu(layer)
            local_layers.append(layer)
        del m
        gc.collect()

        stage = StageModel(args, embed, local_layers, norm, head, engram_hash)
        reattach_scales(stage)
        reinit_local_buffers(local_layers, args)

        # Map canonical checkpoint parameter names -> Parameter objects owned by this rank
        sd = {}
        if embed is not None:
            for k_, p_ in embed.named_parameters():
                sd[f"embed.{k_}"] = p_
        if norm is not None:
            for k_, p_ in norm.named_parameters():
                sd[f"norm.{k_}"] = p_
        if head is not None:
            for k_, p_ in head.named_parameters():
                sd[f"head.{k_}"] = p_
        for idx, L in enumerate(range(L0, L1)):
            for k_, p_ in local_layers[idx].named_parameters():
                sd[f"layers.{L}.{k_}"] = p_

        wm = json.load(open(os.path.join(SRC, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
        # Filter to ONLY shards that contain at least one key needed by this rank
        need_shards = {}
        for k, fn in wm.items():
            name = k[len("model."):] if k.startswith("model.") else k
            if name in sd or (
                (name.endswith("wo_a.weight") or name.endswith("wo_a.scale"))
                and (name.rsplit(".", 1)[0] + ".weight") in sd
            ):
                need_shards.setdefault(fn, []).append(k)

        expected = set(sd.keys())
        loaded = set()
        wo_a_pend = {}
        meta_lock = threading.Lock()
        dev_lock = threading.Lock()
        ordered_shards = sorted(need_shards, key=lambda fn: -os.path.getsize(os.path.join(SRC, fn)))
        load_workers = max(1, int(E("LOAD_WORKERS", "4")))

        def _load_shard(fn):
            fpath = os.path.join(SRC, fn)
            local_loaded = []
            with safe_open(fpath, framework="pt", device="cpu") as f:
                for k in need_shards[fn]:
                    name = k[len("model."):] if k.startswith("model.") else k
                    if name.endswith("wo_a.weight") or name.endswith("wo_a.scale"):
                        base = name.rsplit(".", 1)[0]
                        t_w = f.get_tensor(k)
                        pair = None
                        with meta_lock:
                            wo_a_pend.setdefault(base, {})[name.rsplit(".", 1)[1]] = t_w
                            if len(wo_a_pend[base]) == 2:
                                pair = wo_a_pend.pop(base)
                        if pair is not None:
                            w_bf16 = dequant_wo_a(pair["weight"], pair["scale"])
                            wkey = base + ".weight"
                            p = sd[wkey]
                            with dev_lock:
                                if USE_GPU:
                                    torch.cuda.set_device(DEV)
                                p.data.copy_(w_bf16.to(p.device))
                            local_loaded.append(wkey)
                        continue
                    t = f.get_tensor(k)
                    p = sd[name]
                    if "experts." in name and "shared_experts" not in name and t.dtype == torch.int8:
                        t = t.view(torch.float4_e2m1fn_x2)
                    elif t.dtype != p.dtype:
                        t = t.to(p.dtype)
                    assert tuple(t.shape) == tuple(p.shape), (name, t.shape, p.shape)
                    with dev_lock:
                        if USE_GPU and p.device.type == "cuda":
                            torch.cuda.set_device(DEV)
                        p.data.copy_(t.to(p.device))
                    local_loaded.append(name)
            with meta_lock:
                loaded.update(local_loaded)

        with concurrent.futures.ThreadPoolExecutor(max_workers=load_workers) as ex:
            for fut in [ex.submit(_load_shard, fn) for fn in ordered_shards]:
                fut.result()

        assert not wo_a_pend, f"rank {RANK} unpaired wo_a: {list(wo_a_pend)}"
        missing = expected - loaded
        assert not missing, f"rank {RANK} missing {len(missing)} tensors: {sorted(missing)[:10]}"
        stage.eval()
        for p_ in stage.parameters():
            p_.requires_grad_(False)
        load_s = round(time.time() - t_ld, 1)
        if WORLD_SIZE > 1:
            all_s = [None] * WORLD_SIZE
            dist.all_gather_object(all_s, {"rank": RANK, "s": load_s, "shards": len(ordered_shards), "tensors": len(loaded)})
            if IS_FIRST:
                log("LOADED_PP", max_s=max(x["s"] for x in all_s), per_rank=all_s)
        else:
            log("LOADED_PP", max_s=load_s, shards=len(ordered_shards), tensors=len(loaded))
        return stage, args


STAGE, MARGS = build_and_load_stage()
LOCAL_BLOCKS = [layer.ffn for layer in STAGE.layers]

# ---------------------------------------------------------------- fast FP4 experts (local layers)
def prepare_fast_experts():
    if not USE_GPU or TINY or LOCAL_BLOCKS[0].experts[0].w1.weight.dtype != torch.float4_e2m1fn_x2:
        return [None] * L_PER_RANK
    t_fe = time.time()
    import kernel as ds_kernel  # noqa: E402

    inter_dim = LOCAL_BLOCKS[0].experts[0].w1.out_features
    swiglu_lim = float(LOCAL_BLOCKS[0].experts[0].swiglu_limit)
    tl_dtype = ds_kernel.FE8M0 if ds_model.scale_dtype == torch.float8_e8m0fnu else ds_kernel.FP32
    torch.cuda.set_device(DEV)
    k_up = ds_kernel.fp4_gemm_kernel(2 * inter_dim, D, act_block_size=ds_model.fp8_block_size, scale_dtype=tl_dtype)
    k_down = ds_kernel.fp4_gemm_kernel(D, inter_dim, act_block_size=ds_model.fp8_block_size, scale_dtype=tl_dtype)
    res = []
    for blk in LOCAL_BLOCKS:
        w13_list, s13_list, w2_list, s2_list = [], [], [], []
        for e in blk.experts:
            w13 = torch.cat([e.w1.weight.data.view(torch.uint8), e.w3.weight.data.view(torch.uint8)], dim=0).contiguous().view(torch.float4_e2m1fn_x2)
            s13 = torch.cat([e.w1.scale.data.view(torch.uint8), e.w3.scale.data.view(torch.uint8)], dim=0).contiguous().view(torch.float8_e8m0fnu)
            w13_list.append(w13)
            s13_list.append(s13)
            w2_list.append(e.w2.weight.data)
            s2_list.append(e.w2.scale.data)
        res.append((w13_list, s13_list, w2_list, s2_list, k_up, k_down, inter_dim, swiglu_lim))
    if WORLD_SIZE > 1:
        dist.barrier()
    if IS_FIRST:
        log("FAST_EXPERTS_READY", s=round(time.time() - t_fe, 1), inter_dim=inter_dim, swiglu_lim=swiglu_lim)
    return res


FAST_EXP = prepare_fast_experts()

# ---------------------------------------------------------------- local routers & optimizers (fp32!)
class LagRouter(nn.Module):
    def __init__(self, n_in_blocks, hidden):
        super().__init__()
        n_in = n_in_blocks * D
        self.emb_norm = nn.RMSNorm(D, dtype=torch.float32)
        self.lin = nn.Linear(n_in, NE, bias=True, dtype=torch.float32)
        nn.init.normal_(self.lin.weight, std=n_in**-0.5)
        nn.init.zeros_(self.lin.bias)
        if hidden:
            self.mlp = nn.Sequential(
                nn.Linear(n_in, hidden, dtype=torch.float32),
                nn.GELU(),
                nn.Linear(hidden, NE, dtype=torch.float32),
            )
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)
        else:
            self.mlp = None

    def forward(self, emb, *states):
        x = torch.cat([self.emb_norm(emb.float())] + [s.float() for s in states], dim=-1)
        return self.lin(x) if self.mlp is None else self.lin(x) + self.mlp(x)


ROUT, OPT = {}, {}
with ds_model.set_dtype(torch.float32):
    for n in TRAINED:
        f, k, H = VARS[n]
        # Exact RNG match with router_deepseek_v41.py: instantiate 0..NL-1 on CPU, keep [L0..L1-1]
        torch.manual_seed(SEED * 1000 + zlib.crc32(n.encode()) % 1000)
        local_mods = []
        for L in range(NL):
            mod = LagRouter(n_blocks(f, k, L), H)
            if L0 <= L < L1:
                local_mods.append(mod.to(DEV))
        ROUT[n] = nn.ModuleList(local_mods)


def make_opts():
    for n in TRAINED:
        OPT[n] = [torch.optim.AdamW(ROUT[n][i].parameters(), lr=LR, weight_decay=0.0, fused=USE_GPU) for i in range(L_PER_RANK)]


GATE32 = {}


def gate32(local_idx):
    if local_idx not in GATE32:
        g = LOCAL_BLOCKS[local_idx].gate
        GATE32[local_idx] = (g.weight.detach().float(), g.bias.detach().float(), float(g.gate_temp))
    return GATE32[local_idx]


# ---------------------------------------------------------------- boundary tensor specs (static!)
def boundary_spec(boundary_rank):
    """What shared_attn tensors cross from boundary_rank -> boundary_rank + 1."""
    next_L = (boundary_rank + 1) * L_PER_RANK
    if next_L >= NL:
        return None
    ratio = MARGS.compress_ratios[next_L]
    need_kv = ratio > 0 and (next_L not in MARGS.kv_source_layers)
    need_topk = ratio > 0 and (next_L not in MARGS.index_source_layers)
    need_cand = (
        0 <= MARGS.candidate_source_layer < next_L
        and any(L >= next_L for L in MARGS.index_source_layers)
    )
    return {
        "n_hist": min(MAXLAG, next_L),
        "ratio": ratio,
        "need_kv": need_kv,
        "need_topk": need_topk,
        "need_cand": need_cand,
    }


IN_SPEC = boundary_spec(RANK - 1) if RANK > 0 else None
OUT_SPEC = boundary_spec(RANK) if RANK < WORLD_SIZE - 1 else None


def alloc_recv_buf(b, T, mode):
    """Pre-allocate exact receive buffers from RANK - 1."""
    s = IN_SPEC
    buf = [
        torch.empty((b, T, MARGS.hc_mult, D), dtype=torch.bfloat16, device=DEV),  # h
        torch.empty((b, T, MARGS.hc_mult), dtype=torch.float32, device=DEV),      # pre_mix
        torch.empty((b, T, D), dtype=torch.bfloat16, device=DEV),                 # emb
        torch.empty((s["n_hist"], b, T, D), dtype=torch.bfloat16, device=DEV),    # hs_window
    ]
    if s["need_kv"]:
        clen = T // s["ratio"]
        buf.append(torch.empty((b, clen, MARGS.head_dim), dtype=torch.bfloat16, device=DEV))       # compress_kv
        buf.append(torch.empty((b, clen, MARGS.index_head_dim), dtype=torch.bfloat16, device=DEV)) # index_k
    if s["need_topk"]:
        clen = T // s["ratio"]
        tk = min(MARGS.index_topk, clen)
        buf.append(torch.empty((b, T, tk), dtype=torch.int32, device=DEV))        # topk_idxs
    if s["need_cand"]:
        clen = T // s["ratio"]
        buf.append(torch.empty((b, T, clen), dtype=torch.uint8, device=DEV))      # candidates (bool as uint8)
    # Piggyback metrics
    if mode == "train":
        buf.append(torch.empty((len(TRAINED), 2), dtype=torch.float64, device=DEV))
    elif mode == "recall":
        buf.append(torch.empty((len(NAMES), len(K_LIST), 3), dtype=torch.float64, device=DEV))
    elif mode == "route":
        buf.append(torch.empty((NL, 5), dtype=torch.float64, device=DEV))
    return buf


def pack_send_buf(h, pre_mix, emb, hs_map, sa, metric, b, T):
    s = OUT_SPEC
    n_hist = s["n_hist"]
    hs_win = torch.stack([hs_map[j] for j in range(L1 - n_hist, L1)], dim=0)
    buf = [h, pre_mix, emb, hs_win]
    if s["need_kv"]:
        clen = T // s["ratio"]
        buf.append(sa.compress_kv[:b, :clen].contiguous())
        buf.append(sa.index_k[:b, :clen].contiguous())
    if s["need_topk"]:
        buf.append(sa.topk_idxs.contiguous())
    if s["need_cand"]:
        buf.append(sa.candidates.to(torch.uint8).contiguous())
    if metric is not None:
        buf.append(metric)
    return buf


def unpack_recv_buf(buf, mode):
    s = IN_SPEC
    idx = 0
    h, pre_mix, emb, hs_win = buf[0], buf[1], buf[2], buf[3]
    idx = 4
    hs_map = {L0 - s["n_hist"] + i: hs_win[i] for i in range(s["n_hist"])}
    sa = ds_model.shared_attn
    sa.compress_kv = sa.index_k = sa.topk_idxs = sa.candidates = None
    if s["need_kv"]:
        sa.compress_kv = buf[idx]
        sa.index_k = buf[idx + 1]
        idx += 2
    if s["need_topk"]:
        sa.topk_idxs = buf[idx]
        idx += 1
    if s["need_cand"]:
        sa.candidates = buf[idx].bool()
        idx += 1
    metric = buf[idx] if mode in ("train", "recall", "route") else None
    return h, pre_mix, emb, hs_map, metric


# ---------------------------------------------------------------- local MoE forward hook
ctx = {"rule": "orig", "emb": None, "hs_map": {}, "prev_cache": {}}


def prev_of(L):
    if L not in ctx["prev_cache"]:
        h = ctx["hs_map"][L]
        ctx["prev_cache"][L] = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
    return ctx["prev_cache"][L]


def scores_of(n, L, local_idx):
    f, k, _ = VARS[n]
    if f in ("transplant", "prevtok"):
        h = ctx["hs_map"][L - k] if (k > 0 and L >= k) else prev_of(L)
        w, b, temp = gate32(local_idx)
        return F.softplus(F.linear(h.reshape(-1, D).float(), w) / temp).sqrt() + b
    e = ctx["emb"]
    st = []
    if f == "full":
        st.append(prev_of(L).reshape(-1, D))
    if k > 0 and L >= k:
        st.append(ctx["hs_map"][L - k].reshape(-1, D))
    return ROUT[n][local_idx](e.reshape(-1, D), *st)


def make_local_fwd(local_idx, blk):
    L = L0 + local_idx

    def fwd(hidden_states, image_mask=None):
        B, T, d = hidden_states.shape
        ctx["hs_map"][L] = hidden_states
        x = hidden_states.view(-1, d)
        g = blk.gate
        raw_logits = F.linear(x.float(), g.weight.float()) / g.gate_temp
        scores = F.softplus(raw_logits).sqrt()
        sel_scores = scores + g.bias
        sel = sel_scores.topk(K, dim=-1).indices
        w_unnorm = scores.gather(1, sel)
        wn = w_unnorm / (w_unnorm.sum(dim=-1, keepdim=True) + 1e-20)
        weights = wn * g.route_scale

        rule = ctx["rule"]
        if rule == "train":
            tgt = torch.zeros((x.shape[0], NE), dtype=torch.float32, device=DEV).scatter_(1, sel, 0.5 / K).scatter_add_(1, sel, 0.5 * wn)
            hit = torch.zeros((x.shape[0], NE), dtype=torch.bool, device=DEV).scatter_(1, sel, True)
            m_step = ctx["m_step"]
            with torch.enable_grad():
                for vi, n in enumerate(TRAINED):
                    z = scores_of(n, L, local_idx)
                    loss = F.kl_div(F.log_softmax(z, dim=-1), tgt, reduction="batchmean") / NL
                    loss.backward()
                    o = OPT[n][local_idx]
                    o.step()
                    o.zero_grad(set_to_none=True)
                    m_step[vi, 0] += loss.detach().double()
                    m_step[vi, 1] += hit.gather(1, z.detach().topk(K, dim=-1).indices).float().mean().double()
        elif rule == "recall":
            r_step = ctx["r_step"]
            for vi, n in enumerate(NAMES):
                z = scores_of(n, L, local_idx)
                top = z.topk(max(K_LIST), dim=-1).indices
                for ki, m in enumerate(K_LIST):
                    h_ = (sel[:, :, None] == top[:, None, :m]).any(-1)
                    r_step[vi, ki, 0] += h_.float().mean(-1).sum().double()
                    r_step[vi, ki, 1] += (wn * h_).sum().double()
                r_step[vi, :, 2] += x.shape[0]
        elif rule == "route":
            m, W, cap = ctx["m"], ctx["W"], ctx["cap"]
            z = scores_of(ctx["var"], L, local_idx)
            pred = torch.zeros((x.shape[0], NE), dtype=torch.bool, device=DEV).scatter_(1, z.topk(m, dim=-1).indices, True).view(B, T, NE)
            if cap is None:
                pf = pred.float()
                c = pf.cumsum(1)
                c_old = torch.cat([torch.zeros_like(c[:, : W + 1]), c[:, : -(W + 1)]], dim=1)[:, :T]
                avail = (c - c_old) > 0
                new = pred & ~((c - pf - c_old) > 0)
                reads = new.float().sum(-1).mean()
                held_ = avail.float().sum(-1).mean()
                evicted = torch.zeros((), dtype=torch.float64, device=DEV)
                avail = avail.view(-1, NE)
            else:
                assert cap >= m, "cap below m"
                far = -(10**6)
                last_named = torch.full((B, NE), far, device=DEV)
                avail_all = torch.zeros_like(pred)
                reads, held_, evicted = (torch.zeros((), dtype=torch.float64, device=DEV) for _ in range(3))
                rank = torch.arange(m, device=DEV)[None, :]
                tie = torch.arange(NE, device=DEV)[None, :]
                for t in range(T):
                    nm = pred[:, t]
                    before = (t - last_named) <= W
                    reads += (nm & ~before).float().sum(-1).mean()
                    last_named = torch.where(nm, torch.full_like(last_named, t), last_named)
                    av = (t - last_named) <= W
                    over = (av.sum(-1) - cap).clamp_min(0)
                    cand = torch.where(av & ~nm, last_named, torch.full_like(last_named, 10**6))
                    idx = (cand * NE + tie).topk(m, largest=False).indices
                    drop = rank < over[:, None]
                    last_named.scatter_(1, idx, torch.where(drop, torch.full_like(idx, far), last_named.gather(1, idx)))
                    av.scatter_(1, idx, av.gather(1, idx) & ~drop)
                    evicted += over.sum()
                    avail_all[:, t] = av
                    held_ += av.float().sum(-1).mean()
                reads, held_, evicted = reads / T, held_ / T, evicted / T / B
                avail = avail_all.view(-1, NE)
            hitm = avail.gather(1, sel)
            ctx["c_step"][L] = torch.stack([
                (wn * hitm).sum().double() / wn.shape[0],
                hitm.float().mean().double(),
                reads.double(),
                held_.double(),
                evicted.double(),
            ])
            sel = sel_scores.masked_fill(~avail, -1e30).topk(K, dim=-1).indices
            w_sub = scores.gather(1, sel)
            weights = (w_sub / (w_sub.sum(dim=-1, keepdim=True) + 1e-20)) * g.route_scale

        # Fast bit-identical MoE dispatch
        flat_e = sel.reshape(-1)
        order = flat_e.argsort(stable=True)
        tok_ord = order // K
        top_ord = order % K
        counts = torch.bincount(flat_e, minlength=NE).tolist()
        y = torch.zeros_like(x, dtype=torch.float32)
        fe = FAST_EXP[local_idx]
        if fe is not None:
            w13_list, s13_list, w2_list, s2_list, k_up, k_down, inter_dim, swiglu_lim = fe
            xq, xs = ds_model.act_quant(x, ds_model.fp8_block_size, ds_model.scale_fmt, ds_model.scale_dtype)
            xq_ord = xq.view(torch.uint8).index_select(0, tok_ord).view(xq.dtype)
            xs_ord = xs.view(torch.uint8).index_select(0, tok_ord).view(xs.dtype)
            w_ord = weights[tok_ord, top_ord].unsqueeze(-1)
            m_tot = flat_e.numel()
            gu_all = torch.empty((m_tot, 2 * inter_dim), dtype=torch.bfloat16, device=DEV)
            off = 0
            for i, c in enumerate(counts):
                if c == 0:
                    continue
                nxt = off + c
                k_up(xq_ord[off:nxt], w13_list[i], gu_all[off:nxt], xs_ord[off:nxt], s13_list[i])
                off = nxt
            gate_f = gu_all[:, :inter_dim].float()
            up_f = gu_all[:, inter_dim:].float()
            if swiglu_lim > 0:
                up_f = torch.clamp(up_f, min=-swiglu_lim, max=swiglu_lim)
                gate_f = torch.clamp(gate_f, max=swiglu_lim)
            h_all = (w_ord * (F.silu(gate_f) * up_f)).to(torch.bfloat16)
            hq, hs = ds_model.act_quant(h_all, ds_model.fp8_block_size, ds_model.scale_fmt, ds_model.scale_dtype)
            out_all = torch.empty((m_tot, d), dtype=torch.bfloat16, device=DEV)
            off = 0
            for i, c in enumerate(counts):
                if c == 0:
                    continue
                nxt = off + c
                k_down(hq[off:nxt], w2_list[i], out_all[off:nxt], hs[off:nxt], s2_list[i])
                off = nxt
            y.index_add_(0, tok_ord, out_all.float())
        else:
            off = 0
            for i, c in enumerate(counts):
                if c == 0:
                    continue
                nxt = off + c
                idx = tok_ord[off:nxt]
                top = top_ord[off:nxt]
                y.index_add_(0, idx, blk.experts[i](x[idx], weights[idx, top, None]).float())
                off = nxt
        y += blk.shared_experts(x)
        ctx["prev_cache"].pop(L, None)
        return y.type_as(hidden_states).view(B, T, d)

    return fwd


for _li, _blk in enumerate(LOCAL_BLOCKS):
    _blk.forward = make_local_fwd(_li, _blk)


# ---------------------------------------------------------------- stage step & pipeline runner
def run_local_stage(xb_cpu, in_buf, mode, step_lr=None):
    """Execute this rank's 5 layers for one batch; returns (out_buf_or_None, final_h_or_None, metric_or_None)."""
    b, T = xb_cpu.shape
    if mode == "train" and step_lr is not None:
        for n in TRAINED:
            for o in OPT[n]:
                for g in o.param_groups:
                    g["lr"] = step_lr

    with ds_model.set_dtype(torch.bfloat16), torch.no_grad():
        engram_hashes = STAGE.engram_hash(xb_cpu, 0, None) if STAGE.engram_hash is not None else None
        if IS_FIRST:
            ds_model.shared_attn.compress_kv = None
            ds_model.shared_attn.index_k = None
            ds_model.shared_attn.topk_idxs = None
            ds_model.shared_attn.candidates = None
            emb = STAGE.embed(xb_cpu.to(DEV))
            h = emb.unsqueeze(2).repeat(1, 1, STAGE.hc_mult, 1)
            pre_mix = ds_model.make_identity_pre_mix(h, STAGE.hc_mult)
            hs_map = {}
            if mode == "train":
                metric = torch.zeros((len(TRAINED), 2), dtype=torch.float64, device=DEV)
            elif mode == "recall":
                metric = torch.zeros((len(NAMES), len(K_LIST), 3), dtype=torch.float64, device=DEV)
            elif mode == "route":
                metric = torch.zeros((NL, 5), dtype=torch.float64, device=DEV)
            else:
                metric = None
        else:
            h, pre_mix, emb, hs_map, metric = unpack_recv_buf(in_buf, mode)

        ctx["rule"] = mode
        ctx["emb"] = emb
        ctx["hs_map"] = hs_map
        ctx["prev_cache"] = {}
        if mode == "train":
            ctx["m_step"] = metric
        elif mode == "recall":
            ctx["r_step"] = metric
        elif mode == "route":
            ctx["c_step"] = metric

        for local_idx, layer in enumerate(STAGE.layers):
            if layer.engram is not None:
                eh = engram_hashes[:, :, layer.engram.layer_hash_index, :]
                h = layer.engram(h, eh if ENGRAM_CPU else eh.to(DEV), None)
            h, pre_mix = layer(h, 0, pre_mix, None)

        ctx["rule"] = "orig"
        ctx["prev_cache"].clear()
        if not IS_LAST:
            out_buf = pack_send_buf(h, pre_mix, emb, hs_map, ds_model.shared_attn, metric, b, T)
            hs_map.clear()
            return out_buf, None, None
        hs_map.clear()
        final_h = None
        if mode in ("orig_nll", "route"):
            final_h = STAGE.norm(STAGE.layers[-1].hc_pre(h, pre_mix))
        return None, final_h, metric


def run_pipeline_batches(batches, mode, lr_fn=None, on_last_step=None):
    """Run a list of (tag, xb_cpu) batches through the W-stage zero-bubble pipeline."""
    n_b = len(batches)
    if n_b == 0:
        return
    in_buf = None
    for tick in range(n_b + WORLD_SIZE - 1):
        my_i = tick - RANK
        out_buf = None
        if 0 <= my_i < n_b:
            tag, xb_cpu = batches[my_i]
            lr_val = lr_fn(tag) if lr_fn is not None else None
            out_buf, final_h, metric = run_local_stage(xb_cpu, in_buf, mode, step_lr=lr_val)
            if IS_LAST and on_last_step is not None:
                on_last_step(tag, xb_cpu, final_h, metric)
        # Concurrent NVLink P2P exchange for next tick
        send_list = out_buf if (not IS_LAST and 0 <= my_i < n_b) else None
        next_i = (tick + 1) - RANK
        if not IS_FIRST and 0 <= next_i < n_b:
            _, next_xb = batches[next_i]
            recv_list = alloc_recv_buf(next_xb.shape[0], next_xb.shape[1], mode)
        else:
            recv_list = None
        p2p_exchange(send_list, recv_list)
        in_buf = recv_list


def batch_nll_sum(final_h, xb_cpu):
    hs_flat = final_h[:, :-1].reshape(-1, D)
    y = xb_cpu[:, 1:].reshape(-1).to(DEV)
    tot = torch.zeros((), dtype=torch.float64, device=DEV)
    with torch.no_grad():
        for j in range(0, len(y), 1024):
            lg = F.linear(hs_flat[j : j + 1024].float(), STAGE.head.weight)
            tot += F.cross_entropy(lg, y[j : j + 1024], reduction="sum").double()
    return float(tot), int(len(y))


def gpu_mem_all():
    if not USE_GPU:
        return None
    local = {
        "alloc_gb": round(torch.cuda.memory_allocated(DEV) / 2**30, 1),
        "peak_gb": round(torch.cuda.max_memory_allocated(DEV) / 2**30, 1),
        "total_gb": round(torch.cuda.get_device_properties(DEV).total_memory / 2**30, 1),
    }
    if WORLD_SIZE == 1:
        return {f"cuda:{LOCAL_RANK}": local}
    gathered = [None] * WORLD_SIZE
    dist.all_gather_object(gathered, local)
    return {f"cuda:{i}": gathered[i] for i in range(WORLD_SIZE)}


# ---------------------------------------------------------------- results.json
RES = os.path.join(RUN_DIR, "results.json")
out = {"repo": REPO, "run": RUN, "smoke": SMOKE, "tiny": TINY, "data_cfg": DCFG, "data": DATA_META,
       "seq": SEQ, "batch": BATCH, "lr": LR, "warmup": WARMUP, "train_tokens_target": TRAIN_TOKENS,
       "loss": "KL(0.5*uniform(top-6) + 0.5*wn || router softmax) per layer, batchmean / n_layers",
       "tf32": TF32, "variants": VAR_INFO, "pipeline_world_size": WORLD_SIZE, "record_bytes": RECORD_BYTES,
       "k": K, "n_experts": NE, "n_layers": NL,
       "gpu": [torch.cuda.get_device_name(LOCAL_RANK)] * WORLD_SIZE if USE_GPU else ["cpu"], "jobs": []}
if DATA_DIR:
    out["data_dir"] = DATA_DIR
if IS_FIRST and os.path.exists(RES):
    try:
        old = json.load(open(RES, encoding="utf-8"))
        if old.get("data_cfg") == DCFG and list(old.get("variants", {})) == NAMES:
            for k_ in ("probe", "ref", "closed_loop", "curve", "heldout_final", "training", "grid_vars", "jobs"):
                if k_ in old:
                    out[k_] = old[k_]
    except Exception as e:  # noqa: BLE001
        log("RESULTS_UNREADABLE", error=repr(e)[:200])
out.setdefault("closed_loop", [])
if IS_FIRST:
    out["jobs"].append({"job": E("POOL_JOB_ID") or E("SLURM_JOB_ID"), "attempt": E("POOL_ATTEMPT", "0"),
                        "node": os.uname().nodename, "gpu": out["gpu"], "pp": WORLD_SIZE,
                        "start": time.strftime("%Y-%m-%d %H:%M:%S")})


def save_results():
    if not IS_FIRST:
        return
    with open(RES + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    os.replace(RES + ".tmp", RES)
    if OUT_COPY and not TINY:
        try:
            os.makedirs(os.path.dirname(OUT_COPY), exist_ok=True)
            shutil.copy(RES, OUT_COPY)
        except Exception as e:  # noqa: BLE001
            log("OUT_COPY_FAIL", error=repr(e)[:200])


# ---------------------------------------------------------------- pipelined eval helpers
def eval_heldout_recall(n_windows, batch=BATCH):
    res = {n: {} for n in NAMES}
    for d, data in EVALS.items():
        n_use = min(n_windows, len(data))
        batches = [(i, data[i : min(i + batch, n_use)].long()) for i in range(0, n_use, batch)]
        acc = torch.zeros((len(NAMES), len(K_LIST), 3), dtype=torch.float64, device=DEV) if IS_LAST else None

        def _on_last(tag, xb_cpu, final_h, metric):
            acc.add_(metric)

        run_pipeline_batches(batches, "recall", on_last_step=_on_last)
        if IS_LAST:
            arr = acc.cpu().numpy()
            for vi, n in enumerate(NAMES):
                res[n][d] = {}
                for ki, m in enumerate(K_LIST):
                    res[n][d].update({f"r{m}": round(float(arr[vi, ki, 0] / arr[vi, ki, 2]), 5),
                                      f"w{m}": round(float(arr[vi, ki, 1] / arr[vi, ki, 2]), 5)})
    if WORLD_SIZE > 1:
        box = [res if IS_LAST else None]
        dist.broadcast_object_list(box, src=WORLD_SIZE - 1)
        res = box[0]
    return res


def eval_nll_domains(n_windows, mode="orig_nll", batch=EVAL_BATCH):
    losses = {}
    stats = {}
    for d, data in EVALS.items():
        n_use = min(n_windows, len(data))
        batches = [(i, data[i : min(i + batch, n_use)].long()) for i in range(0, n_use, batch)]
        tot_nll, n_tok, nb = [0.0], [0], [0]
        acc = torch.zeros((NL, 5), dtype=torch.float64, device=DEV) if (IS_LAST and mode == "route") else None

        def _on_last(tag, xb_cpu, final_h, metric):
            s_nll, cnt = batch_nll_sum(final_h, xb_cpu)
            tot_nll[0] += s_nll
            n_tok[0] += cnt
            nb[0] += 1
            if acc is not None:
                acc.add_(metric)

        run_pipeline_batches(batches, mode, on_last_step=_on_last)
        if IS_LAST:
            losses[d] = tot_nll[0] / max(1, n_tok[0])
            if acc is not None:
                stats[d] = (acc / max(1, nb[0])).cpu().numpy()
    if WORLD_SIZE > 1:
        box = [(losses, stats) if IS_LAST else None]
        dist.broadcast_object_list(box, src=WORLD_SIZE - 1)
        losses, stats = box[0]
    return losses, stats


# ---------------------------------------------------------------- quick known-sentence sanity check
def run_quick_sanity():
    if TINY and not PROBE_ONLY:
        return
    if IS_FIRST and isinstance(out.get("probe"), dict) and out["probe"].get("replaced_vs_released_logits_max_abs", 1.0) < 1e-2 and not PROBE_ONLY:
        # Still run 1-sentence forward through the 8-stage pipeline to prove NVLink P2P + stage handoff is exact!
        pass
    s = tok("The capital of France is", return_tensors="pt", add_special_tokens=False).input_ids % VOCAB_SIZE
    sent = "The quick brown fox jumps over the lazy dog. Water boils at 100 degrees Celsius at sea level."
    ids = tok(sent, return_tensors="pt", add_special_tokens=False).input_ids % VOCAB_SIZE
    top5, loss2 = [None], [None]

    def _on_s(tag, xb_cpu, final_h, metric):
        lg = F.linear(final_h[0, -1].float(), STAGE.head.weight)
        top5[0] = [tok.decode([t]) for t in lg.topk(5).indices.tolist()]

    def _on_s2(tag, xb_cpu, final_h, metric):
        lg = F.linear(final_h[0, :-1].float(), STAGE.head.weight)
        loss2[0] = float(F.cross_entropy(lg, xb_cpu[0, 1:].to(DEV)))

    run_pipeline_batches([(0, s.long())], "orig_nll", on_last_step=_on_s)
    run_pipeline_batches([(0, ids.long())], "orig_nll", on_last_step=_on_s2)
    mem = gpu_mem_all()
    if WORLD_SIZE > 1:
        box = [(top5[0], loss2[0]) if IS_LAST else None]
        dist.broadcast_object_list(box, src=WORLD_SIZE - 1)
        top5[0], loss2[0] = box[0]
    if IS_FIRST:
        log("PP_SANITY", top5=top5[0], known_sentence_loss=round(loss2[0], 4), gpu_mem=mem)
        if KNOWN_CHECK and (not any("Paris" in t for t in top5[0]) or not loss2[0] < 4.0):
            print("PP_SANITY_FAIL known sentence mismatch!", flush=True)
            sys.exit(3)
        print("PP_SANITY_OK", flush=True)


run_quick_sanity()
if PROBE_ONLY:
    if WORLD_SIZE > 1:
        dist.destroy_process_group()
    sys.exit(0)

# ---------------------------------------------------------------- reference NLL (skip if already in results.json)
REF_KEY = {"windows": GRID_WINDOWS, "batch": EVAL_BATCH}
need_ref = IS_FIRST and (out.get("ref", {}).get("key") != REF_KEY)
if WORLD_SIZE > 1:
    box = [need_ref]
    dist.broadcast_object_list(box, src=0)
    need_ref = box[0]
if need_ref:
    t0 = time.time()
    ref_losses, _ = eval_nll_domains(GRID_WINDOWS, mode="orig_nll", batch=EVAL_BATCH)
    if IS_FIRST:
        out["ref"] = {"key": REF_KEY, "loss": ref_losses, "s": round(time.time() - t0)}
        save_results()
if IS_FIRST:
    log("REF", **out["ref"])

# ---------------------------------------------------------------- checkpointing (parallel shards + monolithic import)
steps = len(TRAIN) // BATCH
if STEPS_CAP:
    steps = min(steps, STEPS_CAP)
TKEY = {"variants": NAMES, "data": DCFG, "lr": LR, "warmup": WARMUP, "steps": steps, "batch": BATCH, "seed": SEED}
MONO_CKPT = os.path.join(RUN_DIR, "ckpt.pt")
PP_CKPT_DIR = os.path.join(RUN_DIR, f"ckpt_pp{WORLD_SIZE}")
PP_META = os.path.join(PP_CKPT_DIR, "meta.json")
DONE_FLAG = os.path.join(RUN_DIR, "trained.json")


def lr_at(step, rewarm_from):
    base = LR * min(1.0, (step + 1) / max(1, WARMUP)) if step < WARMUP else LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / max(1, steps - WARMUP))))
    if rewarm_from is not None and step - rewarm_from < REWARM:
        base *= (step - rewarm_from + 1) / REWARM
    return base


def save_ckpt_pp(step):
    t0 = time.time()
    os.makedirs(PP_CKPT_DIR, exist_ok=True)
    # Write to step-tagged files first, barrier, then atomically flip meta.json -> zero corruption on preemption!
    shard_path = os.path.join(PP_CKPT_DIR, f"r{RANK}_s{step}.pt")
    blob = {
        "key": TKEY, "step": step, "rank": RANK, "world_size": WORLD_SIZE, "L0": L0, "L1": L1,
        "state": {n: {k: v.detach().cpu() for k, v in ROUT[n].state_dict().items()} for n in TRAINED},
    }
    if CKPT_OPT:
        blob["opt"] = {n: [o.state_dict() for o in OPT[n]] for n in TRAINED}
    torch.save(blob, shard_path + ".tmp")
    os.replace(shard_path + ".tmp", shard_path)
    sz_gb = os.path.getsize(shard_path) / 1e9
    if WORLD_SIZE > 1:
        dist.barrier()
    if IS_FIRST:
        prev_step = None
        if os.path.exists(PP_META):
            try:
                prev_step = json.load(open(PP_META, encoding="utf-8")).get("step")
            except Exception:
                pass
        meta = {"key": TKEY, "step": step, "world_size": WORLD_SIZE, "curve": out.get("curve", [])}
        with open(PP_META + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(meta, fh)
        os.replace(PP_META + ".tmp", PP_META)
        # Clean up superseded shard set so disk doesn't grow
        if prev_step is not None and prev_step != step:
            for r in range(WORLD_SIZE):
                old_p = os.path.join(PP_CKPT_DIR, f"r{r}_s{prev_step}.pt")
                if os.path.exists(old_p):
                    try:
                        os.remove(old_p)
                    except OSError:
                        pass
        log("CKPT_PP", step=step, s=round(time.time() - t0), gb_per_rank=round(sz_gb, 2),
            total_gb=round(sz_gb * WORLD_SIZE, 2))
    if WORLD_SIZE > 1:
        dist.barrier()


def load_ckpt_pp():
    """Prefer parallel PP shards if valid & newer; otherwise import seamlessly from monolithic ckpt.pt."""
    pp_step, mono_step = -1, -1
    pp_curve = None
    if os.path.exists(PP_META):
        try:
            m = json.load(open(PP_META, encoding="utf-8"))
            if m.get("key") == TKEY and m.get("world_size") == WORLD_SIZE:
                if all(os.path.exists(os.path.join(PP_CKPT_DIR, f"r{r}_s{m['step']}.pt")) for r in range(WORLD_SIZE)):
                    pp_step = int(m["step"])
                    pp_curve = m.get("curve", [])
        except Exception:
            pass
    if os.path.exists(MONO_CKPT) and pp_step < 0:
        # Only inspect monolithic checkpoint if no PP checkpoint exists yet
        mono_step = 0

    src_mode = "pp" if pp_step >= 0 else ("mono" if mono_step >= 0 else "none")
    if WORLD_SIZE > 1:
        box = [(src_mode, pp_step, pp_curve) if IS_FIRST else None]
        dist.broadcast_object_list(box, src=0)
        src_mode, pp_step, pp_curve = box[0]

    if src_mode == "pp":
        blob = torch.load(os.path.join(PP_CKPT_DIR, f"r{RANK}_s{pp_step}.pt"), map_location="cpu", weights_only=False)
        for n in TRAINED:
            ROUT[n].load_state_dict(blob["state"][n])
        has_opt = "opt" in blob
        if has_opt:
            for n in TRAINED:
                for o, s in zip(OPT[n], blob["opt"][n]):
                    o.load_state_dict(s)
        if IS_FIRST and pp_curve is not None:
            out["curve"] = pp_curve
        del blob
        gc.collect()
        if IS_FIRST:
            log("RESUMED_PP", source="pp_shards", step=pp_step, adam_state=has_opt)
        return pp_step, has_opt

    if src_mode == "mono":
        blob = torch.load(MONO_CKPT, map_location="cpu", weights_only=False, mmap=True)
        if blob.get("key") != TKEY:
            del blob
            if IS_FIRST:
                log("CKPT_OTHER_CONFIG")
            return 0, False
        step_val = int(blob["step"])
        for n in TRAINED:
            full_sd = blob["state"][n]
            local_sd = {}
            for li, L in enumerate(range(L0, L1)):
                pref = f"{L}."
                lpref = f"{li}."
                for k, v in full_sd.items():
                    if k.startswith(pref):
                        local_sd[lpref + k[len(pref):]] = v.clone()
            ROUT[n].load_state_dict(local_sd)
        has_opt = "opt" in blob
        if has_opt:
            for n in TRAINED:
                for li, L in enumerate(range(L0, L1)):
                    OPT[n][li].load_state_dict(blob["opt"][n][L])
        if IS_FIRST:
            out["curve"] = blob.get("curve", [])
            log("RESUMED_PP", source="monolithic_ckpt", step=step_val, adam_state=has_opt)
        del blob
        gc.collect()
        return step_val, has_opt

    return 0, False


def plateau():
    c = [e for e in out.get("curve", []) if "heldout" in e]
    if PLATEAU_TOL <= 0 or len(c) <= PLATEAU_EVALS or c[-1]["tokens"] < MIN_TOKENS:
        return False
    mkey = f"r{K_LIST[min(1, len(K_LIST) - 1)]}"
    mean = lambda e: float(np.mean([e["heldout"][n][d][mkey] for n in NAMES for d in EVALS]))  # noqa: E731
    return mean(c[-1]) - mean(c[-1 - PLATEAU_EVALS]) < PLATEAU_TOL


# ---------------------------------------------------------------- training loop (continuous 8-stage pipeline!)
already_done = (
    os.path.exists(DONE_FLAG) and json.load(open(DONE_FLAG, encoding="utf-8")).get("key") == TKEY
    and os.path.exists(PP_META)
)
if WORLD_SIZE > 1:
    box = [already_done]
    dist.broadcast_object_list(box, src=0)
    already_done = box[0]

trained_now = False
if already_done:
    make_opts()
    st_loaded, _ = load_ckpt_pp()
    if IS_FIRST:
        log("TRAINED_ALREADY", step=st_loaded)
else:
    trained_now = True
    make_opts()
    start, had_opt = load_ckpt_pp()
    rewarm = None if (start == 0 or had_opt) else start
    if start == 0 and IS_FIRST:
        out["curve"], out["closed_loop"] = [], []
        out.pop("heldout_final", None)
    if IS_FIRST:
        tr = out.setdefault("training", {})
        tr.update(steps=steps, tokens_per_step=BATCH * SEQ, pp_world_size=WORLD_SIZE)
    t0 = time.time()
    last_ckpt_t = time.time()
    tok_done = 0
    ev_s = 0.0
    if USE_GPU:
        torch.cuda.reset_peak_memory_stats(DEV)

    # Accumulators live on IS_LAST (receives exact 40-layer piggyback m_step every tick!)
    acc_win = torch.zeros((len(TRAINED), 2), dtype=torch.float64, device=DEV) if IS_LAST else None
    n_acc = [0]
    logged_first = [False]
    cur = start
    stop_all = False

    while cur < steps and not stop_all:
        # Stop chunk at next EVAL_EVERY, CKPT_EVERY, STOP_AFTER_STEP, or CHUNK_STEPS boundary
        nxt_eval = ((cur // EVAL_EVERY) + 1) * EVAL_EVERY
        nxt_ckpt = ((cur // CKPT_EVERY) + 1) * CKPT_EVERY if CKPT_EVERY else steps
        nxt_chunk = cur + CHUNK_STEPS
        chunk_end = min(steps, nxt_eval, nxt_ckpt, nxt_chunk)
        if STOP_AFTER_STEP and STOP_AFTER_STEP > cur:
            chunk_end = min(chunk_end, STOP_AFTER_STEP)

        batches = [(s, TRAIN[s * BATCH : (s + 1) * BATCH].long()) for s in range(cur, chunk_end)]
        chunk_records = []

        def _on_train_last(s, xb_cpu, final_h, metric):
            global tok_done
            acc_win.add_(metric)
            n_acc[0] += 1
            tok_done += xb_cpu.numel()
            is_log = (s + 1) % LOG_EVERY == 0 or (s + 1) == chunk_end and ((s + 1) % EVAL_EVERY == 0 or (s + 1) == steps)
            if is_log:
                el = time.time() - t0 - ev_s
                tps = tok_done / max(el, 1e-9)
                arr = acc_win.cpu().numpy()
                rec = {
                    "step": s + 1,
                    "tokens": (s + 1) * BATCH * SEQ,
                    "lr": lr_at(s, rewarm),
                    "tok_per_s": round(tps),
                    "train": {
                        n: {"kl_sum": round(float(arr[vi, 0]) / n_acc[0], 5),
                            f"recall{K}": round(float(arr[vi, 1]) / n_acc[0] / NL, 4)}
                        for vi, n in enumerate(TRAINED)
                    },
                    "eta_h": round((steps - s - 1) * BATCH * SEQ / max(1, tps) / 3600, 2),
                }
                acc_win.zero_()
                n_acc[0] = 0
                chunk_records.append(rec)
                # Live log immediately on non-eval steps (eval steps log after heldout_recall)
                if not ((s + 1) % EVAL_EVERY == 0 or (s + 1) == steps):
                    log("STEP", **rec)

        run_pipeline_batches(batches, "train", lr_fn=lambda s: lr_at(s, rewarm), on_last_step=_on_train_last)
        cur = chunk_end

        # Gather chunk_records from IS_LAST -> IS_FIRST
        if WORLD_SIZE > 1:
            box = [chunk_records if IS_LAST else None]
            dist.broadcast_object_list(box, src=WORLD_SIZE - 1)
            chunk_records = box[0]

        if not logged_first[0] and chunk_records:
            mem = gpu_mem_all()
            if IS_FIRST and mem is not None:
                chunk_records[0]["gpu_mem"] = mem
                log("PP_GPU_MEM", gpu_mem=mem)
            logged_first[0] = True

        do_eval = (cur % EVAL_EVERY == 0) or (cur == steps)
        if do_eval:
            te = time.time()
            h_res = eval_heldout_recall(RECALL_WINDOWS, BATCH)
            el_ev = time.time() - te
            ev_s += el_ev
            if IS_FIRST and chunk_records:
                rec = chunk_records[-1]
                rec["heldout"] = h_res
                rec["heldout_s"] = round(el_ev)
                log("STEP", **{k: v for k, v in rec.items() if k != "heldout"},
                    heldout_mean={n: {f"r{m}": round(float(np.mean([h_res[n][d][f"r{m}"] for d in EVALS])), 4) for m in K_LIST} for n in NAMES})

        if IS_FIRST and chunk_records:
            out["curve"].extend(chunk_records)
            save_results()
            if do_eval and plateau():
                out["training"]["stopped_on_plateau_at_step"] = cur
                log("PLATEAU", step=cur)
                stop_all = True
        stop_all = sync_flag(stop_all)

        sigterm = sync_flag(GOT_SIGTERM)
        time_for_ckpt = sync_flag(IS_FIRST and CKPT_MINUTES > 0 and (time.time() - last_ckpt_t) >= CKPT_MINUTES * 60)
        step_for_ckpt = bool(CKPT_EVERY and (cur % CKPT_EVERY == 0))
        hit_stop_step = bool(STOP_AFTER_STEP and cur >= STOP_AFTER_STEP)
        if (sigterm or time_for_ckpt or step_for_ckpt or hit_stop_step) and cur < steps and not stop_all:
            ts = time.time()
            save_ckpt_pp(cur)
            last_ckpt_t = time.time()
            ev_s += last_ckpt_t - ts
            save_results()
            if sigterm:
                if IS_FIRST:
                    log("SIGTERM_EXIT", step=cur)
                if WORLD_SIZE > 1:
                    dist.destroy_process_group()
                sys.exit(143)
            if hit_stop_step:
                if IS_FIRST:
                    log("STOP_AFTER_STEP", step=cur)
                if WORLD_SIZE > 1:
                    dist.destroy_process_group()
                sys.exit(0)

    mem_peak = gpu_mem_all()
    if IS_FIRST:
        tr = out.setdefault("training", {})
        total_tok_session = (cur - start) * BATCH * SEQ
        tr.update(final_step=cur, train_s=round(time.time() - t0),
                  mean_tok_per_s=round(total_tok_session / max(time.time() - t0 - ev_s, 1e-9)),
                  gpu_mem_peak=mem_peak, resumed_from=start, rewarm_from=rewarm)
    if FINAL_CKPT:
        save_ckpt_pp(cur)
        if IS_FIRST:
            with open(DONE_FLAG + ".tmp", "w", encoding="utf-8") as fh:
                json.dump({"key": TKEY, "step": cur, "world_size": WORLD_SIZE}, fh)
            os.replace(DONE_FLAG + ".tmp", DONE_FLAG)
    save_results()

OPT.clear()
if USE_GPU:
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- export (assemble full 40-layer .npz per variant)
EXP_DIR = EXPORT_DIR or os.path.join(RUN_DIR, "export")
os.makedirs(EXP_DIR, exist_ok=True)
exp = TRAINED if EXPORT_VARS == "all" else [n for n in EXPORT_VARS.split() if n not in ZERO]
out["export"] = {}
for n in exp:
    f, k, H = VARS[n]
    path = os.path.join(EXP_DIR, f"dsv41_router_{n}.npz")
    need_exp = trained_now or (IS_FIRST and not os.path.exists(path))
    if WORLD_SIZE > 1:
        box = [need_exp]
        dist.broadcast_object_list(box, src=0)
        need_exp = box[0]
    if need_exp:
        # Each rank writes its 5 layers to a small temp npz; rank 0 merges into canonical 40-layer .npz
        part_p = os.path.join(EXP_DIR, f".part_{n}_r{RANK}.npz")
        local_arr = {
            f"{L0 + li}.{kk}": v.detach().float().cpu().numpy()
            for li in range(L_PER_RANK)
            for kk, v in ROUT[n][li].state_dict().items()
        }
        np.savez(part_p, **local_arr)
        if WORLD_SIZE > 1:
            dist.barrier()
        if IS_FIRST:
            merged = {}
            for r in range(WORLD_SIZE):
                rp = os.path.join(EXP_DIR, f".part_{n}_r{r}.npz")
                with np.load(rp) as z:
                    for kk in z.files:
                        merged[kk] = z[kk]
                os.remove(rp)
            with open(path + ".tmp", "wb") as fh:
                np.savez(fh, __lag__=np.array(k), __feats__=np.array(f), __hidden__=np.array(H), __variant__=np.array(n), **merged)
            os.replace(path + ".tmp", path)
            chk = np.load(path)
            assert str(chk["__feats__"]) == f and int(chk["__lag__"]) == k and chk["0.lin.weight"].shape == (NE, n_blocks(f, k, 0) * D)
            del merged
        if WORLD_SIZE > 1:
            dist.barrier()
    if IS_FIRST:
        out["export"][n] = {"path": path, "bytes": os.path.getsize(path)}
save_results()
if IS_FIRST:
    log("EXPORTED", files={n: v["path"] for n, v in out["export"].items()})

# ---------------------------------------------------------------- final held-out recall (all windows)
need_hfin = IS_FIRST and ("heldout_final" not in out)
if WORLD_SIZE > 1:
    box = [need_hfin]
    dist.broadcast_object_list(box, src=0)
    need_hfin = box[0]
if need_hfin:
    t0 = time.time()
    hfin = eval_heldout_recall(N_HELD, EVAL_BATCH)
    if IS_FIRST:
        out["heldout_final"] = {"windows": N_HELD, "res": hfin, "s": round(time.time() - t0)}
        save_results()

# ---------------------------------------------------------------- closed loop (pipelined!)
def parse_cell(s):
    v = s.split(":")
    return int(v[0]), int(v[1]), (int(v[2].lstrip("c")) if len(v) > 2 and v[2] not in ("none", "") else None)


def cell_done(n, cell):
    return any(r["var"] == n and (r["m"], r["W"], r["cap"]) == cell for r in out["closed_loop"])


def run_cell_pp(n, cell, tag):
    skip = IS_FIRST and cell_done(n, cell)
    if WORLD_SIZE > 1:
        box = [skip]
        dist.broadcast_object_list(box, src=0)
        skip = box[0]
    if skip:
        return
    m, W, cap = cell
    t0 = time.time()
    ctx["var"], ctx["m"], ctx["W"], ctx["cap"] = n, m, W, cap
    losses, stats = eval_nll_domains(GRID_WINDOWS, mode="route", batch=EVAL_BATCH)
    if IS_FIRST:
        r = {"var": n, "feats": VARS[n][0], "lag": VARS[n][1], "hidden": VARS[n][2], "m": m, "W": W, "cap": cap,
             "tag": tag, "windows": GRID_WINDOWS, "domains": {}}
        for d in EVALS:
            per = stats[d]
            reads = float(per[:, 2].mean())
            r["domains"][d] = {
                "loss": losses[d], "delta": losses[d] - out["ref"]["loss"][d],
                "share_mass": float(per[:, 0].mean()), "share_count": float(per[:, 1].mean()),
                "reads_per_layer": reads, "mb_per_token": reads * NL * RECORD_BYTES / 1e6,
                "held_experts": float(per[:, 3].sum()), "evicted_per_token": float(per[:, 4].sum()),
                "share_mass_by_layer": [round(float(v), 4) for v in per[:, 0]],
            }
        r["s"] = round(time.time() - t0)
        out["closed_loop"].append(r)
        save_results()
        log("CELL", var=n, m=m, W=W, cap=cap, tag=tag, s=r["s"],
            **{d: {k: round(v, 4) for k, v in x.items() if k != "share_mass_by_layer"} for d, x in r["domains"].items()})


def mean_delta(n, cell):
    rs = [r for r in out["closed_loop"] if r["var"] == n and (r["m"], r["W"], r["cap"]) == cell]
    return float(np.mean([x["delta"] for x in rs[0]["domains"].values()])) if rs else float("inf")


base = parse_cell(BASE_CELL)
if BASE_VARS == "all":
    bvars = NAMES
elif BASE_VARS == "lag_max":
    bvars = [n for n in NAMES if VARS[n][1] == GRID_LAG]
elif BASE_VARS.strip() in ("", "none"):
    bvars = []
else:
    bvars = BASE_VARS.split()
for n in bvars:
    run_cell_pp(n, base, "base")

if IS_FIRST:
    if GRID_VARS == "auto":
        gv = sorted([n for n in bvars if VARS[n][1] == GRID_LAG], key=lambda n: mean_delta(n, base))[:GRID_N_AUTO]
    elif GRID_VARS.strip() in ("", "none"):
        gv = []
    else:
        gv = GRID_VARS.split()
    out["grid_vars"] = gv
else:
    gv = None
if WORLD_SIZE > 1:
    box = [gv]
    dist.broadcast_object_list(box, src=0)
    gv = box[0]

cells = [parse_cell(c) for c in GRIDX.split()] if GRIDX else \
    [(m, W, None) for m in GRID_M for W in GRID_W] + [(m, W, int(c)) for c in GRID_CAPS if c != "none" for m in GRID_M for W in GRID_W if int(c) >= m]
for n in gv:
    for cell in cells:
        run_cell_pp(n, cell, "grid")

if IS_FIRST:
    out["total_s_last_job"] = round(time.time() - t00)
    save_results()
    if DONE_FILE:
        os.makedirs(os.path.dirname(os.path.abspath(DONE_FILE)), exist_ok=True)
        with open(DONE_FILE + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"run": RUN, "results": RES, "exports": out["export"], "done_at": time.strftime("%Y-%m-%d %H:%M:%S")}, fh)
        os.replace(DONE_FILE + ".tmp", DONE_FILE)
    print("DSV41_ROUTER_PP_DONE " + RES, flush=True)

if WORLD_SIZE > 1:
    dist.destroy_process_group()
