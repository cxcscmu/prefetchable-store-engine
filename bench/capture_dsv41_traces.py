"""Capture real multi-domain routing, trained-router, and native DSpark traces for DeepSeek-V4.1-Flash.

Runs across 8 GPUs via 8-stage pipeline parallelism (same layout as train/router_deepseek_v41_pp.py):
  Part A: Long multi-domain teacher-forced traces (5 domains x N_WIN x 1024 tokens) with exact
          released top-6 experts/weights and top-24 predictions/probabilities from trained routers.
  Part B: Real autoregressive greedy decode (5 domains x PROMPT_LEN prompt + GEN_LEN generated)
          with native DeepSeek-V4.1-Flash DSpark (3-layer, block_size=5) speculative drafts,
          confidence scores, and per-step routing/router traces.

Usage (8x H200):
  torchrun --standalone --nnodes=1 --nproc_per_node=8 bench/capture_dsv41_traces.py

Local smoke test (CPU, TINY=1):
  TINY=1 torchrun --standalone --nnodes=1 --nproc_per_node=2 bench/capture_dsv41_traces.py
"""
import gc
import json
import os
import sys
import threading
import time
import types
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

E = os.environ.get

REPO = E("REPO", "deepseek-ai/DeepSeek-V4.1-Flash")
SRC = E(
    "MODEL_SRC",
    "/mnt/weka/shrd/ci/xiaochuan.li/prefetchable-store-cache/huggingface/hub/"
    "models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6",
)
DATA_DIR = E("DATA_DIR", "/mnt/weka/shrd/ci/xiaochuan.li/prefetchable-store/dsv41_runs/r_main/data")
EXPORT_DIR = E("EXPORT_DIR", "/mnt/weka/shrd/ci/xiaochuan.li/prefetchable-store/dsv41_runs/r_main/export")
OUT_DIR = E("OUT_DIR", "/mnt/weka/shrd/ci/xiaochuan.li/prefetchable-store/dsv41_runs/traces")
DONE_FILE = E("DONE_FILE", os.path.join(OUT_DIR, "DONE"))

TINY = bool(int(E("TINY", "0")))
DOMAINS = ["wiki", "web", "chat", "code", "agent"]
N_WIN = int(E("N_WIN", "1" if TINY else "4"))         # windows per domain in Part A (4 x 1024 = 4096 tok/domain)
SEQ = int(E("SEQ", "64" if TINY else "1024"))
PROMPT_LEN = int(E("PROMPT_LEN", "32" if TINY else "256"))
GEN_LEN = int(E("GEN_LEN", "16" if TINY else "256"))
TOP_M = int(E("TOP_M", "8" if TINY else "24"))
ROUTER_NAMES = E(
    "ROUTERS",
    "full_k2_h512 lin_k2" if TINY else "full_k1_h512 full_k2_h512 full_k4_h512 full_k6_h512 full_k8_h512 lin_k4 lin_k8",
).split()
CAPTURE_DSPARK = bool(int(E("CAPTURE_DSPARK", "1")))
ENGRAM_CPU = bool(int(E("ENGRAM_CPU", "1")))
LOAD_WORKERS = max(1, int(E("LOAD_WORKERS", "4")))

RANK = int(E("RANK", "0"))
LOCAL_RANK = int(E("LOCAL_RANK", "0"))
WORLD_SIZE = int(E("WORLD_SIZE", "1"))
USE_GPU = (not TINY) and torch.cuda.is_available()
BACKEND = "nccl" if USE_GPU else "gloo"
if USE_GPU:
    torch.cuda.set_device(LOCAL_RANK)
    DEV = torch.device(f"cuda:{LOCAL_RANK}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
else:
    DEV = torch.device("cpu")

IS_FIRST = RANK == 0
IS_LAST = RANK == WORLD_SIZE - 1

if WORLD_SIZE > 1:
    dist.init_process_group(backend=BACKEND)


def log(tag, **kw):
    if IS_FIRST:
        print(f"{tag} {json.dumps(kw)}" if kw else tag, flush=True)


# ---------------------------------------------------------------- import model.py
if not os.path.isdir(SRC):
    raise FileNotFoundError(f"MODEL_SRC not found: {SRC}")
if not USE_GPU:
    mod = types.ModuleType("kernel")

    def _act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        if inplace:
            return x
        return x, x.new_ones(*x.shape[:-1], x.shape[-1] // block_size, dtype=torch.float32)

    def _fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
        if inplace:
            return x
        return x, x.new_ones(*x.shape[:-1], x.shape[-1] // block_size, dtype=torch.float32)

    def _fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
        return F.linear(a.to(b.dtype), b)

    def _fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
        return F.linear(a.to(b.dtype), b)

    def _hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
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

    def _sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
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

    mod.act_quant = _act_quant
    mod.fp4_act_quant = _fp4_act_quant
    mod.fp8_gemm = _fp8_gemm
    mod.fp4_gemm = _fp4_gemm
    mod.hc_split_sinkhorn = _hc_split_sinkhorn
    mod.sparse_attn = _sparse_attn
    sys.modules["kernel"] = mod

sys.path.insert(0, os.path.join(SRC, "inference"))
import model as ds_model  # noqa: E402

try:
    import kernel as ds_kernel  # noqa: E402
except Exception:
    ds_kernel = None

RAW_INF_CFG = json.load(open(os.path.join(SRC, "inference", "config.json"), encoding="utf-8"))
NL = 6 if TINY else int(RAW_INF_CFG["n_layers"])
NE = 16 if TINY else int(RAW_INF_CFG["n_routed_experts"])
K = 2 if TINY else int(RAW_INF_CFG["n_activated_experts"])
D = 128 if TINY else int(RAW_INF_CFG["dim"])
VOCAB_SIZE = 5000 if TINY else int(RAW_INF_CFG["vocab_size"])
MAX_LAG = max(int(n.split("_k")[1].split("_")[0]) for n in ROUTER_NAMES)

assert NL % WORLD_SIZE == 0, (NL, WORLD_SIZE)
LAYERS_PER_RANK = NL // WORLD_SIZE
L0 = RANK * LAYERS_PER_RANK
L1 = L0 + LAYERS_PER_RANK


def owner_of(L):
    return L // LAYERS_PER_RANK


# ---------------------------------------------------------------- stage boundary shared_attn specs
def build_stage_boundary_specs(args):
    n = args.n_layers
    kv_src = set(args.kv_source_layers)
    idx_src = set(args.index_source_layers)
    cand_src = args.candidate_source_layer
    cratios = args.compress_ratios
    cur_kv = cur_idx = cur_topk = cur_cand = None
    kv_r = idx_r = None
    last_kv = last_idx = last_topk = last_cand = -1
    for L in range(n):
        cr = cratios[L]
        if cr > 0:
            if L in kv_src:
                cur_kv = (L, cr)
                kv_r = cr
            else:
                last_kv = L
            if L in idx_src:
                cur_topk = (L, cr)
                if L in kv_src:
                    cur_idx = (L, cr)
                    idx_r = cr
                else:
                    last_idx = L
            else:
                last_topk = L
            if L == cand_src:
                cur_cand = (L, cr)
            elif cand_src >= 0 and L > cand_src and L in idx_src:
                last_cand = L
    # Re-scan per boundary r -> r+1
    in_spec = [{} for _ in range(WORLD_SIZE)]
    out_spec = [{} for _ in range(WORLD_SIZE)]
    for b in range(WORLD_SIZE - 1):
        bL = (b + 1) * LAYERS_PER_RANK
        # find active source before bL and check if any consumer >= bL uses it before a new source overrides it
        # compress_kv
        src_kv = [L for L in args.kv_source_layers if L < bL]
        if src_kv:
            sL = max(src_kv)
            nxt = min([L for L in args.kv_source_layers if L >= bL], default=n)
            if any(cratios[L] > 0 for L in range(bL, nxt)):
                out_spec[b]["compress_kv"] = cratios[sL]
                in_spec[b + 1]["compress_kv"] = cratios[sL]
        # index_k
        src_ik = [L for L in args.kv_source_layers if L < bL]
        if src_ik:
            sL = max(src_ik)
            nxt = min([L for L in args.kv_source_layers if L >= bL], default=n)
            if any(L in idx_src for L in range(bL, nxt)):
                out_spec[b]["index_k"] = cratios[sL]
                in_spec[b + 1]["index_k"] = cratios[sL]
        # topk_idxs
        src_tk = [L for L in args.index_source_layers if L < bL]
        if src_tk:
            sL = max(src_tk)
            nxt = min([L for L in args.index_source_layers if L >= bL], default=n)
            if any(cratios[L] > 0 and L not in idx_src for L in range(bL, nxt)):
                out_spec[b]["topk_idxs"] = cratios[sL]
                in_spec[b + 1]["topk_idxs"] = cratios[sL]
        # candidates
        if 0 <= cand_src < bL:
            if any(L in idx_src for L in range(bL, n)):
                out_spec[b]["candidates"] = cratios[cand_src]
                in_spec[b + 1]["candidates"] = cratios[cand_src]
    return in_spec, out_spec


# ---------------------------------------------------------------- model args & loading
def make_model_args(max_batch, max_seq, with_mtp):
    if TINY:
        return ds_model.ModelArgs(
            max_batch_size=max_batch, max_seq_len=max_seq, temperature=0.0,
            dtype="bf16", expert_dtype=None, vocab_size=VOCAB_SIZE, dim=D,
            moe_inter_dim=64, n_layers=NL, n_mtp_layers=2 if with_mtp else 0,
            n_heads=4, n_routed_experts=NE, n_shared_experts=1, n_activated_experts=K,
            score_func="sqrtsoftplus", norm_topk_prob=True, route_scale=1.5, swiglu_limit=10.0,
            q_lora_rank=64, head_dim=64, rope_head_dim=16, norm_eps=1e-6, o_groups=2, o_lora_rank=32,
            window_size=16, compress_ratios=(0, 0, 2, 2, 1, 1, 0, 0) if with_mtp else (0, 0, 2, 2, 1, 1),
            kv_source_layers=(2, 4), index_source_layers=(2, 4),
            index_n_heads=4, index_head_dim=32, index_topk=16,
            candidate_source_layer=4, candidate_topk_blocks=8, candidate_block_size=4,
            hc_mult=4, hc_sinkhorn_iters=10, engram_layer_ids=(),
            vision_n_layers=0,
            dspark_block_size=5 if with_mtp else 0,
            dspark_noise_token_id=2,
            dspark_target_layer_ids=(NL - 2, NL - 1) if with_mtp else (),
            dspark_markov_rank=32,
            dspark_n_routed_experts=8,
            dspark_n_activated_experts=2,
        )
    cfg = dict(RAW_INF_CFG)
    cfg["max_batch_size"] = max_batch
    cfg["max_seq_len"] = max_seq
    cfg["temperature"] = 0.0
    cfg["vision_n_layers"] = 0
    if not with_mtp:
        cfg["n_mtp_layers"] = 0
        cfg["dspark_block_size"] = 0
        cfg["compress_ratios"] = tuple(cfg["compress_ratios"][: cfg["n_layers"]])
    else:
        cfg["compress_ratios"] = tuple(cfg["compress_ratios"][: cfg["n_layers"] + cfg["n_mtp_layers"]])
    for k_ in ("kv_source_layers", "index_source_layers", "engram_layer_ids", "engram_num_embeddings", "dspark_target_layer_ids"):
        if k_ in cfg and isinstance(cfg[k_], list):
            cfg[k_] = tuple(cfg[k_])
    return ds_model.ModelArgs(**cfg)


def dequant_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_b = weight.size(0) // scale.size(0)
    in_b = weight.size(1) // scale.size(1)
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


def reinit_buffers(layers, mtp_layers, args):
    ds_model.precompute_freqs_cis.cache_clear()
    for layer in layers:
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
    for layer in mtp_layers:
        attn = layer.attn
        attn.window_kv_cache = torch.zeros(args.max_batch_size, args.window_size, attn.head_dim, dtype=torch.bfloat16, device=DEV)
        attn.freqs_cis = ds_model.precompute_freqs_cis(
            attn.rope_head_dim, args.max_seq_len + args.dspark_block_size + 8, 0, args.rope_theta,
            args.rope_factor, args.beta_fast, args.beta_slow
        ).to(DEV)


def build_fast_experts(layers):
    if TINY or ds_kernel is None or not USE_GPU:
        return
    tl_dtype = ds_kernel.FE8M0 if ds_model.scale_dtype == torch.float8_e8m0fnu else ds_kernel.FP32
    torch.cuda.set_device(DEV)
    for layer in layers:
        ffn = layer.ffn
        if getattr(ffn, "_fast_ready", False):
            continue
        if not hasattr(ffn, "experts") or len(ffn.experts) == 0:
            continue
        if getattr(ffn.experts[0].w1.weight, "dtype", None) != torch.float4_e2m1fn_x2:
            continue
        inter_dim = ffn.experts[0].w1.out_features
        swiglu_lim = float(ffn.experts[0].swiglu_limit)
        w13_list, s13_list, w2_list, s2_list = [], [], [], []
        for ex in ffn.experts:
            w13 = torch.cat([ex.w1.weight.data.view(torch.uint8), ex.w3.weight.data.view(torch.uint8)], dim=0).contiguous().view(torch.float4_e2m1fn_x2)
            s13 = torch.cat([ex.w1.scale.data.view(torch.uint8), ex.w3.scale.data.view(torch.uint8)], dim=0).contiguous().view(torch.float8_e8m0fnu)
            w13_list.append(w13)
            s13_list.append(s13)
            w2_list.append(ex.w2.weight.data)
            s2_list.append(ex.w2.scale.data)
        ffn._w13 = w13_list
        ffn._s13 = s13_list
        ffn._w2 = w2_list
        ffn._s2 = s2_list
        ffn._inter_dim = inter_dim
        ffn._swiglu_lim = swiglu_lim
        ffn._k_up = ds_kernel.fp4_gemm_kernel(2 * inter_dim, D, act_block_size=ds_model.fp8_block_size, scale_dtype=tl_dtype)
        ffn._k_down = ds_kernel.fp4_gemm_kernel(D, inter_dim, act_block_size=ds_model.fp8_block_size, scale_dtype=tl_dtype)
        ffn._fast_ready = True


def run_fast_experts(ffn, x_flat, indices, weights):
    """Bit-identical fast FP4 MoE routed experts dispatch (verbatim from router_deepseek_v41_pp.py)."""
    n_tok, k_act = indices.shape
    flat_e = indices.reshape(-1)
    order = flat_e.argsort(stable=True)
    tok_ord = order // k_act
    top_ord = order % k_act
    counts = torch.bincount(flat_e, minlength=ffn.n_routed_experts).tolist()
    y = torch.zeros_like(x_flat, dtype=torch.float32)

    if not getattr(ffn, "_fast_ready", False):
        off = 0
        for i, c in enumerate(counts):
            if c == 0:
                continue
            nxt = off + c
            idx = tok_ord[off:nxt]
            top = top_ord[off:nxt]
            y.index_add_(0, idx, ffn.experts[i](x_flat[idx], weights[idx, top, None]).float())
            off = nxt
        return y.type_as(x_flat)

    inter_dim = ffn._inter_dim
    swiglu_lim = ffn._swiglu_lim
    k_up, k_down = ffn._k_up, ffn._k_down
    w13_list, s13_list, w2_list, s2_list = ffn._w13, ffn._s13, ffn._w2, ffn._s2

    xq, xs = ds_model.act_quant(x_flat, ds_model.fp8_block_size, ds_model.scale_fmt, ds_model.scale_dtype)
    xq_ord = xq.view(torch.uint8).index_select(0, tok_ord).view(xq.dtype)
    xs_ord = xs.view(torch.uint8).index_select(0, tok_ord).view(xs.dtype)
    w_ord = weights[tok_ord, top_ord].unsqueeze(-1)
    m_tot = flat_e.numel()
    gu_all = torch.empty((m_tot, 2 * inter_dim), dtype=torch.bfloat16, device=x_flat.device)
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
    out_all = torch.empty((m_tot, D), dtype=torch.bfloat16, device=x_flat.device)
    off = 0
    for i, c in enumerate(counts):
        if c == 0:
            continue
        nxt = off + c
        k_down(hq[off:nxt], w2_list[i], out_all[off:nxt], hs[off:nxt], s2_list[i])
        off = nxt
    y.index_add_(0, tok_ord, out_all.float())
    return y.type_as(x_flat)


def exact_gate(ffn, x_flat):
    """Returns (weights [N, K], indices [N, K]) matching inference/model.py Gate.forward."""
    scores = F.linear(x_flat.float(), ffn.gate.weight.float())
    scores = F.softplus(scores).sqrt()
    orig = scores
    if ffn.gate.bias is not None:
        scores = scores + ffn.gate.bias
    indices = scores.topk(ffn.gate.topk, dim=-1)[1]
    weights = orig.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * ffn.gate.route_scale
    return weights, indices


# ---------------------------------------------------------------- trained router loader
class LocalRouter(nn.Module):
    def __init__(self, d, ne, lag, hidden, layer_id):
        super().__init__()
        self.lag = lag
        self.hidden = hidden
        self.has_lag = layer_id >= lag
        in_d = d * (3 if self.has_lag else 2)
        self.emb_norm = nn.Parameter(torch.ones(d))
        self.lin = nn.Linear(in_d, ne)
        if hidden > 0:
            self.mlp = nn.Sequential(nn.Linear(in_d, hidden), nn.GELU(), nn.Linear(hidden, ne))
        else:
            self.mlp = None

    def forward_pre(self, emb, h_prev):
        en = F.rms_norm(emb, (emb.shape[-1],), self.emb_norm, 1.1920929e-7)
        x = torch.cat([en, h_prev], dim=-1)
        w_lin_pre = self.lin.weight[:, : 2 * emb.shape[-1]]
        z = F.linear(x, w_lin_pre, self.lin.bias)
        if self.mlp is not None:
            w0_pre = self.mlp[0].weight[:, : 2 * emb.shape[-1]]
            h0 = F.gelu(F.linear(x, w0_pre, self.mlp[0].bias))
            z = z + self.mlp[2](h0)
        return z

    def forward(self, emb, h_prev, h_lag):
        en = F.rms_norm(emb, (emb.shape[-1],), self.emb_norm, 1.1920929e-7)
        x = torch.cat([en, h_prev, h_lag], dim=-1) if self.has_lag else torch.cat([en, h_prev], dim=-1)
        z = self.lin(x)
        if self.mlp is not None:
            z = z + self.mlp(x)
        return z


def load_local_routers():
    routers = {}
    for name in ROUTER_NAMES:
        lag = int(name.split("_k")[1].split("_")[0])
        hidden = int(name.split("_h")[1]) if "_h" in name else 0
        mods = {}
        if TINY:
            torch.manual_seed(100 + lag * 10 + hidden)
            for L in range(L0, L1):
                mods[L] = LocalRouter(D, NE, lag, hidden, L).to(DEV).eval()
        else:
            npz_path = os.path.join(EXPORT_DIR, f"dsv41_router_{name}.npz")
            z = np.load(npz_path, allow_pickle=False)
            for L in range(L0, L1):
                r = LocalRouter(D, NE, lag, hidden, L)
                sd = {
                    "emb_norm": torch.from_numpy(np.array(z[f"{L}.emb_norm.weight"])),
                    "lin.weight": torch.from_numpy(np.array(z[f"{L}.lin.weight"])),
                    "lin.bias": torch.from_numpy(np.array(z[f"{L}.lin.bias"])),
                }
                if hidden > 0:
                    sd["mlp.0.weight"] = torch.from_numpy(np.array(z[f"{L}.mlp.0.weight"]))
                    sd["mlp.0.bias"] = torch.from_numpy(np.array(z[f"{L}.mlp.0.bias"]))
                    sd["mlp.2.weight"] = torch.from_numpy(np.array(z[f"{L}.mlp.2.weight"]))
                    sd["mlp.2.bias"] = torch.from_numpy(np.array(z[f"{L}.mlp.2.bias"]))
                r.load_state_dict(sd, strict=True)
                mods[L] = r.to(DEV).eval()
        routers[name] = (lag, mods)
    return routers


# ---------------------------------------------------------------- build & load stage (+ DSpark on last rank)
def load_stage(max_batch, max_seq):
    t0 = time.time()
    args = make_model_args(max_batch, max_seq, with_mtp=CAPTURE_DSPARK)
    orig_dist = ds_model.dist
    ds_model.dist = types.SimpleNamespace(is_initialized=lambda: False)
    try:
        with ds_model.set_dtype(torch.bfloat16):
            if TINY:
                torch.manual_seed(7)
                m = ds_model.Transformer(args, tokenizer=None)
                with torch.no_grad():
                    for p in m.parameters():
                        p.normal_(0, 0.05)
                embed = m.embed.to(DEV) if (IS_FIRST or (IS_LAST and CAPTURE_DSPARK)) else None
                norm = m.norm.to(DEV) if IS_LAST else None
                head = m.head.to(DEV) if IS_LAST else None
                layers = [m.layers[L].to(DEV) for L in range(L0, L1)]
                mtp = [b.to(DEV) for b in m.mtp] if (IS_LAST and CAPTURE_DSPARK) else []
                for b in mtp:
                    b.embed = embed
                    b.head = head
                engram_hash = None
                reinit_buffers(layers, mtp, args)
                return args, embed, layers, norm, head, mtp, engram_hash

            tok = AutoTokenizer.from_pretrained(SRC, trust_remote_code=True)
            has_engram = any(L in args.engram_layer_ids for L in range(L0, L1))
            orig_nh = ds_model.NgramHashState
            ds_model.NgramHashState = lambda *a, **k: None
            try:
                with torch.device("meta"):
                    m = ds_model.Transformer(args, tokenizer=None)
            finally:
                ds_model.NgramHashState = orig_nh
            engram_hash = ds_model.NgramHashState(args, m.engram_layout, tok) if (has_engram and m.engram_layout is not None) else None

            need_embed = IS_FIRST or (IS_LAST and CAPTURE_DSPARK)
            embed = m.embed if need_embed else None
            norm = m.norm if IS_LAST else None
            head = m.head if IS_LAST else None
            if embed is not None:
                embed.to_empty(device=DEV)
            if norm is not None:
                norm.to_empty(device=DEV)
            if head is not None:
                head.to_empty(device=DEV)

            layers = []
            for L in range(L0, L1):
                layer = m.layers[L]
                e_mod = layer.engram
                e_emb = e_mod.embed if e_mod is not None else None
                if e_emb is not None and ENGRAM_CPU:
                    e_mod.embed = None
                layer.to_empty(device=DEV)
                if e_emb is not None and ENGRAM_CPU:
                    e_emb.to_empty(device="cpu")
                    e_mod.embed = e_emb
                    patch_engram_cpu(layer)
                layers.append(layer)

            mtp = []
            if IS_LAST and CAPTURE_DSPARK:
                for b in m.mtp:
                    b.embed = None
                    b.head = None
                    b.to_empty(device=DEV)
                    b.embed = embed
                    b.head = head
                    mtp.append(b)
            del m
            gc.collect()

            for mod in ([embed, norm, head] + layers + mtp):
                if mod is not None:
                    reattach_scales(mod)
            reinit_buffers(layers, mtp, args)

            # Map canonical checkpoint keys -> local parameters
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
                for k_, p_ in layers[idx].named_parameters():
                    sd[f"layers.{L}.{k_}"] = p_
            for idx, b in enumerate(mtp):
                for k_, p_ in b.named_parameters():
                    if k_.startswith("embed.") or k_.startswith("head."):
                        continue
                    sd[f"mtp.{idx}.{k_}"] = p_

            wm = json.load(open(os.path.join(SRC, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
            need_shards = {}
            for k, fn in wm.items():
                name = k[len("model."):] if k.startswith("model.") else k
                # Handle HF naming differences in mtp.* if any
                if name.startswith("mtp."):
                    name_m = name.replace("self_attn", "attn").replace("mlp", "ffn").replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")
                else:
                    name_m = name
                if name_m in sd or (
                    (name_m.endswith("wo_a.weight") or name_m.endswith("wo_a.scale"))
                    and (name_m.rsplit(".", 1)[0] + ".weight") in sd
                ):
                    need_shards.setdefault(fn, []).append((k, name_m))

            expected = set(sd.keys())
            loaded = set()
            wo_a_pend = {}
            meta_lock = threading.Lock()
            dev_lock = threading.Lock()
            ordered_shards = sorted(need_shards, key=lambda fn: -os.path.getsize(os.path.join(SRC, fn)))

            def _load_shard(fn):
                fpath = os.path.join(SRC, fn)
                local_loaded = []
                with safe_open(fpath, framework="pt", device="cpu") as f:
                    for k, name in need_shards[fn]:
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
                        with dev_lock:
                            if USE_GPU:
                                torch.cuda.set_device(DEV)
                            p.data.copy_(t.to(p.device))
                        local_loaded.append(name)
                with meta_lock:
                    loaded.update(local_loaded)

            threads = []
            idx_sh = [0]
            def _worker():
                while True:
                    with meta_lock:
                        if idx_sh[0] >= len(ordered_shards):
                            return
                        fn = ordered_shards[idx_sh[0]]
                        idx_sh[0] += 1
                    _load_shard(fn)
            for _ in range(min(LOAD_WORKERS, max(1, len(ordered_shards)))):
                th = threading.Thread(target=_worker)
                th.start()
                threads.append(th)
            for th in threads:
                th.join()

            missing = expected - loaded
            assert not missing, f"rank {RANK} missing {len(missing)} params: {sorted(missing)[:10]}"
            build_fast_experts(layers)
            if mtp:
                build_fast_experts(mtp)
            t_s = round(time.time() - t0, 1)
            all_t = [None] * WORLD_SIZE
            if WORLD_SIZE > 1:
                dist.all_gather_object(all_t, {"rank": RANK, "s": t_s, "mtp": len(mtp), "n_params": len(loaded)})
            else:
                all_t = [{"rank": 0, "s": t_s, "mtp": len(mtp), "n_params": len(loaded)}]
            log("LOADED_TRACE_MODEL", max_s=max(x["s"] for x in all_t), per_rank=all_t)
            return args, embed, layers, norm, head, mtp, engram_hash
    finally:
        ds_model.dist = orig_dist


# ---------------------------------------------------------------- forward step helper (exact + capture)
@torch.inference_mode()
def run_stage_forward(
    args, embed, layers, norm, head, engram_hash,
    in_spec, out_spec,
    xb_cpu, start_pos,
    routers,
    hs_prev_token,  # dict L -> [B, D] fp32 (for decode step t > 0) OR None (for full-sequence prefill)
    capture_routers=True,
    capture_pre_only=False,
):
    """Run one sequence or single-token batch through rank 0 -> ... -> rank W-1.

    Returns on each rank:
      local_true_e: [B, S, L_local, K] int16 (CPU)
      local_true_w: [B, S, L_local, K] float16 (CPU)
      local_pred_e: dict name -> [B, S, L_local, TOP_M] int16 (CPU)
      local_pred_p: dict name -> [B, S, L_local, TOP_M] float16 (CPU)
      local_pre_e:  dict name -> [B, S, L_local, 16] int16 (CPU) if capture_pre_only
      last_hs:      dict L -> [B, D] fp32 (final position's MoE input per local layer)
      (on IS_LAST only): next_tok [B] int64, main_hidden [B, S, 3*D] bf16
    """
    B, S = xb_cpu.shape
    sa = ds_model.shared_attn
    sa.compress_kv = sa.index_k = sa.topk_idxs = sa.candidates = None

    # Receive from RANK - 1
    if IS_FIRST:
        xb_dev = xb_cpu.to(DEV)
        emb = embed(xb_dev)  # [B, S, D] bf16
        h = emb.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        pre_mix = ds_model.make_identity_pre_mix(h, args.hc_mult)
        hs_ring = torch.zeros((MAX_LAG, B, S, D), dtype=torch.bfloat16, device=DEV)
        emb_f = emb
    else:
        h = torch.empty((B, S, args.hc_mult, D), dtype=torch.bfloat16, device=DEV)
        pre_mix = torch.empty((B, S, args.hc_mult), dtype=torch.float32, device=DEV)
        emb_f = torch.empty((B, S, D), dtype=torch.bfloat16, device=DEV)
        hs_ring = torch.empty((MAX_LAG, B, S, D), dtype=torch.bfloat16, device=DEV)
        recv_tensors = [h, pre_mix, emb_f, hs_ring]
        # shared_attn buffers
        recv_sa = {}
        spec = in_spec[RANK]
        if "compress_kv" in spec:
            cr = spec["compress_kv"]
            recv_sa["compress_kv"] = torch.empty((args.max_batch_size, args.max_seq_len // cr, args.head_dim), dtype=torch.bfloat16, device=DEV)
            recv_tensors.append(recv_sa["compress_kv"])
        if "index_k" in spec:
            cr = spec["index_k"]
            recv_sa["index_k"] = torch.empty((args.max_batch_size, args.max_seq_len // cr, args.index_head_dim), dtype=torch.bfloat16, device=DEV)
            recv_tensors.append(recv_sa["index_k"])
        end_pos = start_pos + S
        if "topk_idxs" in spec:
            cr = spec["topk_idxs"]
            tk = min(args.index_topk, end_pos // cr)
            recv_sa["topk_idxs"] = torch.empty((B, S, tk), dtype=torch.int32, device=DEV)
            recv_tensors.append(recv_sa["topk_idxs"])
        if "candidates" in spec:
            cr = spec["candidates"]
            clen = end_pos // cr
            recv_sa["candidates"] = torch.empty((B, S, clen), dtype=torch.uint8, device=DEV)
            recv_tensors.append(recv_sa["candidates"])
        if BACKEND == "nccl":
            for req in dist.batch_isend_irecv([dist.P2POp(dist.irecv, t, RANK - 1) for t in recv_tensors]):
                req.wait()
        else:
            for t in recv_tensors:
                dist.recv(t, src=RANK - 1)
        sa.compress_kv = recv_sa.get("compress_kv")
        sa.index_k = recv_sa.get("index_k")
        sa.topk_idxs = recv_sa.get("topk_idxs")
        sa.candidates = recv_sa["candidates"].bool() if "candidates" in recv_sa else None

    # Local engram hashes if needed (engram_hash buffers live on CPU)
    engram_hashes = engram_hash(xb_cpu, start_pos, None) if engram_hash is not None else None

    local_true_e = torch.empty((B, S, LAYERS_PER_RANK, K), dtype=torch.int16)
    local_true_w = torch.empty((B, S, LAYERS_PER_RANK, K), dtype=torch.float16)
    local_pred_e = {n: torch.empty((B, S, LAYERS_PER_RANK, TOP_M), dtype=torch.int16) for n in ROUTER_NAMES} if capture_routers else {}
    local_pred_p = {n: torch.empty((B, S, LAYERS_PER_RANK, TOP_M), dtype=torch.float16) for n in ROUTER_NAMES} if capture_routers else {}
    local_pre_e = {n: torch.empty((B, S, LAYERS_PER_RANK, 16), dtype=torch.int16) for n in ROUTER_NAMES} if (capture_routers and capture_pre_only) else {}
    last_hs = {}
    main_hiddens = []
    emb_fp32 = emb_f.float()

    for idx, L in enumerate(range(L0, L1)):
        layer = layers[idx]
        with ds_model.set_dtype(torch.bfloat16):
            if layer.engram is not None:
                h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], None)
            if IS_LAST and CAPTURE_DSPARK and L in args.dspark_target_layer_ids:
                main_hiddens.append(h.mean(dim=2))

            # Attention sub-block (model.py's get_window_topk_idxs uses default device for torch.arange)
            residual = h
            attn_pre, attn_post, attn_comb = layer.hc_mixes(h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base)
            xa = layer.attn_norm(layer.hc_pre(h, pre_mix))
            with torch.device(DEV):
                xa = layer.attn(xa, start_pos)
            h = layer.hc_post(xa, residual, attn_post, attn_comb)

            # FFN / MoE sub-block
            residual = h
            ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base)
            xm = layer.ffn_norm(layer.hc_pre(h, attn_pre))  # [B, S, D] bf16 — exact MoE block input!

        xm_fp32 = xm.float()
        last_hs[L] = xm_fp32[:, -1, :].clone()

        # Exact released gate
        xm_flat = xm.reshape(-1, D)
        tw, te = exact_gate(layer.ffn, xm_flat)
        local_true_e[:, :, idx, :] = te.view(B, S, K).to(torch.int16).cpu()
        local_true_w[:, :, idx, :] = tw.view(B, S, K).to(torch.float16).cpu()

        # Trained routers prediction (fp32)
        if capture_routers:
            if hs_prev_token is None:
                h_prev = torch.zeros_like(xm_fp32)
                if S > 1:
                    h_prev[:, 1:, :] = xm_fp32[:, :-1, :]
            else:
                h_prev = hs_prev_token[L].unsqueeze(1)
            for name in ROUTER_NAMES:
                lag, mods = routers[name]
                r_mod = mods[L]
                h_lag = hs_ring[(L - lag) % MAX_LAG].float() if L >= lag else None
                z = r_mod(emb_fp32, h_prev, h_lag)  # [B, S, NE]
                probs = F.softmax(z, dim=-1)
                tp, ti = probs.topk(min(TOP_M, NE), dim=-1)
                local_pred_e[name][:, :, idx, : ti.shape[-1]] = ti.to(torch.int16).cpu()
                local_pred_p[name][:, :, idx, : tp.shape[-1]] = tp.to(torch.float16).cpu()
                if capture_pre_only:
                    z_pre = r_mod.forward_pre(emb_fp32, h_prev)
                    ti_pre = z_pre.topk(min(16, NE), dim=-1)[1]
                    local_pre_e[name][:, :, idx, : ti_pre.shape[-1]] = ti_pre.to(torch.int16).cpu()

        # Update ring buffer with current layer's MoE input
        hs_ring[L % MAX_LAG] = xm

        # Run exact experts + shared expert (bf16 default dtype required by TileLang fp8_gemm!)
        with ds_model.set_dtype(torch.bfloat16):
            y_routed = run_fast_experts(layer.ffn, xm_flat, te, tw).view(B, S, D)
            y_shared = layer.ffn.shared_experts(xm)
            h = layer.hc_post(y_routed + y_shared, residual, ffn_post, ffn_comb)
            pre_mix = ffn_pre

    # Send to RANK + 1
    if not IS_LAST:
        send_tensors = [h.contiguous(), pre_mix.contiguous(), emb_f.contiguous(), hs_ring.contiguous()]
        spec = out_spec[RANK]
        if "compress_kv" in spec:
            send_tensors.append(sa.compress_kv.contiguous())
        if "index_k" in spec:
            send_tensors.append(sa.index_k.contiguous())
        if "topk_idxs" in spec:
            send_tensors.append(sa.topk_idxs.to(torch.int32).contiguous())
        if "candidates" in spec:
            send_tensors.append(sa.candidates.to(torch.uint8).contiguous())
        if BACKEND == "nccl":
            for req in dist.batch_isend_irecv([dist.P2POp(dist.isend, t, RANK + 1) for t in send_tensors]):
                req.wait()
        else:
            for t in send_tensors:
                dist.send(t, dst=RANK + 1)
        return local_true_e, local_true_w, local_pred_e, local_pred_p, local_pre_e, last_hs, None, None

    # Last rank: final norm + head
    h_final = layers[-1].hc_pre(h, pre_mix)
    logits = head(norm(h_final))  # [B, V] fp32 (last position)
    next_tok = logits.argmax(dim=-1)  # greedy
    main_hidden = torch.cat(main_hiddens, dim=-1) if main_hiddens else None
    return local_true_e, local_true_w, local_pred_e, local_pred_p, local_pre_e, last_hs, next_tok, main_hidden


@torch.inference_mode()
def run_dspark_spec(args, mtp, input_ids, main_hidden, start_pos):
    # inference/model.py's get_dspark_topk_idxs uses default device and fp8_gemm uses default dtype bf16
    with torch.device(DEV), ds_model.set_dtype(torch.bfloat16):
        h, main_x = mtp[0].forward_embed(main_hidden, input_ids)
        pre_mix = ds_model.make_identity_pre_mix(h, args.hc_mult)
        for layer in mtp:
            if start_pos == 0:
                layer.attn(h, start_pos, main_x)
            else:
                residual = h
                attn_pre, attn_post, attn_comb = layer.hc_mixes(h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base)
                xa = layer.attn_norm(layer.hc_pre(h, pre_mix))
                xa = layer.attn(xa, start_pos, main_x)
                h = layer.hc_post(xa, residual, attn_post, attn_comb)

                residual = h
                ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base)
                xm = layer.ffn_norm(layer.hc_pre(h, attn_pre))
                B_, S_, D_ = xm.shape
                xm_flat = xm.reshape(-1, D_)
                tw, te = exact_gate(layer.ffn, xm_flat)
                yr = run_fast_experts(layer.ffn, xm_flat, te, tw).view(B_, S_, D_)
                ys = layer.ffn.shared_experts(xm)
                h = layer.hc_post(yr + ys, residual, ffn_post, ffn_comb)
                pre_mix = ffn_pre
        if start_pos == 0:
            return None
        return mtp[-1].forward_head(h, pre_mix, input_ids)


def gather_layer_arrays(arr_cpu):
    """Gather [B, S, L_local, ...] across ranks onto rank 0 -> [B, S, NL, ...]."""
    if WORLD_SIZE == 1:
        return arr_cpu.numpy()
    parts = [None] * WORLD_SIZE if IS_FIRST else None
    dist.gather_object(arr_cpu.numpy(), parts, dst=0)
    if IS_FIRST:
        return np.concatenate(parts, axis=2)
    return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log("CAPTURE_START", world_size=WORLD_SIZE, tiny=TINY, n_win=N_WIN, seq=SEQ,
        prompt_len=PROMPT_LEN, gen_len=GEN_LEN, routers=ROUTER_NAMES, dspark=CAPTURE_DSPARK)

    max_batch = max(len(DOMAINS), 5)
    max_seq = max(SEQ, PROMPT_LEN + GEN_LEN + 8)
    args, embed, layers, norm, head, mtp, engram_hash = load_stage(max_batch, max_seq)
    in_spec, out_spec = build_stage_boundary_specs(args)
    routers = load_local_routers()
    log("ROUTERS_LOADED", n=len(ROUTER_NAMES))

    # Load held-out data (5 domains)
    eval_seqs = {}
    if TINY:
        rng = torch.Generator().manual_seed(42)
        for d in DOMAINS:
            eval_seqs[d] = torch.randint(10, VOCAB_SIZE, (max(N_WIN, 2), max(SEQ, PROMPT_LEN)), generator=rng, dtype=torch.long)
    else:
        for d in DOMAINS:
            blob = torch.load(os.path.join(DATA_DIR, f"{d}.pt"), map_location="cpu", weights_only=True)
            eval_seqs[d] = blob["eval"][:, :SEQ].long()

    # ================================================================
    # Part A: Long multi-domain teacher-forced traces (5 domains x N_WIN x SEQ)
    # ================================================================
    tA = time.time()
    # Run N_WIN batches of B=5 (one window from each domain per batch)
    all_tok = []
    all_te, all_tw = [], []
    all_pe = {n: [] for n in ROUTER_NAMES}
    all_pp = {n: [] for n in ROUTER_NAMES}

    for wi in range(N_WIN):
        reinit_buffers(layers, mtp, args)
        xb = torch.stack([eval_seqs[d][wi, :SEQ] for d in DOMAINS], dim=0)  # [5, SEQ]
        lte, ltw, lpe, lpp, _, _, _, _ = run_stage_forward(
            args, embed, layers, norm, head, engram_hash, in_spec, out_spec,
            xb, start_pos=0, routers=routers, hs_prev_token=None, capture_routers=True, capture_pre_only=False,
        )
        te = gather_layer_arrays(lte)
        tw = gather_layer_arrays(ltw)
        if IS_FIRST:
            all_tok.append(xb.numpy().astype(np.int32))
            all_te.append(te)
            all_tw.append(tw)
        for n in ROUTER_NAMES:
            pe = gather_layer_arrays(lpe[n])
            pp = gather_layer_arrays(lpp[n])
            if IS_FIRST:
                all_pe[n].append(pe)
                all_pp[n].append(pp)

    if IS_FIRST:
        # Shape: [5 domains, N_WIN, SEQ, ...] -> flatten windows per domain to [5, N_WIN*SEQ, ...]
        tok_arr = np.transpose(np.stack(all_tok, axis=0), (1, 0, 2))               # [5, N_WIN, SEQ]
        te_arr = np.transpose(np.stack(all_te, axis=0), (1, 0, 2, 3, 4))           # [5, N_WIN, SEQ, NL, K]
        tw_arr = np.transpose(np.stack(all_tw, axis=0), (1, 0, 2, 3, 4))
        save_dict = {
            "domains": np.array(DOMAINS),
            "token_ids": tok_arr,
            "true_experts": te_arr,
            "true_weights": tw_arr,
        }
        for n in ROUTER_NAMES:
            save_dict[f"pred_e__{n}"] = np.transpose(np.stack(all_pe[n], axis=0), (1, 0, 2, 3, 4))
            save_dict[f"pred_p__{n}"] = np.transpose(np.stack(all_pp[n], axis=0), (1, 0, 2, 3, 4))
        partA_path = os.path.join(OUT_DIR, "trace_multidomain.npz")
        np.savez(partA_path + ".tmp.npz", **save_dict)
        os.replace(partA_path + ".tmp.npz", partA_path)
        log("PART_A_DONE", path=partA_path, s=round(time.time() - tA, 1),
            mb=round(os.path.getsize(partA_path) / 1e6, 1), shape=list(te_arr.shape))

    # ================================================================
    # Part B: Real autoregressive greedy decode + native DSpark 5-token drafts
    # ================================================================
    tB = time.time()
    reinit_buffers(layers, mtp, args)
    # Pick a distinct eval window (window index N_WIN) for each domain's prompt
    p_idx = min(N_WIN, eval_seqs[DOMAINS[0]].shape[0] - 1)
    prompts = torch.stack([eval_seqs[d][p_idx, :PROMPT_LEN] for d in DOMAINS], dim=0)  # [5, PROMPT_LEN]

    # Prefill prompt (start_pos = 0)
    _, _, _, _, _, last_hs, first_tok, main_hidden = run_stage_forward(
        args, embed, layers, norm, head, engram_hash, in_spec, out_spec,
        prompts, start_pos=0, routers=routers, hs_prev_token=None, capture_routers=False,
    )
    if IS_LAST and CAPTURE_DSPARK:
        run_dspark_spec(args, mtp, first_tok, main_hidden, start_pos=0)

    # Broadcast first_tok from IS_LAST to all ranks
    cur_tok = first_tok.to(DEV) if IS_LAST else torch.empty((len(DOMAINS),), dtype=torch.long, device=DEV)
    if WORLD_SIZE > 1:
        dist.broadcast(cur_tok, src=WORLD_SIZE - 1)

    gen_toks = np.zeros((len(DOMAINS), PROMPT_LEN + GEN_LEN), dtype=np.int32)
    gen_toks[:, :PROMPT_LEN] = prompts.numpy().astype(np.int32)
    dspark_drafts = np.zeros((len(DOMAINS), GEN_LEN, args.dspark_block_size if CAPTURE_DSPARK else 1), dtype=np.int32)
    dspark_conf = np.zeros((len(DOMAINS), GEN_LEN, args.dspark_block_size if CAPTURE_DSPARK else 1), dtype=np.float16)

    dec_te_steps, dec_tw_steps = [], []
    dec_pe_steps = {n: [] for n in ROUTER_NAMES}
    dec_pp_steps = {n: [] for n in ROUTER_NAMES}
    dec_pre_steps = {n: [] for n in ROUTER_NAMES}

    hs_prev = last_hs
    for step in range(GEN_LEN):
        pos = PROMPT_LEN + step
        gen_toks[:, pos] = cur_tok.cpu().numpy().astype(np.int32)
        xb_step = cur_tok.cpu().unsqueeze(1)  # [5, 1]
        lte, ltw, lpe, lpp, lpre, next_hs, next_tok, mh = run_stage_forward(
            args, embed, layers, norm, head, engram_hash, in_spec, out_spec,
            xb_step, start_pos=pos, routers=routers, hs_prev_token=hs_prev,
            capture_routers=True, capture_pre_only=True,
        )
        hs_prev = next_hs

        # Run native DSpark on last rank
        if IS_LAST and CAPTURE_DSPARK:
            out_ids, _, conf = run_dspark_spec(args, mtp, next_tok, mh, start_pos=pos)
            # out_ids: [5, block_size + 1], out_ids[:, 0] == next_tok, out_ids[:, 1:] are 5 drafted tokens!
            dspark_drafts[:, step, :] = out_ids[:, 1:].cpu().numpy().astype(np.int32)
            dspark_conf[:, step, :] = conf.float().cpu().numpy().astype(np.float16)

        dec_te_steps.append(lte)
        dec_tw_steps.append(ltw)
        for n in ROUTER_NAMES:
            dec_pe_steps[n].append(lpe[n])
            dec_pp_steps[n].append(lpp[n])
            dec_pre_steps[n].append(lpre[n])

        cur_tok = next_tok.to(DEV) if IS_LAST else torch.empty((len(DOMAINS),), dtype=torch.long, device=DEV)
        if WORLD_SIZE > 1:
            dist.broadcast(cur_tok, src=WORLD_SIZE - 1)

        if (step + 1) % 64 == 0:
            log("DECODE_PROGRESS", step=step + 1, total=GEN_LEN, s=round(time.time() - tB, 1))

    # Gather decode arrays across ranks
    te_dec = gather_layer_arrays(torch.cat(dec_te_steps, dim=1))   # [5, GEN_LEN, NL, K]
    tw_dec = gather_layer_arrays(torch.cat(dec_tw_steps, dim=1))
    pe_dec = {n: gather_layer_arrays(torch.cat(dec_pe_steps[n], dim=1)) for n in ROUTER_NAMES}
    pp_dec = {n: gather_layer_arrays(torch.cat(dec_pp_steps[n], dim=1)) for n in ROUTER_NAMES}
    pre_dec = {n: gather_layer_arrays(torch.cat(dec_pre_steps[n], dim=1)) for n in ROUTER_NAMES}

    # Send DSpark arrays from IS_LAST to IS_FIRST
    if WORLD_SIZE > 1:
        box = [(dspark_drafts, dspark_conf) if IS_LAST else None]
        dist.broadcast_object_list(box, src=WORLD_SIZE - 1)
        dspark_drafts, dspark_conf = box[0]

    if IS_FIRST:
        # Compute exact greedy DSpark acceptance lengths per domain!
        # At decode step `step` (position pos = PROMPT_LEN + step), backbone predicted next_tok = gen_toks[pos + 1]
        # and DSpark drafted `dspark_drafts[:, step, 0..4]` for positions pos+2 .. pos+6!
        # Let's check BOTH offset alignments (pos+1 vs pos+2) in the summary so we verify alignment empirically!
        acc_stats = {}
        for off_name, off in (("next_after_tok", 2), ("at_next_tok", 1)):
            per_dom = {}
            for di, d in enumerate(DOMAINS):
                lens = []
                for step in range(GEN_LEN - args.dspark_block_size - 2):
                    pos = PROMPT_LEN + step
                    a = 0
                    for j in range(args.dspark_block_size):
                        if int(dspark_drafts[di, step, j]) == int(gen_toks[di, pos + off + j]):
                            a += 1
                        else:
                            break
                    lens.append(a)
                per_dom[d] = {
                    "mean_accepted_drafts": round(float(np.mean(lens)), 3),
                    "mean_tokens_per_verify": round(1.0 + float(np.mean(lens)), 3),
                    "hist": [int(sum(1 for x in lens if x == k)) for k in range(args.dspark_block_size + 1)],
                }
            acc_stats[off_name] = per_dom

        save_b = {
            "domains": np.array(DOMAINS),
            "prompt_len": np.int64(PROMPT_LEN),
            "gen_len": np.int64(GEN_LEN),
            "tokens": gen_toks,
            "dspark_drafts": dspark_drafts,
            "dspark_conf": dspark_conf,
            "true_experts": te_dec,
            "true_weights": tw_dec,
        }
        for n in ROUTER_NAMES:
            save_b[f"pred_e__{n}"] = pe_dec[n]
            save_b[f"pred_p__{n}"] = pp_dec[n]
            save_b[f"pred_pre__{n}"] = pre_dec[n]
        partB_path = os.path.join(OUT_DIR, "trace_decode_dspark.npz")
        np.savez(partB_path + ".tmp.npz", **save_b)
        os.replace(partB_path + ".tmp.npz", partB_path)

        # Print decoded snippet of domain 0 (wiki) and domain 3 (code) if not TINY
        snippets = {}
        if not TINY:
            tok = AutoTokenizer.from_pretrained(SRC, trust_remote_code=True)
            for di in (0, 3, 4):
                snippets[DOMAINS[di]] = tok.decode(gen_toks[di, PROMPT_LEN : PROMPT_LEN + 60].tolist())

        summary = {
            "part_a": partA_path,
            "part_b": partB_path,
            "dspark_acceptance": acc_stats,
            "snippets": snippets,
            "part_b_s": round(time.time() - tB, 1),
            "done_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        log("PART_B_DONE", s=summary["part_b_s"], dspark_acceptance=acc_stats)
        if DONE_FILE:
            with open(DONE_FILE + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
            os.replace(DONE_FILE + ".tmp", DONE_FILE)
        print("CAPTURE_DSV41_TRACES_DONE", flush=True)

    if WORLD_SIZE > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
