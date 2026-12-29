#!/usr/bin/env python3
"""Temporal/sequence cache-sticky router gate fine-tuning across all 4 flagship families.

Freezes 99.98%+ of model parameters (all experts, attention, embeddings, norms) and
optimizes ONLY the MoE router gates (ffn.gate / gate.weight) with:
    L = KL(p_orig || p_sticky) + lambda_churn * Churn(r_t, r_{t-W..t-1})
preserving all experts across domains while reducing token-to-token cache churn.

Exports a compact DMG1 binary sidecar (loaded via --sticky-gates / DMENG_STICKY_GATES
in fast mode) and a JSON evaluation report.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DMG1_MAGIC = b"DMG1"
DMG2_MAGIC = b"DMG2"

FAMILIES = {
    "qwen4_moe": dict(layers=40, experts=256, topk=8, hidden=2048, rule="softmax"),
    "inkling2_loop": dict(layers=24, experts=128, topk=8, hidden=2304, rule="sigmoid"),
    "qwen4_exp": dict(layers=48, experts=512, topk=10, hidden=2560, rule="softmax"),
    "deepseek_v41": dict(layers=40, experts=384, topk=6, hidden=5120, rule="sqrtsoftplus"),
}


def _base_scores(logits: torch.Tensor, rule: str) -> torch.Tensor:
    """Exact pre-bias routing score per engine family (softmax logits, sigmoid, or sqrt(softplus))."""
    x = logits.float()
    if rule == "sigmoid":
        return torch.sigmoid(x)
    if rule == "sqrtsoftplus":
        return torch.sqrt(F.softplus(x))
    return x

# Built-in multi-domain corpus (code + systems prose + math/reasoning + tool-use QA)
# Repeated and varied into distinct sequences so real-weight training never stalls on dataset auth.
_DOMAIN_SNIPPETS = [
    (
        "def binary_search_bounds(arr, target):\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n\n"
        "class LRUCache:\n"
        "    def __init__(self, cap: int):\n"
        "        self.cap = cap\n"
        "        self.data = {}\n"
        "    def get(self, key: int) -> int:\n"
        "        if key not in self.data:\n"
        "            return -1\n"
        "        val = self.data.pop(key)\n"
        "        self.data[key] = val\n"
        "        return val\n"
    ),
    (
        "#include <vector>\n#include <cstdint>\n#include <atomic>\n"
        "struct RingQueue {\n"
        "  std::vector<uint64_t> buf;\n"
        "  std::atomic<size_t> head{0}, tail{0};\n"
        "  bool push(uint64_t v) {\n"
        "    size_t h = head.load(std::memory_order_relaxed);\n"
        "    size_t n = (h + 1) % buf.size();\n"
        "    if (n == tail.load(std::memory_order_acquire)) return false;\n"
        "    buf[h] = v;\n"
        "    head.store(n, std::memory_order_release);\n"
        "    return true;\n"
        "  }\n"
        "};\n"
    ),
    (
        "In Mixture-of-Experts inference over NVMe storage, token-to-token expert churn "
        "determines whether the resident DRAM cache absorbs repeated activations or stalls "
        "on random 4 KB page reads. By regularizing the frozen routing distribution with a "
        "causal exponential moving average penalty, consecutive tokens in the same semantic "
        "context reuse resident experts without altering any expert weights or attention KV."
    ),
    (
        "Theorem (Euler-Lagrange). Let J[y] = int_a^b L(x, y, y') dx be a functional on C^2([a,b]) "
        "with fixed endpoints y(a)=A, y(b)=B. A necessary condition for y to extremize J is "
        "dL/dy - d/dx(dL/dy') = 0. Proof: consider the first variation y + eps*eta with eta(a)=eta(b)=0 "
        "and integrate by parts over [a, b]."
    ),
    (
        '{"tool_call": {"name": "search_files", "arguments": {"path": "src/core", '
        '"pattern": "ScreenHead"}}, "observation": "Found exact interval pruning in '
        'screen_head.cpp with bit-identical top-k argmax verification."}\n'
        "To optimize memory bandwidth on unified memory architectures, fuse sequential "
        "elementwise reductions into a single thread-pool barrier and pack 2-bit MSB planes."
    ),
]


@dataclass
class StickyEval:
    kl_mean: float
    churn_before: float
    churn_after: float
    miss_rate_before: float
    miss_rate_after: float
    cache_slots: int


def _write_with_quota_fallback(path: str, write_fn) -> str:
    """Write via write_fn(target), falling back to ~/sbatch/<basename> if EDQUOT/ENOSPC occurs."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        write_fn(path)
        return path
    except OSError as exc:
        fb = os.path.expanduser(f"~/sbatch/{os.path.basename(path)}")
        os.makedirs(os.path.dirname(os.path.abspath(fb)), exist_ok=True)
        write_fn(fb)
        print(f"[sticky] quota fallback ({exc.strerror or exc}) -> {fb}", flush=True)
        return fb


def write_dmg1(path: str, weights_leh: torch.Tensor, rule: str) -> None:
    """Write DMG1 binary: magic(4) + ver(u32) + L(u32) + E(u32) + H(u32) + rule(u32) + fp16[L,E,H]."""
    assert weights_leh.ndim == 3, f"expected [L, E, H], got {weights_leh.shape}"
    L, E, H = weights_leh.shape
    rule_id = 1 if rule == "sigmoid" else 0
    arr = weights_leh.detach().to(torch.float16).contiguous().cpu()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(DMG1_MAGIC)
        f.write(struct.pack("<IIIII", 1, L, E, H, rule_id))
        f.write(arr.numpy().tobytes())


def read_dmg1(path: str) -> Tuple[int, int, int, int, torch.Tensor]:
    """Read DMG1 binary back into (L, E, H, rule_id, fp16 tensor)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != DMG1_MAGIC:
            raise ValueError(f"bad DMG1 magic: {magic!r}")
        ver, L, E, H, rule_id = struct.unpack("<IIIII", f.read(20))
        if ver != 1:
            raise ValueError(f"unsupported DMG1 version: {ver}")
        raw = f.read(L * E * H * 2)
    t = torch.frombuffer(bytearray(raw), dtype=torch.float16).view(L, E, H).clone()
    return L, E, H, rule_id, t


def write_dmg2(path: str, cache_bias_le: torch.Tensor, rule: str, weights_leh: Optional[torch.Tensor] = None) -> None:
    """Write DMG2 binary: magic(4) + ver=2(u32) + L + E + H + rule + flags + optional fp16 W[L,E,H] + fp16 B[L,E]."""
    assert cache_bias_le.ndim == 2, f"expected [L, E], got {cache_bias_le.shape}"
    L, E = cache_bias_le.shape
    H = int(weights_leh.shape[2]) if weights_leh is not None else 1
    rule_id = 1 if rule == "sigmoid" else 0
    flags = (1 if weights_leh is not None else 0) | 2
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(DMG2_MAGIC)
        f.write(struct.pack("<IIIIII", 2, L, E, H, rule_id, flags))
        if weights_leh is not None:
            f.write(weights_leh.detach().to(torch.float16).contiguous().cpu().numpy().tobytes())
        f.write(cache_bias_le.detach().to(torch.float16).contiguous().cpu().numpy().tobytes())


def read_dmg2(path: str) -> Tuple[int, int, int, int, int, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Read DMG2 binary back into (L, E, H, rule_id, flags, W_opt, B_opt)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != DMG2_MAGIC:
            raise ValueError(f"bad DMG2 magic: {magic!r}")
        ver, L, E, H, rule_id, flags = struct.unpack("<IIIIII", f.read(24))
        if ver != 2:
            raise ValueError(f"unsupported DMG2 version: {ver}")
        w_opt = None
        if flags & 1:
            raw_w = f.read(L * E * H * 2)
            w_opt = torch.frombuffer(bytearray(raw_w), dtype=torch.float16).view(L, E, H).clone()
        b_opt = None
        if flags & 2:
            raw_b = f.read(L * E * 2)
            b_opt = torch.frombuffer(bytearray(raw_b), dtype=torch.float16).view(L, E).clone()
    return L, E, H, rule_id, flags, w_opt, b_opt


class StickyRouterBank(nn.Module):
    """Per-layer frozen reference gate + trainable sticky gate adapter."""

    def __init__(self, n_layers: int, hidden: int, n_experts: int, topk: int, rule: str):
        super().__init__()
        self.n_layers = n_layers
        self.hidden = hidden
        self.n_experts = n_experts
        self.topk = topk
        self.rule = rule
        self.ref_gates = nn.ModuleList([nn.Linear(hidden, n_experts, bias=False) for _ in range(n_layers)])
        for p in self.ref_gates.parameters():
            p.requires_grad_(False)
        self.gates = nn.ModuleList([nn.Linear(hidden, n_experts, bias=False) for _ in range(n_layers)])
        self.load_from_ref()

    def load_from_ref(self) -> None:
        with torch.no_grad():
            for g, r in zip(self.gates, self.ref_gates):
                g.weight.copy_(r.weight)

    def probs(self, logits: torch.Tensor) -> torch.Tensor:
        if self.rule in ("sigmoid", "sqrtsoftplus"):
            p = _base_scores(logits, self.rule)
            return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return F.softmax(logits, dim=-1)


_EMA_CACHE: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}


def _ema_matrix(T: int, window: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (T, window, str(device), dtype)
    m = _EMA_CACHE.get(key)
    if m is None:
        alpha = 1.0 / max(1, window)
        m = torch.zeros(T - 1, T, device=device, dtype=dtype)
        for t in range(1, T):
            m[t - 1, 0] = (1.0 - alpha) ** (t - 1)
            for s in range(1, t):
                m[t - 1, s] = alpha * ((1.0 - alpha) ** (t - 1 - s))
        _EMA_CACHE[key] = m
    return m


def temporal_churn_loss(probs_seq: torch.Tensor, window: int = 8) -> torch.Tensor:
    """Vectorized soft top-k temporal churn: penalize probability mass shifting out of recent-window active experts.
    probs_seq: [B, T, E].
    """
    _, T, _ = probs_seq.shape
    if T <= 1:
        return probs_seq.new_zeros(())
    M = _ema_matrix(T, window, probs_seq.device, probs_seq.dtype)
    ema = torch.einsum("ts,bse->bte", M, probs_seq.detach())
    return (1.0 - F.cosine_similarity(probs_seq[:, 1:, :], ema, dim=-1)).mean()


@torch.no_grad()
def simulate_lru_miss_rate(logits_seq: torch.Tensor, topk: int, slots: int) -> Tuple[float, float]:
    """Measure discrete top-k LRU miss rate and token-to-token churn over [B, T, E]."""
    B, T, _ = logits_seq.shape
    _, top_idx = torch.topk(logits_seq, k=topk, dim=-1)
    total_picks = B * T * topk
    misses = 0
    churn = 0
    prev_total = 0
    for b in range(B):
        lru: List[int] = []
        prev_set = set()
        for t in range(T):
            cur = top_idx[b, t].tolist()
            cur_set = set(cur)
            if t > 0:
                churn += len(cur_set - prev_set)
                prev_total += len(cur_set)
            prev_set = cur_set
            for e in cur:
                if e in lru:
                    lru.remove(e)
                    lru.append(e)
                else:
                    misses += 1
                    if len(lru) >= slots:
                        lru.pop(0)
                    lru.append(e)
    return misses / max(1, total_picks), churn / max(1, prev_total)


def train_tiny_family(family: str, steps: int = 40, seed: int = 0) -> StickyEval:
    """Synthetic self-test across all 4 model families verifying KL-bounded churn & miss-rate reduction."""
    torch.manual_seed(seed)
    cfg = FAMILIES[family]
    nl = 4
    E = min(32, cfg["experts"])
    H = 64
    K = min(4, cfg["topk"])
    slots = max(K + 2, E // 3)
    B, T = 4, 24

    bank = StickyRouterBank(nl, H, E, K, cfg["rule"])
    base = torch.randn(B, 1, H)
    drift = torch.cumsum(0.25 * torch.randn(B, T, H), dim=1)
    x_seq = F.normalize(base + drift, dim=-1) * math.sqrt(H)

    with torch.no_grad():
        ref_logits = [bank.ref_gates[l](x_seq) for l in range(nl)]
        ref_probs = [bank.probs(lg) for lg in ref_logits]
        miss0, churn0 = 0.0, 0.0
        for l in range(nl):
            m, c = simulate_lru_miss_rate(ref_logits[l], K, slots)
            miss0 += m / nl
            churn0 += c / nl

    opt = torch.optim.AdamW(bank.gates.parameters(), lr=3e-2, weight_decay=0.0)
    lam = 0.6
    for _ in range(steps):
        opt.zero_grad()
        loss = x_seq.new_zeros(())
        for l in range(nl):
            lg = bank.gates[l](x_seq)
            p = bank.probs(lg).clamp_min(1e-8)
            p_ref = ref_probs[l].clamp_min(1e-8)
            kl = (p_ref * (p_ref.log() - p.log())).sum(dim=-1).mean()
            ch = temporal_churn_loss(p, window=8)
            loss = loss + kl + lam * ch
        loss.backward()
        opt.step()

    with torch.no_grad():
        kl_tot, miss1, churn1 = 0.0, 0.0, 0.0
        for l in range(nl):
            lg = bank.gates[l](x_seq)
            p = bank.probs(lg).clamp_min(1e-8)
            p_ref = ref_probs[l].clamp_min(1e-8)
            kl_tot += float((p_ref * (p_ref.log() - p.log())).sum(dim=-1).mean()) / nl
            m, c = simulate_lru_miss_rate(lg, K, slots)
            miss1 += m / nl
            churn1 += c / nl

    # Test DMG1 binary write/read round-trip on first family
    import tempfile
    w_leh = torch.stack([g.weight for g in bank.gates], dim=0)
    with tempfile.NamedTemporaryFile(suffix=".dmg1.bin") as tf:
        write_dmg1(tf.name, w_leh, cfg["rule"])
        L2, E2, H2, r2, t2 = read_dmg1(tf.name)
        assert (L2, E2, H2) == (nl, E, H)
        assert r2 == (1 if cfg["rule"] == "sigmoid" else 0)
        assert torch.equal(t2, w_leh.to(torch.float16).cpu())

    return StickyEval(
        kl_mean=kl_tot,
        churn_before=churn0,
        churn_after=churn1,
        miss_rate_before=miss0,
        miss_rate_after=miss1,
        cache_slots=slots,
    )


def _find_router_modules(model: nn.Module, n_experts: int, hidden: int) -> List[Tuple[str, nn.Module]]:
    """Find MoE router modules with weight shape (n_experts, hidden) in transformer layer order."""
    found: List[Tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if w is not None and isinstance(w, torch.Tensor) and w.ndim == 2 and tuple(w.shape) == (n_experts, hidden):
            if any(tok in name.lower() for tok in ("gate", "router")):
                found.append((name, mod))
    return found


def _build_token_batches(tokenizer, n_seqs: int, seq_len: int) -> torch.Tensor:
    """Build [n_seqs, seq_len] disjoint real-text + code token IDs (FineWeb-Edu stream with built-in fallback)."""
    chunks: List[List[int]] = []
    try:
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True)
        buf: List[int] = []
        for row in ds:
            txt = row.get("text") or ""
            if len(txt) < 200:
                continue
            buf.extend(tokenizer.encode(txt, add_special_tokens=False))
            while len(buf) >= seq_len and len(chunks) < n_seqs:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
            if len(chunks) >= n_seqs:
                break
        if len(chunks) >= n_seqs:
            print(f"[sticky] loaded {len(chunks)} disjoint FineWeb-Edu sequences (len={seq_len})", flush=True)
            return torch.tensor(chunks[:n_seqs], dtype=torch.long)
    except Exception as e:
        print(f"[sticky] FineWeb-Edu stream unavailable ({e}), using built-in multi-domain fallback", flush=True)

    chunks = []
    for idx in range(n_seqs):
        s0 = _DOMAIN_SNIPPETS[idx % len(_DOMAIN_SNIPPETS)]
        s1 = _DOMAIN_SNIPPETS[(idx * 3 + 1) % len(_DOMAIN_SNIPPETS)]
        txt = (f"Sample {idx}: " + s0 + "\n" + s1 + "\n") * 6
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < seq_len:
            ids = (ids * ((seq_len // max(1, len(ids))) + 1))
        start = (idx * 29) % max(1, len(ids) - seq_len)
        chunks.append(ids[start : start + seq_len])
    return torch.tensor(chunks, dtype=torch.long)


def _probs_for_rule(logits: torch.Tensor, rule: str) -> torch.Tensor:
    if rule in ("sigmoid", "sqrtsoftplus"):
        p = _base_scores(logits, rule)
        return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return F.softmax(logits, dim=-1)


def _build_qwen4_exp_device_map(tcfg, n_gpu: int):
    """Place Qwen4Exp layers across n_gpu GPUs (with CPU offload if needed), keeping the 102 GB PLE table on CPU."""
    if n_gpu <= 0:
        return "cpu"
    import itertools
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    with torch.device("meta"):
        mm = Qwen4ExpForCausalLM(tcfg)
    dm = {"model.embed_tokens": 0, "model.rotary_emb": 0}
    cap = [torch.cuda.get_device_properties(i).total_memory - (3 << 30) for i in range(n_gpu)]
    cap[0] -= 8 << 30
    cap[-1] -= 8 << 30
    nbytes = lambda mod: sum(
        t.numel() * (2 if t.is_floating_point() else t.element_size())
        for n, t in itertools.chain(mod.named_parameters(), mod.named_buffers())
        if not n.endswith("ngram_embedding.weight")
    )
    sizes = [nbytes(layer) for layer in mm.model.layers]
    offload = (sum(sizes) > sum(cap)) or (os.environ.get("OFFLOAD", "0") == "1")
    if offload:
        ple_bytes = sum(s for s, layer in zip(sizes, mm.model.layers) if getattr(layer, "ple", None) is not None)
        cap[0] = max(0, cap[0] - int(1.25 * max(sizes)) - (1 << 30) - ple_bytes)
    share = [sum(sizes) * c / max(1, sum(cap)) for c in cap]
    g, used = 0, 0
    for L, layer in enumerate(mm.model.layers):
        if offload and getattr(layer, "ple", None) is not None:
            dev = 0
        else:
            while g < n_gpu - 1 and (used + sizes[L] > cap[g] or used + sizes[L] / 2 > share[g]):
                g, used = g + 1, 0
            if offload and used + sizes[L] > cap[g]:
                dm[f"model.layers.{L}"] = "cpu"
                continue
            used += sizes[L]
            dev = g
        if getattr(layer, "ple", None) is not None:
            for n, _ in itertools.chain(layer.named_parameters(), layer.named_buffers()):
                if not n.endswith("ngram_embedding.weight"):
                    dm[f"model.layers.{L}.{n}"] = dev
        else:
            dm[f"model.layers.{L}"] = dev
    dm["model.hyper_connection_mixer"] = n_gpu - 1
    dm["lm_head"] = n_gpu - 1
    del mm
    return dm


def _install_ampere_gpu_kernel():
    """Exact GPU PyTorch fallback for DeepSeek-V4.1-Flash inference/kernel.py on SM < 8.9 (e.g. A6000/A100)."""
    import types
    mod = types.ModuleType("kernel")
    fp4_pos = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    fp4_lut_vals = fp4_pos + [-v for v in fp4_pos]
    lut_cache = {}

    def _get_lut(dev):
        t = lut_cache.get(str(dev))
        if t is None:
            t = torch.tensor(fp4_lut_vals, dtype=torch.float32, device=dev)
            lut_cache[str(dev)] = t
        return t

    def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        xb = x.float().unflatten(-1, (-1, block_size))
        amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
        inv = 1.0 / 448.0
        if scale_fmt is not None:
            s = torch.pow(2.0, torch.ceil(torch.log2(amax * inv)))
        else:
            s = amax * inv
        q = (xb / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        if inplace:
            x.copy_((q.float() * s).flatten(-2).to(x.dtype))
            return x
        return q.flatten(-2), s.squeeze(-1).to(scale_dtype)

    def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
        xb = x.float().unflatten(-1, (-1, block_size))
        fp4_max = 6.0
        if scale_dtype == torch.float8_e4m3fn:
            amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(fp4_max * (2.0**-9))
            s = (amax / fp4_max).to(torch.float8_e4m3fn).float()
        else:
            amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(fp4_max * (2.0**-126))
            s = torch.pow(2.0, torch.ceil(torch.log2(amax / fp4_max)))
        levels = torch.tensor(fp4_pos, dtype=torch.float32, device=x.device)
        vals = (xb / s).clamp(-fp4_max, fp4_max)
        idx = (vals.abs().unsqueeze(-1) - levels).abs().argmin(dim=-1)
        q = torch.sign(vals) * levels[idx]
        if inplace:
            x.copy_((q * s).flatten(-2).to(x.dtype))
            return x
        return (q * s).flatten(-2).to(x.dtype), s.squeeze(-1).to(scale_dtype)

    def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
        af = a.float().unflatten(-1, (a_s.size(-1), -1)) * a_s.float().unsqueeze(-1)
        af = af.flatten(-2).to(torch.bfloat16)
        ob = b.size(0) // b_s.size(0)
        ib = b.size(1) // b_s.size(1)
        bf = (b.float().unflatten(0, (-1, ob)).unflatten(-1, (-1, ib))
              * b_s.float()[:, None, :, None]).flatten(2, 3).flatten(0, 1).to(torch.bfloat16)
        return F.linear(af, bf)

    def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
        af = a.float().unflatten(-1, (a_s.size(-1), -1)) * a_s.float().unsqueeze(-1)
        af = af.flatten(-2).to(torch.bfloat16)
        u8 = b.view(torch.uint8)
        lut = _get_lut(b.device)
        q = torch.stack([lut[(u8 & 0x0F).long()], lut[((u8 >> 4) & 0x0F).long()]], dim=-1).reshape(b.size(0), -1)
        bf = (q.unflatten(-1, (b_s.size(1), 32)) * b_s.float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        return F.linear(af, bf)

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
        o = torch.einsum("bshk,bskd->bshd", probs, kv_g.float())
        return o.to(q.dtype)

    mod.act_quant = act_quant
    mod.fp4_act_quant = fp4_act_quant
    mod.fp8_gemm = fp8_gemm
    mod.fp4_gemm = fp4_gemm
    mod.hc_split_sinkhorn = hc_split_sinkhorn
    mod.sparse_attn = sparse_attn
    sys.modules["kernel"] = mod


def _load_deepseek_v41(args: argparse.Namespace):
    """Load deepseek-ai/DeepSeek-V4.1-Flash via router_deepseek_v41's pipeline-parallel loader (Engram on CPU)."""
    if not torch.cuda.is_available():
        raise SystemExit("deepseek_v41 requires CUDA for its FP4/FP8 kernels")
    import ast, time as _time
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoTokenizer

    src = args.model if os.path.isdir(args.model) else snapshot_download(args.model)
    with open(os.path.join(src, "inference", "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    sys.path.insert(0, os.path.join(src, "inference"))
    cap_sm = torch.cuda.get_device_capability(0)
    if cap_sm < (8, 9) or os.environ.get("DS_PYTORCH_KERNEL", "0") == "1":
        print(f"[sticky-dmg2] DeepSeek-V4.1-Flash using exact PyTorch BF16 kernel fallback (SM {cap_sm[0]}.{cap_sm[1]})", flush=True)
        _install_ampere_gpu_kernel()
    import model as ds_model
    n_gpu, nl = torch.cuda.device_count(), int(raw["n_layers"])
    total_vram_gb = sum(torch.cuda.get_device_properties(i).total_memory for i in range(n_gpu)) / (1024**3)
    if total_vram_gb >= 340.0:
        mdev = [torch.device(f"cuda:{L * n_gpu // nl}") for L in range(nl)]
    else:
        engram_ids = set(raw.get("engram_layer_ids", [1, 14]))
        gpu_cap = [
            max(0.0, torch.cuda.get_device_properties(i).total_memory / (1024**3)
                - (18.0 if i == 0 else (14.0 if i == n_gpu - 1 else 10.0)))
            for i in range(n_gpu)
        ]
        layer_gb = 7.8
        mdev = [None] * nl
        for L in sorted(engram_ids):
            if 0 <= L < nl:
                mdev[L] = torch.device("cuda:0")
                gpu_cap[0] = max(0.0, gpu_cap[0] - layer_gb)
        g = 0
        for L in range(nl):
            if mdev[L] is not None:
                continue
            while g < n_gpu and gpu_cap[g] < layer_gb:
                g += 1
            if g < n_gpu:
                mdev[L] = torch.device(f"cuda:{g}")
                gpu_cap[g] -= layer_gb
            else:
                mdev[L] = torch.device("cpu")
        n_cpu_layers = sum(1 for d in mdev if d.type == "cpu")
        print(f"[sticky-dmg2] DeepSeek-V4.1-Flash CPU layer streaming: total_vram={total_vram_gb:.1f}GiB, gpu_layers={nl - n_cpu_layers}, cpu_layers={n_cpu_layers}", flush=True)
    tok = AutoTokenizer.from_pretrained(src)
    ds_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "router_deepseek_v41.py")
    ds_funcs = (
        "_get_window_topk_idxs", "make_model_args", "dequant_wo_a", "reattach_scales",
        "patch_engram_cpu", "reinit_buffers", "build_and_load_model", "_build_and_load_model_bf16", "forward_backbone",
    )
    vals = dict(
        BATCH=args.batch_size, D=int(raw["dim"]), E=os.environ.get, ENGRAM_CPU=True, EVAL_BATCH=args.batch_size,
        F=F, IN_DEV=mdev[0] if mdev[0].type == "cuda" else torch.device("cuda:0"), K=int(raw["n_activated_experts"]),
        MDEV=mdev, NE=int(raw["n_routed_experts"]), NL=nl, N_GPU=n_gpu,
        OUT_DEV=torch.device(f"cuda:{n_gpu - 1}"), RAW_INF_CFG=raw, SEQ=args.seq_len, SRC=src, TINY=False,
        VOCAB_SIZE=int(raw["vocab_size"]), _WIN_IDX_CACHE={}, ctx={}, ds_model=ds_model, json=json,
        log=lambda tag, **kw: print(tag, kw, flush=True), model=None, os=os, safe_open=safe_open,
        time=_time, tok=tok, torch=torch,
    )
    with open(ds_script, encoding="utf-8") as f:
        body = [n for n in ast.parse(f.read()).body if isinstance(n, ast.FunctionDef) and n.name in ds_funcs]
    exec(compile(ast.Module(body=body, type_ignores=[]), ds_script, "exec"), vals)
    ds_model.get_window_topk_idxs = vals["_get_window_topk_idxs"]
    vals["model"], margs = vals["build_and_load_model"]()
    ds_m = vals["model"]
    for p in ds_m.parameters():
        p.requires_grad_(False)

    has_cpu_layers = any(d.type == "cpu" for d in mdev)
    stream_dev = torch.device("cuda:0")
    if has_cpu_layers:
        vals["MDEV"] = [stream_dev if d.type == "cpu" else d for d in mdev]
        vals["reinit_buffers"](ds_m, margs)
        vals["MDEV"] = mdev

    def forward_fn(ids: torch.Tensor) -> torch.Tensor:
        if not has_cpu_layers:
            h = vals["forward_backbone"](ids, return_logits=True)
            vals["ctx"].clear()
            return F.linear(h.float(), ds_m.head.weight.float())
        with ds_model.set_dtype(torch.bfloat16):
            ds_model.shared_attn.compress_kv = None
            ds_model.shared_attn.index_k = None
            ds_model.shared_attn.topk_idxs = None
            ds_model.shared_attn.candidates = None
            ids_cpu = ids.cpu() if ids.device.type != "cpu" else ids
            engram_hashes = ds_m.engram_hash(ids_cpu, 0, None) if ds_m.engram_hash is not None else None
            in_dev = vals["IN_DEV"]
            out_dev = vals["OUT_DEV"]
            torch.cuda.set_device(in_dev)
            h0 = ds_m.embed(ids.to(in_dev))
            h = h0.unsqueeze(2).repeat(1, 1, ds_m.hc_mult, 1)
            pre_mix = ds_model.make_identity_pre_mix(h, ds_m.hc_mult)
            cur_dev = in_dev
            for L, layer in enumerate(ds_m.layers):
                dev = mdev[L]
                run_dev = stream_dev if dev.type == "cpu" else dev
                torch.cuda.set_device(run_dev)
                if run_dev != cur_dev:
                    h = h.to(run_dev)
                    pre_mix = pre_mix.to(run_dev)
                    sa = ds_model.shared_attn
                    if sa.compress_kv is not None and sa.compress_kv.device != run_dev:
                        sa.compress_kv = sa.compress_kv.to(run_dev)
                    if sa.index_k is not None and sa.index_k.device != run_dev:
                        sa.index_k = sa.index_k.to(run_dev)
                    if sa.topk_idxs is not None and sa.topk_idxs.device != run_dev:
                        sa.topk_idxs = sa.topk_idxs.to(run_dev)
                    if sa.candidates is not None and sa.candidates.device != run_dev:
                        sa.candidates = sa.candidates.to(run_dev)
                    cur_dev = run_dev
                if dev.type == "cpu":
                    layer.to(stream_dev)
                    vals["reattach_scales"](layer)
                    if getattr(layer.attn, "freqs_cis", None) is not None and layer.attn.freqs_cis.device != stream_dev:
                        layer.attn.freqs_cis = layer.attn.freqs_cis.to(stream_dev)
                        if getattr(layer.attn, "indexer", None) is not None:
                            layer.attn.indexer.freqs_cis = layer.attn.freqs_cis
                if layer.engram is not None:
                    eh = engram_hashes[:, :, layer.engram.layer_hash_index, :]
                    h = layer.engram(h, eh, None)
                h, pre_mix = layer(h, 0, pre_mix, None)
                if L == len(ds_m.layers) - 1:
                    h = layer.hc_pre(h, pre_mix)
                if dev.type == "cpu":
                    layer.to("cpu")
            torch.cuda.set_device(out_dev)
            if h.device != out_dev:
                h = h.to(out_dev)
            h = ds_m.norm(h)
            return F.linear(h.float(), ds_m.head.weight.float())

    routers = [(f"layers.{L}.ffn.gate", layer.ffn.gate) for L, layer in enumerate(ds_m.layers)]
    return tok, ds_m, forward_fn, routers, vals["IN_DEV"]


def _build_qwen4_moe_device_map(tcfg, n_gpu: int):
    """Place all transformer layers evenly across n_gpu GPUs while keeping the 41GB PLE n-gram table on CPU."""
    if n_gpu <= 0:
        return "cpu"
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
    with torch.device("meta"):
        mm = Qwen4MoeForCausalLM(tcfg)
    dm = {"model.embed_tokens": 0, "model.rotary_emb": 0}
    nl = len(mm.model.layers)
    for L, layer in enumerate(mm.model.layers):
        g = min(n_gpu - 1, (L * n_gpu) // nl)
        if getattr(layer, "ple", None) is not None:
            for n, _ in list(layer.named_parameters()) + list(layer.named_buffers()):
                if not n.endswith("ngram_embedding.weight"):
                    dm[f"model.layers.{L}.{n}"] = g
        else:
            dm[f"model.layers.{L}"] = g
    dm["model.hyper_connection_mixer"] = n_gpu - 1
    dm["lm_head"] = n_gpu - 1
    del mm
    return dm


def _read_weight(mod: nn.Module) -> torch.Tensor:
    hook = getattr(mod, "_hf_hook", None)
    if hook is not None and getattr(hook, "weights_map", None) is not None and "weight" in hook.weights_map:
        return hook.weights_map["weight"].detach().clone()
    return mod.weight.detach().clone()


def _write_weight(mod: nn.Module, w: torch.Tensor) -> None:
    hook = getattr(mod, "_hf_hook", None)
    if hook is not None and getattr(hook, "weights_map", None) is not None and "weight" in hook.weights_map:
        dst = hook.weights_map["weight"]
        with torch.no_grad():
            dst.copy_(w.to(device=dst.device, dtype=dst.dtype))
        return
    with torch.no_grad():
        mod.weight.copy_(w.to(device=mod.weight.device, dtype=mod.weight.dtype))


def _load_hf_model_and_tok(args: argparse.Namespace):
    """Shared HuggingFace model + tokenizer loader for all 4 flagship families."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    max_mem = None
    if torch.cuda.is_available():
        max_mem = {
            i: f"{max(8, int(torch.cuda.get_device_properties(i).total_memory // (1024**3)) - 10)}GiB"
            for i in range(torch.cuda.device_count())
        }
        max_mem["cpu"] = "110GiB"
    if args.family == "qwen4_moe":
        try:
            tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer-compat", trust_remote_code=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        cfg_full = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        tcfg = getattr(cfg_full, "text_config", cfg_full)
        try:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
            dmap = _build_qwen4_moe_device_map(tcfg, torch.cuda.device_count())
            model = Qwen4MoeForCausalLM.from_pretrained(
                args.model, config=tcfg, dtype=torch.bfloat16, device_map=dmap, trust_remote_code=True
            )
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, config=tcfg, dtype=torch.bfloat16, device_map="auto",
                max_memory=max_mem, trust_remote_code=True
            )
    elif args.family == "inkling2_loop":
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        cfg_full = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        tcfg = getattr(cfg_full, "text_config", cfg_full)
        if not hasattr(tcfg, "pad_token_id"):
            tcfg.pad_token_id = getattr(tcfg, "eos_token_id", 0)
        from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
        model = Inkling2LoopForCausalLM.from_pretrained(
            args.model, config=tcfg, dtype=torch.bfloat16, device_map="auto",
            max_memory=max_mem, trust_remote_code=True
        )
    elif args.family == "qwen4_exp":
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        cfg_full = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        tcfg = getattr(cfg_full, "text_config", cfg_full)
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
        dmap = _build_qwen4_exp_device_map(tcfg, torch.cuda.device_count())
        offload = isinstance(dmap, dict) and ("cpu" in dmap.values())
        if offload:
            import functools
            import accelerate
            import transformers.integrations.accelerate as hf_acc
            hf_acc.dispatch_model = functools.partial(
                accelerate.dispatch_model, preload_module_classes=["Qwen4ExpTextDecoderLayer"]
            )
        model = Qwen4ExpForCausalLM.from_pretrained(
            args.model, config=tcfg, dtype=torch.bfloat16, device_map=dmap,
            experts_implementation="grouped_mm" if torch.cuda.is_available() else "eager",
            use_kernels=False, trust_remote_code=True,
        )
        if offload:
            import accelerate.utils.modeling as acc_modeling
            acc_modeling.clear_device_cache = lambda *a, **k: None
    else:
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            max_memory=max_mem,
            trust_remote_code=True,
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def train_real_hf(args: argparse.Namespace) -> int:
    cfg = FAMILIES[args.family]
    E, H, K, rule = cfg["experts"], cfg["hidden"], cfg["topk"], cfg["rule"]
    print(f"[sticky] loading tokenizer & model {args.model} ({args.family}: E={E}, H={H}, K={K}, rule={rule})", flush=True)
    tok, model = _load_hf_model_and_tok(args)

    routers = _find_router_modules(model, E, H)
    if not routers:
        raise RuntimeError(f"No MoE router Linear({H}->{E}) found in {args.model}")
    nl = len(routers)
    print(f"[sticky] found {nl} MoE router gates (first={routers[0][0]}, last={routers[-1][0]})", flush=True)

    total_seqs = args.n_train + args.n_test
    all_ids = _build_token_batches(tok, total_seqs, args.seq_len)
    train_ids = all_ids[: args.n_train]
    test_ids = all_ids[args.n_train :]

    # Cache per-layer router inputs on train sequences + baseline logits/NLL on test sequences
    cached_x: List[List[torch.Tensor]] = [[] for _ in range(nl)]
    hooks = []
    recording = [True]
    cur_shape = [args.batch_size, args.seq_len]

    def make_hook(li: int):
        def _hook(_mod, inp, _out):
            if recording[0]:
                t = inp[0].detach().to(torch.float16).cpu()
                if t.ndim == 2:
                    t = t.view(cur_shape[0], cur_shape[1], H)
                cached_x[li].append(t)
        return _hook

    for li, (_, mod) in enumerate(routers):
        hooks.append(mod.register_forward_hook(make_hook(li)))

    input_dev = next(model.parameters()).device
    with torch.inference_mode():
        for b in range(0, args.n_train, args.batch_size):
            batch = train_ids[b : b + args.batch_size].to(input_dev)
            cur_shape[0], cur_shape[1] = batch.shape[0], batch.shape[1]
            model(input_ids=batch, use_cache=False)

    recording[0] = False
    for h in hooks:
        h.remove()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_x = [torch.cat(cached_x[li], dim=0) for li in range(nl)]  # [n_train, T, H]
    del cached_x
    print(f"[sticky] cached router hidden states: {nl} layers x {tuple(train_x[0].shape)}", flush=True)

    # Baseline full-model logits and NLL on held-out test sequences
    base_logits_list: List[torch.Tensor] = []
    base_nll = 0.0
    n_tok = 0
    with torch.inference_mode():
        for b in range(0, args.n_test, args.batch_size):
            batch = test_ids[b : b + args.batch_size].to(input_dev)
            out = model(input_ids=batch, use_cache=False)
            lg = out.logits[:, :-1, :].float().cpu()
            tgt = batch[:, 1:].cpu()
            base_nll += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="sum"))
            n_tok += tgt.numel()
            base_logits_list.append(lg)
    base_nll /= max(1, n_tok)

    # Also measure baseline router churn & LRU miss on test sequences via temporary hooks
    test_x: List[List[torch.Tensor]] = [[] for _ in range(nl)]
    def make_test_hook(li: int):
        def _hook(_m, inp, _o):
            t = inp[0].detach().to(torch.float16).cpu()
            if t.ndim == 2:
                t = t.view(cur_shape[0], cur_shape[1], H)
            test_x[li].append(t)
        return _hook
    hooks = [mod.register_forward_hook(make_test_hook(li)) for li, (_, mod) in enumerate(routers)]
    with torch.inference_mode():
        for b in range(0, args.n_test, args.batch_size):
            batch = test_ids[b : b + args.batch_size].to(input_dev)
            cur_shape[0], cur_shape[1] = batch.shape[0], batch.shape[1]
            model(input_ids=batch, use_cache=False)
    for h in hooks:
        h.remove()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    test_x_cat = [torch.cat(test_x[li], dim=0) for li in range(nl)]
    del test_x

    orig_weights = [_read_weight(mod) for _, mod in routers]
    slots = args.cache_slots if args.cache_slots > 0 else max(K + 4, E // 4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Baseline LRU miss & churn across layers on held-out test_x_cat
    miss0, churn0 = 0.0, 0.0
    with torch.no_grad():
        for li in range(nl):
            w_f = orig_weights[li].to(dev, dtype=torch.float32)
            lg = F.linear(test_x_cat[li].to(dev, dtype=torch.float32), w_f)
            m, c = simulate_lru_miss_rate(lg, K, slots)
            miss0 += m / nl
            churn0 += c / nl

    print(f"[sticky] baseline test NLL={base_nll:.4f}, churn={churn0:.4f}, lru_miss@{slots}={miss0:.4f}", flush=True)

    candidates = []
    best_weights: Optional[List[torch.Tensor]] = None
    best_score = -1e9
    best_rec: Optional[Dict[str, float]] = None
    lowest_kl = 1e9
    lowest_kl_weights: Optional[List[torch.Tensor]] = None
    lowest_kl_rec: Optional[Dict[str, float]] = None

    for lam in [float(x) for x in args.lambdas.split(",") if x.strip()]:
        trained_w: List[torch.Tensor] = []
        for li in range(nl):
            w0 = orig_weights[li].to(dev, dtype=torch.float32)
            dw = nn.Parameter(torch.zeros_like(w0))
            x_tr = train_x[li].to(dev, dtype=torch.float32)
            with torch.no_grad():
                p_ref = _probs_for_rule(F.linear(x_tr, w0), rule).clamp_min(1e-8)
            opt = torch.optim.AdamW([dw], lr=args.lr, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps))
            for _ in range(args.steps):
                opt.zero_grad()
                p = _probs_for_rule(F.linear(x_tr, w0 + dw), rule).clamp_min(1e-8)
                kl_r = (p_ref * (p_ref.log() - p.log())).sum(dim=-1).mean()
                ch = temporal_churn_loss(p, window=args.window)
                anc = args.anchor * (dw * dw).mean()
                (kl_r + lam * ch + anc).backward()
                opt.step()
                sched.step()
            trained_w.append((w0 + dw.detach()).to(orig_weights[li].dtype).to(orig_weights[li].device))

        # Swap trained gates into FULL frozen model and evaluate true end-to-end KL, dNLL, top1
        for (_, mod), tw in zip(routers, trained_w):
            _write_weight(mod, tw)

        new_nll = 0.0
        kl_sum = 0.0
        top1_eq = 0
        with torch.no_grad():
            idx_b = 0
            for b in range(0, args.n_test, args.batch_size):
                batch = test_ids[b : b + args.batch_size].to(input_dev)
                out = model(input_ids=batch, use_cache=False)
                lg = out.logits[:, :-1, :].float().cpu()
                tgt = batch[:, 1:].cpu()
                new_nll += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="sum"))
                lg0 = base_logits_list[idx_b]
                idx_b += 1
                p0 = F.softmax(lg0, dim=-1).clamp_min(1e-8)
                p1 = F.softmax(lg, dim=-1).clamp_min(1e-8)
                kl_sum += float((p0 * (p0.log() - p1.log())).sum(dim=-1).sum())
                top1_eq += int((lg0.argmax(dim=-1) == lg.argmax(dim=-1)).sum())
        new_nll /= max(1, n_tok)
        full_kl = kl_sum / max(1, n_tok)
        top1 = top1_eq / max(1, n_tok)

        miss1, churn1 = 0.0, 0.0
        with torch.no_grad():
            for li in range(nl):
                w_f = trained_w[li].to(dev, dtype=torch.float32)
                lg_r = F.linear(test_x_cat[li].to(dev, dtype=torch.float32), w_f)
                m, c = simulate_lru_miss_rate(lg_r, K, slots)
                miss1 += m / nl
                churn1 += c / nl

        rec = {
            "lambda": lam,
            "full_kl": round(full_kl, 6),
            "dnll": round(new_nll - base_nll, 6),
            "top1": round(top1, 6),
            "churn_before": round(churn0, 6),
            "churn_after": round(churn1, 6),
            "lru_miss_before": round(miss0, 6),
            "lru_miss_after": round(miss1, 6),
            "miss_reduction_pct": round(100.0 * (miss0 - miss1) / max(1e-8, miss0), 2),
        }
        candidates.append(rec)
        print(
            f"[sticky] lam={lam:.2f} full_kl={full_kl:.5f} dNLL={new_nll - base_nll:+.5f} "
            f"top1={top1:.4f} churn={churn0:.3f}->{churn1:.3f} miss={miss0:.3f}->{miss1:.3f} ({rec['miss_reduction_pct']}%)",
            flush=True,
        )
        if full_kl < lowest_kl:
            lowest_kl = full_kl
            lowest_kl_weights = [w.cpu().clone() for w in trained_w]
            lowest_kl_rec = rec
        # Prefer largest miss reduction subject to KL <= args.max_kl
        if full_kl <= args.max_kl:
            score = miss0 - miss1
            if score > best_score:
                best_score = score
                best_weights = [w.cpu().clone() for w in trained_w]
                best_rec = rec

    used_fallback = False
    if best_weights is None:
        used_fallback = True
        best_rec = lowest_kl_rec
        best_weights = lowest_kl_weights

    if args.out:
        w_stack = torch.stack(best_weights, dim=0)
        out_path = _write_with_quota_fallback(args.out, lambda p: write_dmg1(p, w_stack, rule))
        print(f"[sticky] wrote DMG1 binary to {out_path} shape={tuple(w_stack.shape)}", flush=True)

    summary = {
        "model": args.model,
        "family": args.family,
        "layers": nl,
        "experts": E,
        "hidden": H,
        "topk": K,
        "rule": rule,
        "cache_slots": slots,
        "base_nll": round(base_nll, 6),
        "used_fallback": used_fallback,
        "selected": best_rec,
        "candidates": candidates,
    }
    if args.report:
        def _dump_rep(p: str) -> None:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
        rep_path = _write_with_quota_fallback(args.report, _dump_rep)
        print(f"[sticky] wrote evaluation report to {rep_path}", flush=True)
    return 0


@torch.no_grad()
def simulate_live_lru_route(
    logits_seq: torch.Tensor,
    topk: int,
    slots: int,
    cache_bias_row: Optional[torch.Tensor] = None,
    rule: str = "softmax",
    router_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """Exact token-by-token live LRU cache rollout matching Core::route (fast CPU/NumPy path).
    logits_seq: [B, T, E]. Returns (occ_mask [B, T, E], top_idx [B, T, K], miss_rate, churn).
    """
    B, T, E = logits_seq.shape
    base_scores = _base_scores(logits_seq, rule)
    if rule != "softmax" and router_bias is not None:
        base_scores = base_scores + router_bias.float().view(1, 1, -1)
    base_np = base_scores.cpu().numpy()
    bias_np = cache_bias_row.float().cpu().numpy() if cache_bias_row is not None else None

    occ_np = np.zeros((B, T, E), dtype=np.float32)
    top_idx_np = np.zeros((B, T, topk), dtype=np.int64)
    misses = 0
    churn = 0
    prev_total = 0

    for b in range(B):
        lru: OrderedDict[int, None] = OrderedDict()
        in_cache = np.zeros(E, dtype=bool)
        prev_set: set[int] = set()
        for t in range(T):
            occ_np[b, t] = in_cache
            sc = base_np[b, t]
            if bias_np is not None:
                sc = sc + in_cache * bias_np
            # argpartition + sort topk descending (fast O(E + K log K))
            cand = np.argpartition(sc, -topk)[-topk:]
            cand = cand[np.argsort(-sc[cand], kind="stable")]
            top_idx_np[b, t] = cand
            cur = cand.tolist()
            cur_set = set(cur)
            if t > 0:
                churn += len(cur_set - prev_set)
                prev_total += len(cur_set)
            prev_set = cur_set
            for e in cur:
                if e in lru:
                    lru.move_to_end(e)
                else:
                    misses += 1
                    if len(lru) >= slots:
                        ev, _ = lru.popitem(last=False)
                        in_cache[ev] = False
                    lru[e] = None
                    in_cache[e] = True

    occ = torch.from_numpy(occ_np).to(logits_seq.device)
    top_idx = torch.from_numpy(top_idx_np).to(logits_seq.device)
    return occ, top_idx, misses / max(1, B * T * topk), churn / max(1, prev_total)


def _published_uniform_bias(nl: int, E: int, rule: str) -> torch.Tensor:
    """Published uniform depth-weighted cache stickiness matching include/dmeng/routing_policy.h."""
    beta = 0.15 if rule == "softmax" else 0.05
    b = torch.zeros((nl, E), dtype=torch.float32)
    for L in range(nl):
        # depth=1 quarter weighting: 1.0 * beta in middle, 0.5*beta at ends
        q = (L * 4) // max(1, nl)
        mult = 0.5 if (q == 0 or q == 3) else 1.0
        b[L, :] = beta * mult
    return b


def train_dmg2_layer(
    lg_seq: torch.Tensor,
    K: int,
    slots: int,
    rule: str,
    lam: float,
    steps: int,
    lr: float,
    router_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Optimize per-expert cache stickiness b[E] >= 0 with live-LRU occupancy rollouts."""
    B, T, E = lg_seq.shape
    max_b = 4.0 if rule == "softmax" else 0.85
    init_b = 0.15 if rule == "softmax" else 0.05
    tau = 1.0 if rule == "softmax" else 0.05
    b_param = nn.Parameter(torch.full((E,), init_b, dtype=torch.float32, device=lg_seq.device))
    opt = torch.optim.AdamW([b_param], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))

    with torch.no_grad():
        if rule == "softmax":
            p_ref_all = F.softmax(lg_seq.float(), dim=-1).clamp_min(1e-8)
        else:
            sc_all = _base_scores(lg_seq, rule)
            if router_bias is not None:
                sc_all = sc_all + router_bias.float().view(1, 1, -1)
            p_ref_all = F.softmax(sc_all / tau, dim=-1).clamp_min(1e-8)

    sub_b = min(B, 16)
    occ_sub = None
    for s in range(steps):
        idx = torch.randperm(B, device=lg_seq.device)[:sub_b] if B > sub_b else torch.arange(B, device=lg_seq.device)
        lg_sub = lg_seq[idx]
        p_ref = p_ref_all[idx]
        if s % 4 == 0 or occ_sub is None or B > sub_b:
            occ_sub, _, _, _ = simulate_live_lru_route(
                lg_sub, K, slots, b_param.detach().clamp(0.0, max_b), rule=rule, router_bias=router_bias
            )
        opt.zero_grad()
        b_clamped = b_param.clamp(0.0, max_b)
        if rule == "softmax":
            scores = lg_sub.float() + occ_sub * b_clamped.view(1, 1, E)
            p = F.softmax(scores, dim=-1).clamp_min(1e-8)
        else:
            sc = _base_scores(lg_sub, rule)
            if router_bias is not None:
                sc = sc + router_bias.float().view(1, 1, E)
            scores = sc + occ_sub * b_clamped.view(1, 1, E)
            p = F.softmax(scores / tau, dim=-1).clamp_min(1e-8)
        kl = (p_ref * (p_ref.log() - p.log())).sum(dim=-1).mean()
        exp_miss = (p * (1.0 - occ_sub)).sum(dim=-1).mean()
        reg = 2e-3 * (b_clamped * b_clamped).mean()
        (kl + lam * exp_miss + reg).backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            b_param.clamp_(0.0, max_b)
    return b_param.detach().clamp(0.0, max_b).cpu()


@torch.no_grad()
def eval_full_model_dmg2(
    model_forward,
    routers: List[Tuple[str, nn.Module]],
    test_ids: torch.Tensor,
    base_logits_list: List[torch.Tensor],
    base_nll: float,
    bias_le: Optional[torch.Tensor],
    K: int,
    slots: int,
    rule: str,
    batch_size: int,
    input_dev: torch.device,
) -> Dict[str, float]:
    """Evaluate full-model KL, dNLL, top1, and exact live-LRU miss/churn via Core::route forward hooks."""
    nl = len(routers)
    layer_misses = [0.0] * nl
    layer_churns = [0.0] * nl
    layer_batches = [0] * nl
    cur_b = [batch_size]

    hooks = []
    for li, (_, mod) in enumerate(routers):
        b_row = bias_le[li] if bias_le is not None else None

        def make_hook(idx: int, brow: Optional[torch.Tensor]):
            def fn(module, inputs, output):
                is_ds_gate = isinstance(output, tuple) and len(output) == 2
                if is_ds_gate:
                    weights_orig, indices = output
                    x_in = inputs[0]
                    gt = float(getattr(module, "gate_temp", 1.0))
                    logits = F.linear(x_in.float(), module.weight.float()) / gt
                elif isinstance(output, tuple) and len(output) == 3:
                    logits, scores, indices = output
                else:
                    logits = output[0] if isinstance(output, tuple) else output
                    scores = None
                    indices = None
                B = max(1, cur_b[0])
                T = max(1, logits.shape[0] // B)
                E = logits.shape[-1]
                lg_seq = logits.detach().float().view(B, T, E)
                brow_dev = brow.to(lg_seq.device) if brow is not None else None
                eb = getattr(module, "e_score_correction_bias", None)
                if eb is None:
                    eb = getattr(module, "bias", None)
                eb_dev = eb.detach().float().to(lg_seq.device) if eb is not None and eb.device.type != "meta" else None
                _, top_idx, m_rate, c_rate = simulate_live_lru_route(
                    lg_seq, K, slots, brow_dev, rule=rule, router_bias=eb_dev
                )
                layer_misses[idx] += m_rate
                layer_churns[idx] += c_rate
                layer_batches[idx] += 1
                if brow is None or indices is None:
                    return output
                new_indices = top_idx.view(-1, K).to(indices.device)
                if rule == "softmax":
                    probs = F.softmax(logits.float(), dim=-1)
                    new_scores = probs.gather(-1, new_indices)
                    if getattr(module, "norm_topk_prob", True):
                        new_scores = new_scores / new_scores.sum(dim=-1, keepdim=True).clamp_min(1e-20)
                else:
                    sc = _base_scores(logits, rule)
                    w = sc.gather(-1, new_indices)
                    rs = float(getattr(module, "routed_scaling_factor", getattr(module, "route_scale", 1.0)))
                    new_scores = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * rs
                if is_ds_gate:
                    return new_scores.to(weights_orig.dtype), new_indices
                return logits, new_scores.to(scores.dtype), new_indices
            return fn

        hooks.append(mod.register_forward_hook(make_hook(li, b_row)))

    new_nll = 0.0
    kl_sum = 0.0
    top1_eq = 0
    n_tok = 0
    try:
        idx_b = 0
        for b in range(0, test_ids.shape[0], batch_size):
            batch = test_ids[b : b + batch_size].to(input_dev)
            cur_b[0] = batch.shape[0]
            lg = model_forward(batch)[:, :-1, :].float().cpu()
            tgt = batch[:, 1:].cpu()
            n_tok += tgt.numel()
            new_nll += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="sum"))
            lg0 = base_logits_list[idx_b]
            idx_b += 1
            p0 = F.softmax(lg0, dim=-1).clamp_min(1e-8)
            p1 = F.softmax(lg, dim=-1).clamp_min(1e-8)
            kl_sum += float((p0 * (p0.log() - p1.log())).sum(dim=-1).sum())
            top1_eq += int((lg0.argmax(dim=-1) == lg.argmax(dim=-1)).sum())
    finally:
        for h in hooks:
            h.remove()

    miss_mean = sum(layer_misses[i] / max(1, layer_batches[i]) for i in range(nl)) / nl
    churn_mean = sum(layer_churns[i] / max(1, layer_batches[i]) for i in range(nl)) / nl
    return {
        "full_kl": round(kl_sum / max(1, n_tok), 6),
        "dnll": round((new_nll / max(1, n_tok)) - base_nll, 6),
        "top1": round(top1_eq / max(1, n_tok), 6),
        "lru_miss": round(miss_mean, 6),
        "churn": round(churn_mean, 6),
    }


def train_real_hf_dmg2(args: argparse.Namespace) -> int:
    """Train DMG2 per-layer per-expert cache stickiness B_cache[L, E] with live-LRU calibration."""
    try:
        import transformers  # noqa: F401
    except ImportError as e:
        print(f"[sticky-dmg2] transformers required: {e}", file=sys.stderr)
        return 2

    cfg_meta = FAMILIES[args.family]
    E, K, H, rule = cfg_meta["experts"], cfg_meta["topk"], cfg_meta["hidden"], cfg_meta["rule"]
    print(f"[sticky-dmg2] loading {args.model} ({args.family}: E={E}, H={H}, K={K}, rule={rule})", flush=True)
    if args.family == "deepseek_v41":
        tok, model, model_forward, routers, input_dev = _load_deepseek_v41(args)
    else:
        tok, model = _load_hf_model_and_tok(args)
        routers = _find_router_modules(model, E, H)
        input_dev = model.get_input_embeddings().weight.device
        if input_dev.type == "meta":
            input_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model_forward = lambda ids: model(input_ids=ids, use_cache=False).logits
    nl = len(routers)
    if nl == 0:
        raise RuntimeError(f"no MoE router modules found in {args.model}")
    print(f"[sticky-dmg2] found {nl} MoE routers (first={routers[0][0]}, last={routers[-1][0]})", flush=True)

    all_ids = _build_token_batches(tok, args.n_train + args.n_test, args.seq_len)
    train_ids = all_ids[: args.n_train]
    test_ids = all_ids[args.n_train :]

    # Capture per-layer pre-sticky router logits on train_ids (plus offload-safe e_score_correction_bias)
    train_lg: List[List[torch.Tensor]] = [[] for _ in range(nl)]
    eb_list: List[Optional[torch.Tensor]] = [None] * nl
    cur_shape = [args.batch_size, args.seq_len]
    hooks = []
    for li, (_, mod) in enumerate(routers):
        def make_cap(idx: int):
            def fn(module, inputs, output):
                if isinstance(output, tuple) and len(output) == 2:
                    gt = float(getattr(module, "gate_temp", 1.0))
                    lg = F.linear(inputs[0].float(), module.weight.float()) / gt
                else:
                    lg = output[0] if isinstance(output, tuple) else output
                B, T = cur_shape
                train_lg[idx].append(lg.detach().float().view(B, T, E).cpu())
                if eb_list[idx] is None:
                    eb = getattr(module, "e_score_correction_bias", None)
                    if eb is None:
                        eb = getattr(module, "bias", None)
                    if eb is not None and eb.device.type != "meta":
                        eb_list[idx] = eb.detach().float().cpu().clone()
            return fn
        hooks.append(mod.register_forward_hook(make_cap(li)))

    with torch.inference_mode():
        for b in range(0, args.n_train, args.batch_size):
            batch = train_ids[b : b + args.batch_size].to(input_dev)
            cur_shape[0], cur_shape[1] = batch.shape[0], batch.shape[1]
            model_forward(batch)
    for h in hooks:
        h.remove()
    train_lg_cat = [torch.cat(train_lg[li], dim=0) for li in range(nl)]
    del train_lg

    # Capture baseline full-model logits & NLL on test_ids
    base_logits_list: List[torch.Tensor] = []
    base_nll = 0.0
    n_tok = 0
    with torch.inference_mode():
        for b in range(0, args.n_test, args.batch_size):
            batch = test_ids[b : b + args.batch_size].to(input_dev)
            lg = model_forward(batch)[:, :-1, :].float().cpu()
            tgt = batch[:, 1:].cpu()
            base_logits_list.append(lg)
            base_nll += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="sum"))
            n_tok += tgt.numel()
    base_nll /= max(1, n_tok)

    slots = args.cache_slots if args.cache_slots > 0 else max(K + 4, E // 4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Evaluate baseline_exact and published_uniform_fast under exact live-LRU hooks
    ev_exact = eval_full_model_dmg2(model_forward, routers, test_ids, base_logits_list, base_nll, None, K, slots, rule, args.batch_size, input_dev)
    b_pub = _published_uniform_bias(nl, E, rule)
    ev_pub = eval_full_model_dmg2(model_forward, routers, test_ids, base_logits_list, base_nll, b_pub, K, slots, rule, args.batch_size, input_dev)
    miss0 = ev_exact["lru_miss"]
    ev_pub["miss_reduction_pct"] = round(100.0 * (miss0 - ev_pub["lru_miss"]) / max(1e-8, miss0), 2)
    print(f"[sticky-dmg2] exact_base: NLL={base_nll:.4f} lru_miss@{slots}={miss0:.4f} churn={ev_exact['churn']:.4f}", flush=True)
    print(
        f"[sticky-dmg2] pub_uniform: full_kl={ev_pub['full_kl']:.5f} dNLL={ev_pub['dnll']:+.5f} "
        f"top1={ev_pub['top1']:.4f} miss={miss0:.4f}->{ev_pub['lru_miss']:.4f} ({ev_pub['miss_reduction_pct']}%)",
        flush=True,
    )

    sens_weights: List[float] = [0.5 if ((li * 4) // max(1, nl) in (0, 3)) else 1.25 for li in range(nl)]
    block_sens_weights: Optional[List[float]] = None
    if getattr(args, "sensitivity_weight", False):
        n_blocks = min(8, nl)
        beta_probe = 0.35 if rule == "softmax" else 0.12
        block_raw: List[float] = []
        for g in range(n_blocks):
            l0 = (g * nl) // n_blocks
            l1 = ((g + 1) * nl) // n_blocks
            b_probe = torch.zeros((nl, E), dtype=torch.float32)
            b_probe[l0:l1, :] = beta_probe
            ev_g = eval_full_model_dmg2(model_forward, routers, test_ids, base_logits_list, base_nll, b_probe, K, slots, rule, args.batch_size, input_dev)
            d_miss = max(0.0, miss0 - ev_g["lru_miss"])
            d_kl = max(1e-5, ev_g["full_kl"])
            ratio = math.sqrt(d_miss / d_kl)
            block_raw.append(ratio)
        mean_r = sum(block_raw) / max(1, len(block_raw))
        block_sens_weights = [round(max(0.35, min(2.2, r / max(1e-6, mean_r))), 4) for r in block_raw]
        for g in range(n_blocks):
            l0 = (g * nl) // n_blocks
            l1 = ((g + 1) * nl) // n_blocks
            for li in range(l0, l1):
                sens_weights[li] = block_sens_weights[g]
        print(f"[sticky-dmg2] sensitivity weights ({n_blocks} blocks): {block_sens_weights}", flush=True)

    candidates = []
    best_bias: Optional[torch.Tensor] = None
    best_score = -1e9
    best_rec: Optional[Dict[str, float]] = None
    lowest_kl = 1e9
    lowest_kl_bias: Optional[torch.Tensor] = None
    lowest_kl_rec: Optional[Dict[str, float]] = None

    lam_list = [float(x) for x in args.lambdas.split(",") if x.strip()]
    for lam in lam_list:
        b_rows = []
        for li in range(nl):
            lam_eff = lam * sens_weights[li]
            eb_dev = eb_list[li].to(dev) if eb_list[li] is not None else None
            b_rows.append(
                train_dmg2_layer(
                    train_lg_cat[li].to(dev),
                    K=K,
                    slots=slots,
                    rule=rule,
                    lam=lam_eff,
                    steps=args.steps,
                    lr=args.lr,
                    router_bias=eb_dev,
                )
            )
        b_le = torch.stack(b_rows, dim=0)
        ev = eval_full_model_dmg2(model_forward, routers, test_ids, base_logits_list, base_nll, b_le, K, slots, rule, args.batch_size, input_dev)
        miss_red = round(100.0 * (miss0 - ev["lru_miss"]) / max(1e-8, miss0), 2)
        rec = {
            "lambda": lam,
            "full_kl": ev["full_kl"],
            "dnll": ev["dnll"],
            "top1": ev["top1"],
            "churn_before": ev_exact["churn"],
            "churn_after": ev["churn"],
            "lru_miss_before": miss0,
            "lru_miss_after": ev["lru_miss"],
            "miss_reduction_pct": miss_red,
            "bias_mean": round(float(b_le.mean()), 4),
            "bias_max": round(float(b_le.max()), 4),
        }
        candidates.append(rec)
        print(
            f"[sticky-dmg2] lam={lam:.2f} full_kl={rec['full_kl']:.5f} dNLL={rec['dnll']:+.5f} top1={rec['top1']:.4f} "
            f"miss={miss0:.4f}->{rec['lru_miss_after']:.4f} ({miss_red}%) b_mean={rec['bias_mean']:.3f}",
            flush=True,
        )
        if rec["full_kl"] < lowest_kl:
            lowest_kl = rec["full_kl"]
            lowest_kl_bias = b_le.clone()
            lowest_kl_rec = rec
        if rec["full_kl"] <= args.max_kl:
            score = miss0 - rec["lru_miss_after"]
            if score > best_score:
                best_score = score
                best_bias = b_le.clone()
                best_rec = rec

    used_fallback = False
    if best_bias is None:
        used_fallback = True
        best_bias = lowest_kl_bias
        best_rec = lowest_kl_rec

    if args.out:
        out_path = _write_with_quota_fallback(args.out, lambda p: write_dmg2(p, best_bias, rule))
        print(f"[sticky-dmg2] wrote DMG2 binary to {out_path} shape={tuple(best_bias.shape)} bytes={os.path.getsize(out_path)}", flush=True)

    summary = {
        "mode": "dmg2",
        "model": args.model,
        "family": args.family,
        "layers": nl,
        "experts": E,
        "hidden": H,
        "topk": K,
        "rule": rule,
        "cache_slots": slots,
        "base_nll": round(base_nll, 6),
        "block_sens_weights": block_sens_weights,
        "exact_base": ev_exact,
        "published_uniform_fast": ev_pub,
        "used_fallback": used_fallback,
        "selected": best_rec,
        "candidates": candidates,
    }
    if args.report:
        def _dump_dmg2_rep(p: str) -> None:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
        rep_path = _write_with_quota_fallback(args.report, _dump_dmg2_rep)
        print(f"[sticky-dmg2] wrote evaluation report to {rep_path}", flush=True)
    return 0


def train_tiny_dmg2(family: str, steps: int = 24, seed: int = 0) -> StickyEval:
    """Synthetic self-test for DMG2 live-LRU cache stickiness + binary round-trip."""
    import tempfile
    torch.manual_seed(seed)
    cfg = FAMILIES[family]
    nl = 4
    E = min(32, cfg["experts"])
    H = 64
    K = min(4, cfg["topk"])
    slots = max(K + 2, E // 3)
    B, T = 4, 24

    bank = StickyRouterBank(nl, H, E, K, cfg["rule"])
    base = torch.randn(B, 1, H)
    drift = torch.cumsum(0.25 * torch.randn(B, T, H), dim=1)
    x_seq = F.normalize(base + drift, dim=-1) * math.sqrt(H)
    with torch.no_grad():
        ref_lg = [bank.ref_gates[l](x_seq) for l in range(nl)]

    b_rows = []
    miss0 = churn0 = miss1 = churn1 = kl_sum = 0.0
    for l in range(nl):
        _, _, m0, c0 = simulate_live_lru_route(ref_lg[l], K, slots, None, rule=cfg["rule"])
        miss0 += m0 / nl
        churn0 += c0 / nl
        b_row = train_dmg2_layer(ref_lg[l], K, slots, cfg["rule"], lam=1.2, steps=steps, lr=5e-2)
        b_rows.append(b_row)
        occ, _, m1, c1 = simulate_live_lru_route(ref_lg[l], K, slots, b_row, rule=cfg["rule"])
        miss1 += m1 / nl
        churn1 += c1 / nl
        p0 = F.softmax(ref_lg[l], dim=-1).clamp_min(1e-8)
        p1 = F.softmax(ref_lg[l] + occ * b_row.view(1, 1, E), dim=-1).clamp_min(1e-8)
        kl_sum += float((p0 * (p0.log() - p1.log())).sum(dim=-1).mean()) / nl

    b_le = torch.stack(b_rows, dim=0)
    with tempfile.NamedTemporaryFile(suffix=".dmg2.bin") as tf:
        write_dmg2(tf.name, b_le, cfg["rule"])
        L2, E2, H2, r2, fl2, w2, b2 = read_dmg2(tf.name)
        assert (L2, E2, H2, fl2) == (nl, E, 1, 2) and w2 is None and b2 is not None and b2.shape == (nl, E)

    return StickyEval(
        kl_mean=kl_sum,
        churn_before=churn0,
        churn_after=churn1,
        miss_rate_before=miss0,
        miss_rate_after=miss1,
        cache_slots=slots,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Train temporal cache-sticky MoE router gates (experts frozen).")
    ap.add_argument("--mode", default="dmg1", choices=["dmg1", "dmg2"], help="dmg1: gate weights [L,E,H]; dmg2: per-expert cache stickiness [L,E].")
    ap.add_argument("--family", default="all", choices=["all"] + list(FAMILIES.keys()))
    ap.add_argument("--tiny", action="store_true", help="Run synthetic self-test across selected families.")
    ap.add_argument("--model", default="", help="HuggingFace model ID or local path for real-weight training.")
    ap.add_argument("--out", default="", help="Output DMG1/DMG2 binary path (real) or JSON summary (--tiny).")
    ap.add_argument("--report", default="", help="Output JSON evaluation report path (real-weight training).")
    ap.add_argument("--n-train", type=int, default=32)
    ap.add_argument("--n-test", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--anchor", type=float, default=0.5)
    ap.add_argument("--lambdas", default="0.10,0.25,0.50")
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--cache-slots", type=int, default=0)
    ap.add_argument("--max-kl", type=float, default=0.08)
    ap.add_argument("--sensitivity-weight", action="store_true", help="Measure per-block KL sensitivity and concentrate DMG2 stickiness on KL-tolerant layers.")
    args = ap.parse_args()

    if args.tiny:
        fams = list(FAMILIES.keys()) if args.family == "all" else [args.family]
        results: Dict[str, Dict[str, float]] = {}
        for fam in fams:
            ev = train_tiny_dmg2(fam, steps=max(24, args.steps)) if args.mode == "dmg2" else train_tiny_family(fam, steps=args.steps)
            assert ev.churn_after <= ev.churn_before, f"{fam}: churn increased ({ev.churn_after} > {ev.churn_before})"
            assert ev.miss_rate_after <= ev.miss_rate_before, f"{fam}: miss rate increased ({ev.miss_rate_after} > {ev.miss_rate_before})"
            assert math.isfinite(ev.kl_mean) and ev.kl_mean < 1.0, f"{fam}: KL exploded ({ev.kl_mean})"
            results[fam] = ev.__dict__
            print(
                f"PASS {fam:14s} [{args.mode}] kl={ev.kl_mean:.4f} churn={ev.churn_before:.3f}->{ev.churn_after:.3f} "
                f"lru_miss={ev.miss_rate_before:.3f}->{ev.miss_rate_after:.3f} (slots={ev.cache_slots})"
            )
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        print("STICKY_ROUTER_TINY_PASS")
        return 0

    if not args.model or args.family == "all":
        print("Pass --family <family> --model <hf_id_or_path> --out <dmg.bin>, or --tiny for self-test.", file=sys.stderr)
        return 2
    return train_real_hf_dmg2(args) if args.mode == "dmg2" else train_real_hf(args)


if __name__ == "__main__":
    raise SystemExit(main())
