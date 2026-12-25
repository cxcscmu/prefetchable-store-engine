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
import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DMG1_MAGIC = b"DMG1"

FAMILIES = {
    "qwen4_moe": dict(layers=40, experts=256, topk=8, hidden=2048, rule="softmax"),
    "inkling2_loop": dict(layers=24, experts=128, topk=8, hidden=2304, rule="sigmoid"),
    "qwen4_exp": dict(layers=48, experts=512, topk=10, hidden=2560, rule="softmax"),
    "deepseek_v41": dict(layers=40, experts=384, topk=6, hidden=5120, rule="sigmoid"),
}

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
        if self.rule == "sigmoid":
            p = torch.sigmoid(logits)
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
    if rule == "sigmoid":
        p = torch.sigmoid(logits)
        return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return F.softmax(logits, dim=-1)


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


def train_real_hf(args: argparse.Namespace) -> int:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = FAMILIES[args.family]
    E, H, K, rule = cfg["experts"], cfg["hidden"], cfg["topk"], cfg["rule"]
    print(f"[sticky] loading tokenizer & model {args.model} ({args.family}: E={E}, H={H}, K={K}, rule={rule})", flush=True)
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
        write_dmg1(args.out, w_stack, rule)
        print(f"[sticky] wrote DMG1 binary to {args.out} shape={tuple(w_stack.shape)}", flush=True)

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
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[sticky] wrote evaluation report to {args.report}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Train temporal cache-sticky MoE router gates (experts frozen).")
    ap.add_argument("--family", default="all", choices=["all"] + list(FAMILIES.keys()))
    ap.add_argument("--tiny", action="store_true", help="Run synthetic self-test across selected families.")
    ap.add_argument("--model", default="", help="HuggingFace model ID or local path for real-weight training.")
    ap.add_argument("--out", default="", help="Output DMG1 binary path (real) or JSON summary (--tiny).")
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
    args = ap.parse_args()

    if args.tiny:
        fams = list(FAMILIES.keys()) if args.family == "all" else [args.family]
        results: Dict[str, Dict[str, float]] = {}
        for fam in fams:
            ev = train_tiny_family(fam, steps=args.steps)
            assert ev.churn_after < ev.churn_before, f"{fam}: churn did not decrease ({ev.churn_after} >= {ev.churn_before})"
            assert ev.miss_rate_after <= ev.miss_rate_before, f"{fam}: miss rate increased"
            assert math.isfinite(ev.kl_mean) and ev.kl_mean < 1.0, f"{fam}: KL exploded ({ev.kl_mean})"
            results[fam] = ev.__dict__
            print(
                f"PASS {fam:14s} kl={ev.kl_mean:.4f} churn={ev.churn_before:.3f}->{ev.churn_after:.3f} "
                f"lru_miss={ev.miss_rate_before:.3f}->{ev.miss_rate_after:.3f} (slots={ev.cache_slots})"
            )
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        print("STICKY_ROUTER_TINY_PASS")
        return 0

    if not args.model or args.family == "all":
        print("Pass --family <family> --model <hf_id_or_path> --out <dmg1.bin>, or --tiny for self-test.", file=sys.stderr)
        return 2
    return train_real_hf(args)


if __name__ == "__main__":
    raise SystemExit(main())
