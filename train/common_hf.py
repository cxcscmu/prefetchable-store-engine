#!/usr/bin/env python3
"""Shared HuggingFace/DeepSeek-V4.1 loaders, corpus builders, and DMG2 I/O for train/*.py.

Centralizes:
  - Family metadata (qwen4_moe, inkling2_loop, qwen4_exp, deepseek_v41) and routing score rules.
  - Device maps for qwen4_moe and qwen4_exp (CPU PLE table + CPU layer offload with
    preload_module_classes=["Qwen4ExpTextDecoderLayer"] and clear_device_cache no-op).
  - Shared HuggingFace model + tokenizer loader (load_hf_model_and_tok).
  - DeepSeek-V4.1-Flash Ampere/CPU kernel fallbacks and full + pipeline-stage loaders
    (load_deepseek_v41, load_deepseek_v41_stage), including stream_dev buffer reinit,
    freqs_cis device sync, and hc_pre before layer.to("cpu").
  - FineWeb-Edu stream loader and 5-domain corpus packer (wiki, web, chat, code, agent).
  - DMG2-only sticky cache-bias binary I/O (write_dmg2 / read_dmg2), live-LRU rollout
    simulator, quota-safe file writer, and offload-safe weight read/write helpers.
"""
from __future__ import annotations

import ast
import concurrent.futures
import functools
import gc
import gzip
import itertools
import json
import os
import random
import re
import struct
import sys
import tempfile
import threading
import time
import types
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DMG2_MAGIC = b"DMG2"

FAMILIES: Dict[str, Dict[str, Any]] = {
    "qwen4_moe": dict(
        layers=40,
        steps=40,
        experts=256,
        topk=8,
        hidden=2048,
        rule="softmax",
        record_bytes=1769472,
        prefix="q4m",
        default_repo="Qwen/Qwen4-35B-A3B",
    ),
    "inkling2_loop": dict(
        layers=24,
        steps=48,
        experts=128,
        topk=8,
        hidden=2304,
        rule="sigmoid",
        record_bytes=4489216,
        prefix="ink",
        default_repo="thinkingmachines/Inkling-2-Mini",
    ),
    "qwen4_exp": dict(
        layers=48,
        steps=48,
        experts=512,
        topk=10,
        hidden=2560,
        rule="softmax",
        record_bytes=2768896,
        prefix="q4e",
        default_repo="Qwen/Qwen3.8-Flash-Next",
    ),
    "deepseek_v41": dict(
        layers=40,
        steps=40,
        experts=384,
        topk=6,
        hidden=5120,
        rule="sqrtsoftplus",
        record_bytes=18808832,
        prefix="dsv41",
        default_repo="deepseek-ai/DeepSeek-V4.1-Flash",
    ),
}

DEFAULT_CODE_SHARDS = [73, 77, 81, 91, 93, 50, 57, 0, 9, 87, 86, 34, 18, 20, 38, 28, 65, 85, 89]
DEFAULT_AGENT_MIX = {"hermes": 0.4, "openhands": 0.3, "swesmith": 0.3}
DEFAULT_EFFORT_MIX = [("high", 0.75), ("off", 0.25)]

# Built-in multi-domain fallback snippets when streaming datasets are unavailable.
DOMAIN_SNIPPETS: List[str] = [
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
        "on random 16 KB page reads. By optimizing per-expert cache stickiness biases "
        "against live LRU rollouts, consecutive tokens in the same semantic context reuse "
        "resident experts without altering any expert weights or attention KV."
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
        "To optimize memory bandwidth on unified memory architectures, overlap early-router "
        "prefetch reads with dense attention compute and keep hot experts pinned in DRAM."
    ),
]


# ---------------------------------------------------------------- routing & weight helpers
def base_scores(logits: torch.Tensor, rule: str) -> torch.Tensor:
    """Exact pre-bias routing score per engine family (softmax logits, sigmoid, or sqrt(softplus))."""
    x = logits.float()
    if rule == "sigmoid":
        return torch.sigmoid(x)
    if rule == "sqrtsoftplus":
        return torch.sqrt(F.softplus(x))
    return x


def probs_for_rule(logits: torch.Tensor, rule: str) -> torch.Tensor:
    """Normalized routing probability distribution for a family's gate rule."""
    if rule in ("sigmoid", "sqrtsoftplus"):
        p = base_scores(logits, rule)
        return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return F.softmax(logits.float(), dim=-1)


def read_weight(mod: nn.Module, name: str = "weight") -> torch.Tensor:
    """Read a module weight safely even when accelerate CPU offload keeps it in _hf_hook.weights_map."""
    hook = getattr(mod, "_hf_hook", None)
    if hook is not None and getattr(hook, "weights_map", None) is not None and name in hook.weights_map:
        return hook.weights_map[name].detach().clone()
    return getattr(mod, name).detach().clone()


def write_weight(mod: nn.Module, w: torch.Tensor, name: str = "weight") -> None:
    """Write a module weight safely even when accelerate CPU offload keeps it in _hf_hook.weights_map."""
    hook = getattr(mod, "_hf_hook", None)
    if hook is not None and getattr(hook, "weights_map", None) is not None and name in hook.weights_map:
        dst = hook.weights_map[name]
        with torch.no_grad():
            dst.copy_(w.to(device=dst.device, dtype=dst.dtype))
        return
    dst = getattr(mod, name)
    with torch.no_grad():
        dst.copy_(w.to(device=dst.device, dtype=dst.dtype))


def find_router_modules(model: nn.Module, n_experts: int, hidden: int) -> List[Tuple[str, nn.Module]]:
    """Find MoE router modules with weight shape (n_experts, hidden) in transformer layer order."""
    found: List[Tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if w is not None and isinstance(w, torch.Tensor) and w.ndim == 2 and tuple(w.shape) == (n_experts, hidden):
            if any(tok in name.lower() for tok in ("gate", "router")):
                found.append((name, mod))
    return found


def write_with_quota_fallback(path: str, write_fn: Callable[[str], None]) -> str:
    """Write via write_fn(target), falling back to <tempdir>/<basename> if EDQUOT/ENOSPC occurs."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        write_fn(path)
        return path
    except OSError as exc:
        fb = os.path.join(tempfile.gettempdir(), os.path.basename(path))
        os.makedirs(os.path.dirname(os.path.abspath(fb)), exist_ok=True)
        write_fn(fb)
        print(f"[common_hf] quota fallback ({exc.strerror or exc}) -> {fb}", flush=True)
        return fb


# ---------------------------------------------------------------- DMG2 binary sidecar I/O (cache_bias only)
def write_dmg2(path: str, cache_bias_le: torch.Tensor, rule: str) -> None:
    """Write DMG2 binary: magic(4) + ver=2(u32) + L + E + H=1 + rule_id + flags=2 + fp16 B_cache[L, E].

    Matches src/core/sticky_gates.cpp: rule_id=0 for softmax, 1 for sigmoid/sqrtsoftplus; flags=2 (cache_bias only).
    """
    assert cache_bias_le.ndim == 2, f"expected [L, E], got {tuple(cache_bias_le.shape)}"
    L, E = int(cache_bias_le.shape[0]), int(cache_bias_le.shape[1])
    H = 1
    rule_id = 1 if rule in ("sigmoid", "sqrtsoftplus") else 0
    flags = 2
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = cache_bias_le.detach().to(torch.float16).contiguous().cpu()
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(DMG2_MAGIC)
        f.write(struct.pack("<IIIIII", 2, L, E, H, rule_id, flags))
        f.write(arr.numpy().tobytes())
    os.replace(tmp, path)


def read_dmg2(path: str) -> Tuple[int, int, int, int, int, torch.Tensor]:
    """Read DMG2 binary back into (L, E, H, rule_id, flags, fp16 B_cache[L, E])."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != DMG2_MAGIC:
            raise ValueError(f"bad DMG2 magic: {magic!r}")
        ver, L, E, H, rule_id, flags = struct.unpack("<IIIIII", f.read(24))
        if ver != 2:
            raise ValueError(f"unsupported DMG2 version: {ver}")
        if (flags & 1) != 0 or (flags & 2) == 0:
            raise ValueError(f"unsupported DMG2 flags={flags} (expected cache_bias-only flags=2)")
        raw_b = f.read(L * E * 2)
        if len(raw_b) != L * E * 2:
            raise ValueError(f"truncated DMG2 payload: got {len(raw_b)} bytes, expected {L * E * 2}")
    b_t = torch.frombuffer(bytearray(raw_b), dtype=torch.float16).view(L, E).clone()
    return L, E, H, rule_id, flags, b_t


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

    logits_seq: [B, T, E].
    Returns (occ_mask [B, T, E], top_idx [B, T, K], miss_rate, churn).
    """
    B, T, E = logits_seq.shape
    sc_base = base_scores(logits_seq, rule)
    if rule != "softmax" and router_bias is not None:
        sc_base = sc_base + router_bias.float().view(1, 1, -1)
    base_np = sc_base.cpu().numpy()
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


# ---------------------------------------------------------------- HF device maps & loaders
def build_qwen4_moe_device_map(tcfg: Any, n_gpu: int, gpu_offset: int = 0):
    """Place Qwen4Moe layers evenly across n_gpu GPUs starting at gpu_offset while keeping the 41 GB PLE n-gram table on CPU."""
    if n_gpu <= 0:
        return "cpu"
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    with torch.device("meta"):
        mm = Qwen4MoeForCausalLM(tcfg)
    dm: Dict[str, Any] = {"model.embed_tokens": gpu_offset, "model.rotary_emb": gpu_offset}
    nl = len(mm.model.layers)
    for L, layer in enumerate(mm.model.layers):
        g = gpu_offset + min(n_gpu - 1, (L * n_gpu) // nl)
        if getattr(layer, "ple", None) is not None:
            for n, _ in itertools.chain(layer.named_parameters(), layer.named_buffers()):
                if not n.endswith("ngram_embedding.weight"):
                    dm[f"model.layers.{L}.{n}"] = g
        else:
            dm[f"model.layers.{L}"] = g
    dm["model.hyper_connection_mixer"] = gpu_offset + n_gpu - 1
    dm["lm_head"] = gpu_offset + n_gpu - 1
    del mm
    return dm


def build_qwen4_exp_device_map(tcfg: Any, n_gpu: int, offload: Optional[bool] = None):
    """Place Qwen4Exp layers across n_gpu GPUs (with CPU offload if needed), keeping the 102 GB PLE table on CPU."""
    if n_gpu <= 0:
        return "cpu"
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    with torch.device("meta"):
        mm = Qwen4ExpForCausalLM(tcfg)
    dm: Dict[str, Any] = {"model.embed_tokens": 0, "model.rotary_emb": 0}
    cap = [torch.cuda.get_device_properties(i).total_memory - (3 << 30) for i in range(n_gpu)]
    cap[0] -= 8 << 30
    cap[-1] -= 8 << 30
    nbytes = lambda mod: sum(  # noqa: E731
        t.numel() * (2 if t.is_floating_point() else t.element_size())
        for n, t in itertools.chain(mod.named_parameters(), mod.named_buffers())
        if not n.endswith("ngram_embedding.weight")
    )
    sizes = [nbytes(layer) for layer in mm.model.layers]
    use_offload = (sum(sizes) > sum(cap)) or (os.environ.get("OFFLOAD", "0") == "1") if offload is None else offload
    if use_offload:
        ple_bytes = sum(s for s, layer in zip(sizes, mm.model.layers) if getattr(layer, "ple", None) is not None)
        cap[0] = max(0, cap[0] - int(1.25 * max(sizes)) - (1 << 30) - ple_bytes)
    share = [sum(sizes) * c / max(1, sum(cap)) for c in cap]
    g, used = 0, 0
    for L, layer in enumerate(mm.model.layers):
        if use_offload and getattr(layer, "ple", None) is not None:
            dev: Any = 0
        else:
            while g < n_gpu - 1 and (used + sizes[L] > cap[g] or used + sizes[L] / 2 > share[g]):
                g, used = g + 1, 0
            if use_offload and used + sizes[L] > cap[g]:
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


def materialize_cpu_ngram_tables(model: nn.Module) -> float:
    """Clone CPU-resident PLE ngram_embedding tables out of safetensors mmap into anonymous RAM."""
    mat_gb = 0.0
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if layers is None:
        return 0.0
    for layer in layers:
        ple = getattr(layer, "ple", None)
        if ple is not None:
            emb = getattr(getattr(ple, "ple_embedding", None), "ngram_embedding", None)
            w = getattr(emb, "weight", None)
            if w is not None and w.device.type == "cpu":
                w.data = w.data.clone()
                mat_gb += w.numel() * w.element_size() / (1024**3)
    return mat_gb


def load_hf_model_and_tok(
    family: str,
    model_path: str,
    *,
    use_kernels: bool = False,
    offload: Optional[bool] = None,
    materialize_ngram: bool = True,
    trust_remote_code: bool = True,
    tok_subfolder: Optional[str] = None,
    experts_implementation: Optional[str] = None,
    device_map_override: Optional[Any] = None,
    n_gpu_override: Optional[int] = None,
    gpu_offset: int = 0,
) -> Tuple[Any, nn.Module]:
    """Shared HuggingFace model + tokenizer loader for qwen4_moe, inkling2_loop, and qwen4_exp."""
    if not use_kernels:
        sys.modules.setdefault("fla", None)
        if family == "qwen4_moe":
            sys.modules.setdefault("kernels", None)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    scoped_gpus = n_gpu_override if (n_gpu_override is not None and n_gpu_override > 0) else n_gpu
    max_mem = None
    if n_gpu > 0:
        if n_gpu_override is not None and n_gpu_override > 0:
            max_mem = {
                i: (
                    f"{max(8, int(torch.cuda.get_device_properties(i).total_memory // (1024**3)) - 10)}GiB"
                    if gpu_offset <= i < gpu_offset + n_gpu_override
                    else "0GiB"
                )
                for i in range(n_gpu)
            }
        else:
            max_mem = {
                i: f"{max(8, int(torch.cuda.get_device_properties(i).total_memory // (1024**3)) - 10)}GiB"
                for i in range(n_gpu)
            }
        max_mem["cpu"] = "110GiB"

    exp_impl = experts_implementation or ("grouped_mm" if n_gpu > 0 else "eager")

    if family == "qwen4_moe":
        sub = "tokenizer-compat" if tok_subfolder is None else tok_subfolder
        try:
            tok = (
                AutoTokenizer.from_pretrained(model_path, subfolder=sub, trust_remote_code=trust_remote_code)
                if sub
                else AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
            )
        except Exception:
            tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        cfg_full = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        tcfg = getattr(cfg_full, "text_config", cfg_full)
        try:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

            dmap = (
                device_map_override
                if device_map_override is not None
                else build_qwen4_moe_device_map(tcfg, scoped_gpus, gpu_offset=gpu_offset)
            )
            kw: Dict[str, Any] = dict(
                config=tcfg,
                dtype=torch.bfloat16,
                device_map=dmap,
                experts_implementation=exp_impl,
                trust_remote_code=trust_remote_code,
            )
            if not use_kernels:
                kw["use_kernels"] = False
            try:
                model = Qwen4MoeForCausalLM.from_pretrained(model_path, **kw)
            except TypeError:
                kw.pop("use_kernels", None)
                kw.pop("experts_implementation", None)
                model = Qwen4MoeForCausalLM.from_pretrained(model_path, **kw)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                config=tcfg,
                dtype=torch.bfloat16,
                device_map=device_map_override if device_map_override is not None else ("auto" if n_gpu > 0 else "cpu"),
                max_memory=None if device_map_override is not None else max_mem,
                trust_remote_code=trust_remote_code,
            )
    elif family == "inkling2_loop":
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        cfg_full = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        tcfg = getattr(cfg_full, "text_config", cfg_full)
        if not hasattr(tcfg, "pad_token_id"):
            tcfg.pad_token_id = getattr(tcfg, "eos_token_id", 0)
        from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

        if device_map_override is not None:
            ink_dmap, ink_mem = device_map_override, None
        elif n_gpu_override is not None and n_gpu_override == 1 and n_gpu > 0:
            ink_dmap, ink_mem = {"": gpu_offset}, None
        else:
            ink_dmap, ink_mem = ("auto" if n_gpu > 0 else "cpu"), max_mem
        kw = dict(
            config=tcfg,
            dtype=torch.bfloat16,
            device_map=ink_dmap,
            max_memory=ink_mem,
            trust_remote_code=trust_remote_code,
        )
        if not use_kernels:
            kw["use_kernels"] = False
        try:
            model = Inkling2LoopForCausalLM.from_pretrained(model_path, **kw)
        except TypeError:
            kw.pop("use_kernels", None)
            model = Inkling2LoopForCausalLM.from_pretrained(model_path, **kw)
    elif family == "qwen4_exp":
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        cfg_full = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        tcfg = getattr(cfg_full, "text_config", cfg_full)
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

        dmap = build_qwen4_exp_device_map(tcfg, n_gpu, offload=offload)
        is_offload = isinstance(dmap, dict) and ("cpu" in dmap.values())
        orig_dispatch = None
        if is_offload:
            import accelerate
            import transformers.integrations.accelerate as hf_acc

            orig_dispatch = hf_acc.dispatch_model
            hf_acc.dispatch_model = functools.partial(
                accelerate.dispatch_model,
                preload_module_classes=["Qwen4ExpTextDecoderLayer"],
            )
        try:
            kw = dict(
                config=tcfg,
                dtype=torch.bfloat16,
                device_map=dmap,
                experts_implementation=exp_impl,
                trust_remote_code=trust_remote_code,
            )
            if not use_kernels:
                kw["use_kernels"] = False
            try:
                model = Qwen4ExpForCausalLM.from_pretrained(model_path, **kw)
            except TypeError:
                kw.pop("use_kernels", None)
                model = Qwen4ExpForCausalLM.from_pretrained(model_path, **kw)
        finally:
            if orig_dispatch is not None:
                import transformers.integrations.accelerate as hf_acc

                hf_acc.dispatch_model = orig_dispatch
        if is_offload:
            import accelerate.utils.modeling as acc_modeling

            acc_modeling.clear_device_cache = lambda *a, **k: None
    else:
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="auto" if n_gpu > 0 else "cpu",
            max_memory=max_mem,
            trust_remote_code=trust_remote_code,
        )

    if materialize_ngram:
        materialize_cpu_ngram_tables(model)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


# ---------------------------------------------------------------- DeepSeek-V4.1-Flash kernels & loaders
def install_ampere_gpu_kernel() -> None:
    """Exact GPU PyTorch fallback for DeepSeek-V4.1-Flash inference/kernel.py on SM < 8.9 (e.g. A6000/A100)."""
    mod = types.ModuleType("kernel")
    fp4_pos = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    fp4_lut_vals = fp4_pos + [-v for v in fp4_pos]
    lut_cache: Dict[str, torch.Tensor] = {}

    def _get_lut(dev: torch.device) -> torch.Tensor:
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
        bf = (
            b.float().unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)) * b_s.float()[:, None, :, None]
        ).flatten(2, 3).flatten(0, 1).to(torch.bfloat16)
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


def install_cpu_kernel_stub() -> None:
    """Pure-PyTorch equivalents of DeepSeek-V4.1-Flash inference/kernel.py for CPU / tiny testing."""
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


def dequant_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_b = weight.size(0) // scale.size(0)
    in_b = weight.size(1) // scale.size(1)
    assert (out_b, in_b) in ((32, 32), (128, 128)), (weight.shape, scale.shape)
    w = weight.unflatten(0, (-1, out_b)).unflatten(-1, (-1, in_b)).float() * scale[:, None, :, None].float()
    return w.flatten(2, 3).flatten(0, 1).bfloat16()


def reattach_scales(mod: nn.Module, ds_model: Any) -> None:
    """Restore Linear.weight.scale after meta->device materialization or layer.to(dev)."""
    for m in mod.modules():
        if isinstance(m, ds_model.Linear) and m.scale is not None:
            m.weight.scale = m.scale


def patch_engram_cpu(layer: nn.Module, target_dev: torch.device) -> None:
    """Keep FP8 Engram table in host RAM; look up rows on CPU, dequantize small slice on target_dev."""
    emb = layer.engram.embed
    emb.to("cpu")

    def fwd_cpu(indices: torch.Tensor) -> torch.Tensor:
        idx_cpu = indices.cpu()
        vals = F.embedding(idx_cpu, emb.weight).to(target_dev, non_blocking=True)
        scs = F.embedding(idx_cpu, emb.scale).to(target_dev, non_blocking=True)
        out = vals.float().unflatten(-1, (-1, emb.block_size)) * scs.float().unsqueeze(-1)
        return out.flatten(-2).to(torch.bfloat16)

    emb.forward = fwd_cpu


def _make_window_topk_idxs_fn(use_cuda: bool, fixed_dev: Optional[torch.device] = None):
    cache: Dict[Tuple[int, int, int, int, str], torch.Tensor] = {}

    def _get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int):
        dev = fixed_dev if fixed_dev is not None else (
            torch.device(f"cuda:{torch.cuda.current_device()}") if use_cuda else torch.device("cpu")
        )
        key = (window_size, bsz, seqlen, start_pos, str(dev))
        res = cache.get(key)
        if res is not None:
            return res
        if start_pos == 0:
            end = torch.arange(seqlen, device=dev).unsqueeze(1)
            idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=dev)
            idxs = torch.where(idxs > end, -1, idxs)
        else:
            oldest = start_pos % window_size + 1
            idxs = torch.cat([torch.arange(oldest, window_size, device=dev), torch.arange(oldest, device=dev)])
            idxs = torch.where(idxs > start_pos, -1, idxs)
        res = idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()
        if len(cache) > 64:
            cache.clear()
        cache[key] = res
        return res

    return _get_window_topk_idxs


def make_deepseek_v41_args(
    ds_model: Any,
    raw_cfg: Optional[Dict[str, Any]],
    max_batch: int,
    max_seq: int,
    *,
    tiny: bool = False,
    tiny_dims: Optional[Dict[str, int]] = None,
):
    if tiny:
        td = tiny_dims or {"dim": 128, "n_layers": 6, "n_routed_experts": 16, "n_activated_experts": 4, "vocab_size": 5000}
        return ds_model.ModelArgs(
            max_batch_size=max_batch,
            max_seq_len=max(max_seq, 64),
            dtype="bf16",
            expert_dtype=None,
            vocab_size=td["vocab_size"],
            dim=td["dim"],
            moe_inter_dim=64,
            n_layers=td["n_layers"],
            n_mtp_layers=0,
            n_heads=8,
            n_routed_experts=td["n_routed_experts"],
            n_shared_experts=1,
            n_activated_experts=td["n_activated_experts"],
            score_func="sqrtsoftplus",
            route_scale=1.5,
            swiglu_limit=10.0,
            q_lora_rank=64,
            head_dim=64,
            rope_head_dim=32,
            o_groups=4,
            o_lora_rank=32,
            window_size=32,
            compress_ratios=(0, 0, 2, 2, 1, 1),
            kv_source_layers=(2, 4),
            index_source_layers=(2, 4),
            index_n_heads=4,
            index_head_dim=32,
            index_topk=16,
            candidate_source_layer=4,
            candidate_topk_blocks=8,
            candidate_block_size=4,
            hc_mult=4,
            hc_sinkhorn_iters=10,
            engram_layer_ids=(),
            vision_n_layers=0,
        )
    assert raw_cfg is not None
    cfg = dict(raw_cfg)
    cfg["max_batch_size"] = max_batch
    cfg["max_seq_len"] = max_seq
    cfg["vision_n_layers"] = 0
    cfg["n_mtp_layers"] = 0
    cfg["compress_ratios"] = tuple(cfg["compress_ratios"][: cfg["n_layers"]])
    for k_, v_ in list(cfg.items()):
        if isinstance(v_, list):
            cfg[k_] = tuple(v_)
        elif k_.endswith("_block_size") and k_ != "candidate_block_size":
            cfg[k_] = 0
    return ds_model.ModelArgs(**cfg)


def reinit_deepseek_buffers(layers: Sequence[nn.Module], margs: Any, dev_list: Sequence[torch.device], ds_model: Any) -> None:
    """Re-initialize non-persistent KV/indexer/RoPE buffers on the specified device per layer."""
    ds_model.precompute_freqs_cis.cache_clear()
    for layer, dev in zip(layers, dev_list):
        attn = layer.attn
        attn.window_kv_cache = torch.zeros(
            margs.max_batch_size, margs.window_size, attn.head_dim, dtype=torch.bfloat16, device=dev
        )
        if attn.is_kv_source:
            attn.compress_kv_cache = torch.zeros(
                margs.max_batch_size,
                margs.max_seq_len // attn.compress_ratio,
                attn.head_dim,
                dtype=torch.bfloat16,
                device=dev,
            )
            if attn.compressor.compress_ratio > 1:
                st = (margs.max_batch_size, attn.compressor.compress_ratio, attn.head_dim)
                attn.compressor.kv_state = torch.zeros(st, dtype=torch.float32, device=dev)
                attn.compressor.score_state = torch.full(st, -torch.inf, dtype=torch.float32, device=dev)
        if attn.is_index_source and attn.indexer.owns_k:
            attn.indexer.k_cache = torch.zeros(
                margs.max_batch_size,
                margs.max_seq_len // attn.compress_ratio,
                margs.index_head_dim,
                dtype=torch.bfloat16,
                device=dev,
            )
        orig_sl, rtheta = (
            (margs.original_seq_len, margs.compress_rope_theta) if attn.compress_ratio else (0, margs.rope_theta)
        )
        attn.freqs_cis = ds_model.precompute_freqs_cis(
            attn.rope_head_dim,
            margs.max_seq_len,
            orig_sl,
            rtheta,
            margs.rope_factor,
            margs.beta_fast,
            margs.beta_slow,
        ).to(dev)
        if attn.indexer is not None:
            attn.indexer.freqs_cis = attn.freqs_cis


def prepare_deepseek_fast_experts(blocks: Sequence[nn.Module], dev_list: Sequence[torch.device], ds_model: Any, dim: int, tiny: bool = False):
    """Pre-pack [w1; w3] + TileLang fp4_gemm kernels once per layer when running native Hopper FP4 kernels."""
    if tiny or not torch.cuda.is_available() or not blocks:
        return [None] * len(blocks)
    if blocks[0].experts[0].w1.weight.dtype != torch.float4_e2m1fn_x2:
        return [None] * len(blocks)
    import kernel as ds_kernel  # noqa: E402

    if not hasattr(ds_kernel, "fp4_gemm_kernel"):
        return [None] * len(blocks)
    inter_dim = blocks[0].experts[0].w1.out_features
    swiglu_lim = float(blocks[0].experts[0].swiglu_limit)
    tl_dtype = ds_kernel.FE8M0 if ds_model.scale_dtype == torch.float8_e8m0fnu else ds_kernel.FP32
    torch.cuda.set_device(dev_list[0])
    k_up = ds_kernel.fp4_gemm_kernel(2 * inter_dim, dim, act_block_size=ds_model.fp8_block_size, scale_dtype=tl_dtype)
    k_down = ds_kernel.fp4_gemm_kernel(dim, inter_dim, act_block_size=ds_model.fp8_block_size, scale_dtype=tl_dtype)
    res = []
    for blk, dev in zip(blocks, dev_list):
        if dev.type != "cuda":
            res.append(None)
            continue
        torch.cuda.set_device(dev)
        w13_list, s13_list, w2_list, s2_list = [], [], [], []
        for ex in blk.experts:
            w13 = (
                torch.cat([ex.w1.weight.data.view(torch.uint8), ex.w3.weight.data.view(torch.uint8)], dim=0)
                .contiguous()
                .view(torch.float4_e2m1fn_x2)
            )
            s13 = (
                torch.cat([ex.w1.scale.data.view(torch.uint8), ex.w3.scale.data.view(torch.uint8)], dim=0)
                .contiguous()
                .view(torch.float8_e8m0fnu)
            )
            w13_list.append(w13)
            s13_list.append(s13)
            w2_list.append(ex.w2.weight.data)
            s2_list.append(ex.w2.scale.data)
        res.append((w13_list, s13_list, w2_list, s2_list, k_up, k_down, inter_dim, swiglu_lim))
    return res


@dataclass
class DeepSeekV41Bundle:
    tok: Any
    model: nn.Module
    ds_model: Any
    margs: Any
    raw_cfg: Dict[str, Any]
    mdev: List[torch.device]
    in_dev: torch.device
    out_dev: torch.device
    stream_dev: torch.device
    has_cpu_layers: bool
    blocks: List[nn.Module]
    routers: List[Tuple[str, nn.Module]]
    fast_exp: List[Any]
    forward_backbone: Callable[..., Optional[torch.Tensor]]
    forward_fn: Callable[[torch.Tensor], torch.Tensor]


def _import_ds_model(src: str, use_gpu: bool):
    inf_dir = os.path.join(src, "inference")
    if inf_dir not in sys.path:
        sys.path.insert(0, inf_dir)
    if not use_gpu:
        install_cpu_kernel_stub()
    else:
        cap_sm = torch.cuda.get_device_capability(0)
        if cap_sm < (8, 9) or os.environ.get("DS_PYTORCH_KERNEL", "0") == "1":
            print(
                f"[common_hf] DeepSeek-V4.1-Flash using exact PyTorch BF16 kernel fallback (SM {cap_sm[0]}.{cap_sm[1]})",
                flush=True,
            )
            install_ampere_gpu_kernel()
    import model as ds_model  # noqa: E402

    return ds_model


def load_deepseek_v41(
    model_path: str,
    batch_size: int = 4,
    seq_len: int = 256,
    *,
    tiny: bool = False,
    engram_cpu: bool = True,
    prepare_fast_experts: bool = True,
    load_workers: int = 8,
    hf_cache: Optional[str] = None,
    hf_token: Optional[str] = None,
    return_bundle: bool = False,
    on_embed_cb: Optional[Callable[[torch.Tensor], None]] = None,
):
    """Load deepseek-ai/DeepSeek-V4.1-Flash with GPU pipeline placement or CPU layer streaming.

    Preserves all three critical CPU-streaming fixes:
      1. reinit_deepseek_buffers uses stream_dev for CPU-resident layers.
      2. After layer.to(stream_dev) + reattach_scales, freqs_cis (and indexer.freqs_cis) is synced to stream_dev.
      3. On the final layer, layer.hc_pre(h, pre_mix) runs BEFORE layer.to("cpu").
    """
    use_gpu = (not tiny) and torch.cuda.is_available()
    if not tiny and not use_gpu:
        raise SystemExit("deepseek_v41 requires CUDA for its FP4/FP8 kernels (or pass tiny=True)")

    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoTokenizer

    src = model_path if os.path.isdir(model_path) else snapshot_download(
        model_path,
        cache_dir=hf_cache,
        token=hf_token,
        allow_patterns=["*.json", "*.py", "*.jinja", "*.txt", "LICENSE"] if tiny else None,
    )
    with open(os.path.join(src, "inference", "config.json"), encoding="utf-8") as f:
        raw = json.load(f)

    ds_model = _import_ds_model(src, use_gpu)
    ds_model.get_window_topk_idxs = _make_window_topk_idxs_fn(use_gpu)
    tok = AutoTokenizer.from_pretrained(src)

    n_gpu = torch.cuda.device_count() if use_gpu else 0
    nl = 6 if tiny else int(raw["n_layers"])
    margs = make_deepseek_v41_args(ds_model, raw, max_batch=batch_size, max_seq=seq_len, tiny=tiny)

    if tiny or n_gpu == 0:
        mdev = [torch.device("cpu")] * nl
        in_dev = torch.device("cpu")
        out_dev = torch.device("cpu")
        stream_dev = torch.device("cpu")
    else:
        total_vram_gb = sum(torch.cuda.get_device_properties(i).total_memory for i in range(n_gpu)) / (1024**3)
        if total_vram_gb >= 340.0:
            mdev = [torch.device(f"cuda:{L * n_gpu // nl}") for L in range(nl)]
        else:
            engram_ids = set(raw.get("engram_layer_ids", [1, 14]))
            gpu_cap = [
                max(
                    0.0,
                    torch.cuda.get_device_properties(i).total_memory / (1024**3)
                    - (18.0 if i == 0 else (14.0 if i == n_gpu - 1 else 10.0)),
                )
                for i in range(n_gpu)
            ]
            layer_gb = 7.8
            mdev_opt: List[Optional[torch.device]] = [None] * nl
            for L in sorted(engram_ids):
                if 0 <= L < nl:
                    mdev_opt[L] = torch.device("cuda:0")
                    gpu_cap[0] = max(0.0, gpu_cap[0] - layer_gb)
            g = 0
            for L in range(nl):
                if mdev_opt[L] is not None:
                    continue
                while g < n_gpu and gpu_cap[g] < layer_gb:
                    g += 1
                if g < n_gpu:
                    mdev_opt[L] = torch.device(f"cuda:{g}")
                    gpu_cap[g] -= layer_gb
                else:
                    mdev_opt[L] = torch.device("cpu")
            mdev = [d if d is not None else torch.device("cpu") for d in mdev_opt]
            n_cpu_layers = sum(1 for d in mdev if d.type == "cpu")
            print(
                f"[common_hf] DeepSeek-V4.1-Flash CPU layer streaming: total_vram={total_vram_gb:.1f}GiB, "
                f"gpu_layers={nl - n_cpu_layers}, cpu_layers={n_cpu_layers}",
                flush=True,
            )
        in_dev = mdev[0] if mdev[0].type == "cuda" else torch.device("cuda:0")
        out_dev = torch.device(f"cuda:{n_gpu - 1}")
        stream_dev = torch.device("cuda:0")

    has_cpu_layers = use_gpu and any(d.type == "cpu" for d in mdev)

    with ds_model.set_dtype(torch.bfloat16):
        if tiny:
            torch.manual_seed(1)
            ds_m = ds_model.Transformer(margs, tokenizer=None)
            with torch.no_grad():
                for p_ in ds_m.parameters():
                    p_.normal_(0, 0.05)
                for L, layer in enumerate(ds_m.layers):
                    layer.to(mdev[L])
                    layer.ffn.gate.bias.zero_()
                    layer.attn.attn_sink.zero_()
            reinit_deepseek_buffers(ds_m.layers, margs, mdev, ds_model)
        else:
            orig_hash_cls = ds_model.NgramHashState
            ds_model.NgramHashState = lambda *a, **kw: None
            try:
                with torch.device("meta"):
                    ds_m = ds_model.Transformer(margs, tokenizer=None)
            finally:
                ds_model.NgramHashState = orig_hash_cls

            ds_m.engram_hash = (
                ds_model.NgramHashState(margs, ds_m.engram_layout, tok) if ds_m.engram_layout is not None else None
            )
            ds_m.embed.to_empty(device=in_dev)
            ds_m.norm.to_empty(device=out_dev)
            ds_m.head.to_empty(device=out_dev)
            for L, layer in enumerate(ds_m.layers):
                engram_mod = layer.engram
                engram_emb = engram_mod.embed if engram_mod is not None else None
                if engram_emb is not None and engram_cpu:
                    engram_mod.embed = None
                layer.to_empty(device=mdev[L])
                if engram_emb is not None and engram_cpu:
                    engram_emb.to_empty(device="cpu")
                    engram_mod.embed = engram_emb
                    patch_engram_cpu(layer, mdev[L])
            reattach_scales(ds_m, ds_model)
            # Fix 1: reinit_buffers places buffers on stream_dev for any CPU-resident layers!
            buf_devs = [stream_dev if (has_cpu_layers and d.type == "cpu") else d for d in mdev]
            reinit_deepseek_buffers(ds_m.layers, margs, buf_devs, ds_model)

            idx_path = os.path.join(src, "model.safetensors.index.json")
            wm = json.load(open(idx_path, encoding="utf-8"))["weight_map"]
            shards: Dict[str, List[str]] = {}
            for k, fn in wm.items():
                shards.setdefault(fn, []).append(k)

            sd = dict(ds_m.named_parameters())
            expected = set(sd.keys())
            loaded: set[str] = set()
            wo_a_pend: Dict[str, Dict[str, torch.Tensor]] = {}
            meta_lock = threading.Lock()
            dev_locks = {str(p.device): threading.Lock() for p in sd.values()}
            ordered_shards = sorted(shards, key=lambda fn: -os.path.getsize(os.path.join(src, fn)))

            def _load_shard(fn: str) -> None:
                fpath = os.path.join(src, fn)
                local_loaded = []
                with safe_open(fpath, framework="pt", device="cpu") as f:
                    for k in shards[fn]:
                        name = k[len("model."):] if k.startswith("model.") else k
                        if name.startswith(("vision.", "aligner.", "mtp.", "image_")) or name.endswith(".bias_vl"):
                            continue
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
                                with dev_locks[str(p.device)]:
                                    if p.device.type == "cuda":
                                        torch.cuda.set_device(p.device)
                                    p.data.copy_(w_bf16.to(p.device))
                                local_loaded.append(wkey)
                            continue
                        if name not in sd:
                            raise RuntimeError(f"unexpected checkpoint tensor {k} -> {name}")
                        t = f.get_tensor(k)
                        p = sd[name]
                        if "experts." in name and "shared_experts" not in name and t.dtype == torch.int8:
                            t = t.view(torch.float4_e2m1fn_x2)
                        elif t.dtype != p.dtype:
                            t = t.to(p.dtype)
                        assert tuple(t.shape) == tuple(p.shape), (name, t.shape, p.shape)
                        with dev_locks[str(p.device)]:
                            if p.device.type == "cuda":
                                torch.cuda.set_device(p.device)
                            p.data.copy_(t.to(p.device))
                        local_loaded.append(name)
                with meta_lock:
                    loaded.update(local_loaded)

            workers = max(1, int(load_workers))
            if workers > 1 and len(ordered_shards) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    for fut in [ex.submit(_load_shard, fn) for fn in ordered_shards]:
                        fut.result()
            else:
                for fn in ordered_shards:
                    _load_shard(fn)

            assert not wo_a_pend, f"unpaired wo_a tensors: {list(wo_a_pend)}"
            missing = expected - loaded
            assert not missing, f"missing {len(missing)} tensors: {sorted(missing)[:10]}"

    ds_m.eval()
    for p in ds_m.parameters():
        p.requires_grad_(False)

    blocks = [layer.ffn for layer in ds_m.layers]
    fast_exp = (
        prepare_deepseek_fast_experts(blocks, mdev, ds_model, int(margs.dim), tiny=tiny)
        if prepare_fast_experts
        else [None] * len(blocks)
    )
    routers = [(f"layers.{L}.ffn.gate", layer.ffn.gate) for L, layer in enumerate(ds_m.layers)]

    def forward_backbone(ids: torch.Tensor, return_logits: bool = False, start_pos: int = 0) -> Optional[torch.Tensor]:
        with ds_model.set_dtype(torch.bfloat16):
            if start_pos == 0:
                ds_model.shared_attn.compress_kv = None
                ds_model.shared_attn.index_k = None
                ds_model.shared_attn.topk_idxs = None
                ds_model.shared_attn.candidates = None

            ids_cpu = ids.cpu() if ids.device.type != "cpu" else ids
            engram_hashes = ds_m.engram_hash(ids_cpu, start_pos, None) if ds_m.engram_hash is not None else None
            if use_gpu:
                torch.cuda.set_device(in_dev)
            h0 = ds_m.embed(ids.to(in_dev))
            if on_embed_cb is not None and start_pos == 0:
                on_embed_cb(h0)
            h = h0.unsqueeze(2).repeat(1, 1, ds_m.hc_mult, 1)
            pre_mix = ds_model.make_identity_pre_mix(h, ds_m.hc_mult)
            cur_dev = in_dev

            for L, layer in enumerate(ds_m.layers):
                dev = mdev[L]
                run_dev = stream_dev if (has_cpu_layers and dev.type == "cpu") else dev
                if use_gpu:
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
                if has_cpu_layers and dev.type == "cpu":
                    layer.to(stream_dev)
                    reattach_scales(layer, ds_model)
                    # Fix 2: keep freqs_cis (and indexer.freqs_cis) on stream_dev
                    if getattr(layer.attn, "freqs_cis", None) is not None and layer.attn.freqs_cis.device != stream_dev:
                        layer.attn.freqs_cis = layer.attn.freqs_cis.to(stream_dev)
                        if getattr(layer.attn, "indexer", None) is not None:
                            layer.attn.indexer.freqs_cis = layer.attn.freqs_cis
                if layer.engram is not None:
                    eh = engram_hashes[:, :, layer.engram.layer_hash_index, :]
                    h = layer.engram(h, eh if engram_cpu else eh.to(run_dev), None)
                h, pre_mix = layer(h, start_pos, pre_mix, None)
                # Fix 3: apply final layer.hc_pre BEFORE offloading layer back to CPU
                if return_logits and L == len(ds_m.layers) - 1:
                    h = layer.hc_pre(h, pre_mix)
                if has_cpu_layers and dev.type == "cpu":
                    layer.to("cpu")

            if not return_logits:
                return None
            if use_gpu:
                torch.cuda.set_device(out_dev)
            if h.device != out_dev:
                h = h.to(out_dev)
            return ds_m.norm(h)

    def forward_fn(ids: torch.Tensor) -> torch.Tensor:
        h = forward_backbone(ids, return_logits=True)
        assert h is not None
        return F.linear(h.float(), ds_m.head.weight.float())

    if return_bundle:
        return DeepSeekV41Bundle(
            tok=tok,
            model=ds_m,
            ds_model=ds_model,
            margs=margs,
            raw_cfg=raw,
            mdev=mdev,
            in_dev=in_dev,
            out_dev=out_dev,
            stream_dev=stream_dev,
            has_cpu_layers=has_cpu_layers,
            blocks=blocks,
            routers=routers,
            fast_exp=fast_exp,
            forward_backbone=forward_backbone,
            forward_fn=forward_fn,
        )
    return tok, ds_m, forward_fn, routers, in_dev


class DeepSeekV41StageModel(nn.Module):
    """Pipeline stage holding only this rank's layers [L0..L1-1], plus embed (rank 0) and norm/head (last rank)."""

    def __init__(self, args: Any, embed, layers, norm, head, engram_hash):
        super().__init__()
        self.hc_mult = args.hc_mult
        self.embed = embed
        self.layers = nn.ModuleList(layers)
        self.norm = norm
        self.head = head
        self.engram_hash = engram_hash


def load_deepseek_v41_stage(
    model_path: str,
    rank: int,
    world_size: int,
    dev: torch.device,
    batch_size: int = 8,
    seq_len: int = 1024,
    *,
    tiny: bool = False,
    engram_cpu: bool = True,
    load_workers: int = 4,
):
    """Load one pipeline stage of DeepSeek-V4.1-Flash for multi-GPU --pp training."""
    use_gpu = (not tiny) and (dev.type == "cuda")
    from safetensors import safe_open
    from transformers import AutoTokenizer

    src = model_path
    with open(os.path.join(src, "inference", "config.json"), encoding="utf-8") as fh:
        raw = json.load(fh)
    ds_model = _import_ds_model(src, use_gpu)
    ds_model.get_window_topk_idxs = _make_window_topk_idxs_fn(use_gpu, fixed_dev=dev)
    tok = AutoTokenizer.from_pretrained(src)

    margs = make_deepseek_v41_args(ds_model, raw, max_batch=batch_size, max_seq=seq_len, tiny=tiny)
    nl = int(margs.n_layers)
    assert nl % world_size == 0, f"n_layers={nl} must be divisible by world_size={world_size}"
    l_per_rank = nl // world_size
    l0 = rank * l_per_rank
    l1 = l0 + l_per_rank
    is_first = rank == 0
    is_last = rank == world_size - 1

    orig_ds_dist = ds_model.dist
    ds_model.dist = types.SimpleNamespace(is_initialized=lambda: False)
    try:
        with ds_model.set_dtype(torch.bfloat16):
            if tiny:
                torch.manual_seed(1)
                m = ds_model.Transformer(margs, tokenizer=None)
                with torch.no_grad():
                    for p_ in m.parameters():
                        p_.normal_(0, 0.05)
                    for layer in m.layers:
                        layer.ffn.gate.bias.zero_()
                        layer.attn.attn_sink.zero_()
                embed = m.embed.to(dev) if is_first else None
                norm = m.norm.to(dev) if is_last else None
                head = m.head.to(dev) if is_last else None
                local_layers = [m.layers[L].to(dev) for L in range(l0, l1)]
                reinit_deepseek_buffers(local_layers, margs, [dev] * len(local_layers), ds_model)
                stage = DeepSeekV41StageModel(margs, embed, local_layers, norm, head, None)
                stage.eval()
                for p_ in stage.parameters():
                    p_.requires_grad_(False)
                return tok, stage, ds_model, margs, raw, [None] * len(local_layers)

            orig_hash_cls = ds_model.NgramHashState
            ds_model.NgramHashState = lambda *a, **kw: None
            try:
                with torch.device("meta"):
                    m = ds_model.Transformer(margs, tokenizer=None)
            finally:
                ds_model.NgramHashState = orig_hash_cls
    finally:
        ds_model.dist = orig_ds_dist

    with ds_model.set_dtype(torch.bfloat16):
        has_local_engram = any(m.layers[L].engram is not None for L in range(l0, l1))
        engram_hash = (
            ds_model.NgramHashState(margs, m.engram_layout, tok)
            if (has_local_engram and m.engram_layout is not None)
            else None
        )
        embed = m.embed if is_first else None
        norm = m.norm if is_last else None
        head = m.head if is_last else None
        if embed is not None:
            embed.to_empty(device=dev)
        if norm is not None:
            norm.to_empty(device=dev)
        if head is not None:
            head.to_empty(device=dev)

        local_layers = []
        for L in range(l0, l1):
            layer = m.layers[L]
            engram_mod = layer.engram
            engram_emb = engram_mod.embed if engram_mod is not None else None
            if engram_emb is not None and engram_cpu:
                engram_mod.embed = None
            layer.to_empty(device=dev)
            if engram_emb is not None and engram_cpu:
                engram_emb.to_empty(device="cpu")
                engram_mod.embed = engram_emb
                patch_engram_cpu(layer, dev)
            local_layers.append(layer)
        del m
        gc.collect()

        stage = DeepSeekV41StageModel(margs, embed, local_layers, norm, head, engram_hash)
        reattach_scales(stage, ds_model)
        reinit_deepseek_buffers(local_layers, margs, [dev] * len(local_layers), ds_model)

        sd: Dict[str, nn.Parameter] = {}
        if embed is not None:
            for k_, p_ in embed.named_parameters():
                sd[f"embed.{k_}"] = p_
        if norm is not None:
            for k_, p_ in norm.named_parameters():
                sd[f"norm.{k_}"] = p_
        if head is not None:
            for k_, p_ in head.named_parameters():
                sd[f"head.{k_}"] = p_
        for idx, L in enumerate(range(l0, l1)):
            for k_, p_ in local_layers[idx].named_parameters():
                sd[f"layers.{L}.{k_}"] = p_

        wm = json.load(open(os.path.join(src, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
        need_shards: Dict[str, List[str]] = {}
        for k, fn in wm.items():
            name = k[len("model."):] if k.startswith("model.") else k
            if name in sd or (
                (name.endswith("wo_a.weight") or name.endswith("wo_a.scale"))
                and (name.rsplit(".", 1)[0] + ".weight") in sd
            ):
                need_shards.setdefault(fn, []).append(k)

        expected = set(sd.keys())
        loaded: set[str] = set()
        wo_a_pend: Dict[str, Dict[str, torch.Tensor]] = {}
        meta_lock = threading.Lock()
        dev_lock = threading.Lock()
        ordered_shards = sorted(need_shards, key=lambda fn: -os.path.getsize(os.path.join(src, fn)))

        def _load_shard(fn: str) -> None:
            fpath = os.path.join(src, fn)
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
                                if use_gpu:
                                    torch.cuda.set_device(dev)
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
                        if use_gpu and p.device.type == "cuda":
                            torch.cuda.set_device(dev)
                        p.data.copy_(t.to(p.device))
                    local_loaded.append(name)
            with meta_lock:
                loaded.update(local_loaded)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(load_workers))) as ex:
            for fut in [ex.submit(_load_shard, fn) for fn in ordered_shards]:
                fut.result()

        assert not wo_a_pend, f"rank {rank} unpaired wo_a: {list(wo_a_pend)}"
        missing = expected - loaded
        assert not missing, f"rank {rank} missing {len(missing)} tensors: {sorted(missing)[:10]}"

        stage.eval()
        for p_ in stage.parameters():
            p_.requires_grad_(False)
        local_blocks = [layer.ffn for layer in stage.layers]
        fast_exp = prepare_deepseek_fast_experts(local_blocks, [dev] * len(local_blocks), ds_model, int(margs.dim), tiny=tiny)
        return tok, stage, ds_model, margs, raw, fast_exp


# ---------------------------------------------------------------- FineWeb-Edu & 5-domain corpus loaders
def load_fineweb_edu_stream(
    tokenizer: Any,
    n_seqs: int,
    seq_len: int,
    *,
    min_chars: int = 200,
    hf_token: Optional[str] = None,
) -> torch.Tensor:
    """Build [n_seqs, seq_len] disjoint FineWeb-Edu token batches with built-in multi-domain fallback."""
    chunks: List[List[int]] = []
    try:
        from datasets import load_dataset

        ds = load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True, token=hf_token)
        buf: List[int] = []
        for row in ds:
            txt = row.get("text") or ""
            if len(txt) < min_chars:
                continue
            buf.extend(tokenizer.encode(txt, add_special_tokens=False))
            while len(buf) >= seq_len and len(chunks) < n_seqs:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
            if len(chunks) >= n_seqs:
                break
        if len(chunks) >= n_seqs:
            print(f"[common_hf] loaded {len(chunks)} disjoint FineWeb-Edu sequences (len={seq_len})", flush=True)
            return torch.tensor(chunks[:n_seqs], dtype=torch.long)
    except Exception as exc:
        print(f"[common_hf] FineWeb-Edu stream unavailable ({exc}), using built-in multi-domain fallback", flush=True)

    chunks = []
    for idx in range(n_seqs):
        s0 = DOMAIN_SNIPPETS[idx % len(DOMAIN_SNIPPETS)]
        s1 = DOMAIN_SNIPPETS[(idx * 3 + 1) % len(DOMAIN_SNIPPETS)]
        txt = (f"Sample {idx}: " + s0 + "\n" + s1 + "\n") * 6
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < seq_len:
            ids = ids * ((seq_len // max(1, len(ids))) + 1)
        start = (idx * 29) % max(1, len(ids) - seq_len)
        chunks.append(ids[start : start + seq_len])
    return torch.tensor(chunks, dtype=torch.long)


def held_out_by_hash(key: Any, hold_mod: int = 20) -> bool:
    return (zlib.crc32(str(key).encode()) % hold_mod) == 0


class Packer:
    """Packs variable-length documents or token streams into fixed [N, seq_len] int32 windows."""

    def __init__(self, n_windows: int, seq_len: int, enc_texts_fn: Callable[[List[str]], List[List[int]]]):
        self.n = n_windows
        self.seq = seq_len
        self._enc_texts = enc_texts_fn
        self.ids: List[int] = []
        self.buf: List[str] = []
        self.nbuf = 0
        self.docs = 0

    @property
    def full(self) -> bool:
        return (
            len(self.ids) + (self.nbuf // 3 if self.buf else 0) >= self.n * self.seq
            and (not self.buf or self.flush() or len(self.ids) >= self.n * self.seq)
        )

    def add_text(self, text: str) -> None:
        if self.full:
            return
        self.buf.append(text)
        self.nbuf += len(text)
        self.docs += 1
        if self.nbuf > 4_000_000 or len(self.buf) >= 1024:
            self.flush()

    def add_ids(self, ids: Sequence[int]) -> None:
        if not self.full:
            self.ids.extend(ids)
            self.docs += 1

    def flush(self) -> bool:
        if self.buf:
            for ids in self._enc_texts(self.buf):
                self.ids.extend(ids)
            self.buf, self.nbuf = [], 0
        return False

    def windows(self) -> torch.Tensor:
        self.flush()
        n = min(self.n, len(self.ids) // self.seq)
        if n == 0:
            return torch.empty((0, self.seq), dtype=torch.int32)
        return torch.tensor(self.ids[: n * self.seq], dtype=torch.int32).view(n, self.seq)


def _drop_none(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _drop_none(v) for k, v in o.items() if v is not None}
    if isinstance(o, list):
        return [_drop_none(v) for v in o]
    return o


def _parse_args_obj(a: Any) -> Any:
    if isinstance(a, dict):
        return _drop_none(a)
    if isinstance(a, str):
        try:
            v = json.loads(a)
            return _drop_none(v) if isinstance(v, dict) else {"input": v}
        except Exception:
            return {"input": a}
    return {} if a is None else {"input": a}


def _parse_args_str(a: Any) -> str:
    return json.dumps(_parse_args_obj(a), ensure_ascii=False)


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


_FN_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
_PAR_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
_TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_TR_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def _norm_tools_openai(tools: Any) -> Optional[List[Dict[str, Any]]]:
    if not tools:
        return None
    out = []
    for t in tools if isinstance(tools, list) else []:
        if not isinstance(t, dict):
            continue
        if "function" in t and isinstance(t["function"], dict) and t["function"].get("name"):
            out.append({"type": "function", "function": _drop_none(t["function"])})
        elif t.get("name"):
            out.append({"type": "function", "function": _drop_none(t)})
    return out or None


def _openai_to_messages(msgs: Sequence[Dict[str, Any]], family: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    pending_ids: List[str] = []
    pending_names: List[str] = []
    cid = 0
    is_ds = family == "deepseek_v41"
    is_ink = family == "inkling2_loop"

    for m in msgs:
        role = m.get("role")
        c = _text_of(m.get("content"))
        if role == "system":
            if out and not is_ds:
                out.append({"role": "user", "content": c})
            else:
                out.append({"role": "system", "content": c})
        elif role == "user":
            pending_ids, pending_names = [], []
            out.append({"role": "user", "content": c})
        elif role == "assistant":
            msg: Dict[str, Any] = {"role": "assistant", "content": c}
            if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]:
                msg["reasoning_content"] = m["reasoning_content"]
            tcs, raw = [], m.get("tool_calls")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:
                    raw = None
            pending_ids, pending_names = [], []
            for tc in raw if isinstance(raw, list) else []:
                fn = (tc.get("function") or tc) if isinstance(tc, dict) else {}
                if isinstance(fn, str):
                    try:
                        fn = json.loads(fn)
                    except Exception:
                        fn = {}
                if isinstance(fn, dict) and fn.get("name"):
                    cid += 1
                    tid = (tc.get("id") if isinstance(tc, dict) else None) or f"call_{cid}"
                    pending_ids.append(tid)
                    pending_names.append(fn["name"])
                    if is_ds:
                        tcs.append(
                            {
                                "id": tid,
                                "type": "function",
                                "function": {"name": fn["name"], "arguments": _parse_args_str(fn.get("arguments"))},
                            }
                        )
                    else:
                        tcs.append({"function": {"name": fn["name"], "arguments": _parse_args_obj(fn.get("arguments"))}})
            if tcs:
                msg["tool_calls"] = tcs
            out.append(msg)
        elif role in ("tool", "function", "ipython"):
            tmsg: Dict[str, Any] = {"role": "tool", "content": c}
            if is_ds:
                tmsg["tool_call_id"] = m.get("tool_call_id") or (pending_ids.pop(0) if pending_ids else f"call_{cid}")
            elif is_ink:
                tmsg["name"] = m.get("name") or (pending_names.pop(0) if pending_names else "tool")
            out.append(tmsg)
    return out


def _inline_fn_to_messages(msgs: Sequence[Dict[str, Any]], family: str) -> List[Dict[str, Any]]:
    is_ds = family == "deepseek_v41"
    is_ink = family == "inkling2_loop"
    out: List[Dict[str, Any]] = []
    pending_ids: List[str] = []
    pending_names: List[str] = []
    cid = 0
    for m in _openai_to_messages(msgs, family):
        if m["role"] == "assistant":
            fns = _FN_RE.findall(m["content"])
            if fns:
                tcs, pending_ids, pending_names = [], [], []
                for nm, body in fns:
                    cid += 1
                    tid = f"call_{cid}"
                    pending_ids.append(tid)
                    pending_names.append(nm)
                    args_dict = {p: v for p, v in _PAR_RE.findall(body)}
                    if is_ds:
                        tcs.append(
                            {
                                "id": tid,
                                "type": "function",
                                "function": {"name": nm, "arguments": json.dumps(args_dict, ensure_ascii=False)},
                            }
                        )
                    else:
                        tcs.append({"function": {"name": nm, "arguments": args_dict}})
                m = {
                    "role": "assistant",
                    "content": m["content"][: m["content"].find("<function=")].strip(),
                    "tool_calls": tcs,
                }
            else:
                pending_ids, pending_names = [], []
            out.append(m)
        elif m["role"] == "user" and pending_ids:
            c = m["content"]
            body = c[len("OBSERVATION:"):].lstrip("\n") if c.startswith("OBSERVATION:") else c
            tmsg: Dict[str, Any] = {"role": "tool", "content": body}
            tid = pending_ids.pop(0)
            nm = pending_names.pop(0) if pending_names else "tool"
            if is_ds:
                tmsg["tool_call_id"] = tid
            elif is_ink:
                tmsg["name"] = nm
            out.append(tmsg)
        else:
            out.append(m)
            pending_ids, pending_names = [], []
    return out


def _hermes_to_messages(row: Dict[str, Any], family: str) -> Tuple[List[Dict[str, Any]], Any]:
    is_ds = family == "deepseek_v41"
    is_ink = family == "inkling2_loop"
    tools = None
    if row.get("tools"):
        try:
            raw_t = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
            tools = _norm_tools_openai(raw_t) if is_ds else _drop_none(raw_t)
        except Exception:
            tools = None
    out: List[Dict[str, Any]] = []
    pending_ids: List[str] = []
    pending_names: List[str] = []
    cid = 0
    for t in row["conversations"]:
        fr, v = t.get("from"), t.get("value") or ""
        if fr == "system":
            if tools is None:
                out.append({"role": "system", "content": v})
        elif fr == "human":
            pending_ids, pending_names = [], []
            out.append({"role": "user", "content": v})
        elif fr == "gpt":
            tcs, pending_ids, pending_names = [], [], []
            for blk in _TC_RE.findall(v):
                try:
                    j = json.loads(blk)
                except Exception:
                    try:
                        j = ast.literal_eval(blk)
                    except Exception:
                        j = None
                if isinstance(j, dict) and j.get("name"):
                    cid += 1
                    tid = f"call_{cid}"
                    pending_ids.append(tid)
                    pending_names.append(j["name"])
                    if is_ds:
                        tcs.append(
                            {
                                "id": tid,
                                "type": "function",
                                "function": {"name": j["name"], "arguments": _parse_args_str(j.get("arguments"))},
                            }
                        )
                    else:
                        tcs.append({"function": {"name": j["name"], "arguments": _parse_args_obj(j.get("arguments"))}})
            msg: Dict[str, Any] = {"role": "assistant", "content": _TC_RE.sub("", v).strip() if tcs else v}
            if tcs:
                msg["tool_calls"] = tcs
            out.append(msg)
        elif fr == "tool":
            parts = _TR_RE.findall(v) or [v]
            for p in parts:
                tmsg: Dict[str, Any] = {"role": "tool", "content": p}
                if is_ds:
                    tmsg["tool_call_id"] = pending_ids.pop(0) if pending_ids else f"call_{cid}"
                elif is_ink:
                    tmsg["name"] = pending_names.pop(0) if pending_names else "tool"
                out.append(tmsg)
    return out, tools


def hf_retry(what: str, fn: Callable[[], Any], tries: int = 10, min_s: float = 30.0, max_s: float = 90.0):
    for i in range(tries):
        try:
            return fn()
        except Exception as exc:
            if i == tries - 1:
                raise
            wait = random.uniform(min_s, max_s)
            print(f"[common_hf] retry {what} ({i + 1}/{tries}): {exc!r}; sleeping {wait:.0f}s", flush=True)
            time.sleep(wait)


def build_multidomain_corpus(
    tok: Any,
    family: str,
    data_dir: str,
    *,
    parts: Sequence[str] = ("wiki", "web", "chat", "code", "agent"),
    seq_len: int = 1024,
    train_tokens: int = 120_000_000,
    n_held: int = 64,
    hold_mod: int = 20,
    seed: int = 0,
    data_synth: bool = False,
    vocab_size: int = 5000,
    repo: str = "",
    work_dir: Optional[str] = None,
    hf_token: Optional[str] = None,
    ds_encoding_mod: Any = None,
    agent_cap: int = 8192,
    agent_mix: Optional[Dict[str, float]] = None,
    code_shards: Optional[Sequence[int]] = None,
    code_max_chars: int = 32000,
    effort_mix: Optional[Sequence[Tuple[str, float]]] = None,
    build_parts: Optional[Sequence[str]] = None,
    readonly_data_dir: bool = False,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, Dict[str, Any]]:
    """Build or load cached 5-domain packed token windows (wiki, web, chat, code, agent)."""
    agent_mix = dict(agent_mix or DEFAULT_AGENT_MIX)
    code_shards = list(code_shards or DEFAULT_CODE_SHARDS)
    effort_mix = list(effort_mix or DEFAULT_EFFORT_MIX)
    parts_list = list(parts)
    n_train_part = max(1, int(train_tokens) // seq_len // max(1, len(parts_list)))
    local_ds_cache = os.path.join(work_dir or tempfile.gettempdir(), "ds_cache")

    dcfg = {
        "version": 1,
        "family": family,
        "repo": repo,
        "seq": seq_len,
        "parts": parts_list,
        "train_tokens": int(train_tokens),
        "n_held": n_held,
        "hold_mod": hold_mod,
        "agent_cap": agent_cap,
        "agent_mix": agent_mix,
        "code_shards": code_shards,
        "code_max_chars": code_max_chars,
        "synth": bool(data_synth),
    }

    def enc_texts(texts: List[str]) -> List[List[int]]:
        return tok(list(texts), add_special_tokens=False).input_ids

    def effort_of(key: Any) -> str:
        u = (zlib.crc32(f"effort:{key}".encode()) % 10**6) / 10**6
        tot_w = sum(w for _, w in effort_mix)
        acc = 0.0
        for k, w in effort_mix:
            acc += w / max(1e-9, tot_w)
            if u < acc:
                return k
        return effort_mix[-1][0]

    template_fail: Dict[str, int] = {}

    def render_conv(source: str, msgs: List[Dict[str, Any]], tools: Any = None, key: Any = None) -> Optional[List[int]]:
        if not msgs:
            return None
        try:
            if family == "deepseek_v41" and ds_encoding_mod is not None:
                ms = [dict(m) for m in msgs]
                if tools:
                    if ms[0].get("role") != "system":
                        ms.insert(0, {"role": "system", "content": ""})
                    ms[0]["tools"] = tools
                has_think = any(m.get("role") == "assistant" and m.get("reasoning_content") for m in ms)
                txt = ds_encoding_mod.encode_messages(ms, thinking_mode="thinking" if has_think else "chat", drop_thinking=False)
                return tok(txt, add_special_tokens=False).input_ids
            kw: Dict[str, Any] = {"tokenize": True, "add_generation_prompt": False}
            if tools is not None:
                kw["tools"] = tools
            if family == "qwen4_moe":
                kw["reasoning_effort"] = effort_of(f"{source}:{key}")
            elif family == "inkling2_loop":
                has_think = any(m.get("role") == "assistant" and m.get("reasoning_content") for m in msgs)
                kw["reasoning_effort"] = "medium" if has_think else "none"
            try:
                ids = tok.apply_chat_template(msgs, **kw)
            except TypeError:
                kw.pop("reasoning_effort", None)
                ids = tok.apply_chat_template(msgs, **kw)
            if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return [int(i) for i in ids]
        except Exception:
            template_fail[source] = template_fail.get(source, 0) + 1
            return None

    def ds_load(*a, **k):
        from datasets import load_dataset

        return load_dataset(*a, token=hf_token, cache_dir=local_ds_cache, **k)

    def split_stream(docs, n_ev: int, n_tr: int):
        ev, tr = Packer(n_ev, seq_len, enc_texts), Packer(n_tr, seq_len, enc_texts)
        for key, text in docs:
            (ev if held_out_by_hash(key, hold_mod) else tr).add_text(text)
            if ev.full and tr.full:
                break
        return ev, tr

    def part_wiki(n_ev: int, n_tr: int):
        ds = ds_load("Salesforce/wikitext", "wikitext-103-raw-v1")
        ev, tr = Packer(n_ev, seq_len, enc_texts), Packer(n_tr, seq_len, enc_texts)
        for line in ds["test"]["text"]:
            ev.add_text(line)
            if ev.full:
                break
        for line in ds["train"]["text"]:
            tr.add_text(line)
            if tr.full:
                break
        return ev, tr, {"eval": "test split", "train": "train split"}

    def part_web(n_ev: int, n_tr: int):
        ds = ds_load("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        ev, tr = split_stream(((d["id"], d["text"] + "\n\n") for d in ds), n_ev, n_tr)
        return ev, tr, {"held_out": f"crc32(id) % {hold_mod} == 0"}

    def part_chat(n_ev: int, n_tr: int):
        def conv(split: str):
            for d in ds_load("HuggingFaceH4/ultrachat_200k", split=split, streaming=True):
                ids = render_conv("ultrachat", _openai_to_messages(d["messages"], family), key=d.get("prompt_id"))
                if ids:
                    yield ids

        ev, tr = Packer(n_ev, seq_len, enc_texts), Packer(n_tr, seq_len, enc_texts)
        for ids in conv("test_sft"):
            ev.add_ids(ids)
            if ev.full:
                break
        for ids in conv("train_sft"):
            tr.add_ids(ids)
            if tr.full:
                break
        return ev, tr, {"eval": "test_sft", "train": "train_sft", "template_skips": dict(template_fail)}

    def part_code(n_ev: int, n_tr: int):
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem(token=hf_token)

        def shard(i: int):
            with (
                fs.open(f"datasets/common-pile/stackv2_edu_filtered/stack-edu-{i:04d}.json.gz", "rb", block_size=8 << 20) as fh,
                gzip.open(fh, "rt", encoding="utf-8") as gz,
            ):
                for line in gz:
                    yield json.loads(line)

        streams = [shard(i) for i in code_shards]
        langs: Dict[str, int] = {}

        def docs():
            alive = list(range(len(streams)))
            while alive:
                for j in list(alive):
                    try:
                        d = next(streams[j])
                    except StopIteration:
                        alive.remove(j)
                        continue
                    m = d.get("metadata")
                    if isinstance(m, str):
                        try:
                            m = ast.literal_eval(m)
                        except Exception:
                            m = {}
                    m = m or {}
                    langs[m.get("language", "?")] = langs.get(m.get("language", "?"), 0) + 1
                    yield (m.get("repo_name") or d.get("id")), d["text"][:code_max_chars] + "\n\n"

        ev, tr = split_stream(docs(), n_ev, n_tr)
        return ev, tr, {"held_out": f"crc32(repo_name) % {hold_mod} == 0", "shards": code_shards, "docs_by_language": langs}

    def part_agent(n_ev: int, n_tr: int):
        def hermes():
            rows, seen = [], set()
            for cfg in ("func_calling", "glaive_func_calling", "json_mode_agentic", "json_mode_singleturn"):
                for r in ds_load("NousResearch/hermes-function-calling-v1", cfg, split="train"):
                    if r["id"] not in seen:
                        seen.add(r["id"])
                        rows.append(r)
            random.Random(seed).shuffle(rows)
            for r in rows:
                msgs, tools = _hermes_to_messages(r, family)
                yield r["id"], render_conv("hermes", msgs, tools, key=r["id"])

        def openhands():
            for r in ds_load("nebius/SWE-rebench-openhands-trajectories", split="train", streaming=True):
                tools = _norm_tools_openai(_drop_none(r.get("tools"))) if family == "deepseek_v41" else (_drop_none(r.get("tools")) or None)
                yield r["instance_id"], render_conv("openhands", _openai_to_messages(r["trajectory"], family), tools, key=r["instance_id"])

        def swesmith():
            for r in ds_load("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True):
                ms = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
                raw_tools = r.get("tools")
                if isinstance(raw_tools, str):
                    try:
                        raw_tools = json.loads(raw_tools)
                    except Exception:
                        raw_tools = None
                tools = _norm_tools_openai(_drop_none(raw_tools)) if family == "deepseek_v41" else (_drop_none(raw_tools) if raw_tools else None)
                yield r["instance_id"], render_conv("swesmith", _inline_fn_to_messages(ms, family), tools, key=r["instance_id"])

        srcs = {"hermes": hermes(), "openhands": openhands(), "swesmith": swesmith()}
        srcs = {k: v for k, v in srcs.items() if agent_mix.get(k, 0) > 0}
        ev, tr = Packer(n_ev, seq_len, enc_texts), Packer(n_tr, seq_len, enc_texts)
        taken = {k: [0, 0] for k in srcs}
        convs = {k: [0, 0] for k in srcs}
        alive = dict(srcs)
        while alive and not (ev.full and tr.full):
            name = min(alive, key=lambda s: (taken[s][0] + taken[s][1]) / agent_mix[s])
            try:
                key, ids = next(alive[name])
            except StopIteration:
                del alive[name]
                continue
            if not ids:
                continue
            j = 0 if held_out_by_hash(key, hold_mod) else 1
            pk = ev if j == 0 else tr
            if pk.full:
                continue
            if len(ids) > agent_cap:
                s0 = random.Random(zlib.crc32(f"{name}:{key}:{len(ids)}".encode())).randrange(0, len(ids) - agent_cap + 1)
                ids = ids[s0 : s0 + agent_cap]
            pk.add_ids(ids)
            taken[name][j] += len(ids)
            convs[name][j] += 1
        return ev, tr, {
            "held_out": f"crc32(task id) % {hold_mod} == 0",
            "tokens_eval_train": taken,
            "convs_eval_train": convs,
            "exhausted": [k for k in srcs if k not in alive],
            "template_skips": dict(template_fail),
        }

    builders = {"wiki": part_wiki, "web": part_web, "chat": part_chat, "code": part_code, "agent": part_agent}

    if not readonly_data_dir:
        os.makedirs(data_dir, exist_ok=True)
    evals: Dict[str, torch.Tensor] = {}
    trains: List[torch.Tensor] = []
    meta: Dict[str, Any] = {}

    active_parts = list(build_parts) if build_parts else parts_list
    for p in active_parts:
        path = os.path.join(data_dir, f"{p}.pt")
        blob = None
        if os.path.exists(path):
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False)
                if blob.get("cfg") != dcfg:
                    blob = None
            except Exception:
                blob = None
        if blob is None and readonly_data_dir:
            raise SystemExit(f"DATA_DIR_MISMATCH {path}: missing, unreadable or built with another data config")
        if blob is None:
            t0 = time.time()
            if data_synth:
                g = torch.Generator().manual_seed(zlib.crc32(p.encode()))
                hi = min(5000, max(16, int(vocab_size)))
                ev_w = torch.randint(0, hi, (n_held, seq_len), generator=g, dtype=torch.int32)
                tr_w = torch.randint(0, hi, (n_train_part, seq_len), generator=g, dtype=torch.int32)
                info: Dict[str, Any] = {"synthetic": True}
            else:
                ev, tr, info = hf_retry(p, lambda p_=p: builders[p_](n_held, n_train_part))
                ev_w, tr_w = ev.windows(), tr.windows()
                info.update(eval_docs=ev.docs, train_docs=tr.docs)
            info.update(eval_windows=len(ev_w), train_windows=len(tr_w), build_s=round(time.time() - t0))
            blob = {"cfg": dcfg, "eval": ev_w, "train": tr_w, "info": info}
            tmp_p = f"{path}.tmp.{os.getpid()}"
            torch.save(blob, tmp_p)
            os.replace(tmp_p, path)
        evals[p] = blob["eval"]
        trains.append(blob["train"])
        meta[p] = blob.get("info", {})

    tr_all = torch.cat(trains, dim=0) if trains else torch.empty((0, seq_len), dtype=torch.int32)
    if len(tr_all) > 0:
        perm = torch.randperm(len(tr_all), generator=torch.Generator().manual_seed(seed))
        tr_all = tr_all[perm]
    return evals, tr_all, meta
