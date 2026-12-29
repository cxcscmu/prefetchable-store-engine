#!/usr/bin/env python3
"""Unified early prefetch router trainer for all four flagship MoE families.

Unifies router training across:
  - qwen4_moe      (Qwen/Qwen4-35B-A3B, softmax top-8, 40 layers)
  - inkling2_loop  (thinkingmachines/Inkling-2-Mini, sigmoid+bias top-8, 24 layers / 48 apps)
  - qwen4_exp      (Qwen/Qwen3.8-Flash-Next, softmax top-10, 48 layers, CPU offload supported)
  - deepseek_v41   (deepseek-ai/DeepSeek-V4.1-Flash, sqrtsoftplus+bias top-6, 40 layers, --pp supported)

Features:
  - Preserves LagRouter ([rmsnorm(emb), h_prev@t, h@t-k] -> linear skip + optional GELU MLP)
    and optional XRouter cross-token routers (--xtok-sources).
  - 5-domain packed corpus (wiki, web, chat, code, agent) via train/common_hf.py.
  - Optional --sticky-gates PATH (DMG2 B_cache[L, E] co-distillation target via live-LRU rollouts)
    so early prefetch routers directly predict the sticky-routed experts used in fast mode.
  - Optional --pp multi-GPU zero-bubble pipeline-parallel training for deepseek_v41 (torchrun).
  - Exports .npz (fp32), *_fp16.npz, and .safetensors router containers (via train/export_routers.py).

Usage:
  python train/train_prefetch_router.py --tiny
  python train/train_prefetch_router.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B --run-dir runs/q4m
  python train/train_prefetch_router.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B --sticky-gates sticky.dmg2.bin
  torchrun --standalone --nproc_per_node=8 train/train_prefetch_router.py --family deepseek_v41 --pp --model-dir /path/to/dsv41
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import signal
import sys
import tempfile
import time
import types
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_hf as chf  # noqa: E402
import export_routers as er  # noqa: E402

GOT_SIGTERM = False


def _on_sigterm(_signum, _frame):
    global GOT_SIGTERM
    GOT_SIGTERM = True
    print("[prefetch-router] SIGTERM received; will checkpoint and exit cleanly", flush=True)


signal.signal(signal.SIGTERM, _on_sigterm)


# ---------------------------------------------------------------- router modules
class LagRouter(nn.Module):
    """Logits over one step's experts from inputs known ahead of that step.

    Layout: x = [rmsnorm(emb) * emb_norm.weight, h_prev@t, h@t-lag] (h@t-lag absent for t < lag).
    Key names match export_routers.py and tools/ms_derive router:
      emb_norm.weight, lin.weight, lin.bias[, mlp.0.weight, mlp.0.bias, mlp.2.weight, mlp.2.bias].
    """

    def __init__(self, dim: int, n_experts: int, n_in_blocks: int, hidden: int):
        super().__init__()
        n_in = n_in_blocks * dim
        self.emb_norm = nn.RMSNorm(dim, dtype=torch.float32)  # eps=None -> f32 eps (1.1920929e-7)
        self.lin = nn.Linear(n_in, n_experts, bias=True, dtype=torch.float32)
        nn.init.normal_(self.lin.weight, std=n_in**-0.5)
        nn.init.zeros_(self.lin.bias)
        if hidden > 0:
            self.mlp: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(n_in, hidden, dtype=torch.float32),
                nn.GELU(),
                nn.Linear(hidden, n_experts, dtype=torch.float32),
            )
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)
        else:
            self.mlp = None

    def forward(self, emb: torch.Tensor, *states: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.emb_norm(emb.float())] + [s.float() for s in states], dim=-1)
        if self.mlp is None:
            return self.lin(x)
        return self.lin(x) + self.mlp(x)


class XRouter(nn.Module):
    """Cross-token router: [h_t@S, h_t@a] -> token t+1's routing distribution at target a."""

    def __init__(self, n_in: int, n_experts: int, hidden: int):
        super().__init__()
        self.lin = nn.Linear(n_in, n_experts, bias=True, dtype=torch.float32)
        nn.init.normal_(self.lin.weight, std=n_in**-0.5)
        nn.init.zeros_(self.lin.bias)
        self.mlp = nn.Sequential(
            nn.Linear(n_in, hidden, dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden, n_experts, dtype=torch.float32),
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, *states: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s.float() for s in states], dim=-1)
        return self.lin(x) + self.mlp(x)


def n_in_blocks(feats: str, lag: int, target_idx: int) -> int:
    if feats == "full":
        return 3 if (lag > 0 and target_idx >= lag) else 2
    return 2 if (lag > 0 and target_idx >= lag) else 1


def parse_int_list(spec: str) -> List[int]:
    if not spec or not spec.strip():
        return []
    return [int(x) for x in spec.replace(",", " ").split() if x.strip()]


def build_variant_specs(
    family: str,
    lags_str: str,
    lin_lags_str: str,
    hidden: int,
    feats: str,
) -> Dict[str, Tuple[str, int, int]]:
    """Build {variant_name: (feats, lag, hidden)} dict."""
    default_lags = {
        "qwen4_moe": [1, 2, 3, 4],
        "inkling2_loop": [1, 2, 4, 8],
        "qwen4_exp": [4],
        "deepseek_v41": [1, 2, 4, 6, 8],
    }
    default_lin = {
        "qwen4_moe": [1, 2, 3, 4],
        "inkling2_loop": [2, 4],
        "qwen4_exp": [],
        "deepseek_v41": [2, 4, 6, 8],
    }
    lags = parse_int_list(lags_str) if lags_str.strip() else default_lags[family]
    lin_lags = parse_int_list(lin_lags_str) if lin_lags_str.strip() != "default" else default_lin[family]
    hid = hidden if hidden > 0 else (1024 if family == "qwen4_exp" else 512)

    specs: Dict[str, Tuple[str, int, int]] = {}
    for k in lags:
        specs[f"{feats}_k{k}_h{hid}"] = (feats, k, hid)
    for k in lin_lags:
        specs[f"lin_k{k}"] = ("full", k, 0)
    if not specs:
        raise ValueError("No router variants configured; pass --lags or --lin-lags.")
    return specs


# ---------------------------------------------------------------- distillation target (standard + DMG2 sticky co-distill)
@torch.no_grad()
def compute_distill_target(
    router_logits: torch.Tensor,
    B: int,
    T: int,
    rule: str,
    topk: int,
    *,
    router_bias: Optional[torch.Tensor] = None,
    sticky_bias_row: Optional[torch.Tensor] = None,
    cache_slots: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute distillation target distribution, top-k indices, and renormalized weights.

    When sticky_bias_row ([E]) is provided from a DMG2 sidecar (--sticky-gates), simulates exact
    live-LRU occupancy matching Core::route so the prefetch router co-distills directly onto the
    sticky-routed expert distribution.

    Returns:
      tgt: [B*T, E] float32 probability distribution
      sel: [B*T, K] int64 target top-k expert indices
      wn:  [B*T, K] float32 renormalized weights summing to 1
    """
    NE = router_logits.shape[-1]
    lg_f = router_logits.detach().float()

    if sticky_bias_row is not None:
        lg_seq = lg_f.view(B, T, NE)
        eb_dev = router_bias.detach().float().to(lg_seq.device) if router_bias is not None else None
        sb_dev = sticky_bias_row.detach().float().to(lg_seq.device)
        occ, sticky_sel, _, _ = chf.simulate_live_lru_route(
            lg_seq, topk, cache_slots, cache_bias_row=sb_dev, rule=rule, router_bias=eb_dev
        )
        sel = sticky_sel.view(-1, topk)
        if rule == "softmax":
            sticky_scores = lg_seq + occ * sb_dev.view(1, 1, NE)
            tgt = F.softmax(sticky_scores, dim=-1).view(-1, NE)
            w_sel = tgt.gather(1, sel)
            wn = w_sel / w_sel.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            return tgt, sel, wn
        sc = chf.base_scores(lg_f, rule)
        w_sel = sc.gather(1, sel)
        wn = w_sel / w_sel.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        tgt = (
            torch.zeros((B * T, NE), dtype=torch.float32, device=lg_f.device)
            .scatter_(1, sel, 0.5 / topk)
            .scatter_add_(1, sel, 0.5 * wn)
        )
        return tgt, sel, wn

    if rule == "softmax":
        probs = F.softmax(lg_f, dim=-1)
        w_sel, sel = torch.topk(probs, topk, dim=-1)
        wn = w_sel / w_sel.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        return probs, sel, wn

    sc = chf.base_scores(lg_f, rule)
    sel_sc = sc + router_bias.detach().float().to(lg_f.device) if router_bias is not None else sc
    sel = sel_sc.topk(topk, dim=-1).indices
    w_sel = sc.gather(1, sel)
    wn = w_sel / w_sel.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    tgt = (
        torch.zeros((B * T, NE), dtype=torch.float32, device=lg_f.device)
        .scatter_(1, sel, 0.5 / topk)
        .scatter_add_(1, sel, 0.5 * wn)
    )
    return tgt, sel, wn


# ---------------------------------------------------------------- export (.npz + _fp16.npz + .safetensors)
def export_variant_artifacts(
    family: str,
    variant_name: str,
    feats: str,
    lag: int,
    hidden: int,
    tensors_f32: Dict[str, np.ndarray],
    export_dir: str,
    *,
    app_meta: Optional[Dict[str, Any]] = None,
    run_name: str = "",
    write_safetensors: bool = True,
    sticky_gates_path: str = "",
) -> Dict[str, Any]:
    """Write fp32 .npz, fp16 .npz, and (for feats=='full') canonical .safetensors router container."""
    os.makedirs(export_dir, exist_ok=True)
    prefix = chf.FAMILIES[family]["prefix"]
    base_name = f"{prefix}_router_{variant_name}"
    npz_f32 = os.path.join(export_dir, f"{base_name}.npz")
    npz_f16 = os.path.join(export_dir, f"{base_name}_fp16.npz")

    meta: Dict[str, np.ndarray] = {
        "__lag__": np.array(lag),
        "__feats__": np.array(feats),
        "__hidden__": np.array(hidden),
        "__variant__": np.array(variant_name),
    }
    if sticky_gates_path:
        meta["__sticky_gates__"] = np.array(os.path.basename(sticky_gates_path))
    if app_meta:
        for k, v in app_meta.items():
            meta[k] = np.array(v)

    def _save_npz(path: str, arrays: Dict[str, np.ndarray]) -> None:
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, **meta, **arrays)
        os.replace(tmp, path)

    _save_npz(npz_f32, tensors_f32)
    tensors_f16 = {k: v.astype(np.float16) for k, v in tensors_f32.items()}
    _save_npz(npz_f16, tensors_f16)

    info: Dict[str, Any] = {
        "npz": npz_f32,
        "fp16_npz": npz_f16,
        "bytes_f32": os.path.getsize(npz_f32),
        "bytes_f16": os.path.getsize(npz_f16),
    }

    if write_safetensors and feats == "full":
        form = "mlp" if hidden > 0 else "linear"
        rid = f"{form}_k{lag}" + (f"_h{hidden}" if hidden > 0 else "")
        st_path = os.path.join(export_dir, "routers", f"{rid}.safetensors")
        if os.path.exists(st_path):
            os.remove(st_path)
        st_sum = er.convert(family, export_dir, npz_f16, run=run_name or None)
        info["safetensors"] = st_sum["out"]
        info["bytes_st"] = st_sum["bytes"]
    return info


def export_xtok_artifacts(
    family: str,
    source_step: int,
    targets: Sequence[int],
    n_steps: int,
    hidden: int,
    tensors_f32: Dict[str, np.ndarray],
    export_dir: str,
    *,
    run_name: str = "",
    write_safetensors: bool = True,
) -> Dict[str, Any]:
    os.makedirs(export_dir, exist_ok=True)
    prefix = chf.FAMILIES[family]["prefix"]
    vname = f"xtok_s{source_step}"
    npz_f32 = os.path.join(export_dir, f"{prefix}_router_{vname}.npz")
    npz_f16 = os.path.join(export_dir, f"{prefix}_router_{vname}_fp16.npz")
    meta = {
        "__lag__": np.array(-1),
        "__feats__": np.array("xtok"),
        "__hidden__": np.array(hidden),
        "__variant__": np.array(vname),
        "__source_app__": np.array(source_step),
        "__source_layer__": np.array(source_step),
        "__targets__": np.array(list(targets)),
        "__n_apps__": np.array(n_steps),
    }
    for path, arr in ((npz_f32, tensors_f32), (npz_f16, {k: v.astype(np.float16) for k, v in tensors_f32.items()})):
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, **meta, **arr)
        os.replace(tmp, path)
    info: Dict[str, Any] = {"npz": npz_f32, "fp16_npz": npz_f16}
    if write_safetensors:
        st_out = os.path.join(export_dir, "routers", f"xtok_s{source_step}_h{hidden}.safetensors")
        if os.path.exists(st_out):
            os.remove(st_out)
        st_sum = er.convert_xtok(npz_f16, st_out, run=run_name or "train_prefetch_router", family=family, steps=n_steps)
        info["safetensors"] = st_sum["out"]
        info["bytes_st"] = st_sum["bytes"]
    return info


# ---------------------------------------------------------------- LR schedule & logging
def lr_at(step: int, total_steps: int, base_lr: float, warmup: int, rewarm_from: Optional[int] = None, rewarm: int = 100) -> float:
    if step < warmup:
        lr = base_lr * min(1.0, (step + 1) / max(1, warmup))
    else:
        prog = (step - warmup) / max(1, total_steps - warmup)
        lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    if rewarm_from is not None and step - rewarm_from < rewarm:
        lr *= (step - rewarm_from + 1) / max(1, rewarm)
    return lr


def log_json(tag: str, **kw: Any) -> None:
    print(tag + " " + json.dumps(kw), flush=True)


# ---------------------------------------------------------------- standard trainer (all 4 families)
def run_standard(args: argparse.Namespace) -> int:
    t00 = time.time()
    fam = args.family
    fcfg = chf.FAMILIES[fam]
    rule = fcfg["rule"]
    model_ref = args.model_dir or args.model or fcfg["default_repo"]
    run_name = args.run or f"{fcfg['prefix']}_router"
    run_dir = args.run_dir or os.path.join("runs", run_name)
    export_dir = args.export_dir or os.path.join(run_dir, "export")
    os.makedirs(run_dir, exist_ok=True)

    if args.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    hf_token = None
    try:
        from huggingface_hub import get_token

        hf_token = get_token()
    except Exception:
        pass

    log_json("START", family=fam, model=model_ref, run=run_name, run_dir=run_dir, n_gpu=n_gpu, sticky_gates=args.sticky_gates or None)

    # Load model & tokenizer via common_hf
    ds_bundle: Optional[chf.DeepSeekV41Bundle] = None
    ds_encoding_mod = None
    if fam == "deepseek_v41":
        ctx_embed: Dict[str, Any] = {}
        ds_bundle = chf.load_deepseek_v41(
            model_ref,
            batch_size=max(args.batch_size, args.eval_batch_size),
            seq_len=args.seq_len,
            tiny=False,
            engram_cpu=True,
            hf_cache=args.hf_cache or None,
            hf_token=hf_token,
            return_bundle=True,
            on_embed_cb=lambda h0: ctx_embed.__setitem__("emb", h0),
        )
        tok = ds_bundle.tok
        model = ds_bundle.model
        D = int(ds_bundle.margs.dim)
        NL = int(ds_bundle.margs.n_layers)
        NE = int(ds_bundle.margs.n_routed_experts)
        K = int(ds_bundle.margs.n_activated_experts)
        vocab_size = int(ds_bundle.margs.vocab_size)
        in_dev = ds_bundle.in_dev
        blocks = ds_bundle.blocks
        app_layer = list(range(NL))
        app_pass = [-1] * NL
        app_meta: Optional[Dict[str, Any]] = None
        enc_dir = os.path.join(model_ref, "encoding") if os.path.isdir(model_ref) else ""
        if enc_dir and os.path.isdir(enc_dir):
            sys.path.insert(0, enc_dir)
            try:
                import encoding as ds_encoding_mod  # type: ignore
            except Exception:
                ds_encoding_mod = None
    else:
        tok, model = chf.load_hf_model_and_tok(
            fam,
            model_ref,
            use_kernels=False,
            offload=True if args.offload else None,
        )
        cfg = getattr(model.config, "text_config", model.config)
        D = int(cfg.hidden_size)
        NL = int(cfg.num_hidden_layers)
        NE = int(getattr(cfg, "num_experts", getattr(cfg, "n_routed_experts", fcfg["experts"])))
        K = int(getattr(cfg, "num_experts_per_tok", fcfg["topk"]))
        vocab_size = int(cfg.vocab_size)
        in_dev = model.get_input_embeddings().weight.device
        if in_dev.type == "meta":
            in_dev = torch.device("cuda:0" if n_gpu > 0 else "cpu")
        blocks = [layer.mlp for layer in model.model.layers]
        if fam == "inkling2_loop":
            ls = int(cfg.loop_layer_index_start)
            le = int(cfg.loop_layer_index_end)
            n_passes = int(cfg.loop_num_passes)
            app_layer = list(range(ls)) + list(range(ls, le)) * n_passes + list(range(le, NL))
            app_pass = [-1] * ls + [p for p in range(n_passes) for _ in range(le - ls)] + [-1] * (NL - le)
            app_meta = {
                "__n_apps__": len(app_layer),
                "__app_layer__": app_layer,
                "__app_pass__": app_pass,
                "__router_of_app__": list(range(len(app_layer))),
                "__shared__": False,
                "__pp__": False,
                "__loop__": [ls, le, n_passes],
            }
        else:
            app_layer = list(range(NL))
            app_pass = [-1] * NL
            app_meta = None

    NA = len(app_layer)
    slots = args.cache_slots if args.cache_slots > 0 else max(K + 4, NE // 4)

    # Optional DMG2 sticky-gates co-distillation target
    sticky_bias_le: Optional[torch.Tensor] = None
    if args.sticky_gates:
        L_dmg, E_dmg, _H_dmg, _r_dmg, _fl_dmg, b_fp16 = chf.read_dmg2(args.sticky_gates)
        assert L_dmg == NL and E_dmg == NE, (
            f"DMG2 shape mismatch: got ({L_dmg}, {E_dmg}), expected ({NL}, {NE})"
        )
        sticky_bias_le = b_fp16.float()
        log_json("STICKY_GATES_LOADED", path=args.sticky_gates, shape=[L_dmg, E_dmg], cache_slots=slots)

    # Build/load 5-domain packed corpus
    parts = [p.strip() for p in args.parts.replace(",", " ").split() if p.strip()]
    data_dir = args.data_dir or os.path.join(run_dir, "data")
    evals, train_ids, data_meta = chf.build_multidomain_corpus(
        tok,
        fam,
        data_dir,
        parts=parts,
        seq_len=args.seq_len,
        train_tokens=args.train_tokens,
        n_held=args.n_held,
        hold_mod=args.hold_mod,
        seed=args.seed,
        data_synth=args.data_synth,
        vocab_size=vocab_size,
        repo=model_ref,
        work_dir=args.work_dir or None,
        hf_token=hf_token,
        ds_encoding_mod=ds_encoding_mod,
        readonly_data_dir=bool(args.data_dir),
    )
    log_json("DATA", eval_tokens={k: int(v.numel()) for k, v in evals.items()}, train_tokens=int(train_ids.numel()))
    if args.data_only:
        return 0

    # Router variants & devices
    variant_specs = build_variant_specs(fam, args.lags, args.lin_lags, args.hidden, args.feats)
    names = list(variant_specs.keys())
    max_lag = max(k for _, k, _ in variant_specs.values())

    xtok_sources = parse_int_list(args.xtok_sources)
    xtok_targets = parse_int_list(args.xtok_targets) if xtok_sources else []
    xtok_names = [f"xtok_s{s}" for s in xtok_sources]
    xtok_at = {f"xtok_s{s}": s for s in xtok_sources}
    xtok_keep = set(xtok_targets)

    # Assign router variants across visible GPUs by parameter count
    rdev: Dict[str, str] = {}
    if n_gpu == 0:
        rdev = {n: "cpu" for n in names}
        xdev = "cpu"
    else:
        load = [0] * n_gpu
        for n in names:
            f, k, H = variant_specs[n]
            est = sum(n_in_blocks(f, k, a) * D * (NE + H) for a in range(NA))
            g = min(range(n_gpu), key=lambda i: load[i])
            rdev[n] = f"cuda:{g}"
            load[g] += est
        xdev = f"cuda:{n_gpu - 1}"

    rout: Dict[str, nn.ModuleList] = {}
    opt: Dict[str, List[torch.optim.Optimizer]] = {}
    for n in names:
        f, k, H = variant_specs[n]
        torch.manual_seed(args.seed * 1000 + zlib.crc32(n.encode()) % 1000)
        rout[n] = nn.ModuleList([LagRouter(D, NE, n_in_blocks(f, k, a), H) for a in range(NA)]).to(rdev[n])
        opt[n] = [
            torch.optim.AdamW(rout[n][a].parameters(), lr=args.lr, weight_decay=0.0, fused=(rdev[n] != "cpu"))
            for a in range(NA)
        ]

    xr: Dict[str, nn.ModuleList] = {}
    xopt: Dict[str, List[torch.optim.Optimizer]] = {}
    for xn in xtok_names:
        torch.manual_seed(args.seed * 1000 + zlib.crc32(xn.encode()) % 1000)
        xr[xn] = nn.ModuleList([XRouter(2 * D, NE, args.xtok_hidden) for _ in xtok_targets]).to(xdev)
        xopt[xn] = [
            torch.optim.AdamW(m_.parameters(), lr=args.lr, weight_decay=0.0, fused=(xdev != "cpu"))
            for m_ in xr[xn]
        ]

    k_list = tuple(sorted({K, max(K + 4, 12), max(K + 8, 16)}))
    ctx: Dict[str, Any] = {"rule": "orig", "emb": None, "hs": [], "fc": {}, "app": 0, "xp": {}}

    def fc(dev: str) -> Dict[Any, torch.Tensor]:
        return ctx["fc"].setdefault(dev, {})

    def emb_on(dev: str) -> torch.Tensor:
        c = fc(dev)
        if "emb" not in c:
            c["emb"] = ctx["emb"].to(dev, non_blocking=True)
        return c["emb"]

    def feat_on(dev: str, a: int) -> torch.Tensor:
        c = fc(dev)
        if a not in c:
            c[a] = ctx["hs"][a].to(dev, non_blocking=True)
        return c[a]

    def prev_on(dev: str, a: int) -> torch.Tensor:
        c = fc(dev)
        key = ("prev", a)
        if key not in c:
            h = feat_on(dev, a)
            c[key] = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        return c[key]

    def on_dev(dev: str, key: Any, t: torch.Tensor) -> torch.Tensor:
        c = fc(dev)
        if key not in c:
            c[key] = t.to(dev, non_blocking=True)
        return c[key]

    def router_logits_of(n: str, a: int) -> torch.Tensor:
        f, k, _ = variant_specs[n]
        dev = rdev[n]
        e = emb_on(dev)
        st: List[torch.Tensor] = []
        if f == "full":
            st.append(prev_on(dev, a).reshape(-1, D))
        if k > 0 and a >= k:
            st.append(feat_on(dev, a - k).reshape(-1, D))
        return rout[n][a](e.reshape(-1, D), *st)

    def gc_feats(a: int) -> None:
        for c in ctx["fc"].values():
            for q in [q for q in c if (isinstance(q, int) and q < a - max_lag) or (isinstance(q, tuple) and q[1] <= a)]:
                del c[q]
        drop = a - max_lag - 1
        if drop >= 0 and drop not in xtok_keep:
            ctx["hs"][drop] = None

    def xtok_step(a: int) -> None:
        for xn in xtok_names:
            if xtok_at[xn] != a:
                continue
            for it, tg in enumerate(xtok_targets):
                p_, sel_ = ctx["xp"][tg]
                B_, T_ = ctx["hs"][tg].shape[:2]
                p_next = p_.view(B_, T_, NE)[:, 1:].reshape(-1, NE).to(xdev)
                sel_next = sel_.view(B_, T_, K)[:, 1:].reshape(-1, K).to(xdev)
                h_src = ctx["hs"][a][:, :-1].reshape(-1, D).to(xdev)
                h_tgt = ctx["hs"][tg][:, :-1].reshape(-1, D).to(xdev)
                with torch.enable_grad():
                    z = xr[xn][it](h_src, h_tgt)
                    loss = F.kl_div(F.log_softmax(z, dim=-1), p_next, reduction="batchmean") / len(xtok_targets)
                    loss.backward()
                xopt[xn][it].step()
                xopt[xn][it].zero_grad(set_to_none=True)
                hit = torch.zeros((sel_next.shape[0], NE), dtype=torch.bool, device=xdev).scatter_(1, sel_next, True)
                ctx["xacc"][xn][0] += loss.detach()
                ctx["xacc"][xn][1] += hit.gather(1, z.detach().topk(K, dim=-1).indices).float().mean() / len(xtok_targets)

    @torch.no_grad()
    def xtok_recall(a: int) -> None:
        for xn in xtok_names:
            if xtok_at[xn] != a:
                continue
            r = ctx["xrec"][xn]
            for it, tg in enumerate(xtok_targets):
                p_, sel_ = ctx["xp"][tg]
                B_, T_ = ctx["hs"][tg].shape[:2]
                p_next = p_.view(B_, T_, NE)[:, 1:].reshape(-1, NE).to(xdev)
                sel_next = sel_.view(B_, T_, K)[:, 1:].reshape(-1, K).to(xdev)
                w_sel = p_next.gather(1, sel_next)
                wn_ = w_sel / w_sel.sum(-1, keepdim=True).clamp_min(1e-20)
                h_src = ctx["hs"][a][:, :-1].reshape(-1, D).to(xdev)
                h_tgt = ctx["hs"][tg][:, :-1].reshape(-1, D).to(xdev)
                z = xr[xn][it](h_src, h_tgt)
                top = z.topk(max(k_list), dim=-1).indices
                for ki, m in enumerate(k_list):
                    h_ = (sel_next[:, :, None] == top[:, None, :m]).any(-1)
                    r[it, ki, 0] += h_.float().mean(-1).sum()
                    r[it, ki, 1] += (wn_ * h_).sum()
                r[it, 0, 2] += sel_next.shape[0]
                r[it, 1, 2] += F.kl_div(F.log_softmax(z, dim=-1), p_next, reduction="sum")

    # Install non-invasive forward hooks on embed + MoE blocks so backbone computation stays 100% intact!
    handles = []
    if fam != "deepseek_v41":
        def _on_embed(_mod, _inp, out):
            ctx["emb"], ctx["hs"], ctx["fc"], ctx["app"], ctx["xp"] = out.detach(), [], {}, 0, {}

        handles.append(model.get_input_embeddings().register_forward_hook(_on_embed))

    def _make_moe_hook(phys_L: int, blk: nn.Module):
        def _hook(_mod, inp, _out):
            if ctx["rule"] == "orig":
                return
            hidden_states = inp[0].detach()
            B, T, _d = hidden_states.shape
            a = ctx["app"]
            ctx["app"] = a + 1
            if app_layer[a] != phys_L:
                raise RuntimeError(f"application order mismatch: step {a} hit layer {phys_L}, expected {app_layer[a]}")
            ctx["hs"].append(hidden_states)
            x_flat = hidden_states.reshape(-1, D)
            gate = blk.gate
            gw = chf.read_weight(gate)
            gt = float(getattr(gate, "gate_temp", 1.0))
            raw_lg = F.linear(x_flat.float(), gw.to(x_flat.device).float()) / gt
            eb = getattr(gate, "e_score_correction_bias", None)
            if eb is None:
                eb = getattr(gate, "bias", None)
            if eb is not None and eb.device.type == "meta":
                eb = chf.read_weight(gate, "e_score_correction_bias" if hasattr(gate, "e_score_correction_bias") else "bias")
            sb_row = sticky_bias_le[phys_L] if sticky_bias_le is not None else None
            tgt, sel, wn = compute_distill_target(
                raw_lg, B, T, rule, K, router_bias=eb, sticky_bias_row=sb_row, cache_slots=slots
            )
            if xtok_names and a in xtok_keep:
                ctx["xp"][a] = (tgt, sel)

            if ctx["rule"] == "train":
                hit = torch.zeros((x_flat.shape[0], NE), dtype=torch.bool, device=x_flat.device).scatter_(1, sel, True)
                with torch.enable_grad():
                    for n in names:
                        dev = rdev[n]
                        z = router_logits_of(n, a)
                        loss = F.kl_div(F.log_softmax(z, dim=-1), on_dev(dev, ("tgt", a), tgt), reduction="batchmean") / NA
                        loss.backward()
                        opt[n][a].step()
                        opt[n][a].zero_grad(set_to_none=True)
                        ctx["acc"][n][0] += loss.detach()
                        ctx["acc"][n][1] += (
                            on_dev(dev, ("hit", a), hit).gather(1, z.detach().topk(K, dim=-1).indices).float().mean()
                        )
                if xtok_names:
                    xtok_step(a)
            elif ctx["rule"] == "recall":
                for n in names:
                    dev = rdev[n]
                    z = router_logits_of(n, a)
                    top = z.topk(max(k_list), dim=-1).indices
                    s_ = on_dev(dev, ("sel", a), sel)
                    w_ = on_dev(dev, ("wn", a), wn)
                    p_ = on_dev(dev, ("tgt", a), tgt)
                    r = ctx["rec"][n]
                    for ki, m in enumerate(k_list):
                        h_ = (s_[:, :, None] == top[:, None, :m]).any(-1)
                        r[ki, 0] += h_.float().mean(-1).sum()
                        r[ki, 1] += (w_ * h_).sum()
                    r[:, 2] += x_flat.shape[0]
                    r[0, 3] += F.kl_div(F.log_softmax(z, dim=-1), p_, reduction="sum")
                if xtok_names:
                    xtok_recall(a)
            gc_feats(a)

        return _hook

    for L, blk in enumerate(blocks):
        handles.append(blk.register_forward_hook(_make_moe_hook(L, blk)))

    def forward_decoder(xb: torch.Tensor) -> None:
        if fam == "deepseek_v41":
            assert ds_bundle is not None
            ctx["hs"], ctx["fc"], ctx["app"], ctx["xp"] = [], {}, 0, {}
            ctx_embed.clear()

            # Refresh emb right after ds_m.embed inside forward_backbone via on_embed_cb
            orig_cb = ds_bundle.forward_backbone
            ds_bundle.model.embed
            # Wrap via hook on ds_bundle.model.embed so ctx["emb"] is populated before layer 0 runs
            eh = ds_bundle.model.embed.register_forward_hook(
                lambda _m, _i, o: ctx.update(emb=o.detach(), hs=[], fc={}, app=0, xp={})
            )
            try:
                orig_cb(xb, return_logits=False)
            finally:
                eh.remove()
        else:
            model.model(input_ids=xb.to(in_dev), use_cache=False)

    @torch.no_grad()
    def eval_recall(n_windows: int, batch_sz: int) -> Dict[str, Any]:
        res: Dict[str, Any] = {n: {} for n in names}
        for d, data in evals.items():
            ctx["rule"] = "recall"
            ctx["rec"] = {n: torch.zeros((len(k_list), 4), dtype=torch.float64, device=rdev[n]) for n in names}
            if xtok_names:
                ctx["xrec"] = {
                    xn: torch.zeros((len(xtok_targets), len(k_list), 3), dtype=torch.float64, device=xdev)
                    for xn in xtok_names
                }
            n_use = min(n_windows, len(data))
            for i in range(0, n_use, batch_sz):
                forward_decoder(data[i : min(i + batch_sz, n_use)].long())
            ctx["rule"] = "orig"
            for n in names:
                r = ctx["rec"][n].cpu().numpy()
                res[n][d] = {
                    **{f"r{m}": round(float(r[ki, 0] / max(1.0, r[ki, 2])), 5) for ki, m in enumerate(k_list)},
                    **{f"w{m}": round(float(r[ki, 1] / max(1.0, r[ki, 2])), 5) for ki, m in enumerate(k_list)},
                    "kl": round(float(r[0, 3] / max(1.0, r[0, 2])), 5),
                }
            for xn in xtok_names:
                rx = ctx["xrec"][xn].cpu().numpy()
                nn_ = rx[:, 0, 2].sum()
                res.setdefault(xn, {})[d] = {
                    **{f"r{m}": round(float(rx[:, ki, 0].sum() / max(1.0, nn_)), 5) for ki, m in enumerate(k_list)},
                    "kl": round(float(rx[:, 1, 2].sum() / max(1.0, nn_)), 5),
                }
        return res

    # Checkpoint load / save
    steps = max(1, len(train_ids) // args.batch_size)
    if args.max_steps > 0:
        steps = min(steps, args.max_steps)
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    res_path = os.path.join(run_dir, "results.json")
    tkey = {
        "family": fam,
        "variants": names,
        "xtok": xtok_names,
        "steps": steps,
        "batch": args.batch_size,
        "seq": args.seq_len,
        "lr": args.lr,
        "seed": args.seed,
        "sticky_gates": os.path.basename(args.sticky_gates) if args.sticky_gates else "",
    }

    curve: List[Dict[str, Any]] = []
    start_step = 0
    had_opt = False
    if os.path.exists(ckpt_path):
        try:
            blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if blob.get("key") == tkey:
                for n in names:
                    rout[n].load_state_dict(blob["state"][n])
                for xn in xtok_names:
                    xr[xn].load_state_dict(blob["xstate"][xn])
                if "opt" in blob:
                    for n in names:
                        for o, s in zip(opt[n], blob["opt"][n]):
                            o.load_state_dict(s)
                    had_opt = True
                start_step = int(blob["step"])
                curve = blob.get("curve", [])
                log_json("RESUMED", step=start_step, had_opt=had_opt)
        except Exception as exc:
            log_json("CKPT_SKIP", error=repr(exc)[:200])

    def save_ckpt(step_idx: int) -> None:
        blob: Dict[str, Any] = {
            "key": tkey,
            "step": step_idx,
            "state": {n: {k: v.detach().cpu() for k, v in rout[n].state_dict().items()} for n in names},
            "xstate": {xn: {k: v.detach().cpu() for k, v in xr[xn].state_dict().items()} for xn in xtok_names},
            "curve": curve,
        }
        if args.ckpt_opt:
            blob["opt"] = {n: [o.state_dict() for o in opt[n]] for n in names}
        tmp = ckpt_path + ".tmp"
        torch.save(blob, tmp)
        os.replace(tmp, ckpt_path)
        log_json("CKPT", step=step_idx, mb=round(os.path.getsize(ckpt_path) / 1e6, 1))

    # Training loop
    rewarm = None if (start_step == 0 or had_opt) else start_step
    t_tr0 = time.time()
    tok_done = 0
    ev_s = 0.0

    def new_acc():
        if xtok_names:
            ctx["xacc"] = {xn: [torch.zeros((), device=xdev), torch.zeros((), device=xdev)] for xn in xtok_names}
        return {n: [torch.zeros((), device=rdev[n]), torch.zeros((), device=rdev[n])] for n in names}

    ctx["acc"], n_acc = new_acc(), 0
    try:
        for step in range(start_step, steps):
            lr_now = lr_at(step, steps, args.lr, args.warmup, rewarm_from=rewarm)
            for n in names:
                for o in opt[n]:
                    for g in o.param_groups:
                        g["lr"] = lr_now
            for xn in xtok_names:
                for o in xopt[xn]:
                    for g in o.param_groups:
                        g["lr"] = lr_now

            xb = train_ids[step * args.batch_size : (step + 1) * args.batch_size].long()
            ctx["rule"] = "train"
            with torch.no_grad():
                forward_decoder(xb)
            ctx["rule"] = "orig"
            n_acc += 1
            tok_done += int(xb.numel())

            do_eval = (step + 1) % args.eval_every == 0 or (step + 1) == steps
            if (step + 1) % args.log_every == 0 or do_eval:
                el = time.time() - t_tr0 - ev_s
                rec: Dict[str, Any] = {
                    "step": step + 1,
                    "tokens": (step + 1) * args.batch_size * args.seq_len,
                    "lr": lr_now,
                    "tok_per_s": round(tok_done / max(el, 1e-9)),
                    "train": {
                        n: {
                            "kl_sum": round(float(a[0]) / n_acc, 5),
                            f"recall{K}": round(float(a[1]) / n_acc / NA, 4),
                        }
                        for n, a in ctx["acc"].items()
                    },
                }
                if xtok_names:
                    rec["train_x"] = {
                        xn: {"kl_sum": round(float(a[0]) / n_acc, 5), f"recall{K}": round(float(a[1]) / n_acc, 4)}
                        for xn, a in ctx["xacc"].items()
                    }
                ctx["acc"], n_acc = new_acc(), 0
                if do_eval:
                    te = time.time()
                    rec["heldout"] = eval_recall(args.recall_windows, args.eval_batch_size)
                    ev_s += time.time() - te
                curve.append(rec)
                log_json("STEP", **{k: v for k, v in rec.items() if k != "heldout"})

            if (GOT_SIGTERM or (args.ckpt_every > 0 and (step + 1) % args.ckpt_every == 0)) and (step + 1) < steps:
                save_ckpt(step + 1)
                if GOT_SIGTERM:
                    return 143

        save_ckpt(steps)
        opt.clear()
        xopt.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Export all variants (.npz, _fp16.npz, and .safetensors container)
        exports: Dict[str, Any] = {}
        for n in names:
            f, k, H = variant_specs[n]
            tensors = {
                f"{a}.{kk}": v.detach().float().cpu().numpy()
                for a in range(NA)
                for kk, v in rout[n][a].state_dict().items()
            }
            exports[n] = export_variant_artifacts(
                fam,
                n,
                f,
                k,
                H,
                tensors,
                export_dir,
                app_meta=app_meta,
                run_name=run_name,
                write_safetensors=args.export_safetensors,
                sticky_gates_path=args.sticky_gates,
            )
        for xn in xtok_names:
            src_step = xtok_at[xn]
            tensors = {
                f"{it}.{kk}": v.detach().float().cpu().numpy()
                for it in range(len(xtok_targets))
                for kk, v in xr[xn][it].state_dict().items()
            }
            exports[xn] = export_xtok_artifacts(
                fam,
                src_step,
                xtok_targets,
                NA,
                args.xtok_hidden,
                tensors,
                export_dir,
                run_name=run_name,
                write_safetensors=args.export_safetensors,
            )

        heldout_final = eval_recall(args.n_held, args.eval_batch_size)
        out = {
            "family": fam,
            "model": model_ref,
            "run": run_name,
            "sticky_gates": args.sticky_gates or None,
            "layers": NL,
            "steps": NA,
            "experts": NE,
            "topk": K,
            "hidden": D,
            "variants": {n: {"feats": f, "lag": k, "hidden": H} for n, (f, k, H) in variant_specs.items()},
            "data": data_meta,
            "curve": curve,
            "heldout_final": heldout_final,
            "export": exports,
            "total_s": round(time.time() - t00, 1),
        }
        chf.write_with_quota_fallback(res_path, lambda p: json.dump(out, open(p, "w", encoding="utf-8"), indent=2))
        log_json("PREFETCH_ROUTER_DONE", results=res_path, exports={k: v.get("safetensors") or v["npz"] for k, v in exports.items()})
    finally:
        for h in handles:
            h.remove()
    return 0


# ---------------------------------------------------------------- pipeline-parallel trainer (--pp, deepseek_v41)
def _pp_boundary_spec(boundary_rank: int, l_per_rank: int, nl: int, max_lag: int, margs: Any) -> Optional[Dict[str, Any]]:
    next_L = (boundary_rank + 1) * l_per_rank
    if next_L >= nl:
        return None
    ratio = margs.compress_ratios[next_L]
    need_kv = ratio > 0 and (next_L not in margs.kv_source_layers)
    need_topk = ratio > 0 and (next_L not in margs.index_source_layers)
    need_cand = 0 <= margs.candidate_source_layer < next_L and any(L >= next_L for L in margs.index_source_layers)
    return {
        "n_hist": min(max_lag, next_L),
        "ratio": ratio,
        "need_kv": need_kv,
        "need_topk": need_topk,
        "need_cand": need_cand,
    }


def _pp_p2p_exchange(send_list, recv_list, rank: int, world_size: int, use_gpu: bool) -> None:
    if world_size == 1:
        return
    if use_gpu:
        ops = []
        if send_list is not None:
            for t in send_list:
                ops.append(dist.P2POp(dist.isend, t.contiguous(), rank + 1))
        if recv_list is not None:
            for t in recv_list:
                ops.append(dist.P2POp(dist.irecv, t, rank - 1))
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
    else:
        if rank % 2 == 0:
            if send_list is not None:
                for t in send_list:
                    dist.send(t.contiguous(), dst=rank + 1)
            if recv_list is not None:
                for t in recv_list:
                    dist.recv(t, src=rank - 1)
        else:
            if recv_list is not None:
                for t in recv_list:
                    dist.recv(t, src=rank - 1)
            if send_list is not None:
                for t in send_list:
                    dist.send(t.contiguous(), dst=rank + 1)


def run_deepseek_pp(args: argparse.Namespace) -> int:
    """Multi-GPU zero-bubble pipeline-parallel trainer for deepseek_v41 (torchrun)."""
    if args.family != "deepseek_v41":
        raise SystemExit("--pp is supported for --family deepseek_v41")

    t00 = time.time()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_gpu = (not args.tiny) and torch.cuda.is_available()
    backend = "nccl" if use_gpu else "gloo"
    if use_gpu:
        torch.cuda.set_device(local_rank)
        dev = torch.device(f"cuda:{local_rank}")
        if args.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    else:
        dev = torch.device("cpu")

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend)
    is_first = rank == 0
    is_last = rank == world_size - 1

    fcfg = chf.FAMILIES["deepseek_v41"]
    model_ref = args.model_dir or args.model or fcfg["default_repo"]
    run_name = args.run or "dsv41_r_pp"
    run_dir = args.run_dir or os.path.join("runs", run_name)
    export_dir = args.export_dir or os.path.join(run_dir, "export")
    os.makedirs(run_dir, exist_ok=True)

    if os.path.isdir(model_ref):
        src = model_ref
    else:
        from huggingface_hub import get_token, snapshot_download

        if is_first:
            src = snapshot_download(
                model_ref,
                cache_dir=args.hf_cache or None,
                token=get_token(),
                allow_patterns=["*.json", "*.py", "*.jinja", "*.txt", "LICENSE"] if args.tiny else None,
            )
        else:
            src = ""
        if world_size > 1:
            box = [src]
            dist.broadcast_object_list(box, src=0)
            src = box[0]

    tok, stage, ds_model, margs, _raw, _fast_exp = chf.load_deepseek_v41_stage(
        src,
        rank=rank,
        world_size=world_size,
        dev=dev,
        batch_size=max(args.batch_size, args.eval_batch_size),
        seq_len=args.seq_len,
        tiny=args.tiny,
        engram_cpu=True,
    )
    D = int(margs.dim)
    NL = int(margs.n_layers)
    NE = int(margs.n_routed_experts)
    K = int(margs.n_activated_experts)
    vocab_size = int(margs.vocab_size)
    l_per_rank = NL // world_size
    l0 = rank * l_per_rank
    l1 = l0 + l_per_rank
    slots = args.cache_slots if args.cache_slots > 0 else max(K + 4, NE // 4)

    sticky_bias_le: Optional[torch.Tensor] = None
    if args.sticky_gates:
        L_dmg, E_dmg, _, _, _, b_fp16 = chf.read_dmg2(args.sticky_gates)
        assert L_dmg == NL and E_dmg == NE, f"DMG2 shape mismatch: ({L_dmg}, {E_dmg}) vs ({NL}, {NE})"
        sticky_bias_le = b_fp16.float()

    variant_specs = build_variant_specs("deepseek_v41", args.lags, args.lin_lags, args.hidden, args.feats)
    names = list(variant_specs.keys())
    max_lag = max(k for _, k, _ in variant_specs.values())
    k_list = tuple(sorted({K, max(K + 4, 10), max(K + 6, 12), max(K + 10, 16)}))

    # Build/load cached data on rank 0 first, then barrier
    parts = [p.strip() for p in args.parts.replace(",", " ").split() if p.strip()]
    data_dir = args.data_dir or os.path.join(run_dir, "data")
    if is_first:
        evals, train_ids, data_meta = chf.build_multidomain_corpus(
            tok,
            "deepseek_v41",
            data_dir,
            parts=parts,
            seq_len=args.seq_len,
            train_tokens=args.train_tokens,
            n_held=args.n_held,
            hold_mod=args.hold_mod,
            seed=args.seed,
            data_synth=args.data_synth or args.tiny,
            vocab_size=vocab_size,
            repo=model_ref,
            readonly_data_dir=bool(args.data_dir),
        )
    if world_size > 1:
        dist.barrier()
    if not is_first:
        evals, train_ids, data_meta = chf.build_multidomain_corpus(
            tok,
            "deepseek_v41",
            data_dir,
            parts=parts,
            seq_len=args.seq_len,
            train_tokens=args.train_tokens,
            n_held=args.n_held,
            hold_mod=args.hold_mod,
            seed=args.seed,
            data_synth=args.data_synth or args.tiny,
            vocab_size=vocab_size,
            repo=model_ref,
            readonly_data_dir=True,
        )

    # Local routers [L0..L1-1] with exact RNG parity across ranks
    rout: Dict[str, nn.ModuleList] = {}
    opt: Dict[str, List[torch.optim.Optimizer]] = {}
    with ds_model.set_dtype(torch.float32):
        for n in names:
            f, k, H = variant_specs[n]
            torch.manual_seed(args.seed * 1000 + zlib.crc32(n.encode()) % 1000)
            local_mods = []
            for L in range(NL):
                mod = LagRouter(D, NE, n_in_blocks(f, k, L), H)
                if l0 <= L < l1:
                    local_mods.append(mod.to(dev))
            rout[n] = nn.ModuleList(local_mods)
            opt[n] = [torch.optim.AdamW(m_.parameters(), lr=args.lr, weight_decay=0.0, fused=use_gpu) for m_ in rout[n]]

    in_spec = _pp_boundary_spec(rank - 1, l_per_rank, NL, max_lag, margs) if rank > 0 else None
    out_spec = _pp_boundary_spec(rank, l_per_rank, NL, max_lag, margs) if rank < world_size - 1 else None

    ctx: Dict[str, Any] = {"rule": "orig", "emb": None, "hs_map": {}, "prev_cache": {}}

    def prev_of(L: int) -> torch.Tensor:
        if L not in ctx["prev_cache"]:
            h = ctx["hs_map"][L]
            ctx["prev_cache"][L] = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        return ctx["prev_cache"][L]

    def scores_of(n: str, L: int, local_idx: int) -> torch.Tensor:
        f, k, _ = variant_specs[n]
        st: List[torch.Tensor] = []
        if f == "full":
            st.append(prev_of(L).reshape(-1, D))
        if k > 0 and L >= k:
            st.append(ctx["hs_map"][L - k].reshape(-1, D))
        return rout[n][local_idx](ctx["emb"].reshape(-1, D), *st)

    # Register local MoE forward hooks
    handles = []
    for li, layer in enumerate(stage.layers):
        L = l0 + li

        def _make_local_hook(phys_L: int, local_idx: int, blk: nn.Module):
            def _hook(_mod, inp, _out):
                if ctx["rule"] == "orig":
                    return
                hidden_states = inp[0].detach()
                B, T, _d = hidden_states.shape
                ctx["hs_map"][phys_L] = hidden_states
                x_flat = hidden_states.reshape(-1, D)
                g = blk.gate
                raw_lg = F.linear(x_flat.float(), g.weight.float()) / float(getattr(g, "gate_temp", 1.0))
                sb_row = sticky_bias_le[phys_L] if sticky_bias_le is not None else None
                tgt, sel, wn = compute_distill_target(
                    raw_lg, B, T, "sqrtsoftplus", K, router_bias=g.bias, sticky_bias_row=sb_row, cache_slots=slots
                )
                if ctx["rule"] == "train":
                    hit = torch.zeros((x_flat.shape[0], NE), dtype=torch.bool, device=dev).scatter_(1, sel, True)
                    with torch.enable_grad():
                        for vi, n in enumerate(names):
                            z = scores_of(n, phys_L, local_idx)
                            loss = F.kl_div(F.log_softmax(z, dim=-1), tgt, reduction="batchmean") / NL
                            loss.backward()
                            opt[n][local_idx].step()
                            opt[n][local_idx].zero_grad(set_to_none=True)
                            ctx["m_step"][vi, 0] += loss.detach().double()
                            ctx["m_step"][vi, 1] += hit.gather(1, z.detach().topk(K, dim=-1).indices).float().mean().double()
                elif ctx["rule"] == "recall":
                    for vi, n in enumerate(names):
                        z = scores_of(n, phys_L, local_idx)
                        top = z.topk(max(k_list), dim=-1).indices
                        for ki, m in enumerate(k_list):
                            h_ = (sel[:, :, None] == top[:, None, :m]).any(-1)
                            ctx["r_step"][vi, ki, 0] += h_.float().mean(-1).sum().double()
                            ctx["r_step"][vi, ki, 1] += (wn * h_).sum().double()
                        ctx["r_step"][vi, :, 2] += x_flat.shape[0]
                ctx["prev_cache"].pop(phys_L, None)

            return _hook

        handles.append(layer.ffn.register_forward_hook(_make_local_hook(L, li, layer.ffn)))

    def alloc_recv(b: int, T: int, mode: str) -> List[torch.Tensor]:
        assert in_spec is not None
        buf = [
            torch.empty((b, T, margs.hc_mult, D), dtype=torch.bfloat16, device=dev),
            torch.empty((b, T, margs.hc_mult), dtype=torch.float32, device=dev),
            torch.empty((b, T, D), dtype=torch.bfloat16, device=dev),
            torch.empty((in_spec["n_hist"], b, T, D), dtype=torch.bfloat16, device=dev),
        ]
        if in_spec["need_kv"]:
            clen = T // in_spec["ratio"]
            buf.append(torch.empty((b, clen, margs.head_dim), dtype=torch.bfloat16, device=dev))
            buf.append(torch.empty((b, clen, margs.index_head_dim), dtype=torch.bfloat16, device=dev))
        if in_spec["need_topk"]:
            clen = T // in_spec["ratio"]
            buf.append(torch.empty((b, T, min(margs.index_topk, clen)), dtype=torch.int32, device=dev))
        if in_spec["need_cand"]:
            clen = T // in_spec["ratio"]
            buf.append(torch.empty((b, T, clen), dtype=torch.uint8, device=dev))
        if mode == "train":
            buf.append(torch.empty((len(names), 2), dtype=torch.float64, device=dev))
        elif mode == "recall":
            buf.append(torch.empty((len(names), len(k_list), 3), dtype=torch.float64, device=dev))
        return buf

    def pack_send(h, pre_mix, emb, hs_map, sa, metric, b: int, T: int) -> List[torch.Tensor]:
        assert out_spec is not None
        n_hist = out_spec["n_hist"]
        hs_win = torch.stack([hs_map[j] for j in range(l1 - n_hist, l1)], dim=0)
        buf = [h, pre_mix, emb, hs_win]
        if out_spec["need_kv"]:
            clen = T // out_spec["ratio"]
            buf.append(sa.compress_kv[:b, :clen].contiguous())
            buf.append(sa.index_k[:b, :clen].contiguous())
        if out_spec["need_topk"]:
            buf.append(sa.topk_idxs.contiguous())
        if out_spec["need_cand"]:
            buf.append(sa.candidates.to(torch.uint8).contiguous())
        if metric is not None:
            buf.append(metric)
        return buf

    def unpack_recv(buf: List[torch.Tensor], mode: str):
        assert in_spec is not None
        h, pre_mix, emb, hs_win = buf[0], buf[1], buf[2], buf[3]
        idx = 4
        hs_map = {l0 - in_spec["n_hist"] + i: hs_win[i] for i in range(in_spec["n_hist"])}
        sa = ds_model.shared_attn
        sa.compress_kv = sa.index_k = sa.topk_idxs = sa.candidates = None
        if in_spec["need_kv"]:
            sa.compress_kv, sa.index_k = buf[idx], buf[idx + 1]
            idx += 2
        if in_spec["need_topk"]:
            sa.topk_idxs = buf[idx]
            idx += 1
        if in_spec["need_cand"]:
            sa.candidates = buf[idx].bool()
            idx += 1
        metric = buf[idx] if mode in ("train", "recall") else None
        return h, pre_mix, emb, hs_map, metric

    def run_stage_step(xb_cpu: torch.Tensor, in_buf, mode: str, step_lr: Optional[float] = None):
        b, T = xb_cpu.shape
        if mode == "train" and step_lr is not None:
            for n in names:
                for o in opt[n]:
                    for g in o.param_groups:
                        g["lr"] = step_lr
        with ds_model.set_dtype(torch.bfloat16), torch.no_grad():
            engram_hashes = stage.engram_hash(xb_cpu, 0, None) if stage.engram_hash is not None else None
            if is_first:
                ds_model.shared_attn.compress_kv = None
                ds_model.shared_attn.index_k = None
                ds_model.shared_attn.topk_idxs = None
                ds_model.shared_attn.candidates = None
                emb = stage.embed(xb_cpu.to(dev))
                h = emb.unsqueeze(2).repeat(1, 1, stage.hc_mult, 1)
                pre_mix = ds_model.make_identity_pre_mix(h, stage.hc_mult)
                hs_map: Dict[int, torch.Tensor] = {}
                if mode == "train":
                    metric = torch.zeros((len(names), 2), dtype=torch.float64, device=dev)
                elif mode == "recall":
                    metric = torch.zeros((len(names), len(k_list), 3), dtype=torch.float64, device=dev)
                else:
                    metric = None
            else:
                h, pre_mix, emb, hs_map, metric = unpack_recv(in_buf, mode)

            ctx["rule"], ctx["emb"], ctx["hs_map"], ctx["prev_cache"] = mode, emb, hs_map, {}
            if mode == "train":
                ctx["m_step"] = metric
            elif mode == "recall":
                ctx["r_step"] = metric

            for layer in stage.layers:
                if layer.engram is not None:
                    eh = engram_hashes[:, :, layer.engram.layer_hash_index, :]
                    h = layer.engram(h, eh, None)
                h, pre_mix = layer(h, 0, pre_mix, None)

            ctx["rule"] = "orig"
            ctx["prev_cache"].clear()
            if not is_last:
                out_buf = pack_send(h, pre_mix, emb, hs_map, ds_model.shared_attn, metric, b, T)
                hs_map.clear()
                return out_buf, None
            hs_map.clear()
            return None, metric

    def run_pipeline_batches(batches: List[Tuple[int, torch.Tensor]], mode: str, lr_fn=None, on_last=None):
        n_b = len(batches)
        if n_b == 0:
            return
        pending_send = None
        for tick in range(n_b + world_size - 1):
            my_i = tick - rank
            will_run = 0 <= my_i < n_b
            in_buf = None
            if will_run and not is_first:
                b_cur, t_cur = batches[my_i][1].shape
                in_buf = alloc_recv(b_cur, t_cur, mode)
            _pp_p2p_exchange(pending_send, in_buf, rank, world_size, use_gpu)
            pending_send = None
            if will_run:
                tag, xb = batches[my_i]
                lr_val = lr_fn(tag) if (lr_fn is not None and mode == "train") else None
                out_buf, metric = run_stage_step(xb, in_buf, mode, step_lr=lr_val)
                if not is_last:
                    pending_send = out_buf
                elif on_last is not None:
                    on_last(tag, xb, metric)
        if pending_send is not None:
            _pp_p2p_exchange(pending_send, None, rank, world_size, use_gpu)

    steps = max(1, len(train_ids) // args.batch_size)
    if args.max_steps > 0:
        steps = min(steps, args.max_steps)

    try:
        chunk_sz = max(1, args.chunk_steps)
        cur = 0
        while cur < steps:
            end = min(steps, cur + chunk_sz)
            batches = [(s, train_ids[s * args.batch_size : (s + 1) * args.batch_size].long()) for s in range(cur, end)]
            last_metrics: List[Dict[str, Any]] = []

            def _on_last(s_idx: int, _xb, metric):
                if (s_idx + 1) % args.log_every == 0 or (s_idx + 1) == end:
                    arr = metric.cpu().numpy()
                    last_metrics.append(
                        {
                            "step": s_idx + 1,
                            "train": {
                                n: {"kl_sum": round(float(arr[vi, 0]), 5), f"recall{K}": round(float(arr[vi, 1]) / NL, 4)}
                                for vi, n in enumerate(names)
                            },
                        }
                    )

            run_pipeline_batches(
                batches,
                "train",
                lr_fn=lambda s: lr_at(s, steps, args.lr, args.warmup),
                on_last=_on_last,
            )
            cur = end
            if is_last and last_metrics:
                log_json("STEP_PP", **last_metrics[-1])

        # Parallel per-rank export -> rank 0 merges full 40-layer .npz, _fp16.npz, and .safetensors!
        os.makedirs(export_dir, exist_ok=True)
        exports: Dict[str, Any] = {}
        for n in names:
            f, k, H = variant_specs[n]
            part_p = os.path.join(export_dir, f".part_{n}_r{rank}.npz")
            local_arr = {
                f"{l0 + li}.{kk}": v.detach().float().cpu().numpy()
                for li in range(l_per_rank)
                for kk, v in rout[n][li].state_dict().items()
            }
            np.savez(part_p, **local_arr)
            if world_size > 1:
                dist.barrier()
            if is_first:
                merged: Dict[str, np.ndarray] = {}
                for r_i in range(world_size):
                    rp = os.path.join(export_dir, f".part_{n}_r{r_i}.npz")
                    with np.load(rp) as z:
                        for kk in z.files:
                            merged[kk] = z[kk]
                    os.remove(rp)
                exports[n] = export_variant_artifacts(
                    "deepseek_v41",
                    n,
                    f,
                    k,
                    H,
                    merged,
                    export_dir,
                    run_name=run_name,
                    write_safetensors=args.export_safetensors,
                    sticky_gates_path=args.sticky_gates,
                )
            if world_size > 1:
                dist.barrier()

        if is_first:
            out = {
                "family": "deepseek_v41",
                "pp_world_size": world_size,
                "model": model_ref,
                "run": run_name,
                "sticky_gates": args.sticky_gates or None,
                "export": exports,
                "total_s": round(time.time() - t00, 1),
            }
            res_path = os.path.join(run_dir, "results.json")
            with open(res_path, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=2)
            log_json("PREFETCH_ROUTER_PP_DONE", results=res_path, exports={k: v.get("safetensors") or v["npz"] for k, v in exports.items()})
    finally:
        for h in handles:
            h.remove()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()
    return 0


# ---------------------------------------------------------------- synthetic --tiny self-test across all 4 families
def run_tiny_selftest(args: argparse.Namespace) -> int:
    """CPU self-test verifying LagRouter, 5-domain packing, DMG2 sticky co-distillation, and .npz/.safetensors export."""
    torch.manual_seed(0)
    fams = list(chf.FAMILIES.keys()) if args.family in ("all", "") else [args.family]
    H, E, K, B, T = 64, 16, 4, 2, 16

    with tempfile.TemporaryDirectory(prefix="prefetch_router_tiny_") as td:
        for fam in fams:
            rule = chf.FAMILIES[fam]["rule"]
            nl = 4
            na = 6 if fam == "inkling2_loop" else nl
            app_layer = [0, 1, 2, 1, 2, 3] if fam == "inkling2_loop" else list(range(nl))
            app_pass = [-1, 0, 0, 1, 1, -1] if fam == "inkling2_loop" else [-1] * nl
            app_meta = (
                {
                    "__n_apps__": na,
                    "__app_layer__": app_layer,
                    "__app_pass__": app_pass,
                    "__router_of_app__": list(range(na)),
                    "__shared__": False,
                    "__pp__": False,
                    "__loop__": [1, 3, 2],
                }
                if fam == "inkling2_loop"
                else None
            )

            # 1) Verify 5-domain synthetic corpus packing
            evals, train_w, _ = chf.build_multidomain_corpus(
                None,
                fam,
                os.path.join(td, f"data_{fam}"),
                parts=("wiki", "web", "chat", "code", "agent"),
                seq_len=T,
                train_tokens=5 * 2 * T,
                n_held=2,
                data_synth=True,
                vocab_size=256,
            )
            assert set(evals.keys()) == {"wiki", "web", "chat", "code", "agent"}
            assert train_w.shape == (10, T)

            # 2) Write a synthetic DMG2 sidecar and verify co-distillation target path
            dmg2_path = os.path.join(td, f"{fam}.dmg2.bin")
            bias_le = torch.full((nl, E), 0.25 if rule == "softmax" else 0.08, dtype=torch.float32)
            chf.write_dmg2(dmg2_path, bias_le, rule)
            L2, E2, H2, _r2, fl2, b_read = chf.read_dmg2(dmg2_path)
            assert (L2, E2, H2, fl2) == (nl, E, 1, 2)

            # 3) Train LagRouter (lag=2, hidden=32) with DMG2 sticky co-distillation target
            lag, hid = 2, 32
            routers = nn.ModuleList([LagRouter(H, E, n_in_blocks("full", lag, a), hid) for a in range(na)])
            opts = [torch.optim.AdamW(m.parameters(), lr=3e-2) for m in routers]
            emb = torch.randn(B, T, H)
            hs = [torch.randn(B, T, H) for _ in range(na)]
            gates = [torch.randn(E, H) * 0.2 for _ in range(nl)]
            losses = []
            for _step in range(12):
                step_loss = 0.0
                for a in range(na):
                    phys_L = app_layer[a]
                    h_cur = hs[a]
                    h_prev = torch.cat([torch.zeros_like(h_cur[:, :1]), h_cur[:, :-1]], dim=1)
                    raw_lg = F.linear(h_cur.reshape(-1, H), gates[phys_L])
                    tgt, _sel, _wn = compute_distill_target(
                        raw_lg, B, T, rule, K, sticky_bias_row=b_read[phys_L].float(), cache_slots=6
                    )
                    st = [h_prev.reshape(-1, H)] + ([hs[a - lag].reshape(-1, H)] if a >= lag else [])
                    z = routers[a](emb.reshape(-1, H), *st)
                    loss = F.kl_div(F.log_softmax(z, dim=-1), tgt, reduction="batchmean") / na
                    opts[a].zero_grad()
                    loss.backward()
                    opts[a].step()
                    step_loss += float(loss.detach())
                losses.append(step_loss)
            assert losses[-1] < losses[0], f"{fam}: loss did not decrease ({losses[0]:.4f} -> {losses[-1]:.4f})"

            # 4) Export .npz, _fp16.npz, and .safetensors container & verify readback
            exp_dir = os.path.join(td, f"exp_{fam}")
            tensors = {
                f"{a}.{kk}": v.detach().float().cpu().numpy()
                for a in range(na)
                for kk, v in routers[a].state_dict().items()
            }
            exp_info = export_variant_artifacts(
                fam,
                f"full_k{lag}_h{hid}",
                "full",
                lag,
                hid,
                tensors,
                exp_dir,
                app_meta=app_meta,
                run_name=f"tiny_{fam}",
                write_safetensors=True,
                sticky_gates_path=dmg2_path,
            )
            assert os.path.exists(exp_info["npz"]) and os.path.exists(exp_info["fp16_npz"])
            assert os.path.exists(exp_info["safetensors"])
            _, hdr = er.st_header(exp_info["safetensors"])
            assert hdr["__metadata__"]["family"] == fam and hdr["__metadata__"]["lag"] == str(lag)
            print(
                f"TINY PREFETCH_ROUTER PASS {fam:14s}: loss {losses[0]:.4f} -> {losses[-1]:.4f} "
                f"(dmg2=ok, st={exp_info['bytes_st']}B)",
                flush=True,
            )
    print("PREFETCH_ROUTER_TINY_PASS", flush=True)
    return 0


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified MoE early prefetch router trainer across all 4 flagship families.")
    ap.add_argument("--family", default="qwen4_moe", choices=["all", "qwen4_moe", "inkling2_loop", "qwen4_exp", "deepseek_v41"])
    ap.add_argument("--model", default="", help="HuggingFace model ID (default: family's canonical release).")
    ap.add_argument("--model-dir", default="", help="Local snapshot directory instead of downloading from HuggingFace.")
    ap.add_argument("--run", default="", help="Run name.")
    ap.add_argument("--run-dir", default="", help="Output directory for data cache, checkpoints, and results.json.")
    ap.add_argument("--data-dir", default="", help="Read-only prebuilt 5-domain tokenized data cache.")
    ap.add_argument("--export-dir", default="", help="Directory for exported .npz and routers/*.safetensors.")
    ap.add_argument("--work-dir", default="", help="Scratch directory for dataset streams.")
    ap.add_argument("--hf-cache", default="", help="HuggingFace hub cache directory.")
    ap.add_argument("--pp", action="store_true", help="Enable multi-GPU zero-bubble pipeline-parallel mode (deepseek_v41 + torchrun).")
    ap.add_argument("--sticky-gates", default="", help="Optional DMG2 B_cache[L, E] sidecar for sticky co-distillation target.")
    ap.add_argument("--cache-slots", type=int, default=0, help="LRU slot count per layer for --sticky-gates rollouts (0=auto).")
    ap.add_argument("--lags", default="", help="Comma/space-separated MLP lags (empty=family default).")
    ap.add_argument("--lin-lags", default="default", help="Comma/space-separated linear lags (empty=none, 'default'=family default).")
    ap.add_argument("--hidden", type=int, default=0, help="MLP hidden width (0=family default: 512 or 1024 for qwen4_exp).")
    ap.add_argument("--feats", default="full", choices=["full", "nolast"])
    ap.add_argument("--xtok-sources", default="", help="Optional comma/space-separated cross-token source steps (e.g. '41 47').")
    ap.add_argument("--xtok-targets", default="0 1 2 3 4 5", help="Target steps for cross-token routers.")
    ap.add_argument("--xtok-hidden", type=int, default=512)
    ap.add_argument("--parts", default="wiki web chat code agent", help="5-domain corpus parts.")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--train-tokens", type=int, default=120_000_000)
    ap.add_argument("--n-held", type=int, default=64)
    ap.add_argument("--recall-windows", type=int, default=16)
    ap.add_argument("--hold-mod", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on training steps.")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--chunk-steps", type=int, default=250, help="Pipeline chunk steps when --pp is enabled.")
    ap.add_argument("--ckpt-opt", action="store_true", help="Include AdamW moments in ckpt.pt.")
    ap.add_argument("--offload", action="store_true", help="Force CPU layer offload for qwen4_exp.")
    ap.add_argument("--no-tf32", dest="tf32", action="store_false")
    ap.set_defaults(tf32=True)
    ap.add_argument("--no-safetensors", dest="export_safetensors", action="store_false")
    ap.set_defaults(export_safetensors=True)
    ap.add_argument("--data-only", action="store_true", help="Build/cache the 5-domain corpus and exit.")
    ap.add_argument("--data-synth", action="store_true", help="Use synthetic random token windows instead of HF datasets.")
    ap.add_argument("--tiny", action="store_true", help="Run CPU synthetic self-test across selected families.")
    return ap


def main() -> int:
    ap = build_argparser()
    args = ap.parse_args()
    if args.tiny:
        return run_tiny_selftest(args)
    if args.family == "all":
        raise SystemExit("Pass --family qwen4_moe|inkling2_loop|qwen4_exp|deepseek_v41 (or --tiny for self-test).")
    if args.pp:
        return run_deepseek_pp(args)
    return run_standard(args)


if __name__ == "__main__":
    raise SystemExit(main())
