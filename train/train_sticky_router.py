#!/usr/bin/env python3
"""DMG2 per-layer per-expert cache-sticky routing bias trainer across all 4 flagship families.

Freezes 100% of model weights (all experts, attention, embeddings, norms, and router gates)
and optimizes a compact per-layer, per-expert cache stickiness bias table B_cache[L, E]
(6–50 KB DMG2 sidecar) against differentiable live-LRU cache rollouts matching Core::route:
    L = KL(p_orig || p_sticky_lru) + lambda * E[miss | occ_lru] + reg * ||B_cache||^2

Exports a compact DMG2 binary sidecar (loaded automatically from derived/sticky.dmg2.bin or
via --sticky-gates / DMENG_STICKY_GATES in fast mode) and a JSON evaluation report.

Usage:
  python train/train_sticky_router.py --tiny
  python train/train_sticky_router.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B \
      --sensitivity-weight --out sticky_q4.dmg2.bin --report sticky_q4.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_hf import (  # noqa: E402
    DMG2_MAGIC,
    FAMILIES,
    base_scores,
    build_multidomain_corpus,
    find_router_modules,
    load_deepseek_v41,
    load_fineweb_edu_stream,
    load_hf_model_and_tok,
    read_dmg2,
    simulate_live_lru_route,
    write_dmg2,
    write_with_quota_fallback,
)


@dataclass
class StickyEval:
    kl_mean: float
    churn_before: float
    churn_after: float
    miss_rate_before: float
    miss_rate_after: float
    cache_slots: int


def _published_uniform_bias(nl: int, E: int, rule: str) -> torch.Tensor:
    """Published uniform depth-weighted cache stickiness matching include/dmeng/routing_policy.h."""
    beta = 0.15 if rule == "softmax" else 0.05
    b = torch.zeros((nl, E), dtype=torch.float32)
    for L in range(nl):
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
    B, _T, E = lg_seq.shape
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
            sc_all = base_scores(lg_seq, rule)
            if router_bias is not None:
                sc_all = sc_all + router_bias.float().view(1, 1, -1)
            p_ref_all = F.softmax(sc_all / tau, dim=-1).clamp_min(1e-8)

    sub_b = min(B, 16)
    occ_sub = None
    for s in range(steps):
        idx = (
            torch.randperm(B, device=lg_seq.device)[:sub_b]
            if B > sub_b
            else torch.arange(B, device=lg_seq.device)
        )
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
            sc = base_scores(lg_sub, rule)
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
                    scores = None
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
                    sc = base_scores(logits, rule)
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

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    cfg_meta = FAMILIES[args.family]
    E, K, H, rule = cfg_meta["experts"], cfg_meta["topk"], cfg_meta["hidden"], cfg_meta["rule"]
    print(f"[sticky-dmg2] loading {args.model} ({args.family}: E={E}, H={H}, K={K}, rule={rule})", flush=True)
    if args.family == "deepseek_v41":
        tok, _model, model_forward, routers, input_dev = load_deepseek_v41(
            args.model, batch_size=args.batch_size, seq_len=args.seq_len, prepare_fast_experts=False
        )
    else:
        tok, model = load_hf_model_and_tok(args.family, args.model, use_kernels=False)
        routers = find_router_modules(model, E, H)
        input_dev = model.get_input_embeddings().weight.device
        if input_dev.type == "meta":
            input_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model_forward = lambda ids: model(input_ids=ids, use_cache=False).logits  # noqa: E731
    nl = len(routers)
    if nl == 0:
        raise RuntimeError(f"no MoE router modules found in {args.model}")
    print(f"[sticky-dmg2] found {nl} MoE routers (first={routers[0][0]}, last={routers[-1][0]})", flush=True)

    if args.multidomain:
        data_dir = args.data_dir or os.path.join(os.path.dirname(os.path.abspath(args.out or "sticky.bin")), f"dmg2_data_{args.family}")
        n_held_per_part = max(8, (args.n_test + 4) // 5)
        evals_dict, tr_all, _ = build_multidomain_corpus(
            tok,
            args.family,
            data_dir=data_dir,
            seq_len=args.seq_len,
            train_tokens=max(args.n_train * args.seq_len, 2_000_000),
            n_held=n_held_per_part,
            seed=42,
        )
        train_ids = tr_all[: args.n_train].long()
        ev_parts = [evals_dict[k][:n_held_per_part].long() for k in sorted(evals_dict.keys()) if len(evals_dict[k]) > 0]
        test_ids = torch.cat(ev_parts, dim=0)[: args.n_test].long() if ev_parts else tr_all[args.n_train : args.n_train + args.n_test].long()
        print(f"[sticky-dmg2] 5-domain corpus ready: train={tuple(train_ids.shape)} test={tuple(test_ids.shape)}", flush=True)
    else:
        all_ids = load_fineweb_edu_stream(tok, args.n_train + args.n_test, args.seq_len)
        train_ids = all_ids[: args.n_train]
        test_ids = all_ids[args.n_train :]

    # Capture per-layer pre-sticky router logits on train_ids (plus offload-safe router bias)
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
                train_lg[idx].append(lg.detach().to(torch.bfloat16).view(B, T, E).cpu())
                if eb_list[idx] is None:
                    eb = getattr(module, "e_score_correction_bias", None)
                    if eb is None:
                        eb = getattr(module, "bias", None)
                    if eb is not None and eb.device.type != "meta":
                        eb_list[idx] = eb.detach().float().cpu().clone()

            return fn

        hooks.append(mod.register_forward_hook(make_cap(li)))

    with torch.inference_mode():
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if torch.cuda.is_available() else torch.no_grad()
        with amp_ctx:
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

    # Evaluate exact_base and published_uniform_fast under exact live-LRU hooks
    ev_exact = eval_full_model_dmg2(
        model_forward, routers, test_ids, base_logits_list, base_nll, None, K, slots, rule, args.batch_size, input_dev
    )
    b_pub = _published_uniform_bias(nl, E, rule)
    ev_pub = eval_full_model_dmg2(
        model_forward, routers, test_ids, base_logits_list, base_nll, b_pub, K, slots, rule, args.batch_size, input_dev
    )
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
    if args.sensitivity_weight:
        n_blocks = min(8, nl)
        beta_probe = 0.35 if rule == "softmax" else 0.12
        block_raw: List[float] = []
        for g in range(n_blocks):
            l0 = (g * nl) // n_blocks
            l1 = ((g + 1) * nl) // n_blocks
            b_probe = torch.zeros((nl, E), dtype=torch.float32)
            b_probe[l0:l1, :] = beta_probe
            ev_g = eval_full_model_dmg2(
                model_forward, routers, test_ids, base_logits_list, base_nll, b_probe, K, slots, rule, args.batch_size, input_dev
            )
            d_miss = max(0.0, miss0 - ev_g["lru_miss"])
            d_kl = max(1e-5, ev_g["full_kl"])
            block_raw.append(math.sqrt(d_miss / d_kl))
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
                    train_lg_cat[li].float().to(dev),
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
        ev = eval_full_model_dmg2(
            model_forward, routers, test_ids, base_logits_list, base_nll, b_le, K, slots, rule, args.batch_size, input_dev
        )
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

    if args.out and best_bias is not None:
        out_path = write_with_quota_fallback(args.out, lambda p: write_dmg2(p, best_bias, rule))
        print(
            f"[sticky-dmg2] wrote DMG2 binary to {out_path} shape={tuple(best_bias.shape)} bytes={os.path.getsize(out_path)}",
            flush=True,
        )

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

        rep_path = write_with_quota_fallback(args.report, _dump_dmg2_rep)
        print(f"[sticky-dmg2] wrote evaluation report to {rep_path}", flush=True)
    return 0


def train_tiny_dmg2(family: str, steps: int = 24, seed: int = 0) -> StickyEval:
    """Synthetic self-test for DMG2 live-LRU cache stickiness + binary round-trip."""
    torch.manual_seed(seed)
    cfg = FAMILIES[family]
    nl = 4
    E = min(32, cfg["experts"])
    H = 64
    K = min(4, cfg["topk"])
    slots = max(K + 2, E // 3)
    B, T = 4, 24

    ref_gates = [nn.Linear(H, E, bias=False) for _ in range(nl)]
    base = torch.randn(B, 1, H)
    drift = torch.cumsum(0.25 * torch.randn(B, T, H), dim=1)
    x_seq = F.normalize(base + drift, dim=-1) * math.sqrt(H)
    with torch.no_grad():
        ref_lg = [ref_gates[l](x_seq) for l in range(nl)]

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
        L2, E2, H2, r2, fl2, b2 = read_dmg2(tf.name)
        exp_rule = 1 if cfg["rule"] in ("sigmoid", "sqrtsoftplus") else 0
        assert (L2, E2, H2, r2, fl2) == (nl, E, 1, exp_rule, 2)
        assert b2.shape == (nl, E) and torch.equal(b2, b_le.to(torch.float16).cpu())

    return StickyEval(
        kl_mean=kl_sum,
        churn_before=churn0,
        churn_after=churn1,
        miss_rate_before=miss0,
        miss_rate_after=miss1,
        cache_slots=slots,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Train DMG2 cache-sticky MoE routing bias (all model weights frozen).")
    ap.add_argument("--family", default="all", choices=["all"] + list(FAMILIES.keys()))
    ap.add_argument("--tiny", action="store_true", help="Run synthetic DMG2 self-test across selected families.")
    ap.add_argument("--model", default="", help="HuggingFace model ID or local path for real-weight training.")
    ap.add_argument("--out", default="", help="Output DMG2 binary path (real) or JSON summary (--tiny).")
    ap.add_argument("--report", default="", help="Output JSON evaluation report path (real-weight training).")
    ap.add_argument("--n-train", type=int, default=32)
    ap.add_argument("--n-test", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-2)
    ap.add_argument("--lambdas", default="0.20,0.40,0.65")
    ap.add_argument("--cache-slots", type=int, default=0)
    ap.add_argument("--max-kl", type=float, default=0.08)
    ap.add_argument(
        "--sensitivity-weight",
        action="store_true",
        help="Measure per-block KL sensitivity and concentrate DMG2 stickiness on KL-tolerant layers.",
    )
    ap.add_argument("--multidomain", action="store_true", help="Use 5-domain corpus (wiki/web/chat/code/agent) instead of FineWeb-Edu only.")
    ap.add_argument("--data-dir", default="", help="Optional cache directory for 5-domain corpus.")
    args = ap.parse_args()

    if args.tiny:
        fams = list(FAMILIES.keys()) if args.family == "all" else [args.family]
        results: Dict[str, Dict[str, float]] = {}
        for fam in fams:
            ev = train_tiny_dmg2(fam, steps=max(24, args.steps))
            assert ev.churn_after <= ev.churn_before, f"{fam}: churn increased ({ev.churn_after} > {ev.churn_before})"
            assert ev.miss_rate_after <= ev.miss_rate_before, f"{fam}: miss rate increased ({ev.miss_rate_after} > {ev.miss_rate_before})"
            assert math.isfinite(ev.kl_mean) and ev.kl_mean < 1.0, f"{fam}: KL exploded ({ev.kl_mean})"
            results[fam] = ev.__dict__
            print(
                f"PASS {fam:14s} [dmg2] kl={ev.kl_mean:.4f} churn={ev.churn_before:.3f}->{ev.churn_after:.3f} "
                f"lru_miss={ev.miss_rate_before:.3f}->{ev.miss_rate_after:.3f} (slots={ev.cache_slots})"
            )
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        print("STICKY_ROUTER_TINY_PASS")
        return 0

    if not args.model or args.family == "all":
        print("Pass --family <family> --model <hf_id_or_path> --out <sticky.dmg2.bin>, or --tiny for self-test.", file=sys.stderr)
        return 2
    return train_real_hf_dmg2(args)


if __name__ == "__main__":
    raise SystemExit(main())
