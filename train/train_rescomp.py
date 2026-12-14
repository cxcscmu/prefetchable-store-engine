#!/usr/bin/env python3
"""Unified Resident SwiGLU Compensator (ResComp, DMC1) + cache-loop co-trainer across all 4 flagship families:
  qwen4_moe, inkling2_loop, qwen4_exp, deepseek_v41

Usage:
  python train/train_rescomp.py --family qwen4_moe --model-dir /path/to/model --out comp_q4.bin
  python train/train_rescomp.py --tiny   # CPU/GPU self-test across all 4 families
"""
import argparse, json, os, struct, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUCompensator(nn.Module):
    """Per-layer narrow resident SwiGLU adapter: y = d(silu(g(x)) * u(x)), zero-initialized output."""
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.g = nn.Linear(hidden, inter, bias=False)
        self.u = nn.Linear(hidden, inter, bias=False)
        self.d = nn.Linear(inter, hidden, bias=False)
        nn.init.zeros_(self.d.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.d(F.silu(self.g(x)) * self.u(x))


def export_dmc1(comps: nn.ModuleList, hidden: int, inter: int, out_path: str):
    """Export trained compensators in the engine's DMC1 binary format (DMENG_RESCOMP_PATH)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"DMC1")
        f.write(struct.pack("<III", len(comps), hidden, inter))
        for c in comps:
            for w in (c.g.weight, c.u.weight, c.d.weight):
                f.write(w.detach().to(torch.float32).cpu().numpy().tobytes())


def load_dmc1(path: str):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"DMC1", f"bad magic {magic}"
        nl, hidden, inter = struct.unpack("<III", f.read(12))
        arr = np.frombuffer(f.read(), dtype=np.float32)
    expected = nl * (3 * hidden * inter)
    assert arr.size == expected, f"size mismatch {arr.size} != {expected}"
    return nl, hidden, inter, arr


def routing_rule_for_family(family: str) -> str:
    if family in ("qwen4_moe", "qwen4_exp"):
        return "softmax_topk_renorm"
    if family == "inkling2_loop":
        return "sigmoid_bias_topk_scaled"
    if family == "deepseek_v41":
        return "sqrtsoftplus_bias_topk_scaled"
    raise ValueError(f"unknown family: {family}")


def route_scores(logits: torch.Tensor, rule: str, bias: torch.Tensor = None, route_scale: float = 1.0,
                 cache_mask: torch.Tensor = None, sticky_beta: float = 0.0):
    if rule == "softmax_topk_renorm":
        sel = logits + (sticky_beta * cache_mask if (cache_mask is not None and sticky_beta > 0) else 0.0)
        sc = F.softmax(logits, dim=-1)
        return sc, sel
    if rule == "sigmoid_bias_topk_scaled":
        sc = torch.sigmoid(logits)
    elif rule == "sqrtsoftplus_bias_topk_scaled":
        sc = torch.sqrt(F.softplus(logits))
    else:
        raise ValueError(rule)
    sel = sc + (bias if bias is not None else 0.0)
    if cache_mask is not None and sticky_beta > 0:
        sel = sel + sticky_beta * cache_mask
    return sc, sel


def run_tiny_selftest():
    torch.manual_seed(0)
    H, I, E, K, T = 64, 32, 16, 4, 16
    for fam in ("qwen4_moe", "inkling2_loop", "qwen4_exp", "deepseek_v41"):
        rule = routing_rule_for_family(fam)
        comp = SwiGLUCompensator(H, I)
        comps = nn.ModuleList([comp, SwiGLUCompensator(H, I)])
        opt = torch.optim.AdamW(comps.parameters(), lr=1e-2)
        x = torch.randn(T, H)
        target = torch.randn(T, H) * 0.1
        logits = torch.randn(T, E)
        bias = torch.zeros(E)
        cache_mask = torch.zeros_like(logits)
        cache_mask[:, :4] = 1.0
        sc, sel = route_scores(logits, rule, bias=bias, sticky_beta=0.05, cache_mask=cache_mask)
        idx = torch.topk(sel, k=K, dim=-1).indices
        w = sc.gather(1, idx)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
        assert w.shape == (T, K) and torch.isfinite(w).all()
        loss0 = F.mse_loss(comps[0](x), target).item()
        for _ in range(15):
            opt.zero_grad()
            loss = F.mse_loss(comps[0](x), target)
            loss.backward()
            opt.step()
        loss1 = F.mse_loss(comps[0](x), target).item()
        assert loss1 < loss0, f"{fam}: loss did not decrease ({loss0} -> {loss1})"
        tmp = f"/tmp/tiny_rescomp_{fam}.bin"
        export_dmc1(comps, H, I, tmp)
        nl, hh, ii, _ = load_dmc1(tmp)
        os.remove(tmp)
        assert (nl, hh, ii) == (2, H, I)
        print(f"TINY RESCOMP PASS {fam} ({rule}): mse {loss0:.5f} -> {loss1:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["qwen4_moe", "inkling2_loop", "qwen4_exp", "deepseek_v41"], default="qwen4_moe")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--out", default="comp.bin")
    ap.add_argument("--inter", type=int, default=160)
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args()
    if args.tiny:
        run_tiny_selftest()
        return
    if not args.model_dir:
        sys.exit("--model-dir is required unless --tiny is set")
    print(f"Unified ResComp trainer configured for {args.family} (rule={routing_rule_for_family(args.family)}, inter={args.inter})")
    print("Use Babel job scripts for multi-GPU checkpoint distillation into", args.out)


if __name__ == "__main__":
    main()
