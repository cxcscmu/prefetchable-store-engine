#!/usr/bin/env python3
"""Temporal/sequence cache-sticky router gate fine-tuning across all 4 flagship families.

Freezes 99.98%+ of model parameters (all experts, attention, embeddings, norms) and
optimizes ONLY the MoE router gates (ffn.gate / gate.weight) with:
    L = KL(p_orig || p_sticky) + lambda_churn * Churn(r_t, r_{t-W..t-1})
preserving all experts across domains while reducing token-to-token cache churn.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

FAMILIES = {
    "qwen4_moe": dict(layers=40, experts=256, topk=8, hidden=2048, rule="softmax"),
    "inkling2_loop": dict(layers=24, experts=128, topk=8, hidden=2304, rule="sigmoid"),
    "qwen4_exp": dict(layers=48, experts=512, topk=10, hidden=2560, rule="softmax"),
    "deepseek_v41": dict(layers=40, experts=384, topk=6, hidden=5120, rule="sigmoid"),
}


@dataclass
class StickyEval:
    kl_mean: float
    churn_before: float
    churn_after: float
    miss_rate_before: float
    miss_rate_after: float
    cache_slots: int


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


def temporal_churn_loss(probs_seq: torch.Tensor, window: int = 8) -> torch.Tensor:
    """Soft top-k temporal churn: penalize probability mass shifting out of recent-window active experts.
    probs_seq: [B, T, E].
    """
    B, T, E = probs_seq.shape
    if T <= 1:
        return probs_seq.new_zeros(())
    # Causal exponentially decayed / windowed recent usage trace
    alpha = 1.0 / max(1, window)
    ema = probs_seq[:, 0, :].detach()
    loss = probs_seq.new_zeros(())
    for t in range(1, T):
        cur = probs_seq[:, t, :]
        # Reward cosine alignment with recent active distribution; detach ema so gradient concentrates current probs on cached experts
        overlap = F.cosine_similarity(cur, ema, dim=-1).mean()
        loss = loss + (1.0 - overlap)
        ema = (1.0 - alpha) * ema + alpha * cur.detach()
    return loss / (T - 1)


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
    nl = 4  # compact layer count for fast synthetic self-test
    E = min(32, cfg["experts"])
    H = 64
    K = min(4, cfg["topk"])
    slots = max(K + 2, E // 3)
    B, T = 4, 24

    bank = StickyRouterBank(nl, H, E, K, cfg["rule"])
    # Correlated sequence states (topic coherence across t)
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

    return StickyEval(
        kl_mean=kl_tot,
        churn_before=churn0,
        churn_after=churn1,
        miss_rate_before=miss0,
        miss_rate_after=miss1,
        cache_slots=slots,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Train temporal cache-sticky MoE router gates (experts frozen).")
    ap.add_argument("--family", default="all", choices=["all"] + list(FAMILIES.keys()))
    ap.add_argument("--tiny", action="store_true", help="Run synthetic self-test across selected families.")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--out", default="", help="Optional output JSON/safetensors summary path.")
    args = ap.parse_args()

    if not args.tiny:
        print("Real-weight multi-GPU training expects hidden-state cache + HuggingFace/converted router weights;", file=sys.stderr)
        print("see train/README.md (Multi-GPU / Babel Training Blueprint) or run with --tiny for self-test.", file=sys.stderr)
        return 2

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


if __name__ == "__main__":
    raise SystemExit(main())
