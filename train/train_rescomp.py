#!/usr/bin/env python3
"""Resident residual compensator (ResComp, DMC1) trainer for the engine's `fast` mode, for the four model families:
  qwen4_moe, inkling2_loop, qwen4_exp, deepseek_v41

`fast` mode leaves routed experts out: sticky routing favours the experts in memory, dynk trims the tail of the picks, and
a missing pick of low weight is dropped instead of read. For the MoE input x_l of every physical layer l this script
simulates that routing (Core::route / Core::approx in src/core/moe.cpp, on demand: no early router), records the omission
residual

    r_l = MoE_full(x_l) - MoE_deployed(x_l)        (same x_l; the shared expert cancels)

and fits a narrow SwiGLU y = d(silu(g x) * (u x)) to it. The engine adds y to the MoE output (Core::ResComp::add).

Data: WikiText-103 and Python standard-library source, in disjoint train / validation / test splits.
  train       the regression, per layer: AdamW, weight decay --reg, warmup + cosine LR
  validation  the checkpoint of each layer (a layer that does not beat "no compensator" stays zero) and one global
              shrink factor, chosen by closed-loop KL
  test        the reported numbers: KL(released || fast) before and after, with the fp16 weights the engine will hold
A good regression does not imply a good closed loop (the compensated layers feed each other), so the DMC1 file is written
only if the KL falls on validation and on test. --json-out is written either way; the exit status is 3 without an export.

Usage:
  python train/train_rescomp.py --tiny       # CPU self-test of the whole pipeline, all 4 families, no download
  python train/train_rescomp.py --family qwen4_moe --model MODEL_DIR --rank 128 --out comp_q4_i128.bin --json-out comp.json
"""
import argparse, ast, contextlib, functools, io, json, math, os, random, struct, sys, tempfile, time, types, zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# w / mass / beta / dynk: the published fast presets (python/convert/<family>/moved-store.json; mass 2 = the engine's
# default, no cap). All of them set depth=1 and unbiasw=1, which is what is simulated.
FAMILIES = {
    "qwen4_moe": dict(cls="Qwen4MoeForCausalLM", w=0.15, mass=2.0, beta=0.15, dynk=0.80),
    "inkling2_loop": dict(cls="Inkling2LoopForCausalLM", w=0.15, mass=2.0, beta=0.05, dynk=0.80),
    "qwen4_exp": dict(cls="Qwen4ExpForCausalLM", w=0.12, mass=0.13, beta=0.15, dynk=0.80),
    "deepseek_v41": dict(cls=None, w=0.12, mass=2.0, beta=0.15, dynk=0.85),
}
SHRINK = (1.0, 0.5, 0.25)  # candidates for the global output scale, chosen on validation
PROBE_MAX_KL = 0.05  # released forward against the replaced one (bf16 against fp32 routing): above this the adapter is wrong


# ---------------------------------------------------------------- the compensator and its file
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
    """Export trained compensators in the engine's DMC1 binary format (DMENG_RESCOMP_PATH, or comp.bin in the model
    folder): "DMC1", u32 layers / hidden / inter, then per layer g [inter, hidden], u [inter, hidden], d [hidden, inter],
    row-major little-endian fp32 (Core::ResComp::load converts to fp16)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"  # a run that dies here leaves no half-written file under the name the engine loads
    with open(tmp, "wb") as f:
        f.write(b"DMC1")
        f.write(struct.pack("<III", len(comps), hidden, inter))
        for c in comps:
            for w in (c.g.weight, c.u.weight, c.d.weight):
                f.write(w.detach().to(torch.float32).cpu().contiguous().numpy().tobytes())
    os.replace(tmp, out_path)


def load_dmc1(path: str):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"DMC1", f"bad magic {magic}"
        nl, hidden, inter = struct.unpack("<III", f.read(12))
        arr = np.frombuffer(f.read(), dtype=np.float32)
    expected = nl * (3 * hidden * inter)
    assert arr.size == expected, f"size mismatch {arr.size} != {expected}"
    return nl, hidden, inter, arr


# ---------------------------------------------------------------- routing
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
    """(sc, sel): the scores the weights are made of, and the scores the top-k is taken of (sticky bias in sel only)"""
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


def sticky_bias(L: int, n_layers: int, beta: float) -> float:
    """Core::route's bias for layer L (depth=1)"""
    return beta * (0.70 if L < n_layers // 4 else 0.85 if L < n_layers // 2 else 1.35 if L < (3 * n_layers) // 4 else 1.00)


def dynk_tau(L: int, n_layers: int, dynk: float) -> float:
    """Core::approx's share of the routing mass to keep at layer L (depth=1); dynk 0 = off"""
    if dynk <= 0:
        return math.inf
    q = L / max(1, n_layers)
    return min(0.995, dynk / (0.5 if q < 0.25 else 1.0 if q < 0.50 else 1.5 if q < 0.75 else 1.0))


def _keep_newest(last: torch.Tensor, slots: int) -> torch.Tensor:
    """LRU eviction: all but the `slots` newest stamps of each row become -1 (absent)"""
    if slots >= last.size(1):
        return last
    return torch.where(last >= last.topk(slots, dim=-1).values[:, -1:], last, -1)


def simulate_fast_routing(sc, sel, K, *, bias_l, tau, read_w, read_mass, slots, last, stamp0=0, stride=None, renorm=True,
                          earlier=None, want_timeline=False):
    """Fast mode's picks for the tokens of [B, T, E] scores in order, against an LRU of `slots` experts per row.

    last [B, E]: the stamp of each expert's last use, -1 = not in memory; earlier [B, T, E]: the same after each token in
    the earlier passes of a looped layer, which share the layer's cache. Returns idx [B, T, K] (rank order), share
    [B, T, K] (weights before the route scale), used [B, T, K] (False: left out), reads [B, T], last, timeline."""
    B, T, E = sc.shape
    stride = stride or K
    assert K <= slots, f"--slots {slots} is below the model's top-k {K}"
    idx_o = torch.empty((B, T, K), dtype=torch.long)
    w_o = torch.empty((B, T, K), dtype=torch.float32)
    used_o = torch.empty((B, T, K), dtype=torch.bool)
    reads_o = torch.empty((B, T), dtype=torch.long)
    timeline = torch.empty((B, T, E), dtype=torch.long) if want_timeline else None
    rank = torch.arange(K)
    for t in range(T):
        if earlier is not None:
            last = _keep_newest(torch.maximum(last, earlier[:, t]), slots)
        held = last >= 0
        idx = (sel[:, t] + bias_l * held.to(sel.dtype)).topk(K, dim=-1).indices
        w = sc[:, t].gather(1, idx)
        share = w / w.sum(-1, keepdim=True).clamp_min(1e-20)
        frac = share if renorm else w
        keep = (share.cumsum(-1) - share) < tau  # the smallest rank prefix that reaches tau
        keep[:, 0] = True
        hit = keep & held.gather(1, idx)
        miss = keep & ~hit
        read = miss & (frac > read_w)
        left = miss & ~read
        if read_mass < 1:  # the heaviest of the others are read too, until those left out weigh <= read_mass
            light_first = (frac * left).argsort(dim=-1)
            over = (frac * left).gather(1, light_first).cumsum(-1) > read_mass
            read = read | (left & torch.zeros_like(left).scatter(1, light_first, over))
        used = hit | read
        last = last.scatter(1, idx, torch.where(used, stamp0 + t * stride + rank, last.gather(1, idx)))
        last = _keep_newest(last, slots)
        idx_o[:, t], w_o[:, t], used_o[:, t], reads_o[:, t] = idx, frac, used, read.sum(-1)
        if want_timeline:
            timeline[:, t] = last
    return idx_o, w_o, used_o, reads_o, last, timeline


# ---------------------------------------------------------------- the model with a replaced MoE forward
def _materialize(mod, name):
    """a parameter's tensor, also when accelerate keeps it offloaded (train_dflash.py)"""
    p = getattr(mod, name)
    hook = getattr(mod, "_hf_hook", None)
    if getattr(p, "is_meta", False) and getattr(hook, "weights_map", None) is not None:
        return hook.weights_map[name]
    return p


class FastMoE:
    """Runs a loaded model with the released routing ("full") or fast mode's ("deployed"), with or without compensators.

    Rows of successive batches are one session: each keeps its experts in memory from one window to the next (`key` names
    the session, so variants evaluated side by side do not share a cache)."""

    def __init__(self, family, blocks, logits_fn, routing, passes=None):
        self.family, self.blocks, self.logits_fn, self.routing = family, blocks, logits_fn, routing
        self.rule = routing_rule_for_family(family)
        self.nl = len(blocks)
        self.passes = passes or [1] * self.nl
        self.gates = [self._gate(b.gate) for b in blocks]
        self.K = self.gates[0].k
        self.ne, self.hidden = self.gates[0].weight.shape
        self.sessions = {}

    def _gate(self, g):
        s = types.SimpleNamespace(weight=_materialize(g, "weight").detach().float(), bias=None, scale=1.0, temp=1.0, renorm=True)
        if self.family in ("qwen4_moe", "qwen4_exp"):
            s.k, s.renorm = g.top_k, bool(g.norm_topk_prob)
        elif self.family == "inkling2_loop":
            s.k, s.scale = g.top_k, float(g.routed_scaling_factor)
            s.bias = _materialize(g, "e_score_correction_bias").detach().float()
        else:
            s.k, s.scale, s.temp = g.topk, float(g.route_scale), float(g.gate_temp)
            s.bias = _materialize(g, "bias").detach().float()
        return s

    def patch(self):
        for L, blk in enumerate(self.blocks):
            blk.forward = functools.partial(self._forward, L)

    def _experts(self, blk, x, idx, w):
        if self.family != "deepseek_v41":
            return blk.experts(x, idx, w if self.family == "inkling2_loop" else w.to(x.dtype))
        y = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        row, rank = (w > 0).nonzero(as_tuple=True)
        e = idx[row, rank]
        order = e.argsort(stable=True)
        row, rank = row[order], rank[order]
        off = 0
        for i, c in enumerate(torch.bincount(e, minlength=self.ne).tolist()):
            if c:
                r = row[off:off + c]
                y.index_add_(0, r, blk.experts[i](x[r], w[r, rank[off:off + c], None]).float())
                off += c
        return y

    def _shared(self, blk, x):
        if self.family in ("qwen4_moe", "qwen4_exp"):
            return torch.sigmoid(blk.shared_expert_gate(x)) * blk.shared_expert(x)
        return blk.shared_experts(x) if self.family == "deepseek_v41" else None

    def _route_deployed(self, L, sc, sel, B, T):
        g, ses, r = self.gates[L], self.session, self.routing
        p, P = self.pass_no[L], max(self.passes)
        self.pass_no[L] += 1
        last = ses["last"].get(L)
        last = torch.full((B, self.ne), -1, dtype=torch.long) if last is None or last.size(0) < B else last[:B]
        # A forward runs pass p of a looped layer over the whole window at once: it sees this token's earlier passes, and
        # of the previous token only passes <= p (the engine also has the later ones in memory).
        idx, w, used, reads, last, tl = simulate_fast_routing(
            sc.view(B, T, -1).cpu(), sel.view(B, T, -1).cpu(), g.k, bias_l=sticky_bias(L, self.nl, r["beta"]),
            tau=dynk_tau(L, self.nl, r["dynk"]), read_w=r["w"], read_mass=r["mass"], slots=r["slots"], last=last,
            stamp0=ses["clock"] + p * g.k, stride=P * g.k, renorm=g.renorm, earlier=self.earlier.get(L),
            want_timeline=p + 1 < self.passes[L])
        if tl is not None:
            self.earlier[L] = tl if L not in self.earlier else torch.maximum(tl, self.earlier[L])
        self.new_last[L] = last
        share = w / w.sum(-1, keepdim=True).clamp_min(1e-20)
        ses["stats"] += torch.tensor([B * T, int(used.sum()), float((share * ~used).sum()), int(reads.sum())], dtype=torch.float64)
        return idx.view(B * T, -1).to(sc.device), (w * used * g.scale).view(B * T, -1).to(sc.device)

    def _forward(self, L, hidden_states, *_, **__):
        B, T, H = hidden_states.shape
        blk, g, x = self.blocks[L], self.gates[L], hidden_states.reshape(-1, hidden_states.shape[-1])
        w_gate = _materialize(blk.gate, "weight").detach().float() if g.weight.is_meta else g.weight
        if w_gate.device != x.device:
            w_gate = w_gate.to(x.device)
            if not g.weight.is_meta:
                g.weight = w_gate
        b_gate = g.bias
        if b_gate is not None:
            if b_gate.is_meta:
                b_attr = "e_score_correction_bias" if self.family == "inkling2_loop" else "bias"
                b_gate = _materialize(blk.gate, b_attr).detach().float()
            if b_gate.device != x.device:
                b_gate = b_gate.to(x.device)
                if not g.bias.is_meta:
                    g.bias = b_gate
        sc, sel = route_scores(F.linear(x.float(), w_gate) / g.temp, self.rule, bias=b_gate)
        full = dep = None
        if self.mode == "full" or self.sink is not None:
            idx = sel.topk(g.k, dim=-1).indices
            w = sc.gather(1, idx)
            w = w / (w.sum(-1, keepdim=True) + 1e-20) if g.renorm else w
            full = self._experts(blk, x, idx, w * g.scale)
        if self.mode == "deployed" or self.sink is not None:
            idx, w = self._route_deployed(L, sc, sel, B, T)
            dep = self._experts(blk, x, idx, w)
            if self.sink is not None:
                self.sink(L, x, full.float() - dep.float())
            if self.comps is not None:
                comp_l = self.comps[L]
                if comp_l.g.weight.device != x.device:
                    comp_l.to(x.device)
                dep = dep.float() + comp_l(x.float())
        y = full if self.mode == "full" else dep
        shared = self._shared(blk, x)
        return (y if shared is None else y + shared).to(hidden_states.dtype).view(B, T, H)

    @torch.no_grad()
    def run(self, ids, mode, comps=None, key="", sink=None):
        """logits [B, T, V] of token ids [B, T]"""
        self.mode, self.comps, self.sink = mode, comps, sink
        self.session = self.sessions.setdefault(key, {"last": {}, "clock": 0, "stats": torch.zeros(4, dtype=torch.float64)})
        self.pass_no, self.earlier, self.new_last = [0] * self.nl, {}, {}
        lg = self.logits_fn(ids)
        self.session["last"].update(self.new_last)
        self.session["clock"] += ids.size(1) * max(self.passes) * self.K
        return lg

    def stats(self, key):
        n, used, dropped, reads = self.sessions[key]["stats"].tolist()
        return {"experts_per_token": round(used / n, 3), "dropped_mass": round(dropped / n, 4), "reads_per_token": round(reads / n, 3)}


# ---------------------------------------------------------------- residuals, regression
def _batches(seqs, batch):
    for i in range(0, len(seqs), batch):
        yield torch.tensor(seqs[i:i + batch], dtype=torch.long)


def collect_residuals(rt, seqs, batch, key):
    """({L: X}, {L: R}) in bf16 host memory. Batches alternate between the released states and fast mode's own: a
    compensated model runs between the two."""
    X, R = {}, {}

    def sink(L, x, r):
        if not bool(torch.isfinite(r).all()):
            raise RuntimeError(f"non-finite MoE residual at layer {L}")
        X.setdefault(L, []).append(x.to("cpu", torch.bfloat16))
        R.setdefault(L, []).append(r.to("cpu", torch.bfloat16))

    t0, n = time.time(), math.ceil(len(seqs) / batch)
    for i, ids in enumerate(_batches(seqs, batch)):
        rt.run(ids, "deployed" if i % 2 else "full", key=key, sink=sink)
        if (i + 1) % max(1, n // 5) == 0:
            print(f"  {key} residuals: batch {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    return X, R


def _mean_sq(t, rows=16384):
    """per-column mean square of a bf16 host matrix"""
    s = torch.zeros(t.size(1), dtype=torch.float64)
    for i in range(0, t.size(0), rows):
        s += t[i:i + rows].float().pow(2).sum(0).double().cpu()
    return s / t.size(0)


def _finalize(comp, sx, sr):
    """Fold the input / output scales into the weights and round to the fp16 values the engine will hold. u and d of each
    unit are balanced first (u * c, d / c is the same function), away from fp16's limits at both ends."""
    out = SwiGLUCompensator(comp.g.in_features, comp.g.out_features)
    with torch.no_grad():
        g, u, d = (m.weight.detach().double().cpu() for m in (comp.g, comp.u, comp.d))
        g, u, d = g / sx, u / sx, d * sr
        c = (d.abs().amax(0).clamp_min(1e-30) / u.abs().amax(1).clamp_min(1e-30)).sqrt()
        if float(d.abs().max()) > 0:
            u, d = u * c[:, None], d / c
        for m, w in ((out.g, g), (out.u, u), (out.d, d)):
            w = w.half()
            if not bool(torch.isfinite(w).all()):
                raise RuntimeError("compensator weights overflow fp16")
            m.weight.copy_(w.float())
    return out.requires_grad_(False)


def train_layer(X, R, Xv, Rv, inter, steps, lr, reg, batch, seed, device):
    """Regress R on X for one layer; (compensator in engine units, share of the validation residual it explains)"""
    H = X.size(1)
    torch.manual_seed(seed)
    comp = SwiGLUCompensator(H, inter).to(device)
    sx2, sr = _mean_sq(X), float(_mean_sq(R).mean().sqrt())
    sx = sx2.sqrt().clamp_min(0.1 * float(sx2.mean().sqrt()) + 1e-12)
    ssr = float(_mean_sq(Rv).mean())
    if sr == 0 or ssr == 0:  # nothing was left out at this layer
        return _finalize(comp, sx, 0.0), 0.0
    if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] > 2 * 2 * X.nbytes:
        X, R = X.to(device), R.to(device)
    isx = (1.0 / sx).float().to(device)

    @torch.no_grad()
    def explained():
        sse = 0.0
        for i in range(0, Xv.size(0), 16384):
            r = Rv[i:i + 16384].to(device).float() / sr
            sse += float((comp(Xv[i:i + 16384].to(device).float() * isx) - r).pow(2).sum(dtype=torch.float32))
        return 1.0 - sse / (Rv.numel() * ssr / sr**2)

    opt = torch.optim.AdamW(comp.parameters(), lr=lr, weight_decay=reg)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    gen = torch.Generator().manual_seed(seed)
    best, best_ev = {k: v.detach().clone() for k, v in comp.state_dict().items()}, 0.0  # step 0: the zero compensator
    for step in range(1, steps + 1):
        ix = torch.randint(0, X.size(0), (min(batch, X.size(0)),), generator=gen).to(X.device)
        loss = F.mse_loss(comp(X[ix].to(device).float() * isx), R[ix].to(device).float() / sr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(comp.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(1, steps // 10) == 0 or step == steps:
            ev = explained()
            if ev > best_ev:  # (False for nan)
                best, best_ev = {k: v.detach().clone() for k, v in comp.state_dict().items()}, ev
    comp.load_state_dict(best)
    return _finalize(comp, sx, sr), best_ev


# ---------------------------------------------------------------- closed-loop evaluation
@torch.no_grad()
def _compare(ref, lg, ids, rows=128):
    """per sequence: mean KL(ref || lg), top-1 agreement; next-token nll of both"""
    B, T, _ = ref.shape
    kl, top1, nll = torch.zeros(B, dtype=torch.float64), torch.zeros(B, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
    for t in range(0, T, rows):
        a = F.log_softmax(ref[:, t:t + rows].float(), dim=-1)
        b = F.log_softmax(lg[:, t:t + rows].to(ref.device).float(), dim=-1)
        kl += (a.exp() * (a - b)).sum(-1).sum(1).double().cpu()
        top1 += (a.argmax(-1) == b.argmax(-1)).sum(1).double().cpu()
        y = ids[:, t + 1:t + 1 + rows].to(ref.device)
        for i, p in enumerate((a, b)):
            nll[i] -= float(p[:, :y.size(1)].gather(-1, y[..., None]).sum(dtype=torch.float32))
    return kl / T, top1 / T, nll


def evaluate_closed_loop(rt, seqs, batch, variants, tag):
    """{variant: metrics against the released model}; variants: {name: compensators or None}"""
    acc = {n: [[], [], torch.zeros(2, dtype=torch.float64)] for n in variants}
    for ids in _batches(seqs, batch):
        ref = rt.run(ids, "full")
        for n, comps in variants.items():
            kl, top1, nll = _compare(ref, rt.run(ids, "deployed", comps=comps, key=f"{tag}/{n}"), ids)
            acc[n][0].append(kl)
            acc[n][1].append(top1)
            acc[n][2] += nll
    n_next = len(seqs) * (len(seqs[0]) - 1)
    return {n: {"kl_seq": torch.cat(k), "kl": float(torch.cat(k).mean()), "top1": float(torch.cat(t).mean()),
                "nll": float(l[1]) / n_next, "dnll": float(l[1] - l[0]) / n_next, **rt.stats(f"{tag}/{n}")}
            for n, (k, t, l) in acc.items()}


def _json_metrics(m):
    """without the per-sequence values; a non-finite number is null (valid JSON, and not mistaken for a result)"""
    return {k: (round(v, 6) if math.isfinite(v) else None) for k, v in m.items() if k != "kl_seq"}


def run_pipeline(rt, splits, args, meta):
    """probe -> residuals -> regression -> shrink on validation -> test -> gated export; returns the report"""
    t0, device = time.time(), torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ids = next(_batches(splits["val"], args.batch_size))
    with torch.no_grad():
        released = rt.logits_fn(ids)
    rt.patch()
    kl, top1, _ = _compare(released, rt.run(ids, "full"), ids)
    probe = {"kl": float(kl.mean()), "top1": float(top1.mean())}
    print(f"Probe: released forward against the replaced one: KL {probe['kl']:.2e}, top-1 {probe['top1']:.4f}", flush=True)
    if not probe["kl"] <= PROBE_MAX_KL:
        raise SystemExit(f"the replaced MoE forward does not reproduce the released model (KL {probe['kl']:.4f} > {PROBE_MAX_KL})")
    del released

    rows = sum(rt.passes) * (len(splits["train"]) + len(splits["val"])) * args.seq_len
    print(f"Residuals: {rows / 1e6:.1f}M rows of {rt.hidden}, {rows * rt.hidden * 4 / 2**30:.1f} GB of host memory", flush=True)
    X, R = collect_residuals(rt, splits["train"], args.batch_size, "train")
    Xv, Rv = collect_residuals(rt, splits["val"], args.batch_size, "val")
    comps, explained = [], []
    for L in range(rt.nl):
        data = [torch.cat(d.pop(L)) for d in (X, R, Xv, Rv)]
        c, ev = train_layer(*data, args.inter, args.steps, args.lr, args.reg, args.batch_tokens, args.seed * 1000 + L, device)
        comps.append(c)
        explained.append(round(ev, 4))
        print(f"  layer {L}: explains {100 * ev:.1f}% of the validation residual ({time.time() - t0:.0f}s)", flush=True)
        del data

    def scaled(a):
        out = nn.ModuleList()
        for c in comps:
            s = SwiGLUCompensator(rt.hidden, args.inter).requires_grad_(False)
            for m, src, k in ((s.g, c.g, 1.0), (s.u, c.u, 1.0), (s.d, c.d, a)):
                m.weight.copy_((src.weight * k).half().float())
            out.append(s)
        return out

    def placed(ml):  # each layer's compensator where its layer runs
        for L, c in enumerate(ml):
            dev = rt.gates[L].weight.device
            c.to("cpu" if dev.type == "meta" else dev)
        return ml

    cand = {a: placed(scaled(a)) for a in SHRINK}
    val = evaluate_closed_loop(rt, splits["val"], args.batch_size, {"before": None, **cand}, "val")
    finite = [a for a in SHRINK if math.isfinite(val[a]["kl"])]
    a = min(finite, key=lambda s: val[s]["kl"]) if finite else SHRINK[-1]
    test = evaluate_closed_loop(rt, splits["test"], args.batch_size, {"before": None, "after": cand[a]}, "test")
    before, after = test["before"], test["after"]
    diff = after["kl_seq"] - before["kl_seq"]
    se = float(diff.std() / math.sqrt(len(diff))) if len(diff) > 1 else math.nan
    val_ok, test_ok = val[a]["kl"] < val["before"]["kl"], after["kl"] < before["kl"]  # (False for nan)
    improved = val_ok and test_ok
    if improved:
        export_dmc1(cand[a], rt.hidden, args.inter, args.out)
        reason = "held-out KL improved on validation and test"
    elif not finite or not math.isfinite(after["kl"]):
        reason = "not exported: non-finite KL with the compensator"
    else:
        reason = "not exported: no KL improvement on " + " and ".join(n for n, ok in (("validation", val_ok), ("test", test_ok)) if not ok)
    rep = {**meta, "format": "DMC1", "layers": rt.nl, "hidden": rt.hidden, "inter": args.inter,
           "routing": {**rt.routing, "depth": 1, "unbiasw": 1, "cache": "on-demand LRU per layer, no early router"},
           "train": {"steps": args.steps, "lr": args.lr, "reg": args.reg, "batch_tokens": args.batch_tokens, "seq_len": args.seq_len,
                     "n_seqs": len(splits["train"]), "seed": args.seed},
           "probe": _json_metrics(probe), "explained_val_residual": explained, "shrink": a,
           "val": {"n_seqs": len(splits["val"]), "before": _json_metrics(val["before"]),
                   "after_by_shrink": {str(s): _json_metrics(val[s]) for s in SHRINK}},
           "test": {"n_seqs": len(splits["test"]), "before": _json_metrics(before), "after": _json_metrics(after),
                    **_json_metrics({"kl_delta": float(diff.mean()), "kl_delta_se": se})},
           "improved_kl": improved, "exported": improved, "reason": reason, "out": args.out if improved else None,
           "bytes": os.path.getsize(args.out) if improved else 0, "seconds": round(time.time() - t0, 1)}
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(rep, f, indent=2, allow_nan=False)
    print(f"Test KL {before['kl']:.5f} -> {after['kl']:.5f} (delta {float(diff.mean()):+.5f} +- {se:.5f} s.e., shrink {a}), "
          f"top-1 {before['top1']:.4f} -> {after['top1']:.4f}, dNLL {before['dnll']:+.5f} -> {after['dnll']:+.5f}", flush=True)
    print((f"EXPORTED DMC1 {args.out} ({rep['bytes']} B): " if improved else "") + reason, flush=True)
    return rep


# ---------------------------------------------------------------- data
def build_splits(tok, seq_len, n_train, n_held, code_share=0.3):
    """{"train", "val", "test"} of token windows: WikiText-103's own splits, and standard-library files split by name"""
    import sysconfig

    from datasets import load_dataset

    root = sysconfig.get_paths()["stdlib"]
    files = sorted(os.path.relpath(os.path.join(d, f), root) for d, dirs, fs in os.walk(root) for f in fs
                   if f.endswith(".py") and not {"site-packages", "test", "tests"} & set(os.path.relpath(d, root).split(os.sep)))
    random.Random(0).shuffle(files)

    def windows(texts, n, what):
        ids = []
        for t in texts:
            ids.extend(tok.encode(t, add_special_tokens=False))
            if len(ids) >= n * seq_len:
                return [ids[i * seq_len:(i + 1) * seq_len] for i in range(n)]
        raise SystemExit(f"{what}: {len(ids) // seq_len} windows of {seq_len} tokens, {n} asked for (lower --n-seqs / --eval-seqs)")

    out = {}
    for split, hf, n in (("train", "train", n_train), ("val", "validation", n_held), ("test", "test", n_held)):
        n_code = round(code_share * n)
        lines = [x for x in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=hf)["text"] if x.strip()]
        blocks = ["".join(lines[i:i + 64]) for i in range(0, len(lines), 64)]
        random.Random(0).shuffle(blocks)
        part = [f for f in files if {0: "val", 1: "test"}.get(zlib.crc32(f.encode()) % 10, "train") == split]
        code = (open(os.path.join(root, f), encoding="utf-8", errors="ignore").read() for f in part)
        out[split] = windows(blocks, n - n_code, f"WikiText {split}") + windows(code, n_code, f"code {split}")
        random.Random(1).shuffle(out[split])
    return out


def _build_qwen4_moe_device_map(mod, cfg, n_gpu: int):
    """Place all transformer layers across n_gpu GPUs while keeping the 41GB PLE n-gram table on CPU."""
    with torch.device("meta"):
        mm = mod.Qwen4MoeForCausalLM(cfg)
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


def _build_qwen4_exp_device_map(mod, cfg, n_gpu: int):
    """Place Qwen4Exp layers across n_gpu GPUs (with CPU offload if needed), keeping the 102 GB PLE table on CPU."""
    import itertools
    with torch.device("meta"):
        mm = mod.Qwen4ExpForCausalLM(cfg)
    dm = {"model.embed_tokens": 0, "model.rotary_emb": 0}
    cap = [torch.cuda.get_device_properties(i).total_memory - (3 << 30) for i in range(n_gpu)]
    cap[0] -= 8 << 30
    cap[-1] -= 8 << 30
    nbytes = lambda m_: sum(
        t.numel() * (2 if t.is_floating_point() else t.element_size())
        for n, t in itertools.chain(m_.named_parameters(), m_.named_buffers())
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


# ---------------------------------------------------------------- model loading
def load_hf(args):
    """qwen4_moe, inkling2_loop, qwen4_exp: the transformers text model"""
    import importlib

    import transformers
    from transformers import AutoConfig, AutoTokenizer
    try:
        mod = importlib.import_module(f"transformers.models.{args.family}.modeling_{args.family}")
    except ImportError as e:
        raise SystemExit(f"transformers {transformers.__version__} cannot load {args.family}: {e}")
    cfg = AutoConfig.from_pretrained(args.model)
    cfg = getattr(cfg, "text_config", cfg)
    tok_kw = {}
    if args.family == "qwen4_moe" and (not os.path.isdir(args.model) or os.path.isdir(os.path.join(args.model, "tokenizer-compat"))):
        tok_kw["subfolder"] = "tokenizer-compat"  # the ids the server feeds the model (router_qwen4_moe.py)
    tok = AutoTokenizer.from_pretrained(args.model, **tok_kw)
    n_gpu = torch.cuda.device_count()
    kw = {"experts_implementation": "grouped_mm" if (n_gpu and args.family != "inkling2_loop") else "eager", "use_kernels": False}
    offload = False
    if n_gpu and args.family == "qwen4_moe":
        kw["device_map"] = _build_qwen4_moe_device_map(mod, cfg, n_gpu)
    elif n_gpu and args.family == "qwen4_exp":
        dmap = _build_qwen4_exp_device_map(mod, cfg, n_gpu)
        kw["device_map"] = dmap
        offload = isinstance(dmap, dict) and ("cpu" in dmap.values())
        if offload:
            import accelerate
            import transformers.integrations.accelerate as hf_acc
            hf_acc.dispatch_model = functools.partial(
                accelerate.dispatch_model, preload_module_classes=["Qwen4ExpTextDecoderLayer"]
            )
    elif n_gpu:  # headroom on every GPU for the logits and the regression
        kw.update(device_map="auto", max_memory={
            **{i: torch.cuda.mem_get_info(i)[0] - int(args.reserve_gb * 2**30) for i in range(n_gpu)}, "cpu": "1000GiB"})
    model, info = getattr(mod, FAMILIES[args.family]["cls"]).from_pretrained(
        args.model, config=cfg, dtype=torch.bfloat16, output_loading_info=True, **kw)
    if offload:
        import accelerate.utils.modeling as acc_modeling
        acc_modeling.clear_device_cache = lambda *a, **k: None
    bad = {k: list(v)[:8] for k, v in info.items() if v and k != "unexpected_keys"}
    if bad:
        raise SystemExit(f"load problems: {bad}")
    return tok, wrap_hf(args.family, model, args.routing)


def wrap_hf(family, model, routing):
    model.eval().requires_grad_(False)
    cfg, layers = model.config, model.model.layers
    passes = [1] * len(layers)
    if family == "inkling2_loop":  # the looped layers run several times, on one expert cache and one compensator each
        for L in range(cfg.loop_layer_index_start, cfg.loop_layer_index_end):
            passes[L] = cfg.loop_num_passes
    emb = model.get_input_embeddings().weight.device
    in_dev = emb if emb.type != "meta" else torch.device("cuda:0")
    return FastMoE(family, [layer.mlp for layer in layers], lambda ids: model(input_ids=ids.to(in_dev), use_cache=False).logits,
                   routing, passes)


# DeepSeek-V4.1-Flash has no transformers class: it runs on the release's inference/model.py. router_deepseek_v41.py holds
# the loader and the pipeline-parallel forward for it, but is a script that builds its data and trains when imported, so
# only these functions are taken from its source, with the globals they read supplied here (--tiny checks the list).
DS_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "router_deepseek_v41.py")
DS_FUNCS = ("_get_window_topk_idxs", "make_model_args", "dequant_wo_a", "reattach_scales", "patch_engram_cpu", "reinit_buffers",
            "build_and_load_model", "_build_and_load_model_bf16", "forward_backbone")
DS_GLOBALS = ("BATCH", "D", "E", "ENGRAM_CPU", "EVAL_BATCH", "F", "IN_DEV", "K", "MDEV", "NE", "NL", "N_GPU", "OUT_DEV", "RAW_INF_CFG",
              "SEQ", "SRC", "TINY", "VOCAB_SIZE", "_WIN_IDX_CACHE", "ctx", "ds_model", "json", "log", "model", "os", "safe_open",
              "time", "tok", "torch")


def lift_functions(path, names, ns):
    with open(path, encoding="utf-8") as f:
        body = [n for n in ast.parse(f.read()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = set(names) - {n.name for n in body}
    if missing:
        raise RuntimeError(f"{path} no longer defines {sorted(missing)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    return ns


def load_deepseek(args):
    if not torch.cuda.is_available():
        raise SystemExit("deepseek_v41 needs CUDA: the release's inference/kernel.py computes its FP4 / FP8 weights there")
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoTokenizer
    src = args.model if os.path.isdir(args.model) else snapshot_download(args.model)
    with open(os.path.join(src, "inference", "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    sys.path.insert(0, os.path.join(src, "inference"))
    import model as ds_model
    n_gpu, nl = torch.cuda.device_count(), int(raw["n_layers"])
    mdev = [torch.device(f"cuda:{L * n_gpu // nl}") for L in range(nl)]
    tok = AutoTokenizer.from_pretrained(src)
    vals = dict(
        BATCH=args.batch_size, D=int(raw["dim"]), E=os.environ.get, ENGRAM_CPU=True, EVAL_BATCH=args.batch_size, F=F, IN_DEV=mdev[0],
        K=int(raw["n_activated_experts"]), MDEV=mdev, NE=int(raw["n_routed_experts"]), NL=nl, N_GPU=n_gpu, OUT_DEV=mdev[-1],
        RAW_INF_CFG=raw, SEQ=args.seq_len, SRC=src, TINY=False, VOCAB_SIZE=int(raw["vocab_size"]), _WIN_IDX_CACHE={}, ctx={},
        ds_model=ds_model, json=json, log=lambda tag, **kw: print(tag, kw, flush=True), model=None, os=os, safe_open=safe_open,
        time=time, tok=tok, torch=torch)
    assert set(vals) == set(DS_GLOBALS)
    ns = lift_functions(DS_SCRIPT, DS_FUNCS, vals)
    ds_model.get_window_topk_idxs = ns["_get_window_topk_idxs"]
    ns["model"], _ = ns["build_and_load_model"]()
    model = ns["model"]

    def logits(ids):
        h = ns["forward_backbone"](ids, return_logits=True)
        ns["ctx"].clear()
        return F.linear(h.float(), model.head.weight.float())

    return tok, FastMoE(args.family, [layer.ffn for layer in model.layers], logits, args.routing)


# ---------------------------------------------------------------- self-test
class _ToyExperts(nn.Module):
    """fused experts, called as transformers' are: (x, top-k index, top-k weights)"""
    def __init__(self, E, H, I):
        super().__init__()
        self.gu = nn.Parameter(torch.randn(E, 2 * I, H) / H**0.5)
        self.dn = nn.Parameter(torch.randn(E, H, I) / I**0.5)

    def forward(self, x, idx, w):
        y = torch.zeros_like(x)
        for e in range(self.gu.size(0)):
            row, rank = (idx == e).nonzero(as_tuple=True)
            a, b = F.linear(x[row], self.gu[e]).chunk(2, dim=-1)
            y.index_add_(0, row, F.linear(F.silu(a) * b, self.dn[e]) * w[row, rank, None])
        return y


class _ToyExpert(nn.Module):
    """one expert, called as DeepSeek's inference/model.py does: (x, weights)"""
    def __init__(self, H, I):
        super().__init__()
        self.f = _ToyExperts(1, H, I)

    def forward(self, x, weights):
        return self.f(x, torch.zeros((x.size(0), 1), dtype=torch.long), weights)


class _ToyBlock(nn.Module):
    """an MoE block with the attribute names of the family's released block, and its released forward"""
    def __init__(self, fam, H, I, E, K):
        super().__init__()
        self.fam, self.gate = fam, nn.Module()
        g = self.gate
        g.weight = nn.Parameter(2.0 * torch.randn(E, H) / H**0.5)
        if fam in ("qwen4_moe", "qwen4_exp"):
            g.top_k, g.norm_topk_prob = K, True
            self.shared_expert, self.shared_expert_gate = nn.Linear(H, H, bias=False), nn.Linear(H, 1, bias=False)
        elif fam == "inkling2_loop":
            g.top_k, g.routed_scaling_factor, g.e_score_correction_bias = K, 2.0, nn.Parameter(0.05 * torch.randn(E))
        else:
            g.topk, g.route_scale, g.gate_temp, g.bias = K, 1.5, 1.25, nn.Parameter(0.05 * torch.randn(E))
            self.shared_experts = nn.Linear(H, H, bias=False)
        self.experts = nn.ModuleList(_ToyExpert(H, I) for _ in range(E)) if fam == "deepseek_v41" else _ToyExperts(E, H, I)

    def forward(self, h):
        x, g = h.reshape(-1, h.size(-1)), self.gate
        lg = F.linear(x, g.weight)
        if self.fam in ("qwen4_moe", "qwen4_exp"):
            w, idx = lg.softmax(-1).topk(g.top_k, dim=-1)
            y = self.experts(x, idx, w / w.sum(-1, keepdim=True)) + torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        elif self.fam == "inkling2_loop":
            idx = (lg.sigmoid() + g.e_score_correction_bias).topk(g.top_k, dim=-1).indices
            w = lg.sigmoid().gather(1, idx)
            y = self.experts(x, idx, w / w.sum(-1, keepdim=True) * g.routed_scaling_factor)
        else:
            s = F.softplus(lg / g.gate_temp).sqrt()
            idx = (s + g.bias).topk(g.topk, dim=-1).indices
            w = s.gather(1, idx)
            w = w / w.sum(-1, keepdim=True) * g.route_scale
            y = self.shared_experts(x) + sum(self.experts[int(idx[i, j])](x[i:i + 1], w[i:i + 1, j:j + 1])
                                             * F.one_hot(torch.tensor([i]), len(x)).T for i in range(len(x)) for j in range(g.topk))
        return y.view_as(h)


class _ToyLM(nn.Module):
    def __init__(self, fam, V=48, H=32, I=32, E=16, K=4, NL=4):
        super().__init__()
        self.emb = nn.Embedding(V, H)
        self.blocks = nn.ModuleList(_ToyBlock(fam, H, I, E, K) for _ in range(NL))
        self.head = nn.Parameter(2.0 * torch.randn(V, H) / H**0.5)
        self.order = [0, 1, 2, 1, 2, 3] if fam == "inkling2_loop" else list(range(NL))
        self.passes = [self.order.count(L) for L in range(NL)]

    def forward(self, ids):
        h = self.emb(ids)
        for L in self.order:
            h = h + self.blocks[L](F.rms_norm(h, h.shape[-1:]))
        return F.linear(F.rms_norm(h, h.shape[-1:]), self.head)


def _reference_routing(sc, sel, K, bias_l, tau, read_w, read_mass, slots, renorm):
    """Core::route + Core::approx for one sequence, written out token by token as in src/core/moe.cpp"""
    lru, out = [], []  # lru: oldest first
    for t in range(sc.shape[0]):
        bz = [float(sel[t, e]) + (bias_l if e in lru else 0.0) for e in range(sc.shape[1])]
        pk = sorted(range(len(bz)), key=lambda e: (-bz[e], e))[:K]
        w = [float(sc[t, e]) for e in pk]
        tot = sum(w)
        frac = [v / tot for v in w] if renorm else w
        k_eff, c = 0, 0.0
        while k_eff < K and (k_eff == 0 or c < tau * tot):
            c += w[k_eff]
            k_eff += 1
        miss = [j for j in range(k_eff) if pk[j] not in lru]
        must = {j for j in miss if frac[j] > read_w}
        while sum(frac[j] for j in miss if j not in must) > read_mass:
            must.add(max((j for j in miss if j not in must), key=lambda j: frac[j]))
        used = [j < k_eff and (j not in miss or j in must) for j in range(K)]
        for j in range(K):
            if used[j]:
                lru = [e for e in lru if e != pk[j]] + [pk[j]]
        lru = lru[-slots:]
        out.append((pk, used))
    return out


def _engine_add(path, nl, d, L, x):
    """Core::ResComp::load + add in numpy, from the file's bytes"""
    raw = open(path, "rb").read()
    hdr = np.frombuffer(raw[:16], dtype="<u4")
    assert hdr[0] == 0x31434D44 and hdr[1] == nl and hdr[2] == d and hdr[3] > 0, hdr
    inter = int(hdr[3])
    m = inter * d
    assert len(raw) == 16 + nl * 3 * m * 4
    w = np.frombuffer(raw[16:], dtype="<f4").astype(np.float16).astype(np.float32)[L * 3 * m:]
    sg, su = w[:m].reshape(inter, d) @ x, w[m:2 * m].reshape(inter, d) @ x
    return w[2 * m:3 * m].reshape(d, inter) @ (sg / (1 + np.exp(-sg)) * su)


def _missing_globals(fns, known):
    """global names the functions read that are neither in `known` nor builtins"""
    import builtins
    import dis
    seen, todo = set(), [f.__code__ for f in fns]
    while todo:
        c = todo.pop()
        seen |= {i.argval for i in dis.get_instructions(c) if i.opname in ("LOAD_GLOBAL", "LOAD_NAME")}
        todo += [k for k in c.co_consts if isinstance(k, types.CodeType)]
    return sorted(n for n in seen if n not in known and not hasattr(builtins, n))


def _tiny_args(d, **kw):
    a = dict(out=os.path.join(d, "comp.bin"), json_out=os.path.join(d, "comp.json"), inter=24, steps=300, lr=1e-2, reg=1e-2,
             seq_len=24, batch_size=8, batch_tokens=512, seed=0)
    return argparse.Namespace(**{**a, **kw})


def _tiny_splits(vocab, seq_len, n_train=48, n_held=16):
    g = torch.Generator().manual_seed(7)
    return {s: torch.randint(0, vocab, (n, seq_len), generator=g).tolist() for s, n in (("train", n_train), ("val", n_held), ("test", n_held))}


def _quiet(fn, *a):
    """fn(*a) with its progress lines shown only if it fails"""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            return fn(*a)
    except BaseException:
        print(buf.getvalue(), end="")
        raise


def _tiny_routing(fam):
    return {**{k: FAMILIES[fam][k] for k in ("w", "mass", "beta", "dynk")}, "slots": 6}


def run_tiny_selftest():
    torch.manual_seed(0)
    H, I, E, K, T = 64, 32, 16, 4, 16
    for fam in FAMILIES:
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
        with tempfile.TemporaryDirectory() as d:
            tmp = os.path.join(d, "comp.bin")
            export_dmc1(comps, H, I, tmp)
            nl, hh, ii, _ = load_dmc1(tmp)
            assert (nl, hh, ii) == (2, H, I)
            half = SwiGLUCompensator(H, I)
            half.load_state_dict({k: v.half().float() for k, v in comps[0].state_dict().items()})
            np.testing.assert_allclose(_engine_add(tmp, 2, H, 0, x[0].numpy()), half(x[0]).detach().numpy(), rtol=1e-3, atol=1e-5)
        print(f"TINY RESCOMP PASS {fam} ({rule}): mse {loss0:.5f} -> {loss1:.5f}")

    n = 0
    for fam in FAMILIES:  # the batched simulation against the engine's rule, per token
        r, rule = _tiny_routing(fam), routing_rule_for_family(fam)
        for L in range(4):
            for renorm in (True, False) if rule == "softmax_topk_renorm" else (True,):
                sc, sel = route_scores(2 * torch.randn(3, 40, E), rule, bias=0.05 * torch.randn(E))
                kw = dict(bias_l=sticky_bias(L, 4, r["beta"]), tau=dynk_tau(L, 4, r["dynk"]), read_w=r["w"], read_mass=r["mass"],
                          slots=r["slots"], renorm=renorm)
                idx, _, used, _, _, _ = simulate_fast_routing(sc, sel, K, last=torch.full((3, E), -1), **kw)
                for b in range(3):
                    for t, (pk, u) in enumerate(_reference_routing(sc[b], sel[b], K, **kw)):
                        assert idx[b, t].tolist() == pk and used[b, t].tolist() == u, (fam, L, b, t)
                        n += 1
    print(f"TINY ROUTING PASS: {n} tokens, picks and left-out sets equal the token-by-token reference")

    for fam in FAMILIES:
        with tempfile.TemporaryDirectory() as d:
            torch.manual_seed(1)
            m = _ToyLM(fam).requires_grad_(False)
            args = _tiny_args(d)
            splits = _tiny_splits(48, args.seq_len)
            new = lambda: FastMoE(fam, list(m.blocks), m, _tiny_routing(fam), m.passes)  # noqa: E731
            rep = _quiet(run_pipeline, new(), splits, args, {"family": fam, "model": "toy"})
            assert rep["probe"]["kl"] < 1e-6, rep["probe"]
            with open(args.json_out) as f:
                assert json.load(f)["exported"] == rep["exported"] == os.path.exists(args.out)
            assert rep["exported"], f"{fam}: a learnable toy residual was not compensated: {rep['reason']}"
            assert load_dmc1(args.out)[:3] == (4, 32, args.inter)
            for blk in m.blocks:
                del blk.forward  # the released forward again
            args = _tiny_args(d, lr=0.0, steps=2, out=os.path.join(d, "none.bin"))  # nothing learned: nothing exported
            zero = _quiet(run_pipeline, new(), splits, args, {"family": fam, "model": "toy"})
            assert not zero["exported"] and not os.path.exists(args.out) and os.path.exists(args.json_out)
            print(f"TINY PIPELINE PASS {fam}: test KL {rep['test']['before']['kl']:.4f} -> {rep['test']['after']['kl']:.4f}, "
                  "an untrained compensator is refused")

    ns = lift_functions(DS_SCRIPT, DS_FUNCS, {"torch": torch})
    missing = _missing_globals([ns[f] for f in DS_FUNCS], set(DS_GLOBALS) | set(DS_FUNCS))
    assert not missing, f"load_deepseek does not supply {missing}"
    print(f"TINY LOADER PASS deepseek_v41: {len(DS_FUNCS)} functions of router_deepseek_v41.py, every global supplied (not run)")

    try:
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    except ImportError as e:
        print(f"TINY HF SKIP qwen4_exp: {e}")
        return
    torch.manual_seed(2)
    m = Qwen4ExpForCausalLM(Qwen4ExpTextConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, num_experts_per_tok=4, num_experts=16, hc_count=2, hc_lowrank=8, indexer_n_heads=2,
        indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4, eos_token_id=0)).float()
    for layer in m.model.layers:  # the init is near uniform routing over near zero experts
        nn.init.normal_(layer.mlp.gate.weight, std=0.5)
        nn.init.normal_(layer.mlp.experts.gate_up_proj, std=0.2)
        nn.init.normal_(layer.mlp.experts.down_proj, std=0.2)
    with tempfile.TemporaryDirectory() as d:
        args = _tiny_args(d, steps=100)
        rep = _quiet(run_pipeline, wrap_hf("qwen4_exp", m, _tiny_routing("qwen4_exp")), _tiny_splits(64, args.seq_len), args,
                     {"family": "qwen4_exp", "model": "random"})
        assert rep["probe"]["kl"] < 1e-6 and rep["exported"] == os.path.exists(args.out)
    print(f"TINY HF PASS qwen4_exp (transformers class, random weights): {rep['reason']}")


# ---------------------------------------------------------------- command line
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiny", action="store_true", help="CPU self-test, no download")
    ap.add_argument("--family", choices=list(FAMILIES), default="qwen4_moe")
    ap.add_argument("--model", "--model-dir", dest="model", default="", help="release folder or Hugging Face id (the original weights, not a store)")
    ap.add_argument("--out", default="comp.bin", help="DMC1 file, written only if the held-out KL improves")
    ap.add_argument("--json-out", default="", help="metrics, written whether or not a file is exported")
    ap.add_argument("--inter", "--rank", dest="inter", type=int, default=160, help="intermediate size of the compensator (default 160)")
    g = ap.add_argument_group("simulated fast mode (defaults: the family's published preset)")
    g.add_argument("--beta", type=float, default=None, help="sticky bias of the experts in memory")
    g.add_argument("--dynk", type=float, default=None, help="share of the routing mass kept; 0 = off")
    g.add_argument("--w", type=float, default=None, help="a missing pick above this weight is read, the others are left out")
    g.add_argument("--mass", type=float, default=None, help="cap on the weight left out per token and layer")
    g.add_argument("--slots", type=int, default=24, help="experts in memory per layer (default 24)")
    g = ap.add_argument_group("training and evaluation")
    g.add_argument("--reg", type=float, default=1e-2, help="L2 weight decay (AdamW, on normalised inputs and targets)")
    g.add_argument("--steps", type=int, default=2000, help="optimizer steps per layer")
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--batch-tokens", type=int, default=4096, help="tokens per optimizer step")
    g.add_argument("--seq-len", type=int, default=512)
    g.add_argument("--n-seqs", type=int, default=256, help="training windows")
    g.add_argument("--eval-seqs", type=int, default=32, help="windows in each of validation and test")
    g.add_argument("--batch-size", type=int, default=4, help="windows per model forward")
    g.add_argument("--reserve-gb", type=float, default=8.0, help="memory left free on every GPU when the model is placed")
    g.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.tiny:
        run_tiny_selftest()
        return
    if not args.model:
        ap.error("--model is required unless --tiny is set")
    for f in ("inter", "slots", "steps", "batch_tokens", "seq_len", "n_seqs", "eval_seqs", "batch_size"):
        if getattr(args, f) < 1:
            ap.error(f"--{f.replace('_', '-')} must be at least 1")
    args.routing = {k: FAMILIES[args.family][k] if getattr(args, k) is None else getattr(args, k) for k in ("w", "mass", "beta", "dynk")}
    args.routing["slots"] = args.slots
    print(f"ResComp {args.family} ({routing_rule_for_family(args.family)}), inter {args.inter}, fast mode {args.routing}", flush=True)
    tok, rt = (load_deepseek if args.family == "deepseek_v41" else load_hf)(args)
    if args.slots < rt.K:
        raise SystemExit(f"--slots {args.slots} is below the model's top-k {rt.K}")
    splits = build_splits(tok, args.seq_len, args.n_seqs, args.eval_seqs)
    rep = run_pipeline(rt, splits, args, {"family": args.family, "model": args.model, "data": "wikitext-103-raw-v1 70%, "
                                          f"Python {sys.version_info.major}.{sys.version_info.minor} standard library 30%"})
    if not rep["exported"]:
        sys.exit(3)


if __name__ == "__main__":
    main()
