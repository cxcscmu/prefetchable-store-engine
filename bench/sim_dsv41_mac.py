"""Calibrated discrete-event Apple Silicon Mac deployment simulator for DeepSeek-V4.1-Flash.

Uses compiled C++ core (`bench/_sim_core.so`, exact port of dmeng Cache::hazard + priority SimSSD)
to replay real multi-domain routing traces (`trace_multidomain.npz`) and real autoregressive +
native DSpark 5-token speculative decoding traces (`trace_decode_dspark.npz`).

Usage:
  python bench/sim_dsv41_mac.py --trace-dir /path/to/traces
  python bench/sim_dsv41_mac.py --trace-dir /path/to/traces --paper2-only     (Sweep 4 alone)
  python bench/sim_dsv41_mac.py --p2-selftest                                 (Sweep 4's model on a synthetic trace)

Sweep 4 (Paper-2 fast-stack PROJECTION): the engine's fast-mode rules replayed on the real routing traces by a
per-layer LRU cache model in Python (src/core/moe.cpp Core::approx / Core::route): drop (a missing pick under w is
left out), dynk (the smallest rank prefix reaching tau_L of the routing mass, tau_L depth-scaled), sticky (+beta x depth
scale on the selection score of a held expert; needs the full router scores, trace key gate_scores [dom, T, NL, NE] and
gate_bias [NL, NE]: without them it is reported as not modelled) and a HYPOTHETICAL MXFP4 two-plane split (a pick under
the 2-plane weight reads plane 0 = the high 2 bits of every E2M1 code + the scales, 53% of the record; the engine's
2-plane store exists for 4-bit affine records only). Its MB/token RATIO to the same model's exact run is applied to
Sweep 1's calibrated on-demand baseline; compute time is held at the baseline's (dynk's saved compute is not credited).
"DAA" is not modelled: nothing in this repository defines it.
"""
import argparse
import ctypes
import json
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class MacProfile:
    name: str
    ram_gb: int
    mem_bw_gbs: float        # peak unified memory bandwidth (GB/s)
    cpu_eff_bw_gbs: float    # effective CPU-only decode memory BW (dmeng current path)
    metal_eff_bw_gbs: float  # effective Metal GPU decode memory BW (Track 1 kernel opt)
    ssd_bw_gbs: float        # sustained aligned 16KB pread SSD bandwidth (GB/s)
    ssd_lat_us: float        # per-read base latency (microseconds)
    default_cache_gb: float  # RAM available for expert slab after ~6.5GB resident+router+OS+KV


MAC_PROFILES: Dict[str, MacProfile] = {
    "M4_32GB": MacProfile(
        name="M4 32GB", ram_gb=32, mem_bw_gbs=120.0,
        cpu_eff_bw_gbs=72.0, metal_eff_bw_gbs=96.0,
        ssd_bw_gbs=3.4, ssd_lat_us=100.0, default_cache_gb=20.0,
    ),
    "M4_Pro_48GB": MacProfile(
        name="M4 Pro 48GB", ram_gb=48, mem_bw_gbs=273.0,
        cpu_eff_bw_gbs=115.0, metal_eff_bw_gbs=218.0,
        ssd_bw_gbs=5.5, ssd_lat_us=90.0, default_cache_gb=35.0,
    ),
    "M4_Max_64GB": MacProfile(
        name="M4 Max 64GB", ram_gb=64, mem_bw_gbs=546.0,
        cpu_eff_bw_gbs=145.0, metal_eff_bw_gbs=435.0,
        ssd_bw_gbs=6.5, ssd_lat_us=85.0, default_cache_gb=48.0,
    ),
    "M4_Max_128GB": MacProfile(
        name="M4 Max 128GB", ram_gb=128, mem_bw_gbs=546.0,
        cpu_eff_bw_gbs=145.0, metal_eff_bw_gbs=435.0,
        ssd_bw_gbs=7.0, ssd_lat_us=80.0, default_cache_gb=108.0,
    ),
    "M4_Ultra_192GB": MacProfile(
        name="M4 Ultra 192GB", ram_gb=192, mem_bw_gbs=819.0,
        cpu_eff_bw_gbs=180.0, metal_eff_bw_gbs=655.0,
        ssd_bw_gbs=7.5, ssd_lat_us=80.0, default_cache_gb=168.0,
    ),
}

NL, NE, K = 40, 384, 6
POLICY_IDS = {"auto": 0, "hazard_pool": 1, "hazard_caps": 2, "lru_pool": 3, "lru_caps": 4}
DRAFT_IDS = {"none": 0, "lookup": 1, "dspark": 2, "both": 3}
ROUTER_Q8_BYTES = {
    "none": 0.0,
    "lin_k4": 0.24e9,
    "lin_k8": 0.23e9,
    "full_k1_h512": 0.58e9,
    "full_k2_h512": 0.57e9,
    "full_k4_h512": 0.56e9,
    "full_k6_h512": 0.55e9,
    "full_k8_h512": 0.54e9,
}


def load_core_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(here, "_sim_core.so")
    cpp_path = os.path.join(here, "_sim_core.cpp")
    if not os.path.exists(so_path) or os.path.getmtime(cpp_path) > os.path.getmtime(so_path):
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", "-std=c++17", cpp_path, "-o", so_path], check=True)
    lib = ctypes.CDLL(so_path)
    c_i16p = ctypes.POINTER(ctypes.c_int16)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    lib.sim_single_token.argtypes = [
        c_i16p, c_f32p, c_i16p, c_f32p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f64p,
    ]
    lib.sim_speculative.argtypes = [
        c_i16p, ctypes.c_int,
        c_i32p, ctypes.c_int, ctypes.c_int,
        c_i16p, c_f32p,
        c_i16p, c_f32p, ctypes.c_int,
        c_i32p, c_f32p, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        c_f64p,
    ]
    return lib


# ---------------------------------------------------------------- Sweep 4: the Paper-2 fast stack, projected
REC_BYTES = 18808832  # 3 x 5120 x 2304 MXFP4 (codes + UE8M0 / 32), padded to 16 KB pages
_N = 5120 * 2304
PLANE0_BYTES = -(-(_N // 2 + 2 * _N // 32 + _N // 4 + _N // 32) // 16384) * 16384  # half of every code + every scale
P2_PRESET = dict(w=0.12, beta=0.35, depth=1, unbiasw=1, dynk=0.72)  # python/convert/deepseek_v41/moved-store.json modes.fast
P2_PLANE_W = 0.25  # hypothetical 2-plane: a missing pick with w <= weight < this reads plane 0 only (--p2-plane-w)


def p2_tau(L, dynk, depth):
    """Core::approx's per-layer dynk threshold"""
    ds = 1.0
    if depth:
        q = L / NL
        ds = 0.5 if q < 0.25 else (1.0 if q < 0.5 else (1.5 if q < 0.75 else 1.0))
    return min(0.995, dynk / max(0.5, ds))


def p2_beta(L, beta, depth):
    """Core::route's sticky bias for layer L"""
    if not depth:
        return beta
    return beta * (0.70 if L < NL // 4 else 0.85 if L < NL // 2 else 1.35 if L < (3 * NL) // 4 else 1.00)


def p2_sim(te, tw, slots, fast=False, w=0.0, dynk=0.0, depth=0, beta=0.0, tp_w=0.0, scores=None, bias=None, T=None):
    """one domain's tokens through a per-layer LRU of `slots` records; returns MB/token, hit rate, dropped routing mass %,
    mean experts computed per layer. te / tw [T, NL, K]: the released picks (rank order) and weights; scores [T, NL, NE]
    and bias [NL, NE]: the full router (for sticky)."""
    from collections import OrderedDict
    T = min(T or te.shape[0], te.shape[0])
    caches = [OrderedDict() for _ in range(NL)]
    nbytes = picks = hits = 0
    mass_drop = mass_tot = k_sum = 0.0
    for t in range(T):
        for L in range(NL):
            c = caches[L]
            if beta > 0 and scores is not None:  # sticky: the selection re-run with the held experts favoured
                sc = scores[t, L].astype(np.float64)
                bz = sc + (bias[L] if bias is not None else 0.0)
                bL = p2_beta(L, beta, depth)
                for e in c:
                    bz[e] += bL
                ex = np.lexsort((np.arange(NE), -bz))[:K]  # ties: the lower index
                wt = sc[ex]  # unbiasw: the unbiased scores
            else:
                ex, wt = te[t, L], tw[t, L].astype(np.float64)
            wn = wt / max(wt.sum(), 1e-20)
            kk = K
            if dynk > 0:
                tau, cs, kk = p2_tau(L, dynk, depth), 0.0, 0
                for j in range(K):
                    if cs >= tau and kk > 0:
                        break
                    cs += wn[j]
                    kk += 1
            k_sum += kk
            mass_tot += 1.0
            mass_drop += float(wn[kk:].sum())
            for j in range(kk):
                e, need_full = int(ex[j]), not (tp_w > 0 and wn[j] < tp_w)
                picks += 1
                if e in c:
                    hits += 1
                    if need_full and c[e] == 0:  # plane 0 held, the full record needed: plane 1 read
                        nbytes += REC_BYTES - PLANE0_BYTES
                        c[e] = 1
                    c.move_to_end(e)
                    continue
                if fast and wn[j] < w:  # missing, under the read weight: left out
                    mass_drop += float(wn[j])
                    continue
                nbytes += REC_BYTES if need_full else PLANE0_BYTES
                c[e] = 1 if need_full else 0
                if len(c) > slots:
                    c.popitem(last=False)
    return {"mb_per_tok": nbytes / 1e6 / T, "hit_rate": hits / max(1, picks), "dropped_mass_pct": 100.0 * mass_drop / max(1.0, mass_tot),
            "k_eff": k_sum / max(1, T * NL)}


P2_CONFIGS = [
    ("exact (on-demand)",              dict()),
    ("fast drop w=.12",                dict(fast=True, w=P2_PRESET["w"])),
    ("+ dynk .72 (depth)",             dict(fast=True, w=P2_PRESET["w"], dynk=P2_PRESET["dynk"], depth=1)),
    ("+ sticky beta .35 (depth)",      dict(fast=True, w=P2_PRESET["w"], dynk=P2_PRESET["dynk"], depth=1, beta=P2_PRESET["beta"])),
    ("+ 2-plane (hypothetical)",       dict(fast=True, w=P2_PRESET["w"], dynk=P2_PRESET["dynk"], depth=1, beta=P2_PRESET["beta"], tp_w=-1)),
]


def paper2_sweep(te, tw, hws, baseline, scores=None, bias=None, tokens=2048, log=print):
    """Sweep 4 rows. te / tw [dom, T, NL, K]; baseline[hw] = {comp_ms, mb_per_tok} of the calibrated on-demand exact run"""
    rows = []
    sticky_ok = scores is not None
    if not sticky_ok:
        log("  (sticky: not modelled, the traces hold the released top-K only; capture gate_scores / gate_bias to model it)")
    for hw_key in hws:
        hw = MAC_PROFILES[hw_key]
        slots = max(K, int(hw.default_cache_gb * 1e9 / REC_BYTES / NL))
        base = None
        log(f"\n--- {hw.name} (cache={hw.default_cache_gb:.0f} GB = {slots} records/layer, SSD={hw.ssd_bw_gbs} GB/s) ---")
        for label, cfg in P2_CONFIGS:
            if cfg.get("tp_w") == -1:
                cfg = {**cfg, "tp_w": P2_PLANE_W}
                label = label.replace("2-plane", f"2-plane w<{P2_PLANE_W:g}")
            if cfg.get("beta") and not sticky_ok:
                cfg = {k: v for k, v in cfg.items() if k != "beta"}
                label += " [sticky n/a]"
            per = [p2_sim(te[d], tw[d], slots, scores=None if scores is None else scores[d], bias=bias, T=tokens, **cfg) for d in range(te.shape[0])]
            avg = {k: float(np.mean([r[k] for r in per])) for k in per[0]}
            base = base or avg
            ratio = avg["mb_per_tok"] / max(base["mb_per_tok"], 1e-9)
            b = baseline.get(hw_key)
            if b:
                mb = b["mb_per_tok"] * ratio
                tok_s = 1000.0 / (b["comp_ms"] + mb / (hw.ssd_bw_gbs * 1e3) * 1e3)
            else:
                mb, tok_s = float("nan"), float("nan")
            rows.append({"hw": hw_key, "config": label, "mb_ratio_vs_exact": round(ratio, 4), "proj_mb_per_tok": round(mb, 1),
                         "proj_tok_s": round(tok_s, 2), "model_hit_rate": round(avg["hit_rate"], 4),
                         "dropped_mass_pct": round(avg["dropped_mass_pct"], 2), "experts_per_layer": round(avg["k_eff"], 2)})
            log(f"  {label:38s} | MB x{ratio:5.3f} -> {mb:6.0f} MB/tok | proj {tok_s:5.2f} tok/s | hit={avg['hit_rate'] * 100:4.1f}%"
                f" | k_eff={avg['k_eff']:4.2f} | drop={avg['dropped_mass_pct']:4.1f}%")
    return rows


def p2_selftest():
    """Sweep 4's model on a synthetic Zipf-routed trace (no trace files, no C core): the stack must not read more"""
    rng = np.random.default_rng(0)
    nd, T = 2, 64
    pop = 1.0 / np.arange(1, NE + 1) ** 1.1
    scores = np.stack([np.sqrt(np.log1p(np.exp(rng.normal(0, 1, (T, NL, NE)) + 2 * pop[None, None] * NE / 10))) for _ in range(nd)])
    bias = np.zeros((NL, NE))
    te = np.argsort(-scores, -1)[..., :K]
    tw = np.take_along_axis(scores, te, -1)
    base = {"M4_32GB": {"comp_ms": 144.4, "mb_per_tok": 1611.72}}
    rows = paper2_sweep(te, tw, ["M4_32GB"], base, scores=scores, bias=bias, tokens=T)
    mbs = [r["mb_ratio_vs_exact"] for r in rows]
    assert mbs[0] == 1.0 and all(m <= 1.0 + 1e-9 for m in mbs) and mbs[-1] < mbs[1], mbs
    assert rows[2]["experts_per_layer"] < K and rows[0]["dropped_mass_pct"] == 0.0
    print("p2 selftest PASS", mbs)


def verify_calibration() -> Dict[str, dict]:
    m4 = MAC_PROFILES["M4_32GB"]
    res_compute_ms = (5.29e9 + 48 * 10 * 2.768896e6) / (m4.cpu_eff_bw_gbs * 1e9) * 1000.0
    tail_ms = 26.4
    pred_exact = 1000.0 / (692.0 / m4.ssd_bw_gbs + tail_ms)
    pred_fast = 1000.0 / (483.0 / m4.ssd_bw_gbs + tail_ms)
    return {
        "qwen38_180b_m4_exact": {"published_tok_s": "4.3-4.4", "sim_tok_s": round(pred_exact, 2), "compute_ms": round(res_compute_ms, 1), "ssd_ms": round(692.0 / m4.ssd_bw_gbs, 1)},
        "qwen38_180b_m4_fast":  {"published_tok_s": "5.9-6.0", "sim_tok_s": round(pred_fast, 2), "ssd_ms": round(483.0 / m4.ssd_bw_gbs, 1)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", default=None)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--only-spec", action="store_true")
    ap.add_argument("--paper2-only", action="store_true", help="Sweep 4 alone (Sweep 1's baseline from --out-json if saved)")
    ap.add_argument("--p2-tokens", type=int, default=2048, help="tokens per domain replayed by Sweep 4's Python model")
    ap.add_argument("--p2-hw", default="M4_32GB M4_Max_64GB M4_Max_128GB")
    ap.add_argument("--p2-selftest", action="store_true")
    ap.add_argument("--p2-plane-w", type=float, default=P2_PLANE_W, help="hypothetical 2-plane: picks under this weight read plane 0")
    args = ap.parse_args()
    globals()["P2_PLANE_W"] = args.p2_plane_w
    if args.p2_selftest:
        return p2_selftest()
    if not args.trace_dir:
        ap.error("--trace-dir is required")

    t0 = time.time()
    lib = load_core_lib()
    summary = json.load(open(os.path.join(args.trace_dir, "summary.json"), encoding="utf-8"))
    part_a = np.load(os.path.join(args.trace_dir, "trace_multidomain.npz"), allow_pickle=False)
    part_b = np.load(os.path.join(args.trace_dir, "trace_decode_dspark.npz"), allow_pickle=False)

    domains = [str(d) for d in part_a["domains"]]
    nd = len(domains)
    m_max_a = part_a["pred_e__full_k8_h512"].shape[-1]
    te_a = np.ascontiguousarray(part_a["true_experts"].reshape(nd, -1, NL, K), dtype=np.int16)
    tw_a = np.ascontiguousarray(part_a["true_weights"].reshape(nd, -1, NL, K), dtype=np.float32)
    T_a = int(te_a.shape[1])
    warmup = min(1024, T_a // 4)

    pred_a = {}
    for k in part_a.files:
        if k.startswith("pred_e__"):
            rn = k[len("pred_e__"):]
            pred_a[rn] = (
                np.ascontiguousarray(part_a[k].reshape(nd, -1, NL, m_max_a), dtype=np.int16),
                np.ascontiguousarray(part_a["pred_p__" + rn].reshape(nd, -1, NL, m_max_a), dtype=np.float32),
            )

    toks_b = np.ascontiguousarray(part_b["tokens"], dtype=np.int32)
    plen_b = int(part_b["prompt_len"])
    gen_b = int(part_b["gen_len"])
    te_b = np.ascontiguousarray(part_b["true_experts"], dtype=np.int16)
    tw_b = np.ascontiguousarray(part_b["true_weights"], dtype=np.float32)
    pe_b_k8 = np.ascontiguousarray(part_b["pred_e__full_k8_h512"], dtype=np.int16)
    pp_b_k8 = np.ascontiguousarray(part_b["pred_p__full_k8_h512"], dtype=np.float32)
    ds_b = np.ascontiguousarray(part_b["dspark_drafts"], dtype=np.int32)
    ds_conf = part_b["dspark_conf"].astype(np.float32)
    ds_prob = np.ascontiguousarray(1.0 / (1.0 + np.exp(-np.clip(ds_conf, -20.0, 20.0))), dtype=np.float32)
    bsize_ds = int(ds_b.shape[-1])
    m_max_b = int(pe_b_k8.shape[-1])

    acc = summary["dspark_acceptance"]
    mean_off2 = np.mean([v["mean_accepted_drafts"] for v in acc["next_after_tok"].values()])
    mean_off1 = np.mean([v["mean_accepted_drafts"] for v in acc["at_next_tok"].values()])
    dspark_off = 2 if mean_off2 >= mean_off1 else 1
    print(f"Loaded traces in {time.time() - t0:.2f}s (T_a={T_a}, gen_b={gen_b}, dspark_off={dspark_off})", flush=True)

    c_i16p = ctypes.POINTER(ctypes.c_int16)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    def run_single(hw: MacProfile, di: int, cfg: dict) -> dict:
        rname = cfg["rname"]
        if rname == "none":
            pe_ptr = ctypes.cast(0, c_i16p)
            pp_ptr = ctypes.cast(0, c_f32p)
        else:
            pe_arr, pp_arr = pred_a[rname]
            pe_ptr = pe_arr[di].ctypes.data_as(c_i16p)
            pp_ptr = pp_arr[di].ctypes.data_as(c_f32p)
        out = np.zeros(11, dtype=np.float64)
        eff_bw = hw.metal_eff_bw_gbs if cfg["metal"] else hw.cpu_eff_bw_gbs
        lib.sim_single_token(
            te_a[di].ctypes.data_as(c_i16p), tw_a[di].ctypes.data_as(c_f32p),
            pe_ptr, pp_ptr,
            T_a, m_max_a,
            eff_bw, hw.ssd_bw_gbs, hw.ssd_lat_us,
            cfg.get("cache_gb", hw.default_cache_gb), POLICY_IDS[cfg.get("policy", "auto")],
            ROUTER_Q8_BYTES.get(rname, 0.0), cfg["lag"], cfg["m"], cfg["p_min"],
            1 if cfg["mode"] == "fast" else 0, cfg.get("fast_w", 0.12),
            1 if cfg["metal"] else 0, 1 if cfg["split"] else 0, warmup,
            out.ctypes.data_as(c_f64p),
        )
        return {
            "tok_s": round(float(out[0]), 2), "ms_per_tok": round(float(out[1]), 1),
            "comp_ms": round(float(out[2]), 1), "wait_ms": round(float(out[3]), 1),
            "mb_per_tok": round(float(out[4]), 1), "mb_urgent": round(float(out[5]), 1),
            "mb_prefetch": round(float(out[6]), 1), "cache_hit_rate": round(float(out[7]), 4),
            "pf_hit_rate": round(float(out[8]), 4), "pf_precision": round(float(out[9]), 3),
            "dropped_mass_pct": round(float(out[10]), 2),
        }

    def run_spec(hw: MacProfile, di: int, dmode: str, mode: str, fast_w: float, use_metal: bool, draft_thr: float = 0.0) -> dict:
        out = np.zeros(9, dtype=np.float64)
        eff_bw = hw.metal_eff_bw_gbs if use_metal else hw.cpu_eff_bw_gbs
        lib.sim_speculative(
            te_a[di].ctypes.data_as(c_i16p), min(3072, T_a),
            toks_b[di].ctypes.data_as(c_i32p), plen_b, gen_b,
            te_b[di].ctypes.data_as(c_i16p), tw_b[di].ctypes.data_as(c_f32p),
            pe_b_k8[di].ctypes.data_as(c_i16p), pp_b_k8[di].ctypes.data_as(c_f32p), m_max_b,
            ds_b[di].ctypes.data_as(c_i32p), ds_prob[di].ctypes.data_as(c_f32p), bsize_ds, dspark_off,
            eff_bw, hw.ssd_bw_gbs, hw.ssd_lat_us,
            hw.default_cache_gb, POLICY_IDS["auto"], DRAFT_IDS[dmode],
            draft_thr,
            ROUTER_Q8_BYTES["full_k8_h512"], 8, 10, 0.55,
            1 if mode == "fast" else 0, fast_w,
            1 if use_metal else 0, 1 if use_metal else 0,
            out.ctypes.data_as(c_f64p),
        )
        return {
            "tok_s": round(float(out[0]), 2), "ms_per_tok": round(float(out[1]), 1),
            "comp_ms": round(float(out[2]), 1), "wait_ms": round(float(out[3]), 1),
            "draft_ms": round(float(out[4]), 1), "mb_per_tok": round(float(out[5]), 1),
            "toks_per_verify": round(float(out[6]), 2), "expert_dedup_ratio": round(float(out[7]), 2),
            "tokens": int(round(out[8])),
        }

    def sweep4(results, s1_rows):
        print("\n" + "=" * 112)
        print(f"SWEEP 4: PAPER-2 FAST STACK PROJECTION ({P2_PRESET}; {min(args.p2_tokens, T_a)} tok/dom; see the module text)")
        print("=" * 112)
        baseline = {r["hw"]: r for r in s1_rows if r["config"].startswith("on_demand")}
        sc = np.asarray(part_a["gate_scores"]).reshape(nd, -1, NL, NE) if "gate_scores" in part_a.files else None
        bi = np.asarray(part_a["gate_bias"]).reshape(NL, NE) if "gate_bias" in part_a.files else None
        results["sweeps"]["paper2_projection"] = {
            "preset": P2_PRESET, "plane_w": P2_PLANE_W, "plane0_bytes": PLANE0_BYTES, "record_bytes": REC_BYTES, "sticky_modelled": sc is not None,
            "daa": "not modelled (undefined in this repository)",
            "rows": paper2_sweep(te_a, tw_a, args.p2_hw.split(), baseline, scores=sc, bias=bi, tokens=args.p2_tokens)}

    out_path0 = args.out_json or os.path.join(args.trace_dir, "mac_sim_results.json")
    if args.paper2_only:
        prev = json.load(open(out_path0, encoding="utf-8")) if os.path.exists(out_path0) else {"sweeps": {}}
        s1 = prev.get("sweeps", {}).get("hardware_single_token") or []
        if not s1:  # the calibrated baseline: Sweep 1's on-demand exact row per machine (5-domain mean)
            od = dict(rname="none", lag=0, m=0, p_min=0.0, mode="exact", metal=False, split=False)
            for h in args.p2_hw.split():
                per = [run_single(MAC_PROFILES[h], d, od) for d in range(nd)]
                s1.append({"hw": h, "config": "on_demand (CPU, exact)", "comp_ms": float(np.mean([r["comp_ms"] for r in per])),
                           "mb_per_tok": float(np.mean([r["mb_per_tok"] for r in per]))})
        prev.setdefault("sweeps", {})
        sweep4(prev, s1)
        with open(out_path0, "w", encoding="utf-8") as fh:
            json.dump(prev, fh, indent=2)
        print(f"\nSaved to {out_path0}")
        return

    print("=" * 112)
    print("CALIBRATION CHECK (README.md Qwen3.8-Flash-Next 180B on Base M4 16GB, 3.4 GB/s SSD)")
    print("=" * 112)
    cal = verify_calibration()
    for k_, v_ in cal.items():
        print(f"  {k_:24s}: published={v_['published_tok_s']} tok/s | sim={v_['sim_tok_s']} tok/s | ssd={v_['ssd_ms']} ms")

    results = {"calibration": cal, "dspark_offset": dspark_off, "dspark_acceptance": acc, "sweeps": {}}
    hw_list = ("M4_32GB", "M4_Pro_48GB", "M4_Max_64GB", "M4_Max_128GB", "M4_Ultra_192GB")

    # ------------------------------------------------------------------
    # Sweep 1 + 2 (skip if --only-spec)
    # ------------------------------------------------------------------
    t1 = time.time()
    out_path = args.out_json or os.path.join(args.trace_dir, "mac_sim_results.json")
    if args.only_spec and os.path.exists(out_path):
        results = json.load(open(out_path, encoding="utf-8"))
    else:
        print("\n" + "=" * 112)
        print(f"SWEEP 1: SINGLE-TOKEN DECODE ACROSS APPLE SILICON MACS (5-domain mean, {T_a} tok/dom, warmup={warmup})")
        print("=" * 112)
        configs_s1 = [
            ("on_demand (CPU, exact)",           dict(rname="none",         lag=0, m=0,  p_min=0.0,  mode="exact", metal=False, split=False)),
            ("full_k8 naive m=12 (CPU, exact)",  dict(rname="full_k8_h512", lag=8, m=12, p_min=0.0,  mode="exact", metal=False, split=False)),
            ("full_k8 Planner p>=.55 (CPU)",     dict(rname="full_k8_h512", lag=8, m=12, p_min=0.55, mode="exact", metal=False, split=False)),
            ("lin_k8  Planner p>=.55 (CPU)",     dict(rname="lin_k8",       lag=8, m=12, p_min=0.55, mode="exact", metal=False, split=False)),
            ("full_k8 Planner (Metal+Split)",    dict(rname="full_k8_h512", lag=8, m=12, p_min=0.55, mode="exact", metal=True,  split=True)),
            ("full_k8 Planner (Metal, fast.12)", dict(rname="full_k8_h512", lag=8, m=12, p_min=0.55, mode="fast",  metal=True,  split=True, fast_w=0.12)),
        ]
        s1_rows = []
        for hw_key in hw_list:
            hw = MAC_PROFILES[hw_key]
            print(f"\n--- {hw.name} (cache={hw.default_cache_gb:.0f} GB, SSD={hw.ssd_bw_gbs} GB/s, RAM={hw.mem_bw_gbs:.0f} GB/s) ---")
            for label, cfg in configs_s1:
                dom_res = [run_single(hw, di, cfg) for di in range(nd)]
                avg = {
                    k_: round(float(np.mean([r[k_] for r in dom_res])), 3)
                    for k_ in ("tok_s", "ms_per_tok", "comp_ms", "wait_ms", "mb_per_tok", "cache_hit_rate", "pf_hit_rate", "pf_precision", "dropped_mass_pct")
                }
                s1_rows.append({"hw": hw_key, "config": label, **avg})
                print(
                    f"  {label:32s} | {avg['tok_s']:5.2f} tok/s ({avg['ms_per_tok']:5.1f}ms = {avg['comp_ms']:5.1f}c + {avg['wait_ms']:5.1f}w)"
                    f" | {avg['mb_per_tok']:5.0f} MB/tok | hit={avg['cache_hit_rate']*100:4.1f}%+pf{avg['pf_hit_rate']*100:4.1f}% (prec={avg['pf_precision']*100:4.1f}%)"
                    f" | drop={avg['dropped_mass_pct']:4.1f}%"
                )
        results["sweeps"]["hardware_single_token"] = s1_rows

        print("\n" + "=" * 112)
        print("SWEEP 2: EVICTION POLICY, PLANNER PRECISION GATE & ROUTER LAG (M4 Max 64GB, 48GB cache, exact, Metal+Split)")
        print("=" * 112)
        hw64 = MAC_PROFILES["M4_Max_64GB"]
        s2_specs = [
            ("policy=lru_caps",      dict(rname="full_k8_h512", lag=8, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="lru_caps")),
            ("policy=lru_pool",      dict(rname="full_k8_h512", lag=8, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="lru_pool")),
            ("policy=hazard_caps",   dict(rname="full_k8_h512", lag=8, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="hazard_caps")),
            ("policy=hazard_pool",   dict(rname="full_k8_h512", lag=8, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="hazard_pool")),
            ("planner p_min=0.00",   dict(rname="full_k8_h512", lag=8, m=12, p_min=0.00, mode="exact", metal=True, split=True, policy="auto")),
            ("planner p_min=0.35",   dict(rname="full_k8_h512", lag=8, m=12, p_min=0.35, mode="exact", metal=True, split=True, policy="auto")),
            ("planner p_min=0.55",   dict(rname="full_k8_h512", lag=8, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="auto")),
            ("planner p_min=0.75",   dict(rname="full_k8_h512", lag=8, m=12, p_min=0.75, mode="exact", metal=True, split=True, policy="auto")),
            ("planner p_min=0.90",   dict(rname="full_k8_h512", lag=8, m=12, p_min=0.90, mode="exact", metal=True, split=True, policy="auto")),
            ("router=full_k1_h512",  dict(rname="full_k1_h512", lag=1, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="auto")),
            ("router=full_k2_h512",  dict(rname="full_k2_h512", lag=2, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="auto")),
            ("router=full_k4_h512",  dict(rname="full_k4_h512", lag=4, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="auto")),
            ("router=full_k6_h512",  dict(rname="full_k6_h512", lag=6, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="auto")),
            ("router=full_k8_h512",  dict(rname="full_k8_h512", lag=8, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="auto")),
            ("router=lin_k8",        dict(rname="lin_k8",       lag=8, m=12, p_min=0.55, mode="exact", metal=True, split=True, policy="auto")),
        ]
        s2_rows = []
        for label, cfg in s2_specs:
            dom_res = [run_single(hw64, di, cfg) for di in range(nd)]
            avg = {
                k_: round(float(np.mean([r[k_] for r in dom_res])), 3)
                for k_ in ("tok_s", "mb_per_tok", "cache_hit_rate", "pf_hit_rate", "pf_precision", "wait_ms", "comp_ms")
            }
            s2_rows.append({"ablation": label, **avg})
            print(
                f"  {label:22s} | {avg['tok_s']:5.2f} tok/s | {avg['mb_per_tok']:5.0f} MB/tok"
                f" | hit={avg['cache_hit_rate']*100:4.1f}%+pf{avg['pf_hit_rate']*100:4.1f}% (prec={avg['pf_precision']*100:4.1f}%)"
                f" | comp={avg['comp_ms']:4.1f}ms wait={avg['wait_ms']:5.1f}ms"
            )
        results["sweeps"]["policy_and_lag"] = s2_rows

    # ------------------------------------------------------------------
    # Sweep 3: Speculative Decoding (including Confidence-Gated DSpark!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 112)
    print(f"SWEEP 3: SPECULATIVE DECODING ON REAL DECODE TRACES (offset={dspark_off}, steady-state pre-warmed cache)")
    print("=" * 112)
    s3_modes = [
        ("none (exact, Metal)",          "none",   "exact", 0.0,  True, 0.00),
        ("lookup (exact, Metal)",        "lookup", "exact", 0.0,  True, 0.00),
        ("dspark raw thr=0 (exact)",     "dspark", "exact", 0.0,  True, 0.00),
        ("dspark gated thr=.70 (exact)", "dspark", "exact", 0.0,  True, 0.70),
        ("dspark gated thr=.85 (exact)", "dspark", "exact", 0.0,  True, 0.85),
        ("both gated thr=.85 (exact)",   "both",   "exact", 0.0,  True, 0.85),
        ("both gated thr=.85 (fast.12)", "both",   "fast",  0.12, True, 0.85),
    ]
    s3_rows = []
    for hw_key in hw_list:
        hw = MAC_PROFILES[hw_key]
        print(f"\n--- {hw.name} (cache={hw.default_cache_gb:.0f} GB, SSD={hw.ssd_bw_gbs} GB/s) ---")
        for label, dmode, mode, fw, mtl, dthr in s3_modes:
            per_dom = {domains[di]: run_spec(hw, di, dmode, mode, fw, mtl, dthr) for di in range(nd)}
            avg = {
                k_: round(float(np.mean([per_dom[d][k_] for d in domains])), 2)
                for k_ in ("tok_s", "ms_per_tok", "mb_per_tok", "toks_per_verify", "expert_dedup_ratio")
            }
            non_code_toks = round(float(np.mean([per_dom[d]["tok_s"] for d in domains if d != "code"])), 2)
            s3_rows.append({"hw": hw_key, "config": label, "mean_5dom": avg, "mean_4dom_no_code_tok_s": non_code_toks, "per_domain": per_dom})
            dom_str = " ".join(f"{d}:{per_dom[d]['tok_s']:.1f}" for d in domains)
            print(
                f"  {label:30s} | {avg['tok_s']:5.2f} tok/s (no-code:{non_code_toks:5.2f}) | {avg['mb_per_tok']:5.0f} MB/tok"
                f" | tok/vfy={avg['toks_per_verify']:4.2f} | dedup={avg['expert_dedup_ratio']:4.2f}x | [{dom_str}]"
            )
    results["sweeps"]["speculative_decode"] = s3_rows
    sweep4(results, results["sweeps"].get("hardware_single_token", []))

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nFinished in {time.time() - t1:.2f}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
