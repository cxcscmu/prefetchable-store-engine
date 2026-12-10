"""Calibrated discrete-event Apple Silicon Mac deployment simulator for DeepSeek-V4.1-Flash.

Uses compiled C++ core (`bench/_sim_core.so`, exact port of dmeng Cache::hazard + priority SimSSD)
to replay real multi-domain routing traces (`trace_multidomain.npz`) and real autoregressive +
native DSpark 5-token speculative decoding traces (`trace_decode_dspark.npz`).

Usage:
  python bench/sim_dsv41_mac.py --trace-dir /mnt/weka/shrd/ci/xiaochuan.li/prefetchable-store/dsv41_runs/traces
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
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--only-spec", action="store_true")
    args = ap.parse_args()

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

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nFinished in {time.time() - t1:.2f}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
