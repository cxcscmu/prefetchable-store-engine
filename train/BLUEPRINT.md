# Multi-GPU Training Blueprint

This blueprint defines the multi-GPU training roadmap for the three frozen-backbone research levers integrated into
`prefetchable-store`. Every training target operates with the released backbone experts and attention weights **100%
frozen** — producing compact, optional sidecars (`DMDF1`, `DMG2`, and early-routing `.dmr1` files) that unlock higher
throughput across all four flagship models (`qwen4_moe`, `inkling2_loop`, `qwen4_exp`, `deepseek_v41`).

---

## Summary Roadmap

| Pillar | Target Models | Data & Compute Budget | Bottleneck Solved | Expected Unlock |
|---|---|---|---|---|
| **1. On-Policy `DFlash` + Shortlist Head** | All 4 models | `100k+` on-policy multi-domain sequences (`4–8× 80 GB` GPUs) | Low live draft acceptance & `6.7 ms` full-vocab head scan | `~5 ms` draft pass, `τ = 3.0–4.0/8` -> `55–65 tok/s` Qwen4 M4, `15–38 tok/s` 180B, `35–45+ tok/s` 510B (128 GB) |
| **2. `DMG2` Sticky Cache Bias + Co-Distilled Prefetch** | `qwen4_moe`, `inkling2_loop`, `qwen4_exp`, `deepseek_v41` | `10M–50M` multi-domain tokens (`2–8× 48–80 GB` GPUs) | High token-to-token expert churn (`0.55–0.57`) & prefetch mismatch (`linear_k2` predicting pre-sticky gate) | `2×–4×` cache miss reduction (`10–15 tok/s` 510B on 32–64 GB RAM; `7.5–9+ tok/s` iPhone) |
| **3. Multi-Domain Early Prefetch & Cross-Token Routers** | All 4 models | `120M+` diverse chat/code/agent/web tokens (`2–8× 80 GB` GPUs) | Remaining urgent blocking reads (`read_now`) on flash-limited devices | Near-zero blocking flash waits behind compute (`run_ahead=8` + high-recall `linear_k2`/`xtok`) |

---

## Pillar 1 — On-Policy Multi-Domain `DFlash` + Shortlist Draft Head (`top-16k/32k`)

**Current baseline & milestones (`train/train_dflash.py`):**
- Two key levers drive speculative efficiency: (1) broad multi-domain on-policy trajectories (chat, code, math, tool
  use) to lift block acceptance `τ`, and (2) slicing the draft head with `--dflash-vocab` (`DMENG_DFLASH_VOCAB`) to
  avoid scanning the full `151k–248k` vocabulary LM head on every draft step (`6.14×` faster Metal `AFF8`
  `head_argmax_n` at `VO=32768`, `4.716 → 0.768 ms` in `gpu_half_check`).
- Multi-domain `DFlash v5` milestones:
  - `Qwen/Qwen4-35B-A3B` ([dflash_q4_v5_2026-12-27.json](../results/dflash_q4_v5_2026-12-27.json)): `final_tau=4.016/8`
    (`acc0=0.5234`, `acc1=0.4961`, `acc2=0.4609`), `5` layers, `block=8`, `tap_ids=[0, 10, 20, 29, 39]`, `398.5 MB`,
    `0/42` C++/Metal parity diffs (`6.83 ms` Metal / `17.65 ms` CPU net pass on Base M4); union-head variant
    ([dflash_q4_v5_union_2026-12-27.json](../results/dflash_q4_v5_union_2026-12-27.json)): `final_tau=4.012/8`
    (`acc0=0.5273`, `acc1=0.4805`, `acc2=0.4688`), `40×256` union head, `440.5 MB`, `0/42` parity diffs (`5.50 ms`
    Metal / `12.19 ms` CPU net pass, `0.052%` union pick diff).
  - `thinkingmachines/Inkling-2-Mini` ([dflash_inkling_v5_2026-12-27.json](../results/dflash_inkling_v5_2026-12-27.json)):
    `final_tau=3.129/8` (`acc0=0.5273`, `acc1=0.4062`, `acc2=0.3711`), `5` layers, `block=8`,
    `tap_ids=[0, 6, 12, 17, 23]`, `477.8 MB`, `0/42` C++/Metal parity diffs (`5.88 ms` Metal / `10.91 ms` CPU net pass
    on Base M4); union-head variant ([dflash_inkling_v5_union_2026-12-28.json](../results/dflash_inkling_v5_union_2026-12-28.json)):
    `final_tau=3.113/8` (`acc0=0.4805`, `acc1=0.4023`, `acc2=0.3555`), `24×128` union head, `492.0 MB`, `0/42` argmax
    diffs and `0.434%–0.608%` union pick diff (`7.31 ms` Metal / `15.84 ms` CPU net pass; synthetic
    `max_conf_diff=6.82e-02` on fp16 Metal).
  - `Qwen/Qwen3.8-Flash-Next` ([dflash_180b_v5_2026-12-28.json](../results/dflash_180b_v5_2026-12-28.json)):
    `final_tau=1.418/8` (`acc0=0.2852`, `acc1=0.1523`, `acc2=0.1211`, `1,024` offline sequences, `0` rollouts), `5`
    layers, `block=8`, `tap_ids=[0, 12, 24, 35, 47]`, `563.7 MB`, `0/42` C++/Metal parity diffs (`6.54 ms` Metal /
    `13.86 ms` CPU net pass on Base M4).

**Training prescription (`train/train_dflash.py`):**
1. **On-policy rollout generation:** Generate `100k+` teacher trajectories (`seq_len = 512–2048`) directly from the
   target model across balanced chat, code, math, and agentic tool-use corpora (especially for 180B and 510B).
2. **Shortlist draft head (`top-16k/32k`):** Pair frequency-ranked shortlist projections (`--dflash-vocab 32768`) with
   `DFlash` so draft steps skip 85–93% of head GEMV bandwidth (`~6.7 ms -> ~1 ms` head cost, `~5 ms` total draft pass).
3. **Target:** Raise mean accepted tokens per step on 180B and 510B to `τ = 3.0–4.0 / 8` to unlock the calibrated
   speculative ceilings in [mac_180b_510b_calibrated_2026-12-23.json](../results/mac_180b_510b_calibrated_2026-12-23.json).

---

## Pillar 2 — `DMG2` Cache-Sticky Routing Bias + Co-Distilled Early Prefetch

**Current baseline & milestones (`train/train_sticky_router.py`):**
- Keeping 100% of backbone weights (all experts, attention, embeddings, and router gates) frozen, `DMG2` / `DMG2-SW`
  optimizes a tiny per-layer, per-expert cache stickiness table `B_cache[L, E]` (`6–50 KB` sidecar, auto-loaded from
  `derived/sticky.dmg2.bin` in `fast` mode) with differentiable live-LRU cache rollouts matching `Core::route` and
  `DMENG_STICKY_PF=1` prefetch alignment:
  - **Qwen4-35B-A3B** (`DMG2-SW`, `224` disjoint `FineWeb-Edu` sequences, `lam=0.30`): `0.074149` full-model KL,
    `+0.012973` ΔNLL, `86.76%` top-1, **`-55.75%` simulated LRU miss@64** (`0.160372 → 0.070959`, vs `-28.11%`
    `published_uniform_fast`). Live on Base M4 with `DMENG_STICKY_PF=1` and `default_mac_threads()` (`6` on Base M4,
    `8` on Pro/Max/Ultra, [mac_q4_dmg2_live_2026-12-24.json](../results/mac_q4_dmg2_live_2026-12-24.json)):
    **`23.45 → 29.25 tok/s` (`+24.73%`)** and **`41.09 → 26.89 MB/tok` (`-34.56%`)** on `code` @ `6.6 GB`, cutting SSD
    reads **`-33.25%` to `-48.92%`** across `2.0–6.6 GB` caches (`3.0 GB` `code` `25.16 → 28.21 tok/s`, `3.0 GB`
    `pitt` `26.82 → 28.30 tok/s`, `2.0 GB` `code` `20.57 → 24.94 tok/s`).
  - **Inkling 2 Mini** (`DMG2-SW`, `lam=4.0`): `0.029047` full-model KL (`< W3_g64 0.03632`), `+0.019853` ΔNLL,
    `92.27%` top-1, **`-66.03%` simulated LRU miss@32** (`0.271721 → 0.092314`, vs `-28.99%` `published_uniform_fast`;
    `-71.60%` at `lam=5.5` / `0.039003` KL, `-75.20%` at `lam=7.0` / `0.051449` KL).
  - **Qwen3.8-Flash-Next 180B** (`DMG2-SW`, `lam=0.65`, `49.2 KB`): `0.08806` full-model KL (`< W3_g64 0.28951`),
    `+0.03297` ΔNLL, `91.54%` top-1 (`> W3_g64 83.77%`), **`-58.66%` simulated LRU miss@64** (`0.270505 → 0.111824`,
    vs `-13.45%` `published_uniform_fast`; `-45.37%` at `lam=0.45` / `0.05764` KL, `-33.87%` at `lam=0.30` / `0.039468`
    KL).

**Training prescription:**
1. **Co-distill early prefetch routers (`train/train_prefetch_router.py --sticky-gates`):** Re-distill `linear_k2` /
   `mlp_k2_h512` / `xtok` against the live `DMG2` sticky target distribution (`B_cache[L, E]`) so speculative prefetch
   and sticky routing agree even under tight `2–3 GB` caches.
2. **Scale `DMG2-SW` to DeepSeek-V4.1-Flash 510B on multi-domain corpora:** Train `B_cache[40, 384]` (`30.7 KB`) using
   `train/train_sticky_router.py --family deepseek_v41 --sensitivity-weight` (with `common_hf.load_deepseek_v41` CPU
   layer streaming and exact `sqrt(softplus(x))` gate scoring) under `max_kl <= 0.08`.

---

## Pillar 3 — Multi-Domain High-Recall Early Prefetch & Cross-Token Routers

**Current baseline & diagnosis (`train/train_prefetch_router.py`):**
- On flash-limited hardware (`iPhone 15 Plus`, `0.79 GB/s`), enabling `run-ahead=8` overlapped compute and dropped
  urgent `read_now` bursts by `-36.6%` (`2,748 → 1,743`, pushing `fast` decode to `6.01 tok/s` in
  [ios_iphone15_inkling_fast_overlap_2026-12-24.json](../results/ios_iphone15_inkling_fast_overlap_2026-12-24.json)).
- Further gains require eliminating remaining unpredicted misses via higher-recall early routers (`linear_k2`,
  `mlp_k2_h512`, `xtok_s47`, `full_k4_h512`) trained on `120M+` 5-domain tokens (`wiki`, `web`, `chat`, `code`,
  `agent`) with `train/train_prefetch_router.py` (`--pp` for 8-GPU DeepSeek-V4.1 pipeline parallelism, and optional
  `--sticky-gates` co-distillation).
