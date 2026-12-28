# Multi-GPU Training Blueprint

This blueprint defines the multi-GPU training roadmap for the four research levers integrated into `prefetchable-store`. Every training target operates with the released backbone experts and attention weights **100% frozen** — producing compact, optional sidecars (`DMDF1`, `DMG1`/`DMG2`, `DMC1`, and early-routing `.dmr1` files) that unlock higher throughput across all four flagship models (`qwen4_moe`, `inkling2_loop`, `qwen4_exp`, `deepseek_v41`).

---

## Summary Roadmap

| Pillar | Target Models | Data & Compute Budget | Bottleneck Solved | Expected Unlock |
|---|---|---|---|---|
| **1. On-Policy `DFlash` + Shortlist Head** | All 4 models | `100k+` on-policy multi-domain sequences (`4–8× 80 GB` GPUs) | Low live draft acceptance (`v4.2` `τ=1.30`) & `6.7 ms` full-vocab head scan | `~5 ms` draft pass, `τ = 3.0–4.0/8` -> `55–65 tok/s` Qwen4 M4, `15–38 tok/s` 180B, `35–45+ tok/s` 510B (128 GB) |
| **2. Sticky Router Gates (`DMG1` → `DMG2`) + Co-Distilled Prefetch** | `qwen4_moe`, `inkling2_loop`, `qwen4_exp`, `deepseek_v41` | `10M–50M` multi-domain tokens (`2–8× 48–80 GB` GPUs) | High token-to-token expert churn (`0.55–0.57`) & prefetch mismatch (`linear_k2` predicting pre-sticky gate) | `2×–4×` cache miss reduction (`10–15 tok/s` 510B on 32–64 GB RAM; `7.5–9+ tok/s` iPhone) |
| **3. Learned 2-Bit Codebooks + Closed-Loop `ResComp`** | `qwen4_moe`, `qwen4_exp`, `deepseek_v41` | `20M+` tokens w/ `RoutingPolicy` + hazard cache simulator (`2–4× 48–80 GB` GPUs) | Naive `MXFP4_MSB2` bit-chopping (`4.07` KL) & open-loop MSE `ResComp` drift (`0.225→0.458` on 180B) | `< 0.05` KL progressive 2-bit coarse tier (cutting SSD read bytes `~2×` on cache misses) |
| **4. Multi-Domain Early Prefetch & Cross-Token Routers** | All 4 models | `120M+` diverse chat/code/agent/web tokens (`2–4× 80 GB` GPUs) | Remaining urgent blocking reads (`read_now`) on flash-limited devices | Near-zero blocking flash waits behind compute (`run_ahead=8` + high-recall `linear_k2`/`xtok`) |

---

## Pillar 1 — On-Policy Multi-Domain `DFlash` / EAGLE-3 + Shortlist Draft Head (`top-16k/32k`)

**Current baseline & diagnosis:**
- `v4.2` block-diffusion drafters trained on tiny single-domain rollouts passed full C++/Metal tensor parity (`dflash_check`: [dflash_q4_v42.json](../results/dflash_q4_v42.json), [dflash_inkling_v42.json](../results/dflash_inkling_v42.json), [dflash_q180b_v42.json](../results/dflash_q180b_v42.json)) and ran in `7.4 ms` net / `14.2 ms` end-to-end on Base M4, but achieved low live acceptance (`τ=1.301` offline on 180B; net negative vs plain decoding on Base M4 in [mac_q4_dflash_v42_2026-12-21.json](../results/mac_q4_dflash_v42_2026-12-21.json) and [mac_inkling_dflash_v42_2026-12-21.json](../results/mac_inkling_dflash_v42_2026-12-21.json)).
- Two distinct bottlenecks limit `v4.2`: (1) small single-domain training distributions under-predict code/chat/tool continuations, and (2) scanning the full `151k–248k` vocabulary LM head on every draft step costs `~6.7 ms` alone.
- Multi-domain `DFlash v5` milestones:
  - `Qwen/Qwen4-35B-A3B` ([dflash_q4_v5_2026-12-27.json](../results/dflash_q4_v5_2026-12-27.json)): `final_tau=4.016/8` (`acc0=0.5234`, `acc1=0.4961`, `acc2=0.4609`), `5` layers, `block=8`, `tap_ids=[0, 10, 20, 29, 39]`, `398.5 MB`, `0/42` C++/Metal parity diffs (`6.83 ms` Metal / `17.65 ms` CPU net pass on Base M4); union-head variant ([dflash_q4_v5_union_2026-12-27.json](../results/dflash_q4_v5_union_2026-12-27.json)): `final_tau=4.012/8` (`acc0=0.5273`, `acc1=0.4805`, `acc2=0.4688`), `40×256` union head, `440.5 MB`, `0/42` parity diffs (`5.50 ms` Metal / `12.19 ms` CPU net pass, `0.052%` union pick diff).
  - `thinkingmachines/Inkling-2-Mini` ([dflash_inkling_v5_2026-12-27.json](../results/dflash_inkling_v5_2026-12-27.json)): `final_tau=3.129/8` (`acc0=0.5273`, `acc1=0.4062`, `acc2=0.3711`), `5` layers, `block=8`, `tap_ids=[0, 6, 12, 17, 23]`, `477.8 MB`, `0/42` C++/Metal parity diffs (`5.88 ms` Metal / `10.91 ms` CPU net pass on Base M4); union-head variant ([dflash_inkling_v5_union_2026-12-28.json](../results/dflash_inkling_v5_union_2026-12-28.json)): `final_tau=3.113/8` (`acc0=0.4805`, `acc1=0.4023`, `acc2=0.3555`), `24×128` union head, `492.0 MB`, `0/42` argmax diffs and `0.434%–0.608%` union pick diff (`7.31 ms` Metal / `15.84 ms` CPU net pass; synthetic `max_conf_diff=6.82e-02` on fp16 Metal).
  - `Qwen/Qwen3.8-Flash-Next` ([dflash_180b_v5_2026-12-28.json](../results/dflash_180b_v5_2026-12-28.json)): `final_tau=1.418/8` (`acc0=0.2852`, `acc1=0.1523`, `acc2=0.1211`, `1,024` offline sequences, `0` rollouts), `5` layers, `block=8`, `tap_ids=[0, 12, 24, 35, 47]`, `563.7 MB`, `0/42` C++/Metal parity diffs (`6.54 ms` Metal / `13.86 ms` CPU net pass on Base M4).
  - `train/train_dflash.py` upgraded for multi-domain corpora, `qwen4_moe` CPU-PLE loading, and `qwen4_exp` CPU layer offload; runtime `--dflash-vocab` (`DMENG_DFLASH_VOCAB`) slices the prefix shortlist head (`6.14×` faster Metal `AFF8` `head_argmax_n` at `VO=32768`, `4.716 → 0.768 ms` in `gpu_half_check`).

**Training prescription (`train/train_dflash.py`):**
1. **On-policy rollout generation:** Generate `100k+` teacher trajectories (`seq_len = 512–2048`) directly from the target model across balanced chat, code, math, and agentic tool-use corpora.
2. **Shortlist draft head (`top-16k/32k`):** Train a frequency-ranked shortlist projection (`V_short = 16,384` or `32,768`) initialized from the full LM head so `DFlash` draft steps skip 85–93% of head GEMV bandwidth (`~6.7 ms -> ~1 ms` head cost, `~5 ms` total draft pass).
3. **Target:** Raise mean accepted tokens per step from `~1.3` to `τ = 3.0–4.0 / 8` to unlock the calibrated speculative ceilings in [mac_180b_510b_calibrated_2026-12-23.json](../results/mac_180b_510b_calibrated_2026-12-23.json).

---

## Pillar 2 — Temporal / Context-Conditioned Cache-Sticky Router Gates (`DMG1` → `DMG2`) + Co-Distilled Prefetch

**Current baseline & diagnosis (`train/train_sticky_router.py`):**
- Keeping 99.98% of weights (all experts and attention) 100% frozen, we implemented and evaluated both **`DMG1`** (global gate weights `W_gate`) and **`DMG2`** (learned per-layer, per-expert cache stickiness `B_cache[L, E]` trained with differentiable live-LRU cache rollouts, `6–20 KB` sidecar):
  - **`DMG2` / `DMG2-SW` on disjoint `FineWeb-Edu` sequences (exact `Core::route` live-LRU hooks + `DMENG_STICKY_PF=1`):**
    - **Qwen4-35B-A3B** (`DMG2-SW`, `224` disjoint `FineWeb-Edu` sequences, `lam=0.30`): `0.074149` full-model KL, `+0.012973` ΔNLL, `86.76%` top-1, **`-55.75%` simulated LRU miss@64** (`0.160372 → 0.070959`, vs `-28.11%` `published_uniform_fast`, [q4_dmg2_babel_2026-12-24.json](../results/q4_dmg2_babel_2026-12-24.json)). Live on Base M4 with `DMENG_STICKY_PF=1` and `default_mac_threads()` (`6` on Base M4, `8` on Pro/Max/Ultra, [mac_q4_dmg2_live_2026-12-24.json](../results/mac_q4_dmg2_live_2026-12-24.json)): **`23.45 → 29.25 tok/s` (`+24.73%`)** and **`41.09 → 26.89 MB/tok` (`-34.56%`)** on `code` @ `6.6 GB`, cutting SSD reads **`-33.25%` to `-48.92%`** across `2.0–6.6 GB` caches (`3.0 GB` `code` `25.16 → 28.21 tok/s`, `3.0 GB` `pitt` `26.82 → 28.30 tok/s`, `2.0 GB` `code` `20.57 → 24.94 tok/s`).
    - **Inkling 2 Mini** (`DMG2-SW`, `lam=4.0`): `0.029047` full-model KL (`< W3_g64 0.03632`), `+0.019853` ΔNLL, `92.27%` top-1, **`-66.03%` simulated LRU miss@32** (`0.271721 → 0.092314`, vs `-28.99%` `published_uniform_fast`; `-71.60%` at `lam=5.5` / `0.039003` KL, `-75.20%` at `lam=7.0` / `0.051449` KL, [inkling_dmg2_babel_2026-12-24.json](../results/inkling_dmg2_babel_2026-12-24.json)). `train/train_sticky_router.py` supports all 4 families including `qwen4_exp` (180B) and `deepseek_v41` (510B, exact `sqrt(softplus(x))` gate rule).
    - **Qwen3.8-Flash-Next 180B** (`DMG2-SW`, `lam=0.65`, `49.2 KB`): `0.08806` full-model KL (`< W3_g64 0.28951`), `+0.03297` ΔNLL, `91.54%` top-1 (`> W3_g64 83.77%`), **`-58.66%` simulated LRU miss@64** (`0.270505 → 0.111824`, vs `-13.45%` `published_uniform_fast`; `-45.37%` at `lam=0.45` / `0.05764` KL, `-33.87%` at `lam=0.30` / `0.039468` KL, [q180b_dmg2_babel_2026-12-28.json](../results/q180b_dmg2_babel_2026-12-28.json)).
  - **`DMG1` (`W_gate` fine-tuning on 120 `FineWeb-Edu` sequences):** Qwen4 `0.075927` KL / `-6.67%` miss@64 ([q4_sticky_router_babel_2026-12-24.json](../results/q4_sticky_router_babel_2026-12-24.json); live Base M4 [mac_q4_sticky_live_2026-12-24.json](../results/mac_q4_sticky_live_2026-12-24.json)); Inkling `0.028505` KL / `-19.89%` miss@32 ([inkling_sticky_router_babel_2026-12-24.json](../results/inkling_sticky_router_babel_2026-12-24.json)). At tight `3.0 GB` cache, speculative prefetch `MB/tok` still rises slightly because frozen early prefetch routers (`linear_k2`) predict the pre-sticky gate.

**Training prescription:**
1. **Co-distill early prefetch routers:** After training `DMG1` sticky gates, re-distill `linear_k2` / `mlp_k2_h512` / `xtok` against the **new sticky gate's** top-K distribution (using `router_*.py`) so speculative prefetch and sticky routing agree.
2. **Scale `DMG1` to 180B & 510B on multi-domain corpora:** Train on `10M+` tokens across web, code, chat, and agent trajectories (`max_kl <= 0.08`), where larger `E=256/512` MoEs have substantial routing redundancy.
3. **Upgrade `DMG1` → `DMG2` (EMA-conditioned temporal gate):** Add a tiny temporal context adapter `logits_t = x_t W_gate + α · EMA(x_{t-1..t-W}) W_sticky` so stickiness is conditioned on recent token trajectory without perturbing single-token gate weights globally.

---

## Pillar 3 — Learned 2-Bit Progressive Codebooks + Closed-Loop KL-Distilled `ResComp` (`DMC1`)

**Current baseline & diagnosis:**
- `tools/repack_2plane` and `2-plane` coarse loading cut `3.0 GB` SSD reads by `34%` on Qwen4 (`111.3 → 73.7 MB/tok`, [mac_q4_2plane_recovery_2026-12-24.json](../results/mac_q4_2plane_recovery_2026-12-24.json)), while naive 2-bit MSB truncation (`MXFP4_MSB2`) suffers `4.07–4.14` KL on DeepSeek and earlier open-loop MSE `ResComp` degraded `0.225 → 0.458` KL on 180B. With `train/train_rescomp.py`'s validation-shrink (`shrink=0.5`) and held-out closed-loop gate, `DMC1` on `thinkingmachines/Inkling-2-Mini` (`rank=128`, `84.9 MB`, [rescomp_inkling_r128_2026-12-27.json](../results/rescomp_inkling_r128_2026-12-27.json)) improved held-out `fast` KL from `0.106924 → 0.094055` (`-0.012869 ± 0.002197`, `top-1 0.8681 → 0.8743`, `ΔNLL +0.0792 → +0.0614`), and on `Qwen/Qwen4-35B-A3B` (`rank=128`, `shrink=1.0`, `125.8 MB`, [rescomp_q4_r128_2026-12-28.json](../results/rescomp_q4_r128_2026-12-28.json)) improved held-out `fast` KL from `0.360072 → 0.321775` (`-0.038297 ± 0.00641`, `top-1 0.7808 → 0.7870`, `ΔNLL +0.1466 → +0.0672`), and on `Qwen/Qwen3.8-Flash-Next` (`180B`, `rank=128`, `shrink=1.0`, `188.7 MB`, [rescomp_180b_r128_2026-12-28.json](../results/rescomp_180b_r128_2026-12-28.json)) improved held-out `fast` KL from `0.263358 → 0.247207` (`-0.016151 ± 0.005438`, `top-1 0.8142 → 0.8259`, `ΔNLL +0.0361 → +0.0450`).

**Training prescription:**
1. **Learned 2-bit coarse codebooks:** Optimize per-group/per-layer 4-centroid 2-bit reconstruction levels (stored alongside Plane 0) instead of raw MSB bit-chopping, preserving the bit-exact refinement plane for `exact` / fallback parity.
2. **Closed-loop KL distillation of `DMC1`:** Replace layer-local MSE with end-to-end KL distillation (`KL(p_full || p_coarse+DMC1)`) evaluated with the engine's actual `RoutingPolicy` (`beta`, `dynk`, `unbiasw`) and simulated LRU/hazard eviction in the loop.

---

## Pillar 4 — Multi-Domain High-Recall Early Prefetch & Cross-Token Routers

**Current baseline & diagnosis:**
- On flash-limited hardware (`iPhone 15 Plus`, `0.79 GB/s`), enabling `run-ahead=8` overlapped compute and dropped urgent `read_now` bursts by `-36.6%` (`2,748 → 1,743`, pushing `fast` decode to `6.01 tok/s` in [ios_iphone15_inkling_fast_overlap_2026-12-24.json](../results/ios_iphone15_inkling_fast_overlap_2026-12-24.json)).
- Further gains require reducing the remaining unpredicted misses (`1,743` `read_now` calls) via higher-recall early routers trained on `120M+` diverse tokens (`router_inkling2_loop.py`, `router_qwen4_moe.py`, `router_qwen4_exp.py`, `router_deepseek_v41.py`) co-targeted with the active `DMG1`/`DMG2` sticky gate.
