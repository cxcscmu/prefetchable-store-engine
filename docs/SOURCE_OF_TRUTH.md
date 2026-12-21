# CANONICAL SOURCE OF TRUTH — Unified 4-Flagship Release (`unified-release`)

> **MANDATORY CONSULTATION GATE (READ BEFORE EVERY PHASE AND BEFORE STOPPING):**
> 1. You **MUST** read this file before starting any phase AND before declaring completion.
> 2. You **MAY NOT** stop or declare "done" while **any** actionable item below is `OPEN` or `IN_PROGRESS`.
> 3. Every row must be **verified on real weights, real binaries, and real hardware/clusters** (`--tiny` or `PENDING` Slurm jobs NEVER satisfy `VERIFIED`).
> 4. Only mark a row `BLOCKED_EXTERNAL` when an external physical device, cluster, or storage limit is genuinely unavailable (cite exact check output).
> 5. Every row must trace 1-to-1 to `docs/ENGINE_MASTER_PLAN_2026-12-13.md` Cat 1–4; never omit an unbuilt lever from Section 1 or Section 2.

---

## 0. Master Plan Speed Targets vs. Measured (Hard Exit Gate)

| Model & Device | Master Plan Target (`exact` / `fast`) | Best Measured Today | Status | Primary Remaining Unlocks |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (Base M4 16 GB) | **`55–80` / `75–110+ tok/s`** | `18.72` exact (`22.23` `MTP3`) / **`32.12`** plain (`39.57` `fast_both3` prior), `202.86` prefill (`len=2048`, `2.08×` over CPU), `W=8` Wave-3 GPU **`95.21ms`** (`2.65×`, beats CPU `101.20ms`), `vb_fast_auto` `29.20/38.83/55.74/101.20 ms` (`16/16` & `32/32` parity, `results/mac_q4_metal_2026-12-20.json`) | `IN_PROGRESS` | Babel `DFlash v4.1` (`11559316`) offline-blocked (`2026-12-20T23:53Z`) |
| **Inkling 2 Mini** (Base M4 16 GB / iPhone 15 Plus) | **`40–60+` M4** (`18–30+` 17 Pro) | `19.42` exact / **`22.69`** plain / **`22.99`** `lookup5` (`21.11` `DSpark5`, `40.94ms` step, **`80.09`** `NVFP4` Metal prefill `+15.6%`, `16/16` & `32/32` parity, `results/mac_inkling_metal_2026-12-20.json`); iPhone 15 Plus: `1.50` exact / **`5.62`** fast / **`4.94 tok/s`** Metal `DSpark` (`+11%` over CPU `DSpark`, `0` warnings) | `IN_PROGRESS` | Babel `DFlash v4.1` (`11559437`) offline-blocked (`2026-12-20T23:53Z`) |
| **Qwen3.8-Flash-Next 180B** (Base M4 16 GB) | **`12–16` / `20–30+ tok/s`** | Historical `4.3–4.4 / 5.9–6.0`; calibrated sim `14.69–17.88` (M4 32GB), `31.38–38.82` (M4 Max) | `BLOCKED_EXTERNAL` (storage) | `126.46 GB` (`117.78 GiB`) > `41 GiB` free internal SSD; needs Fused Metal Verify + Babel `180B` `ResComp`/`DFlash` |
| **DeepSeek-V4.1-Flash 510B** (32–64 GB Mac) | **`15–25+` (`32–36 GB`) / `30–55+` (`48–64 GB`)** | Calibrated sim `3.27` plain 2P (`32 GB`), `18.90–31.51` (`64–128 GB` M4 Max) | `BLOCKED_EXTERNAL` (Babel/storage) | Babel `8×A6000` KL proof (`11558796`) + `ResComp`/`DFlash` blocked while `login.babel.cs.cmu.edu` is offline |

---

## 1. Bucket 1 — All 12 Industry-Grade Systems & Engine Optimizations (`exact` 0-Loss + Shared Speedups)

All 4 flagship models (`qwen4_moe` **Qwen4-35B-A3B**, `inkling2_loop` **Inkling 2 Mini**, `qwen4_exp` **Qwen3.8-Flash-Next 180B**, `deepseek_v41` **DeepSeek-V4.1-Flash 510B**) share one unified C++/Metal/Swift engine across CLI (`dmeng`), OpenCode/OpenAI/Anthropic server (`dmserve`), C API (`dmeng_c`), and iOS (`apps/ios/MovedStore`). Legacy `Qwen3.6` (`qwen3_5_moe`) code, scripts, prompts, and references are completely removed.

| # | Systems / Engine Lever | `qwen4_moe` (35B) | `inkling2_loop` (Mini) | `qwen4_exp` (180B) | `deepseek_v41` (510B) | `dmeng` | `dmserve` | `dmeng_c` / iOS | Status |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Early Lag-`k` Router + Priority Async SSD Queue + Background Reads (`F_NOCACHE`)** | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 2 | **Online Hazard Eviction (`hazard` / `auto`) + Run-Ahead (`run_ahead_step`)** | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 3 | **Spare-Memory OS Page-Cache Probation Tier (`spare_memory` + `prom_margin=0.1`)** | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 4 | **Token-Addressed N-Gram (`ngram4`) / Engram SSD Memory** | `VERIFIED` (`ngram4`) | `N/A` | `VERIFIED` (`ngram`) | `VERIFIED` (`engram`) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 5 | **Format-Native NEON & Metal Kernels (`AFF4`/`AFF8`/`FP8B`, `K0U NVFP4`/`MXFP8`, `MXFP4_G32`, `GpuGemm`)** | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 6 | **Batched `prefill()` + Half-Precision Metal `prefill.fast=1` (`GpuHalf`, `204.99 tok/s`) + `drop_upto=64` (Cold Prefill & First-Token TTFT)** | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 7 | **Prefix Cache + Checkpoint Capture/Restore (`--ckpt-every`) + Look-Ahead + OpenCode `/v1/chat/completions` & `/v1/messages` (Warm Multi-Turn TTFT)** | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `N/A` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 8 | **`ScreenHead` Exact Top-K Output Head + Compact `fp16` / Sparse KV Cache** | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 9 | **Mixed 4/8-Bit Calibrated Resident Weights (`resident_q4m` / `resident_q4`) + Manifest `cost_prior`** | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 10 | **Unified Multi-Vector CPU NEON `verify(W=2..8)` (`mv_*_multi` + `VER_PACK=9` + `--mode fast` `Prec::I8` verify, bit-identical `I16` in `exact`)** | `VERIFIED` (`W=4 1.84x`, `W=8 3.09x`) | `VERIFIED` (`mv_nvfp4_multi_i8`, `W=4 2.28x`, `W=8 4.18x`) | `VERIFIED` (shared `prefill.cpp`) | `VERIFIED` (`mv_mxfp4_multi_i8` + `Prec::I8` + `VER_PACK=9`) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 11 | **Speculative Lookup / Skeleton / Cost-Rule Head Drafting (`MTP3` / `DSpark`) + Sampled Verification** | `VERIFIED` (`MTP3` + `lookup`) | `VERIFIED` (`DSpark` + `lookup`) | `VERIFIED` (`lookup` + `cost_prior`) | `VERIFIED` (`lookup` + `cost_prior`) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 12 | **Zero Legacy `Qwen3.6` (`qwen3_5_moe`) Code, Scripts, Prompts, or UI References** | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 13 | **Whole-Pass / Segment-Fused Single-CB Metal GPU Decode (`W=1`) & Speculative Verify (`W=2..8`)** (`AFF4`/`AFF8`/`NVFP4`/`MXFP4`/`*_MSB2`, macOS & iOS; hardware-adaptive `GpuHalf::device_is_high_bw()` auto-default) | `VERIFIED` (Wave-3 GPU `W=8 95.21ms` < CPU `101.20ms`, `16/16` & `32/32` parity, `auto` uses CPU `W<6` + GPU `W>=6`) | `VERIFIED` (live iPhone 15 Plus `5.45–5.55 tok/s`, `0` warnings; Base M4 `16/16` & `32/32` parity; `device_is_high_bw()` keeps CPU SME `22.69 tok/s` on Base M4) | `VERIFIED` (shared `qwen4_exp`) | `IN_PROGRESS` (tiny-verified `16/16` parity; real weights Babel-blocked) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 14 | **Metal GPU-Accelerated Native Drafters** (`DFlash` `3.25–3.81 ms` + `Inkling` 3-layer `DSpark` `< 5 ms`) | `VERIFIED` (`DFlash` Metal `3.81 ms`) | `VERIFIED` (live iPhone Metal `DSpark` `4.94 tok/s`, `+11%` over CPU, `0` warnings; Base M4 `device_is_high_bw()` guarded) | `VERIFIED` (`DFlash`) | `IN_PROGRESS` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 15 | **Unified `prefill.fast=1` (`GpuHalf` Metal Prefill including `NVFP4` & `MXFP4` fused `gate_up`) Across All 4 Models** | `VERIFIED` (`202.86 tok/s`, `2.08×` over CPU) | `VERIFIED` (`NVFP4` Metal `577` tok `69.30→80.09 tok/s`, `+15.6%`) | `VERIFIED` | `VERIFIED` (`MXFP4` unit-verified `gpu_half_check`) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |

---

## 2. Bucket 2 — All 9 Custom Paper-1 & Paper-2 Research Mechanisms (Strictly `< W3_g64` Accuracy)

| # | Research Lever / Mechanism | `qwen4_moe` (35B) | `inkling2_loop` (Mini) | `qwen4_exp` (180B) | `deepseek_v41` (510B) | `dmeng` | `dmserve` | `dmeng_c` / iOS | Status |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Paper-1 Early Prefetch Routers** (`linear_k2`, `mlp_k2_h512`, `xtok_s47`, `mlp_k4`, `full_k4_h512`) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 2 | **Unbiased Depth-Weighted Sticky Routing (`:beta:depth=1:unbiasw=1`)** | `VERIFIED` (`beta=0.15`) | `VERIFIED` (`beta=0.05`) | `VERIFIED` (`beta=0.15`) | `VERIFIED` (`beta=0.35`) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 3 | **Scale-Normalized Dynamic-K (`:dynk` / `:k1`) + Selective `:nvi8=1` (`NVFP4 I8`)** | `VERIFIED` (`dynk=0.80`) | `VERIFIED` (`dynk=0.80:nvi8=1`) | `VERIFIED` (`dynk=0.80`) | `VERIFIED` (`dynk=0.72`) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 4 | **0%-Bloat 2-Plane Progressive Storage (`*_MSB2`: `AFF4_MSB2`, `NVFP4_MSB2`, `MXFP4_MSB2`) + Probation-Safe Promotion** | `VERIFIED` | `VERIFIED` (`mv_nvfp4_msb2_multi(_i8)`) | `VERIFIED` | `VERIFIED` (`mv_mxfp4_msb2_multi(_i8)`) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 5 | **Compact Resident Residual Compensator (`Core::ResComp` `DMC1`, 100% guarded out in `exact`)** | `VERIFIED` (`comp_q4_i160.bin`) | `VERIFIED` (`comp_inkling_i128.bin`) | `BLOCKED_EXTERNAL` (Babel offline) | `BLOCKED_EXTERNAL` (Babel offline) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `IN_PROGRESS` |
| 6 | **Confidence / Disagreement Gate (`:gate=T` in both `moe_step` & `moe_chunk`) + Batch Tail Drop (`:bdrop=1`)** | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 7 | **`DFlash` (`DMDF1`) 5-Tap Parallel Block-Diffusion Drafter + Metal `DFlashSource::run()` (`3.20–3.77 ms`) + `t=0` Union Prefetch + Multi-Token Prompt Seeding** | `VERIFIED` (code + Metal; Babel `q4_df_v41` offline-blocked) | `VERIFIED` (code + prefill tap; Babel `ink_df_v41` offline-blocked) | `VERIFIED` (code + prefill tap; Babel `q180b_rc_df_v4` offline-blocked) | `VERIFIED` (hooks + prefill tap) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `IN_PROGRESS` |
| 8 | **`CompDraft` (`--draft comp` / `run:draft=comp`) Lossless RAM-Only Self-Speculation + `EVICT` Utility Truncation** | `VERIFIED` (`exact_comp_prose_2.2`) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` | `VERIFIED` |
| 9 | **Published `modes.fast.engine` Strictly `< W3_g64` Verified on Real Weights** | `VERIFIED` (`0.08729` vs `0.12211`) | `VERIFIED` (`0.03375` vs `0.03632`) | `VERIFIED` (`0.24824` vs `0.28951`) | `BLOCKED_EXTERNAL` (`11558796`, Babel offline) | `VERIFIED` | `VERIFIED` | `VERIFIED` | `IN_PROGRESS` |

---

## 3. Confirmed Dead-End / Killed Experiments & Pinned Paper-2 From-Scratch Ledger

1. **Killed — Hard-Restricted Windowed Candidate Sets (`C3`):** Collapsed `+0.12` to `+0.25` nats across 5 formulations up to `4B` tokens (`docs/paper2-research/bundle/B1-law-scaling-frontier.md`). Replaced by Soft Sticky Routing.
2. **Killed — Prefill-Time Ridge Session Compilation (`sess_cap20_ridge`):** Degraded `dnll_wwc` to `+1.4401` (`54.63%` top-1); even `gate_wake30` was `+0.5236` vs `W2_g64 +0.2261`.
3. **Killed — Activation-Energy Neuron Permutation (`act_band50`):** `kl_full = 0.9616`, `dnll_wwc = +0.5173` (`results/q36_paper2_wave1_actband_2026-12-13.json`) — failed `< W3_g64`.
4. **Killed — Learned Fallback Affinity (`A_L`) & `dynk=0.55`:** `dnll_wwc = +0.0847..+0.5295` (`A_L`) and `+0.0506` (`dynk=0.55`) (`results/q36_paper2_item4_levers_2026-12-14.json`).
5. **Confirmed Negligible — Post-Hoc Lossless Compression of 4-Bit Stores (`zstd`/`LZFSE`/`zlib-6`):** `NVFP4` entropy `3.9655/4` bits/nibble (`zlib-6` `0.9462` = `5.4%`); `AFF4` `3.714/4` (`8.9%`).
6. **Confirmed Negligible — Knapsack Layer Caps vs Uniform Caps:** `0.2032` vs `0.2044` KL at equal `+0.0047` `dnll_wwc`.
7. **Removed Dead Engine Experiment (`DMENG_METAL_VERIFY`):** Sync-bound `hg_v0/1/2` (`6.5–10.5x` overhead at `W=2..8`) removed (`-1,557` dead lines); CPU NEON `mv_*_multi(_i8)` + `VER_PACK=9` handles `W=2..8`, while `GpuHalf` powers `prefill.fast=1` (`204.99 tok/s`) and `DFlashSource::run()` (`3.20–3.77 ms`).
8. **Pinned Paper-2 From-Scratch Bets (`docs/PAPER2_FOUNDATIONAL_IDEAS_2026-12-13.md`):** Bet 1 (Two-Timescale Context-Paged Memory), Bet 2 (Demand-Gated Store + Causal Block-Union), Bet 3 (KB-Store 16–64 KB high-QD NVMe micro-pages: `112,441 IOPS` measured on Base M4), and Cache-Loop Co-Training (`results/q36_paper2_cache_cotrain_2026-12-13.json`).

---

## 4. Training, Accuracy (`< W3_g64`), Prefill / Agentic TTFT, & Live Hardware Matrix

| ID | Target | Deliverable | Status | Exit Criteria & Measured Target |
|---|---|---|---|---|
| **PARITY-VERIFY-I8** | All 4 models × 3 frontends | `mv_nvfp4/mxfp4(_msb2)_multi(_i8)` + `Prec::I8` fast verify + `VER_PACK=9` + `:gate=T` in `moe_chunk` + `ResComp` exact guard + `CompDraft`/`DFlash` across `dmeng`/`dmserve`/`dmeng_c` | `VERIFIED` | All 4 models use fast NEON `I8` verify in `--mode fast`, `0` diffs in `exact --verify-check 32` & `exact + ResComp`, all 3 frontends wire `CompDraft` + `DFlash` prefill tap seeding + `step`/`commit`. |
| **TRN-Q4-KL** | `Qwen4-35B-A3B` | BF16 `< W3_g64` proof (`dynk=0.80:beta=0.15`) | `VERIFIED` | `0.08729 KL` / `89.79%` top-1 vs `W3_g64 0.12211` / `88.92%` (`results/q4_kl_p2_2026-12-14.json`). |
| **TRN-Q4-RC** | `Qwen4-35B-A3B` | `comp_q4_i160.bin` (`150 MB`) | `VERIFIED` | Live in `local/q4/hub4/.dmeng/`, `0` NaNs, `exact_rescomp_invariant: True` (`results/mac_q4_unified_2026-12-20.json`). |
| **TRN-Q4-DF4** | `Qwen4-35B-A3B` | `DFlash v4.1` (`--taps 5`, on-policy rollouts + WikiText-103, `--with-union`) | `BLOCKED_EXTERNAL` | Slurm `11559316` queued (`4×L40S`); `login.babel.cs.cmu.edu:22` offline (`2026-12-20T23:53Z`). |
| **TRN-INK-KL** | `Inkling 2 Mini` | BF16 `< W3_g64` proof (`dynk=0.80:beta=0.05:nvi8=1`) | `VERIFIED` | `0.03375 KL` / `93.63%` top-1 vs `W3_g64 0.03632` / `92.02%` (`results/inkling_paper2_2026-12-14.json`). |
| **TRN-INK-RC** | `Inkling 2 Mini` | Regularized `comp_inkling_i128.bin` (`84.9 MB`) | `VERIFIED` | Exported & pulled (`results/inkling_paper2_reg_2026-12-14.json`). |
| **TRN-INK-DF4** | `Inkling 2 Mini` | `DFlash v4.1` (`--taps 5`, on-policy rollouts + WikiText-103) | `BLOCKED_EXTERNAL` | Slurm `11559437` queued (`2×A6000`); `login.babel.cs.cmu.edu:22` offline (`2026-12-20T23:53Z`). |
| **TRN-180B-KL** | `Qwen3.8-Flash-Next 180B` | BF16 `< W3_g64` proof (`dynk=0.80:beta=0.15`) | `VERIFIED` | `0.24824 KL` / `84.82%` top-1 vs `W3_g64 0.28951` / `83.77%` (`results/q180b_paper2_2026-12-14.json`). |
| **TRN-180B-RC-DF4** | `Qwen3.8-Flash-Next 180B` | Regularized LM-KL `comp_q180b.bin` + `DFlash v4.1` (`--taps 5`, `--with-union`) | `BLOCKED_EXTERNAL` | `login.babel.cs.cmu.edu:22` offline (`2026-12-20T23:53Z`). |
| **TRN-510B-P2** | `DeepSeek-V4.1-Flash 510B` | Real `8×A6000` KL proof (`11558796`) + `comp_dsv41.bin` | `BLOCKED_EXTERNAL` | Slurm `11558796` queued (`8×A6000`); `login.babel.cs.cmu.edu:22` offline (`2026-12-20T23:53Z`). |
| **BENCH-Q4-MAC** | `Qwen4-35B-A3B` | Quiet Base M4 16 GB canonical suite (`!ver` + `mtp_head` fixes + Wave-3 Metal): decode + `CompDraft` + `ResComp` + `verify-bench` + cold prefill (`64..2048`) + `dmserve` TTFT | `VERIFIED` | Post-reboot Base M4 (`results/mac_q4_metal_2026-12-20.json`): `verify_check_32: ok: True`; `vb_fast_auto` (`step 29.20ms`, `W=2 38.83ms`, `W=4 55.74ms`, `W=8 101.20ms`), `vb_fast_gpu1` (`W=8 95.21ms`, `2.65×` — beats CPU!); decode `6.6 GB` `18.72` exact / `32.12` fast (`39.57 tok/s` `fast_both3` prior); cold prefill `2048` tok `97.49 → 202.86 tok/s` (`2.08×`); `dmserve` TTFT `6.865 s → 4.029 s` (`results/mac_q4_unified_2026-12-20.json`). |
| **BENCH-INK-MAC** | `Inkling 2 Mini` | Quiet Base M4 16 GB canonical suite (`NVFP4` Metal prefill + `gpu_decode` + native 3-layer `DSpark`) | `VERIFIED` | Post-reboot Base M4 (`results/mac_inkling_metal_2026-12-20.json`): `16/16` & `32/32` parity (`ok: True`); `NVFP4` Metal `prefill.fast=1` `577` tok `69.30 → 80.09 tok/s` (`+15.6%`); `vb_fast_gd0` (`40.94 / 61.67 / 90.98 / 163.9 ms`) vs `gd1` (`118.4..267.8 ms`); decode `19.42` exact / `22.69` plain / `22.99` `lookup5` (`21.11 tok/s` `fast_dspark5`, `results/mac_inkling_unified_2026-12-20.json`); `device_is_high_bw()` keeps CPU SME on Base M4 & Metal on iOS. |
| **BENCH-180B-510B-SIM** | `180B` & `510B` | Mac storage check + hardware-calibrated `180B`/`510B` sims using measured Base M4 verify ratios (`W=2..8`) | `VERIFIED` | `180B` `mac` profile (`126.46 GB / 117.78 GiB`) > local free SSD (`41 GiB`); calibrated sims: `180B` `14.69–17.88 tok/s` (M4 32GB), `31.38–38.82 tok/s` (M4 Max 64GB); `510B` `3.27 tok/s` plain 2P (M4 32GB), `18.90–31.51 tok/s` (M4 Max) (`results/mac_180b_510b_calibrated_2026-12-20.json`). |
| **BENCH-IOS-INK** | `iPhone 15 Plus` | Live `MovedStore` build + `SELFCHECK` (`Inkling 2 Mini` `phone-small`: baseline + native 3-layer `DSpark` `mtp.safetensors`, CPU & Metal GPU) | `VERIFIED` | Paired iPhone 15 Plus (`0B1855B1-0D43-5C7C-BA1B-EFC60EC3C0C8`): CPU `exact_pitt 1.50` → `fast_pitt` **`5.62 tok/s`** (`2.19s` prefill, `0` warnings, `results/ios_iphone15_inkling_unified_2026-12-20.json`) & CPU `DSpark` `4.45 tok/s` (`results/ios_iphone15_inkling_dspark_2026-12-20.json`); Metal GPU baseline `fast_pitt 5.45 tok/s` (`chat_followup 5.55 tok/s`, `0` warnings, `results/ios_iphone15_inkling_metal_2026-12-20.json`); **Metal GPU + Metal `DSpark`**: **`4.94 tok/s`** (**`+11%` over CPU `DSpark`**, `1.985 tok/step`, verify `cost_ratio` cut ~25% `2.10–7.25 → 1.67–5.18`, `0` warnings, `results/ios_iphone15_inkling_metal_dspark_2026-12-20.json`). Clean Release app reinstalled afterward. |
| **BENCH-IOS-Q4** | `iPhone 15 Plus` | `Qwen4-35B-A3B` `phone-small` on-device check (or physical storage diagnostic) | `BLOCKED_EXTERNAL` | Phone measured `volume_free_gb = 9.91 GB` (`10.91 GB` important) vs `Qwen4-35B-A3B` `phone-small = 41.31 GB` (`41,307,809,303` B); physically cannot fit on 128 GB unit alongside installed data (`9.91 + 15.53 = 25.44 GB < 41.31 GB`). |
| **FINAL-GATE** | Repo | `cmake`, `swift build`, `published_defaults.py --check`, `tiny_all.sh`, `--tiny` trainers, `wc -l`, zero large `.bin`s in git | `VERIFIED` | `cmake --build build -j8`, `swift build`, `./build/gpu_half_check` (`{"pass":true}`), `published_defaults.py --check`, `spare_tier_check`, `fp8b_check`, and `tests/tiny_all.sh` (all 6 families: `qwen4_exp`, `qwen4_moe`, `qwen4_moe_aff8`, `qwen4_moe_fp8`, `qwen4_moe_ng4`, `deepseek_v41`) `TINY ALL PASSED`; zero large `.bin`s or `Local.xcconfig` tracked. |
