# Unified 4-Flagship Inference Engine — Release Checklist & Scorecard

**Branch:** `unified-release` ([`prefetchable-store-unified`](file:///Users/jalenluorion/Documents/research-playground/deep-memory/local/flash/github/prefetchable-store-unified))  
**Core Narrative (Paper-1 Thesis):** *Model capacity is an addressing limit, not a storage limit.* Routed experts stay untouched on SSD in contiguous page-aligned records; tiny in-memory early routers predict upcoming expert addresses several layers ahead so NVMe reads overlap computation. One clean C++/Metal/Swift engine powers **all 4 flagship models** (`Qwen4-35B-A3B`, `Inkling 2 Mini`, `Qwen3.8-Flash-Next 180B`, `DeepSeek-V4.1-Flash 510B`) through the same `exact` (100% lossless bit-identical to stored weights) and `fast` (Paper-2 research stack strictly beating `< W3_g64` weight quantization) interface. Legacy `Qwen3.6` (`qwen3_5_moe`) is cleanly removed.

---

## 1. Two-Bucket Feature Matrix (Applied Uniformly Across All 4 Flagships)

### Bucket 1 — Industry-Grade Systems & Engine Optimizations (`exact` 0-Loss + Shared Speedups)
| Lever | `Qwen4-35B-A3B` | `Inkling 2 Mini` | `Qwen3.8-Flash-Next 180B` | `DeepSeek-V4.1-Flash 510B` |
|---|---|---|---|---|
| **Decode Path & Metal `GpuHalf` `verify()`** | CPU SME + Metal `GpuHalf` `verify()` (`26.59–27.62 tok/s` code w/ `MTP3`, `28.54–32.09` prose) | CPU+GPU split + Metal `GpuHalf` `verify()` (`19.94` fast) | Shared `qwen4_exp` CPU SME + Metal `GpuHalf` `verify()` | Metal `GpuHalf` `verify()` + `run_ahead_step` (`picks: 6, depth: 1`) |
| **Batched `prefill()` + Half-Precision `prefill.fast: 1`** | `165.7 tok/s` (`2048` tok), `152.5` (`1024`), `58.7` (`64` tok `drop_upto`) | Batched `prefill()` + `prefill.fast: 1` (`1024` tok `65.38 → 73.80 tok/s`) | Batched `prefill()` + `prefill.fast: 1` | Batched `prefill()` + `prefill.fast: 1` + Metal `add_mxfp4` (`experts: 0.4`) |
| **Agentic Multi-Turn Serving (`dmserve.py --demo`)** | Prefix cache (`2,276` pos reused; `6.62 s → 0.99 s` TTFT) + `/v1/messages` | Prefix cache + `/v1/messages` | Prefix cache + `/v1/messages` | Prefix cache + `deepseek_v41` + `/v1/messages` |
| **`ScreenHead` Exact Top-K Head + Compact `fp16` KV** | Done | Done | Done | Done (`4×` smaller sparse KV; `48/48` greedy) |
| **Format-Specific NEON / Metal Kernels** | `AFF4` + `AFF8` + `FP8B` + Metal `GpuGemm` | `K0U` `NVFP4` (`0.178 cyc/B`) + `:nvi8=1` (`0.134`) + `MXFP8` + Metal `NVFP4`/`MXFP8` | `AFF4` + `FP8B` + Metal `GpuGemm` | `MXFP4_G32` NEON + Metal `add_mxfp4` (`5,963,518` outputs / `0` bit diffs) |
| **Unified CLI / OpenCode (`dmserve`) / C API / iOS** | Done | Done (live iPhone 15 Plus `5.36 tok/s` fast) | Done | Done |

### Bucket 2 — Custom Paper-1 & Paper-2 Research Mechanisms (`< W3_g64` Accuracy)
| Mechanism | `Qwen4-35B-A3B` | `Inkling 2 Mini` | `Qwen3.8-Flash-Next 180B` | `DeepSeek-V4.1-Flash 510B` |
|---|---|---|---|---|
| **Paper-1 Early Prefetch Routers** | `linear_k2`, `mlp_k2_h512` | `linear_k2`, `xtok_s47` | `mlp_k4` | `full_k4_h512` |
| **Unbiased Depth-Weighted Sticky (`:beta:depth:unbiasw=1`)** | `beta=0.15` (`Core`) | `beta=0.05` (`Core`) | `beta=0.15` (`Core`) | `beta=0.35` (`Core`) |
| **Scale-Normalized Dynamic-K (`:dynk` / `:k1`)** | `dynk=0.80` (sum `1.0`) | `dynk=0.80:nvi8=1` (sum `8.0`) | `dynk=0.80` (sum `1.0`) | `dynk=0.72` (sum `1.5`) |
| **Universal `0%`-Bloat 2-Plane Progressive Store** | `AFF4_MSB2` Done | `NVFP4_MSB2` Done (`nv_i16_check` PASS) | `AFF4_MSB2` Done | `MXFP4_MSB2` Done (`mxfp4_check` PASS) |
| **`ResComp` (`DMC1`) + `train_rescomp.py` + `train_dflash.py`** | `DMC1` f32/f16 loader + `--tiny` PASS | `DMC1` f32/f16 loader + `--tiny` PASS | `DMC1` f32/f16 loader + `--tiny` PASS | `DMC1` f32/f16 loader + `--tiny` PASS |
| **`CompDraft` + `EVICT` + Batch Tail Drop (`:bdrop=1`)** | Done (`draft.cpp` / `moe_chunk.cpp`) | Done (`Core`) | Done (`Core`) | Done (`Core`) |
| **Real-Weight Babel `< W3_g64` Proof** | **`0.08729` KL / `89.79%` top-1** vs `W3_g64 0.12211` (`q4_kl_p2_2026-12-14.json`) | **`0.03375` KL / `93.63%` top-1** vs `W3_g64 0.03632` (`inkling_paper2_2026-12-14.json`) | **`0.24824` KL / `84.82%` top-1** vs `W3_g64 0.28951` (`q180b_paper2_2026-12-14.json`) | `8×H200` router (`+0.0016` ΔNLL); `8×A6000` KL queued (`11558796`, Babel offline) |

---

## 2. Final Verification Scorecard (Synced with [SOURCE_OF_TRUTH.md](SOURCE_OF_TRUTH.md))
- [x] **Base M4 16 GB Mac (`Qwen4-35B-A3B` `hub4`):** Clean post-reboot [`mac_q4_metal_2026-12-20.json`](../results/mac_q4_metal_2026-12-20.json) & [`mac_q4_unified_2026-12-20.json`](../results/mac_q4_unified_2026-12-20.json) (`exact+ResComp` `0` diffs, `verify_check_32` `ok: True`, `vb_fast_auto` `29.20/38.83/55.74/101.20 ms`, Wave-3 Metal `W=8` **`95.21 ms`** < CPU `101.20 ms`, `6.6 GB` `18.72–21.44` exact → `32.12` plain fast → **`39.57 tok/s`** `fast_both3`, `2048`-tok Metal prefill **`202.86 tok/s`** (`2.08×`), `dmserve` TTFT `6.87 s → 4.03 s`).
- [x] **Base M4 16 GB Mac (`Inkling 2 Mini` `mac` + `DSpark`):** Clean post-reboot [`mac_inkling_metal_2026-12-20.json`](../results/mac_inkling_metal_2026-12-20.json) & [`mac_inkling_unified_2026-12-20.json`](../results/mac_inkling_unified_2026-12-20.json) (`16/16` & `32/32` parity `ok: True`, `exact_dspark_invariant: True`; `NVFP4` Metal `prefill.fast=1` `577` tok `69.30 → 80.09 tok/s` (`+15.6%`); `6.6 GB` `14.75–19.42` exact → **`22.69–22.99 tok/s`** plain/lookup, `21.11 tok/s` `fast_dspark5`; `dmserve` TTFT `11.15 s → 4.29 s`).
- [x] **Plugged-in iPhone 15 Plus (`Inkling 2 Mini` `phone-small` `15.53 GB`):** Live [`ios_iphone15_inkling_unified_2026-12-20.json`](../results/ios_iphone15_inkling_unified_2026-12-20.json) & [`ios_iphone15_inkling_metal_dspark_2026-12-20.json`](../results/ios_iphone15_inkling_metal_dspark_2026-12-20.json) (`exact` `1.50 tok/s` → Paper-2 `fast` **`5.62 tok/s` (`3.75×`)**, **`2.19 s` prefill (`3.05×`)**, **Metal GPU + Metal `DSpark` `4.94 tok/s` (`+11%` over CPU `DSpark`, `1.985 tok/step`, `0` warnings)**). *Note:* `Qwen4-35B-A3B` `phone-small` (`41.31 GB`) exceeds this 128 GB phone's `9.91 GB` free space.
- [x] **Babel Real-Weight `< W3_g64` Proofs & External Queue:** `qwen4_moe` (`0.08729` vs `0.12211`), `inkling2_loop` (`0.03375` vs `0.03632`), and `qwen4_exp` (`0.24824` vs `0.28951`) verified. Remaining Babel training (`11559316`, `11559437`, `11558796`, `q180b_rc_df_v4`) documented in [SOURCE_OF_TRUTH.md](SOURCE_OF_TRUTH.md) as `BLOCKED_EXTERNAL` while `login.babel.cs.cmu.edu` is offline.
- [x] **Clean Unified Codebase & Full Regression Gate Passed:** Modular `gpu_half*.mm` + hardware-adaptive `GpuHalf::device_is_high_bw()`, `cmake --build build -j8`, `swift build`, `published_defaults.py --check`, `fp8b_check`, `spare_tier_check`, `gpu_half_check`, `dflash_check`, and `zsh tests/tiny_all.sh` across all 6 families (`TINY ALL PASSED`).
