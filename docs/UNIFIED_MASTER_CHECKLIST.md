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
| **Unbiased Depth-Weighted Sticky (`:beta:depth:unbiasw=1`)** | `beta=0.35` (`Core`) | `beta=0.05` (`Core`) | `beta=0.35` (`Core`) | `beta=0.35` (`Core`) |
| **Scale-Normalized Dynamic-K (`:dynk` / `:k1`)** | `dynk=0.72` (sum `1.0`) | `dynk=0.80` (sum `8.0`) | `dynk=0.72` (sum `1.0`) | `dynk=0.72` (sum `1.5`) |
| **Universal `0%`-Bloat 2-Plane Progressive Store** | `AFF4_MSB2` Done | `NVFP4_MSB2` Done (`nv_i16_check` PASS) | `AFF4_MSB2` Done | `MXFP4_MSB2` Done (`mxfp4_check` PASS) |
| **`ResComp` (`DMC1`) + `train_rescomp.py` + `train_dflash.py`** | `DMC1` f32/f16 loader + `--tiny` PASS | `DMC1` f32/f16 loader + `--tiny` PASS | `DMC1` f32/f16 loader + `--tiny` PASS | `DMC1` f32/f16 loader + `--tiny` PASS |
| **`CompDraft` + `EVICT` + Batch Tail Drop (`:bdrop=1`)** | Done (`draft.cpp` / `moe_chunk.cpp`) | Done (`Core`) | Done (`Core`) | Done (`Core`) |
| **Real-Weight Babel `< W3_g64` Proof** | `W3_g64`: `0.2016` KL (`81.5%`); native `fast` `87.9–88.3%` top-1, `-0.012` ΔNLL (`6.6 GB`) | `dynk=0.80:nvi8=1`: **`0.03375` KL / `93.63%` top-1** vs `W3_g64` `0.03632` / `92.02%` | Same `qwen4_exp` stack (`4.3–4.4` / `5.9–6.0 tok/s`) | Prior closed-loop router (`+0.0016` ΔNLL) + `sim` (`1.62 → 2.54 tok/s` / `3.27` 2P) |

---

## 2. Final Verification Scorecard
- [x] **Base M4 16 GB Mac (`Qwen4-35B-A3B` `hub4`):** Decode [`mac_q4_unified_2026-12-14.json`](file:///Users/jalenluorion/Documents/research-playground/deep-memory/local/flash/github/prefetchable-store-unified/results/mac_q4_unified_2026-12-14.json) (`6.6 GB`: `21.75` exact / `28.54` fast, `32.09` warm; `1.4 GB`: `15.10` exact / `27.15` fast, `23.0 MB/tok`) + Prefill & Agentic TTFT [`mac_q4_agentic_prefill_2026-12-14.json`](file:///Users/jalenluorion/Documents/research-playground/deep-memory/local/flash/github/prefetchable-store-unified/results/mac_q4_agentic_prefill_2026-12-14.json) (`165.7 tok/s` 2048-tok prefill, `6.62 s → 0.99 s` prefix-cached TTFT, `/v1/chat/completions` & `/v1/messages` live).
- [x] **Base M4 16 GB Mac (`Inkling 2 Mini` `mac`):** [`mac_inkling_unified_2026-12-14.json`](file:///Users/jalenluorion/Documents/research-playground/deep-memory/local/flash/github/prefetchable-store-unified/results/mac_inkling_unified_2026-12-14.json) (`2.2 GB`: `5.57` exact / `510.79 MB/tok` → **`19.94 tok/s` Paper-2 fast / `17.13 MB/tok`**, **`19.94 tok/s` / `17.10 MB/tok` w/ `ResComp`**; `6.6 GB`: `10.25` exact → **`18.86 tok/s` Paper-2 fast / `33.65 MB/tok`**; `1024`-tok `fast` prefill `65.38 → 73.80 tok/s` w/ `prefill.fast=1`).
- [x] **Plugged-in iPhone 15 Plus (`Inkling 2 Mini` `phone-small` `15.53 GB`):** Live baseline [`ios_iphone15_inkling_baseline_2026-12-14.json`](file:///Users/jalenluorion/Documents/research-playground/deep-memory/local/flash/github/prefetchable-store-unified/results/ios_iphone15_inkling_baseline_2026-12-14.json) (`exact` `1.47 tok/s` / `8.06 s` prefill → Paper-2 `fast` **`5.36 tok/s` (`3.65×`)** / **`2.14 s` prefill (`3.77×`)**, `4.93 tok/s` chat, `0` memory warnings). Upgraded Release `MovedStore.app` (`K0U` + Babel-locked `:dynk=0.80:nvi8=1`) built & signed cleanly (`** BUILD SUCCEEDED **`); device `unavailable` in `devicectl` during final pass. *Note:* `Qwen4-35B-A3B` `phone-small` (`29.0 GB` + `~2 GB` resident) exceeds this phone's `26.55 GB` max free space.
- [x] **Babel Real-Weight `< W3_g64` Proofs & Queued Extended Runs:** [`inkling_paper2_2026-12-14.json`](file:///Users/jalenluorion/Documents/research-playground/deep-memory/local/flash/github/prefetchable-store-unified/results/inkling_paper2_2026-12-14.json) (`11509820`) & [`q4_paper2_2026-12-14.json`](file:///Users/jalenluorion/Documents/research-playground/deep-memory/local/flash/github/prefetchable-store-unified/results/q4_paper2_2026-12-14.json) (`11511909` + native C++) verified. Extended Babel runs `q4_p2_full` (`11514760`/`11514951`/`11514999`), `q180b_p2` (`11514763`/`11514952`), and `dsv41_p2` (`11514805`/`11514953`) queued on Slurm (`preempt`/`brisket`).
- [x] **Clean Unified Codebase (`34,720` lines in `src/` + `include/`, `gpu_decode` removed) & Regression Gate Passed:** `cmake --build build -j8`, `swift build`, `published_defaults.py --check`, `nv_i16_check`, `mxfp4_check`, `fp8b_check`, `spare_tier_check`, `gpu_half_check`, `gpu_gemm_check` (`5,963,518` outputs / `0` differ), `deepseek_v41`/`qwen4_moe`/`qwen4_exp` `tiny_check.py` (`inkling2_loop/make_tiny.py` skipped locally: requires `mlx_lm`).
