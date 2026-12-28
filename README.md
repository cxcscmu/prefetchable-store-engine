# prefetchable-store

Run large mixture-of-experts language models directly from SSD on Apple Silicon Macs and iPhones using one shared
C++/Metal/Swift engine and one model manifest. Small early prediction routers name experts ahead of each layer so
asynchronous NVMe reads overlap computation, while a bounded memory cache holds recurring weights. The backbone weights
remain frozen.

Choose **`exact`** for lossless execution of the selected model weights, or **`fast`** for cache-aware routing and
progressive precision that delivers higher speed with lower accuracy loss than 3-bit quantization (`W3_g64`).

## Supported models

| Model | Download alias | Engine family | Typical hardware |
|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4` | `qwen4_moe` | Apple Silicon Mac (16 GB+); iPhone (20–21 GB storage) |
| **Inkling 2 Mini** | `inkling` | `inkling2_loop` | Apple Silicon Mac (16 GB+); iPhone 14 Pro / 15+ (`phone-small`) |
| **Qwen3.8-Flash-Next 180B** | `180b` | `qwen4_exp` | Apple Silicon Mac / workstation (127 GB storage) |
| **DeepSeek-V4.1-Flash 510B** | `deepseek` | `deepseek_v41` | High-memory Apple Silicon Mac / workstation (32–64 GB+ RAM) |

See [docs/MODELS.md](docs/MODELS.md) for published presets, device qualification, and full benchmarks.

## Quick start on a Mac

Build on Apple Silicon, inspect a profile's size and defaults, fetch the model, and chat:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python3 -m pip install huggingface_hub tokenizers jinja2

python3 python/fetch.py qwen4 --profile mac --list
python3 python/fetch.py qwen4 model --profile mac
build/dmeng --model model --mode exact --chat --prompt "Write a haiku about rivers." --n 200
```

Replace `qwen4` with `inkling`, `180b`, or `deepseek`. `fetch.py` reads `moved-store.json` and downloads only the
selected profile's files; `--list` inspects sizes and effective presets without downloading weights.

## OpenCode and local API server

Start the local server for OpenAI Chat Completions (`/v1/chat/completions`), model discovery (`/v1/models`), and
Anthropic Messages (`/v1/messages`):

```bash
python3 python/serve/dmserve.py --model-dir model --model-id local-model --mode fast --port 8090
curl http://127.0.0.1:8090/v1/models
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'
```

To use it as a local provider in OpenCode (`opencode.json`):

```json
{
  "provider": {
    "store": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Local prefetchable-store",
      "options": {"baseURL": "http://127.0.0.1:8090/v1"},
      "models": {"local-model": {"name": "Local model", "tool_call": true}}
    }
  },
  "model": "store/local-model"
}
```

Both endpoints share the same tokenizer, family chat template, prefix cache, checkpoint reuse, and worker queue. The
server binds to loopback.

## iPhone app (`PhoneStore`)

| Device | Interface | Profile & qualification |
|---|---|---|
| Apple Silicon Mac | `build/dmeng` CLI; `python/serve/dmserve.py` HTTP server | `mac`; size `--cache-gb` to free memory |
| iPhone 15 Plus (6 GB) | [PhoneStore iOS app](apps/ios/README.md) | `phone-small`; calibrated 4-bit resident weights, bounded cache |
| iPhone 17 Pro (12 GB) | [PhoneStore iOS app](apps/ios/README.md) | `phone` when available memory permits |

Build and sign the app from `apps/ios/MovedStore.xcodeproj` (see [apps/ios/README.md](apps/ios/README.md)). It links
against the same C++/Metal engine through `bindings/c/dmeng_c.h` (`DmengKit`).

## Performance and quality

### Measured device performance

Measured on **Base M4 16 GB** (`mac` profile, `6.6 GB` expert cache, 3-repeat medians where noted) and **iPhone 15 Plus 6 GB** (`phone-small`):

| Model | Device | `exact` (lossless) | `fast` (`< W3_g64` routing KL) | Prefill & TTFT |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | Base M4 16 GB | **`20.14 tok/s`** plain median (`23.76` `both` `pitt`; `--verify-check 32`: `0` diffs) | **`31.16`** `q4m` / **`33.65 tok/s`** `q4` plain medians; **`33.80`** (`q4m`) / **`37.89`** (`q4`) `both` code (`31.87` `q4m` chat); **`84.67 ms`** (`q4m`) / **`83.11 ms`** (`q4`) Metal `W=8` verify (`1.20–1.25×` vs CPU) | **`202.08 tok/s`** (`2048`-tok Metal prefill, `10.13 s`); streaming TTFT **`3.32 s` cold / `0.68 s` warm** (`dmserve`) |
| **Inkling 2 Mini** | Base M4 16 GB | `14.8–19.4 tok/s` | **`22.7–23.0 tok/s`** (`21.1` `DSpark5`) | **`80.1 tok/s`** (`NVFP4` Metal prefill); TTFT `11.15 → 4.29 s` |
| **Inkling 2 Mini** | iPhone 15 Plus 6 GB | `1.45 tok/s` CPU / `1.03 tok/s` Metal (`64/64` exact parity) | **`6.01 tok/s`** CPU w/ default `run-ahead=8` (`5.70` warm / `4.94` cold baseline, `-36.6%` urgent reads; `5.76` repeat / `3.09 tok/s` Metal `159/159` passes) | `2.19 s` prefill, `3.01 s` UI TTFT |
| **Qwen3.8-Flash-Next 180B** | Base M4 16 GB | `4.3–4.4 tok/s` (`3.0 GB` cache) | `5.9–6.0 tok/s` (`3.0 GB` cache) | Shared `qwen4_exp` Metal prefill & verify |

Source artifacts: [mac_q4_final_2026-12-24.json](results/mac_q4_final_2026-12-24.json), [ios_iphone15_inkling_metal_verified_2026-12-24.json](results/ios_iphone15_inkling_metal_verified_2026-12-24.json), [ios_iphone15_inkling_fast_overlap_2026-12-24.json](results/ios_iphone15_inkling_fast_overlap_2026-12-24.json), [mac_inkling_metal_2026-12-20.json](results/mac_inkling_metal_2026-12-20.json). Historical Base M4 peak (`39.57 tok/s` `q4m+MTP3+lookup`) is in [mac_q4_unified_2026-12-20.json](results/mac_q4_unified_2026-12-20.json).

### Calibrated workstation projections (simulated)

| Model | Hardware class | `exact` (sim) | `fast` plain (sim) | `fast` speculative projection (assumed `τ`) |
|---|---|---|---|---|
| **Qwen3.8-Flash-Next 180B** | M4 32 GB / M4 Max 64 GB | `4.3–4.4` (M4 16 GB baseline) | **`5.9–6.0 tok/s`** (M4 32 GB) | `14.69–17.88` (32 GB) / `31.38–38.82 tok/s` (Max 64 GB; assumes `W=4 τ=2.8` / `W=8 τ=4.0`; evaluated `DFlash` `τ=1.301`) |
| **DeepSeek-V4.1-Flash 510B** | M4 Max 64 GB / 128 GB / Ultra 192 GB | `6.83` / `15.88` / `33.91 tok/s` | `11.00` / `21.01` / `39.83 tok/s` | — |

Source artifact: [mac_180b_510b_calibrated_2026-12-23.json](results/mac_180b_510b_calibrated_2026-12-23.json).

### Routing quality vs. `W3_g64`

In standalone routing evaluations on record, the published `fast` presets achieve:
- **Qwen4-35B-A3B:** `0.08729` KL / `-0.00223` ΔNLL / `89.79%` top-1 ([q4_kl_p2_2026-12-14.json](results/q4_kl_p2_2026-12-14.json)).
- **Inkling 2 Mini:** `0.03375` KL / `93.63%` top-1 vs. `W3_g64` `0.03632` KL / `92.02%` ([inkling_paper2_2026-12-14.json](results/inkling_paper2_2026-12-14.json)).
- **Qwen3.8-Flash-Next 180B:** `0.22547` KL / `85.03%` top-1 ([q180b_rc_2026-12-21.json](results/q180b_rc_2026-12-21.json)); `0.24824` KL vs. `W3_g64` `0.28951` KL / `83.77%` top-1 ([q180b_paper2_2026-12-14.json](results/q180b_paper2_2026-12-14.json)).
- **DeepSeek-V4.1-Flash 510B:** `0.21496` KL / `86.99%` top-1 (`0.13737` at `dynk=0.90`) vs. `W3_g64` `0.23812` KL / `86.47%` ([dsv41_p2_kl_sweep_2026-12-23.json](results/dsv41_p2_kl_sweep_2026-12-23.json)).

Note: ΔNLL on 180B and 510B is higher than `W3_g64` even where KL and top-1 improve, and joint end-to-end KL combining all resident quantizations (`q4`/`q4m`), Metal arithmetic, and experimental levers has not yet been re-evaluated across all combinations.

## Unified engine menu (`exact`, `fast`, and experimental levers)

Every model family (`qwen4_moe`, `inkling2_loop`, `qwen4_exp`, `deepseek_v41`), platform (`mac`, `phone`, `phone-small`),
and front end (`dmeng`, `dmserve`, `PhoneStore`) shares one unified capability menu:

1. **Systems engine (`exact` — lossless relative to selected stored weights):**
   - **Early-routing MoE prefetch:** Lightweight lag-`k` routers (`linear_k2`, `mlp_k2_h512`, `xtok_s47`, `full_k4_h512`) schedule asynchronous NVMe `F_NOCACHE` priority reads ahead of compute, paired with online hazard eviction and an optional spare-memory OS probation tier.
   - **CPU & Metal kernels (`AFF4`, `AFF8`, `FP8B`, `NVFP4`, `MXFP4`):** Multi-row NEON GEMV (`AFF4`/`AFF8` 4-row, `MXFP4`/`FP8B`/`ScreenHead` 2-row, bit-identical) and measured Metal-vs-CPU bandwidth probing (`gpu_decode=-1` default) keep single-token `exact` decode on the lossless CPU path while enabling Metal batched prefill (`prefill.fast=1`) and `hmv_w8` wide verification (`1.20–1.25×` speedup at `W=8` on Base M4).
   - **Unified drafting & policy (`DraftSession`, `RoutingPolicy`):** `dmeng`, `dmserve`, and the C API share one speculative controller (`lookup`, `MTP`, `DSpark`, `CompDraft`) and one canonical routing policy.
2. **Research routing (`fast` — cache-aware `RoutingPolicy`):**
   - **Cache-aware `RoutingPolicy`:** Depth-weighted sticky routing (`beta`) reuses resident experts across consecutive steps, while scale-normalized dynamic expert count (`dynk`) trims low-mass tail experts under SSD pressure.
3. **Experimental levers (opt-in, under active evaluation) & multi-GPU training:**
   - **Two-plane progressive storage (`tools/repack_2plane`, `DMENG_2PLANE_DIR`):** Splits 4-bit experts into `0%`-payload-bloat coarse/refinement planes (`.tpmap` sidecar). On Qwen4-35B at `3.0 GB` cache, `coarsen_pf` reduced SSD reads by `34%` (`111.3 → 73.7 MB/tok`) and reached `22.37 tok/s` vs `21.51` plain (`+4.0%`, [mac_q4_2plane_recovery_2026-12-24.json](results/mac_q4_2plane_recovery_2026-12-24.json); net-ms savings are estimated from drive busy time and currently net negative in `exact` mode).
   - **`DFlash` block-diffusion drafter (`--dflash`, `DMDF1`, `--dflash-vocab`):** Passes C++/Metal kernel parity (`dflash_check` on Qwen4, Inkling, 180B). Multi-domain `DFlash v5` reached `final_tau=4.016/8` offline (`acc0=0.5234`, `acc1=0.4961`, `acc2=0.4609`) on `Qwen/Qwen4-35B-A3B` (`5` layers, `block=8`, `tap_ids=[0, 10, 20, 29, 39]`, `398.5 MB`, `0/42` parity diffs, `6.83 ms` Metal / `17.65 ms` CPU net pass, [dflash_q4_v5_2026-12-27.json](results/dflash_q4_v5_2026-12-27.json); union-head variant `final_tau=4.012/8`, `acc0=0.5273`, `acc1=0.4805`, `acc2=0.4688`, `40×256` union head, `5.50 ms` Metal / `12.19 ms` CPU net pass, [dflash_q4_v5_union_2026-12-27.json](results/dflash_q4_v5_union_2026-12-27.json)) and `final_tau=3.129/8` (`acc0=0.5273`, `acc1=0.4062`, `acc2=0.3711`) on `thinkingmachines/Inkling-2-Mini` (`5` layers, `block=8`, `tap_ids=[0, 6, 12, 17, 23]`, `477.8 MB`, `0/42` parity diffs, `5.88 ms` Metal / `10.91 ms` CPU net pass, [dflash_inkling_v5_2026-12-27.json](results/dflash_inkling_v5_2026-12-27.json); union-head variant `final_tau=3.113/8`, `acc0=0.4805`, `acc1=0.4023`, `acc2=0.3555`, `24×128` union head, `0/42` argmax diffs, `7.31 ms` Metal / `15.84 ms` CPU net pass, [dflash_inkling_v5_union_2026-12-28.json](results/dflash_inkling_v5_union_2026-12-28.json)), and `final_tau=1.418/8` (`acc0=0.2852`, `acc1=0.1523`, `acc2=0.1211`, `1,024` offline sequences, `0` rollouts) on `Qwen/Qwen3.8-Flash-Next` (`5` layers, `block=8`, `tap_ids=[0, 12, 24, 35, 47]`, `563.7 MB`, `0/42` parity diffs, `6.54 ms` Metal / `13.86 ms` CPU net pass, [dflash_180b_v5_2026-12-28.json](results/dflash_180b_v5_2026-12-28.json)); `--dflash-vocab` (`DMENG_DFLASH_VOCAB`) slices the prefix shortlist head (`6.14×` faster Metal `AFF8` `head_argmax_n` at `VO=32768`, `4.716 → 0.768 ms` in `gpu_half_check`). Live end-to-end M4 speed validation of `v5` is pending a quiet host, while earlier `v4.2` (`τ=1.30` offline on 180B, `7.4 ms` net / `14.2 ms` end-to-end) did not yet beat plain decoding.
   - **Residual compensators (`DMC1`, `DMENG_COMP_PATH`/`DMENG_RESCOMP_PATH`) & `MXFP4_MSB2`:** Training and kernel infrastructure are integrated (`train/train_rescomp.py`, `mxfp4_check`). On `thinkingmachines/Inkling-2-Mini` (`rank=128`, `shrink=0.5`, `84.9 MB`, [rescomp_inkling_r128_2026-12-27.json](results/rescomp_inkling_r128_2026-12-27.json)), `DMC1` improved held-out closed-loop `fast` KL from `0.106924 → 0.094055` (`-0.012869 ± 0.002197`, `top-1 0.8681 → 0.8743`, `ΔNLL +0.0792 → +0.0614`); on `Qwen/Qwen4-35B-A3B` (`rank=128`, `shrink=1.0`, `125.8 MB`, [rescomp_q4_r128_2026-12-28.json](results/rescomp_q4_r128_2026-12-28.json)), `DMC1` improved held-out closed-loop `fast` KL from `0.360072 → 0.321775` (`-0.038297 ± 0.00641`, `top-1 0.7808 → 0.7870`, `ΔNLL +0.1466 → +0.0672`); on `Qwen/Qwen3.8-Flash-Next` (`180B`, `rank=128`, `shrink=1.0`, `188.7 MB`, [rescomp_180b_r128_2026-12-28.json](results/rescomp_180b_r128_2026-12-28.json)), `DMC1` improved held-out closed-loop `fast` KL from `0.263358 → 0.247207` (`-0.016151 ± 0.005438`, `top-1 0.8142 → 0.8259`, `ΔNLL +0.0361 → +0.0450`). Naive `MXFP4_MSB2` (`4.07–4.14` KL on DeepSeek) degraded baseline quality and requires learned codebooks before production use.
   - **Multi-GPU training pipeline ([train/README.md](train/README.md), [train/BLUEPRINT.md](train/BLUEPRINT.md)):** Covers early prediction routers, cache-sticky routing (`train/train_sticky_router.py`, `DMG1` gate weights and `DMG2` learned per-layer per-expert cache stickiness `B_cache[L, E]` loaded via `--sticky-gates` / `DMENG_STICKY_GATES` in `fast` mode across all 4 families), residual compensators (`train/train_rescomp.py`), and speculative drafter distillation. Trained on disjoint `FineWeb-Edu` sequences (`used_fallback: false`), sticky routing achieved:
     - **`DMG2` / `DMG2-SW` (`B_cache[L, E]`, `6–20 KB` sidecar, exact live-LRU rollouts + `DMENG_STICKY_PF=1` prefetch alignment):**
       - **`Qwen/Qwen4-35B-A3B`** (`DMG2-SW`, `lam=0.30`, [q4_dmg2_babel_2026-12-24.json](results/q4_dmg2_babel_2026-12-24.json)): `0.074149` full-model KL, `+0.012973` ΔNLL, `86.76%` top-1, and **`-55.75%` simulated LRU miss@64** (`0.160372 → 0.070959`, vs `-28.11%` uniform `published_uniform_fast`). Live on Base M4 with `DMENG_STICKY_PF=1` (`--threads 6 --drafts 0`, [mac_q4_dmg2_live_2026-12-24.json](results/mac_q4_dmg2_live_2026-12-24.json)): `6.6 GB` `code` reached **`29.25 tok/s`** vs `23.45` published `fast` (**`+24.73%`**) while cutting SSD reads **`41.09 → 26.89 MB/tok` (`-34.56%`)**, `pf_unused` `3.79 → 0.0`, hit `0.9486 → 0.9522`; `3.0 GB` `code` **`25.16 → 28.21 tok/s` (`+12.12%`)**, **`97.64 → 61.72 MB/tok` (`-36.79%`)**, hit `0.8716 → 0.9087`; `3.0 GB` `pitt` **`26.82 → 28.30 tok/s` (`+5.52%`)**, **`66.74 → 34.09 MB/tok` (`-48.92%`)**, hit `0.9244 → 0.9547`; `2.0 GB` `code` **`20.57 → 24.94 tok/s` (`+21.24%`)**, **`144.49 → 96.44 MB/tok` (`-33.25%`)**, hit `0.7540 → 0.8281`.
       - **`thinkingmachines/Inkling-2-Mini`** (`DMG2-SW`, `lam=4.0`, [inkling_dmg2_babel_2026-12-24.json](results/inkling_dmg2_babel_2026-12-24.json)): `0.029047` full-model KL (`< W3_g64 0.03632`), `+0.019853` ΔNLL, `92.27%` top-1 (`> W3_g64 92.02%`), and **`-66.03%` simulated LRU miss@32** (`0.271721 → 0.092314`, vs `-28.99%` `published_uniform_fast`; `-71.60%` at `lam=5.5` / `0.039003` KL, `-75.20%` at `lam=7.0` / `0.051449` KL).
       - **`Qwen/Qwen3.8-Flash-Next` (`180B`)** (`DMG2-SW`, `lam=0.65`, `49.2 KB`, [q180b_dmg2_babel_2026-12-28.json](results/q180b_dmg2_babel_2026-12-28.json)): `0.08806` full-model KL (`< W3_g64 0.28951`), `+0.03297` ΔNLL, `91.54%` top-1 (`> W3_g64 83.77%`), and **`-58.66%` simulated LRU miss@64** (`0.270505 → 0.111824`, vs `-13.45%` `published_uniform_fast`; `-45.37%` at `lam=0.45` / `0.05764` KL, `-33.87%` at `lam=0.30` / `0.039468` KL).
     - **`DMG1` (`W_gate`, `14–40 MB` sidecar):** `Qwen/Qwen4-35B-A3B` (`lam=0.22`, [q4_sticky_router_babel_2026-12-24.json](results/q4_sticky_router_babel_2026-12-24.json)) `0.075927` KL / `-6.67%` miss@64 (live M4 [mac_q4_sticky_live_2026-12-24.json](results/mac_q4_sticky_live_2026-12-24.json): `21.19 → 27.25 tok/s`, `-6.4%` MB/tok @ `6.6 GB`); `thinkingmachines/Inkling-2-Mini` (`lam=0.35`, [inkling_sticky_router_babel_2026-12-24.json](results/inkling_sticky_router_babel_2026-12-24.json)) `0.028505` KL / `-19.89%` miss@32.

## Architecture and documentation

| Path | Purpose |
|---|---|
| `include/dmeng/`, `src/core/` | Shared engine, storage, scheduling, NEON/SME and Metal kernels |
| `src/models/` | Model-family implementations (`qwen4_moe`/`qwen4_exp`, `inkling2_loop`, `deepseek_v41`) |
| `tools/` | `dmeng` CLI, `dmserve` worker, `dflash_check`, format and derivation utilities |
| `python/` | Hub fetch (`fetch.py`), manifest converters, tokenization, and HTTP server (`serve/dmserve.py`) |
| `bindings/c/`, `apps/ios/` | C API (`dmeng_c.h`) and PhoneStore iOS app (`DmengKit`) |
| `tests/`, `bench/`, `train/`, `results/` | Synthetic family checks, benchmarks, training scripts, and recorded results |

- [Model matrix, presets, and measurements](docs/MODELS.md)
- [Advanced CLI, server, and C API options](docs/ADVANCED.md)
- [Manifest presets and profile resolution](docs/MANIFEST-PRESETS.md)
- [Weight repository format and derived files](docs/FORMAT.md)
- [PhoneStore iOS build and usage guide](apps/ios/README.md)
- [Tests](tests/README.md), [training](train/README.md), and [multi-GPU training blueprint](train/BLUEPRINT.md)

Code is MIT licensed (`LICENSE`); model artifacts retain their respective upstream licenses.
