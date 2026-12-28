# Supported Models, Presets, and Measurements

One manifest (`moved-store.json`) selects model artifacts and execution defaults for the `dmeng` CLI, the `dmserve`
local API server, and the PhoneStore iOS C API across all four supported models.

## Models and formats

| Model | Family | Fetch alias | Model artifact repository |
|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4_moe` | `qwen4` | `jalenluorion/Qwen4-35B-A3B-prefetchable-store` |
| **Inkling 2 Mini** | `inkling2_loop` | `inkling` | `jalenluorion/Inkling-2-Mini-prefetchable-store` |
| **Qwen3.8-Flash-Next 180B** | `qwen4_exp` | `180b` | `jalenluorion/Qwen3.8-Flash-Next-prefetchable-store` |
| **DeepSeek-V4.1-Flash 510B** | `deepseek_v41` | `deepseek` | `jalenluorion/DeepSeek-V4.1-Flash-prefetchable-store` |

All four models run on the same shared C++/Metal/Swift engine (`build/dmeng`, `build/dmserve`, `bindings/c/`,
`apps/ios/MovedStore`). DeepSeek-V4.1-Flash requires a converted, manifest-bearing folder from its artifact repository
rather than upstream unconverted weights alone.

| Interface | Entry point | Responsibility |
|---|---|---|
| Raw CLI | `build/dmeng --model DIR --mode exact\|fast` | Local inference, text or token IDs, explicit runtime options |
| OpenCode / HTTP server | `python3 python/serve/dmserve.py --model-dir DIR --mode exact\|fast` | HTTP endpoints, chat templates, tool calls, queueing |
| iOS app (`PhoneStore`) | `apps/ios/MovedStore.xcodeproj` | On-device UI and downloads through `bindings/c/dmeng_c.h` |

`build/dmserve` is the internal model worker invoked by `python/serve/dmserve.py`, not an HTTP listener. One worker
serves one model at a time; run separate processes and ports to serve multiple models concurrently.

## Published presets

`modes.exact.engine` is `lossless` across every model. `modes.fast.engine` resolves to:

| Family | `modes.fast.engine` |
|---|---|
| `qwen4_moe` | `approx:drop:w=0.15:beta=0.15:depth=1:unbiasw=1:dynk=0.80` |
| `inkling2_loop` | `approx:drop:w=0.15:beta=0.05:depth=1:unbiasw=1:dynk=0.80:nvi8=1` |
| `qwen4_exp` | `approx:drop:w=0.12:mass=0.13:late=-1:beta=0.15:depth=1:unbiasw=1:dynk=0.80` |
| `deepseek_v41` | `approx:drop:w=0.12:beta=0.15:depth=1:unbiasw=1:dynk=0.85` |

All four families support batched `prefill` with `drop_upto: 64` and Metal half-precision `prefill.fast: 1`,
hardware-adaptive Metal GPU decode (`--model-opt gpu_decode=-1|0|1`, default `-1` auto), speculative `verify()`/`commit()`, `ScreenHead` exact
top-K output head, `run_ahead_step`, and experimental opt-in levers (residual compensators `DMC1`, two-plane progressive
storage `AFF4_MSB2`/`NVFP4_MSB2`/`MXFP4_MSB2`).

Profile-level fields can override model-level fields (for example, `phone-small` uses 4-bit resident weights and a bounded
cache). Run `python3 python/fetch.py MODEL --profile PROFILE --list` to inspect the selected profile and effective mode
strings before downloading.

### Accuracy and quantization contract

- **`exact`: 100% lossless execution relative to the selected stored weights.** Early prediction routers only schedule
  asynchronous SSD reads; every selected expert is read, awaited if missing, and computed. Profiles that use quantized
  weights (such as `phone-small`) still carry that weight quantization error in `exact` mode.
- **`fast`: cache-aware speed/quality preset.** Sticky expert reuse, dynamic expert count (`dynk`), missing-expert
  dropping, and progressive precision reduce SSD traffic. On standalone routing evaluations, the published `fast`
  presets achieve lower routing KL and higher top-1 agreement than 3-bit, group-size-64 quantization (`W3_g64`) on
  Inkling, 180B, and DeepSeek (and `0.08729` KL / `-0.00223` ΔNLL / `89.79%` top-1 on Qwen4-35B; note ΔNLL on 180B and
  510B is higher than `W3_g64`).

## Download and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python3 -m pip install huggingface_hub tokenizers jinja2

python3 python/fetch.py qwen4 --profile mac --list
python3 python/fetch.py qwen4 model --profile mac
build/dmeng --model model --mode exact --chat --prompt "Explain SSD expert caching." --n 200
build/dmeng --model model --mode fast --chat --prompt "Explain SSD expert caching." --n 200
python3 python/serve/dmserve.py --model-dir model --model-id local-model --mode fast --port 8090
```

Substitute `inkling`, `180b`, or `deepseek` for `qwen4`. `--list` fetches only the manifest and reports exact file
counts and sizes in decimal GB and binary GiB.

## OpenCode, OpenAI, and Anthropic compatibility

Point OpenCode (`opencode.json` in [README.md](../README.md#opencode-and-local-api-server)) or any OpenAI-compatible
client at `http://127.0.0.1:8090/v1`:

| Endpoint | Behavior |
|---|---|
| `GET /v1/models` | Reports the configured local model ID |
| `POST /v1/chat/completions` | OpenAI-compatible messages, tool calls, reasoning, and token-delta streaming |
| `POST /v1/messages` | Anthropic-compatible system/messages, text, thinking, tool use/results, and usage |

The `/v1/messages` adapter supports text content and automatic tool choice (with SSE events emitted after the turn is
parsed when `stream: true`). OpenAI `/v1/chat/completions` streams incremental token deltas.

## Devices and qualification

- **MacBooks (`mac`):** Runs `dmeng` and `dmserve`. Memory and SSD capacity must accommodate the selected model's
  resident weights, KV/state buffers, and expert cache.
- **iPhone 15 Plus, 6 GB (`phone-small`):** Uses calibrated 4-bit resident weights and a bounded cache (~2.85–2.9 GB
  app footprint).
- **iPhone 17 Pro, 12 GB (`phone`):** Uses higher-precision weights and spare-memory caching when iOS grants sufficient
  available memory at model open.

The PhoneStore iOS catalog supports `Inkling 2 Mini` and `Qwen4-35B-A3B`; `Qwen3.8-Flash-Next 180B` and
`DeepSeek-V4.1-Flash 510B` target desktop and workstation Macs. See [apps/ios/README.md](../apps/ios/README.md) for iOS
build instructions.

## Live device measurements

| Model | Base M4 16 GB (`mac`, `6.6 GB` cache) | iPhone 15 Plus 6 GB (`phone-small`) | Standalone routing KL vs. `W3_g64` |
|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4_moe`) | **`20.14 tok/s`** exact plain median (`23.76` `both` `pitt`; `--verify-check 32`: `0` diffs) → **`31.16`** (`q4m`) / **`33.65 tok/s`** (`q4`) plain fast medians; **`33.80`** (`q4m`) / **`37.89`** (`q4`) `both` code (`31.87` `q4m` chat); **`84.67 ms`** (`q4m`) / **`83.11 ms`** (`q4`) Metal `W=8` verify (`1.20–1.25×` vs CPU); **`202.08 tok/s`** `2048`-tok prefill; `dmserve` streaming TTFT **`3.32 s` cold / `0.68 s` warm** ([mac_q4_final_2026-12-24.json](../results/mac_q4_final_2026-12-24.json); historical peak `39.57` in [mac_q4_unified_2026-12-20.json](../results/mac_q4_unified_2026-12-20.json)). | `phone-small` requires `20.35 GB` free storage ([ios_iphone15_inkling_unified_2026-12-20.json](../results/ios_iphone15_inkling_unified_2026-12-20.json)). | **`fast` `0.08729` KL / `-0.00223` ΔNLL (`89.79%` top-1)** ([q4_kl_p2_2026-12-14.json](../results/q4_kl_p2_2026-12-14.json)). |
| **Inkling 2 Mini** (`inkling2_loop`) | `14.75–19.42 tok/s` exact → **`22.69–22.99 tok/s`** plain/lookup (`21.11` `DSpark5`); `NVFP4` Metal prefill `577` tok **`80.09 tok/s`** (`+15.6%`); `dmserve` TTFT `11.15 → 4.29 s` ([mac_inkling_metal_2026-12-20.json](../results/mac_inkling_metal_2026-12-20.json), [mac_inkling_unified_2026-12-20.json](../results/mac_inkling_unified_2026-12-20.json)). | `1.45 tok/s` exact CPU / `1.03` Metal (`64/64` exact parity); **`6.01 tok/s`** `fast` CPU w/ default `run-ahead=8` (`5.70` warm / `4.94` cold baseline, `-36.6%` urgent reads; [ios_iphone15_inkling_fast_overlap_2026-12-24.json](../results/ios_iphone15_inkling_fast_overlap_2026-12-24.json)); `5.76` repeat vs `3.09 tok/s` Metal `gpu_pass` (`159/159` passes, `0` fallbacks, `0` CPU `i8_experts`; [ios_iphone15_inkling_metal_verified_2026-12-24.json](../results/ios_iphone15_inkling_metal_verified_2026-12-24.json)); `2.19 s` prefill, `3.01 s` UI TTFT. | `W3_g64` `0.03632` KL (`92.02%` top-1); **`fast` `0.03375` KL (`93.63%` top-1)** ([inkling_paper2_2026-12-14.json](../results/inkling_paper2_2026-12-14.json)). |
| **Qwen3.8-Flash-Next 180B** (`qwen4_exp`) | Prior Base M4 (16 GB, `3.0 GB` cache): `4.3–4.4` exact / `5.9–6.0` fast tok/s; hardware-calibrated workstation sim: **`5.9–6.0` plain fast** (M4 32 GB), **`14.69–17.88`** (32 GB) / **`31.38–38.82 tok/s`** (Max 64 GB) speculative projections (assumes `W=4 τ=2.8` / `W=8 τ=4.0`; evaluated `DFlash` `τ=1.301`) ([mac_180b_510b_calibrated_2026-12-23.json](../results/mac_180b_510b_calibrated_2026-12-23.json)). | Workstation class (`126.5 GB` footprint). | **`fast` `0.22547` KL (`85.03%` top-1)** ([q180b_rc_2026-12-21.json](../results/q180b_rc_2026-12-21.json)); `0.24824` KL vs. `W3_g64` `0.28951` KL (`83.77%` top-1) ([q180b_paper2_2026-12-14.json](../results/q180b_paper2_2026-12-14.json); ΔNLL higher than `W3_g64`). |
| **DeepSeek-V4.1-Flash 510B** (`deepseek_v41`) | Calibrated workstation sweeps ([dsv41_paper2_2026-12-14.json](../results/dsv41_paper2_2026-12-14.json), [mac_180b_510b_calibrated_2026-12-23.json](../results/mac_180b_510b_calibrated_2026-12-23.json)): M4 Max 64 GB `6.83 → 11.00 tok/s`, M4 Max 128 GB `15.88 → 21.01`, M4 Ultra 192 GB `33.91 → 39.83`. | Workstation class. | `W3_g64` `0.23812` KL (`86.47%` top-1); **`fast` (`dynk=0.85:beta=0.15`) `0.21496` KL (`86.99%` top-1)**; `dynk=0.90` `0.13737` KL ([dsv41_p2_kl_sweep_2026-12-23.json](../results/dsv41_p2_kl_sweep_2026-12-23.json); ΔNLL higher than `W3_g64`). |

Note: `DFlash` ([dflash_q4_v5_2026-12-27.json](../results/dflash_q4_v5_2026-12-27.json), [dflash_q4_v5_union_2026-12-27.json](../results/dflash_q4_v5_union_2026-12-27.json), [dflash_inkling_v5_2026-12-27.json](../results/dflash_inkling_v5_2026-12-27.json), [dflash_inkling_v5_union_2026-12-28.json](../results/dflash_inkling_v5_union_2026-12-28.json)), `ResComp` (`DMC1`, [rescomp_inkling_r128_2026-12-27.json](../results/rescomp_inkling_r128_2026-12-27.json), [rescomp_q4_r128_2026-12-28.json](../results/rescomp_q4_r128_2026-12-28.json)), `2-plane` progressive packing (`mac_q4_2plane_recovery_2026-12-24.json`), `DMG1`/`DMG2` sticky router gates ([q4_dmg2_babel_2026-12-24.json](../results/q4_dmg2_babel_2026-12-24.json), [mac_q4_dmg2_live_2026-12-24.json](../results/mac_q4_dmg2_live_2026-12-24.json), [inkling_dmg2_babel_2026-12-24.json](../results/inkling_dmg2_babel_2026-12-24.json), [q180b_dmg2_babel_2026-12-28.json](../results/q180b_dmg2_babel_2026-12-28.json), [q4_sticky_router_babel_2026-12-24.json](../results/q4_sticky_router_babel_2026-12-24.json), [inkling_sticky_router_babel_2026-12-24.json](../results/inkling_sticky_router_babel_2026-12-24.json), [mac_q4_sticky_live_2026-12-24.json](../results/mac_q4_sticky_live_2026-12-24.json)), and `MXFP4_MSB2` are experimental opt-in levers; see [README.md](../README.md#unified-engine-menu-exact-fast-and-experimental-levers) for caveats and current evaluation status.

## Release validation

After updating any manifest in `python/convert/*/moved-store.json`, regenerate and verify `src/core/published_defaults.inc`:

```bash
python3 python/convert/published_defaults.py
python3 python/convert/published_defaults.py --check
```

Then build and run the unit and synthetic-model test suite (see [tests/README.md](../tests/README.md)):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
swift build
./build/gpu_half_check && ./build/bench_prog_2plane --gate-only && ./build/spare_tier_check && ./build/fp8b_check && ./build/mxfp4_check
```
