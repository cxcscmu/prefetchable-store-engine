# Unified interface release

One manifest selects model artifacts and execution defaults for the command line, local agent server, and iOS C API.
The release presents four flagship models through one unified `exact|fast` interface (`qwen4_moe`, `inkling2_loop`, `qwen4_exp`, `deepseek_v41`).
This document separates published configuration, measured quality, and live device qualification.

## Models and formats

| Flagship | Family | Fetch alias | Model artifact repository |
|---|---|---|---|
| Qwen4-35B-A3B | `qwen4_moe` | `qwen4` | `jalenluorion/Qwen4-35B-A3B-prefetchable-store` |
| Inkling 2 Mini | `inkling2_loop` | `inkling` | `jalenluorion/Inkling-2-Mini-prefetchable-store` |
| Qwen3.8-Flash-Next 180B | `qwen4_exp` | `180b` | `jalenluorion/Qwen3.8-Flash-Next-prefetchable-store` |
| DeepSeek-V4.1-Flash 510B | `deepseek_v41` | `deepseek` | `jalenluorion/DeepSeek-V4.1-Flash-prefetchable-store` |

All four flagship models share one unified C++/Metal/Swift engine (`build/dmeng`, `build/dmserve`, `bindings/c/`, `apps/ios/MovedStore`). Legacy `Qwen3.6` (`qwen3_5_moe`) has been removed from the unified release. DeepSeek requires a build containing `deepseek_v41` and a converted manifest-bearing folder, not upstream unconverted weights alone.

| Product format | Entry point | Responsibility |
|---|---|---|
| Raw CLI | `build/dmeng --model DIR --mode exact\|fast` | Local inference, text or token IDs, explicit runtime options |
| OpenCode on Mac | `python3 python/serve/dmserve.py --model-dir DIR --mode exact\|fast` | HTTP, templates, tool calls, queueing, and worker lifecycle |
| iOS app | `apps/ios/MovedStore.xcodeproj` | On-device UI and downloads; shared engine through the C API |

The `build/dmserve` binary is the worker used by the Python server, not an HTTP listener. One worker serves one model
and executes one request at a time. Swap the model directory to select another flagship; use separate processes and
ports to serve multiple models, budgeting memory for each.

## Published presets

The model-level `modes` entries remain objects. These are their `engine` values; `modes.exact.engine` stays `lossless`.

| Family | `modes.fast.engine` |
|---|---|
| `qwen4_moe` | `approx:drop:w=0.15:beta=0.15:depth=1:unbiasw=1:dynk=0.80` |
| `inkling2_loop` | `approx:drop:w=0.15:beta=0.05:depth=1:unbiasw=1:dynk=0.80:nvi8=1` |
| `qwen4_exp` | `approx:drop:w=0.12:mass=0.13:late=-1:beta=0.15:depth=1:unbiasw=1:dynk=0.80` |
| `deepseek_v41` | `approx:drop:w=0.12:beta=0.35:depth=1:unbiasw=1:dynk=0.72` |

All four families ship batched `prefill` with `drop_upto: 64` and Metal half-precision `prefill.fast: 1` (`GpuHalf`), Metal-accelerated `verify()`/`commit()`, `ScreenHead`, `run_ahead_step`, `Core::ResComp` (`DMC1`), and `0%`-bloat 2-plane progressive storage (`AFF4_MSB2`, `NVFP4_MSB2`, `MXFP4_MSB2`), plus Metal `GpuGemm` (`AFF4`/`AFF8`/`NVFP4`/`MXFP8`/`MXFP4`). `modes.fast.engine` presets for `qwen4_moe` and `inkling2_loop` are Babel-verified strictly below `W3_g64`.

Resolution remains device/profile aware. `--mode` selects a mode, while a profile's mode-specific fields can override
the model-level fields. Existing `phone-small` fast overrides and resident-weight choices are preserved. Therefore the
model-level Babel claim must not be automatically attached to a different phone preset or a different resident file.
`python3 python/fetch.py MODEL --profile PROFILE --list` displays the selected profile and effective manifest engine
strings. Command-line overrides and missing-key engine fallbacks can further affect a run.

### Accuracy and quantization contract

**Exact is 100% lossless execution relative to the selected stored weights and execution path.** Predicted expert names
only schedule I/O, and missing selected experts are read and awaited. Cache size and read timing do not authorize
skipping computation. This is distinct from equality to upstream BF16 weights or bitwise equality across different
numerical kernels and hardware. A profile using quantized weights still has that quantization error in exact mode.

**Fast is an empirical quality/performance tradeoff.** Sticky selection, dynamic expert count, dropping, and any enabled
weight-plane changes can alter outputs. The supplied Babel comparison establishes strictly lower measured loss than
the three-bit, group-size-64 `W3_g64` baseline for the evaluated presets and workload. It does not establish zero loss,
a bound for each prompt, downstream task accuracy, or a universal guarantee for all four flagships and device profiles.
No new numerical quality measurements are claimed here.

A reproducible comparison records the artifact revision, resident and expert formats, effective preset, profile,
cache size, evaluation corpus, scoring method, and reference weights. Compare weight quantization against the upstream
reference separately from fast versus exact on the same stored weights. Historical [results](../results/) remain
historical; the [DeepSeek results](../results/deepseek_v41/README.md) include simulations, not live Mac qualification.

## Download and run

```bash
cmake -S . -B build
cmake --build build -j
python3 -m pip install huggingface_hub tokenizers jinja2
python3 python/fetch.py qwen4 --profile mac --list
python3 python/fetch.py qwen4 model --profile mac
build/dmeng --model model --mode exact --chat --prompt "Explain SSD expert caching." --n 200
build/dmeng --model model --mode fast --chat --prompt "Explain SSD expert caching." --n 200
python3 python/serve/dmserve.py --model-dir model --model-id local-model --mode fast --port 8090
```

Substitute `inkling`, `180b`, or `deepseek` in the download command. `--list` fetches the manifest but no model weights,
prints known bytes in decimal GB and binary GiB, and marks unpublished sizes. Do not size a disk from a partial total.
Downloads use the profile's file list and verify published byte lengths. The model manifest supplies the artifact
layout; see [FORMAT.md](FORMAT.md) for checksums and derived files.

## OpenCode, OpenAI, and Anthropic compatibility

Use the [README OpenCode configuration](../README.md#opencode-and-api-clients), pointing its OpenAI-compatible provider
at `http://127.0.0.1:8090/v1` with model `local-model` from the server command above.

| Endpoint | Behavior |
|---|---|
| `GET /v1/models` | Reports the configured local model ID |
| `POST /v1/chat/completions` | OpenAI-style messages, tool calls, reasoning, and streaming deltas |
| `POST /v1/messages` | Anthropic-style system/messages, text, thinking, tool use/results, usage, and stop reasons |

```bash
curl http://127.0.0.1:8090/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","max_tokens":128,"messages":[{"role":"user","content":"Hello"}]}'
```

The Messages adapter supports automatic tool choice and text-only content. Unsupported content blocks and forced tool
choices return a request error. Images, hosted tools, signed thinking, and other hosted-provider features are outside
this compatibility subset. With `stream: true`, Messages responses use SSE message and content-block events **after
the generated turn has been parsed**; this endpoint does not yet deliver token-by-token deltas. OpenAI streaming
continues to deliver incremental output. Stop sequences are forwarded; the adapter currently reports a normal stop as
`end_turn`, without identifying which stop sequence matched.

For `deepseek_v41`, the server loads `python/serve/deepseek_v41/chat_format.py` when present; otherwise it uses
`python/serve/generic/chat_format.py`. The same selection applies to every endpoint. The generic adapter needs the
model's tokenizer and chat template; structured tool/reasoning parsing also depends on its response-format metadata.
Fallback selection alone does not certify the upstream DeepSeek tool syntax. `--format` explicitly overrides dispatch.

## Devices and qualification

- **MacBooks:** the `mac` profile serves CLI and OpenCode. Memory and SSD capacity must fit the selected artifacts,
  resident weights, state, and cache. Do not infer 16 GB suitability for DeepSeek from smaller-model results.
- **iPhone 15 Plus:** the 6 GB class uses `phone-small` with reduced resident precision and a bounded cache.
- **iPhone 17 Pro:** the 12 GB class can use `phone` when available memory meets its selection rule. Available memory
  at model open, rather than the marketing device name alone, determines automatic selection.

The existing iOS app catalog covers `Inkling 2 Mini` and `Qwen4-35B-A3B`. `Qwen3.8-Flash-Next 180B` and `DeepSeek-V4.1-Flash 510B` require desktop/workstation-class storage and memory. Build/signing instructions are in [apps/ios](../apps/ios/README.md).

## Live device measurements

Only live Mac/iPhone measurements are reserved below. Each pending cell is a Step 3 re-measurement slot, **not a claim
that the model already runs on that device**. Record unsupported combinations as such after qualification. Remove the
marker when replacing it with a measured result or an explicit unsupported status.

| Model | MacBook (Base M4 16 GB) Decode & Prefill | iPhone 15 Plus (6 GB `phone-small`) | Accuracy vs. `W3_g64` Quantization |
|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4_moe`) | **Decode (`hub4`, Quiet Base M4 16 GB, `results/mac_q4_unified_2026-12-20.json`):** `exact+ResComp` `0` diffs, `verify_check_32` `ok: True`; `verify-bench` (`step 30.61ms`, `W=2 37.73ms (1.233×)`, `W=4 55.29ms (1.806×)`, `W=8 96.37ms (3.149×)`); `6.6 GB` `20.64–21.44` exact (`22.23` `MTP3`) → `31.85` fast → **`39.57 tok/s`** `fast_both3` (`code`, `2.02 tok/step`, `head 2.95 ms/call`); `2.2 GB` `13.54` exact (`13.68` `CompDraft`) → `27.32` fast; `1.4 GB` `29.49 tok/s` fast. **Batched Cold Prefill (`prefill.fast=1` + `drop_upto=64`):** `64` tok `22.65 → 61.46 tok/s`, `512` tok `115.08 tok/s`, `2048` tok `104.95 → 203.14 tok/s` (`10.08 s`). **Agentic `dmserve` TTFT:** `6.865 s → 4.029 s` (`dmserve --check-ckpt` `greedy_identical: True`). Prior peak `mac_q4_unified_speed_2026-12-14.json`: `48.21 tok/s`. | `phone-small` (`41.31 GB`) exceeds this 128 GB unit's `9.91 GB` free (`results/ios_iphone15_inkling_unified_2026-12-20.json`). | Babel BF16 (`results/q4_kl_p2_2026-12-14.json`): `W4_g64 kl=0.05266`; `W3_g64 kl=0.12211` (`top1=0.88918`); **`p2_dynk0.80_beta0.15_unbiasw1 kl=0.08729` (`dnll=-0.00223`, `top1=0.89791`, strictly `< W3_g64`)**. |
| **Inkling 2 Mini** (`inkling2_loop`) | **Measured live (`mac`, Quiet Base M4 + native 3-layer `DSpark`, `results/mac_inkling_unified_2026-12-20.json`):** `verify_check_32` `0` diffs (`ok: true`), `exact_dspark_invariant: True`; `mv_nvfp4_multi_i8` `verify-bench` (`step 44.74ms`, `W=2 69.13ms (1.545×)`, `W=4 98.69ms (2.206×)`, `W=8 182.6ms (4.082×)`); `6.6 GB` `10.26–14.75` exact → `18.64` (`code`) / **`21.11 tok/s`** (`pitt` `fast_dspark5`); `2.2 GB` `14.93` (`code`) / `16.51` (`pitt`); prefill `21.77..76.00 tok/s`; `dmserve` TTFT `11.154 s → 4.285 s`. | **Measured live (`15.53 GB`, `results/ios_iphone15_inkling_unified_2026-12-20.json` & `results/ios_iphone15_inkling_dspark_2026-12-20.json`):** `1.50 tok/s` exact (`6.69 s` prefill) → **`5.62 tok/s` Paper-2 fast (`dynk=0.80:nvi8=1`, `3.75×`)** / **`2.19 s` prefill (`3.05×`)**, `4.72 tok/s` chat, `ui_ttft_ms 3010`; with `DSpark` (`mtp.safetensors`): `4.45 tok/s`, `1.873 tok/step` (`84` verifies / `186` accepted), `0` memory warnings. | Babel `11509820`: `dynk=0.80:beta=0.05:nvi8=1` achieves **`0.03375` KL / `+0.02598` ΔNLL / `93.63%` top-1** vs `W3_g64` `0.03632` / `+0.02776` / `92.02%` (`results/inkling_paper2_2026-12-14.json`); regularized `comp_inkling_i128.bin` + `dflash_inkling_v2.json`. |
| **Qwen3.8-Flash-Next 180B** (`qwen4_exp`) | Prior verified Base M4 (`3.0 GB` cache): `4.3–4.4` exact / `5.9–6.0` fast tok/s; `126 GB` folder exceeds internal Mac free space (`qwen4_exp` 16/16 `tiny_all.sh` PASS on `unified-release`). | Unsupported on 6 GB class (`4.23B+` resident). | Babel `11516034` BF16 (`results/q180b_paper2_2026-12-14.json`): `W4_g64 kl=0.14360` (`top1=0.87958`), `W3_g64 kl=0.28951` (`top1=0.83770`), **`p2_dynk0.80_beta0.15_unbiasw1 kl=0.24824` (`top1=0.84817`, strictly `< W3_g64`)**. |
| **DeepSeek-V4.1-Flash 510B** (`deepseek_v41`) | Engine `MXFP4_G32` + `MXFP4_MSB2` + `run_ahead_step` (`picks: 6, depth: 1`) + Metal `add_mxfp4` (**5,963,518 outputs / 0 bit diffs** in `gpu_gemm_check`) + `verify()`/`commit()` + `ScreenHead` verified (`deepseek_v41/tiny_check.py` PASS, `f32` `6.53e-6`, `48/48` greedy). Calibrated Mac sweeps (`results/dsv41_paper2_2026-12-14.json`): M4 Max 64 GB `6.83 → 11.00 tok/s`, M4 Max 128 GB `15.88 → 21.01` (`code 32.2`), M4 Ultra 192 GB `33.91 → 39.83` (`code 62.3`); `sim_dsv41_mac.py --p2-selftest` traffic ratios: `0.5255×` (`dynk+sticky`), `0.3401×` (`+2P`). | Unsupported on 6 GB class. | Real 8×H200 109-cell closed-loop eval (`results/deepseek_v41/router_eval_summary.json`): `+0.0016` ΔNLL (`full_k8_h512`, `96.14%` mass); real `DSpark` acceptance `code τ=5.888`, `agent τ=3.980`. |

Each result must identify hardware/RAM, OS/build revision, model revision, profile, effective preset, precision,
cache budget, prompt/decode lengths, cold/warm state, power/thermal conditions, repetitions, and peak-memory method.
Report prefill/first-token latency separately from decode tokens/s. Do not substitute simulator output or estimated
phone speeds for live measurements.

## Release integration and validation

The manifest changes require regenerating `src/core/published_defaults.inc` with
`python3 python/convert/published_defaults.py`, then rebuilding. That generated file is maintained by the core owner
and is outside this interface change's file scope. `--check` intentionally fails until it matches; the tiny runner
retains that check rather than hiding stale fallback defaults.

Run `tests/tiny_all.sh` with the documented `TORCH_PY`, `MLX_PY`, and `BUILD` settings. Existing family and variant checks
remain in place. When `tests/deepseek_v41/tiny_check.py` exists, the runner includes the DeepSeek generator/derivation
pipeline and invokes that check with `TINY`, `TINY_OUT`, `DMENG_BIN`, and `DMSERVE_BIN`. Without that file, the default
suite omits DeepSeek; an explicit DeepSeek selection reports a skip. Integration must supply its generator as well.

Release qualification also exercises each flagship's real tokenizer/template, ordinary and streaming requests,
reasoning, a tool-use/tool-result round trip, and exact/fast mode resolution. Synthetic protocol checks do not establish
real-model accuracy, device fit, or a successful live agent session.
