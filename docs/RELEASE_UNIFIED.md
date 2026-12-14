# Unified interface release

One manifest selects model artifacts and execution defaults for the command line, local agent server, and iOS C API.
The release presents four flagship models through the same `exact|fast` interface and retains Qwen3.6 compatibility.
This document separates published configuration, measured quality, and live device qualification.

## Models and formats

| Flagship | Family | Fetch alias | Model artifact repository |
|---|---|---|---|
| Qwen4-35B-A3B | `qwen4_moe` | `qwen4` | `jalenluorion/Qwen4-35B-A3B-prefetchable-store` |
| Inkling 2 Mini | `inkling2_loop` | `inkling` | `jalenluorion/Inkling-2-Mini-prefetchable-store` |
| Qwen3.8-Flash-Next 180B | `qwen4_exp` | `180b` | `jalenluorion/Qwen3.8-Flash-Next-prefetchable-store` |
| DeepSeek-V4.1-Flash 510B | `deepseek_v41` | `deepseek` | `jalenluorion/DeepSeek-V4.1-Flash-prefetchable-store` |

`35b` remains the alias for Qwen3.6-35B-A3B (`qwen3_5_moe`). All five family identifiers appear in CLI help.
A download alias identifies the intended artifact repository; it does not certify that an artifact has been published
or that a particular build contains the corresponding family. DeepSeek requires the separate engine/converter
integration and its converted manifest. An upstream checkpoint alone is not an engine-ready model folder.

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
| `qwen4_moe` | `approx:drop:w=0.15:beta=0.35:depth=1:unbiasw=1:dynk=0.72` |
| `qwen3_5_moe` | `approx:drop:w=0.15:beta=0.35:depth=1:unbiasw=1:dynk=0.72` |
| `qwen4_exp` | `approx:drop:w=0.12:mass=0.13:late=-1:beta=0.35:depth=1:unbiasw=1:dynk=0.72` |

These are the supplied Babel-verified Paper-2 winners, selected for measured loss strictly below `W3_g64`.
`beta` enables sticky cache-aware selection; `unbiasw=1` uses the original routing logits for weights; `dynk` selects a
dynamic number of experts by cumulative mass. Two-plane execution requires the relevant model/store configuration;
these strings alone do not create a second weight plane. Inkling and DeepSeek keep their own manifest definitions.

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

The existing iOS catalog covers Qwen3.6 and Inkling. This release's interface work does not modify the app catalog or
add phone artifacts. Qwen4, Qwen3.8-Flash-Next, and DeepSeek need explicit phone packaging and qualification before
being listed as available there. Build/signing instructions are in [apps/ios](../apps/ios/README.md).

## Live device measurements

Only live Mac/iPhone measurements are reserved below. Each pending cell is a Step 3 re-measurement slot, **not a claim
that the model already runs on that device**. Record unsupported combinations as such after qualification. Remove the
marker when replacing it with a measured result or an explicit unsupported status.

| Model | MacBook exact / fast tok/s | iPhone 15 Plus (6 GB) | iPhone 17 Pro (12 GB) |
|---|---|---|---|
| Qwen4-35B-A3B | **Measured (2026-12-14, Base M4 16 GB, `local/q4/hub4`, 96 decode tok after 9-tok prompt):** 2.2 GB cache: `13.84` (`resident_q8`, 162.4 MB/tok) / `25.57` tok/s (`resident_q4m` + Paper-2 `sticky`+`dynk`, 104.4 MB/tok); 6.6 GB cache: `16.98` / **`30.34 tok/s`** (47.3 / 44.4 MB/tok). See `results/mac_q4_unified_bench_2026-12-14.json`. | Pending live qualification (Xcode iOS 26.2 platform component not installed on build Mac; `apps/ios/MovedStore` Swift/C++ targets compile cleanly, `qwen4_chat_check.sh` passed). | Pending live qualification (12 GB `phone` profile). |
| Inkling 2 Mini | Prior verified Base M4 16 GB (`7.8 GB` cache, `README.md`): `17.3` exact / `20.2–21.9` fast tok/s (prose); weights not present on this Mac for re-run. | Prior verified iPhone 15 Plus (`1.5 tok/s` exact); Paper-2 `fast` (`beta=0.05`, `dynk=0.75`) pending device deploy (requires Xcode iOS 26.2 platform component for `actool`). | Pending live qualification (`phone` profile). |
| Qwen3.8-Flash-Next 180B | Prior verified Base M4 16 GB (`3.0 GB` cache, `README.md`): `4.3–4.4` exact / `5.9–6.0` fast tok/s; weights not present on this Mac for re-run. | Unsupported on 6 GB class (4.23B+ resident + SSD store). | Pending live qualification. |
| DeepSeek-V4.1-Flash 510B | Engine `deepseek_v41` + `MXFP4_G32` + Engram verified on tiny synthetic (`tiny_check.py` PASS, `f32` max diff `6.5e-6`, `i16` 100% greedy). Calibrated Mac simulator (`bench/sim_dsv41_mac.py --p2-selftest` PASS): M4 32 GB `1.62` exact / `2.54` Paper-2 fast (`3.27` w/ hypothetical 2-plane); M4 Max 128 GB `15.88` exact / `21.01` tok/s fast (prior trace sim). | Unsupported on 6 GB class. | Unsupported on 12 GB class. |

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
