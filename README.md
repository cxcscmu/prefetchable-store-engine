# prefetchable-store

Run mixture-of-experts language models from SSD with one engine and one model manifest. Small prediction routers name
experts before they are needed; asynchronous reads overlap computation, and a bounded memory cache holds active weights.
The backbone stays frozen. Choose lossless execution with `exact`, or the published Paper-2 research preset with `fast`.

The unified engine powers four flagship models through one shared C++/Metal/Swift core (`exact` = 100% lossless; `fast` = Paper-2 research stack strictly `< W3_g64` quantization loss):

| Model | Download alias | Engine family |
|---|---|---|
| Qwen4-35B-A3B | `qwen4` | `qwen4_moe` |
| Inkling 2 Mini | `inkling` | `inkling2_loop` |
| Qwen3.8-Flash-Next 180B | `180b` | `qwen4_exp` |
| DeepSeek-V4.1-Flash 510B | `deepseek` | `deepseek_v41` |

Model-family integration, downloadable artifacts, and device qualification are separate requirements. In particular,
DeepSeek needs a build containing its family implementation and a converted, manifest-bearing model folder. The
`deepseek` alias selects `jalenluorion/DeepSeek-V4.1-Flash-prefetchable-store`, not the upstream unconverted weights.
See the [unified release guide](docs/RELEASE_UNIFIED.md) for presets, compatibility boundaries, and measurement status.

## Quick start on a Mac

Build on Apple Silicon, then inspect the selected profile before downloading. Disk and memory requirements depend on
both the model and its profile; support for a family does not imply that every model fits every MacBook.

```bash
cmake -S . -B build
cmake --build build -j
python3 -m pip install huggingface_hub tokenizers jinja2

python3 python/fetch.py qwen4 --profile mac --list
python3 python/fetch.py qwen4 model --profile mac
build/dmeng --model model --mode exact --chat --prompt "Write a haiku about rivers." --n 200
```

Replace `qwen4` with `inkling`, `180b`, or `deepseek`. `fetch.py` reads `moved-store.json` and fetches only the
profile's listed files. `--list` reports the repository, family, profiles, effective mode strings, and known download
size in GB and GiB. Unpublished file sizes are shown as unknown, not zero. It fetches only the manifest for inspection.

## OpenCode and API clients

```bash
python3 python/serve/dmserve.py --model-dir model --model-id local-model --mode exact --port 8090
curl http://127.0.0.1:8090/v1/models
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'
```

Use this local provider in your project's `opencode.json`:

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

The Python server provides OpenAI Chat Completions (`/v1/chat/completions`), model discovery (`/v1/models`), and an
Anthropic Messages text/tool adapter (`/v1/messages`). All use the same tokenizer, family chat format, worker, and
request queue. OpenAI streams token deltas; the Messages adapter emits SSE blocks after parsing the completed turn.
It is a text/tool compatibility subset, not a complete implementation of either hosted API. The server binds to
loopback. `build/dmserve` is the internal model worker; launch the Python front end for HTTP clients.

## iPhone and MacBook interfaces

| Device | Interface | Profile and qualification |
|---|---|---|
| Apple Silicon MacBooks | Raw `dmeng` CLI; OpenCode or API clients through `dmserve` | `mac`; size cache to available memory and provision the model's SSD footprint |
| iPhone 15 Plus, 6 GB | [PhoneStore iOS app](apps/ios/README.md) | `phone-small`; requires the model's small resident weights, bounded cache, and app catalog entry |
| iPhone 17 Pro, 12 GB | PhoneStore iOS app | `phone` when available memory permits; profile selection follows available memory, not the device name |

Build the iOS app from `apps/ios/MovedStore.xcodeproj` with your signing team and bundle identifier. The app uses the
same engine through its C API. The established app catalog covers Qwen3.6 and Inkling; this interface update does not
add catalog entries or qualify all four flagship models on phones. Qwen4, the 180B model, and DeepSeek require their
own artifacts and device validation before advertising phone availability.

## Unified Headline Results

- **Base M4 16 GB (`Qwen4-35B-A3B`, `hub4`):** `21.75 tok/s` (`exact`) / **`28.54 tok/s` (`fast`, `32.09` warm, `0.53` urgent MB/tok)** at `6.6 GB` cache; **`27.15 tok/s` (`23.0 MB/tok`, `32.84` warm)** at `1.4 GB` cache; **`165.7 tok/s`** batched `2048`-token prefill (`prefill.fast=1`), and **`6.62 s → 0.99 s`** agentic multi-turn TTFT with prefix caching ([`mac_q4_unified_2026-12-14.json`](results/mac_q4_unified_2026-12-14.json), [`mac_q4_agentic_prefill_2026-12-14.json`](results/mac_q4_agentic_prefill_2026-12-14.json)).
- **Base M4 16 GB (`Inkling 2 Mini`, `mac`):** `5.57 tok/s` (`exact`, `510.79 MB/tok`) → **`19.94 tok/s` (`Paper-2 fast`, `17.13 MB/tok`, `3.58×` speedup, `29.8×` SSD reduction)** and **`19.94 tok/s` (`17.10 MB/tok`)** with `ResComp` at `2.2 GB` cache; **`18.86 tok/s` (`33.65 MB/tok`)** vs `10.25 tok/s` (`exact`) at `6.6 GB` cache; `1024`-token `fast` prefill `65.38 → 73.80 tok/s` (`+12.9%` with `prefill.fast=1`) ([`mac_inkling_unified_2026-12-14.json`](results/mac_inkling_unified_2026-12-14.json)).
- **iPhone 15 Plus 6 GB (`Inkling 2 Mini`, `phone-small`):** `1.47 tok/s` (`exact`) → **`5.36 tok/s` (`fast`, `3.65×`)** and **`8.06 s → 2.14 s` prefill (`3.77×`)** with `0` memory warnings ([`ios_iphone15_inkling_baseline_2026-12-14.json`](results/ios_iphone15_inkling_baseline_2026-12-14.json)).
- **Accuracy vs. Quantization (`< W3_g64`):** On Babel real weights, Inkling Paper-2 `fast` (`dynk=0.80:beta=0.05:nvi8=1`) reaches `0.03375` KL / `93.63%` top-1 vs `W3_g64`'s `0.03632` KL / `92.02%` ([`inkling_paper2_2026-12-14.json`](results/inkling_paper2_2026-12-14.json)); Qwen4 `fast` stays within `-0.0125` ΔNLL (`87.9%` top-1) vs `W3_g64`'s `0.2016` KL / `81.5%` ([`q4_paper2_2026-12-14.json`](results/q4_paper2_2026-12-14.json)).

See [docs/RELEASE_UNIFIED.md](docs/RELEASE_UNIFIED.md#live-device-measurements) for the full 4-flagship device matrix, OpenCode configuration, and measurement conditions.

## Exact, fast, and quantization

- **`exact`: 100% lossless execution of the selected weights.** Prediction affects when records are read, not the
  model's final expert choices. Cache misses are waited for. This adds no approximation relative to the same weights
  and execution path in memory; it does not undo quantization already present in the model profile.
- **`fast`: Paper-2 research stack.** Published presets combine sticky cache-aware selection, dynamic expert count
  (`dynk`), and two-plane execution where configured. The three updated Qwen presets are the supplied Babel-verified
  winners with measured loss **strictly below `W3_g64`** on that evaluation workload.
- **Accuracy claims have a reference.** `W3_g64` denotes the three-bit, group-size-64 comparison baseline. The fast
  result is an empirical loss comparison, not bit identity, a per-prompt bound, or a guarantee across all models and
  devices. Weight quantization and runtime approximation must be reported separately.

`--mode exact|fast` works in both CLI and server. An explicit mode overrides the profile's default mode; profile-level
mode definitions can still override the model-level preset. In particular, existing `phone-small` overrides remain.
Inkling and DeepSeek retain their own published mode definitions. See [manifest presets](docs/MANIFEST-PRESETS.md)
and [release details](docs/RELEASE_UNIFIED.md#published-presets) for the exact strings.

## Architecture and development

Experts stay as contiguous SSD records. Early routers schedule reads; priority queues favor urgent misses; cache
policies retain recurring experts. Models with token-addressed n-gram memory can fetch those rows before the layer
runs. The shared engine owns storage, scheduling, prefill, and serving, while each family owns its model computation.

| Path | Purpose |
|---|---|
| `include/dmeng/`, `src/core/` | Shared engine, storage, kernels, and expert scheduling |
| `src/models/` | Model-family implementations |
| `tools/` | CLI, model worker, derived-file utilities |
| `python/` | Download, conversion, tokenization, and HTTP serving |
| `bindings/c/`, `apps/ios/` | C API and PhoneStore |
| `train/`, `bench/`, `results/` | Training, evaluation, and recorded evidence |
| `tests/` | Synthetic models and reference/invariance checks |

Run `tests/tiny_all.sh` after building and installing each family's test dependencies. The runner includes DeepSeek's
`tiny_check.py` when that integration supplies it. Generated published defaults must match the manifests; regenerate
with `python3 python/convert/published_defaults.py` as part of release integration.

Read [format](docs/FORMAT.md), [advanced options](docs/ADVANCED.md), [tests](tests/README.md), and
[training](train/README.md) for implementation details. Code is MIT licensed; model artifacts retain their respective
upstream licenses.
