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
same engine through its C API. The established app catalog covers Inkling 2 Mini and Qwen4-35B-A3B; Qwen3.8-Flash-Next 180B and DeepSeek-V4.1-Flash 510B require desktop/workstation storage and memory.

## Unified Headline Results

All live MacBook numbers below were measured on a clean post-reboot **Base M4 16 GB** (`results/mac_q4_metal_2026-12-20.json`, `results/mac_q4_unified_2026-12-20.json`, `results/mac_inkling_metal_2026-12-20.json`, `results/mac_inkling_unified_2026-12-20.json`), and iPhone numbers on a paired **iPhone 15 Plus 6 GB** (`results/ios_iphone15_inkling_metal_dspark_2026-12-20.json`):

| Flagship Model | Hardware / Cache | `exact` (0-Loss) | `fast` (`< W3_g64`) | Prefill & Agentic TTFT | Accuracy vs. `W3_g64` (Babel BF16) |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4_moe`) | Base M4 16 GB (`6.6 GB`) | `18.72–21.44 tok/s` (`22.23` `MTP3`) | **`32.12`** plain / **`39.57 tok/s`** `MTP3+lookup` (`W=8` Wave-3 GPU `95.21ms` < CPU `101.20ms`) | **`202.86 tok/s`** (`2048`-tok Metal prefill, `2.08×`); TTFT `6.87 → 4.03 s` | **`0.08729` KL / `89.79%` top-1** vs `W3_g64 0.12211` / `88.92%` (`q4_kl_p2_2026-12-14.json`) |
| **Inkling 2 Mini** (`inkling2_loop`) | Base M4 16 GB (`6.6 GB`) | `14.75–19.42 tok/s` | **`22.69–22.99 tok/s`** (`21.11` `DSpark5`) | **`80.09 tok/s`** (`NVFP4` Metal prefill, `+15.6%`); TTFT `11.15 → 4.29 s` | **`0.03375` KL / `93.63%` top-1** vs `W3_g64 0.03632` / `92.02%` (`inkling_paper2_2026-12-14.json`) |
| **Inkling 2 Mini** (`inkling2_loop`) | iPhone 15 Plus 6 GB (`phone-small`) | `1.50 tok/s` (`6.69 s` prefill) | **`5.62 tok/s`** (`3.75×`) / **`4.94 tok/s` Metal `DSpark`** (`+11%` over CPU, `0` warnings) | **`2.19 s` prefill (`3.05×`)**, `3.01 s` UI TTFT | Same `dynk=0.80:nvi8=1` preset |
| **Qwen3.8-Flash-Next 180B** (`qwen4_exp`) | M4 16 GB / M4 Max (sim) | `4.3–4.4` (16 GB) / `14.7–17.9` (M4 32 GB sim) | `5.9–6.0` (16 GB) / `31.4–38.8` (M4 Max sim) | Shared `qwen4_exp` Metal prefill & verify | **`0.24824` KL / `84.82%` top-1** vs `W3_g64 0.28951` / `83.77%` (`q180b_paper2_2026-12-14.json`) |
| **DeepSeek-V4.1-Flash 510B** (`deepseek_v41`) | M4 Max 64–128 GB / Ultra (sim) | `6.83` (64 GB) / `15.88` (128 GB) / `33.91` (Ultra) | `11.00` (64 GB) / `21.01` (`code 32.2`) / `39.83` (`code 62.3`) | `MXFP4_G32` + Metal `add_mxfp4` (`0` bit diffs) | `8×H200` router `+0.0016` ΔNLL (`96.14%` mass); `8×A6000` KL queued (`11558796`) |

See [docs/RELEASE_UNIFIED.md](docs/RELEASE_UNIFIED.md#live-device-measurements) and [docs/SOURCE_OF_TRUTH.md](docs/SOURCE_OF_TRUTH.md) for the full 4-flagship device matrix, OpenCode configuration, and measurement conditions.

## Two-Bucket Architecture (`exact` vs. `fast`)

- **Bucket 1 — Industry-Grade Systems (`exact`, 100% lossless on selected weights):** Early lag-`k` routers (`linear_k2`, `mlp_k2_h512`, `xtok_s47`, `full_k4_h512`), priority async NVMe queue + `F_NOCACHE`, online hazard eviction, spare-memory OS probation tier, `ngram4`/Engram SSD memory, format-native NEON/SME & Metal kernels (`AFF4`/`AFF8`/`FP8B`/`NVFP4`/`MXFP4`), hardware-adaptive `GpuHalf::device_is_high_bw()` Metal decode/prefill (`prefill.fast=1` + `drop_upto=64`), prefix cache + checkpoints, `ScreenHead`, and speculative drafting (`MTP3`/`DSpark`/`DFlash`).
- **Bucket 2 — Paper-1 & Paper-2 Research (`fast`, strictly `< W3_g64`):** Unbiased depth-weighted sticky routing (`:beta:depth=1:unbiasw=1`), scale-normalized dynamic-K (`:dynk`), selective `:nvi8=1`, `0%`-bloat 2-plane progressive storage (`AFF4_MSB2`, `NVFP4_MSB2`, `MXFP4_MSB2`), compact resident residual compensator (`Core::ResComp` `DMC1`), confidence/disagreement gate (`:gate=T`), batch tail drop (`:bdrop=1`), and `CompDraft` (`--draft comp`).
  The three Babel-verified `fast` presets (`qwen4_moe`, `inkling2_loop`, `qwen4_exp`) all achieve measured loss **strictly below `W3_g64`** quantization.
- **Accuracy claims have a reference.** `W3_g64` denotes the three-bit, group-size-64 comparison baseline. Weight quantization and runtime approximation must be reported separately.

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
