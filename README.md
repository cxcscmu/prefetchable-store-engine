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

Measured on **Base M4 16 GB** (`mac` profile, `6.6 GB` cache) and **iPhone 15 Plus 6 GB** (`phone-small`):

| Model | Device | `exact` (lossless) | `fast` (`< W3_g64`) | Prefill & TTFT | Quality vs. `W3_g64` |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | Base M4 16 GB | `18.7–21.4 tok/s` (`22.2` `MTP3`) | **`32.1`** plain / **`39.6 tok/s`** `MTP3+lookup`; `DFlash` `19.26` (`5.5G`) / `17.18` (`2.2G`, `1.98 tok/step`) | **`202.9 tok/s`** (`2048`-tok Metal prefill, `2.08×`); TTFT `6.87 → 4.03 s` | **`0.08729` KL / `89.79%` top-1** (`W3_g64`: `0.12211` / `88.92%`) |
| **Inkling 2 Mini** | Base M4 16 GB | `14.8–19.4 tok/s` | **`22.7–23.0 tok/s`** (`21.1` `DSpark5`); `DFlash+lookup` `7.42` (`1.30 tok/step`) | **`80.1 tok/s`** (`NVFP4` Metal prefill, `+15.6%`); TTFT `11.15 → 4.29 s` | **`0.03375` KL / `93.63%` top-1** (`W3_g64`: `0.03632` / `92.02%`) |
| **Inkling 2 Mini** | iPhone 15 Plus 6 GB | `1.50 tok/s` (`6.69 s` prefill); `64/64` exact parity CPU (`1.31`) vs Metal `gpu_pass` (`1.27 tok/s`) | **`5.62 tok/s`** (`3.75×`, CPU) / **`5.44 tok/s`** (`gpu_decode=1` Metal `gpu_pass`, `nominal` thermal) / **`4.94 tok/s`** Metal `DSpark` (`+11%` over CPU) | **`2.19 s`** prefill (`3.05×`), `3.01 s` TTFT | Same `dynk=0.80:nvi8=1` preset |
| **Qwen3.8-Flash-Next 180B** | M4 / M4 Max (sim) | `4.3–4.4` (M4 16 GB) / `14.7–17.9` (32 GB sim) | `5.9–6.0` (M4 16 GB) / `31.4–38.8` (Max sim); `DFlash` `tau=1.30/8` | Shared `qwen4_exp` Metal prefill & verify | **`0.22547` KL / `85.03%` top-1** (`W3_g64`: `0.28951` / `83.77%`) |
| **DeepSeek-V4.1-Flash 510B** | M4 Max / Ultra (sim) | `6.83` (64 GB) / `15.88` (128 GB) / `33.91` (Ultra) | `11.00` (64 GB) / `21.01` (`code 32.2`) / `39.83` (`code 62.3`) | `MXFP4_G32` + Metal `add_mxfp4` | **`0.21496` KL / `86.99%` top-1** (`0.13737` at `dynk=0.90`, `W3_g64`: `0.23812` / `86.47%`) |

See [docs/MODELS.md](docs/MODELS.md#live-device-measurements) for full measurement conditions and result files (including Metal single-CB decode/verify recovery: `14→3` command buffers/token, `0.00 ms` QSA CPU sync, `W=8` verify `83.00 ms` (`q4m`) / `83.95 ms` (`q4`), 40-layer 2-plane `coarsen_pf` `22.37 tok/s` vs `18.42` `COARSEN_PF=0`, [results/mac_q4_recovery_2026-12-24.json](results/mac_q4_recovery_2026-12-24.json), and [results/mac_q4_2plane_recovery_2026-12-24.json](results/mac_q4_2plane_recovery_2026-12-24.json)).

## How it works (`exact` and `fast`)

1. **Systems-side engine optimizations (`exact`, bit-identical to on-demand):**
   - **Early-routing MoE prefetch:** Lightweight lag-`k` routers (`linear_k2`, `mlp_k2_h512`, `xtok_s47`, `full_k4_h512`) predict upcoming expert selections early enough to overlap NVMe `F_NOCACHE` priority reads with compute, backed by online hazard eviction and a spare-memory OS probation tier.
   - **Persistent single-CB Metal decode/verify & `hmv_w8` kernels:** Unified NEON/SME and Metal kernels (`AFF4`, `AFF8`, `FP8B`, `NVFP4`, `MXFP4`) execute directly on compressed expert records. Single-command-buffer Metal decode/verify across `qwen4_moe`/`qwen4_exp`, `inkling2_loop`, and `deepseek_v41`, `simdgroup_half8x8` `hmv_w8` kernels (`102–105 GB/s` MoE peak at `W=1`, `1.17–1.22×` at `W=4..8`), measured Metal-vs-CPU bandwidth auto-routing, batched Metal `head_argmax_n`, batched `prefill.fast=1`, prefix-cache checkpoints, token-addressed Engram/n-gram SSD memory, and `ScreenHead` exact top-K output screening eliminate CPU–GPU sync stalls.
   - **Unified drafting & policy (`DraftSession` & `RoutingPolicy`):** `dmeng`, `dmserve`, and the C API share one `DraftSession` controller (`MTP3`, `DSpark`, `CompDraft`, and `DFlash` with `t=0` union prefetch) and one canonical `RoutingPolicy`, rolling back rejected drafts identically to plain decoding.
2. **Research contributions (`fast`, `< W3_g64`):**
   - **Cache-aware `RoutingPolicy` (sticky routing & dynamic `k`):** Unbiased depth-weighted sticky/hysteresis routing (`beta`) reuses resident experts across consecutive steps, while scale-normalized dynamic expert count (`dynk`) trims low-mass tail experts when SSD bandwidth is tight.
   - **Confidence-gated 2-plane storage (`coarsen_pf`) & `ResComp`:** `0%`-bloat two-plane layouts (`AFF4_MSB2`, `NVFP4_MSB2`, `MXFP4_MSB2`) split 4-bit experts into coarse and refinement planes with confidence-gated coarse prefetch (`coarsen_pf`, exact byte and net-ms accounting) and compact resident residual compensators (`DMC1`, `train/train_rescomp.py`).
   - **GPU-resident `DFlash` & cost-aware `DraftCtl`:** Metal `push_ctx`, `hmv_w8` verify, and `DMENG_DFLASH_F16` keep block-diffusion drafting sub-4 ms, gated by adaptive backoff (`32..256`) and a `< 1.5 GB` cache-displacement guard.

`W3_g64` denotes the three-bit, group-size-64 comparison baseline. Weight quantization and runtime approximation are
tracked separately.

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
- [Tests](tests/README.md) and [training](train/README.md)

Code is MIT licensed (`LICENSE`); model artifacts retain their respective upstream licenses.
