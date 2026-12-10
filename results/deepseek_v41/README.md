# DeepSeek-V4.1-Flash Early Router Training & Mac Deployment Simulation (WIP)

Prediction router training (`120M` tokens, 8-stage zero-bubble pipeline parallelism on 8× H200), 109-cell closed-loop evaluation, real multi-domain + native `DSpark` trace capture, and calibrated Apple Silicon Mac deployment sweeps for `deepseek-ai/DeepSeek-V4.1-Flash` (`40` MoE layers, `384` native MXFP4 experts/layer, `K=6`, `18.81 MB`/record, `202.8 GB` FP8 Engram at layers `[1, 14]`).

## 1. Training & 8-Stage Pipeline Acceleration

- **Trainers:** `train/router_deepseek_v41.py` (single-process reference, `PROBE_OK` `max_abs = 0.0`) and `train/router_deepseek_v41_pp.py` (8-stage continuous zero-bubble PP, verified `0.00e+00` equivalence against single-process).
- **Throughput:** `270 tok/s` (initial) → `435 tok/s` (fast FP4 MoE dispatch) → **`3,334 tok/s`** (8-stage PP, **`12.4×`** total speedup; `69.6–71.9 GB` peak VRAM per H200).
- **Schedule:** `14,648` steps (`120.0M` tokens across `wiki`, `web`, `chat`, `code`, `agent`), all 9 variants exported to fp32 `.npz` (`0` non-finite parameters) and wired into `train/export_routers.py` (`deepseek_v41`).

## 2. Final Held-Out Recall (64 Windows × 5 Domains)

| Variant | Params | r@6 | r@10 | r@12 | r@16 | Mass w@12 | Mass w@16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_k1_h512` | 554.0M | 0.7530 | 0.8806 | **0.9076** | **0.9384** | 0.9393 | 0.9601 |
| `full_k2_h512` | 549.4M | 0.7278 | 0.8563 | **0.8855** | **0.9200** | 0.9229 | 0.9468 |
| `full_k4_h512` | 540.3M | 0.7007 | 0.8293 | **0.8603** | **0.8985** | 0.9040 | 0.9310 |
| `full_k6_h512` | 531.1M | 0.6825 | 0.8108 | **0.8429** | **0.8831** | 0.8903 | 0.9193 |
| `full_k8_h512` | 521.9M | 0.6712 | 0.7991 | **0.8318** | **0.8733** | 0.8813 | 0.9116 |
| `lin_k2` | 232.2M | 0.7164 | 0.8451 | 0.8753 | 0.9116 | 0.9156 | 0.9410 |
| `lin_k4` | 228.3M | 0.6888 | 0.8176 | 0.8495 | 0.8893 | 0.8959 | 0.9244 |
| `lin_k6` | 224.4M | 0.6696 | 0.7980 | 0.8310 | 0.8729 | 0.8811 | 0.9117 |
| `lin_k8` | 220.4M | 0.6567 | 0.7848 | 0.8184 | 0.8617 | 0.8708 | 0.9028 |
| `transplant_k1` / `k8` | 0 | 0.6554 / 0.3817 | 0.7678 / 0.4647 | 0.7950 / 0.4927 | 0.8296 / 0.5358 | 0.8352 / 0.5584 | 0.8606 / 0.5954 |
| `prevtok` | 0 | 0.3530 | 0.4326 | 0.4570 | 0.4930 | 0.4891 | 0.5189 |

## 3. Closed-Loop Evaluation Highlights (5-Domain Mean vs. Exact Backbone)

Reference exact NLL: `wiki 1.2653`, `web 2.0971`, `chat 1.5129`, `code 0.6089`, `agent 1.2140`. Full 109-cell data in `router_eval_summary.json`.

| Regime | Variant | `(m, W, cap)` | Mean ΔNLL | Mass | Reads/L | NVMe MB/tok | Resident Experts |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Base (`m=10, W=3`) | `full_k1_h512` | `(10, 3, none)` | **`-0.0008`** | 94.04% | 4.32 | 3,252 | 998 |
| Base (`m=10, W=3`) | `full_k8_h512` | `(10, 3, none)` | **`+0.0077`** | 89.60% | 4.14 | 3,117 | 976 |
| Base (`m=10, W=3`) | `transplant_k8` / `prevtok` | `(10, 3, none)` | `+0.0989` / `+0.4912` | 64.1% / 64.0% | 5.11 / 4.97 | 3,848 / 3,736 | 1,095 / 1,075 |
| Near-lossless lag-8 | `full_k8_h512` | `(16, 15, none)` | **`+0.0016`** | 96.14% | 2.72 | 2,046 | 3,275 (60.2 GB) |
| Bounded ~43 GB LRU | `full_k8_h512` | `(12, 15, 64)` | **`+0.0034`** | 94.11% | 2.59 | 1,949 | 2,346 (43.1 GB) |
| Bounded ~23 GB LRU | `full_k8_h512` | `(12, 7, 32)` | **`+0.0043`** | 91.89% | 4.11 | 3,094 | 1,271 (23.3 GB) |

## 4. Calibrated Apple Silicon Mac Deployment Simulation (`bench/sim_dsv41_mac.py`)

Driven by real captured traces (`bench/capture_dsv41_traces.py`: `20,480` multi-domain tokens + `1,280` autoregressive decode tokens with DeepSeek-V4.1-Flash's native 3-layer / 5-token `DSpark` head). Calibrated against `README.md` M4 180B measurements (`4.35` vs. `4.3–4.4 tok/s` exact; `5.94` vs. `5.9–6.0 tok/s` fast). Full JSON in `mac_sim_results.json`.

| Mac Profile | Cache | Hit Rate | Single-Tok CPU (exact) | Single-Tok Metal+Split (exact) | Single-Tok Metal (`fast` 0.12) | Gated `DSpark` (`thr=.70/.85`, exact) | Gated `Both` (`fast` 0.12) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M4 32 GB** (`3.4 GB/s`) | 20 GB | 64.3% | 1.60–1.73 tok/s | 1.69 tok/s | 2.57 tok/s | **1.72 tok/s** | **2.54 tok/s** |
| **M4 Pro 48 GB** (`5.5 GB/s`) | 35 GB | 75.1% | 3.32–3.50 tok/s | 3.90 tok/s | 6.18 tok/s | **3.95 tok/s** | **6.01 tok/s** |
| **M4 Max 64 GB** (`6.5 GB/s`) | 48 GB | 80.9% | 4.77–4.86 tok/s | **6.83–7.07 tok/s** | **11.00 tok/s** | 6.43 tok/s | 9.92 tok/s |
| **M4 Max 128 GB** (`7.0 GB/s`) | 108 GB | 93.0% | 8.25–8.31 tok/s | 15.81 tok/s | 22.55 tok/s | **15.88 tok/s** (`code 24.6`) | **21.01 tok/s** (`code 32.2`) |
| **M4 Ultra 192 GB** (`7.5 GB/s`) | 168 GB | 97.5% | 12.96–13.11 tok/s | 33.11 tok/s | 42.00 tok/s | **33.91 tok/s** (`code 53.9`) | **39.83 tok/s** (`code 62.3`) |

Key takeaways:
- `dmeng`'s `--evict auto` (`hazard_pool`) beats `lru_caps` by **+14.4%** (`6.83` vs. `5.97 tok/s` on M4 Max 64 GB).
- Metal GPU decode is the highest-ROI infrastructure upgrade (**+48% to +153%** exact).
- Uncalibrated `DSpark` (`thr=0`, `46.4%` precision) hurts SSD-bound 32–64 GB Macs due to rejected-draft reads; gating with `DSparkConfidenceHead` (`thr=0.70–0.85`) lifts precision to **`88.3%–93.4%`** and yields strong wins on 128–192 GB Macs and code/agent workloads.

## 5. How We Run & Deploy DeepSeek-V4.1-Flash

### Memory Layout (Active in RAM vs. Cold on SSD)
DeepSeek-V4.1-Flash has ~510 GB of total release weights (`40` MoE layers × `384` native MXFP4 experts + `202.8 GB` FP8 Engram tables at layers `[1, 14]`), of which only a small subset is active per token (`K=6` routed experts/layer + `24` hashed Engram rows/layer):

| Component | Location | Footprint | Runtime Mechanism |
| --- | --- | ---: | --- |
| **Routed experts** (`40 × 384`, MXFP4) | **SSD** (`store/layer_00..39.bin`) | 288.9 GB | 16 KB page-aligned records (`18.81 MB`/expert); streamed asynchronously into a RAM LRU/hazard cache via `pread` |
| **Engram FP8 tables** (layers `1`, `14`) | **SSD** (`engram/` via `RowStore`) | 202.8 GB | Token-ID n-gram hash addresses known at token start (`~6.4 KB`/layer read per token) |
| **Input embeddings** (`embed_tokens`, bf16) | **SSD** (`embeddings.safetensors`) | 1.3 GB | `EmbedRows` reads 1 row (`10 KB`) per token |
| **Always-active weights** (attention, mHC, 40 shared experts, `lm_head`, norms, released routers) | **RAM** (`resident_q8.dmres1`) | ~6.0 GB | 8-bit MLX-affine resident file derived from `resident.safetensors` |
| **Trained prediction router** (`lin_k8` / `full_k*_h512`) | **RAM** (`router.*.q8.dmr1`) | 0.23–0.55 GB | 8-bit engine router derived from `.safetensors` container (`~0.12–0.28 GB` at 4-bit) |
| **Expert cache slab** (`--cache-gb`) | **RAM** (remaining free memory) | Configurable | Online hazard eviction (`--evict auto`), priority urgent > prefetch SSD reader queue |

### Technologies Used
1. **Frozen-Backbone Lag-`k` Prediction Routers (`train/router_deepseek_v41_pp.py`):** Per-layer linear or 512-hidden MLP heads on `[rmsnorm(emb) * w, h_prev, h_lag]` trained with KL divergence against the frozen backbone's top-6 routing distribution using 8-stage zero-bubble pipeline parallelism and TileLang FP4 MoE kernels (`12.4×` faster than single-process).
2. **Asynchronous Prefetching & Exact Verification (`dmeng` architecture):** At token start and layer `L`, the prediction router names likely experts `k` layers ahead so SSD reader threads overlap reads with intermediate layer compute. The model's own frozen router still makes every final choice: `exact` mode waits on misses for bit-identical outputs, while `fast` mode skips low-weight uncached experts.
3. **Optional Speculative Decoding (`DSpark` + `LookupSource`):** DeepSeek-V4.1-Flash ships with a 3-layer, 5-token `DSpark` draft head (`mtp.0..2`) and a built-in `DSparkConfidenceHead`; gating draft length by confidence (`thr=0.70–0.85`) avoids SSD waste from rejected tokens while amortizing reads across accepted multi-token verify batches.

### Current Workflow & Distributing the Trained Routers
1. **Training / Trace Capture (multi-GPU Linux):**
   ```bash
   # Train all 9 router variants (8x GPU, 8-stage PP)
   torchrun --standalone --nnodes=1 --nproc_per_node=8 train/router_deepseek_v41_pp.py

   # Capture real multi-domain + native DSpark traces & run Mac deployment simulator
   MODEL_SRC=/path/to/DeepSeek-V4.1-Flash DATA_DIR=/path/to/data EXPORT_DIR=/path/to/export \
     OUT_DIR=/path/to/traces torchrun --standalone --nnodes=1 --nproc_per_node=8 bench/capture_dsv41_traces.py
   python bench/sim_dsv41_mac.py --trace-dir /path/to/traces
   ```
2. **Packaging & Hosting Trained Routers (Hugging Face, not GitHub):**
   The 9 trained fp32 router `.npz` exports total ~14 GB (~0.44–1.11 GB each in fp16; ~0.23–0.55 GB in 8-bit `dmr1`), so they should be published in a **Hugging Face weight repository** rather than committed to GitHub. Convert them into the standard `moved-store` router containers via `train/export_routers.py`:
   ```bash
   python train/export_routers.py fp16 /path/to/export/dsv41_router_*.npz
   python train/export_routers.py container deepseek_v41 /path/to/model_dir /path/to/export --run dsv41_r_main
   ```
3. **Engine Integration (Follow-up PR for Live Apple Silicon Inference):**
   To run live inference through `build/dmeng` on Apple Silicon, the follow-up PR adds the `deepseek_v41` SSD store converter (`python/convert/deepseek_v41/`), native `MXFP4` (`mxfp4_g32`) + `sqrt(softplus)` / Clamped SwiGLU MoE support in `src/core/`, and the `src/models/deepseek_v41/` forward pass (following `src/models/qwen4_exp/`).

