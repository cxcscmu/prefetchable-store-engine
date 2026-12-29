# Training

The frozen-backbone training pipeline for `prefetchable-store` across all four flagship MoE families (`qwen4_moe`,
`inkling2_loop`, `qwen4_exp`, and `deepseek_v41`). All released backbone experts, attention projections, and embeddings
remain 100% frozen in every trainer; each trainer exports compact optional sidecars read by `dmeng`, `dmserve`, and
the iOS C API.

To make a new model prefetchable from the upstream release to a measured speed, see [NEW-MODEL.md](NEW-MODEL.md). For
the multi-GPU research roadmap across the active frozen-backbone levers, see [BLUEPRINT.md](BLUEPRINT.md).

## Files

| file | purpose |
|---|---|
| `common_hf.py` | Shared HuggingFace & DeepSeek-V4.1 loaders (`build_qwen4_moe_device_map`, `build_qwen4_exp_device_map`, `load_hf_model_and_tok`, `install_ampere_gpu_kernel`, `load_deepseek_v41`, `load_deepseek_v41_stage`), FineWeb-Edu stream and 5-domain corpus packer (`wiki`, `web`, `chat`, `code`, `agent`), live-LRU rollout simulator, offload-safe weight helpers, and `DMG2` binary I/O |
| `train_prefetch_router.py` | Unified early prefetch router trainer (`--family qwen4_moe\|inkling2_loop\|qwen4_exp\|deepseek_v41`), preserving `LagRouter` and optional cross-token `XRouter` (`--xtok-sources`), 5-domain packing, optional `--pp` pipeline parallelism (`deepseek_v41` via `torchrun`), optional `--sticky-gates` (`DMG2` `B_cache[L, E]` co-distillation target), and `.npz` / `*_fp16.npz` / `.safetensors` export |
| `train_sticky_router.py` | `DMG2` per-layer, per-expert cache-sticky routing bias trainer (`B_cache[L, E]`, `6–50 KB` `*.dmg2.bin` sidecars, all model weights frozen) |
| `train_dflash.py` | 5-tap parallel block-diffusion drafter (`DMDF1`, `dflash_*.dmdf1.bin`) with optional union expert-prefetch head |
| `export_routers.py` | Converts trainer `.npz` exports to float16 `.npz`, canonical router containers (`routers/<id>.safetensors`), and cross-token containers (`routers/xtok_s<S>_h<H>.safetensors`) |
| `quantizers.py` | Store and in-memory weight quantizers (`AFF4`, `AFF8`, MLX affine) and store readers in PyTorch |
| `_cli.py` | Shared environment/flag parser helper |
| `BLUEPRINT.md` | Multi-GPU training roadmap across the active frozen-backbone levers |
| `NEW-MODEL.md` | End-to-end guide to onboarding a new MoE model family |

Every training script includes a `--tiny` CPU self-test that validates all four model families end-to-end without
downloading weights:

```bash
python train/train_prefetch_router.py --tiny --family all
python train/train_sticky_router.py --tiny
python train/train_dflash.py --tiny
```

## Early prefetch routers (`train_prefetch_router.py`)

A router (`LagRouter`) for step `t` (layer `L`, or application `a` for looped `inkling2_loop`) reads
`[rmsnorm(emb), h_prev@t, h@t-k]` (omitting `h@t-k` for `t < k`) and predicts the target routing distribution at `t`
with the model frozen:

- **Softmax families (`qwen4_moe`, `qwen4_exp`):** `KL(p_target || softmax(z))` per layer.
- **Non-normalized score families (`inkling2_loop` sigmoid+bias, `deepseek_v41` `sqrt(softplus)+bias`):**
  `KL(0.5 * uniform(top-K) + 0.5 * wn || softmax(z))` per step/layer.
- **Sticky co-distillation (`--sticky-gates FILE.dmg2.bin`):** Loads a `DMG2` `B_cache[L, E]` sidecar and computes the
  target distribution through exact live-LRU cache rollouts (`simulate_live_lru_route`), aligning early prefetch
  predictions with the deployed `fast`-mode sticky router.
- **Cross-token routers (`--xtok-sources`):** Optional `XRouter` modules on `[h_t@S, h_t@a]` predicting token `t+1`'s
  routing at early step `a`.

### Data (5-domain packed corpus)

`common_hf.build_multidomain_corpus` builds and caches tokenized windows (`1024` tokens) in `RUN_DIR/data/<part>.pt`
across five balanced domains (disjoint held-out windows):

- `wiki`: `Salesforce/wikitext` (`wikitext-103-raw-v1`, train / test).
- `web`: `HuggingFaceFW/fineweb-edu` (`sample-10BT`, held out by `crc32(doc_id) % hold_mod == 0`).
- `chat`: `HuggingFaceH4/ultrachat_200k` (`train_sft` / `test_sft`), rendered through the family's chat template.
- `code`: `common-pile/stackv2_edu_filtered` (19 shards across 15 languages, held out by `crc32(repo_name)`).
- `agent`: `NousResearch/hermes-function-calling-v1`, `nebius/SWE-rebench-openhands-trajectories`, and
  `SWE-bench/SWE-smith-trajectories` rendered with native tool calls (held out by task ID).

Pass `--data-synth` for synthetic random token windows during offline tests, or `--data-dir DIR` to reuse a prebuilt
cache read-only.

### Commands by family

Requirements: PyTorch 2.9+ with CUDA, `transformers`, `datasets`, `accelerate`, `huggingface_hub`, `safetensors`,
`tokenizers`, and `numpy`.

```bash
# Qwen4-35B-A3B (40 layers, softmax top-8; 41 GB PLE n-gram table stays on CPU)
python train/train_prefetch_router.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B \
  --lags 1,2,3,4 --lin-lags 1,2,3,4 --hidden 512 --run-dir runs/q4m_r_main

# Qwen4-35B-A3B co-distilled against a trained DMG2 sticky cache-bias sidecar
python train/train_prefetch_router.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B \
  --lags 2 --lin-lags 2 --sticky-gates sticky_q4.dmg2.bin --run-dir runs/q4m_r_sticky

# Inkling 2 Mini (24 physical layers / 48 looped applications, sigmoid+bias top-8)
python train/train_prefetch_router.py --family inkling2_loop --model thinkingmachines/Inkling-2-Mini \
  --lags 1,2,4,8 --lin-lags 2,4 --hidden 512 --xtok-sources 41,47 --run-dir runs/ink_r_main

# Qwen3.8-Flash-Next 180B (48 layers, softmax top-10; --offload enables CPU layer streaming + 102 GB CPU PLE)
python train/train_prefetch_router.py --family qwen4_exp --model Qwen/Qwen3.8-Flash-Next \
  --lags 4 --lin-lags "" --hidden 1024 --offload --run-dir runs/q4e_r_main

# DeepSeek-V4.1-Flash 510B (40 layers, sqrtsoftplus+bias top-6; 8-stage zero-bubble pipeline parallel)
torchrun --standalone --nproc_per_node=8 train/train_prefetch_router.py \
  --family deepseek_v41 --pp --model-dir /path/to/DeepSeek-V4.1-Flash \
  --lags 1,2,4,6,8 --lin-lags 2,4,6,8 --hidden 512 --run-dir runs/dsv41_r_pp
```

By default `train_prefetch_router.py` writes `<prefix>_router_<variant>.npz` (fp32), `*_fp16.npz` (fp16), and the
engine-ready container `routers/<form>_k<lag>[_h<hidden>].safetensors` (via `export_routers.py`).

## Cache-sticky routing bias (`train_sticky_router.py`, `DMG2`)

`train/train_sticky_router.py` freezes 100% of backbone weights and optimizes a compact per-layer, per-expert cache
stickiness table `B_cache[L, E]` (`6–50 KB` `DMG2` sidecar) against differentiable live-LRU cache rollouts matching
`Core::route`. In `fast` mode the engine auto-loads `derived/sticky.dmg2.bin` when present (override with
`--sticky-gates FILE`, disable with `--no-sticky-gates` or `DMENG_STICKY_GATES=0`; refused in `exact` mode).

```bash
# Synthetic self-test across all 4 families
python train/train_sticky_router.py --tiny

# Sensitivity-weighted DMG2-SW training (supports qwen4_moe, inkling2_loop, qwen4_exp, deepseek_v41)
python train/train_sticky_router.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B \
  --sensitivity-weight --n-train 192 --n-test 32 --lambdas 0.15,0.30,0.45 \
  --out sticky_q4.dmg2.bin --report sticky_q4.json
```

Trained on disjoint `HuggingFaceFW/fineweb-edu` sequences (`used_fallback: false`), `DMG2-SW` achieved:

- **`Qwen/Qwen4-35B-A3B`** (`lam=0.30`): `0.074149` full-model KL, `+0.012973` ΔNLL, `86.76%` top-1, **`-55.75%`**
  simulated LRU miss@64; live Base M4 A/B in [mac_q4_dmg2_live_2026-12-24.json](../results/mac_q4_dmg2_live_2026-12-24.json)
  reached **`+24.73%` tok/s** and **`-34.56%` MB/tok** @ `6.6 GB` (`-33.25%` to `-48.92%` MB/tok across `2.0–6.6 GB`).
- **`thinkingmachines/Inkling-2-Mini`** (`lam=4.0`): `0.029047` full-model KL (`< W3_g64 0.03632`), `+0.019853` ΔNLL,
  `92.27%` top-1, **`-66.03%`** simulated LRU miss@32.
- **`Qwen/Qwen3.8-Flash-Next` (`180B`, `49.2 KB`)** (`lam=0.65`): `0.08806` full-model KL (`< W3_g64 0.28951`),
  `+0.03297` ΔNLL, `91.54%` top-1, **`-58.66%`** simulated LRU miss@64.

## DFlash block-diffusion drafter (`train_dflash.py`, `DMDF1`)

`train/train_dflash.py` trains a 5-tap parallel block-diffusion drafter sharing the target model's frozen embeddings
and `lm_head` across all four families and exports a `DMDF1` binary (`*.dmdf1.bin`) for `--dflash` in `dmeng` and
`dmserve`:

```bash
# Synthetic parity self-check across all 4 families (CPU, no download needed)
python train/train_dflash.py --tiny

# Full multi-domain training run (example for Qwen4-35B-A3B)
python train/train_dflash.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B \
  --taps 5 --layers 5 --with-union --data-pt mixed.pt \
  --out dflash_q4.dmdf1.bin --json-out dflash_q4.json
```

Key flags: `--family` (`qwen4_moe`, `inkling2_loop`, `qwen4_exp`, `deepseek_v41`), `--taps` (default `5`), `--layers`
(default `5`), `--with-union` (adds the `t=0` union expert-prefetch head), `--data-pt`, `--rollout-seqs` /
`--eval-rollout-seqs` (on-policy rollout mix), and `--steps`.

Multi-domain `DFlash v5` offline milestones:
- `Qwen/Qwen4-35B-A3B`: `final_tau=4.016/8` (`acc0=0.5234`, [dflash_q4_v5_2026-12-27.json](../results/dflash_q4_v5_2026-12-27.json); union-head `final_tau=4.012/8`, `acc0=0.5273`, [dflash_q4_v5_union_2026-12-27.json](../results/dflash_q4_v5_union_2026-12-27.json)).
- `thinkingmachines/Inkling-2-Mini`: `final_tau=3.129/8` (`acc0=0.5273`, [dflash_inkling_v5_2026-12-27.json](../results/dflash_inkling_v5_2026-12-27.json); union-head `final_tau=3.113/8`, `acc0=0.4805`, [dflash_inkling_v5_union_2026-12-28.json](../results/dflash_inkling_v5_union_2026-12-28.json)).
- `Qwen/Qwen3.8-Flash-Next` (`180B`): `final_tau=1.418/8` (`acc0=0.2852`, offline without rollouts, [dflash_180b_v5_2026-12-28.json](../results/dflash_180b_v5_2026-12-28.json)).

## From a trainer's export to the engine

| trainer output | step | published file | engine file |
|---|---|---|---|
| `RUN_DIR/export/<prefix>_router_<variant>_fp16.npz` | `export_routers.py container FAMILY MODEL_DIR FILE` (or automatic from `train_prefetch_router.py`) | `routers/<id>.safetensors` | `ms_derive router MODEL_DIR <id>` |
| `RUN_DIR/export/<prefix>_router_xtok_s<S>_fp16.npz` | `export_routers.py xtok FILE MODEL_DIR/routers/xtok_s<S>_h512.safetensors` | `routers/xtok_s<S>_h512.safetensors` | `python/derive/inkling2_loop_xtok.py --from ... --targets 0-5 --bits 8` |
| `sticky_*.dmg2.bin` | none (copy to `MODEL_DIR/derived/sticky.dmg2.bin`) | `derived/sticky.dmg2.bin` | auto-loaded in `fast` mode (`--sticky-gates` / `--no-sticky-gates`) |
| `dflash_*.dmdf1.bin` | none | `dflash_*.dmdf1.bin` | `dmeng --dflash FILE` (`--dflash-vocab N` shortlist) |

## A router for a new model

The other steps for a new model (converter, manifest, engine family, checks) are in [NEW-MODEL.md](NEW-MODEL.md).

1. Add the family's metadata (`layers`, `steps`, `experts`, `topk`, `hidden`, `rule`, `record_bytes`, `prefix`,
   `default_repo`) to `FAMILIES` and its model loader branch to `load_hf_model_and_tok` in `train/common_hf.py`.
2. Verify the MoE block hook (`layer.mlp` or `layer.ffn`) and gate arithmetic in `train/train_prefetch_router.py`.
3. Add the family's feature description to `FEATURES` and `INDEX` in `train/export_routers.py`.
4. Run `python train/train_prefetch_router.py --tiny --family <new_family>` and `python train/train_sticky_router.py --tiny --family <new_family>` to verify end-to-end training and export before scaling to full data.
