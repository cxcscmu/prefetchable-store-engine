# Training

The code that made the trained files of the weight repositories: the early routers of all three models, the calibrated
4-bit in-memory weights for small iPhones, the draft heads, and the evaluation of Qwen3.8-Flash-Next's stored weights.
The released weights stay frozen in every script. The scripts are the ones that produced the published files, with
their losses, hyperparameters, data mixes and export formats unchanged; only paths became flags, and a few switches
were added so that they also run on a CPU with the repository's tiny test models (listed under [Changes](#changes)).

To make a new model prefetchable, from the release to a measured speed, see [NEW-MODEL.md](NEW-MODEL.md); for the multi-GPU research roadmap across all four levers, see [BLUEPRINT.md](BLUEPRINT.md). This file covers the training step.

## Files

| file | what it makes |
|---|---|
| `router_inkling2_loop.py` | Inkling 2 Mini routers: `mlp_k1_h512` .. `mlp_k16_h512`, `linear_k2`, and the cross-token routers `xtok_s47_h512`, `xtok_s41_h512` |
| `router_qwen4_moe.py` | Qwen4-35B-A3B routers: `mlp_k1_h512` .. `mlp_k4_h512`, `mlp_k2_h1024`, `mlp_k4_h1024`, `linear_k1` .. `linear_k4` (experimental, off by default: `fullple_*`, `xtok_s*`) |
| `router_qwen4_exp.py` | Qwen3.8-Flash-Next routers (`mlp_k4`, published as `routers_k4.npz`); with `QUANT=1` the loss of the model as the store ships it (`results/flash_next/quantization_loss.json`) |
| `q4c_inkling2_loop.py` | Inkling 2 Mini's calibrated 4-bit in-memory weights (source of `derived/resident_q4...bin`) |
| `draft_head_inkling2_loop.py` | Inkling 2 Mini's light draft head (not in the weight repository) |
| `train_rescomp.py` | Compact resident residual compensator (`DMC1` `comp_*.bin`) |
| `train_dflash.py` | 5-tap parallel block-diffusion drafter (`DMDF1` `dflash_*.dmdf1.bin`) |
| `train_sticky_router.py` | Temporal cache-sticky MoE router gates (`DMG1` `*.dmg1.bin`, experts frozen) |
| `BLUEPRINT.md` | Multi-GPU training roadmap across all four frozen-backbone levers |
| `quantizers.py` | the store's and the engine's quantizers in PyTorch, and the store readers (used by `QUANT=1` and the 4-bit exporters) |
| `export_routers.py` | a trainer's export to the published router files: float16 copy, router container, cross-token container, Flash-Next npz |
| `_cli.py` | the command line shared by the scripts |

Every script prints its flags and every setting it reads with `--help`. The flags are the paths and names a run reads
and writes (`--model-dir`, `--run-dir`, `--data-dir`, `--out-dir`, `--work-dir`, ...); the settings (variants, lags,
token counts, learning rate, evaluation cells) are environment variables, read as the runs read them, with the defaults
written in the scripts; the commands below set what the published runs set. A flag sets the variable of the same
meaning, so `--run-dir D` and `RUN_DIR=D` are the same. `MODEL_DIR` below is a downloaded weight repository.

## What a router is trained on

A router for layer (or application) L reads `[rmsnorm(embedding of this token), the MoE-block input at L of the
previous token, the MoE-block input at L-k of this token]` and is trained to give the same distribution over experts as
the released router at L, with the model frozen: the loss is KL(released softmax || router softmax) per layer for the
two Qwen models, and KL(0.5 uniform over the released top 8 + 0.5 their renormalised weights || router softmax) per
application for Inkling 2 Mini, whose router is a sigmoid. In the 35B's and Inkling 2 Mini's trainers every (variant,
layer) router has its own AdamW and steps inside the model's forward, so many variants train in one pass over the data;
Flash-Next's trainer accumulates every router's gradient during the forward and takes one step per batch. A linear
router is the skip path alone; an MLP router adds a GELU layer of 512 (Flash-Next: 1024) whose output layer starts at
zero. The cross-token routers read
token t's MoE-block inputs at a late application S and at the target application a, and are trained on token t+1's
released routing at a.

## Data

The router trainers build their training and held-out data themselves, from public Hugging Face datasets, and cache the
tokenized windows (1024 tokens) in `RUN_DIR/data/<part>.pt`:

- `router_qwen4_moe.py` and `router_inkling2_loop.py`: five parts of equal size, 120M tokens in all.
  `wiki` Salesforce/wikitext wikitext-103-raw-v1 (train / test); `web` HuggingFaceFW/fineweb-edu sample-10BT (held out
  by a hash of the document id); `chat` HuggingFaceH4/ultrachat_200k (train_sft / test_sft) in the model's chat template;
  `code` common-pile/stackv2_edu_filtered (19 shards over 15 languages, held out by a hash of the repository); `agent`
  NousResearch/hermes-function-calling-v1, nebius/SWE-rebench-openhands-trajectories and SWE-bench/SWE-smith-trajectories
  in the model's chat template with native tool calls (held out by a hash of the task id). The streamed sources are read
  in their stream order, so the same configuration gives the same windows as long as the datasets are unchanged. (`router_qwen4_moe.py` tokenizes chats and agent transcripts with `tokenizer-compat/` and a mix of reasoning efforts `EFFORT_MIX`.)
- `router_qwen4_exp.py`: wikitext-103, FineWeb-Edu and UltraChat, a third each (`DATA=mixchat`), built at the start of
  every run.
- The 4-bit exporters and the draft heads read the data cache of the router run of their model (`--data-dir
  RUN_DIR/data`): calibration from the first 16 training windows per part, draft-head training from the last ones,
  evaluation from the held-out windows.

The data caches themselves are not published. `DATA_SYNTH=1` (the router trainers) uses random token windows instead,
for tests.

## Reproducing the published files

Requirements: PyTorch 2.9 with CUDA, `transformers datasets accelerate huggingface_hub safetensors
tokenizers numpy`. The Qwen models need a `transformers` build supporting `qwen4_moe` / `qwen4_exp` and
flash-linear-attention 0.6.0 for Gated DeltaNet layers. Inkling 2 Mini needs the PyTorch model of transformers pull
request 51050 at commit 6173a2f679ff4ed393afc499aefc569da7e68bc1 (`pip install
"transformers @ https://github.com/huggingface/transformers/archive/6173a2f679ff4ed393afc499aefc569da7e68bc1.tar.gz"`;
the runs used Python 3.12, torch 2.9.1+cu126, datasets 5.1.0, accelerate 1.15.0, huggingface_hub 2.4.0, safetensors
0.8.0, tokenizers 0.23.3, plus tiktoken and zstandard). The releases are downloaded by the scripts unless `--model-dir`
names a local copy: Inkling 2 Mini at revision ed40e7da625f594fc9c4990f5f66be24873c22d7. GPU memory and times below are those of the published runs.

### Inkling 2 Mini

| file | command |
|---|---|
| `routers/linear_k2` | `python train/router_inkling2_loop.py --run-dir runs/ink_r_main` |
| `routers/mlp_k{1,2,4,8,16}_h512` | `FULL_LAGS="1 2 4 8 16" LIN= SHARED= PP= NOLAST= TRANSPLANT= PREVTOK=0 GRID_VARS=none CKPT_OPT=1 python train/router_inkling2_loop.py --run ink_r_best --run-dir runs/ink_r_best --data-dir runs/ink_r_main/data` (one process, or replicas as below) |
| `routers/xtok_s47_h512`, `routers/xtok_s41_h512` | `XTOK_SOURCES="23 35 41 47" TRAIN_TOKENS=24e6 FULL_LAGS= LIN= SHARED= PP= NOLAST= TRANSPLANT= PREVTOK=0 GRID_VARS=none BASE_VARS= KLIST="8 12 16 24" CKPT_OPT=1 python train/router_inkling2_loop.py --run ink_x_main --run-dir runs/ink_x_main` |
| calibrated 4-bit weights | `python train/q4c_inkling2_loop.py --data-dir runs/ink_r_main/data --out-dir runs/q4c` |
| light draft head (not published) | `TRAIN_WINDOWS=6400 python train/draft_head_inkling2_loop.py --data-dir runs/ink_r_main/data --out-dir runs/ink_dh_main` |

- The first command is the default run (variants `full_k{1,2,4,8}_h512`, `lin_k{2,4}`, `shared_k4_h512`, `pp_k4_h512`,
  `nolast_k4_h512` and five without parameters; 120M tokens) on two 48 GB GPUs or one 80 GB GPU. `linear_k2` is its
  `lin_k2`.
- The MLP routers come from the second command, the same data, schedule and 8 x 1024 tokens per step, run on two 80 GB
  GPUs as two model replicas: each process takes half of every step's sequences and the router gradients are averaged
  over the processes before the one step, the same arithmetic as one process. On one 80 GB GPU set `INK_ACCUM=2` (the
  8 sequences as two micro-batches of 4, one step). To launch R replicas:

  ```bash
  export FULL_LAGS="1 2 4 8 16" LIN= SHARED= PP= NOLAST= TRANSPLANT= PREVTOK=0 GRID_VARS=none CKPT_OPT=1 \
         EVAL_BATCH=4 RECALL_BATCH=4
  ARGS=(--run ink_r_best --run-dir runs/ink_r_best --data-dir runs/ink_r_main/data --hf-cache hf)
  DL_ONLY=1 python train/router_inkling2_loop.py "${ARGS[@]}"        # the release, once, before the replicas
  for r in 0 1; do
    INK_DP_WORLD=2 INK_DP_RANK=$r MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 CUDA_VISIBLE_DEVICES=$r \
      python train/router_inkling2_loop.py "${ARGS[@]}" --work-dir work/r$r &
  done; wait
  ```

  With 48 GB GPUs give each replica a pair of GPUs (`CUDA_VISIBLE_DEVICES=0,1` and `2,3`) and leave out the two batch
  settings. Rank 0 evaluates and exports.
- The cross-token routers ran in one process on one 80 GB GPU (under 10 hours), on the data of a 24M-token configuration
  (`TRAIN_TOKENS=24e6` builds the same windows). The published ones are the sources 47 and 41 of that run.
- The 4-bit export ran on two 48 GB GPUs (under 2 hours); the draft head on three 48 GB GPUs (6,400 training windows,
  800 steps, under 2 hours).

### Qwen4-35B-A3B

`python train/router_qwen4_moe.py --run-dir runs/q4m_r_main` trains the ten routers of the recipe in one pass (lags 1-4
at hidden 512 and linear, lags 2 and 4 at hidden 1024; 120M tokens, 8 x 1024 tokens per step, LR 1e-3 with 200 warmup
steps and a cosine to 0.1), writes float16 snapshots with held-out metrics at 15M, 30M and 60M tokens, then exports and
evaluates. The router input is the MoE block's input, the first output of each layer's `mlp_hyper_connection` (the
tensor the released router reads and the engine family passes to `moe_step`). The model goes over the visible GPUs with
at most `MAX_GPU_GB` each; the 41 GB n-gram table stays in host memory. `export_routers.py fp16` and `container
qwen4_moe` make the router containers. A CPU check on a tiny model:

```bash
python tests/qwen4_moe/make_tiny_hf.py RELEASE_FILES /tmp/q4tiny  # config + tokenizer files of the release
DATA_SYNTH=1 SEQ=64 BATCH=4 TRAIN_TOKENS=12800 N_HELD=8 RECALL_WINDOWS=4 GRID_WINDOWS=4 EVAL_BATCH=4 EVAL_EVERY=20 \
  CKPT_EVERY=20 KNOWN_CHECK=0 HIDDEN=32 EXTRA="full:2:64" GRID_VARS=none \
  python train/router_qwen4_moe.py --model-dir /tmp/q4tiny --run-dir /tmp/q4tiny_run
```

### Qwen3.8-Flash-Next

| file | command |
|---|---|
| `routers_k4.npz` | `LAGS=4 ARCHS=mlp HIDDEN=1024 DATA=mixchat TRAIN_WINDOWS=20000 BATCH=8 CKPT_EVERY=100 GRID="10,3,c24 10,1 10,3" OFFLOAD=1 GPU0_RESERVE_GB=16 LAST_RESERVE_GB=24 INDEXER_BYPASS=1 NEED_GB=420 python train/router_qwen4_exp.py --out runs/flash/flash_router3.json`, then `python train/export_routers.py flash-npz runs/flash/flash_router3_mlp_k4.pt routers_k4.npz` |
| `results/flash_next/quantization_loss.json` | `QUANT=1 LAGS=4 ARCHS=mlp HIDDEN=1024 DATA=mixchat TRAIN_WINDOWS=20000 BATCH=8 GRID="10,3,c24" OFFLOAD=1 GPU0_RESERVE_GB=16 LAST_RESERVE_GB=24 INDEXER_BYPASS=1 NEED_GB=40 ROUTER_NAME=flash_router3 python train/router_qwen4_exp.py --out runs/flash/flash_g4.json --ckpt-dir runs/flash --store-dir MODEL_DIR` |

- The router run used one 48 GB GPU and about 400 GB of host memory: with `OFFLOAD=1` the decoder layers that do not fit
  on the GPU stay in page-locked host memory and are copied to the GPU, one layer ahead, for each forward, and the 102 GB
  n-gram table stays in host memory. 20.5M tokens (2,500 steps of 8 x 1024); `results/flash_next/router_eval.json` is
  this run's results file, with the speed in its curve. Without `OFFLOAD=1` the model is laid out over all visible GPUs
  instead (about 250 GB of GPU memory besides the routers).
- The `QUANT=1` run reads the trained routers from `--ckpt-dir` and the store (`store/`, `ngram/` with their `meta.json`)
  from `--store-dir`, a download of the weight repository, and replaces the weights stage by stage: bf16, then the 4-bit
  expert records (the arithmetic of `python/convert/qwen4_exp/convert.py`), the 8-bit n-gram rows, the 8-bit in-memory
  weights, and last the routers at the cell 10:3:c24. It checks the codes, scales and biases it computes against the
  store's bytes. One 48 GB GPU, about 1.3 hours. The 4-bit expert records themselves are made by the converter in
  `python/convert/qwen4_exp/`, not trained.

### DFlash block-diffusion drafter (`train_dflash.py`)

`train/train_dflash.py` trains a 5-tap parallel block-diffusion drafter across all four model families and exports a
`DMDF1` binary (`*.dmdf1.bin`) for `--dflash` in `dmeng` and `dmserve`:

```bash
# Synthetic parity self-check across all 4 families (CPU, no download needed)
python train/train_dflash.py --tiny

# Full training run (example for Qwen4-35B-A3B)
python train/train_dflash.py --family qwen4_moe --model Qwen/Qwen4-35B-A3B \
  --taps 5 --layers 5 --with-union --data-pt mixed.pt \
  --out dflash_q4.dmdf1.bin --json-out dflash_q4.json
```

Key flags: `--family` (`qwen4_moe`, `inkling2_loop`, `qwen4_exp`, `deepseek_v41`), `--taps` (default `5`), `--layers`
(default `5`), `--with-union` (adds the `t=0` union expert-prefetch loss), `--data-pt` (optional mixed token tensor
combined with WikiText), `--rollout-seqs` / `--eval-rollout-seqs` (on-policy rollout mix), and `--steps`.

### Resident residual compensator (`train_rescomp.py`)

`train/train_rescomp.py` trains one narrow SwiGLU per layer (`DMC1`) that adds back what `fast` mode leaves out. It runs
the released model with a simulation of the engine's routing (sticky, `dynk`, drop, against an LRU of `--slots` experts
per layer), records `MoE_full(x) - MoE_deployed(x)` at every MoE input, and regresses it:

```bash
# CPU self-test of the whole pipeline, all 4 families (no download needed)
python train/train_rescomp.py --tiny

python train/train_rescomp.py --family qwen4_moe --model MODEL_DIR --rank 128 --out comp_q4_i128.bin --json-out comp_q4_i128.json
```

`MODEL_DIR` is the released model (or its Hugging Face id), not a store. The engine loads the file from
`DMENG_COMP_PATH` (or `DMENG_RESCOMP_PATH`) in `fast` mode only.

| flag | meaning |
|---|---|
| `--family`, `--model` (`--model-dir`) | `qwen4_moe`, `inkling2_loop`, `qwen4_exp` (transformers classes) or `deepseek_v41` (the release's `inference/model.py`, CUDA only) |
| `--rank` / `--inter` | the same setting: intermediate size of the compensator (default 160) |
| `--beta`, `--dynk`, `--w`, `--mass` | the simulated `fast` mode; default: the family's published preset, with `depth=1:unbiasw=1` |
| `--slots` | experts in memory per layer (default 24): set it to what the target's cache budget holds |
| `--steps`, `--lr`, `--reg`, `--batch-tokens` | per layer: AdamW steps (2000), peak LR (1e-3, warmup + cosine), L2 weight decay (1e-2), tokens per step (4096) |
| `--seq-len`, `--n-seqs`, `--eval-seqs`, `--batch-size` | window length (512), training windows (256), windows in each of validation and test (32), windows per forward (4) |
| `--out`, `--json-out` | the `DMC1` file and the metrics |

- Data: 70% WikiText-103, 30% Python standard-library source, in disjoint train, validation and test splits.
- A compensator that fits the residual can still make the closed loop worse
  (`results/q180b_rc_2026-12-21.json`, `results/inkling_paper2_2026-12-14.json`). `--out` is therefore written only if
  KL(released || `fast`) falls on validation and on test, measured with the fp16 weights the engine holds. `--json-out`
  is written either way (`improved_kl`, `exported`, `reason`, and KL, top-1 and NLL before and after); without an export
  the exit status is 3, and a file already at `--out` is left as it was.
- The simulation has no early router: a missing pick under `--w` is left out even where the engine would have prefetched
  it, so the residual tends to overstate what a run with prefetching leaves out.
- The residuals are held in host memory: `4 x hidden x seq-len x (n-seqs + eval-seqs)` bytes per layer (times the passes
  of a looped layer), printed before they are collected.

## Multi-GPU Training Blueprint (4 Pillars)

See [BLUEPRINT.md](BLUEPRINT.md) for the full multi-GPU training roadmap across all four flagship models (`2–8× 48–80 GB` GPUs), keeping the 4-bit/FP8 expert backbone frozen:

1. **On-policy multi-domain `DFlash` / EAGLE-3 + shortlist draft head (`train_dflash.py`):**
   - Replace single-domain rollouts (`v4.2`: `22.7%` `acc@0`, `6.7 ms` full-vocab head scan) with 100k+ diverse
     chat, code, math, and agent-tool on-policy sequences + a `top-16k/32k` shortlist draft head (`--dflash-vocab`,
     `6.14×` faster Metal `AFF8` `head_argmax_n` at `VO=32768`). Multi-domain `DFlash v5` achieved `final_tau=4.016/8`
     (`acc0=0.5234`, `acc1=0.4961`, `acc2=0.4609`) on `Qwen/Qwen4-35B-A3B`
     ([dflash_q4_v5_2026-12-27.json](../results/dflash_q4_v5_2026-12-27.json); union-head variant `final_tau=4.012/8`,
     `acc0=0.5273`, [dflash_q4_v5_union_2026-12-27.json](../results/dflash_q4_v5_union_2026-12-27.json)) and `final_tau=3.129/8` (`acc0=0.5273`,
     `acc1=0.4062`, `acc2=0.3711`) on `thinkingmachines/Inkling-2-Mini`
     ([dflash_inkling_v5_2026-12-27.json](../results/dflash_inkling_v5_2026-12-27.json); union-head variant `final_tau=3.113/8`,
     `acc0=0.4805`, [dflash_inkling_v5_union_2026-12-28.json](../results/dflash_inkling_v5_union_2026-12-28.json)), and `final_tau=1.418/8` (`acc0=0.2852`, `acc1=0.1523`, `acc2=0.1211`, `1,024` offline sequences, `0` rollouts) on `Qwen/Qwen3.8-Flash-Next` ([dflash_180b_v5_2026-12-28.json](../results/dflash_180b_v5_2026-12-28.json)).
     Unlocks `55–65 tok/s` Qwen4 M4, `15–38 tok/s` 180B, and `35–45+ tok/s` DeepSeek 510B (128 GB).
2. **Cache-sticky router gates (`train_sticky_router.py`, `DMG1` / `DMG2` / `DMG2-SW`):**
   - Freeze 99.98%+ of weights (all experts, attention, embeddings) and train either `DMG1` gate weights (`W_gate`)
     or `DMG2` / `DMG2-SW` per-layer per-expert cache stickiness (`B_cache[L, E]`, `6–20 KB` sidecar, loaded via
     `--sticky-gates` / `DMENG_STICKY_GATES` in `fast` mode across all 4 families, paired with `DMENG_STICKY_PF=1`
     prefetch alignment). Trained on disjoint `HuggingFaceFW/fineweb-edu` sequences (`used_fallback: false`):
     - **`Qwen/Qwen4-35B-A3B` (`DMG2-SW`, `lam=0.30`):** `0.074149` full-model KL, `+0.012973` ΔNLL, `86.76%` top-1,
       **`-55.75%`** simulated LRU miss@64 ([q4_dmg2_babel_2026-12-24.json](../results/q4_dmg2_babel_2026-12-24.json));
       live Base M4 A/B in [mac_q4_dmg2_live_2026-12-24.json](../results/mac_q4_dmg2_live_2026-12-24.json) (`+24.73%`
       tok/s and `-34.56%` MB/tok @ `6.6 GB`; `-33.25%` to `-48.92%` MB/tok across `2.0–6.6 GB`).
     - **`thinkingmachines/Inkling-2-Mini` (`DMG2-SW`, `lam=4.0`):** `0.029047` full-model KL (`< W3_g64 0.03632`),
       `+0.019853` ΔNLL, `92.27%` top-1, **`-66.03%`** simulated LRU miss@32 ([inkling_dmg2_babel_2026-12-24.json](../results/inkling_dmg2_babel_2026-12-24.json)).
     - **`Qwen/Qwen3.8-Flash-Next` (`180B`, `DMG2-SW`, `lam=0.65`, `49.2 KB`):** `0.08806` full-model KL
       (`< W3_g64 0.28951`), `+0.03297` ΔNLL, `91.54%` top-1, **`-58.66%`** simulated LRU miss@64
       ([q180b_dmg2_babel_2026-12-28.json](../results/q180b_dmg2_babel_2026-12-28.json)).
       `train_sticky_router.py` supports all 4 families (`qwen4_moe`, `inkling2_loop`, `qwen4_exp`, `deepseek_v41` with `sqrt(softplus(x))`).
     - **`DMG1` baselines:** Qwen4 `0.075927` KL / `-6.67%` miss@64 ([q4_sticky_router_babel_2026-12-24.json](../results/q4_sticky_router_babel_2026-12-24.json); live Base M4 [mac_q4_sticky_live_2026-12-24.json](../results/mac_q4_sticky_live_2026-12-24.json)); Inkling `0.028505` KL / `-19.89%` miss@32 ([inkling_sticky_router_babel_2026-12-24.json](../results/inkling_sticky_router_babel_2026-12-24.json)).
     ```bash
     python train/train_sticky_router.py --tiny
     python train/train_sticky_router.py --tiny --mode dmg2
     ```
3. **Learned 2-bit progressive coarse codebook + closed-loop KL `ResComp` (`train_rescomp.py`):**
   - Replace naive bit truncation (`MXFP4_MSB2`) with learned 2-bit coarse centroids + closed-loop KL distillation of
     `DMC1` compensators against the deployed `RoutingPolicy` and hazard cache (on `thinkingmachines/Inkling-2-Mini`,
     `rank=128`, `shrink=0.5`, [rescomp_inkling_r128_2026-12-27.json](../results/rescomp_inkling_r128_2026-12-27.json)
     improved held-out `fast` KL `0.106924 → 0.094055`, `top-1 0.8681 → 0.8743`; on `Qwen/Qwen4-35B-A3B`, `rank=128`,
     `shrink=1.0`, [rescomp_q4_r128_2026-12-28.json](../results/rescomp_q4_r128_2026-12-28.json) improved held-out
     `fast` KL `0.360072 → 0.321775`, `ΔNLL +0.1466 → +0.0672`; on `Qwen/Qwen3.8-Flash-Next` (`180B`, `rank=128`,
     `shrink=1.0`, `188.7 MB`, [rescomp_180b_r128_2026-12-28.json](../results/rescomp_180b_r128_2026-12-28.json)) improved
     held-out `fast` KL `0.263358 → 0.247207`, `top-1 0.8142 → 0.8259`).
4. **Multi-domain high-recall early prefetch & cross-token routers (`router_*.py`):**
   - Scale `linear_k2`, `mlp_k2_h512`, and `xtok_s47` across diverse agent/code/chat corpora to eliminate urgent
     blocking SSD reads on mobile flash (`phone-small`).

## From a trainer's export to the engine

| trainer output | step | published file | engine file |
|---|---|---|---|
| `RUN_DIR/export/ink_router_<variant>.npz` (in-token) | `export_routers.py fp16`, then `export_routers.py container inkling2_loop MODEL_DIR FILE_fp16.npz` | `routers/<id>.safetensors` | `ms_derive router MODEL_DIR <id>`; reference `python/derive/inkling2_loop_routers.py` |
| `RUN_DIR/export/ink_router_xtok_s<S>.npz` | `export_routers.py fp16`, then `export_routers.py xtok FILE_fp16.npz MODEL_DIR/routers/xtok_s<S>_h512.safetensors` | `routers/xtok_s<S>_h512.safetensors` | `python/derive/inkling2_loop_xtok.py --from ... --targets 0-5 --bits 8` |
| `RUN_DIR/export/q4m_router_<variant>_fp16.npz` | `export_routers.py container qwen4_moe MODEL_DIR FILE` | `routers/<id>.safetensors` | `ms_derive router MODEL_DIR <id>` |
| `<ckpt dir>/flash_router3_mlp_k4.pt` | `export_routers.py flash-npz` | `routers_k4.npz` | `ms_derive router MODEL_DIR mlp_k4` |
| `ink_resident_q4c_g64.safetensors` | none | none | `ms_derive resident MODEL_DIR --bits 4 --from-calibrated FILE --out derived/resident_q4...bin` |
| `heads_lr_h2048.safetensors` | none | `draft/heads_lr_h2048.safetensors` | `dmeng --draft-light FILE` (converted to 8 bits on load) |

`container` takes a file or a folder (every `*_fp16.npz` with the `full` feature set in it) and names the router
`<form>_k<lag>[_h<hidden>]`; `--suffix NAME` gives a second set of the same shape another id, `--run` records the run.
A new router file goes into the manifest's `routers` list (`python/convert/<family>/moved-store.json`) with its id and
path; `dmeng --routers FILE` also takes an engine file directly.

## A router for a new model

The other steps for a new model (converter, manifest, engine family, checks) are in [NEW-MODEL.md](NEW-MODEL.md).

1. Start from the trainer of the closest family: `router_qwen4_moe.py` for a model with a softmax top-k router and
   one MoE block per layer, `router_inkling2_loop.py` for a sigmoid router or layers that run more than once.
2. Load the new model's class and config where the script loads the target Hugging Face model class, and replace its MoE block's
   forward in `make_fwd` with the same computation (router, top-k, renormalisation, experts, shared expert). The probe
   that runs after loading checks that the replaced forward gives the released logits and that the block's input is the
   tensor the released router reads; keep `KNOWN_CHECK` on for a real model.
3. Set `RECORD_BYTES` to the size of one expert record of the store (it only scales the MB-per-token figures of the
   evaluation).
4. Keep the recipe: lags 1-4, `full` features, hidden 512, 120M tokens of the five data parts in the model's chat
   template, 8 x 1024 tokens per step, LR 1e-3 with warmup and cosine. A smoke run first: `SMOKE=1` (200 steps, small
   evaluations); `PROBE_ONLY=1` stops after the probe.
5. Export with `export_routers.py` (add the family's feature description to `FEATURES` and `INDEX`), and convert with
   `ms_derive`; the engine needs a family description in `src/models/` for the new architecture.

To check a trainer without a GPU, the tiny models of `tests/` work:

```bash
python tests/qwen4_moe/make_tiny.py /tmp/tiny
DATA_SYNTH=1 SEQ=64 BATCH=4 TRAIN_TOKENS=10240 N_HELD=4 RECALL_WINDOWS=4 GRID_WINDOWS=4 EVAL_BATCH=4 EVAL_EVERY=20 \
  CKPT_EVERY=20 KNOWN_CHECK=0 NEED_GB=1 GRID_VARS=none FEATS=full LAGS="1 2" HIDDEN=512 EXTRA=" " LIN="1 2" \
  python train/router_qwen4_moe.py --model-dir /tmp/tiny/release --run-dir /tmp/tiny_run
```

## Changes

Compared with the scripts as they ran:

- Paths, run names and scratch folders are flags with local defaults (`runs/...`, the system temp folder); nothing is
  written outside the given folders and the Hugging Face cache, and nothing is uploaded unless `router_qwen4_exp.py
  --hub-repo` is given.
- Removed, because they produced none of the published files: the router trainers' post-training studies (engine-policy
  and design-cell simulations, routing traces for the eviction study, the tool-call recall set). The experimental
  training variants that share code with the published ones are kept and are off by default; the tool-call-weighted
  variants (`TWVARS`, `TOOL_EXTRA`) need a module that is not included and stop with a message.
- Added for a CPU and the tiny models, each leaving the GPU path as it was: `DATA_SYNTH=1` in `router_qwen4_exp.py` (and
  synthetic ids below the vocabulary size in `router_qwen4_moe.py`), `N_HELD` in `router_qwen4_exp.py`, a CPU device map
  and `KNOWN_CHECK` in the 4-bit exporters and draft heads, the host-memory reading skipped where `/proc` does not exist,
  `ROUTER_NAME` in `router_qwen4_exp.py` (which run's routers a `QUANT=1` run reads from `--ckpt-dir`).
- `export_routers.py` collects the conversion steps that were separate scripts: the float16 copy, the two container
  writers and the `.pt` to npz step.
