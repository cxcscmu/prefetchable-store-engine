# Tests

## Running the gates

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j     # every check uses build/ by default
tests/prefill_check.sh MODEL_DIR                     # batched prefill == single steps (logits, state, KV, greedy ids)
build/dmeng --model MODEL_DIR --prompt-file bench/prompts/qwen3_5_moe/pitt.ids --n 64 --verify-check 32   # verify passes == single steps (exit 3 if not)
build/dm_gate --model MODEL_DIR --prompt-ids bench/prompts/qwen3_5_moe/pitt.ids --n 400 --out capi.ids   # then compare with dmeng --out-ids
build/manifest_dump MODEL_DIR --check --sha          # a downloaded folder against its moved-store.json (--profile mac: a one-profile download)
TORCH_PY=PY_TORCH MLX_PY=PY_MLX tests/tiny_all.sh   # tiny models of all three families, the same checks on each (below)
```

The prompt files are the 35B's (`bench/prompts/<family>/` has `qwen3_5_moe` and `inkling2_loop`; for Qwen3.8-Flash-Next give
any token-id file, such as `bench/flash_audit/results/code.ids`; it has no verify pass, so `--verify-check` is refused).
The scripts print a verdict line and exit 0 only when they pass; `dmeng --verify-check` reports in its JSON line and
exits 3 on a difference; `dm_gate` writes ids for a comparison. The binaries come from `build/` (configure and build
the repo first); `DMENG_BIN` / `DMSERVE_BIN` point a check at another build. A real model folder is a weight
repository downloaded from the Hub (the README's quick start).

## One command for the tiny models: `tests/tiny_all.sh [OUT]`

Builds a tiny random model of each family with its generator here (`tests/<family>/make_tiny.py`: a synthetic release
in the real release's layout, run through the repo's converter, a random router set as the weight repo publishes it, and
the manifest written by `tests/tiny_manifest.py` from the family's published manifest in `python/convert/<family>/`, so
the tiny folder resolves its defaults as the real one does), derives the engine-ready files with `ms_derive`, lists them
with their sha256 in the manifest, and runs `tests/family_check.py` on each: the same checks for every family, read from
the engine itself (its JSON's `"capabilities"`) and the manifest, never from the family's name. It ends with a family x
check matrix; a check a family cannot run is "not supported for this family", and the engine's refusal is checked.
A variant is a family's tiny model built with other converter settings and run on the checks the setting can change:
`qwen3_5_moe_aff8` is the tiny 35B with 8-bit affine expert records (`EXPERT_BITS=8` in `python/convert/qwen3_5_moe/convert.py`,
format `aff8_g64`), on reference, invariance, prefill, checkpoint, server, drafting, caps, background and counters;
`qwen3_5_moe_fp8` is the tiny 35B released in Qwen's FP8 form (`FP8=1` in `make_tiny.py`: per-expert E4M3 tensors and
bf16 block scales, quantised per 128 x 128 block with scale = amax / 448) and converted to `fp8_b128` records, on the same
checks and config; its reference check adds the engine's dequantised expert weights against numpy's dequantisation of the
release's tensors, bit for bit, and the light copies' mix rule (`approx:mix`, check D). `tiny_all.sh` also runs `fp8b_check` (the FP8 block kernels against their definition).
`qwen4_moe_aff8` is the 8-bit variant of the tiny Qwen4-35B-A3B. `qwen4_moe_fp8` is the tiny Qwen4-35B-A3B converted from
its release in the official FP8 form (`EXPERT_FORMAT=fp8` in `tests/qwen4_moe/make_tiny.py`: per-expert E4M3 tensors with
fp32 block scales, the MTP layer's experts likewise, the n-gram table in E4M3 with one bf16 scale), `fp8_b128` records and
FP8 n-gram rows as released, with the light copies; on the same checks and config, its reference check adding the
engine's dequantised expert weights and n-gram rows against the release's tensors bit for bit (check G) and the mix
rule (check H). `qwen4_moe_ng4` is the tiny Qwen4-35B-A3B with the n-gram table in 4-bit affine rows (`NGRAM4=1`: `ngram4/`, precision `aff4_row_ngram`) and a calibrated-experts fixture (`C3_FIXTURE=1`: `store_c3/`, store/'s codes with 3% moved by one, quantizer `c3`), both the folder's own files (`TINY_VARIANTS_MAIN=1`); on the same checks, its reference check adding check I: the engine's rows against numpy's dequantisation of `ngram4/` and numpy's quantisation of the release, bit for bit, a profile selecting both variants on a copy whose own files are store/ and ngram/, and `check.py`'s structural mode on `store_c3/`; `fp8b_check` adds the 4-bit row kernel against an exact reference (self-test d, and `--ngram4` dumps a part's rows). `qwen4_moe` (Qwen4-35B-A3B) runs on the `qwen4_exp`
family's code with its own tiny model, manifest and chat format.
`TORCH_PY` is a python with torch, transformers, safetensors, numpy and tokenizers (the 35B's, Qwen3.8-Flash-Next's and
Qwen4-35B-A3B's generators and references), `MLX_PY` one with mlx and mlx-lm with the Inkling 2 model (mlx-lm PR 2086).

| check | what it compares |
|---|---|
| reference | exact decode against an independent reference: `tests/<family>/tiny_check.py` (transformers' model for the 35B and Qwen3.8-Flash-Next, the PR's MLX model for Inkling 2 Mini, each given exactly the engine's weights): the fp32 reference path within 1e-4 of max \|logit\| where the family has one, the speed path's agreement (the 35B, which has no fp32 path: its I16 logits within 5% of max \|logit\| and 95% of the argmax equal, a bound a misread weight cannot meet) |
| invariance | `exact` mode: logits (300 positions) and greedy ids bit-identical with every expert held / few slots, 1 / 4 / 5 threads, router names, run-ahead, oracle replays; names + run-ahead with the names' reads held in flight (`DMENG_TEST_SPEC_READ_US`: a miss whose free slots are all still being read waits for one); the same with spare memory on (`--spare-mem 1`, probation budgets small and whole, an arm promoting every reuse), each run checked to have served reuses from the file cache |
| prefill | batched prefill == single steps (dmserve --check: logits, fixed state, KV, greedy continuation; CPU, sub-chunks, GPU share, few slots) and dmeng's ids batched == token by token |
| checkpoint | dmserve --check-ckpt (long / identical / diverging requests, each equal to a cold computation) and dmeng --state-check |
| server | the server worker's greedy and sampled ids equal dmeng's |
| drafting | --verify-check (verify passes with rollbacks == single steps), --draft fixed / lookup == plain decoding (greedy, sampled), the server worker the same; the C API's `dm_step_n` == `dm_step` + `dm_sample` with drafts off and on (greedy, sampled, penalties), tokens per step above 1 with fragments and on a regenerated reply, the draft counters reported, the iOS slab's reserve; a family without a verify pass: dmeng, dmserve and the C API must refuse `--draft`, `--drafts 1`, `--verify-check`, also a declared default |
| head | the C API's screened output head: `dm_step`'s logits bit for bit with the head split and without; `dm_step_n`'s ids with it on, off (`run:fast-head=0`, `DMENG_CAPI_FAST_HEAD=0`) and through `dm_step` + `dm_sample` for greedy, top-k 1 / 20 / 40 / 64 with top-p and min-p over several seeds, and the shapes that must take the full head (top-k 0, top-k 65, penalties, logits wanted), each run's head checked in `policy.head_calls`; with fixed and lookup drafts where the family has a verify pass; a regenerated reply after screened steps |
| presets | the precedence (explicit > profile > manifest > built-in) for every declared profile in dmeng, the C API and dmserve, read back from each one's `"resolved"` JSON, and the three printing the same settings; the in-memory weights a profile names (`phone-small`'s 4-bit file) and a mode names (with `resident.mixed_rule`, Qwen4-35B-A3B: the mixed file `resident_q4m` made from `resident.safetensors` and from the 8-bit and 4-bit files byte-identical, opened by `mac` in `fast` only and reported with `resident_keep_8bit`, the 8-bit file without it, `--resident` and `resident_bits 8` winning) |
| spare | spare memory resolved per mode in dmeng, the C API and dmserve (the phone profile's rule: on from 11 GB of physical memory in `exact` mode, off in `fast`, by `DMENG_TEST_PHYS_MEM` 12 / 8 GB; the switch `--spare-mem` / `run:spare-mem` forcing it in either mode; no spare keys on mac and phone-small), and a mode change through the C API in one process (`dm_gate --arms rule/mode=exact,rule/mode=fast,...`: each `dm_open` resolves it for its mode, `dm_close` leaves none of its records in the file cache, the exact ids unchanged) |
| files | every engine-ready file in the cache folder is listed in the manifest with its sha256, the manifest declares its 8-bit rule (`resident.q8_rule`), and a copy of the in-memory file with one byte changed is refused at load |
| config | `config.json` against the family's table of fields (`src/format/config_check.cpp`, printed by `manifest_dump --config-rules FAMILY`): every fixed field (one the family's code implements a single value of) set to another value, present or added, is refused at open with an error naming the field, its value and the family's; unknown fields open with a warning naming them and the same ids; the tiny config opens without a warning |
| caps | per-layer caps of 2K + 4 slots, the routers naming K per step: `--layer-caps uniform:fit` refuses no name the layer can hold (the fixed reserve refuses most), ids identical with caps, fit caps and one pool |
| background | background reads (`--bg-ranks`) at 2K + 4 slots per layer without caps, with caps and with fit caps: exact ids identical to no background reads; the reads issued and used per token reported (a capped layer gives a background read a slot from its own records, under the same reserve as a name) |
| lock | `--mem mlock --cache-start-gb` under `ulimit -l` below the start: the lock the OS refuses stops the budget there, `"cache_lock"` reports the bytes locked (= the budget) and the refusals, ids identical to an unlimited run |
| cache | the automatic cache rule under one machine state (`DMENG_TEST_MEMSNAP`) in dmeng, dmserve and the C API: the start rule the manifest declares (`profiles.mac.cache_start`, else the built-in headroom rule), the printed ceiling and start recomputed from the printed inputs |
| counters | the stages sum to the token's time within 1%, compute = time - wait - run-ahead, and the server's MB per token equals dmeng's |

`tests/resolve_compare.py TINY_MODEL PUBLISHED_MANIFEST OUT --a BUILD_A --b BUILD_B`: two builds (e.g. before and after a
change) resolve a family's published manifest, the same manifest without `profiles`, and a folder without a manifest to
the same settings in dmeng, the C API (also as on an iPhone: `DMENG_TEST_AVAIL_OPEN`) and dmserve, for every profile and
mode; one line per difference.

`tests/fingerprint.py MODEL OUT.json [--against OLD.json]`: sha256 of the logits and ids of eleven fixed runs (every
setting explicit), to prove a change moves no bit (two builds, or before and after a refactor).

## Checks

| check | what it compares | needs |
|---|---|---|
| `qwen3_5_moe/tiny_check.py` | dmeng on the tiny random Qwen3.6-35B-A3B against transformers' Qwen3_5MoeForCausalLM (float32, the engine's 8-bit codes, the store's 4-bit, 8-bit or FP8 experts): the fp32 reference path within 1e-4 of max \|logit\| where it exists; the speed path's agreement, I16 within 5% of max \|logit\| with 95% of the argmax equal; FP8 records: the engine's dequantised weights (`fp8b_check --dump`) equal to numpy's dequantisation of the release, bit for bit; light copies (`store_lite/`): `approx:mix` with every pick read in full bit-identical to exact, its counters (full + light + left out = K per step) and its teacher-forced agreement and loss against exact (information) | `TINY` (make_tiny.py's OUT), numpy, torch, transformers |
| `kernels/fp8b_check.cpp` (built as `fp8b_check`; `tiny_all.sh` runs it) | the FP8 block kernels on random matrices (every E4M3 code but NaN, bf16 and fp32 scales): the dequantised weights through `mv_fp8b` / `mv()` equal e4m3 x scale (fp32) bit for bit, `mv_fp8b_multi` / `mv_multi` equal `mv_fp8b` bit for bit, `mv_fp8b` against the scalar `kref_fp8b` | nothing |
| `qwen4_exp/tiny_check.py` | dmeng on the tiny random Qwen3.8-Flash-Next against transformers' Qwen4ExpForCausalLM (float32, the engine's 8-bit codes, the store's experts and n-gram rows): the reference path within 1e-4 of max \|logit\|; `exact` mode bit-identical across budgets, threads, routers (lag 4, from the npz), run-ahead and oracle replays; `fast` mode; batched prefill == single steps (CPU and GPU share); the prefix cache's checkpoints and a restored state (its verify pass and drafting: family_check.py's drafting check); with 4-bit n-gram rows or a variant experts folder, check I (rows bit for bit, profile selection, check.py's structural mode); with a declared `resident.mixed_rule` (Qwen4-35B-A3B), check J (the mixed in-memory file made two ways byte-identical, its tensors from the 8-bit and 4-bit files, and dmeng with it against the reference given its precisions within 1e-4 of max \|logit\|) | `TINY` (make_tiny.py's OUT), numpy, torch, transformers |
| `qwen4_moe/tiny_check.py` | the same check on the tiny random Qwen4-35B-A3B (`qwen4_moe/make_tiny.py`: the release's head layout at hidden 256, 64 experts top 8, the real n-gram heads and divisor, routers linear_k2 and mlp_k2_h512; `EXPERT_BITS=8` for 8-bit records): the reference is transformers' Qwen4MoeForCausalLM where installed (5.26 and later), else Qwen4ExpForCausalLM on the same config (the Qwen4Moe classes are the Qwen4Exp ones unchanged) | `TINY`, numpy, torch, transformers |
| `qwen4_moe/chat_check.py FOLDER` | Qwen4-35B-A3B's chat format (python/serve/qwen4_moe, on the release's tokenizer-compat/ files) against transformers' apply_chat_template on the same files: token ids for every reasoning effort, tool calls and results, parsing a generated turn (not against the release's tiktoken encoder) | the release's tokenizer-compat/ files, transformers |
| `qwen4_exp/server_check.py` | the OpenAI-compatible server on the tiny Qwen3.8-Flash-Next: /v1/models, a completion with tools, the same streamed, a follow-up from the prefix cache | `TINY`, tokenizers, jinja2 |
| `qwen4_exp/chat_check.py FOLDER` | Qwen3.8-Flash-Next's chat format (python/serve/qwen4_exp) against transformers' apply_chat_template on the release's text files: token ids of conversations with tools, tool results and every reasoning effort; parsing a generated turn | the release's tokenizer and template files, transformers |
| `inkling2_loop/tiny_check.py` | dmeng on the tiny random Inkling 2 Mini against the MLX model of the release (the fp32 path within 1e-4 with the bf16 and the engine's 8-bit in-memory weights), exact across budgets and oracle replays | `TINY`, numpy, mlx, mlx-lm (PR 2086) |
| `deepseek_v41/tiny_check.py` | dmeng on the tiny random DeepSeek-V4.1-Flash (`deepseek_v41/make_tiny.py`: a synthetic release with bf16 / FP8-block / MXFP4 / FP8-Engram tensors through `python/convert/deepseek_v41/convert.py`; hidden 128, 4 layers, 16 experts top 4, mHC, CSA2, Engram at layers 1 and 3; `RESIDENT_BITS=8` for the 8-bit resident) against an independent float64 PyTorch reference from the release's tensors: f32 within 1e-4, exact mode bit-identical across expert budgets, i16 greedy ids equal to the reference's, fast mode (the manifest's preset) runs and reads fewer store bytes | `TINY` (else generated), numpy, torch |
| `prefill_check.sh MODEL_DIR` | a batched prefill leaves byte-identical logits, state and KV to single decode steps, and the same greedy continuation | a real model folder |
| `c_api/dm_gate.c` (driver, built as `dm_gate`) | ids through the C API only, greedy or sampled with the app's sampler, through `dm_step` or `dm_step_n` (drafting: `--draft`, `--skeleton`, `--repeat`; arms in one process: `--arms`; the screened head: `--fast-head 0\|1`; `--print-ids`, `--dump-logits F`), optional mid-decode budget change and cancel test, to compare with dmeng's | a real model folder |
| `evict_check/evict_check.cpp` (driver) | the cache's eviction decisions on a recorded routing, one line per eviction, to compare with the offline simulator | a recorded routing |
| `spare_tier/spare_tier_check.cpp` (built as `spare_tier_check`; `tiny_all.sh` runs it) | spare memory's mechanics on a small store of known bytes: a read lands in probation (the mapping's bytes, resident, no page-in when read; the page-in counter's control), a reuse inside a token does not promote and one at a later token does (the slab gets the file's bytes, the file pages go), a pinned record waits, the budget drops the oldest's pages, a reclaimed record is a miss (unpinned) or re-read in place (pinned), a promotion of reclaimed pages is dropped, names land in probation, a pause drains it, two pools, spare memory off | nothing (a scratch folder) |
| `spare_tier/spare_tier_bench.cpp` (built as `spare_tier_bench`; a measurement, not a gate) | spare memory's cost to the compute on a synthetic store of real-size records: a Core-like step (`slot_for_use`, misses, the next step's names read while this one computes, `tier_step`), a bandwidth-bound pass over every byte on 4 threads; compute ms, the compute's faults and page-ins (the readers' own taken out), spare memory off and on | a scratch folder (~0.6 GB) |

The two drivers write ids or decision lines for a comparison made outside them.

## Optional: the real models against an independent MLX runner

`inkling2_loop/compare_mlx.py`, `qwen4_exp/compare_mlx.py` and `qwen3_5_moe/compare_mlx.py` teacher-force the real
model through dmeng and through a separate Python/MLX runner over the same 60 tokens and compare the logits position by
position: PASSED when every top-1 difference is a near tie (the runner's own top-2 margin under 0.5). They load the full
model twice, so they are not part of a routine run.

The Inkling 2 Mini runner is in `reference/inkling2_loop/mlx_run.py` (mlx, mlx-lm with the Inkling 2 model, mlx-lm PR
2086, numpy, tokenizers, jinja2). It runs in its exact mode (the released router's choice, a missing expert read on the
spot) and is what `inkling2_loop/compare_mlx.py` uses by default. This repository has no MLX runner for Qwen3.6-35B-A3B
or Qwen3.8-Flash-Next: their scripts take one passed with `--mlx-run`, with a `--check REF.pt --check-save OUT`
teacher-forced exact mode.

```bash
python tests/inkling2_loop/compare_mlx.py --model MODEL --mlx-python PATH/python
python tests/qwen4_exp/compare_mlx.py --model MODEL --mlx-run PATH/mlx_run.py --mlx-python PATH/python
python tests/qwen3_5_moe/compare_mlx.py --model MODEL --mlx-run PATH/mlx_run.py --mlx-python PATH/python
```

Steps can run one at a time (`prepare`, `mlx`, `compare`); `WRAP` prefixes every process that loads the model (a guard
that waits for a quiet machine, for example); `EXTRA` and `MLX_EXTRA` add flags to dmeng's and the runner's run. An
`ids.txt` already in the output folder (`CMP_OUT`) is used instead of the prompt and dmeng's continuation. Without the
model folder or the MLX runner they print `skipped: ...` and exit 0.

On the tiny Inkling 2 Mini (`inkling2_loop/make_tiny.py`, 60 random ids written to `ids.txt`), compared at the same
precision, the runner and dmeng agree: `EXTRA="--prec f32 --resident RES0" MLX_EXTRA="--dtype float32 --resident-bits 0"`
(RES0 from `python/derive/inkling2_loop.py MODEL --bits 0`, the released bf16 matrices) gives 60 of 60 top-1 equal, the
largest logit difference 1.4e-5. At the default settings (the runner's bf16 activations, dmeng's 16-bit integer
activations, both with 8-bit in-memory weights) the tiny random model does not pass, and is not expected to: its logits
(largest about 4) move by 0.6 to 1.2 at each of the first four positions when only the in-memory weights are quantised
to 8 bits (the release's MLX model in float32, as released against quantised), and such differences grow along the
positions. The real model's near-tie test is the meaningful one at those settings.
