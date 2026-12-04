# A new model

How to make a released mixture-of-experts model prefetchable with this repository, from the release to a measured
speed. The steps are in the order they are done. Training the routers is one of them; it is described in
[train/README.md](README.md) and only linked here.

The three supported families are the reference implementations: `qwen3_5_moe` (Qwen3.6-35B-A3B), `inkling2_loop`
(Inkling 2 Mini) and `qwen4_exp` (Qwen3.8-Flash-Next); `qwen4_moe` (Qwen4-35B-A3B) runs on `qwen4_exp`'s code (section 1).
`qwen3_5_moe` is the smallest and is used as the worked example throughout.

| step | what it makes | where |
|---|---|---|
| [1. Same family or a new one](#1-same-family-or-a-new-one) | a decision | `src/models/registry.cpp`, `src/format/manifest.cpp`, `src/format/config_check.cpp` |
| [2. The store converter](#2-the-store-converter) | `store/layer_XX.bin`, `store/meta.json`, `resident.safetensors` | `python/convert/<family>/` |
| [3. The manifest](#3-the-manifest) | `moved-store.json` | `python/convert/<family>/moved-store.json`, `src/format/` |
| [4. The engine family](#4-the-engine-family) | the model's forward pass | `src/models/<family>/` |
| [5. The trained routers](#5-the-trained-routers) | `routers/<id>.safetensors`, its engine file | `train/`, `tools/ms_derive.cpp` |
| [6. Checks before trusting it](#6-checks-before-trusting-it) | pass / fail verdicts, then speed numbers | `tests/`, `bench/` |
| [7. The phone app](#7-the-phone-app) | phone profiles, app entries | `apps/ios/`, the manifest's profiles |
| [8. Effort and fit](#8-effort-and-fit) | whether it is worth doing | |
| [9. Checklist](#9-checklist) | every file a new family touches | |

## 1. Same family or a new one

### How the engine picks a family

The family is a string. It selects the code that runs the model and the recipes that read its files:

| where | what decides | code |
|---|---|---|
| a folder with a manifest | `moved-store.json` `family` | `Manifest::load` (`src/format/manifest.cpp`), then `resolve_model` and `make_model` (`src/models/registry.cpp`) |
| a folder without a manifest | the resident file's cfg line `model` | `detect_family` (`src/models/registry.cpp`) |
| a folder without a manifest run with `--profile` | `config.json` `model_type` | `config_family` (`src/core/presets.cpp`) |
| `dmeng --family F`, `dmserve --family F` | the flag, over the above | `tools/dmeng.cpp`, `tools/dmserve.cpp` |

`make_model` knows `qwen3_5_moe`, `inkling2_loop`, `qwen4_exp` and `qwen4_moe` and refuses anything else. `qwen4_moe`
(Qwen4-35B-A3B) is the `qwen4_exp` family's code under the release's own `model_type`: transformers' Qwen4Moe classes are
the Qwen4Exp classes unchanged, so the model differs from Qwen3.8-Flash-Next by sizes and values only; it has its own
`config_rules` table (the same fields, its `model_type` strings), published manifest
(`python/convert/qwen4_moe/moved-store.json`, written by `python/convert/qwen4_exp/manifest.py --template`), chat format
(`python/serve/qwen4_moe/`) and tiny model (`tests/qwen4_moe/`); the converter is `python/convert/qwen4_exp/convert.py`. The family string is also
the key of `Manifest::engine_cfg`, `cfg_keys` (`src/format/manifest.cpp`), `config_rules`
(`src/format/config_check.cpp`), `derive_resident` (`src/format/derive.cpp`), the published defaults
(`src/core/published_defaults.inc`), `tests/tiny_manifest.py`, `train/export_routers.py` (`FEATURES`, `INDEX`) and the
server's chat format folder (`python/serve/<family>/`, else `python/serve/generic/`).

In all three families the family string is the release's `config.json` `model_type`: the converters assert it
(`python/convert/qwen3_5_moe/convert.py`, `python/convert/inkling2_loop/convert.py`), and `tests/tiny_manifest.py`
takes the family from `model_type`. Keep that convention for a new family.

### What makes a model the same family

A model is the same family when the family's code computes it without change. In practice that means all of these:

- The same `model_type` and the same tensor names. The converter and the resident recipe (`resident_qwen3_5_moe` in
  `src/format/derive.cpp`) look tensors up by name and stop on a missing one.
- Every architecture value that differs is one the family reads from `config.json`. `Manifest::engine_cfg` builds the
  family's configuration from `config.json` and the manifest; for `qwen3_5_moe` that is the sizes (hidden, layers,
  experts, top-k, expert and shared-expert intermediate sizes), the Gated DeltaNet and attention head counts and
  dimensions, the partial rotary factor, the rope theta, `norm_topk_prob` and the RMSNorm epsilon. Different sizes of
  the same architecture are therefore the same family. Every other field must be one the family fixes at the value
  the release has, or one that changes nothing it computes (below).
- The same expert format in the release. The Qwen converters quantise bf16 experts and assert the dtype; the Inkling
  converter copies NVFP4 and MXFP8 bytes as released.
- The same router function, activation and layer kinds. These are fixed in the family's `load` (the `MoeView`
  settings) and in the layer-type letters of `model.layer_types`.

### The config field check

Every field of `config.json` is classified per family, in one table per family in `src/format/config_check.cpp`
(`config_rules`). `build/manifest_dump --config-rules F` prints it, one JSON object per field: `path`, `use`, the fixed
value, why. A field is one of:

- `read`: `engine_cfg` builds the family's configuration from it, or checks it against the manifest;
- `fixed`: it changes what the model computes, but the family's code implements one value (for `qwen3_5_moe`: no rope
  scaling, an untied head, `hidden_act` `silu`, no attention bias, the attention output gate, no sliding window, the MoE
  block in every layer, the fp32 recurrent state, and the two `model_type`s);
- `free`: it changes nothing the engine computes (token ids, dtype hints, generation and training settings, the vision
  tower and the MTP head the converters leave out).

`Manifest::engine_cfg` runs `config_check` before anything else. A fixed field with another value is refused at open,
with an error naming the field, its value and the value the family computes; a release with another value needs the
family's code changed. An absent fixed field takes the family's value (the reference implementation's default). A
field in no table is unknown: the open goes on, with one warning on stderr naming it (`config_warn_unknown`). A newer
release may add a field that matters, so compare every unknown field with the family's code before trusting the
output.

`engine_cfg` also checks read fields against each other and against the manifest:

- the Qwen families: `layer_types`, else `full_attention_interval`, against the manifest's `model.layer_types`; the rope
  theta and the partial rotary factor must agree where both `rope_parameters` and `text_config` give them (the older
  `text_config.rope_theta` is read when `rope_parameters` has none);
- `qwen3_5_moe`: one record format for every layer, affine of 4 or 8 bits with groups of 64;
- `qwen4_exp`, `qwen4_moe`: a rope type other than `default`, more than one PLE layer, or a record format other than
  affine 4- or 8-bit group 64 is refused; `output_gate_type` must be `sigmoid` or `silu`, and when it is absent the gate is `hidden_act`,
  as in transformers;
- `inkling2_loop`: `local_layer_ids` against the layer types, `unpadded_vocab_size` against `model.vocab_unpadded`,
  `route_scale` and `mlp_gate_softcap` / `mlp_up_softcap` against the manifest's `experts.route_scale` and
  `experts.activation_caps`, the sliding-attention sizes (`swa_num_attention_heads`, `swa_num_key_value_heads`,
  `swa_head_dim`) against the global ones, the draft head's `mtp_config.hidden_size` against the hidden size, and every
  record format NVFP4 group 16 or MXFP8 group 32.

The `config` check of `tests/family_check.py` (section 6) sets each fixed field to another value and expects the
refusal. So for a "same family" release: open it, read any warning and compare the unknown fields with the family's
code, and run the tiny-model reference check of section 6 on a tiny model built with the new config.

### A fine-tune or re-release of a supported architecture

1. Run the family's converter on it (`REPO=<hub id or local folder>`, section 2) and its `check.py`.
2. Write its manifest from the family's published one (section 3), with the new parts, sizes, hashes and `source`.
3. Train routers for it ([train/README.md](README.md)). The released routers' shapes would still match, and `exact`
   output does not depend on the routers, but routers trained on another model's hidden states name its experts less
   well. That loss has not been measured here.
4. Derive the engine files, run the checks of section 6 on the real model, then measure.

No engine code changes. Everything below section 3 is for a new architecture.

## 2. The store converter

`python/convert/<family>/convert.py` turns a release into the store layout; `check.py` gates it. The three converters:

| family | converter | what it does to the experts |
|---|---|---|
| `qwen3_5_moe` | `convert.py`, `check.py` | quantises the bf16 experts to 4-bit affine records (8-bit with `EXPERT_BITS=8`) |
| `qwen4_exp` | `convert.py`, `check.py`, `manifest.py` | the same, plus the n-gram table as 8-bit rows (`ngram/part_PP.bin`), or with `NGRAM4=1` also as 4-bit affine rows (`ngram4/part_PP.bin`, a declared variant); `check.py --store DIR --quantizer Q` checks another quantiser's layer folder (e.g. `store_c3/`) structurally, and `python/convert/variants.py` declares such folders in a manifest and selects them per profile |
| `inkling2_loop` | `convert.py`, `store.py`, `check.py` | copies the released NVFP4 / MXFP8 bytes into records, nothing re-quantised |

### The layout every converter writes

- `store/layer_LL.bin`: one file per physical layer, expert `e` at byte `e * record_bytes`. A record holds one expert's
  matrices and their scales. Records are padded with zeros to a whole number of 16 KB pages (`page` 16384 in every
  manifest; `manifest_validate` refuses a record size that is not a multiple of `page`). The readers fetch whole records
  with `pread` (`include/dmeng/store.h`), and a record is a contiguous range of its file.
- `store/meta.json`: the record layout (record bytes, field offsets, shapes). The manifest's `experts.formats` is built
  from it, and `tests/family_check.py` reads its `record_bytes`, `experts` and `layers`.
- `resident.safetensors`: every tensor that is not a routed expert, as released (bf16 for the Qwen families), minus
  skipped keys (the MTP head and the vision tower in the Qwen converters, `SKIP_KEYS`; the qwen4 converter writes the MTP
  head to `mtp.safetensors` instead, `KEEP_MTP`, the default for Qwen4-35B-A3B). The engine derives its in-memory
  file from it (section 3, `resident.q8_rule`).
- `config.json`, `generation_config.json`, the tokenizer files, `chat_template.jinja`, the license, `sha256.txt`.

Matrices are stored `[out, in]` and quantisation groups run along `in`. `put_q` in `src/format/derive.cpp` refuses an
8-bit in-memory matrix whose input width is not a multiple of 64 (Flash-Next's recipe keeps such matrices in bf16). The 35B's batched prefill
(`Qwen35::prefill`, `src/models/qwen3_5_moe/prefill.cpp`) takes its layer-major path only when the hidden size, the
expert and shared-expert intermediate sizes and the attention widths are multiples of 256, and runs single steps
otherwise.

### Record formats the engine reads

The expert kernels are chosen by `Fmt` (`include/dmeng/kernels.h`) through `ExpertFormat` (`include/dmeng/store.h`;
`ExpertFormat::mats` in `src/core/store.cpp` turns a record into weight views).

| `Fmt` | manifest `kind` | codes | scales | used by | kernels |
|---|---|---|---|---|---|
| `AFF4` | `affine`, `bits` 4, `group` 64 | two per byte, element 2j in the low nibble | f16 scale and f16 bias per group of 64: `w = code * scale + bias` (MLX affine) | `qwen3_5_moe`, `qwen4_exp` | `mv_aff4`; packed `gemm_aff4_i16` in batched passes; GPU share in prefill; the half-precision `fast` prompt path |
| `AFF8` | `affine`, `bits` 8, `group` 64 (format id `aff8_g64`) | one per byte, element j in byte j | as `AFF4` | `qwen3_5_moe`, `qwen4_exp` / `qwen4_moe` with `EXPERT_BITS=8` in the converter | `mv_aff8`; packed `gemm_aff8_i16` in batched passes; GPU share in prefill; the half-precision `fast` prompt path |
| `FP8B` | `fp8_block`, `bits` 8, `group` 128 (format id `fp8_b128`) | E4M3, one per byte, row-major | one bf16 (or fp32, `scale_dtype`) scale per 128 x 128 block, no bias: `w = e4m3 * scale` in fp32 (the release's `weight` x `weight_scale_inv`) | `qwen3_5_moe` from an FP8 release (`Qwen/Qwen3.6-35B-A3B-FP8`), and the qwen4 families from theirs (`EXPERT_FORMAT=fp8`), bytes as released | `mv_fp8b` on the fp16 activation plane; `mv_fp8b_multi` in batched passes (bit-identical per input); no packed or GPU kernel (the GPU share and the half-precision prompt path leave it on the CPU) |
| `NVFP4` | `nvfp4`, `bits` 4, `group` 16 | E2M1, two per byte, low nibble first | E4M3 per 16 inputs, and a 16-byte f32 trailer (amax and denominator of each matrix) giving the global scale | `inkling2_loop` layers 0-19 | `mv_nvfp4`; packed i8mm kernel from 6 users (`moe_chunk.cpp` `PACK_MIN`); GPU share in prefill |
| `MXFP8` | `mxfp8`, `bits` 8, `group` 32 | E4M3, one per byte | E8M0 per 32 inputs | `inkling2_loop` layers 20-23 | `mv_mxfp8` on the fp16 activation plane; no packed or GPU kernel |

`gate` and `up` are either two matrices (`ExpertFormat::fused` false: the Qwen records, `gate | up | down`) or one
`gate_up` matrix with rows alternating gate and up (`fused` true: Inkling's, `interleave: gate_up_rows` in the
manifest). One model can mix formats: one slot pool per format, a format per physical layer (`ModelInfo::layer_fmt`,
manifest `experts.layer_format`).

`ExpertFormat::mats` sets the bias views for both affine formats. `qwen3_5_moe` takes either width: `engine_cfg`
passes the cfg key `rec_bits` 8 for an 8-bit format (absent means 4, so a 4-bit folder's cfg lines are as before),
`QCfg::from` reads it and `Qwen35::load` sets `Fmt::AFF8`. For an `fp8_block` format it passes `rec_kind` `fp8_b128`
(`fp8_b128_f32` for fp32 scales) and `Qwen35::load` sets `Fmt::FP8B` (`ExpertFormat::scale_f32`). `qwen4_exp` / `qwen4_moe`
take the same keys the same way (`FCfg::from`, `Flash::load`).

### Quantise or copy

If the release ships its experts in a format of the table, copy the bytes (as `python/convert/inkling2_loop/`): the
records are the release's, and `check.py` can require byte equality with it. If it ships bf16, quantise to `AFF4` with
the Qwen converters' `q4` (`python/convert/qwen3_5_moe/convert.py`): MLX affine, scale `(max - min) / 15` and bias `min`
rounded to f16 first, codes rounded half to even. With `EXPERT_BITS=8` the 35B's converter quantises to `AFF8` instead
(`q8`): the same rule with scale `(max - min) / 255`, one code per byte, and `check.py` gates it the same way. An FP8
release (config.json `quantization_config.quant_method` `fp8`, per-expert `weight` E4M3 and `weight_scale_inv` tensors)
is copied: the converter writes `fp8_b128` records from the release's bytes and dequantises the release's other FP8
matrices to bf16 for `resident.safetensors`; `check.py` requires the record bytes to equal the release's
(Qwen4-35B-A3B-FP8 also stores its n-gram table in FP8 with one scale: its rows are copied as released too, `extras.ngram`
`precision` `fp8_e4m3_rows`, docs/FORMAT.md section 5; the dense weights stay the release's bf16, of which the engine
makes its own 8-bit copy as for every store). 8-bit
records are larger, so a token reads more bytes (section 8). The tokens then follow the stored experts, not the
release's bf16 ones; the cost is measured separately (for Qwen3.8-Flash-Next:
`results/flash_next/quantization_loss.json`, made by `train/router_qwen4_exp.py` with `QUANT=1`).

### The gate: `check.py`

The converter runs `check.py` once layer 0 is written and stops if it fails. The Qwen checks unpack one expert with
their own bit arithmetic, re-quantise the bf16 originals independently (numpy, not the converter's torch code) and
require bit-identical codes, scales and biases; report the dequantisation error against bf16; use the wrong matrix
(gate and up swapped, the neighbouring expert) as a layout control whose error must be far larger; and require zero
padding and populated first and last records. The Inkling check requires the record bytes to equal the release's and
the dequantised values to equal those of the reference implementation's own dequantise and matmul kernels.

### A format the engine lacks

Two choices:

- Convert it to a format of the table. Exact mode then means exact with respect to the stored weights, and the
  quantisation loss has to be measured and stated.
- Add the format. At least these places name the formats: `Fmt` (`include/dmeng/kernels.h`) and `Weight::Kind`
  (`include/dmeng/weights.h`, cast from `Fmt` in `ExpertFormat::mats`, so the numbering must agree); a one-vector
  kernel (`kernels.cpp`) and its dispatch in `mv` (`src/core/weights.cpp`); a scalar reference kernel (`kref_*`,
  `weights.h`) for the fp32 reference path; `mv_multi` and the multi-position kernels (`src/core/kernels_batch.cpp`)
  for verify and prefill, which must give the one-vector kernel's bits; `Core::moe_chunk` (`src/core/moe_chunk.cpp`);
  the byte counts in `manifest_validate`; the family's branch of `engine_cfg`. The GPU paths (`gpu_gemm.mm`,
  `gpu_half.mm`) can be left out: a format without a GPU kernel stays on the CPU, as MXFP8 does.

## 3. The manifest

`moved-store.json` describes a weight repository: its files, the model's geometry, the expert records, the routers,
the engine-ready files and the run settings. [docs/MANIFEST-PRESETS.md](../docs/MANIFEST-PRESETS.md) is the reference
for the run settings (`modes`, `profiles`, `defaults`, `prefill`); this section covers what a new model must fill in.
[docs/FORMAT.md](../docs/FORMAT.md) describes every key, the record layouts and the derived files (the sections the
comments in `src/format/` and `tools/` cite); where it and the code (`src/format/manifest.h`, `manifest.cpp`) disagree,
the code is right.

### Required keys

What `Manifest::load` reads:

| key | contents |
|---|---|
| `format`, `format_version` | `"moved-store"`, major version `1` |
| `family`, `name` | the family string (section 1); the repository's name |
| `parts[]` | every file: `path`, `bytes`, `sha256`, `role`, `precision`, optional `optional` |
| `model` | `hidden`, `vocab` (and `vocab_unpadded` if the head is padded), `physical_layers`, `steps` with `step_layer` / `step_pass` for a model that applies a layer more than once (Inkling: 48 steps over 24 layers), `layer_types` (one letter per layer), `embedding` (`file`, `tensor`, `dtype`) |
| `experts` | `layer_file` (`store/layer_{L:02d}.bin`), `experts_per_layer`, `top_k`, `page`, `router`, `activation`, `route_scale`, `layer_format` (one id, or one per layer), `formats` (per id: `kind`, `bits`, `group`, `record_bytes`, `record_bytes_used`, `align`, `matrices[]` with `name`, `shape`, `codes`, `scales`, `biases` offsets and `interleave`, and an NVFP4 `trailer.offset`) |
| `routers[]` | `id`, `path`, `form`, `lag`, `hidden`, `index`, `targets`, `default`, and the descriptive `features`, `dtypes`, `training` |
| `derived[]` | engine-ready files: `id`, `from` (source parts), `engine_format` (`dmres1` in-memory file, `dmr1` router file), `sha256`, `bytes`, `path` when the repository ships it |
| `resident` | `file` (default `resident.safetensors`) and `q8_rule`: `quantiser` `mlx_affine`, `bits` 8, `group` 64, `input_cast` `f16` or `bf16` (`derive_resident` refuses anything else) |

`manifest_validate` (run by `manifest_dump DIR --check`) checks that `layer_format` and `layer_types` have one entry per
layer, that every record size is a multiple of `page` and every matrix fits in its record, that each layer file is a
part of `experts_per_layer * record_bytes` bytes, that router paths are parts with `targets == steps`, that exactly one
router is the default, and that every derived file's sources are parts.

The run settings come after these: `modes`, `profiles`, `defaults`, `prefill`, `drafting`. A key the folder's manifest
leaves out is taken from the family's published manifest, then from the built-in table (`BUILTIN` in
`src/core/presets.cpp`), which is the same for every model. Start a new model on the built-in values. Declare a
per-model value only with the measurement that chose it, in a `calibration` key beside it, as the three published
manifests do.

### Profiles and parts

A profile (`mac`, `phone`, `phone-small`) carries its run settings and the list of files a device of that class needs:
`parts` (each `path`, `bytes`, `sha256`) and `bytes`, their total. `python/fetch.py` downloads exactly the `mac`
profile's parts; the iPhone app downloads its profile's parts and checks every hash. A profile may also give its own
record files (`profiles.<p>.experts`: `layer_format` and `layer_files`, applied by `Manifest::apply_profile_experts`);
Inkling's `phone-small` uses this for NVFP4 copies of its MXFP8 layers (`python/derive/ink_mx_to_nv.py`).

`modes.exact.engine` is `lossless`. `modes.fast.engine` is `approx:drop` with a weight threshold (`:w=W`); declare a
threshold only with its measured agreement and speed, as `modes.fast.calibration` does for the three models. The
experimental `approx:mix` rule (MANIFEST-PRESETS.md) reads light copies of the experts (`experts.lite`: an FP8 store's
`aff4_g64` copies from `python/convert/qwen3_5_moe/lite.py`) for light picks; `Core::mix_setup` (`src/core/moe.cpp`) splits
the budget and `LiteStore` (`include/dmeng/store.h`, `src/core/lite.cpp`) holds and reads them.

### The engine's view: `engine_cfg`

The engine does not read `config.json` directly in a family's code. `Manifest::engine_cfg` (`src/format/manifest.cpp`)
first checks every field of `config.json` against the family's table (`config_check`, section 1), then has one branch
per family that checks `config.json` against the manifest, reads the values the family needs, and returns them as
key-value lines; the family reads them with its config parser (`QCfg::from` in `src/models/qwen3_5_moe/qwen3_5_moe.h`).
`cfg_keys(family)` lists the same keys with their types for `manifest_dump DIR --compare FILE`: `i`, `f`, `d`, `s`, and
`I` for an optional integer whose absence means the family's default (`rec_bits` of `qwen3_5_moe`). A new family adds
one branch to each, and its table of `config.json` fields to `config_rules` in `src/format/config_check.cpp`. A family
without a table is not checked.

### Writing it

- `python/convert/qwen4_exp/manifest.py` writes a whole manifest from a converted folder (sizes, hashes, the layout from
  `store/meta.json`). The other two manifests are kept as JSON in `python/convert/<family>/moved-store.json`. Either
  way the published manifest of a family lives at that path.
- `tests/tiny_manifest.py` writes a tiny folder's manifest from the published one; it needs a geometry branch for the
  family (the `if fam in (...)` blocks).
- `python/convert/published_defaults.py` copies the run settings of every `python/convert/<family>/moved-store.json`
  into `src/core/published_defaults.inc`, the engine's built-in copy. Run it after any change to a published manifest;
  `--check` exits 1 when the include is out of date, and `tests/tiny_all.sh` runs the check first.
- `build/manifest_dump DIR --check --sha` checks a folder against its manifest.

### Engine-ready files

The engine derives two kinds of files from the parts, in C++ (`src/format/derive.cpp`, `tools/ms_derive.cpp`):

- `resident_q8`: the in-memory weights, `ms_derive resident DIR`. `derive_resident` applies the family's recipe
  (`resident_qwen3_5_moe`, `resident_inkling2_loop`, `resident_qwen4_exp`): which release tensor becomes which engine
  tensor, 8-bit by `q8_rule` or kept as released. The family's `load` reads the same names. A new family adds a recipe.
  The output is a DMENGRES1 file (format in the docstring of `python/derive/qwen3_5_moe.py`).
- `router.<id>.q8`: the router file, `ms_derive router DIR ID` (section 5).

Each derived file is named `<id>.<engine_format>.<first 12 hex digits of the source's sha256>.bin`. After deriving,
list it in `derived[]` with its `sha256` and `bytes`; the engine checks every engine-ready file against them before
use. [docs/MANIFEST-PRESETS.md](../docs/MANIFEST-PRESETS.md#how-an-id-becomes-a-file) has the lookup order.

## 4. The engine family

A family is a class derived from `dm::Model` (`include/dmeng/model.h`). It holds the architecture only: sequence
mixers, norms, residual structure, embeddings and the state layout. The expert store, the MoE step, the routers, the
modes, the sampler, the server and the C API are shared and never name a family.

### How a family is wired in

- A factory `std::unique_ptr<Model> make_<family>()` at the end of the family's main file (`make_qwen3_5_moe` in
  `src/models/qwen3_5_moe/qwen3_5_moe.cpp`), declared and dispatched in `make_model` (`src/models/registry.cpp`).
- Its sources in the `dmengcore` library list of `CMakeLists.txt`. `Package.swift` (the iPhone build) compiles every
  file under `src/models/` without a list.
- A run brings it up in this order (`tools/dmeng.cpp`; `tools/dmserve.cpp` and `bindings/c/dmeng_c.cpp` alike):
  `resolve_model`, `make_model`, `Model::load`, `Core::init` from `Model::info()`, `Model::bind`, `Model::new_state`,
  then `set_option` calls, then `step` / `prefill` / `verify`.

### What a family implements

Required (pure virtual in `model.h`):

| method | does | in `qwen3_5_moe` |
|---|---|---|
| `load(const LoadOpts&, err)` | opens the in-memory file (`ResFile::load`), applies `LoadOpts::cfg` (the manifest's configuration), takes weight views by name (`ResFile::weight`, `ResFile::ptr`), opens the embedding rows (`EmbedRows::open`), fills `ModelInfo` and one `MoeView` per MoE block, reads the declared prefill values (`prefill_declared`) | `Qwen35::load` |
| `info()` | the `ModelInfo` the core is built from | `Qwen35::info` |
| `bind(Core&, err)` | keeps the core, gives it the MoE views (`Core::views`), sizes scratch for the core's activation precision | `Qwen35::bind` |
| `new_state(ctx, err)`, `reset(State&)` | the per-sequence state: KV buffers, recurrent and convolution states | `Qwen35::new_state`, `Qwen35::reset` |
| `step(State&, id, Want)` | one position: embedding, every layer, `Core::moe_step` at each MoE block, the head when `Want` asks for logits | `Qwen35::step` |
| `logits()` | the last position's logits, `vocab_out` long | `Qwen35::logits` |
| `router_emb()` | the vector the trained routers take as `emb` (section 5) | `Qwen35::router_emb` |

`ModelInfo` (`include/dmeng/core.h`) tells the core: `family`, `hidden`, `vocab` / `vocab_out`, `layers`, `steps`,
`step_layer`, `step_pass` (-1 outside a loop), `experts`, `top_k`, `shared_inter`, `formats` (one `ExpertFormat` per
record format), `layer_fmt`, `pool_share`, `layer_file` / `layer_paths`, `eos`, `has_ref_path` (an fp32 reference path,
`--prec f32`) and `has_verify` (a multi-position verify pass; without it every front end refuses drafting).

Expected for the server, the prefix cache and the checks (defaults in `model.h` return false or 0):

| method | does | in `qwen3_5_moe` |
|---|---|---|
| `fixed_bytes`, `save_fixed`, `load_fixed` | the fixed part of the state (recurrent, convolution, sliding rings), saved whole as computed | `Qwen35::save_fixed`, `load_fixed` |
| `pos_bytes`, `save_pos`, `load_pos` | the positional part (KV per position), by range | `Qwen35::save_pos`, `load_pos` |
| `seek` | the state as if `pos` positions had been consumed (long-context timing) | `Qwen35::seek` |
| `mem` | the model's memory now, for the server's log | `Qwen35::mem` (`prefill.cpp`) |
| `set_option` | the options the front ends set: `run_ahead`, `run_ahead_depth`, `fast_head`, `head_topk`, the `prefill_*` options through `prefill_option`, and everything else passed on to `Core::set_option` | `Qwen35::set_option` |
| `greedy()` | the screened head's argmax under `Want::GREEDY` | `Qwen35::greedy` |
| `stats_json`, `reset_stats` | the family's own statistics | `Qwen35::stats_json` |

`lm.h` states the state contract: the positional part is append-only, and a restore is bit-exact.

Optional, each adding a capability:

| method | capability | in `qwen3_5_moe` |
|---|---|---|
| `prefill(...)` | a batched prompt pass. The default (`Model::prefill`, `src/core/model_lm.cpp`) runs single steps and is exact, only slow | `Qwen35::prefill`, `Prefill::forward_chunk` (`prefill.cpp`) |
| `verify`, `commit`, `logits_at` | up to 8 positions in one pass with rollback: drafting | `src/models/qwen3_5_moe/verify.cpp` |
| `final_hidden`, `embed_row`, `head_argmax` | a light draft head trained outside the model (`dmeng --draft-light`) | `verify.cpp` |
| `draft_head`, `draft_head_feed`, `draft_head_bytes`, `taps` | the model's own draft head (Inkling's MTP; Qwen4's MTP layer: `src/models/qwen4_exp/mtp.cpp`) | `src/models/inkling2_loop/ink_draft.cpp` |

### The MoE block goes through the core

At each MoE block the family calls `core->moe_step(step, x, y, view)`, with `x` the block's input in fp32 and `y` its
output. Per token it calls `core->token_start(pos, tok, router_emb)` before the first block and `core->token_end()`
after the last (see `Qwen35::step`). `Core::moe_step` (`src/core/moe.cpp`) then does the rest:

- the released router and the shared expert's scalar gate in one fork-join, with the trained routers' rows added to
  it (`Hook::router_rows`);
- the released router's choice (`Core::route`, `Core::weights`): this is where the model's own router picks, and
  nothing else decides which experts are used;
- slots, reads and waits for the picks (`exact`: `Core::lossless`; `fast`: `Core::approx`);
- the experts and the shared expert (`run_experts`, `include/dmeng/expert_step.h`) and the combination in pick order
  (`Core::combine`).

The block is described by a `MoeView` (`include/dmeng/core.h`), filled in `load`:

| field | values in the code |
|---|---|
| `rule` | `SOFTMAX_TOPK_RENORM` (softmax over all experts, top-k, renormalised if `renorm`: both Qwen families), `SIGMOID_BIAS_TOPK_SCALED` (sigmoid scores, top-k of score + `router_bias`, renormalised and multiplied by `route_scale`: Inkling) |
| `router` | the released router matrix, bf16 or f32 `[experts, hidden]`, computed on the fp32 input |
| `act` | `SWIGLU`, or `SOFTCAP_SWIGLU` with `gate_cap` / `up_cap` (Inkling) |
| `shared`, `sh_gate`, `sh_up`, `sh_down`, `sh_scalar_gate` | one shared expert from the in-memory weights with a sigmoid scalar gate (the Qwen families), or none |

A model whose router or expert block is outside these (a different selection rule or normalisation, several shared
experts, a shared expert without a scalar gate, another activation) needs a new value in `MoeView` and its arithmetic
in every place that implements the existing ones: `Core::route` and `Core::weights` (`src/core/moe.cpp`), the routing
and activation loops of `Core::moe_chunk` (`src/core/moe_chunk.cpp`, which must give the single step's bits), the
expert step (`moe.cpp` and `expert_step.h`), and `Core::approx`'s weights in `fast` mode. The half-precision `fast`
prompt path (`src/core/gpu_half.mm`) has affine records and plain SwiGLU only; a family whose prompt pass does not call
it runs the exact prompt path in both modes, as Inkling 2 Mini does.

Multi-position passes use the same core: `Core::moe_chunk` for a span of positions (batched prefill and verify), with
`Core::chunk_start` / `chunk_end` / `chunk_commit` around a verify pass (`verify.cpp`), and `MoePass`, `prefill_spans`,
`prompt_plan` and `PromptLoan` (`include/dmeng/prefill.h`) for the prompt driver, the scratch bound and the GPU share.
Each must leave exactly the state that single steps leave (section 6).

### Shared pieces a family reuses

| piece | where | what |
|---|---|---|
| weights and kernels | `include/dmeng/weights.h`, `kernels.h`, `kernels_batch.h` | `ResFile` (the DMENGRES1 reader), `EmbedRows` (one embedding row per token from disk), `Weight`, `XBuf`, `Job` / `JobN`, `run_rows`, `run_rows_q`, `run_rows_n`, `mv`, `mv_multi`, `rmsnorm`, `silu`, `sigm`, `softcap` |
| thread pool | `include/dmeng/pool.h` | the fork-joins every phase runs in |
| expert store | `include/dmeng/store.h`, `src/core/store.cpp` | records, slot pools, eviction, readers |
| MoE step | `src/core/moe.cpp`, `moe_chunk.cpp` | above |
| early names | `include/dmeng/address.h`, `src/core/address.cpp`, `planner.cpp` | `Routers`, `Xtok` (cross-token routers), `Oracle`, the planner |
| batched prompt | `include/dmeng/prefill.h`, `src/core/prefill.cpp` | options, span driver, scratch plan |
| GPU share | `src/core/gpu_split.h`, `gpu_gemm.mm`, `gpu_half.mm` | the exact CPU + GPU split of 8- and 4-bit products; the half-precision `fast` prompt path |
| screened head | `include/dmeng/screen_head.h` | `ScreenHead::build` splits the 8-bit head in place, `ScreenHead::run` gives the exact top-k rows (`Want::GREEDY`, `Want::TOPK`) |
| sampler, drafting | `include/dmeng/sampler.h`, `draft.h` | the same for every family |
| serving | `include/dmeng/lm.h`, `model_lm.h`, `session.h` | one adapter (`ModelLM`) for every family: prefix cache, checkpoints, the server worker |
| Gated DeltaNet | `src/models/common/gdn.h`, `gdn.cpp` | `gdn::Dims` (with `sigmoid_gate` for Flash-Next's output gate), `gdn::Ctx`, `conv_channel`, `head`, `phase_conv_heads`, `fuse_out`, and the read-only forms `conv_ro` / `head_ro` for run-ahead |
| gated attention head | `src/models/common/gated_attn.h` | `gated_attn::head_f16`: one query head over fp16 K / V with a sigmoid output gate |

### What is genuinely per model

- The sequence mixers: Gated DeltaNet and gated full attention (`qwen3_5_moe`), sliding and global attention with a
  learned relative bias, sinks and clips, depth attention over earlier layers and message gates between passes
  (`inkling2_loop`), sparse attention over indexer-selected blocks (`qwen4_exp`). Long-context split-K attention is the
  35B's own (`src/models/qwen3_5_moe/attn_split.h`).
- The residual structure: pre-norm residual (`qwen3_5_moe`), a layer loop with three passes over layers 6-17
  (`inkling2_loop`, steps numbered by application), four hyper-connection streams (`qwen4_exp`).
- Norms and their stored form (zero-centred norms are stored with + 1 by the resident recipe), embeddings (Inkling
  normalises the embedding row, `embn`), the head (Inkling's softcap and unpadded vocabulary).
- Special layers: Flash-Next's per-layer n-gram memory, read from its own row store (`include/dmeng/rowstore.h`).
- The router function and activation, as far as `MoeView` covers them (above).
- The state layout and its save and restore.
- Run-ahead: `Qwen35::run_ahead_step` computes the next layer's attention and router on an approximate state without
  writing the state (`attn_linear_ro`) and returns its top picks; `set_option("run_ahead")` installs it as
  `Core::run_ahead`. It only issues reads. Between sub-stages it gives up once `Core::ra_stopped()` is true.

Sizes for scale: `qwen3_5_moe` is 2,301 lines (`qwen3_5_moe.cpp` 853, `prefill.cpp` 741, `verify.cpp` 388,
`qwen3_5_moe.h` 197, `attn_split.h` 122), `qwen4_exp` 2,197, `inkling2_loop.cpp` 2,809 plus 1,154 for its draft head.

### Exactness inside a family

The decode path, the batched prefill and the verify pass must compute each position the same way, bit for bit.
`qwen3_5_moe.h` and `qwen4_exp.h` do this by putting the per-position arithmetic in inline functions both paths call,
and by using kernels whose multi-position forms give the one-vector bits (`mv_multi`, `kernels_batch.h`, the GPU
split). The build sets `-ffp-contract=fast` (`DM_CONTRACT` in `CMakeLists.txt`); the token ids are defined with it.

## 5. The trained routers

Training is in [train/README.md](README.md): what a router reads, the loss, the data and the recipe, and the section
[A router for a new model](README.md#a-router-for-a-new-model) on adapting a trainer. Its step 5 adds the family to
`FEATURES` and `INDEX` in `train/export_routers.py`.

### From the trainer to the engine

| stage | file | made by |
|---|---|---|
| trainer export | `RUN_DIR/export/<model>_router_<variant>.npz` | the trainer |
| float16 copy | `..._fp16.npz` | `train/export_routers.py fp16` |
| published container | `routers/<form>_k<lag>[_h<hidden>].safetensors`: f16 matrices, f32 vectors, the router's description as metadata (`family`, `lag`, `targets`, `hidden`, `features`) | `train/export_routers.py container FAMILY MODEL_DIR FILE` |
| engine file | `.dmeng/router.<id>.q8.dmr1.<hash>.bin` (or shipped in `derived/`) | `ms_derive router DIR ID`, or the engine on first use (`derive_router`, `src/format/derive.cpp`) |

The engine file is a DMENGRES1 file: cfg lines `lag`, `layers` (Inkling: `apps`), `hidden`, `hidden_mlp`, `bits`,
`widths`; per target `t`, `t.emb_norm` (f32), `t.pre` (the rows of the linear map and of the MLP's first layer over the
first two input blocks, 8-bit), `t.lagm` (the same rows over the lag block, for `t >= lag`), `t.b_pre`, and for an MLP
router `t.m2`, `t.m2_b`. The 8-bit matrices use the same MLX affine quantiser as the in-memory weights, from the f16
values. `derive_router` writes Inkling's variant when the container's `family` is `inkling2_loop` and the layer variant
for any other family; `Routers::load` (`src/core/address.cpp`) reads either and refuses a file whose target count or
hidden size does not match the model. `derive_router` also reads an npz in place (Flash-Next's `routers_k4.npz`).

A new router file goes into the manifest's `routers[]` with its id and path, and into `defaults.routers` to be used by
default. `dmeng --routers FILE` takes an engine file directly.

### The lag

A router of lag `k` for target `t` reads `[rmsnorm(emb) * emb_norm, h_prev, h_lag]`: the token's `emb`, the previous
token's MoE input at `t`, and this token's MoE input at `t - k` (absent for `t < k`). At the token start the hook
computes the first two blocks of every router (`Routers::token_start`); the lag block of router `t` runs in step
`t - k`'s released-router fork-join (`Routers::router_rows`), and its names are issued then. The reads therefore have
the compute of `k` steps to land. The published routers use lag 2 for the 35B and Inkling 2 Mini and lag 4 for
Qwen3.8-Flash-Next; the trainers make lags 1 to 4 (Inkling's up to 16), and the engine takes the lag the file states.

### Where the engine needs the family's router inputs

Three things in the family must match what the trainer recorded, or the routers name the wrong experts (the output
stays exact; only the reads are wasted):

- `emb`: the vector passed to `core->token_start` and returned by `router_emb()`. The Qwen families pass the raw
  embedding row; Inkling passes the normalised embedding (`embn`). The manifest's router entry states it in
  `features.emb`.
- `h`: the `x` passed to `core->moe_step`, the MoE block's input (the post-attention norm's output in the 35B; the
  hyper-connection's mixed output in Flash-Next).
- The step numbering: `ModelInfo::steps` and `step_layer` must be the trainer's targets (layers, or Inkling's
  applications).

The trainer's probe checks the first two on the PyTorch side (`KNOWN_CHECK`, [train/README.md](README.md)). On the
engine side, a router's quality shows in its statistics: `dmeng` reports how many of the released top-k were among
the top 8, 12 and 16 names (`top_k_in_named8/12/16` in `bench/run.py`'s results).

## 6. Checks before trusting it

### What `exact` must mean before any speed number

In `exact` mode the generated tokens must not depend on the cache size, the routers, the run-ahead, the thread count or
timing, and must equal those of the same stored weights with every expert in memory. Concretely, before a speed
number is reported for a new model:

1. the tiny-model reference check passes (the engine against an independent implementation of the release);
2. the invariance check passes (logits and ids bit-identical across all of the above);
3. the batched prefill leaves the same bits as single steps (logits, recurrent state, KV), and so does verify;
4. on the real model, the engine agrees with an independent reference, every top-1 difference being a near tie;
5. every timed `exact` run's ids equal the reference run's (the `ids` column of `bench/run.py` reads `same`).

### Tiny models: `tests/tiny_all.sh`

Each family has a generator, `tests/<family>/make_tiny.py`: it writes a synthetic release in the real release's layout
(tensor names, fused layouts, dtypes), runs the repository's converter on it, adds a random router set as the weight
repo publishes it, and writes the manifest with `tests/tiny_manifest.py`. The tiny 35B has hidden 256, 8 layers and 64
experts. `tests/tiny_all.sh` then derives the engine files with `ms_derive`, lists them with their sha256 in the
manifest, and runs `tests/family_check.py` on every family. `family_check.py` never names a family: it reads what a
family supports from the engine's `capabilities` JSON and from the manifest, and a check a family cannot run must be
refused by the engine ("not supported for this family"). A variant is a family's tiny model built with other converter
settings and run on the checks the setting can change: `qwen3_5_moe_aff8` is the tiny 35B with 8-bit affine expert
records (`EXPERT_BITS=8`, format `aff8_g64`), in the default list beside the three families.

| check | what passing proves |
|---|---|
| reference | `tests/<family>/tiny_check.py`: the engine against transformers' model (the Qwen families) or the reference MLX model (Inkling), given exactly the engine's weights; the fp32 reference path within 1e-4 of the largest logit where the family has one; the speed path's argmax agreement. The 35B has no fp32 path: its I16 logits must be within 5% of the largest logit with 95% of the argmax equal, a bound a misread weight cannot meet |
| invariance | `exact` logits (300 positions) and greedy ids bit-identical with every expert held or few slots, 1 / 4 / 5 threads, router names, run-ahead, oracle replays, reads held in flight, spare memory on |
| prefill | `dmserve --check`: a batched prefill leaves the logits, fixed state and KV of single steps (CPU, sub-chunks, GPU share, few slots); dmeng's ids batched equal token by token |
| checkpoint | `dmserve --check-ckpt` and `dmeng --state-check`: a restored state continues as a cold computation |
| server | the server worker's greedy and sampled ids equal dmeng's |
| drafting | verify passes with rollbacks equal single steps; drafts never change the ids; a family without `has_verify` is refused everywhere |
| head | the screened head gives the full head's logits and ids for every sampler shape |
| config | `config.json` against the family's table (`manifest_dump --config-rules F`): every fixed field set to another value is refused at open with an error naming the field, its value and the family's; unknown fields open with a warning naming them and the same ids; the tiny config opens without a warning |
| presets, spare, files, caps, lock, cache, counters | settings resolve the same in dmeng, dmserve and the C API; engine files are checked against the manifest; the cache rules and counters hold |

The full list is in [tests/README.md](../tests/README.md). For a new family write `make_tiny.py` and `tiny_check.py`,
add the family to `tests/tiny_all.sh` (its python in `PY`, the default list `ALL`; a variant in `VFAM`, `VENV` and
`VONLY`) and to `tests/tiny_manifest.py`, and run `TORCH_PY=... tests/tiny_all.sh`. Give the tiny model the real model's
head counts and kernel-relevant widths (multiples of 256, as the 35B's generator does), so the batched and packed paths
run. `tests/fingerprint.py` records the logits and ids of eleven fixed runs; with `BASELINE=` a refactor can be checked
to move no bit.

### The real model

- `tests/prefill_check.sh MODEL_DIR`: the prefill check on the real weights (1,100 positions, across the attention
  kernels' 512-position switch).
- `build/dmeng --model MODEL_DIR --prompt-file IDS --n 64 --verify-check 32` (exit 3 on a difference), where the family
  has a verify pass.
- `build/dm_gate` for ids through the C API, to compare with `dmeng --out-ids`.
- An independent reference on the real model: `tests/<family>/compare_mlx.py` teacher-forces 60 tokens through dmeng
  and through a separate MLX runner and passes when every top-1 difference is a near tie (the runner's own top-2
  margin under 0.5). Only Inkling 2 Mini's runner is in this repository (`reference/inkling2_loop/mlx_run.py`, its
  script's default); the 35B's and Qwen3.8-Flash-Next's scripts take one passed with `--mlx-run`. For a new family
  write the same comparison against a transformers or MLX implementation of the release, run on the stored weights
  ([tests/README.md](../tests/README.md)).
- The stored weights against the release: the loss of the model as stored, measured in the trainer with the weights
  replaced stage by stage (`QUANT=1` in `train/router_qwen4_exp.py`, [train/README.md](README.md)).

### Measuring speed

`bench/run.py` runs a campaign: cells (`cache`, `routers`, `policy`, `approx`, or any flags) crossed with cache sizes,
prompts and repetitions, the loops nested so each cell's runs are spread through the campaign, every run through a
guard script (yours; none ships) under `/usr/bin/time -l`, one model process at a time. [bench/README.md](../bench/README.md)
has the flags and columns. The README's tables follow this protocol (`results/headline/table.py` prints the full tables
from the run records in `results/headline/runs_final/`; the README's are a shorter selection of them):

- base M4 MacBook Pro, 16 GB, internal SSD, plugged in; one `dmeng` process per run; greedy (`--temp 0`),
  `--ctx 16384`, `--mem mlock`, 8 compute threads, 4 reader threads; 400 generated tokens (160 for
  Qwen3.8-Flash-Next);
- every cell twice, the second time in reversed order, and the range of the two reported;
- the other processes' CPU is recorded for every run: a run whose other processes used more than one core on average
  (above 100%) is left out of the tables. `bench/run.py` itself redoes a run once above 150% (`--redo-others`) and marks
  a wall-clock figure above 50% with `!` (`--busy`);
- "on demand" is the same engine and cache size with no names and no run-ahead, the like-for-like comparison.

The counting build (`-DDM_COUNTERS=ON`) gives instructions and cycles of the useful work, which stay readable when the
machine is busy.

## 7. The phone app

The engine side needs nothing per model: the C API (`bindings/c/dmeng_c.cpp`) opens any family through
`resolve_model` and `make_model`, and `Package.swift` compiles the new family's sources with the rest (built for the
A16, without the SME kernels).

The model's weight repository needs phone profiles in its manifest:

- `phone` (at least `min_available_gb`, 5.0 GB, available at open) and `phone-small` (below it), each with its `parts`.
  `profiles.<p>.cache_slab` sizes the expert slab; the 35B's and Inkling's `phone-small` declare a footprint target
  measured on the device.
- `resident_q4`, the 4-bit in-memory weights the built-in `phone-small` profile uses: `ms_derive resident DIR --bits 4`
  (plain), or with `--from-calibrated FILE --out FILE` from a calibrated export (`train/q4c_qwen3_5_moe.py`,
  `train/q4c_inkling2_loop.py`). `derive_resident` has a 4-bit recipe for `qwen3_5_moe`, `inkling2_loop` and the qwen4 families only; a new
  family adds one.
- `embeddings.safetensors`, the embedding table alone (`ms_derive embeddings DIR --out FILE`), so the phone does not
  hold the bf16 resident file.

Qwen3.8-Flash-Next has only a `mac` profile, and the app does not offer it.

The app (`apps/ios/MovedStore/`) lists its two models by hand, and several places are two-way choices:

| file | what names the models |
|---|---|
| `ModelKind.swift` | the `ModelKind` cases, display name, credit, folder, Hub repository, prefix-cache folder, mode key, download sizes, speed estimates, `other` |
| `DmengChatEngine.swift` | `ManifestChoice.family` (kind to family string), `DmengLaunch.completeness` (Inkling has its own) |
| `TextCodec.swift` | the text front end by family: Qwen's Jinja template through swift-transformers, or Inkling's hand-written renderer (`InklingChatTemplate.swift`), stop ids and thinking tokens |
| `SelfCheck.swift`, `SettingsView.swift`, `Conversation.swift` | per-model test prompts, labels, the default model |
| `MovedStore.xcodeproj/project.pbxproj` | the build phase that bundles `python/convert/<family>/moved-store.json` as `manifests/<family>.json` |

A third model turns those two-way choices into switches. A model whose chat template swift-transformers renders
correctly can use the Qwen path of `TextCodec`; otherwise it needs its own renderer, checked against the release's
template.

## 8. Effort and fit

### Effort

- A fine-tune of a supported family: conversion, manifest, router training, checks. No engine code.
- A new architecture: a converter and gate (the 35B's are 381 and 122 lines), a family of roughly 2,200 to 2,800 lines
  in the existing ones, branches in `engine_cfg`, `cfg_keys` and `derive_resident`, a table of its `config.json` fields
  in `config_rules`, a tiny-model generator and an independent reference, router training, and the real-model reference
  comparison. The family's attention variants are most of the work: every one needs a decode form, a batched form with
  the same bits and, for drafting, a verify form with rollback.
- Router training compute ([train/README.md](README.md)): the 35B's full run used four 48 GB GPUs for about 21 hours
  for 20 variants (the four published ones alone need fewer GPUs); Flash-Next's used one 48 GB GPU with about 400 GB of
  host memory for 20.5M tokens.

### What makes a model a good or a bad fit

A token's speed is bounded by the bytes it reads from the drive and by its compute. The repository's numbers show the
read bound directly:

| model | expert records on the SSD | record | picks per token | bytes of one token's picks | Mac cache in the tables | share of the records cached |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | 18.1 GB | 1.77 MB | 40 layers x 8 | 566 MB | 5-8 GB | 28-44% |
| Inkling 2 Mini | 15.7 GB | 4.49 MB (NVFP4), 8.22 MB (MXFP8) | 48 applications x 8 | 1.84 GB, counting the loop's repeats | 6-9 GB | 38-57% |
| Qwen3.8-Flash-Next | 68.0 GB | 2.77 MB | 48 layers x 10 | 1.33 GB | 3.0 GB | 4.4% |

(Store size = layers x experts x record bytes from each manifest; picks = steps x top-k x record bytes.)

What a token reads is what is not cached: 20 to 270 MB on the Mac for the two smaller models, and for Flash-Next 692
MB in `exact` and 481-485 MB in `fast` at a 3.0 GB cache (README, Speed and Limits). Where reads dominate, speed is
close to drive rate / bytes per token:

- Flash-Next on the Mac, at the Mac's 3.4 GB/s (`results/cache-policy/POLICY.md`): 692 MB gives at most 4.9 tokens/s,
  and 4.3-4.4 is measured in `exact`; 481 MB gives at most 7.1, and 5.9-6.0 is measured in `fast`.
- The iPhone 15 Plus reads about 0.85 GB/s. The 35B's 210-310 MB per token in `exact` gives 2.7-4.0 tokens/s, and
  3.0-3.7 is measured; Inkling 2 Mini's 570 MB gives 1.5, and 1.4-1.5 is measured.

So, for a candidate model and machine:

- Bytes per token: steps x top-k x record bytes, less what the cache keeps. Small records at a given top-k mean fewer
  bytes per pick; a cache that holds a larger share of the records means fewer misses. Divide by the drive rate for the
  ceiling.
- Memory beside the cache: the in-memory weights (attention, shared experts, head: 2.09 GB for the 35B's 8-bit file,
  1.27 GB for Inkling's, 4.67 GB plus a 0.62 GB router file for Flash-Next's), the KV and recurrent state, and the
  prompt's scratch must fit with a useful cache in the machine's free memory. The cache is sized from the memory free
  at start.
- Lead: a lag-`k` router names a step's experts `k` steps early, so `k` steps of compute must cover a step's reads.
  Flash-Next uses lag 4 where the others use 2.
- `fast` mode helps most where many picks miss (small caches, slow drives): on the iPhone 15 Plus the 35B goes from
  3.0-3.7 to 5.0-6.4 tokens/s.

A model whose dense part does not fit beside a cache, or whose bytes per token over the drive rate is far from the
speed wanted, is a poor fit whatever the routers do.

## 9. Checklist

The files a new family touches, in the order of the steps above (`F` is the family string, the release's `model_type`):

| # | file | change |
|---|---|---|
| 1 | `python/convert/F/convert.py` | release to `store/layer_XX.bin`, `store/meta.json`, `resident.safetensors`, small files |
| 2 | `python/convert/F/check.py` | the gate: independent re-quantisation or byte equality, layout controls, padding |
| 3 | `include/dmeng/kernels.h`, `weights.h`, `src/core/kernels.cpp`, `kernels_batch.cpp`, `moe_chunk.cpp`, `store.cpp` | only for a record format the engine lacks; `ExpertFormat::mats` (`store.cpp`) must set the bias views for an affine format |
| 4 | `python/convert/F/moved-store.json` (or a `manifest.py` that writes it) | geometry, formats, parts, routers, derived files, `resident.q8_rule`, profiles |
| 5 | `src/format/manifest.cpp`, `src/format/config_check.cpp` | a branch in `Manifest::engine_cfg` and a key list in `cfg_keys`; the family's table of `config.json` fields in `config_rules` (read / fixed / free, printed by `manifest_dump --config-rules F`) |
| 6 | `src/format/derive.cpp` | `resident_F` (8-bit, and 4-bit for phones) and its dispatch in `derive_resident` |
| 7 | `python/convert/published_defaults.py` | run it: regenerates `src/core/published_defaults.inc` |
| 8 | `src/models/F/F.h`, `F.cpp` | the `Model` subclass: load, bind, state, step, head, options, run-ahead, `make_F()` |
| 9 | `src/models/F/prefill.cpp`, `verify.cpp` | the batched prompt pass and the verify pass, bit-identical to steps |
| 10 | `src/core/core.h`, `moe.cpp`, `moe_chunk.cpp` | only for a router rule or activation `MoeView` lacks |
| 11 | `src/models/registry.cpp` | declare `make_F` and dispatch on `F` in `make_model` |
| 12 | `CMakeLists.txt` | the family's sources in `dmengcore` |
| 13 | `train/router_F.py` | the router trainer, from the closest existing one ([train/README.md](README.md)) |
| 14 | `train/export_routers.py` | `FEATURES[F]` and `INDEX[F]` |
| 15 | `python/serve/F/chat_format.py` | only if `python/serve/generic/` does not render the release's template exactly |
| 16 | `python/run.py` | `F` in `FAMILIES` (for `--family`) |
| 17 | `tests/F/make_tiny.py`, `tests/F/tiny_check.py` | the tiny release and the independent reference |
| 18 | `tests/tiny_manifest.py`, `tests/tiny_all.sh` | the geometry branch; the family's python and default list |
| 19 | `tests/F/compare_*.py` | the real model against an independent reference |
| 20 | `bench/prompts/F/` | `pitt.ids`, `code.ids` in the model's tokenizer (and chat template for `code`) |
| 21 | `python/fetch.py` | a short name for the weight repository, if wanted |
| 22 | `apps/ios/MovedStore/` | `ModelKind`, `ManifestChoice.family`, `TextCodec`, the manifest bundling phase (phones only) |
| 23 | `README.md`, `docs/MANIFEST-PRESETS.md` | the model's rows, measured as in section 6 |
