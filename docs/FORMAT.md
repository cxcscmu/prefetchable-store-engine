# The moved-store format

The layout of a weight folder the engine runs (format version 1), and of the files the engine derives from it. The
code that reads it is `src/format/` (`manifest.cpp` the manifest, `files.cpp` the safetensors, npz and DMENGRES1
readers and writer, `derive.cpp` and `quant.cpp` the derived files) and `src/core/store.cpp` (the expert records).
`tools/manifest_dump` prints and checks a folder against its manifest; `tools/ms_derive` makes the derived files.
Where this document and the code disagree, the code is right.

All integers in binary files are little-endian. "Row-major" means the last dimension is contiguous. A matrix
`[rows, cols]` has `rows` outputs and `cols` inputs; quantisation groups run along a row (the input dimension).

## 1. Folder layout

```
<model folder>/
  moved-store.json          the manifest (section 2): the file the engine opens first
  config.json, generation_config.json, chat_template.jinja, tokenizer.json, tokenizer_config.json, ...
                            copied from the release as released
  LICENSE, README.md        the release's licence (Inkling 2 Mini also NOTICE.md); the model card
  sha256.txt                optional: file hashes for `shasum -a 256 -c`
  resident.safetensors      every non-expert tensor of the text model, as released (bf16; Inkling 2 Mini also f32)
  store/meta.json           the converter's own description of the records (the manifest repeats what the engine needs)
  store/layer_XX.bin        the routed experts of physical layer XX (section 3)
  routers/<id>.safetensors  early routers in the router container (section 4)
  ngram/part_XX.bin         Qwen3.8-Flash-Next and Qwen4-35B-A3B: the n-gram table (section 5)
  ngram4/part_XX.bin        optional, Qwen4-35B-A3B: the same table in 4-bit rows, a declared variant (section 5)
  store_c3/layer_XX.bin     optional: the experts again, codes from another quantiser, a declared variant (section 3)
  mtp.safetensors           Inkling 2 Mini only: the release's draft head (section 5)
  embeddings.safetensors    optional: the embedding table alone (section 6.6)
  derived/                  optional: engine-ready files shipped with the folder (section 6)
  .dmeng/                   the engine's cache folder, made on first use (section 6.1)
```

- Expert files are `store/layer_{L:02d}.bin`, one per physical layer. A layer that runs more than once per token
  (Inkling 2 Mini's loop) has one file.
- Every weight, configuration, tokenizer and licence file is listed in the manifest's `parts`, with its size and sha256
  (`sha256.txt`, where a folder has one, is not listed; nor is anything in `.dmeng/`).
- A profile may name its own expert files for some layers (section 2.1, `profiles.<name>.experts`), or select a declared
  variant (another layer folder, `experts.variants`; the n-gram table in another row format, `extras.ngram.variants`);
  the folder's files stay as they are.

## 2. The manifest: `moved-store.json`

A JSON object. Unknown keys are ignored. The engine refuses a manifest whose `format` is not `"moved-store"` or whose
`format_version` major number is not 1. `src/format/manifest.h` is the reader; the three published manifests are in
`python/convert/<family>/moved-store.json`.

### 2.1 Keys

What the engine reads (`Manifest::load`, `Manifest::engine_cfg`, `derive_resident`, `src/core/presets.cpp`):

| key | contents |
|---|---|
| `format` | `"moved-store"` |
| `format_version` | `"1.0"` |
| `family` | the engine family: `qwen3_5_moe`, `inkling2_loop` or `qwen4_exp` |
| `name` | the folder's name (also names the fallback cache folder, section 6.1) |
| `parts[]` | every file: `path` (relative to the folder), `bytes`, `sha256`, `role`, `precision` (section 2.2), `optional` (true: the engine runs without it) |
| `model.hidden`, `model.vocab` | hidden size; vocabulary size of the head (`vocab_unpadded` when the head is padded) |
| `model.physical_layers` | layers with their own weights |
| `model.steps` | MoE applications per token (default `physical_layers`); with `step_layer` (the physical layer of each step) and `step_pass` (the loop pass of each step, -1 outside the loop) for a model that runs a layer more than once. Inkling 2 Mini: 48 steps over 24 layers |
| `model.layer_types` | one letter per physical layer, defined by the family: `L` linear attention (Gated DeltaNet), `F` full attention, `S` sliding-window attention, `G` global attention, `Q` sparse attention |
| `model.embedding` | `file`, `tensor`, `dtype`: where the embedding rows are; the engine reads one row per token from that file at the offset its safetensors header gives |
| `experts.layer_file` | `"store/layer_{L:02d}.bin"` |
| `experts.experts_per_layer`, `experts.top_k` | routed experts per layer; experts the released router picks per token |
| `experts.page` | 16384: every record is a whole number of pages |
| `experts.router` | the released router's rule: `softmax_topk_renorm` (Qwen families) or `sigmoid_bias_topk_scaled` (Inkling 2 Mini) |
| `experts.route_scale` | the factor on the routing weights after renormalising (Inkling 2 Mini 8.0) |
| `experts.activation` | `swiglu`, or `softcap_swiglu` with `experts.activation_caps` `{gate, up}` (Inkling 2 Mini: 4.0, 25.0) |
| `experts.layer_format` | one record format id for every layer, or a list of one id per physical layer |
| `experts.formats` | the record layouts by id (section 2.3) |
| `experts.quantizer` | optional: the rule that made the codes of `layer_file`'s records: `minmax` (absent: the converters' per-group min/max affine rule, which `check.py` re-derives bit for bit) or another rule's name (`c3`: importance-weighted least squares with error feedback). Descriptive for the engine, which decodes every affine record as `code x scale + bias`; `check.py` validates a store of another rule structurally (section 3) |
| `experts.variants` | optional: other layer folders of the same experts, by id: `layer_file` (`"store_c3/layer_{L:02d}.bin"`), `format` (a record format id of `experts.formats`; default `layer_format`'s: the records byte-compatible with the folder's), `quantizer`, `meta` (the folder's meta.json). Every file is a part (`optional` true). Read only by a profile that selects it (`profiles.<name>.experts.variant`) |
| `experts.lite` | optional: light copies of every expert for fast mode's mix rule (MANIFEST-PRESETS.md, `approx:mix`): `format` (an `affine` 4-bit group-64 id of `experts.formats`) and `layer_file` (`"store_lite/layer_{L:02d}.bin"`, one file per physical layer, records as in section 3); the files are parts (role `experts`, `optional`). Exact mode never reads them |
| `resident.file` | default `resident.safetensors` |
| `resident.q8_rule` | how the engine makes its 8-bit in-memory weights (section 6.3): `quantiser` `mlx_affine`, `bits` 8, `group` 64, `input_cast` `f16` or `bf16`. Anything else is refused |
| `routers[]` | the early routers (section 4): `id`, `path`, `form` (`mlp` or `linear`), `lag`, `hidden` (0 or absent for linear), `index` (`layer` or `application`), `targets` (must equal `model.steps`), `default` (exactly one true when the list is not empty) |
| `cross_token_routers[]` | Inkling 2 Mini: the cross-token routers (section 4.2): `id` and `path` (`source_app`, `targets` and the rest are descriptive; the file carries what the engine needs) |
| `extras.ngram` | Qwen3.8-Flash-Next and Qwen4-35B-A3B: the n-gram table (section 5): `files`, `parts`, `rows`, `rows_per_part`, `dim`, `bytes_per_row`, `precision` (`int8_row_ngram`, the default; `fp8_e4m3_rows` with `scale` for rows copied from an FP8 release; `aff4_row_ngram` for 4-bit rows); `variants`: the same table in other row formats, by id, each an object of the keys above that differ (`files`, `precision`, `bytes_per_row`, ...) and `meta`, every file a part (`optional` true); read only by a profile that selects it (`profiles.<name>.ngram`) |
| `derived[]` | engine-ready files (section 6): `id`, `from` (the source parts), `engine_format` (`dmres1`, `dmr1` or `safetensors`), `sha256`, `bytes`, `path` when the folder ships the file |
| `profiles.<name>.experts` | optional, per profile: `layer_format` (one id per physical layer) and `layer_files` (`{"20": "store_nv4/layer_20.bin", ...}`) replace the folder's for that profile; `variant`: an `experts.variants` id whose files replace the folder's for every layer (before `layer_files`, which may then name single layers) |
| `profiles.<name>.ngram` | optional: an `extras.ngram.variants` id whose keys replace `extras.ngram`'s for that profile (Qwen4-35B-A3B's `phone-small`: `aff4`, the 4-bit rows) |
| `modes`, `profiles`, `defaults`, `prefill`, `drafting` | the run settings: [MANIFEST-PRESETS.md](MANIFEST-PRESETS.md) |

The other keys are descriptive and not read by the engine: `source` (the release's repository, revision and licence),
`converter`, `complete`, `pending`, `unknown`, `generated`, `layout`, `notes`, `legacy` (files kept for older tools),
`model.layer_type_letters`, `experts.shared_expert`, `experts.router_rule`, `experts.activation_rule`, the descriptive
fields of a record format (`code_packing`, `scale_dtype`, `bias_dtype`, `dequant`, `code_dtype`, `global_scale`),
`routers[].features`, `routers[].dtypes`, `routers[].training`, the rest of `resident.q8_rule`, `extras.draft_head`,
and per part `local`, `note`, `check`, `size_from`, `tensor`, `derived_id`, `experimental`.

Part roles: `experts`, `resident`, `embedding`, `router`, `extra`, `draft_head`, `derived`, `meta`, `config`,
`tokenizer`, `chat_template`, `license`, `card`, `results`, `legacy`.

`manifest_validate` (run by `manifest_dump DIR --check`) checks: `layer_format` and `layer_types` have one entry per
physical layer and `step_layer` one per step; every record format's `record_bytes` is a whole number of pages; every
matrix's codes, scales and biases and the trailer lie inside `record_bytes_used`; every `layer_format` id is defined;
every router's `path` is a part and its `targets` equal `steps`; exactly one default router; every `derived[].from` is
a part; every layer file is a part whose `bytes` equal `experts_per_layer x record_bytes`; every variant's layer file
likewise (its format defined) and every n-gram variant's part file a part of `rows x bytes_per_row`, its precision known;
every profile's `experts.variant` and `ngram` name a declared variant.

How a profile's selection is applied (`Manifest::apply_profile_experts`, `Manifest::apply_profile_ngram`, run by
`resolve_model` and by `manifest_dump --profile`): when every file of the variant is in the folder, the engine reads them
for that profile and says so on stderr (`dmeng: profile mac: experts from store_c3/... (variant c3, ...)`); when none is,
the folder's own files are read (one stderr line: the variant is absent), so a folder downloaded for one profile still
opens under another; when only some are, the open is refused. The engine's derived files (section 6) are the folder's
whatever a profile selects: a variant changes which part files are read, not the in-memory weights. A profile's `parts`
list the selected variant's files in place of the folder's own (`python/convert/variants.py`, which also edits a
folder's manifest to declare and select variants; `python/fetch.py --experts ID --ngram ID`).

### 2.2 Precision ids

`parts[].precision`:

| id | meaning |
|---|---|
| `bf16`, `f16`, `f32` | a safetensors or npz file of that dtype |
| `bf16+f32`, `f16+f32` | a safetensors file holding tensors of both dtypes (Inkling 2 Mini's resident file; router containers: f16 matrices, f32 vectors) |
| `aff4_g64`, `aff8_g64`, `fp8_b128`, `nvfp4_g16`, `mxfp8_g32` | an expert layer file in that record format (section 2.3) |
| `int8_row_ngram`, `fp8_e4m3_rows`, `aff4_row_ngram` | an n-gram part (section 5) |
| `dmres1`, `dmr1` | an engine-ready DMENGRES1 file (section 6.2) |
| `text` | JSON, Jinja, Markdown, plain text |

### 2.3 Expert record layouts

One record holds one expert: all of its matrices, each as codes then scales (then biases), at the offsets the format
entry lists. The engine computes from the record bytes as read (`ExpertFormat` in `include/dmeng/store.h`,
`ExpertFormat::mats` in `src/core/store.cpp`). A format entry:

| key | meaning |
|---|---|
| `kind` | `affine`, `nvfp4`, `mxfp8` or `fp8_block` |
| `bits`, `group` | code width; elements per scale, along a row (`fp8_block`: the side of the square block a scale covers) |
| `scale_dtype` | `fp8_block`: `bfloat16` (default) or `float32`, as the release stores its scales |
| `record_bytes` | the record's size on the drive: a whole number of pages (16,384 bytes), zero-padded |
| `record_bytes_used` | the bytes before the padding (default `record_bytes`) |
| `align` | the alignment of fields inside a record (64 for Inkling 2 Mini's formats; informational) |
| `matrices[]` | in record order: `name`, `shape` `[rows, cols]`, byte offsets `codes`, `scales`, `biases` (affine only), and `interleave: "gate_up_rows"` for a fused gate and up matrix |
| `trailer.offset` | NVFP4: the offset of the 16-byte trailer |

Matrix names: `gate`, `up`, `down` (three matrices), or `gate_up` and `down`. A fused `gate_up` matrix has `2I` rows,
row `2j` is gate row `j` and row `2j + 1` is up row `j`.

**`affine` (id `aff4_g64`)**: MLX's affine 4-bit format, group 64.

- codes: `uint8 [rows, cols / 2]`, two per byte, element `2j` in the low nibble of byte `j` (the same bytes as MLX's 8
  codes per little-endian `uint32`, element `i` at bits `4i`);
- scales, biases: `f16 [rows, cols / 64]`;
- `w = code x scale + bias` for the group's scale and bias.

**`affine`, 8-bit (id `aff8_g64`)**: as `aff4_g64` with one code per byte (element `j` in byte `j`), `scale = (max - min) / 255`
(the 35B's converter with `EXPERT_BITS=8`).

**`fp8_block` (id `fp8_b128`)**: an FP8 release's expert bytes as released (Qwen/Qwen3.6-35B-A3B-FP8,
Qwen/Qwen4-35B-A3B-FP8), blocks of 128 x 128.

- codes: FP8 E4M3 (`e4m3fn`), `uint8 [rows, cols]`, row-major (the release's `weight`, F8_E4M3);
- scales: `[rows / 128, cols / 128]`, row-major, one per 128 x 128 block (the release's `weight_scale_inv`): `bfloat16`
  (Qwen3.6-35B-A3B-FP8) or `float32` (Qwen4-35B-A3B-FP8; `scale_dtype`); each matrix's field has room for fp32 scales whatever the dtype;
- no biases; every field starts on a 64-byte boundary; rows and cols are multiples of 128;
- `w = e4m3 x scale[row / 128, col / 128]` in float32, as transformers' fine-grained FP8 dequantises it (`weight` x
  `weight_scale_inv`, then cast to the scales' dtype; the engine keeps the fp32 product). The kernels (`mv_fp8b`,
  `mv_fp8b_multi`) give exactly that product as the weight (`tests/kernels/fp8b_check.cpp`, and the tiny model's check C).

**`nvfp4` (id `nvfp4_g16`)**: the release's NVFP4 bytes, group 16.

- codes: FP4 E2M1, `uint8 [rows, cols / 2]`, element `2j` in the low nibble of byte `j`. The 16 code values are
  0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives (bit 3 is the sign);
- scales: FP8 E4M3 (`e4m3fn`), `uint8 [rows, cols / 16]`;
- trailer: `f32 [4]` = `[gate_up amax, down amax, gate_up denominator, down denominator]`;
- per matrix, in float32: `global = amax x (6 x 448 / denominator)`, `w = e2m1 x e4m3 x global / (6 x 448)`
  (`nv_gmul` in `src/core/store.cpp`).

**`mxfp8` (id `mxfp8_g32`)**: the release's MXFP8 bytes, group 32.

- codes: FP8 E4M3 (`e4m3fn`), `uint8 [rows, cols]`;
- scales: E8M0, `uint8 [rows, cols / 32]`, the scale is `2^(s - 127)`;
- `w = e4m3 x 2^(s - 127)`.

The published layouts:

| model | format | record bytes (used) | matrices | offsets (codes / scales / biases) |
|---|---|---|---|---|
| Qwen3.6-35B-A3B | `aff4_g64` | 1,769,472 (all) | gate [512, 2048], up [512, 2048], down [2048, 512] | gate 0 / 524,288 / 557,056; up 589,824 / 1,114,112 / 1,146,880; down 1,179,648 / 1,703,936 / 1,736,704 |
| Qwen3.6-35B-A3B (`EXPERT_BITS=8`) | `aff8_g64` | 3,342,336 (all) | as above | gate 0 / 1,048,576 / 1,081,344; up 1,114,112 / 2,162,688 / 2,195,456; down 2,228,224 / 3,276,800 / 3,309,568 |
| Qwen3.6-35B-A3B-FP8 | `fp8_b128` | 3,162,112 (3,146,496) | as above | gate 0 / 1,048,576; up 1,048,832 / 2,097,408; down 2,097,664 / 3,146,240 (bf16 scales: 128 B of each 256 B field used) |
| Qwen3.8-Flash-Next | `aff4_g64` | 2,768,896 (all) | gate [640, 2560], up [640, 2560], down [2560, 640] | gate 0 / 819,200 / 870,400; up 921,600 / 1,740,800 / 1,792,000; down 1,843,200 / 2,662,400 / 2,713,600 |
| Inkling 2 Mini, layers 0-19 | `nvfp4_g16` | 4,489,216 (4,478,992) | gate_up [2304, 2304] interleaved, down [2304, 1152] | gate_up 0 / 2,654,208; down 2,985,984 / 4,313,088; trailer at 4,478,976 |
| Inkling 2 Mini, layers 20-23 | `mxfp8_g32` | 8,224,768 (8,211,456) | gate_up [2304, 2304] interleaved, down [2304, 1152] | gate_up 0 / 5,308,416; down 5,474,304 / 8,128,512 |

Inkling 2 Mini's `phone-small` profile reads layers 20-23 from `store_nv4/layer_XX.bin`: the same experts rewritten as
`nvfp4_g16` records (`python/derive/ink_mx_to_nv.py`), so every layer has one record size.

Adding a record format is described in [train/NEW-MODEL.md](../train/NEW-MODEL.md), section 2.

## 3. Expert layer files

`store/layer_XX.bin` holds the `experts_per_layer` records of physical layer `XX` back to back, in expert-id order:
expert `e` starts at byte `e x record_bytes`. There is no header. The file's size is
`experts_per_layer x record_bytes`. Because each record is a whole number of 16 KB pages and starts on a page boundary, a
record can be read straight into page-aligned memory, in 16 KB-aligned pieces spread over the reader threads, and
the slots of the engine's expert cache are whole pages.

The converters in `python/convert/<family>/` write these files and `store/meta.json`; their `check.py` dequantises a
record against the release's weights.

A variant layer folder (`experts.variants`, e.g. `store_c3/`) holds the same experts in records of the same format, size
and offsets, its own `meta.json` beside them (`quantizer`, `quantizer_rule`). Its codes may come from a rule other than
min/max (Qwen4-35B-A3B's `store_c3/`: per group of 64, the scale and bias fitted by importance-weighted least squares
with GPTQ-style error feedback along the row; written by the evaluation job, not by this repository), so re-quantising
the bf16 weights does not reproduce them: `python/convert/qwen4_exp/check.py --store store_c3 --quantizer c3` validates
such a store structurally instead (the record layout equal to `store/meta.json`'s, every layer file of the right size,
padding zero and every scale and bias finite, the first and last records populated, and an expert's dequantised weights
within a relative RMS tolerance of bf16, beside the min/max rule's error on the same matrix, with layout controls).

## 4. Router files

The weight folder ships routers in one container; the engine derives its own file from it (section 6.4).

### 4.1 In-token routers: `routers/<form>_k<lag>[_h<hidden>].safetensors`

One router per target step `t` (`index: layer`: a layer; `index: application`: one MoE application of a looped model),
on the input

    x = [ rmsnorm(emb) * emb_norm.weight , h_prev , h_lag ]        (h_lag absent for t < lag)
    z = lin.weight @ x + lin.bias  [ + mlp.2.weight @ gelu(mlp.0.weight @ x + mlp.0.bias) + mlp.2.bias ]

The experts the router names for step `t` are the top of `z`. The RMSNorm epsilon is 1.1920929e-07; gelu is the exact
(erf) form. `h_prev` is the MoE block input at step `t` of the previous token (zero at position 0); `h_lag` is the MoE
block input at step `t - lag` of this token. What `emb` and `h` are, per family:

| family | `emb` | `h` |
|---|---|---|
| `qwen3_5_moe` | the token's embedding row (bf16 widened to f32) | the MoE block input (the `post_attention_layernorm` output) |
| `inkling2_loop` | `embed_norm(embedding row)`; the router normalises it again with its own weight | the MoE block input of the application |
| `qwen4_exp` | the token's embedding row | the MLP hyper-connection's mixed output (the MoE block input) |

The container is a safetensors file:

- tensors per target `t`: `<t>.emb_norm.weight` `f32 [H]`; `<t>.lin.weight` `f16 [NE, 2H]` (`[NE, 3H]` for `t >= lag`);
  `<t>.lin.bias` `f32 [NE]`; for `form: mlp` also `<t>.mlp.0.weight` `f16 [hidden, 2H or 3H]`, `<t>.mlp.0.bias`
  `f32 [hidden]`, `<t>.mlp.2.weight` `f16 [NE, hidden]`, `<t>.mlp.2.bias` `f32 [NE]`;
- `__metadata__` (strings; values that are not strings are JSON text): `format` `"moved-store-router"`,
  `format_version`, `family`, `id`, `form`, `lag`, `hidden`, `index`, `targets`, `features`, `dtypes`, and the
  provenance of the conversion: `source` (the trainer's export), `source_sha256`, `source_meta` (the export's own keys)
  and, where recorded, `run` and `variant`. The engine reads `family`, `lag`, `hidden`, `targets`, and for Inkling 2
  Mini `run`, `variant` and `source`, which its engine file repeats.

`train/export_routers.py container` writes it from a trainer's export. Qwen3.8-Flash-Next's folder ships its router as
the trainer's npz (`routers_k4.npz`: f32, the same tensor names plus an int64 `__lag__`); the engine reads that npz in
place and casts its matrices to f16 before quantising them.

### 4.2 Cross-token routers: `routers/xtok_s<S>_h<hidden>.safetensors`

Inkling 2 Mini only. After source step `S` of token `t`, the router of target step `a < S` names token `t + 1`'s
experts at step `a`, on `x = [h_t@S, h_t@a]` (both MoE block inputs of token `t`), with the same `z` as above. Tensors
per target index `i`: `<i>.lin.weight` `f16 [NE, 2H]`, `<i>.lin.bias`, `<i>.mlp.0.weight`, `<i>.mlp.0.bias`,
`<i>.mlp.2.weight`, `<i>.mlp.2.bias` (no `emb_norm`). Metadata as in 4.1 with `form` `"xtok"`, `lag` `"-1"`,
`source_app` `S`, and `targets` the list of target steps. They are listed under the manifest's `cross_token_routers`,
not `routers`, because their targets are not all the steps.

## 5. Extra parts

**N-gram table (Qwen3.8-Flash-Next, required).** `extras.ngram`: `files` `"ngram/part_{P:02d}.bin"`, `parts` 16, `rows`
320,001,536 in all, `rows_per_part` 20,000,096, `dim` 160, `bytes_per_row` 162. A row is an `f16` scale (2 bytes)
followed by `int8` codes `[dim]`; the value is `code x scale`. Row ids come from the model's n-gram hash of the token and
its two predecessors over the concatenated parts; the hash constants are tensors of `resident.safetensors`
(`...ple.ple_embedding.*`), which the engine copies into its resident file and compares with its own. `ngram/meta.json`
is the converter's description. The model reads 16 rows per token, at the one layer `ple_layer_ids` names.
Qwen4-35B-A3B: the same table at `dim` 128 (`bytes_per_row` 130, 10,000,224 rows per part). From its FP8 release
(Qwen/Qwen4-35B-A3B-FP8, which stores the table as F8_E4M3 with one bf16 `weight_scale` for the whole table) the rows are
copied as released: `precision` `fp8_e4m3_rows`, `bytes_per_row` = `dim` (E4M3 codes only), `scale` the table's scale (a
JSON number, exactly the bf16 value; `ngram/meta.json` also gives its bits). The value is `bf16(e4m3 x scale)`: the
product rounded to bf16, ties to even, as transformers' `FP8Embedding` computes it in the release's dtype
(`rows.to(bf16) * weight_scale`; `fp8b_check --ngram` and the tiny model's check G compare every row, bit for bit).

**4-bit n-gram rows (Qwen4-35B-A3B, optional).** `ngram4/part_{P:02d}.bin`, 16 parts with the rows of `ngram/` in the same
order and count, described by `ngram4/meta.json`; declared as `extras.ngram.variants.aff4` (`precision`
`aff4_row_ngram`, `bytes_per_row` = 4 + `dim` / 2: 68 at `dim` 128) and read by the profiles that select it (the published
manifest: `phone-small`). A row is an `f16` scale, an `f16` bias, then `dim` / 2 bytes of 4-bit codes, element `2j` in the
low nibble of byte `j`; the value is `code x scale + bias` in float32 (the product is exact: `aff4_row`, `fp8b_check
--ngram4`). The quantiser, per row from the bf16 release (`python/convert/qwen4_exp/convert.py` with `NGRAM4=1`, the same
rule as the evaluation job that wrote the published files): `scale = f16((max - min) / 15)`, `bias = f16(min)`,
`code = clamp(round_half_even((x - bias) / scale), 0, 15)` in float32 with the f16 values, every code 0 where the scale
is 0. The engine reads `meta.json`'s keys `dim`, `bytes_per_row`, `rows`, `rows_per_part`, `parts` through the manifest
entry; `python/convert/variants.py` takes the row format from `precision`, else from `dtype` `uint4` with 4 + `dim` / 2
bytes per row (the evaluation job's file has no `precision` key).

**Draft head (Inkling 2 Mini, optional).** `mtp.safetensors`, the release's draft head, bf16, as released. The engine
reads it from the folder by that name.

## 6. Derived files

The engine runs from files it derives in C++ from the shipped parts: the in-memory weights (`resident_q8`, the
4-bit `resident_q4` for memory-limited phones, and the mixed `resident_q4m` that a profile's `fast` mode may read) and
the router files. `src/format/derive.h` makes them; `ms_derive`
runs the same code from the command line. Each has an entry in the manifest's `derived[]` whose `sha256` is that of
the whole file a correct derivation writes; a file that does not match is not used.

### 6.1 Where they are

- Cache folder: `<model folder>/.dmeng/`. If the model folder is not writable (a read-only download), the engine uses
  `${XDG_CACHE_HOME:-~/.cache}/dmeng/<manifest name>-<first 12 hex digits of the manifest's sha256>/`. A caller can
  name another folder (an app's own folder; `derived_dir` of `resolve_model`).
- Name: `<derived id>.<engine format>.<first 12 hex digits of the sha256 of from[0]>.bin`, for example
  `resident_q8.dmres1.a603e898ddee.bin` or `router.mlp_k2_h512.q8.dmr1.e15ecf260979.bin`. A changed source gives a new
  name.
- A folder may ship engine-ready files under `derived/` with the same names (or at the entry's `path`); the engine looks
  there first, then in the cache folder, and derives what is missing into the cache folder. The order for routers is
  in [MANIFEST-PRESETS.md](MANIFEST-PRESETS.md), "How an id becomes a file".
- Before a file is used its size and sha256 are checked against the entry, once per version of the file: the result is
  kept in `<cache folder>/checked/<name>.sha256` (size, modification time, hash).

### 6.2 The DMENGRES1 container

Every engine-ready file (`dmres1` and `dmr1`) is one container (`DmWriter` and `DmFile` in `src/format/files.h`):

- bytes `[0, 1,048,576)`: a text header, zero-padded to that size. Its lines:

      DMENGRES1 1048576
      cfg <key> <value>                                      (any number, in order)
      t <name> <dtype> <offset> <nbytes> <ndim> <d0> <d1> ...  (one per tensor)
      end

- the tensor data from byte 1,048,576 on: tensor `t` at `1,048,576 + offset`, `nbytes` long, every offset a multiple of
  16,384 (zero padding between tensors), in the order of the `t` lines.
- dtypes: `u8`, `f16`, `bf16`, `f32`, `i64`. An affine matrix `NAME` is three tensors: `NAME.q` (8-bit codes,
  `u8 [rows, cols]`) or `NAME.q4` (4-bit codes, `u8 [rows, cols / 2]`, element `2j` in the low nibble), and `NAME.s`,
  `NAME.b` (`f16 [rows, cols / 64]` scales and biases). In a Qwen-family router file with `cfg bits 4`, 4-bit codes are
  named `NAME.q`.

The writer reserves the header region, writes the tensors, then writes the header and renames `FILE.tmp` to `FILE`.

### 6.3 In-memory weights: `resident_q8`, `resident_q4` and `resident_q4m`

From `resident.safetensors` (`derive_resident` in `src/format/derive.cpp`):

- `cfg` lines: the family's configuration, built from the manifest, `config.json` and the offset of the embedding
  tensor in its file (`Manifest::engine_cfg`; `manifest_dump DIR` prints them). A 4-bit file adds `cfg resident_bits 4`;
  a mixed file adds `cfg resident_keep_8bit <entries>` after it (the rule's list, comma-separated); an Inkling 2 Mini
  file adds `cfg fp16_inexact 0`.
- tensors named `<layer>.<name>` (`0.qkv`, `3.q`, ...) and model-wide names (`head`, `norm`, ...): the family's
  recipe in `derive.cpp`. The large linears become affine matrices (`NAME.q` / `.s` / `.b`; `NAME.q4` at 4 bits);
  the released router, the small gates and the matrices the rule leaves out stay bf16; norms, convolution weights and
  other vectors are f32 (a zero-centred norm stored as `weight + 1`). The embedding is not copied: one row per token is
  read from the manifest's embedding file.
- which matrices are quantised: Qwen families, every 2-D linear with at least 64 outputs and inputs divisible by 64,
  except the released router (`mlp.gate`), `mlp.shared_expert_gate`, `linear_attn.in_proj_a` and `in_proj_b` (and for
  Qwen3.8-Flash-Next the hyper-connections' `block_inject_weight`); Inkling 2 Mini, the six attention projections of
  every layer and the output head.

The quantiser is MLX's affine quantiser, reproduced bit for bit (`src/format/quant.h`): per group of 64 along a row,
in float32, from the weight cast to f16 (`input_cast` `f16`, Qwen families; stored scales and biases f16) or as bf16
(`input_cast` `bf16`, Inkling 2 Mini; scales and biases rounded to bf16, then widened to f16, which must be exact).
`resident_q4` (Qwen3.6-35B-A3B and Inkling 2 Mini) is the same file with the same matrices at 4 bits; the published ones are made from a calibrated 4-bit
export (`ms_derive resident DIR --bits 4 --from-calibrated FILE`, [train/README.md](../train/README.md)) and are
shipped under `derived/`, since the engine does not make them on its own.

`resident_q4m` (Qwen4-35B-A3B) is the mixed file: the same tensors in the same order as `resident_q4`, except that the
matrices the manifest's `resident.mixed_rule` names stay at 8 bits, their codes, scales and biases (`NAME.q` / `.s` /
`.b`) exactly as in `resident_q8`. The rule is data: `keep_8bit`, a list of matrix-name suffixes, a matrix (its name
without `.q` / `.q4`, such as `12.ahc_d`, `3.o` or `head`) being kept when its name equals an entry or ends with `.` and
an entry; an entry that names no matrix is refused. Qwen4-35B-A3B declares
`["ahc_d", "ahc_u", "mhc_d", "mhc_u", "fhc_d", "fhc_u", "o", "head"]`: the hyper-connection mixers, attention out and the output head (measured in its manifest's
`resident.mixed_rule.calibration`). The loader takes `NAME.q4` where present, else `NAME.q`, per matrix, so a mixed file
needs no other engine change. Two ways make it:

- `ms_derive resident DIR --mixed` from `resident.safetensors` (with `--from-calibrated FILE --out FILE`, the 4-bit
  matrices from a calibrated export; its entries for the kept matrices are left unused);
- `ms_derive resident-mixed DIR [--q8 FILE] [--q4 FILE]` from two engine files of the same model (default: the folder's
  `resident_q8` and `resident_q4`), where `resident.safetensors` is absent: the 8-bit file's tensors for the kept
  matrices, the 4-bit file's for the rest; every other tensor must be the same bytes in both. The result is
  byte-identical to the first way's when the 4-bit file was made by the same quantiser (or from the same export).

Like `resident_q4`, it is shipped under `derived/` and the engine does not make it on its own.

### 6.4 Router files (`dmr1`)

From a router container (`derive_router`; `ms_derive router DIR ID`). Per target `t`:

| tensor | contents |
|---|---|
| `<t>.emb_norm` | `f32 [H]` |
| `<t>.pre` | affine, `[NE + hidden, 2H]`: the rows of `lin.weight` then `mlp.0.weight`, over the first two input blocks (`emb`, `h_prev`) |
| `<t>.lagm` | affine, `[NE + hidden, H]`: the same rows over the third block (`h_lag`); only for `t >= lag` |
| `<t>.b_pre` | `f32 [NE + hidden]`: `lin.bias` then `mlp.0.bias` |
| `<t>.m2`, `<t>.m2_b` | `mlp.2.weight` as affine `[NE, hidden]`, `mlp.2.bias` `f32 [NE]`; MLP routers only |

The matrices are quantised with the f16 rule of 6.3 (8 bits; 4 with `--bits 4`). A split file (`--split`,
qwen3_5_moe only) stores `pre` as two matrices `pre_e` and `pre_p`, one per input block.

`cfg` lines: qwen3_5_moe and qwen4_exp: `lag`, `feats full`, `layers`, `hidden`, `hidden_mlp`, `bits 4` (4-bit only),
`split_pre 1` (split only), then `widths` (each target's input width, comma-separated). inkling2_loop: `kind ink_router`,
`run`, `variant`, `lag`, `apps`, `hidden`, `experts`, `hidden_mlp`, `bits`, `emb embed_norm_output`,
`rms_eps 1.1920929e-07`, `source`.

### 6.5 The cross-token router file

From a cross-token container (section 4.2) by `python/derive/inkling2_loop_xtok.py --from FILE --out OUT`; the engine
does not derive this kind itself, so the folder ships it under `derived/` (`router.xtok_s47_h512.q8`, ...). The
published files keep the first six target steps (`--targets 0-5`). Per kept target step `a`: `<a>.pre` affine
`[NE + hidden, 2H]` (rows `lin` then `mlp.0`), `<a>.b_pre` `f32`, `<a>.m2` affine `[NE, hidden]`, `<a>.m2_b` `f32`.
`cfg` lines: `kind ink_xtok`, `run`, `variant`, `source_app`, `targets` (comma-separated), `apps`, `hidden`, `experts`,
`hidden_mlp`, `bits`, `source`. `Xtok::load` (`src/core/address.cpp`) reads it.

### 6.6 `embeddings.safetensors`

The manifest's embedding tensor alone, its bytes unchanged, as a one-tensor safetensors file (`ms_derive embeddings DIR
--out FILE`). A device without `resident.safetensors` (a phone) reads the embedding rows from it; it must hold the same
tensor name, dtype and shape.
