"""One-time conversion of Qwen/Qwen3.8-Flash-Next (qwen4_exp: fused experts, a 51B n-gram table) or Qwen/Qwen4-35B-A3B
(qwen4_moe: the same architecture and tensor names at other sizes, a 20.5B n-gram table) into the store layout.

  OUT=/fast/disk/flash_pack STATE_DIR=/shared/disk/flash_pack_state [HF_REPO=you/your-repo] python convert.py
  REPO=Qwen/Qwen4-35B-A3B OUT=... STATE_DIR=... python convert.py

Derived from the Qwen3-Next-80B store's converter (resumable, shard at a time, each finished store layer uploaded at
once), with a 4-bit record (MLX affine 4-bit, group 64). Downloads the release one shard at a time
(two shards prefetched), writes

  store/layer_XX.bin   48 files x 512 records. Record (REC bytes, padded to 16 KB pages), per matrix in the order
                       gate_proj [I, H] | up_proj [I, H] | down_proj [H, I]: codes (8 per little-endian uint32, element i
                       at bits 4i, rows*cols/2 bytes), then fp16 scales [rows, cols/64], then fp16 biases [rows, cols/64];
                       w ~= code * scale + bias (mlx.core.gather_qmm(bits=4, group_size=64)). Offsets in store/meta.json.
                       The release stores experts fused: experts.gate_up_proj [512, 2I, H] (rows 0:I gate, I:2I up) and
                       experts.down_proj [512, H, I], usually in different shards; a layer is complete when 3*512 matrices
                       have been written. EXPERT_BITS=8: the same record with one code per byte (element i at byte i,
                       rows*cols bytes), scale = (max - min) / 255 (mlx.core.gather_qmm(bits=8, group_size=64)); the
                       manifest's format is then affine 8-bit (aff8_g64).
                       The FP8 release (config.json quantization_config.quant_method "fp8": Qwen/Qwen4-35B-A3B-FP8, per
                       expert experts.E.{gate,up,down}_proj.weight F8_E4M3 [rows, cols] and .weight_scale_inv [rows/128,
                       cols/128], fp32 in Qwen4-35B-A3B-FP8, bf16 in Qwen3.6-35B-A3B-FP8: the dtype is read from the
                       files and must be one for the whole store): the record holds those bytes as released, per matrix
                       the E4M3 codes (rows*cols bytes, row-major) then the block scales (row-major, 4 bytes reserved per
                       block whatever the dtype), each field 64-byte aligned: python/convert/qwen3_5_moe/convert.py's
                       fp8_b128 record (the manifest's kind fp8_block, bits 8, group 128, scale_dtype); w = e4m3 x scale.
                       Nothing is re-quantised; EXPERT_BITS is ignored.
  ngram/part_PP.bin    the PLE n-gram table (split_ngram_parts tensors ngram_embedding.shard_K.weight [R, D], one flat table
                       in K order) as int8 rows: fp16 scale = max|row|/127, then D int8 codes (2 + D B/row), rows contiguous
                       in global row order, the rows of 8 shards per part. The FP8 release stores the table as F8_E4M3 with
                       one bf16 scale for the whole table (ngram_embedding.weight_scale [1]): its rows are copied as
                       released, D bytes per row, the scale in ngram/meta.json (precision fp8_e4m3_rows); the engine reads
                       x = bf16(e4m3 x scale), transformers' FP8Embedding in the release's dtype. Qwen3.8-Flash-Next: 128 shards [2500012, 160],
                       162 B/row, 20,000,096 rows per part; Qwen4-35B-A3B: 128 shards [1250028, 128], 130 B/row,
                       10,000,224 rows per part (16 parts either way). R and D follow from config.json (the n-gram heads'
                       prime vocabulary sizes, padded, over split_ngram_parts; ple_embed_dim over the heads); every tensor's
                       shape is asserted. ngram/meta.json describes it.
  ngram4/part_PP.bin   NGRAM4=1 (bf16 releases): the same table, rows in the same order and parts, also as 4-bit affine rows
                       (precision aff4_row_ngram): fp16 scale = fp16((max - min) / 15) and fp16 bias = fp16(min) of the
                       row, then D / 2 bytes of codes, element 2j in the low nibble of byte j (4 + D / 2 B/row: 68 for
                       Qwen4-35B-A3B); code = clamp(round_half_even((x - bias) / scale), 0, 15), 0 where the scale is 0,
                       in float32 on the bf16 row; x = code * scale + bias. ngram4/meta.json describes it (the keys of the
                       evaluation job's ngram4/meta.json, plus precision).
  resident.safetensors everything else in bf16 as released, minus SKIP_KEYS (mtp.*, model.visual.*); from the FP8 release,
                       any other FP8 matrix dequantised to bf16 (w = e4m3 x scale, fp32, rounded), its scale dropped (none
                       in Qwen4-35B-A3B-FP8: every other tensor is bf16 there, as in the bf16 release).
  mtp.safetensors      KEEP_MTP=1 (the default for Qwen4-35B-A3B): the release's MTP layer, every mtp.* tensor as released
                       (bf16; its experts fused as the main layers'), for the engine's draft head; from the FP8 release the
                       MTP layer's FP8 experts dequantised to bf16 and fused the same way (the draft head quantises them
                       to 4 bits in memory either way).
  The release's small files are copied as they are, in their folders. Qwen4-35B-A3B ships its reference tokenizer
  (tiktoken.model, tokenization_qwen4.py, encoding_qwen4.py) at the top and the Jinja-compatible files in
  tokenizer-compat/; tokenizer.json, vocab.json, merges.txt and chat_template.jinja of tokenizer-compat/ are also copied to
  the top level (names the release does not use there), where this repository's tools look for them.

Env: REPO (a hub id, or a local directory holding a release: files are copied from it, e.g. make_tiny.py's), OUT (large files; node-local disk), STATE_DIR (small state, resident parts and check references; shared disk so
a requeued job resumes), HF_REPO (upload each finished layer / n-gram part), SKIP_KEYS, CHECK_EXPERT (default 7),
KEEP_MTP (1: write mtp.safetensors; default 1 for qwen4_moe, 0 for qwen4_exp), NGRAM4 (1: also ngram4/, the 4-bit rows; a
resumed conversion must keep the value it started with), EXPERT_BITS (4, the default, or 8; a resumed conversion must keep the value it started with), NG_PART_ROWS (rows per
n-gram part; default the rows of 8 shards), NG_SHARD_ROWS / NG_DIM (tests only: override what config.json gives).
Gate: once layer 0 and n-gram part 0 are written, check.py dequantises them against bf16 copies saved during conversion;
nothing but layer 0 is uploaded before it passes, and a failure stops the job.
"""
import hashlib, json, math, os, re, shutil, subprocess, sys, time, uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

REPO = os.environ.get("REPO", "Qwen/Qwen3.8-Flash-Next")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT", HERE)
WORK, STORE, NGDIR, NG4DIR = os.path.join(OUT, "_download"), os.path.join(OUT, "store"), os.path.join(OUT, "ngram"), os.path.join(OUT, "ngram4")
NGRAM4 = os.environ.get("NGRAM4", "0") == "1"  # also the 4-bit rows (ngram4/)
for d in (WORK, STORE, NGDIR) + ((NG4DIR,) if NGRAM4 else ()):
    os.makedirs(d, exist_ok=True)
STATE_DIR = os.environ.get("STATE_DIR", OUT)
REF_DIR = os.path.join(STATE_DIR, "_ref")
os.makedirs(REF_DIR, exist_ok=True)
HF_REPO_UP = os.environ.get("HF_REPO")
SKIP = re.compile(os.environ.get("SKIP_KEYS", r"^(mtp\.|model\.visual\.)"))
CHECK_E = int(os.environ.get("CHECK_EXPERT", "7"))
PAGE, G = 16384, 64
BITS = int(os.environ.get("EXPERT_BITS", "4"))
assert BITS in (4, 8), f"EXPERT_BITS {BITS}: 4 or 8"
FB = 128  # the FP8 release's weight_block_size
torch.set_num_threads(int(os.environ.get("THREADS", len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 8)))
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)


def retry(fn, what, tries=5):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # network: HF hub hiccups (a missing file is not retried)
            if i == tries - 1 or isinstance(e, FileNotFoundError) or "NotFound" in type(e).__name__:
                raise
            log(f"retry {what} after {type(e).__name__}: {e}")
            time.sleep(30 * (i + 1))


def fetch(f):
    """One file of the release into WORK: from the hub, or copied from a local release directory (the copy is removed
    after conversion like a download; the source is never touched)."""
    if os.path.isdir(REPO):
        src = os.path.join(REPO, f)
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        dst = os.path.join(WORK, f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        return dst
    return hf_hub_download(REPO, f, local_dir=WORK)


SMALL = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
         "chat_template.jinja", "LICENSE", "model.safetensors.index.json",
         # Qwen4-35B-A3B: the reference tokenizer and its Jinja-compatible files
         "README-tokenizer.md", "tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py", "tokenizer-compat/tokenizer.json",
         "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/vocab.json", "tokenizer-compat/merges.txt",
         "tokenizer-compat/chat_template.jinja")
for f in SMALL:
    try:
        os.makedirs(os.path.dirname(os.path.join(OUT, f)), exist_ok=True)
        shutil.copy(retry(lambda: fetch(f), f, tries=3), os.path.join(OUT, f))
    except Exception as e:
        print("no", f, type(e).__name__, flush=True)
for f in ("tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja"):  # the compatible files where the tools look
    if not os.path.exists(os.path.join(OUT, f)) and os.path.exists(os.path.join(OUT, "tokenizer-compat", f)):
        shutil.copy(os.path.join(OUT, "tokenizer-compat", f), os.path.join(OUT, f))
full_cfg = json.load(open(os.path.join(OUT, "config.json")))
assert full_cfg.get("model_type") in ("qwen4_exp", "qwen4_moe"), f"model_type {full_cfg.get('model_type')}: qwen4_exp or qwen4_moe"
KEEP_MTP = os.environ.get("KEEP_MTP", "1" if full_cfg["model_type"] == "qwen4_moe" else "0") == "1"
cfg = full_cfg.get("text_config", full_cfg)
H, I, NL, NE = cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["num_hidden_layers"], cfg["num_experts"]
QC = full_cfg.get("quantization_config") or {}
FP8 = QC.get("quant_method") == "fp8"
if FP8:
    assert QC.get("fmt", "e4m3") == "e4m3" and QC.get("weight_block_size", [FB, FB]) == [FB, FB], QC
    assert H % FB == 0 and I % FB == 0, (H, I)
    BITS = 8
TOPK = cfg.get("num_experts_per_tok", 10)
MAT = I * H
SHAPES = {"gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}
OFF, SOFF, BOFF, pos = {}, {}, {}, 0
for kind, (r, c) in SHAPES.items():
    if FP8:  # codes, then the block scales (4 bytes reserved per block), each 64-byte aligned; no biases
        OFF[kind] = pos
        pos += r * c
        SOFF[kind] = pos
        pos += (r // FB) * (c // FB) * 4
        pos = -(-pos // 64) * 64
        continue
    OFF[kind] = pos
    pos += r * c * BITS // 8
    SOFF[kind] = pos
    pos += r * (c // G) * 2
    BOFF[kind] = pos
    pos += r * (c // G) * 2
REC_USED = pos
REC = -(-pos // PAGE) * PAGE
meta = {"repo": REPO, "model_type": full_cfg.get("model_type"), "hidden": H, "intermediate": I, "layers": NL, "experts": NE,
        "top_k": TOPK, "norm_topk_prob": True, "record_bytes": REC, "page": PAGE, "matrix_bytes": MAT, "offsets": OFF,
        "scale_offsets": SOFF, "bias_offsets": BOFF, "dtype": f"int{BITS}", "bits": BITS, "group": G, "scale_dtype": "float16", "format": f"aff{BITS}",
        "record_order": ["gate_proj", "up_proj", "down_proj"], "shapes": {k: list(v) for k, v in SHAPES.items()},
        "layer_file": "store/layer_{L:02d}.bin", "resident_params": None, "expert_params": NL * NE * 3 * MAT}

if FP8:  # the FP8 release's bytes (python/convert/qwen3_5_moe/convert.py's fp8_b128 record)
    meta.update({"format": "fp8_b128", "dtype": "float8_e4m3fn", "bits": 8, "group": FB, "block": [FB, FB], "scale_dtype": None, "record_bytes_used": REC_USED,
                 "bias_offsets": None, "dequant": "w = e4m3 x scale[row // 128, col // 128] (fp32)",
                 "source_layout": {k: f"model.language_model.layers.L.mlp.experts.E.{k}.weight (F8_E4M3) and .weight_scale_inv" for k in SHAPES}})
index = json.load(open(os.path.join(OUT, "model.safetensors.index.json")))["weight_map"]
shards = sorted(set(index.values()))
EXP = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)")
NG = re.compile(r"model\.language_model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight")
EXP8 = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)")
NG_SCALE = re.compile(r"model\.language_model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.weight_scale")
if FP8:
    assert sum(1 for k in index if EXP8.fullmatch(k)) == NL * NE * 6, "the FP8 release does not hold every expert's weight and scale"
NG_K = sorted(int(NG.fullmatch(k).group(1)) for k in index if NG.fullmatch(k))
assert NG_K == list(range(len(NG_K))), "n-gram shards are not 0..K-1"


def ngram_table_rows(c):
    """Rows of the PLE layer's n-gram table (transformers Qwen4ExpTextNGramEmbedding, ple_layer_index 0): one prime
    vocabulary per head (the nth prime above ngram_vocab_size_base - 1), summed, padded to the divisor."""
    def is_prime(v):
        return v >= 2 and (v == 2 or (v % 2 == 1 and all(v % d for d in range(3, math.isqrt(v) + 1, 2))))
    heads, p, total = (c.get("ngram_size", 3) - 1) * c.get("heads_per_ngram", 8), c.get("ngram_vocab_size_base", 20000000) - 1, 0
    for _ in range(heads):
        p += 1
        while not is_prime(p):
            p += 1
        total += p
    div = c.get("make_ngram_vocab_size_divisible_by", 128)
    return -(-total // div) * div, heads


# shapes asserted when each tensor is read; NG_SHARD_ROWS / NG_DIM override them only for the synthetic test
_ng_total, _ng_heads = ngram_table_rows(cfg)
assert _ng_total % len(NG_K) == 0, f"n-gram table of {_ng_total} rows does not split into {len(NG_K)} equal shards"
NG_SHARDS = len(NG_K)
NG_SHARD_ROWS = int(os.environ.get("NG_SHARD_ROWS", _ng_total // NG_SHARDS))
NG_DIM = int(os.environ.get("NG_DIM", cfg.get("ple_embed_dim", H) // _ng_heads))
NG_FP8 = FP8 and any(NG_SCALE.fullmatch(k) for k in index)  # the table in F8_E4M3 with one scale (copied as released)
NG_ROWS, NG_BPR, NG_PART_ROWS = NG_SHARDS * NG_SHARD_ROWS, (NG_DIM if NG_FP8 else 2 + NG_DIM), int(os.environ.get("NG_PART_ROWS", 8 * NG_SHARD_ROWS))
NG_LAYER = [int(x) - 1 for x in cfg.get("ple_layer_ids", [2])][0]
NG_PARTS = -(-NG_ROWS // NG_PART_ROWS)
part_rows = [min(NG_PART_ROWS, NG_ROWS - p * NG_PART_ROWS) for p in range(NG_PARTS)]
ng_meta = {"repo": REPO, "rows": NG_ROWS, "dim": NG_DIM, "bytes_per_row": NG_BPR, "rows_per_part": NG_PART_ROWS,
           "parts": NG_PARTS, "part_rows": part_rows, "files": [f"ngram/part_{p:02d}.bin" for p in range(NG_PARTS)],
           "dtype": "int8", "scale_dtype": "float16", "layout": "per row: fp16 scale (2 B) | int8 codes [dim]; x = code * scale",
           "source": f"model.language_model.layers.{NG_LAYER}.ple.ple_embedding.ngram_embedding.shard_K.weight, K = 0.."
                     f"{NG_SHARDS - 1}, [{NG_SHARD_ROWS}, {NG_DIM}] each, concatenated in K order (row r in shard r // {NG_SHARD_ROWS})",
           "shard_rows": NG_SHARD_ROWS}
if NG_FP8:
    ng_meta.update({"dtype": "float8_e4m3fn", "scale_dtype": "bfloat16", "precision": "fp8_e4m3_rows", "scale": None, "scale_bf16_bits": None,
                    "layout": "per row: E4M3 codes [dim] as released; x = bf16(e4m3 x scale), the table's one bf16 scale (ngram_embedding.weight_scale)"})
assert not (NGRAM4 and NG_FP8), "NGRAM4: the 4-bit rows are made from a bf16 table (this release stores it in FP8)"
assert NG_DIM % 2 == 0, NG_DIM
NG4_BPR = 4 + NG_DIM // 2
ng4_meta = {"repo": REPO, "rows": NG_ROWS, "dim": NG_DIM, "bytes_per_row": NG4_BPR, "rows_per_part": NG_PART_ROWS, "parts": NG_PARTS,
            "part_rows": part_rows, "files": [f"ngram4/part_{p:02d}.bin" for p in range(NG_PARTS)], "dtype": "uint4", "scale_dtype": "float16",
            "bias_dtype": "float16", "precision": "aff4_row_ngram",
            "layout": "per row: fp16 scale (2 B) | fp16 bias (2 B) | 64 B codes, element 2j in the low nibble of byte j; x = code * scale + bias"
                      if NG_DIM == 128 else f"per row: fp16 scale (2 B) | fp16 bias (2 B) | {NG_DIM // 2} B codes, element 2j in the low nibble of byte j; x = code * scale + bias",
            "quantizer": "affine 4-bit per row from the row's min and max: scale = fp16((max - min) / 15), bias = fp16(min), code = clamp(round((x - bias) "
                         "/ scale), 0, 15) (round half to even, scale 0 -> code 0), computed in float32 on the bf16 release",
            "row_of": "global row r is row r % rows_per_part of part r // rows_per_part, at byte (r % rows_per_part) * bytes_per_row",
            "source": ng_meta["source"], "shard_rows": NG_SHARD_ROWS, "total_bytes": NG_ROWS * NG4_BPR}
json.dump(meta, open(os.path.join(STORE, "meta.json"), "w"), indent=1)
json.dump(ng_meta, open(os.path.join(NGDIR, "meta.json"), "w"), indent=1)
if NGRAM4:
    json.dump(ng4_meta, open(os.path.join(NG4DIR, "meta.json"), "w"), indent=1)

state_path = os.path.join(STATE_DIR, "_convert_state.json")
state = json.load(open(state_path)) if os.path.exists(state_path) else {}
for k, v in {"done": [], "mats": {}, "uploaded": [], "shard_layers": {}, "shard_parts": {}, "ng_rows": {}, "ng_uploaded": [],
             "res_parts": [], "mtp_parts": [], "scale_dtype": None, "ng_scale_bits": None, "sha": {}, "check_ok": False, "marker": None, "meta_uploaded": False,
             "ngram4": NGRAM4, "ng4_uploaded": []}.items():
    state.setdefault(k, v)
assert state["ngram4"] == NGRAM4, f"NGRAM4={int(NGRAM4)}, but this conversion started with NGRAM4={int(state['ngram4'])}"
PER_LAYER = 6 * NE if FP8 else 3 * NE  # tensors written per layer (FP8: codes and scales of 3 matrices per expert)
if FP8 and state["scale_dtype"]:  # (a resumed conversion: what the earlier shards established)
    meta["scale_dtype"] = state["scale_dtype"]
    json.dump(meta, open(os.path.join(STORE, "meta.json"), "w"), indent=1)
if NG_FP8 and state["ng_scale_bits"] is not None:
    ng_meta["scale_bf16_bits"] = state["ng_scale_bits"]
    ng_meta["scale"] = float(np.array([state["ng_scale_bits"] << 16], dtype=np.uint32).view(np.float32)[0])
    json.dump(ng_meta, open(os.path.join(NGDIR, "meta.json"), "w"), indent=1)


def save_state():
    tmp = state_path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(state, fh)
    os.replace(tmp, state_path)


# The local disk is node-local and wiped between jobs: a marker file ties the local store files to the state. If it is
# missing, layers/parts that were not uploaded are rebuilt (layer 0 too while the check has not passed, since the check
# reads the local files), by redoing every shard that wrote into them.
marker_path = os.path.join(OUT, "_marker")
local_marker = open(marker_path).read().strip() if os.path.exists(marker_path) else None
if state["marker"] is not None and local_marker != state["marker"]:
    keep_L = {L for L in state["uploaded"] if state["check_ok"] or L != 0}
    keep_P = set(state["ng_uploaded"]) & (set(state["ng4_uploaded"]) if NGRAM4 else set(range(NG_PARTS)))  # (both tables' part)
    redo = {sh for sh in state["done"] if any(L not in keep_L for L in state["shard_layers"].get(sh, []))
            or any(p not in keep_P for p in state["shard_parts"].get(sh, []))}
    state["uploaded"] = sorted(keep_L)
    state["mats"] = {L: n for L, n in state["mats"].items() if int(L) in keep_L}
    state["ng_rows"] = {p: n for p, n in state["ng_rows"].items() if int(p) in keep_P}
    state["ng_uploaded"] = sorted(set(state["ng_uploaded"]) & keep_P)
    state["ng4_uploaded"] = sorted(set(state["ng4_uploaded"]) & keep_P)
    state["done"] = [sh for sh in state["done"] if sh not in redo]
    log(f"local files gone (new node {os.uname().nodename}): {len(keep_L)} layers + {len(keep_P)} parts uploaded, {len(redo)} shards to redo")
if local_marker is None or local_marker != state["marker"]:
    local_marker = uuid.uuid4().hex
    open(marker_path, "w").write(local_marker)
    state["marker"] = local_marker
save_state()

fds = []
for L in range(NL):
    p = os.path.join(STORE, f"layer_{L:02d}.bin")
    if not os.path.exists(p) or os.path.getsize(p) != NE * REC:
        with open(p, "wb") as fh:
            fh.truncate(NE * REC)
    fds.append(os.open(p, os.O_RDWR))
ng_fds = []
for p in range(NG_PARTS):
    path = os.path.join(NGDIR, f"part_{p:02d}.bin")
    if not os.path.exists(path) or os.path.getsize(path) != part_rows[p] * NG_BPR:
        with open(path, "wb") as fh:
            fh.truncate(part_rows[p] * NG_BPR)
    ng_fds.append(os.open(path, os.O_RDWR))
ng4_fds = []
for p in range(NG_PARTS if NGRAM4 else 0):  # the 4-bit rows: the same parts, rows and order
    path = os.path.join(NG4DIR, f"part_{p:02d}.bin")
    if not os.path.exists(path) or os.path.getsize(path) != part_rows[p] * NG4_BPR:
        with open(path, "wb") as fh:
            fh.truncate(part_rows[p] * NG4_BPR)
    ng4_fds.append(os.open(path, os.O_RDWR))
# 1,000 random rows of n-gram part 0 (fixed seed): their bf16 originals are saved for the check.
NG_REF = np.sort(np.random.default_rng(0).choice(part_rows[0], min(1000, part_rows[0]), replace=False)).astype(np.int64)


def q4(w):
    """w [n, rows, cols] float32 -> codes uint32 [n, rows, cols/8], scales fp16 [n, rows, cols/G], biases fp16 (same)."""
    n, r, c = w.shape
    wg = w.reshape(n, r, c // G, G)
    lo, hi = wg.amin(dim=-1), wg.amax(dim=-1)
    scale16, bias16 = ((hi - lo) / 15.0).to(torch.float16), lo.to(torch.float16)
    s, b = scale16.float(), bias16.float()
    s_safe = torch.where(s > 0, s, torch.ones_like(s))  # constant group: every code 0, w = bias
    q = ((wg - b[..., None]) / s_safe[..., None]).round().clamp_(0, 15).to(torch.int64).reshape(n, r, c // 8, 8)
    packed = q[..., 0].clone()
    for i in range(1, 8):
        packed |= q[..., i] << (4 * i)
    return packed.numpy().astype("<u4"), scale16.numpy(), bias16.numpy()


def q8(w):
    """w [n, rows, cols] float32 -> codes uint8 [n, rows, cols] (natural order), scales fp16 [n, rows, cols/G], biases fp16.
    The same affine rule as q4 with 255 levels: scale = (max - min) / 255, bias = min (both rounded to fp16 first),
    code = round_half_even((w - bias) / scale) clamped to 0..255."""
    n, r, c = w.shape
    wg = w.reshape(n, r, c // G, G)
    lo, hi = wg.amin(dim=-1), wg.amax(dim=-1)
    scale16, bias16 = ((hi - lo) / 255.0).to(torch.float16), lo.to(torch.float16)
    s, b = scale16.float(), bias16.float()
    s_safe = torch.where(s > 0, s, torch.ones_like(s))
    q = ((wg - b[..., None]) / s_safe[..., None]).round().clamp_(0, 255).to(torch.uint8).reshape(n, r, c)
    return q.numpy(), scale16.numpy(), bias16.numpy()


QUANT = q4 if BITS == 4 else q8


def write_experts(L, name, t):
    """t: experts.gate_up_proj [NE, 2I, H] or experts.down_proj [NE, H, I] (bf16), written record by record."""
    want = (NE, 2 * I, H) if name == "gate_up_proj" else (NE, H, I)
    assert tuple(t.shape) == want, (L, name, tuple(t.shape), want)
    if L == 0:
        save_file({name: t[CHECK_E].clone()}, os.path.join(REF_DIR, f"l0_e{CHECK_E}_{name}.safetensors"))
    parts = [("gate_proj", slice(0, I)), ("up_proj", slice(I, 2 * I))] if name == "gate_up_proj" else [("down_proj", slice(None))]
    CH = 16
    for e0 in range(0, NE, CH):
        w = t[e0:e0 + CH].to(torch.float32)
        for kind, sl in parts:
            codes, sc, bi = QUANT(w[:, sl].contiguous())
            for j in range(w.shape[0]):
                base = (e0 + j) * REC
                os.pwrite(fds[L], codes[j].tobytes(), base + OFF[kind])
                os.pwrite(fds[L], sc[j].tobytes(), base + SOFF[kind])
                os.pwrite(fds[L], bi[j].tobytes(), base + BOFF[kind])
    state["mats"][str(L)] = state["mats"].get(str(L), 0) + len(parts) * NE


def write_fp8(L, e, kind, what, t):
    """One released FP8 tensor into expert e's record, byte for byte: the E4M3 codes (what = weight) or the block scales
    (weight_scale_inv; bf16 or fp32, as the files have them, one dtype for the store). Layer 0's CHECK_E tensors are kept
    for check.py (python/convert/qwen3_5_moe/convert.py's write_fp8)."""
    r, c = SHAPES[kind]
    if what == "weight":
        assert tuple(t.shape) == (r, c) and t.dtype == torch.float8_e4m3fn, (L, e, kind, tuple(t.shape), t.dtype)
        raw, off = t.contiguous().view(torch.uint8).numpy().tobytes(), OFF[kind]
    else:
        assert tuple(t.shape) == (r // FB, c // FB) and t.dtype in (torch.bfloat16, torch.float32), (L, e, kind, tuple(t.shape), t.dtype)
        sd = "bfloat16" if t.dtype == torch.bfloat16 else "float32"
        if state["scale_dtype"] is None:  # the first scale tensor fixes the store's scale dtype
            state["scale_dtype"] = meta["scale_dtype"] = sd
            json.dump(meta, open(os.path.join(STORE, "meta.json"), "w"), indent=1)
        assert sd == state["scale_dtype"], f"{L}.{e}.{kind}: {sd} block scales in a store of {state['scale_dtype']} ones"
        raw = t.contiguous().view(torch.int16 if sd == "bfloat16" else torch.int32).numpy().tobytes()
        off = SOFF[kind]
    if L == 0 and e == CHECK_E:
        save_file({what: t.contiguous()}, os.path.join(REF_DIR, f"l0_e{CHECK_E}_{kind}.{what}.safetensors"))
    os.pwrite(fds[L], raw, e * REC + off)
    state["mats"][str(L)] = state["mats"].get(str(L), 0) + 1


def fp8_dequant(t, s):
    """A released FP8 matrix and its block scales -> bf16: w = e4m3 x scale (fp32), the scale repeated over its 128 x 128
    block (the last blocks may be cut), then rounded to bf16."""
    r, c = t.shape
    sf = s.float().repeat_interleave(FB, 0).repeat_interleave(FB, 1)[:r, :c]
    return (t.float() * sf).to(torch.bfloat16)


def fuse_fp8_experts(d, prefix):
    """The MTP layer's experts as the FP8 release ships them (prefix.E.{gate,up,down}_proj.weight + .weight_scale_inv) ->
    the bf16 release's fused prefix.gate_up_proj [NE, 2I, H] and prefix.down_proj [NE, H, I], dequantised (w = e4m3 x
    scale, fp32, rounded to bf16). Returns the keys consumed."""
    keys = [k for k in d if k.startswith(prefix + ".") and k[len(prefix) + 1:].split(".")[0].isdigit()]
    if not keys:
        return []
    deq = {}
    for e in range(NE):
        for kind in SHAPES:
            w = f"{prefix}.{e}.{kind}.weight"
            assert w in d and w + "_scale_inv" in d, f"MTP expert tensor {w} or its scale missing"
            deq[(e, kind)] = fp8_dequant(d[w], d[w + "_scale_inv"])
    assert len(keys) == NE * 6, (prefix, len(keys))
    d[prefix + ".gate_up_proj"] = torch.stack([torch.cat([deq[(e, "gate_proj")], deq[(e, "up_proj")]]) for e in range(NE)])
    d[prefix + ".down_proj"] = torch.stack([deq[(e, "down_proj")] for e in range(NE)])
    for k in keys:
        del d[k]
    return keys


def dequant_fp8_pairs(d, what):
    """Any other FP8 matrix of the release (.weight F8_E4M3 beside .weight_scale_inv): dequantised to bf16, its scale
    dropped. Every FP8 tensor must have its scale in the same dict."""
    for k in [k for k in d if k.endswith(".weight_scale_inv")]:
        w = k[: -len("_scale_inv")]
        assert w in d and d[w].dtype == torch.float8_e4m3fn, f"{k}: no FP8 matrix {w} in {what}"
        d[w] = fp8_dequant(d[w], d.pop(k))
    assert not any(v.dtype == torch.float8_e4m3fn for v in d.values()), f"an FP8 tensor without its scales in {what}"


def ngram_rows_fp8(t, r0, n):
    """the FP8 release's rows r0..r0+n of one shard, its E4M3 bytes as released (NG_DIM bytes per row)"""
    return t[r0:r0 + n].contiguous().view(torch.uint8).numpy()


def ngram_rows_aff4(w):
    """w [n, D] float32 (the bf16 rows widened) -> 4-bit affine rows [n, 4 + D / 2] uint8: fp16 scale = (max - min) / 15 and
    fp16 bias = min of the row (each rounded to fp16 first), codes round_half_even((w - bias) / scale) clamped to 0..15 (0
    where the scale is 0), element 2j in the low nibble of byte j (the evaluation job's ngram4/ rule)"""
    lo, hi = w.amin(dim=1), w.amax(dim=1)
    s16, b16 = ((hi - lo) / 15.0).to(torch.float16), lo.to(torch.float16)
    s, b = s16.float(), b16.float()
    q = ((w - b[:, None]) / torch.where(s > 0, s, torch.ones_like(s))[:, None]).round().clamp_(0, 15)
    q = torch.where((s > 0)[:, None], q, torch.zeros_like(q)).to(torch.uint8)
    rec = np.empty((w.shape[0], NG4_BPR), dtype=np.uint8)
    rec[:, 0:2] = s16.numpy().view(np.uint8).reshape(-1, 2)
    rec[:, 2:4] = b16.numpy().view(np.uint8).reshape(-1, 2)
    rec[:, 4:] = (q[:, 0::2] | (q[:, 1::2] << 4)).numpy()
    return rec


def write_ngram(K, t):
    """t: ngram_embedding.shard_K.weight [NG_SHARD_ROWS, NG_DIM] bf16 -> int8 rows with one fp16 scale, at global row
    K * NG_SHARD_ROWS (NGRAM4: and the 4-bit rows at the same row of ngram4/); from the FP8 release (F8_E4M3) the rows'
    bytes as released."""
    assert tuple(t.shape) == (NG_SHARD_ROWS, NG_DIM), (K, tuple(t.shape))
    assert t.dtype == (torch.float8_e4m3fn if NG_FP8 else torch.bfloat16), (K, t.dtype)
    g0 = K * NG_SHARD_ROWS
    sel = NG_REF[(NG_REF >= g0) & (NG_REF < g0 + NG_SHARD_ROWS)]
    if len(sel):  # (FP8: the rows' bytes, uint8)
        ref = (t.view(torch.uint8) if NG_FP8 else t)[torch.from_numpy(sel - g0)].clone()  # (torch cannot index F8_E4M3)
        save_file({"idx": torch.from_numpy(sel), "rows": ref}, os.path.join(REF_DIR, f"ng_{K:03d}.safetensors"))
    touched = set()
    CH = 500000
    for r0 in range(0, NG_SHARD_ROWS, CH):
        if NG_FP8:
            rec = ngram_rows_fp8(t, r0, min(CH, NG_SHARD_ROWS - r0))
            touched |= write_ngram_rows(g0 + r0, rec)
            continue
        w = t[r0:r0 + CH].to(torch.float32)
        s16 = (w.abs().amax(dim=1) / 127.0).to(torch.float16)
        s = s16.float()
        s_safe = torch.where(s > 0, s, torch.ones_like(s))
        q = (w / s_safe[:, None]).round().clamp_(-127, 127).to(torch.int8)
        rec = np.empty((w.shape[0], NG_BPR), dtype=np.uint8)
        rec[:, :2] = s16.numpy().view(np.uint8).reshape(-1, 2)
        rec[:, 2:] = q.numpy().view(np.uint8)
        if NGRAM4:
            write_ngram_rows(g0 + r0, ngram_rows_aff4(w), ng4_fds, NG4_BPR, count=False)
        touched |= write_ngram_rows(g0 + r0, rec)
    return touched


def write_ngram_rows(g, rec, fds=None, bpr=None, count=True):
    """rows rec [n, bpr] uint8 at global row g, split at part boundaries (default: the n-gram table's parts, ngram/;
    count: the rows count toward the parts' completion, which the 4-bit rows, written with them, share)"""
    fds, bpr = fds or ng_fds, bpr or NG_BPR
    touched, i = set(), 0
    while i < len(rec):
        p = g // NG_PART_ROWS
        n = min(len(rec) - i, (p + 1) * NG_PART_ROWS - g)
        os.pwrite(fds[p], rec[i:i + n].tobytes(), (g - p * NG_PART_ROWS) * bpr)
        if count:
            state["ng_rows"][str(p)] = state["ng_rows"].get(str(p), 0) + n
        touched.add(p)
        g, i = g + n, i + n
    return touched


def set_ngram_scale(t):
    """the FP8 table's one scale (ngram_embedding.weight_scale, bf16 [1]) into ngram/meta.json"""
    assert t.dtype == torch.bfloat16 and t.numel() == 1, (t.dtype, tuple(t.shape))
    bits = int(t.reshape(1).view(torch.int16).item()) & 0xFFFF
    assert state["ng_scale_bits"] in (None, bits), (state["ng_scale_bits"], bits)
    state["ng_scale_bits"] = bits
    ng_meta["scale"], ng_meta["scale_bf16_bits"] = float(t.float().item()), bits
    json.dump(ng_meta, open(os.path.join(NGDIR, "meta.json"), "w"), indent=1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def upload(path, in_repo, msg):
    state["sha"][in_repo] = sha256(path)
    retry(lambda: HfApi().upload_file(path_or_fileobj=path, path_in_repo=in_repo, repo_id=HF_REPO_UP, commit_message=msg), in_repo)


def layer_done(L):
    return state["mats"].get(str(L), 0) >= PER_LAYER


def part_done(p):
    return state["ng_rows"].get(str(p), 0) >= part_rows[p]


def maybe_check():
    """Gate G1: once layer 0 and n-gram part 0 are on disk, dequantise them against the bf16 references."""
    if state["check_ok"] or not (layer_done(0) and part_done(0)) or (NG_FP8 and state["ng_scale_bits"] is None):
        return
    os.fsync(fds[0])
    os.fsync(ng_fds[0])
    if NGRAM4:
        os.fsync(ng4_fds[0])
    r = subprocess.run([sys.executable, os.path.join(HERE, "check.py"), "--out", OUT, "--ref", REF_DIR, "--expert", str(CHECK_E)],
                       capture_output=True, text=True)
    text = r.stdout + r.stderr
    open(os.path.join(STATE_DIR, "check_output.txt"), "w").write(text)
    shutil.copy(os.path.join(STATE_DIR, "check_output.txt"), os.path.join(OUT, "check_output.txt"))
    print(text, flush=True)
    if r.returncode != 0:
        log("CHECK_FAILED: stopping before any further upload")
        sys.exit(3)
    state["check_ok"] = True
    save_state()
    log("CHECK_PASSED")


def upload_complete():
    if not HF_REPO_UP:
        return
    for L in range(NL):
        if layer_done(L) and L not in state["uploaded"] and (L == 0 or state["check_ok"]):
            os.fsync(fds[L])
            path = os.path.join(STORE, f"layer_{L:02d}.bin")
            assert os.path.getsize(path) == NE * REC, (path, os.path.getsize(path))
            upload(path, f"store/layer_{L:02d}.bin", f"store layer {L}")
            state["uploaded"].append(L)
            save_state()
            log("uploaded", f"store/layer_{L:02d}.bin")
    if not state["check_ok"]:
        return
    if not state["meta_uploaded"]:  # early copies so the runner track can start; resident_params is filled in at the end
        for rel in ("store/meta.json", "ngram/meta.json") + (("ngram4/meta.json",) if NGRAM4 else ()):
            upload(os.path.join(OUT, rel), rel, f"{rel} (preliminary)")
        state["meta_uploaded"] = True
        save_state()
    for p in range(NG_PARTS):
        if part_done(p) and p not in state["ng_uploaded"]:
            os.fsync(ng_fds[p])
            upload(os.path.join(NGDIR, f"part_{p:02d}.bin"), f"ngram/part_{p:02d}.bin", f"ngram part {p}")
            state["ng_uploaded"].append(p)
            save_state()
            log("uploaded", f"ngram/part_{p:02d}.bin")
        if NGRAM4 and part_done(p) and p not in state["ng4_uploaded"]:
            os.fsync(ng4_fds[p])
            upload(os.path.join(NG4DIR, f"part_{p:02d}.bin"), f"ngram4/part_{p:02d}.bin", f"ngram4 part {p}")
            state["ng4_uploaded"].append(p)
            save_state()
            log("uploaded", f"ngram4/part_{p:02d}.bin")


part_path = os.path.join(STATE_DIR, "_resident_part_{}")  # {} = shard file name
mtp_path = os.path.join(STATE_DIR, "_mtp_part_{}")
todo = [s for s in shards if s not in state["done"]]
log(f"{len(shards)} shards, {len(todo)} to convert | {'fp8_b128 (as released)' if FP8 else f'{BITS}-bit'} experts | "
    f"{'fp8 n-gram rows (as released)' if NG_FP8 else 'int8 n-gram rows'}{' + 4-bit rows (ngram4/)' if NGRAM4 else ''} | record {REC} B ({REC_USED} used) | layer {NE * REC / 2**30:.2f} GiB | "
    f"ngram {NG_ROWS} rows x {NG_BPR} B in {NG_PARTS} parts | OUT {OUT} | STATE_DIR {STATE_DIR}")
pool = ThreadPoolExecutor(max_workers=2)
futs = {}


def prefetch(i):
    for s in todo[i:i + 2]:
        if s not in futs:
            futs[s] = pool.submit(retry, lambda s=s: fetch(s), s)


upload_complete()
maybe_check()
for i, shard in enumerate(todo):
    prefetch(i)
    t_wait = time.time()
    path = futs.pop(shard).result()
    prefetch(i + 1)
    log("converting", shard, f"{os.path.getsize(path) / 2**30:.1f} GB (waited {time.time() - t_wait:.0f}s for the download)")
    res_part, mtp_part, touched_L, touched_P = {}, {}, set(), set()
    with safe_open(path, framework="pt") as f:
        keys = list(f.keys())
        assert all(index.get(k) == shard for k in keys), f"{shard} holds keys the index puts elsewhere"
        for k in keys:
            if FP8:
                m = EXP8.fullmatch(k)
                if m:  # a routed expert's codes or scales, as released
                    write_fp8(int(m.group(1)), int(m.group(2)), m.group(3), m.group(4), f.get_tensor(k))
                    touched_L.add(int(m.group(1)))
                    continue
                if NG_SCALE.fullmatch(k):
                    set_ngram_scale(f.get_tensor(k))
                    continue
            if KEEP_MTP and k.startswith("mtp."):
                mtp_part[k] = f.get_tensor(k)
                continue
            if SKIP.match(k):
                continue
            m = EXP.fullmatch(k)
            if m:
                L = int(m.group(1))
                write_experts(L, m.group(2), f.get_tensor(k))
                touched_L.add(L)
                continue
            m = NG.fullmatch(k)
            if m:
                touched_P |= write_ngram(int(m.group(1)), f.get_tensor(k))
                continue
            assert ".experts." not in k and "ngram_embedding" not in k, f"unexpected tensor {k}"
            res_part[k] = f.get_tensor(k)
    if FP8:  # the release's other FP8 matrices (none in Qwen4-35B-A3B-FP8): dequantised to bf16, their scales dropped
        dequant_fp8_pairs(res_part, shard)
    if res_part:
        save_file(res_part, part_path.format(shard))
        if shard not in state["res_parts"]:
            state["res_parts"].append(shard)
    if mtp_part:
        save_file(mtp_part, mtp_path.format(shard))
        if shard not in state["mtp_parts"]:
            state["mtp_parts"].append(shard)
    for fd in fds + ng_fds + ng4_fds:
        os.fsync(fd)
    os.remove(path)
    state["done"].append(shard)
    state["shard_layers"][shard] = sorted(touched_L)
    state["shard_parts"][shard] = sorted(touched_P)
    save_state()
    maybe_check()
    upload_complete()
    log("done", shard, f"| {len(state['done'])}/{len(shards)} shards | layers {sum(layer_done(L) for L in range(NL))}/{NL} "
        f"(up {len(state['uploaded'])}) | parts {sum(part_done(p) for p in range(NG_PARTS))}/{NG_PARTS} (up {len(state['ng_uploaded'])}) "
        f"| free GB {shutil.disk_usage(OUT).free / 2**30:.0f}")
pool.shutdown()
for fd in fds + ng_fds + ng4_fds:
    os.close(fd)
bad_L = [L for L in range(NL) if not layer_done(L)]
bad_P = [p for p in range(NG_PARTS) if not part_done(p)]
assert not bad_L and not bad_P, f"incomplete layers {bad_L} parts {bad_P}"
assert not NG_FP8 or state["ng_scale_bits"] is not None, "the FP8 n-gram table's scale (ngram_embedding.weight_scale) never came"
assert state["check_ok"], "check never ran"
if HF_REPO_UP:
    assert len(state["uploaded"]) == NL and len(state["ng_uploaded"]) == NG_PARTS, "not every layer/part uploaded"
    assert not NGRAM4 or len(state["ng4_uploaded"]) == NG_PARTS, "not every ngram4 part uploaded"

resident = {}
for sh in state["res_parts"]:
    resident.update(load_file(part_path.format(sh)))
bad = [k for k in resident if SKIP.match(k) or ".experts." in k or "ngram_embedding.shard_" in k]
assert not bad, bad[:5]
assert all(t.dtype == torch.bfloat16 or "ple_embedding" in k for k, t in resident.items()), "non-bf16 resident tensor"
res_path = os.path.join(OUT, "resident.safetensors")
save_file(resident, res_path, metadata={"format": "pt"})
meta["resident_params"] = int(sum(t.numel() for t in resident.values()))
json.dump(meta, open(os.path.join(STORE, "meta.json"), "w"), indent=1)
log(f"resident: {len(resident)} tensors, {meta['resident_params'] / 1e9:.3f}B params, {os.path.getsize(res_path) / 2**30:.2f} GiB")
del resident
if KEEP_MTP:
    mtp = {}
    for sh in state["mtp_parts"]:
        mtp.update(load_file(mtp_path.format(sh)))
    assert mtp, "KEEP_MTP: the release has no mtp.* tensors"
    if FP8:  # the FP8 release's MTP experts per expert (E4M3 + block scales) -> fused bf16 as the bf16 release ships them
        n = len(fuse_fp8_experts(mtp, "mtp.layers.0.mlp.experts"))
        dequant_fp8_pairs(mtp, "mtp")
        log(f"mtp: {n} FP8 expert tensors dequantised and fused")
    save_file(dict(sorted(mtp.items())), os.path.join(OUT, "mtp.safetensors"), metadata={"format": "pt"})
    log(f"mtp: {len(mtp)} tensors, {sum(t.numel() for t in mtp.values()) / 1e9:.3f}B params")
    del mtp
for f in ("convert.py", "check.py"):
    shutil.copy(os.path.join(HERE, f), os.path.join(OUT, f))
FINAL = ["resident.safetensors", "mtp.safetensors", "store/meta.json", "ngram/meta.json", "ngram4/meta.json", "convert.py", "check.py", "check_output.txt"] + \
    [f for f in SMALL if f != "model.safetensors.index.json"]
FINAL = [f for f in FINAL if os.path.exists(os.path.join(OUT, f))]
for f in FINAL:
    if f != "check_output.txt":
        state["sha"][f] = sha256(os.path.join(OUT, f))
with open(os.path.join(OUT, "sha256.txt"), "w") as fh:
    for k in sorted(state["sha"]):
        fh.write(f"{state['sha'][k]}  {k}\n")
FINAL.append("sha256.txt")
if HF_REPO_UP:
    retry(lambda: HfApi().upload_folder(repo_id=HF_REPO_UP, folder_path=OUT, allow_patterns=FINAL,
                                        commit_message="resident, meta, tokenizer, sha256"), "final files")
    log("uploaded", FINAL)
state["final_uploaded"] = True
save_state()
for sh in state["res_parts"]:
    os.remove(part_path.format(sh))
for sh in state["mtp_parts"]:
    os.remove(mtp_path.format(sh))
shutil.rmtree(WORK, ignore_errors=True)
os.replace(state_path, os.path.join(STATE_DIR, "_convert_state.done.json"))
log("CONVERT_DONE resident params", meta["resident_params"], "expert params", meta["expert_params"],
    "store GiB", round(NL * NE * REC / 2**30, 2), "ngram GiB", round(NG_ROWS * NG_BPR / 2**30, 2),
    *(("ngram4 GiB", round(NG_ROWS * NG4_BPR / 2**30, 2)) if NGRAM4 else ()))
