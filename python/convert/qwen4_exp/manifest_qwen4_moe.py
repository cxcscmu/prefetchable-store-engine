"""moved-store.json for a Qwen4-35B-A3B folder (qwen4_moe; python/convert/qwen4_exp/convert.py's output), with the
profiles mac, phone and phone-small. manifest.py runs this for a folder whose config.json says qwen4_moe.

  python python/convert/qwen4_exp/manifest.py DIR [--out FILE] [--sha256 FILE] [--size PATH=BYTES ...] [--template]
  python python/convert/qwen4_exp/manifest.py DIR --template --out python/convert/qwen4_moe/moved-store.json
      (the published template: DIR holds only the release's config.json; the store's layout is computed as convert.py
      writes it, every part's sha256 is null and "complete" is false until the conversion is done)

The model: geometry from config.json, the record layout from store/meta.json, the n-gram table from ngram/meta.json (or,
with --template, the same values computed as convert.py computes them). The run settings are the closest model's,
Qwen3.6-35B-A3B (python/convert/qwen3_5_moe/moved-store.json: the same expert count, top-k, record size and hidden size):
its modes (fast: approx:drop:w=0.15; phone-small 0.10), names rules per profile and mode, run-ahead, the prompt path's
values and GPU shares, readers, priority reads and the default router ids (linear_k2, the MLP mlp_k2_h512 after it), each
block marked `carried` with the measurements left in the 35B's manifest. Values that belong to the model and were measured
only on the 35B's files are not carried: phone-small's expert slab (cache_slab: the footprint beside the cache) and the
drafting controller's pass costs (the neutral prior until this model's are measured). The n-gram table's settings are
the Qwen3.8-Flash-Next family's (extras.ngram, its rows read ahead of the PLE layer by token id).

Routers: the planned sets (linear and MLP, lags 1 to 4, as the 35B's) are listed under `pending` until trained; a set
present in DIR/routers/ (<id>.safetensors, train/export_routers.py container) is listed in `routers`, and its engine file
under `derived`. The 4-bit in-memory file for phone-small (resident_q4) is a derived entry: the calibrated export when it
exists (ms_derive resident DIR --bits 4 --from-calibrated FILE), else the plain 4-bit set (ms_derive resident DIR --bits 4).
The mixed in-memory file for fast mode on the Mac (resident_q4m: the matrices resident.mixed_rule names at 8 bits, the
rest at 4; profiles.mac.modes.fast.resident) is another derived entry (ms_derive resident DIR --mixed, or ms_derive
resident-mixed DIR from the folder's resident_q8 and resident_q4 files); exact mode keeps the 8-bit file.

Variants (python/convert/variants.py, docs/FORMAT.md sections 2.1 and 5): with DIR/ngram4/meta.json (convert.py NGRAM4=1,
or the evaluation job's files) the 4-bit n-gram rows are declared as extras.ngram.variants.aff4 and the phone-small profile
reads them (--ngram4-profiles, default phone-small; mac and phone keep the int8 rows); with DIR/store_c3/meta.json the
c3-quantised experts are declared as experts.variants.c3 and the profiles in --c3-profiles read them (default none). A
variant's files are optional parts, and a selecting profile's `parts` list them in place of store/ or ngram/. --template
declares them with --ngram4 / --c3 (layout computed, sha256 null).
"""
import argparse, hashlib, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))
import variants  # noqa: E402  (python/convert/variants.py)
ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("dir")
ap.add_argument("--out", default=None, help="default: DIR/moved-store.json")
ap.add_argument("--sha256", default=None, help="a sha256sum list (sha256.txt) for parts not hashed here")
ap.add_argument("--size", action="append", default=[], help="PATH=BYTES for a part that is not in DIR")
ap.add_argument("--name", default="Qwen4-35B-A3B-prefetchable-store")
ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
ap.add_argument("--revision", default=None)
ap.add_argument("--template", action="store_true", help="no converted files: layout computed, sha256 null, complete false")
ap.add_argument("--expert-bits", type=int, default=4, help="--template: the converter's EXPERT_BITS")
ap.add_argument("--fp8", action="store_true", help="--template: the store converted from the FP8 release (Qwen/Qwen4-35B-A3B-FP8): "
                "fp8_b128 records and FP8 n-gram rows as released")
ap.add_argument("--ngram4", action="store_true", help="--template: declare the 4-bit n-gram rows (ngram4/, extras.ngram.variants.aff4)")
ap.add_argument("--c3", action="store_true", help="--template: declare the c3-quantised experts (store_c3/, experts.variants.c3)")
ap.add_argument("--ngram4-profiles", default="phone-small", help="profiles that read the 4-bit n-gram rows when declared (comma-separated; '' none)")
ap.add_argument("--c3-profiles", default="", help="profiles that read the c3 experts when declared (comma-separated; default none)")
a = ap.parse_args()
D = os.path.abspath(a.dir)
cfg_full = json.load(open(os.path.join(D, "config.json")))
assert cfg_full.get("model_type") == "qwen4_moe", "not a Qwen4-35B-A3B (qwen4_moe) config"
tc = cfg_full.get("text_config", cfg_full)
H, NL, NE, K = tc["hidden_size"], tc["num_hidden_layers"], tc["num_experts"], tc["num_experts_per_tok"]
I, PAGE, G = tc["moe_intermediate_size"], 16384, 64


def layout(bits, fp8=False):
    """store/meta.json and ngram/meta.json's values as convert.py computes them (for --template); fp8: from the FP8 release
    (the fp8_b128 record: codes, then 4 bytes reserved per 128 x 128 block scale, each field 64-byte aligned; n-gram rows
    of dim bytes as released)."""
    shapes = {"gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}
    off, soff, boff, pos = {}, {}, {}, 0
    for k, (r, c) in shapes.items():
        if fp8:
            off[k] = pos
            pos += r * c
            soff[k] = pos
            pos += (r // 128) * (c // 128) * 4
            pos = -(-pos // 64) * 64
            continue
        off[k] = pos
        pos += r * c * bits // 8
        soff[k] = pos
        pos += r * (c // G) * 2
        boff[k] = pos
        pos += r * (c // G) * 2
    meta = {"hidden": H, "intermediate": I, "layers": NL, "experts": NE, "top_k": K, "record_bytes": -(-pos // PAGE) * PAGE,
            "record_bytes_used": pos, "page": PAGE, "offsets": off, "scale_offsets": soff, "bias_offsets": boff, "dtype": f"int{bits}",
            "bits": bits, "group": G, "record_order": ["gate_proj", "up_proj", "down_proj"], "shapes": {k: list(v) for k, v in shapes.items()}}
    if fp8:
        meta.update({"format": "fp8_b128", "dtype": "float8_e4m3fn", "bits": 8, "group": 128, "block": [128, 128], "bias_offsets": None,
                     "scale_dtype": "float32"})
    heads = (tc.get("ngram_size", 3) - 1) * tc.get("heads_per_ngram", 8)
    p, total = tc.get("ngram_vocab_size_base", 20000000) - 1, 0
    for _ in range(heads):
        p += 1
        while not (p >= 2 and (p == 2 or (p % 2 == 1 and all(p % d for d in range(3, math.isqrt(p) + 1, 2))))):
            p += 1
        total += p
    div = tc.get("make_ngram_vocab_size_divisible_by", 128)
    rows = -(-total // div) * div
    shard_rows = rows // tc.get("split_ngram_parts", 128)
    dim = tc.get("ple_embed_dim", H) // heads
    rpp = 8 * shard_rows
    parts = -(-rows // rpp)
    ngm = {"rows": rows, "dim": dim, "bytes_per_row": dim if fp8 else 2 + dim, "rows_per_part": rpp, "parts": parts,
           "part_rows": [min(rpp, rows - q * rpp) for q in range(parts)], "files": [f"ngram/part_{q:02d}.bin" for q in range(parts)]}
    if fp8:
        ngm.update({"precision": "fp8_e4m3_rows", "scale": None, "scale_dtype": "bfloat16"})
    return meta, ngm


if a.template:
    meta, ngm = layout(8 if a.fp8 else a.expert_bits, a.fp8)
else:
    meta = json.load(open(os.path.join(D, "store", "meta.json")))
    ngm = json.load(open(os.path.join(D, "ngram", "meta.json")))
    m0, _ = layout(meta.get("bits", 4), meta.get("format") == "fp8_b128")
    _, n0 = layout(4, ngm.get("precision") == "fp8_e4m3_rows")
    for k in ("record_bytes", "offsets", "scale_offsets", "bias_offsets", "shapes"):
        assert meta[k] == m0[k], f"store/meta.json {k} differs from the layout of this config"
    for k in ("rows", "dim", "bytes_per_row"):
        assert ngm[k] == n0[k], f"ngram/meta.json {k} differs from the table of this config"
# variants: the 4-bit n-gram rows (ngram4/) and the c3-quantised experts (store_c3/), from their meta.json in DIR (--template:
# their layout as convert.py NGRAM4=1 and the evaluation job write it)
NG4 = C3 = None
if a.template:
    if a.ngram4:
        NG4 = dict(ngm, bytes_per_row=4 + ngm["dim"] // 2, files=[f"ngram4/part_{q:02d}.bin" for q in range(ngm["parts"])], precision="aff4_row_ngram",
                   dtype="uint4", layout=f"per row: fp16 scale (2 B) | fp16 bias (2 B) | {ngm['dim'] // 2} B codes, element 2j in the low nibble of byte j; "
                                         "x = code * scale + bias")
    if a.c3:
        C3 = dict(meta, layer_file="store_c3/layer_{L:02d}.bin", quantizer="c3")
else:
    if os.path.exists(os.path.join(D, "ngram4", "meta.json")):
        NG4 = json.load(open(os.path.join(D, "ngram4", "meta.json")))
    if os.path.exists(os.path.join(D, "store_c3", "meta.json")):
        C3 = json.load(open(os.path.join(D, "store_c3", "meta.json")))
BITS = meta.get("bits", 4)
FP8 = meta.get("format") == "fp8_b128"  # the FP8 release's experts as released (convert.py on Qwen/Qwen4-35B-A3B-FP8)
NG_FP8 = ngm.get("precision") == "fp8_e4m3_rows"  # its n-gram rows as released, one bf16 scale for the table
if NG_FP8 and not a.template:
    assert isinstance(ngm.get("scale"), float) and ngm["scale"] > 0, "ngram/meta.json: the FP8 table's scale is missing"
FID = "fp8_b128" if FP8 else f"aff{BITS}_g64"
NG_PREC = "fp8_e4m3_rows" if NG_FP8 else "int8_row_ngram"
if FP8 and a.repo == "Qwen/Qwen4-35B-A3B":
    a.repo = "Qwen/Qwen4-35B-A3B-FP8"
LITE = None if a.template else (json.load(open(os.path.join(D, "store_lite", "meta.json"))) if os.path.exists(os.path.join(D, "store_lite", "meta.json")) else None)
assert meta["hidden"] == H and meta["layers"] == NL and meta["experts"] == NE and meta["top_k"] == K, "store/meta.json is not this config's"
assert (FP8 or (meta["dtype"] == f"int{BITS}" and meta["group"] == 64)) and meta["record_order"] == ["gate_proj", "up_proj", "down_proj"]
REC = meta["record_bytes"]
known = {}
if a.sha256:
    for line in open(a.sha256):
        q = line.split()
        if len(q) == 2:
            known[q[1]] = q[0]
sizes = {}
for s in a.size:
    k, v = s.split("=")
    sizes[k] = int(v)
for f in ngm["files"]:
    sizes.setdefault(f, ngm["part_rows"][ngm["files"].index(f)] * ngm["bytes_per_row"])
for L in range(NL):
    sizes.setdefault(f"store/layer_{L:02d}.bin", NE * REC)
    sizes.setdefault(f"store_c3/layer_{L:02d}.bin", NE * REC)
if NG4:
    for q, f in enumerate(NG4["files"]):
        sizes.setdefault(f, NG4["part_rows"][q] * NG4["bytes_per_row"])


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


ROLE = {"config.json": "config", "generation_config.json": "config", "tokenizer.json": "tokenizer", "tokenizer_config.json": "tokenizer",
        "vocab.json": "tokenizer", "merges.txt": "tokenizer", "tiktoken.model": "tokenizer", "tokenization_qwen4.py": "tokenizer",
        "encoding_qwen4.py": "tokenizer", "README-tokenizer.md": "card", "tokenizer-compat/tokenizer.json": "tokenizer",
        "tokenizer-compat/tokenizer_config.json": "tokenizer", "tokenizer-compat/vocab.json": "tokenizer",
        "tokenizer-compat/merges.txt": "tokenizer", "tokenizer-compat/chat_template.jinja": "chat_template",
        "chat_template.jinja": "chat_template", "LICENSE": "license", "README.md": "card", "store/meta.json": "meta",
        "ngram/meta.json": "meta", "ngram4/meta.json": "meta", "store_c3/meta.json": "meta", "resident.safetensors": "resident", "embeddings.safetensors": "embedding", "sha256.txt": "checksums",
        "convert.py": "legacy", "check.py": "legacy", "check_output.txt": "legacy"}


def part(path, role=None, precision="text", optional=False, **extra):
    full = os.path.join(D, path)
    if os.path.exists(full):
        n, h = os.path.getsize(full), known.get(path) or sha(full)
    else:
        n, h = sizes.get(path), known.get(path)
        if not a.template and ((n is None and h is None) or (optional and (n is None or h is None))):
            return None
    p = {"path": path, "bytes": n, "sha256": h, "role": role or ROLE.get(path, "other"), "precision": precision}
    if optional:
        p["optional"] = True
    p.update(extra)
    return p


SMALL = ["LICENSE", "README.md", "chat_template.jinja", "config.json", "generation_config.json", "merges.txt", "tokenizer.json",
         "tokenizer_config.json", "vocab.json", "README-tokenizer.md", "tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py",
         "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/vocab.json",
         "tokenizer-compat/merges.txt", "tokenizer-compat/chat_template.jinja", "store/meta.json", "ngram/meta.json"]
parts = []
for f in SMALL:
    if a.template or os.path.exists(os.path.join(D, f)) or f in known:
        q = part(f)
        if q:
            parts.append(q)
parts.append(part("resident.safetensors", precision="bf16"))
for L in range(NL):
    parts.append(part(f"store/layer_{L:02d}.bin", role="experts", precision=FID))
for f in ngm["files"]:
    parts.append(part(f, role="extra", precision=NG_PREC))
VARIANT_PARTS = set()  # a variant's files: optional parts, listed in a profile's parts only when it selects the variant
VAR_EX, VAR_NG = {}, {}
if C3:
    VAR_EX["c3"] = variants.experts_entry("c3", "store_c3", C3, meta, FID)
    for f in ["store_c3/meta.json"] + [VAR_EX["c3"]["layer_file"].format(L=L) for L in range(NL)]:
        q = part(f, role="experts" if f.endswith(".bin") else "meta", precision=FID if f.endswith(".bin") else "text", optional=True)
        assert q or a.template, f"{f}: no size or sha256 (a declared variant's files must all be known)"
        if q:
            parts.append(q)
            VARIANT_PARTS.add(f)
if NG4:
    assert not NG_FP8, "the 4-bit n-gram rows beside an FP8 table: not a combination convert.py writes"
    VAR_NG["aff4"] = variants.ngram_entry("aff4", "ngram4", NG4, ngm)
    for f in ["ngram4/meta.json"] + list(NG4["files"]):
        q = part(f, role="extra" if f.endswith(".bin") else "meta", precision=VAR_NG["aff4"]["precision"] if f.endswith(".bin") else "text", optional=True)
        assert q or a.template, f"{f}: no size or sha256 (a declared variant's files must all be known)"
        if q:
            parts.append(q)
            VARIANT_PARTS.add(f)
if LITE:  # light copies for fast mode's mix rule (python/convert/qwen3_5_moe/lite.py): optional parts
    for f in [LITE["layer_file"].format(L=L) for L in range(NL)] + ["store_lite/meta.json"]:
        parts.append(part(f, role="experts" if f.endswith(".bin") else "meta", precision=LITE["format"] if f.endswith(".bin") else "text",
                          optional=True))
mtp_part = part("mtp.safetensors", role="draft_head", precision="bf16", optional=not a.template)
if mtp_part:
    parts.append(mtp_part)
for f in ["convert.py", "check.py", "check_output.txt"]:
    q = part(f, optional=True) if not a.template else None
    if q:
        parts.append(q)

# routers: the planned sets (the 35B's: linear and MLP, lags 1-4); present ones are listed, the others pending
FEAT = {"inputs": ["emb", "h_prev", "h_lag"], "layout": "x = [rmsnorm(emb) * emb_norm.weight, h_prev, h_lag]; h_lag absent for targets t < lag",
        "emb": "the embed_tokens row of the token (bf16 widened to f32)",
        "h": "the MLP hyper-connection's mixed output (the MoE block input); h_prev at target t for the previous token (zero at position 0), h_lag at target t - lag for this token",
        "rms_eps": 1.1920929e-07, "activation": "gelu_erf",
        "output": "z = lin.weight @ x + lin.bias [+ mlp.2.weight @ gelu(mlp.0.weight @ x + mlp.0.bias) + mlp.2.bias]; the top m of z name the experts of target t"}
PLANNED = [(f"mlp_k{k}_h512", "mlp", k, 512) for k in range(1, 5)] + [(f"linear_k{k}", "linear", k, 0) for k in range(1, 5)]
DEFAULT_ROUTERS = ["linear_k2", "mlp_k2_h512"]  # the 35B's default, the MLP of the same lag after it (as Inkling 2 Mini)
routers, pending = [], []
for rid, form, lag, hid in PLANNED:
    e = {"id": rid, "path": f"routers/{rid}.safetensors", "default": rid == DEFAULT_ROUTERS[0], "form": form, "lag": lag, "hidden": hid,
         "index": "layer", "targets": NL, "features": FEAT, "dtypes": "matrices f16, vectors (emb_norm, biases) f32"}
    q = part(e["path"], role="router", precision="f16+f32", optional=True) if not a.template else None
    if q and q["bytes"] is not None:
        parts.append(q)
        routers.append(e)
    else:
        pending.append(dict(e, status="to be trained (train/README.md, A router for a new model); train/export_routers.py container qwen4_moe writes the file"))
if routers and not any(r["default"] for r in routers):
    routers[0]["default"] = True
missing = [p["path"] for p in parts if p["bytes"] is None or p["sha256"] is None]
if missing and not a.template:
    sys.exit(f"no size or sha256 for {missing}: pass --size / --sha256")


def src_sha(path):
    return next((p["sha256"] for p in parts if p["path"] == path), None)


derived = [{"id": "resident_q8", "from": ["resident.safetensors"], "engine_format": "dmres1", "sha256": None,
            "note": "made by the engine (or ms_derive resident DIR) from resident.safetensors on first use"},
           {"id": "resident_q4", "from": ["resident.safetensors"], "engine_format": "dmres1", "bits": 4, "sha256": None, "variant_of": "resident_q8",
            "optional": True, "for": "memory-limited iPhones (the phone-small profile) only; tokens differ from the 8-bit set",
            "made_by": "ms_derive resident DIR --bits 4 --from-calibrated FILE (a calibrated 4-bit export: not made yet); until then "
                       "ms_derive resident DIR --bits 4 (the plain 4-bit set, the same tensors, size and layout)"},
           {"id": "resident_q4m", "from": ["resident.safetensors"], "engine_format": "dmres1", "bits": 4, "rule": "resident.mixed_rule", "sha256": None,
            "variant_of": "resident_q4", "optional": True,
            "for": "fast mode on the Mac (profiles.mac.modes.fast.resident): the matrices resident.mixed_rule names at 8 bits as in resident_q8, "
                   "every other one at 4 bits as in resident_q4; tokens differ from the 8-bit set",
            "made_by": "ms_derive resident DIR --mixed (from resident.safetensors; with --from-calibrated FILE --out FILE, the 4-bit matrices "
                       "from a calibrated export), or ms_derive resident-mixed DIR (from the folder's resident_q8 and resident_q4 files, where "
                       "resident.safetensors is absent: the same bytes when resident_q4 was made by the same quantiser)"}]
if mtp_part:  # the draft head's engine file (ms_derive mtp DIR; the engine derives it on first use)
    derived.append({"id": "mtp_q8", "from": ["mtp.safetensors"], "engine_format": "dmres1", "sha256": None,
                    "note": "the MTP layer: dense matrices by q8_rule, its experts 4-bit affine in memory (derive.cpp derive_mtp)"})
for r in routers:
    derived.append({"id": f"router.{r['id']}.q8", "from": [r["path"]], "engine_format": "dmr1", "sha256": None,
                    "note": f"made by the engine (or ms_derive router DIR {r['id']}) from {r['path']} on first use"})
shipped = []
for d in derived:
    h = src_sha(d["from"][0])
    if not h:
        continue
    name = f"derived/{d['id']}.{d['engine_format']}.{h[:12]}.bin"
    q = part(name, role="derived", precision=d["engine_format"], optional=True, derived_id=d["id"]) if not a.template else None
    if q:
        parts.append(q)
        d["path"], d["bytes"], d["sha256"] = name, q["bytes"], q["sha256"]
        d.pop("note", None)
        shipped.append(d["id"])
emb = part("embeddings.safetensors", precision="bf16", optional=True, tensor="model.language_model.embed_tokens.weight",
           check="its data region equals the bytes of model.language_model.embed_tokens.weight in resident.safetensors")
if emb:
    parts.append(emb)
    derived.append({"id": "embeddings", "from": ["resident.safetensors"], "engine_format": "safetensors", "path": "embeddings.safetensors",
                    "bytes": emb["bytes"], "sha256": emb["sha256"],
                    "made_by": "the embed_tokens table of resident.safetensors as its own safetensors file (ms_derive embeddings DIR --out FILE)"})

# ---------------------------------------------------------------- run settings: the 35B's, carried
q36 = json.load(open(os.path.join(REPO, "python", "convert", "qwen3_5_moe", "moved-store.json")))
CARRIED = "carried from Qwen3.6-35B-A3B's published manifest (python/convert/qwen3_5_moe/moved-store.json, where its measurements are); not measured on this model"


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in ("calibration", "measured", "notes", "note", "status")}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


modes = strip(q36["modes"])
modes["exact"]["definition"] = f"Generated tokens never depend on the cache, the routers or timing: the model's own router picks {K} experts per layer and the engine waits for every one."
modes["fast"]["carried"] = CARRIED
defaults = {k: v for k, v in strip(q36["defaults"]).items() if k != "experts"}
defaults.update({"routers": DEFAULT_ROUTERS, "experts": f"{FID}: " + ("the FP8 release's experts as released (E4M3, a scale per 128 x 128 block)" if FP8
                                                                     else f"our {BITS}-bit affine, groups of 64") + " (store/)", "carried": CARRIED})
prefill = strip(q36["prefill"])
prefill["notes"] = CARRIED + "; the batched prompt pass is the qwen4_exp family's (src/models/qwen4_exp/prefill.cpp)"
# the draft controller's prior and the MTP head's rule, measured on this model (bench/q4/draft_match.py, dmeng --verify-bench)
drafting = {"cost_prior": {"pass_ms_over_step_ms": [0, 1.0, 1.33, 1.72, 2.11, 2.6, 3.05, 3.5, 3.95],
                           "wait_over_step_wait": [0, 1.0, 4.6, 5.9, 7.2, 8.5, 9.8, 11.1, 12.4],
                           "measured": "base M4 MacBook Pro 16 GB, exact mode, 6.6 GB expert cache, 200-token greedy runs on a prose, a code and a chat prompt: compute of a verify pass of n positions over a plain step's (dmeng --verify-bench, warm cache: 1.04/1.33/1.72/2.11/2.76 at n = 1..5; 6..8 extrapolated), and a pass's wait for reads over a plain step's (dmeng --draft head --draft-fixed 1, verify names none: 4.9/4.5/4.6 at n = 2, 6.2/5.5/5.9 at n = 3; 4..8 extrapolated)"},
            "head_rule": "cost",
            "note": "head_rule cost: the MTP head's chain ends where the next draft would not pay for its position and run, on the controller's pass costs and the head's calibrated probabilities (draft.h HeadSource::cost_rule); the head's top-1 probability is close to calibrated on this model (match rate at depth 1: 0.78 prose, 0.89 code, 0.65 chat, mean probability 0.74, 0.84, 0.69)",
            "default_note": "profiles.<p>.drafts = {lookup, head, max}: the mac profile drafts with the head (the MTP layer), at most 3 drafts a pass; the phones leave it off. Measured on the base M4 under the cost rule (exact, 6.6 GB cache, the confidence router arm on both sides, 200 tokens, two alternating off/on pairs per prompt in each of two sessions, the ids identical): prose +14% and +21% tokens/s, code +12% and +12%, chat -1.3% and -0.1% (where drafting does not pay, the head backs off to about plain decoding); at 3.5 GB one chat pair, the head backed off throughout. The head's file is one of the mac profile's parts (the engine refuses a declared head it cannot load)"}
PROF_KEYS = ("when", "mode", "drafts", "resident", "precision", "precision_detail", "names", "modes", "cache", "cache_rule", "min_available_gb",
             "readers", "prefill_gpu", "prefill", "ctx", "run_ahead", "spare_memory")
profiles = {}
for pn, pv in q36["profiles"].items():
    e = strip({k: v for k, v in pv.items() if k in PROF_KEYS})
    e["carried"] = CARRIED
    profiles[pn] = e
profiles["phone-small"]["cache_rule"] = ("locked slab sized at open by the built-in rule (available - in-memory weights - router - 0.3 GB - 0.9 GB margin, "
                                         "clamped to 0.6-8 GB) until this model's footprint beside the cache is measured on the device (the 35B declares a footprint target)")
profiles["mac"]["drafts"] = {"lookup": False, "head": True, "max": 3}  # measured: drafting.default_note
# fast mode on the Mac reads the mixed in-memory file (resident.mixed_rule) when the folder holds it; exact keeps the 8-bit
# one (lossless against it). Measured: resident.mixed_rule.calibration
profiles["mac"].setdefault("modes", {})["fast"] = dict(
    profiles["mac"].get("modes", {}).get("fast", {}), resident="resident_q4m",
    precision="mixed: 4-bit, the matrices of resident.mixed_rule 8-bit",
    note="fast mode reads the mixed in-memory file when the folder holds it, else this profile's resident (resident_q8); exact mode always reads resident_q8")
profiles["phone-small"]["precision_detail"] = "4-bit affine, groups of 64 (calibrated when the export exists, else plain)"


def plist(resident_id):
    """the files a device of the profile reads: the small files, the store, the n-gram parts, the engine-ready files"""
    keep = [p for p in parts if p["role"] in ("config", "tokenizer", "chat_template", "license", "meta", "experts", "extra")
            and p["path"] not in ("vocab.json", "merges.txt") and not p["path"].startswith(("tokenizer-compat/", "store_lite/"))
            and p["path"] not in VARIANT_PARTS]
    rid = next((d for d in derived if d["id"] == resident_id), None)
    if rid and rid.get("path"):
        keep.append(next(p for p in parts if p["path"] == rid["path"]))
    else:
        keep.append(next(p for p in parts if p["path"] == "resident.safetensors"))
    for r in routers:
        if not r["default"]:
            continue
        d = next(d for d in derived if d["id"] == f"router.{r['id']}.q8")
        keep.append(next(p for p in parts if p["path"] == (d.get("path") or r["path"])))
    if emb and rid and rid.get("path"):
        keep.append(emb)
    return keep


for pn, e in profiles.items():
    pl = plist(e.get("resident", "resident_q8"))
    if e.get("drafts", {}).get("head") and mtp_part:  # the draft head's file: a part where the profile drafts with it (the engine refuses a declared head it cannot load)
        md = next((d for d in derived if d["id"] == "mtp_q8"), None)
        pl.append(next((p for p in parts if md and p["path"] == md.get("path")), None) or mtp_part)
    e["parts"] = [{"path": p["path"], "bytes": p["bytes"], "sha256": p["sha256"]} for p in pl]
    e["bytes"] = None if any(p["bytes"] is None for p in pl) else sum(p["bytes"] for p in pl)
    e["bytes_rule"] = "sum of the listed parts' bytes; moved-store.json is fetched first and is not listed"
    opt, notes = [], []
    for mn, mv in e.get("modes", {}).items():  # a mode's own in-memory file, where shipped: optional (without it the mode reads the profile's)
        rd = next((d for d in derived if d["id"] == mv.get("resident") and d.get("path")), None)
        if rd and rd["id"] != e.get("resident"):
            opt.append(next(p for p in parts if p["path"] == rd["path"]))
            notes.append(f"{rd['path']}: the in-memory weights of {mn} mode (profiles.<p>.modes.{mn}.resident); without it {mn} mode reads {e.get('resident', 'resident_q8')}")
    if LITE:  # the light copies: read only by fast mode's mix rule (approx:mix), never by exact mode
        opt += [p for p in parts if p["path"].startswith("store_lite/")]
        notes.append("store_lite/: 4-bit light copies of the experts for fast mode's mix rule (approx:mix); exact mode never reads them")
    if opt:
        e["optional"] = [{"path": p["path"], "bytes": p["bytes"], "sha256": p["sha256"]} for p in opt]
        e["bytes_with_optional"] = None if e["bytes"] is None or any(p["bytes"] is None for p in opt) else e["bytes"] + sum(p["bytes"] for p in opt)
        e["optional_note"] = "; ".join(notes)

types = "".join("L" if t == "linear_attention" else "Q" for t in tc["layer_types"])
off, soff, boff, shp = meta["offsets"], meta["scale_offsets"], meta["bias_offsets"], meta["shapes"]
ple = [int(x) - 1 for x in tc.get("ple_layer_ids", [])]
assert len(ple) == 1, "one PLE layer expected"
fmt = {"kind": "fp8_block", "bits": 8, "group": 128, "code_dtype": "float8_e4m3fn", "scale_dtype": meta.get("scale_dtype") or "float32",
       "code_packing": "one per byte, row-major, as released", "scale_layout": "[rows / 128, cols / 128], row-major, as released (weight_scale_inv)",
       "dequant": "w = e4m3 x scale[row // 128, col // 128] (fp32)", "align": 64, "record_bytes": REC, "record_bytes_used": meta.get("record_bytes_used", REC),
       "matrices": [{"name": n, "shape": shp[k], "codes": off[k], "scales": soff[k]} for n, k in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj"))]} if FP8 else \
      {"kind": "affine", "bits": BITS, "group": 64, "record_bytes": REC, "record_bytes_used": meta.get("record_bytes_used", REC),
       "matrices": [{"name": n, "shape": shp[k], "codes": off[k], "scales": soff[k], "biases": boff[k]}
                    for n, k in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj"))],
       "code_packing": "two per byte, element 2j in the low nibble of byte j" if BITS == 4 else "one per byte, element i in byte i",
       "scale_dtype": "f16", "bias_dtype": "f16", "dequant": "w = code * scale + bias per group of 64 along the input"}
m = {
    "format": "moved-store", "format_version": "1.0", "family": "qwen4_moe", "name": a.name,
    "source": {"repo": a.repo, "revision": a.revision, "license": "apache-2.0", "license_file": "LICENSE"},
    "converter": {"code": "python/convert/qwen4_exp/convert.py (the store, the n-gram parts and resident.safetensors)", "commit": None,
                  "sha256": known.get("convert.py"), "date": None, "expert_bits": BITS},
    "complete": not a.template,
    "parts": parts,
    "model": {"hidden": H, "vocab": tc["vocab_size"], "physical_layers": NL, "steps": NL, "step_layer": None, "step_pass": None,
              "layer_types": types, "layer_type_letters": {"L": "Gated DeltaNet (linear attention)", "Q": "sparse attention (QSA: dense up to the indexer budget, then the indexer's blocks)"},
              "hyper_connections": tc.get("hc_count", 4),
              "embedding": {"file": "resident.safetensors", "tensor": "model.language_model.embed_tokens.weight", "dtype": "bf16"}},
    "experts": {"layer_file": "store/layer_{L:02d}.bin", "experts_per_layer": NE, "top_k": K, "router": "softmax_topk_renorm", "route_scale": 1.0,
                "shared_expert": True, "activation": "swiglu", "page": PAGE, "layer_format": FID, "formats": {FID: fmt}},
    **({"as_released": "the experts (store/) and the n-gram rows (ngram/) are the FP8 release's bytes as released; the dense weights "
                       "(resident.safetensors) are the release's bf16 tensors, which the engine runs as our 8-bit copy (resident.q8_rule)"} if FP8 else {}),
    "resident": {"file": "resident.safetensors", "precision": "bf16",
                 "q8_rule": {"matrices": "every 2-D linear with >= 64 outputs and inputs % 64 == 0, except the released router",
                             "quantiser": "mlx_affine", "bits": 8, "group": 64, "input_cast": "f16", "scale_dtype": "f16",
                             "keep_exact": ["mlp.gate", "mlp.shared_expert_gate", "block_inject_weight", "linear_attn.in_proj_a", "linear_attn.in_proj_b"],
                             "embedding": "not copied: one bf16 row per token is read from resident.safetensors (or embeddings.safetensors)"},
                 "mixed_rule": {"bits": 4, "keep_8bit": ["ahc_d", "ahc_u", "mhc_d", "mhc_u", "fhc_d", "fhc_u", "o", "head"],
                                "match": "a matrix of the in-memory file (its name without .q / .q4, such as 12.ahc_d or 3.o) whose name equals an entry or ends with '.' and an entry",
                                "definition": "resident_q4m: every matrix of q8_rule at 4 bits (as resident_q4: plain, or a calibrated export's codes) except those keep_8bit names: "
                                              "the hyper-connection mixers' down and up matrices (each layer's two and the final one), attention out and the output head, kept at 8 bits exactly as in resident_q8",
                                "calibration": {"measured": "base M4 MacBook Pro 16 GB, the cross-token router on. Quality, teacher-forced on the 8-bit engine's own 1,100-token continuations of a prose and a code prompt, loss change against all-8-bit exact: fast on the 8-bit file 0.00; every matrix at 4 bits (resident_q4) +0.16 / +0.17 exact, +0.16 / +0.22 fast; one group at 4 bits, the rest at 8: the mixers (ahc_d, ahc_u, mhc_d, mhc_u) +0.14 / +0.10 nats, attention out +0.015 / +0.015, the head +0.008 / +0.007, every other group 0.00 to 0.02; this rule: +0.022 / +0.008 exact, +0.008 / +0.006 fast (top choice equal to exact's on 0.945 / 0.975 of positions). Speed, fast mode, 300 generated tokens, 6.6 GB expert cache, drafting on, median of three runs, prose / code / chat: 34.6 / 35.8 / 33.2 tokens/s on this file against 28.5 / 32.6 / 32.5 on the 8-bit file. The head stays at 8 bits because a verify pass of two positions spends 10.1 ms in a 4-bit head against 4.4 ms in the 8-bit one, and a plain step saves only 0.6 ms with it (the screened head)",
                                                "status": "the published file's 4-bit matrices carry calibrated codes (per matrix: error feedback over blocks of 128 columns with an importance-weighted affine fit per group of 64, from 200 calibration windows of 1,024 tokens collected on the bf16 model; same layout as the plain 4-bit set). Against the bf16 release on 320 held-out windows, top-1 agreement changes by -1.07 points from the all-8-bit file's 91.4% with calibrated codes and by -2.38 points with plain ones; on the base M4, fast mode with the calibrated file equals exact's top choice on 0.949 / 0.974 of positions (prose / code), loss change +0.007 / -0.001 nats, at the plain file's speed"}}},
    "routers": routers,
    "extras": {"ngram": {"required": True, "files": "ngram/part_{P:02d}.bin", "parts": ngm["parts"], "rows": ngm["rows"], "rows_per_part": ngm["rows_per_part"],
                         "dim": ngm["dim"], "bytes_per_row": ngm["bytes_per_row"], "precision": NG_PREC,
                         **({"scale": ngm.get("scale"), "scale_dtype": "bfloat16",
                             "layout": "per row: E4M3 codes [dim] as released; x = bf16(e4m3 x scale), the table's one bf16 scale (ngram_embedding.weight_scale)"}
                            if NG_FP8 else {"layout": "per row: f16 scale (2 B) | int8 codes [dim]; x = code * scale"}),
                         "row_of": "the n-gram hash of the token and its two predecessors (transformers Qwen4ExpTextNGramEmbedding): shard-concatenated row id (ngram/meta.json source)",
                         "rows_per_token": (tc.get("ngram_size", 3) - 1) * tc.get("heads_per_ngram", 8), "layer": ple[0],
                         "read": "by token id at the start of each step, ahead of the PLE layer (the rows depend on the ids only)",
                         "hash_constants": "in resident.safetensors (.ple.ple_embedding. tensors); the engine recomputes them and compares",
                         "meta": "ngram/meta.json"},
               "draft_head": None if not mtp_part else {
                   "file": "mtp.safetensors", "kind": "mtp", "layers": tc.get("mtp_num_hidden_layers", 1),
                   "layout": "the release's mtp.* tensors as released (bf16): fc_embedding, fc_hidden, pre_fc_norm_embedding [H], pre_fc_norm_hidden "
                             "[HC H], one QSA decoder layer with hyper-connections and its own MoE (256 experts, fused as the main layers'), the "
                             "final hyper-connection mixer; the output head is the model's",
                   "engine": "the draft head (--draft head, profiles.<p>.drafts.head): src/models/qwen4_exp/mtp.cpp, its engine file mtp_q8 "
                             "(dense matrices by q8_rule, the layer's experts 4-bit affine in memory, about 0.5 GB)",
                   "derived": "mtp_q8"},
               "vision": None},
    "derived": derived,
    "legacy": [p["path"] for p in parts if p["role"] == "legacy"],
    "pending": pending,
    "unknown": [],
    "prefill": prefill,
    "drafting": drafting,
    "modes": modes,
    "profiles": profiles,
    "defaults": defaults,
    "layout": dict(q36["layout"]),
    "generated": {"by": "python/convert/qwen4_exp/manifest.py" + (" --template" if a.template else ""), "date": None},
}
if VAR_EX:  # the declared variants, and the profiles that read them (their parts swapped in: variants.select)
    m["experts"]["quantizer"] = str(meta.get("quantizer") or "minmax").lower()
    m["experts"]["variants"] = VAR_EX
if VAR_NG:
    m["extras"]["ngram"]["variants"] = VAR_NG
for pn in [x for x in a.ngram4_profiles.split(",") if x] if VAR_NG else []:
    variants.select(m, pn, ngram="aff4")
for pn in [x for x in a.c3_profiles.split(",") if x] if VAR_EX else []:
    variants.select(m, pn, experts="c3")
if LITE:  # the light copies' format and where they are (the engine reads them only in approx:mix)
    m["experts"]["formats"][LITE["format"]] = {
        "kind": "affine", "bits": 4, "group": 64, "code_packing": "two per byte, element 2j in the low nibble of byte j", "scale_dtype": "f16",
        "bias_dtype": "f16", "dequant": "w = code * scale + bias per group of 64 along the input", "record_bytes": LITE["record_bytes"],
        "record_bytes_used": LITE["record_bytes_used"],
        "matrices": [{"name": n, "shape": LITE["shapes"][k], "codes": LITE["offsets"][k], "scales": LITE["scale_offsets"][k], "biases": LITE["bias_offsets"][k]}
                     for n, k in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj"))]}
    m["experts"]["lite"] = {"format": LITE["format"], "layer_file": LITE["layer_file"], "source": LITE.get("source")}
out = a.out or os.path.join(D, "moved-store.json")
json.dump(m, open(out, "w"), indent=1)
print(f"{out}: {len(parts)} parts, {len(routers)} router(s) ({len(pending)} pending), profiles " +
      ", ".join(f"{k} {(v['bytes'] or 0) / 1e9:.2f} GB" for k, v in profiles.items()))
