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
"""
import argparse, hashlib, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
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
a = ap.parse_args()
D = os.path.abspath(a.dir)
cfg_full = json.load(open(os.path.join(D, "config.json")))
assert cfg_full.get("model_type") == "qwen4_moe", "not a Qwen4-35B-A3B (qwen4_moe) config"
tc = cfg_full.get("text_config", cfg_full)
H, NL, NE, K = tc["hidden_size"], tc["num_hidden_layers"], tc["num_experts"], tc["num_experts_per_tok"]
I, PAGE, G = tc["moe_intermediate_size"], 16384, 64


def layout(bits):
    """store/meta.json and ngram/meta.json's values as convert.py computes them (for --template)."""
    shapes = {"gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}
    off, soff, boff, pos = {}, {}, {}, 0
    for k, (r, c) in shapes.items():
        off[k] = pos
        pos += r * c * bits // 8
        soff[k] = pos
        pos += r * (c // G) * 2
        boff[k] = pos
        pos += r * (c // G) * 2
    meta = {"hidden": H, "intermediate": I, "layers": NL, "experts": NE, "top_k": K, "record_bytes": -(-pos // PAGE) * PAGE,
            "record_bytes_used": pos, "page": PAGE, "offsets": off, "scale_offsets": soff, "bias_offsets": boff, "dtype": f"int{bits}",
            "bits": bits, "group": G, "record_order": ["gate_proj", "up_proj", "down_proj"], "shapes": {k: list(v) for k, v in shapes.items()}}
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
    ngm = {"rows": rows, "dim": dim, "bytes_per_row": 2 + dim, "rows_per_part": rpp, "parts": parts,
           "part_rows": [min(rpp, rows - q * rpp) for q in range(parts)], "files": [f"ngram/part_{q:02d}.bin" for q in range(parts)]}
    return meta, ngm


if a.template:
    meta, ngm = layout(a.expert_bits)
else:
    meta = json.load(open(os.path.join(D, "store", "meta.json")))
    ngm = json.load(open(os.path.join(D, "ngram", "meta.json")))
    m0, n0 = layout(meta.get("bits", 4))
    for k in (("shapes",) if meta.get("format") == "fp8_b128" else ("record_bytes", "offsets", "scale_offsets", "bias_offsets", "shapes")):
        assert meta[k] == m0[k], f"store/meta.json {k} differs from the layout of this config"
    for k in ("rows", "dim", "bytes_per_row"):
        assert ngm[k] == n0[k], f"ngram/meta.json {k} differs from the table of this config"
BITS = meta.get("bits", 4)
FP8 = meta.get("format") == "fp8_b128"  # TODO(fp8_b128): the official FP8 release's experts; the engine's format is not built yet
FID = "fp8_b128" if FP8 else f"aff{BITS}_g64"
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
        "ngram/meta.json": "meta", "resident.safetensors": "resident", "embeddings.safetensors": "embedding", "sha256.txt": "checksums",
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
    parts.append(part(f, role="extra", precision="int8_row_ngram"))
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
                       "ms_derive resident DIR --bits 4 (the plain 4-bit set, the same tensors, size and layout)"}]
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
defaults.update({"routers": DEFAULT_ROUTERS, "experts": f"{FID}: our {BITS}-bit affine, groups of 64 (store/)", "carried": CARRIED})
prefill = strip(q36["prefill"])
prefill["notes"] = CARRIED + "; the batched prompt pass is the qwen4_exp family's (src/models/qwen4_exp/prefill.cpp)"
drafting = {"cost_prior": None,
            "note": "no measured pass costs declared: the draft controller starts from the neutral prior (a pass of n positions costs n steps) until a session's measured costs (DIR/.dmeng/draft_cost.txt) replace it",
            "default_note": "profiles.<p>.drafts = {lookup, head}: off on every profile until measured on this model (head: the MTP layer, "
                            "mac only when on: the phones leave it off); the family has a multi-position verify pass"}
PROF_KEYS = ("when", "mode", "drafts", "resident", "precision", "precision_detail", "names", "modes", "cache", "cache_rule", "min_available_gb",
             "readers", "prefill_gpu", "prefill", "ctx", "run_ahead", "spare_memory")
profiles = {}
for pn, pv in q36["profiles"].items():
    e = strip({k: v for k, v in pv.items() if k in PROF_KEYS})
    e["carried"] = CARRIED
    profiles[pn] = e
profiles["phone-small"]["cache_rule"] = ("locked slab sized at open by the built-in rule (available - in-memory weights - router - 0.3 GB - 0.9 GB margin, "
                                         "clamped to 0.6-8 GB) until this model's footprint beside the cache is measured on the device (the 35B declares a footprint target)")
profiles["phone-small"]["precision_detail"] = "4-bit affine, groups of 64 (calibrated when the export exists, else plain)"


def plist(resident_id):
    """the files a device of the profile reads: the small files, the store, the n-gram parts, the engine-ready files"""
    keep = [p for p in parts if p["role"] in ("config", "tokenizer", "chat_template", "license", "meta", "experts", "extra")
            and p["path"] not in ("vocab.json", "merges.txt") and not p["path"].startswith("tokenizer-compat/")]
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
    e["parts"] = [{"path": p["path"], "bytes": p["bytes"], "sha256": p["sha256"]} for p in pl]
    e["bytes"] = None if any(p["bytes"] is None for p in pl) else sum(p["bytes"] for p in pl)
    e["bytes_rule"] = "sum of the listed parts' bytes; moved-store.json is fetched first and is not listed"

types = "".join("L" if t == "linear_attention" else "Q" for t in tc["layer_types"])
off, soff, boff, shp = meta["offsets"], meta["scale_offsets"], meta["bias_offsets"], meta["shapes"]
ple = [int(x) - 1 for x in tc.get("ple_layer_ids", [])]
assert len(ple) == 1, "one PLE layer expected"
fmt = {"kind": "fp8", "bits": 8, "block": [128, 128], "record_bytes": REC, "record_bytes_used": meta.get("record_bytes_used", REC),
       "matrices": [{"name": n, "shape": shp[k], "codes": off[k], "scales": soff[k]} for n, k in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj"))],
       "code_packing": "float8 e4m3 as released, one per byte, row-major", "scale_dtype": "f32 per 128 x 128 block, row-major (weight_scale_inv)",
       "dequant": "w = code * scale of its block", "status": "TODO(fp8_b128): provisional layout until the engine's fp8_b128 format (branch planes)"} if FP8 else \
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
    "resident": {"file": "resident.safetensors", "precision": "bf16",
                 "q8_rule": {"matrices": "every 2-D linear with >= 64 outputs and inputs % 64 == 0, except the released router",
                             "quantiser": "mlx_affine", "bits": 8, "group": 64, "input_cast": "f16", "scale_dtype": "f16",
                             "keep_exact": ["mlp.gate", "mlp.shared_expert_gate", "block_inject_weight", "linear_attn.in_proj_a", "linear_attn.in_proj_b"],
                             "embedding": "not copied: one bf16 row per token is read from resident.safetensors (or embeddings.safetensors)"}},
    "routers": routers,
    "extras": {"ngram": {"required": True, "files": "ngram/part_{P:02d}.bin", "parts": ngm["parts"], "rows": ngm["rows"], "rows_per_part": ngm["rows_per_part"],
                         "dim": ngm["dim"], "bytes_per_row": ngm["bytes_per_row"], "precision": "int8_row_ngram",
                         "layout": "per row: f16 scale (2 B) | int8 codes [dim]; x = code * scale",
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
out = a.out or os.path.join(D, "moved-store.json")
json.dump(m, open(out, "w"), indent=1)
print(f"{out}: {len(parts)} parts, {len(routers)} router(s) ({len(pending)} pending), profiles " +
      ", ".join(f"{k} {(v['bytes'] or 0) / 1e9:.2f} GB" for k, v in profiles.items()))
