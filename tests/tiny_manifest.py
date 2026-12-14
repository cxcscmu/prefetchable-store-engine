"""moved-store.json for a tiny random model folder (tests/*/make_tiny.py), from its family's published manifest.

  python tests/tiny_manifest.py MODEL_DIR [--derived-sha FILE]      (python: the standard library only)

The family's manifest (python/convert/<family>/moved-store.json, the weight repo's as published) gives the declared
properties a run resolves from (`modes`, `profiles`, `defaults`, the in-memory rule `resident.q8_rule`, `layout`); this
script replaces what depends on the folder: the parts (every file, its size and sha256), the geometry (`model`,
`experts` from config.json and store/meta.json), the routers the folder holds, `extras` and `derived`. A profile's own
record files (Inkling's phone-small NVFP4 layers) and its part lists are left out: a tiny folder has neither.

Declared variants (python/convert/variants.py): a folder with ngram4/meta.json (4-bit n-gram rows) or store_c3/meta.json
(expert codes of another quantiser) declares them as extras.ngram.variants.aff4 / experts.variants.c3, and keeps the
published profiles' selections of them (phone-small: the 4-bit rows); a folder whose _tiny_main.json (make_tiny.py
TINY_VARIANTS_MAIN=1) names them makes them the folder's own files instead (extras.ngram and experts.layer_file), so every
run reads them. Without the files, the published variants and the selections are left out.

--derived-sha FILE: a `sha256sum` list of the engine-ready files (`ms_derive` output in MODEL_DIR/.dmeng/), written into
`derived[].sha256` so the engine checks each file it uses against it. Without it the hashes are left null (the
engine then derives without a check), as they are before the first derivation.
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python", "convert"))
import variants  # noqa: E402  (python/convert/variants.py)
ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("dir")
ap.add_argument("--derived-sha", default=None)
a = ap.parse_args()
D = os.path.abspath(a.dir)
cfg_full = json.load(open(os.path.join(D, "config.json")))
fam = cfg_full["model_type"]
tc = cfg_full.get("text_config", cfg_full)
meta = json.load(open(os.path.join(D, "store", "meta.json")))
m = json.load(open(os.path.join(REPO, "python", "convert", fam, "moved-store.json")))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


ROLE = {"config.json": "config", "generation_config.json": "config", "hf_quant_config.json": "config", "tokenizer.json": "tokenizer",
        "tokenizer_config.json": "tokenizer", "vocab.json": "tokenizer", "merges.txt": "tokenizer", "chat_template.jinja": "chat_template",
        "store/meta.json": "meta", "store_lite/meta.json": "meta", "ngram/meta.json": "meta", "ngram4/meta.json": "meta", "store_c3/meta.json": "meta", "resident.safetensors": "resident", "mtp.safetensors": "extra",
        "vision.safetensors": "legacy", "sha256.txt": "checksums"}
parts = []
for root, dirs, files in os.walk(D):
    dirs[:] = [d for d in dirs if not d.startswith(".") and d != "derived"]
    for f in sorted(files):
        rel = os.path.relpath(os.path.join(root, f), D)
        if rel == "moved-store.json" or f.startswith(("_", ".")):
            continue
        role = ROLE.get(rel) or ("experts" if rel.startswith(("store/layer_", "store_lite/layer_", "store_c3/layer_")) else "extra" if rel.startswith(("ngram/part_", "ngram4/part_"))
                                 else "router" if rel.startswith("routers") and rel.endswith((".safetensors", ".npz")) else "legacy")
        prec = {"experts": None, "resident": "bf16", "router": "f16+f32"}.get(role, "text")
        parts.append({"path": rel, "bytes": os.path.getsize(os.path.join(D, rel)), "sha256": sha(os.path.join(D, rel)), "role": role, "precision": prec})
parts.sort(key=lambda p: p["path"])
NL = tc["num_hidden_layers"]
known = {}
if a.derived_sha:
    for line in open(a.derived_sha):
        p = line.split()
        if len(p) == 2:
            known[os.path.basename(p[1])] = p[0]

# ---------------------------------------------------------------- geometry: config.json and store/meta.json
if fam in ("qwen3_5_moe", "qwen4_exp", "qwen4_moe"):
    letter = "F" if fam == "qwen3_5_moe" else "Q"
    types = "".join("L" if t == "linear_attention" else letter for t in tc["layer_types"])
    m["model"].update({"hidden": tc["hidden_size"], "vocab": tc["vocab_size"], "physical_layers": NL, "steps": NL, "step_layer": None,
                       "step_pass": None, "layer_types": types})
    off, soff, boff, shp = meta["offsets"], meta["scale_offsets"], meta["bias_offsets"], meta["shapes"]
    bits = meta.get("bits", 4)  # the converter's EXPERT_BITS (qwen3_5_moe, qwen4_exp / qwen4_moe): 8 = one code per byte, format aff8_g64
    fid = f"aff{bits}_g64"
    f = dict(m["experts"]["formats"]["aff4_g64"])
    if meta.get("format") == "fp8_b128":  # the FP8 release's bytes (convert.py on a quantization_config fp8 release)
        fid = "fp8_b128"
        f = {"kind": "fp8_block", "bits": 8, "group": meta["group"], "code_dtype": "float8_e4m3fn", "scale_dtype": meta["scale_dtype"],
             "code_packing": "one per byte, row-major", "scale_layout": "[rows / 128, cols / 128], row-major",
             "dequant": "w = e4m3 x scale[row // 128, col // 128] (fp32)", "align": 64}
    elif bits != 4:
        f.update({"bits": bits, "code_packing": "one per byte, element i in byte i"})
    f.update({"record_bytes": meta["record_bytes"], "record_bytes_used": meta.get("record_bytes_used", meta["record_bytes"]),
              "matrices": [{"name": n, "shape": shp[k], "codes": off[k], "scales": soff[k], **({"biases": boff[k]} if boff else {})}
                           for n, k in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj"))]})
    m["experts"]["formats"] = {fid: f}
    m["experts"].update({"experts_per_layer": tc["num_experts"], "top_k": tc["num_experts_per_tok"], "page": meta.get("page", 16384),
                         "layer_format": fid})
    for p in parts:
        if p["role"] == "experts":
            p["precision"] = fid
    lp = os.path.join(D, "store_lite", "meta.json")
    if os.path.exists(lp):  # light copies (python/convert/qwen3_5_moe/lite.py: fast mode's mix rule)
        lm = json.load(open(lp))
        lf = dict(json.load(open(os.path.join(REPO, "python", "convert", fam, "moved-store.json")))["experts"]["formats"]["aff4_g64"])
        lf.update({"record_bytes": lm["record_bytes"], "record_bytes_used": lm["record_bytes_used"],
                   "matrices": [{"name": n, "shape": lm["shapes"][k], "codes": lm["offsets"][k], "scales": lm["scale_offsets"][k],
                                 "biases": lm["bias_offsets"][k]} for n, k in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj"))]})
        m["experts"]["formats"][lm["format"]] = lf
        m["experts"]["lite"] = {"format": lm["format"], "layer_file": lm["layer_file"], "source": lm["source"]}
        for p in parts:
            if p["path"].startswith("store_lite/layer_"):
                p.update({"precision": lm["format"], "optional": True})
elif fam == "inkling2_loop":
    lc = tc["loop_config"]
    cs, ce, npass = lc["core_start"], lc["core_end"], lc["num_passes"]
    step_layer = list(range(cs)) + list(range(cs, ce)) * npass + list(range(ce, NL))
    step_pass = [-1] * cs + [p for p in range(npass) for _ in range(cs, ce)] + [-1] * (NL - ce)
    glob = [L for L in range(NL) if L not in tc["local_layer_ids"]]
    m["model"].update({"hidden": tc["hidden_size"], "vocab": tc["vocab_size"], "vocab_unpadded": tc["unpadded_vocab_size"],
                       "physical_layers": NL, "steps": len(step_layer), "step_layer": step_layer, "step_pass": step_pass,
                       "layer_types": "".join("G" if L in glob else "S" for L in range(NL))})
    ids = {"nvfp4": "nvfp4_g16", "mxfp8": "mxfp8_g32"}
    fmts = {}
    for kind, fm in meta["formats"].items():
        fl = fm["fields"]
        e = dict(m["experts"]["formats"][ids[kind]])
        e.update({"record_bytes": fm["record_bytes"], "record_bytes_used": fm["record_bytes_used"],
                  "matrices": [{"name": "gate_up", "shape": fm["matrices"]["gate_up"], "interleave": "gate_up_rows",
                                "codes": fl["gate_up.weight"]["offset"], "scales": fl["gate_up.scales"]["offset"]},
                               {"name": "down", "shape": fm["matrices"]["down"], "codes": fl["down.weight"]["offset"], "scales": fl["down.scales"]["offset"]}]})
        if "trailer" in fl:
            e["trailer"] = dict(e["trailer"], offset=fl["trailer"]["offset"])
        fmts[ids[kind]] = e
    m["experts"].update({"formats": fmts, "layer_format": [ids[k] for k in meta["layer_format"]], "experts_per_layer": tc["n_routed_experts"],
                         "top_k": tc["num_experts_per_tok"], "route_scale": tc["route_scale"], "page": meta.get("page", 16384),
                         "activation_caps": {"gate": tc["mlp_gate_softcap"], "up": tc["mlp_up_softcap"]}})
    m["experts"]["router_rule"] = dict(m["experts"].get("router_rule", {}), route_scale=tc["route_scale"])
    for p in parts:
        if p["role"] == "experts":
            p["precision"] = ids[meta["layer_format"][int(p["path"][12:14])]]
else:
    sys.exit(f"{fam}: no tiny manifest rule")
emb_tensor = m["model"]["embedding"]["tensor"]
m["model"]["embedding"] = {"file": "resident.safetensors", "tensor": emb_tensor, "dtype": "bf16"}

# ---------------------------------------------------------------- routers the folder holds (routers/<id>.safetensors|.npz)
rt = []
for p in parts:
    if p["role"] != "router":
        continue
    known_r = m["routers"] + [r for r in m.get("pending") or [] if isinstance(r, dict) and "id" in r]  # entries still to be trained too
    old = next((r for r in known_r if r.get("path") == p["path"]), None)  # the published entry of this file, else a new id
    rid = old["id"] if old else os.path.splitext(os.path.basename(p["path"]))[0]
    old = old or next((r for r in known_r if r["id"] == rid), None) or (m["routers"][0] if m["routers"] else {})
    e = dict(old, id=rid, path=p["path"], default=rid in (m["defaults"].get("routers") or []), targets=m["model"]["steps"])
    e.pop("training", None)
    e.pop("status", None)
    rt.append(e)
if sum(r["default"] for r in rt) > 1:  # exactly one default entry: the first of defaults.routers the folder holds
    first = next(i for i in (m["defaults"].get("routers") or []) if any(r["id"] == i for r in rt))
    for r in rt:
        r["default"] = r["id"] == first
m["routers"] = rt
m["pending"] = [r for r in m.get("pending") or [] if not (isinstance(r, dict) and any(x["id"] == r.get("id") for x in rt))]
m.pop("cross_token_routers", None)  # a tiny folder has none (the engine notes "no file found, left out")
for p in m["profiles"].values():
    for k in ("parts", "bytes", "bytes_rule", "optional", "bytes_with_optional", "optional_note", "experts", "status"):
        p.pop(k, None)
    if fam not in ("qwen4_exp", "qwen4_moe"):
        p.pop("ngram", None)

# ---------------------------------------------------------------- extras
if fam in ("qwen4_exp", "qwen4_moe"):
    ngm = json.load(open(os.path.join(D, "ngram", "meta.json")))
    ple = [int(x) - 1 for x in tc.get("ple_layer_ids", [])]
    m["extras"]["ngram"].update({"files": "ngram/part_{P:02d}.bin", "parts": ngm["parts"], "rows": ngm["rows"], "rows_per_part": ngm["rows_per_part"],
                                 "dim": ngm["dim"], "bytes_per_row": ngm["bytes_per_row"],
                                 "rows_per_token": (tc.get("ngram_size", 3) - 1) * tc.get("heads_per_ngram", 8), "layer": ple[0]})
    fp8_rows = ngm.get("precision") == "fp8_e4m3_rows"  # the FP8 release's rows as released, one bf16 scale for the table
    if fp8_rows:
        m["extras"]["ngram"].update({"precision": "fp8_e4m3_rows", "scale": ngm["scale"], "scale_dtype": "bfloat16", "layout": ngm["layout"]})
    for p in parts:
        if p["role"] == "extra" and p["path"].startswith("ngram/"):
            p["precision"] = "fp8_e4m3_rows" if fp8_rows else "int8_row_ngram"
    # variants: the 4-bit rows (ngram4/) and expert codes of another quantiser (store_c3/), declared, or the folder's own
    m["extras"]["ngram"].pop("variants", None)
    m["experts"].pop("variants", None)
    m["experts"]["quantizer"] = str(meta.get("quantizer") or "minmax").lower()
    main = json.load(open(os.path.join(D, "_tiny_main.json"))) if os.path.exists(os.path.join(D, "_tiny_main.json")) else {}
    ve = ee = None
    if os.path.exists(os.path.join(D, "ngram4", "meta.json")):
        ve = variants.ngram_entry("aff4", "ngram4", json.load(open(os.path.join(D, "ngram4", "meta.json"))), ngm)
    if os.path.exists(os.path.join(D, "store_c3", "meta.json")):
        ee = variants.experts_entry("c3", "store_c3", json.load(open(os.path.join(D, "store_c3", "meta.json"))), meta, m["experts"]["layer_format"])
    for p in parts:
        if p["path"].startswith("ngram4/part_") and ve:
            p.update({"precision": ve["precision"], "optional": not main.get("ngram")})
        if p["path"].startswith("store_c3/") and ee:
            p["optional"] = not main.get("experts")
    if ve and main.get("ngram") == "aff4":  # the 4-bit rows are the folder's table (the int8 parts stay, unread)
        m["extras"]["ngram"].update({k: ve[k] for k in ("files", "precision", "bytes_per_row", "layout", "meta") if k in ve})
        for p in parts:
            if p["path"].startswith("ngram/part_"):
                p["optional"] = True
    elif ve:
        m["extras"]["ngram"]["variants"] = {"aff4": ve}
    if ee and main.get("experts") == "c3":  # the c3 records are the folder's (store/ stays, unread)
        m["experts"].update({"layer_file": ee["layer_file"], "quantizer": ee["quantizer"]})
        for p in parts:
            if p["path"].startswith("store/layer_"):
                p["optional"] = True
    elif ee:
        m["experts"]["variants"] = {"c3": ee}
    for pv in m["profiles"].values():  # a published selection of a variant this folder does not declare: left out
        if pv.get("ngram") and pv["ngram"] not in (m["extras"]["ngram"].get("variants") or {}):
            pv.pop("ngram")
if fam == "inkling2_loop" and not os.path.exists(os.path.join(D, "mtp.safetensors")):
    m["extras"]["draft_head"] = None

# ---------------------------------------------------------------- engine-ready files: what the engine derives, and from what
src = {p["path"]: p["sha256"] for p in parts}
derived = []
for d in m["derived"]:
    if d["id"] == "resident_q8":
        derived.append({k: d[k] for k in ("id", "from", "engine_format") if k in d})
if fam == "qwen4_moe" and "mtp.safetensors" in {p["path"] for p in parts}:  # the MTP layer's draft-head file
    derived.append({"id": "mtp_q8", "from": ["mtp.safetensors"], "engine_format": "dmres1"})
for r in rt:
    derived.append({"id": f"router.{r['id']}.q8", "from": [r["path"]], "engine_format": "dmr1"})
for d in derived:
    name = f"{d['id']}.{d['engine_format']}.{src[d['from'][0]][:12]}.bin"
    d["sha256"] = known.get(name)
    d["made_by"] = "ms_derive (the engine's own derivation) from " + d["from"][0]
m["derived"] = derived
m.update({"name": f"tiny-{fam}", "source": {"repo": m["source"]["repo"], "synthetic": True, "revision": None, "license": m["source"].get("license"), "license_file": None},
          "converter": {"code": f"tests/{fam}/make_tiny.py", "commit": None, "sha256": None, "date": None}, "complete": True, "parts": parts,
          "legacy": [p["path"] for p in parts if p["role"] == "legacy"], "pending": [], "unknown": [], "notes": [],
          "generated": {"by": "tests/tiny_manifest.py", "date": None}})
json.dump(m, open(os.path.join(D, "moved-store.json"), "w"), indent=1)
print(f"{D}/moved-store.json: {fam}, {len(parts)} parts, {len(rt)} router(s), derived sha256 {'set' if known else 'unset'}")
