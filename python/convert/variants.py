"""Declared alternatives of a store folder's files, and the profiles that select them (docs/FORMAT.md sections 2.1 and 5).

  python3 python/convert/variants.py DIR [--experts ID] [--ngram ID] [--select PROFILE ...] [--sha256 FILE] [--dry-run]
      (python: the standard library only)

Two kinds, each another folder beside the folder's own files:

  experts.variants.<id>         another layer folder of records byte-compatible with store/ (the same record format id),
                                whose codes another quantiser made: {layer_file, format, quantizer, meta}. c3: store_c3/,
                                importance-weighted error-feedback codes (python/convert/qwen4_exp/check.py validates such
                                a store structurally: --store store_c3 --quantizer c3)
  extras.ngram.variants.<id>    the n-gram table in another row format, rows in the same order and parts: {files, precision,
                                bytes_per_row, ...} replacing extras.ngram's. aff4: ngram4/, 4-bit affine rows (fp16 scale,
                                fp16 bias, 4-bit codes; precision aff4_row_ngram)

A profile selects them with profiles.<p>.experts.variant and profiles.<p>.ngram; the engine reads the selected files for that
profile (Manifest::apply_profile_experts / apply_profile_ngram), and the profile's `parts` (what python/fetch.py and the
iPhone app download) list the variant's files in place of the folder's own.

The command edits DIR/moved-store.json in place (the old one kept as .moved-store.json.bak): it declares the variants whose
meta.json is in DIR (--experts c3 needs DIR/store_c3/meta.json, --ngram aff4 DIR/ngram4/meta.json; both by default when
present), lists their files as optional parts (size from the files, which must all be there; sha256 from --sha256, a
sha256sum list such as the weight repo's sha256.txt, else hashed here), and with --select makes those profiles read them.
python/convert/qwen4_exp/manifest.py uses the same functions when it writes a whole manifest.
"""
import argparse, hashlib, json, os, shutil, sys

EXPERT_FOLDERS = {"c3": "store_c3"}  # variant id -> folder
NGRAM_FOLDERS = {"aff4": "ngram4"}
NGRAM_PREC = {"aff4": "aff4_row_ngram"}
LAYOUT_KEYS = ("record_bytes", "offsets", "scale_offsets", "bias_offsets", "shapes", "bits", "group", "record_order")


def ngram_precision(nm):
    """the row format of an n-gram meta.json: its precision, else from its dtype and row size (the evaluation job's
    ngram4/meta.json gives dtype uint4 and 4 + dim / 2 bytes per row, no precision key)"""
    if nm.get("precision"):
        return nm["precision"]
    if nm.get("dtype") == "uint4" and nm.get("bytes_per_row") == 4 + nm["dim"] // 2:
        return "aff4_row_ngram"
    if nm.get("dtype") == "int8" and nm.get("bytes_per_row") == 2 + nm["dim"]:
        return "int8_row_ngram"
    raise SystemExit(f"cannot tell the row format of an n-gram table with dtype {nm.get('dtype')}, {nm.get('bytes_per_row')} B per row")


def experts_entry(vid, folder, vm, base_meta, fid):
    """experts.variants.<vid> from the variant's meta.json; its record layout must be store/'s (byte-compatible records)"""
    if base_meta is not None:
        diff = [k for k in LAYOUT_KEYS if base_meta.get(k) != vm.get(k)]
        if diff:
            raise SystemExit(f"{folder}/meta.json: the record layout differs from store/meta.json's in {diff}")
    e = {"layer_file": vm.get("layer_file") or f"{folder}/layer_{{L:02d}}.bin", "format": fid,
         "quantizer": str(vm.get("quantizer") or "minmax").lower(), "meta": f"{folder}/meta.json"}
    for k in ("quantizer_rule", "calibration", "evaluated_as"):
        if vm.get(k) is not None:
            e[k] = vm[k]
    e["check"] = f"python/convert/qwen4_exp/check.py --out DIR --store {folder} --quantizer {e['quantizer']} --release RELEASE (structural)"
    return e


def ngram_entry(vid, folder, nm, base_ngram):
    """extras.ngram.variants.<vid> from the table's meta.json; rows, dim and parts must be the folder's table's"""
    for k in ("rows", "dim", "rows_per_part", "parts"):
        if base_ngram is not None and base_ngram.get(k) is not None and nm.get(k) != base_ngram.get(k):
            raise SystemExit(f"{folder}/meta.json: {k} {nm.get(k)} differs from extras.ngram's {base_ngram.get(k)}")
    prec = ngram_precision(nm)
    e = {"files": f"{folder}/part_{{P:02d}}.bin", "precision": prec, "parts": nm["parts"], "rows": nm["rows"], "rows_per_part": nm["rows_per_part"],
         "dim": nm["dim"], "bytes_per_row": nm["bytes_per_row"], "meta": f"{folder}/meta.json"}
    for k in ("layout", "quantizer", "evaluated_as"):
        if nm.get(k) is not None:
            e[k] = nm[k]
    return e


def variant_paths(m, kind, vid):
    """the files of a declared variant (layer files or part files), in order"""
    if kind == "experts":
        v = m["experts"]["variants"][vid]
        return [v["layer_file"].format(L=L) for L in range(m["model"]["physical_layers"])]
    v = m["extras"]["ngram"]["variants"][vid]
    return [v["files"].format(P=P) for P in range(v.get("parts") or m["extras"]["ngram"]["parts"])]


def own_paths(m, kind):
    if kind == "experts":
        return [m["experts"]["layer_file"].format(L=L) for L in range(m["model"]["physical_layers"])]
    ng = m["extras"]["ngram"]
    return [ng["files"].format(P=P) for P in range(ng["parts"])]


def select(m, profile, experts=None, ngram=None):
    """profile <profile> reads the variants named: its selection keys, and its `parts` list with the variant's files in
    place of the folder's own (in the same position; the variant's meta.json added)"""
    pv = m["profiles"][profile]
    byp = {p["path"]: p for p in m["parts"]}
    for kind, vid in (("experts", experts), ("ngram", ngram)):
        if not vid:
            continue
        if kind == "experts":
            assert vid in (m["experts"].get("variants") or {}), f"experts.variants has no {vid}"
            pv.setdefault("experts", {})["variant"] = vid
            meta_path = m["experts"]["variants"][vid].get("meta")
        else:
            assert vid in (m["extras"]["ngram"].get("variants") or {}), f"extras.ngram.variants has no {vid}"
            pv["ngram"] = vid
            meta_path = m["extras"]["ngram"]["variants"][vid].get("meta")
        if "parts" not in pv:
            continue
        old, new = own_paths(m, kind), variant_paths(m, kind, vid)
        swap = dict(zip(old, new))
        out = []
        for q in pv["parts"]:
            path = q["path"] if isinstance(q, dict) else q
            if path in swap:
                src = byp.get(swap[path], {"path": swap[path], "bytes": None, "sha256": None})
                q = {"path": src["path"], "bytes": src.get("bytes"), "sha256": src.get("sha256")} if isinstance(q, dict) else src["path"]
            out.append(q)
        if meta_path and meta_path in byp and not any((q["path"] if isinstance(q, dict) else q) == meta_path for q in out):
            src = byp[meta_path]
            out.append({"path": src["path"], "bytes": src["bytes"], "sha256": src["sha256"]} if out and isinstance(out[0], dict) else src["path"])
        pv["parts"] = out
        if all(isinstance(q, dict) for q in out):
            pv["bytes"] = None if any(q["bytes"] is None for q in out) else sum(q["bytes"] for q in out)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(prog="python/convert/variants.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--experts", default=None, help="the experts variant to declare (c3); default: every one whose meta.json is in DIR")
    ap.add_argument("--ngram", default=None, help="the n-gram variant to declare (aff4); default: every one whose meta.json is in DIR")
    ap.add_argument("--select", action="append", default=[], help="a profile that reads the declared variants (repeatable)")
    ap.add_argument("--sha256", default=None, help="a sha256sum list for the variant files (else they are hashed here)")
    ap.add_argument("--dry-run", action="store_true", help="print what would change, write nothing")
    a = ap.parse_args()
    D = os.path.abspath(a.dir)
    mp = os.path.join(D, "moved-store.json")
    m = json.load(open(mp))
    known = {}
    if a.sha256:
        for line in open(a.sha256):
            q = line.split()
            if len(q) == 2:
                known[q[1].lstrip("*")] = q[0]
    ex_ids = [a.experts] if a.experts else [v for v, f in EXPERT_FOLDERS.items() if os.path.exists(os.path.join(D, f, "meta.json"))]
    ng_ids = [a.ngram] if a.ngram else [v for v, f in NGRAM_FOLDERS.items() if os.path.exists(os.path.join(D, f, "meta.json"))]
    if not ex_ids and not ng_ids:
        sys.exit(f"{D}: no variant meta.json found (store_c3/meta.json, ngram4/meta.json)")
    byp = {p["path"]: p for p in m["parts"]}

    def add_part(path, role, precision):
        full = os.path.join(D, path)
        if not os.path.exists(full):
            sys.exit(f"{full}: missing (every file of a declared variant must be in the folder)")
        p = {"path": path, "bytes": os.path.getsize(full), "sha256": known.get(path) or sha(full), "role": role, "precision": precision, "optional": True}
        if path in byp:
            byp[path].update(p)
        else:
            m["parts"].append(p)
            byp[path] = p
        print(f"  part {path}: {p['bytes']} B")

    base_meta = json.load(open(os.path.join(D, "store", "meta.json"))) if os.path.exists(os.path.join(D, "store", "meta.json")) else None
    fid = m["experts"]["layer_format"] if isinstance(m["experts"]["layer_format"], str) else m["experts"]["layer_format"][0]
    for vid in ex_ids:
        folder = EXPERT_FOLDERS.get(vid, f"store_{vid}")
        vm = json.load(open(os.path.join(D, folder, "meta.json")))
        e = experts_entry(vid, folder, vm, base_meta, fid)
        m["experts"].setdefault("variants", {})[vid] = e
        print(f"experts.variants.{vid}: {e['layer_file']}, format {fid}, quantizer {e['quantizer']}")
        add_part(e["meta"], "meta", "text")
        for path in variant_paths(m, "experts", vid):
            add_part(path, "experts", fid)
    for vid in ng_ids:
        folder = NGRAM_FOLDERS.get(vid, f"ngram_{vid}")
        nm = json.load(open(os.path.join(D, folder, "meta.json")))
        e = ngram_entry(vid, folder, nm, m["extras"]["ngram"])
        m["extras"]["ngram"].setdefault("variants", {})[vid] = e
        print(f"extras.ngram.variants.{vid}: {e['files']}, {e['precision']}, {e['bytes_per_row']} B per row")
        add_part(e["meta"], "meta", "text")
        for path in variant_paths(m, "ngram", vid):
            add_part(path, "extra", e["precision"])
    for pn in a.select:
        if pn not in m.get("profiles", {}):
            sys.exit(f"no profile {pn} (the manifest has {', '.join(m.get('profiles', {}))})")
        select(m, pn, experts=ex_ids[0] if ex_ids else None, ngram=ng_ids[0] if ng_ids else None)
        print(f"profile {pn}: reads " + ", ".join(x for x in ((f"experts variant {ex_ids[0]}" if ex_ids else ""), (f"n-gram variant {ng_ids[0]}" if ng_ids else "")) if x))
    if a.dry_run:
        return
    shutil.copy(mp, os.path.join(D, ".moved-store.json.bak"))
    json.dump(m, open(mp, "w"), indent=1)
    print(f"{mp}: written (the previous one in .moved-store.json.bak)")


if __name__ == "__main__":
    main()
