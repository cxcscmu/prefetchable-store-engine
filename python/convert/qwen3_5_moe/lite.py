"""Light copies of an FP8 store's experts for fast mode's mix rule (approx:mix): every expert again as an affine 4-bit
group-64 record (aff4_g64, the 35B's 4-bit layout) in store_lite/layer_XX.bin, beside the fp8_b128 records.

  python lite.py --model FOLDER                      the FP8 records dequantised (w = e4m3 x scale, fp32) and quantised
                                                     with convert.py's 4-bit rule (MLX affine, group 64)
  python lite.py --model FOLDER --from AFF4_FOLDER   the layer files of a 4-bit store of the same model (convert.py on the
                                                     bf16 release: one quantisation from bf16 instead of two) copied

FOLDER is a converted FP8 store (store/meta.json format fp8_b128). Writes FOLDER/store_lite/layer_XX.bin and
store_lite/meta.json, checks one expert (the light copy against the FP8 record's weights: relative RMS within the 4-bit
bound, a neighbouring expert's copy far off, zero padding), and, when FOLDER/moved-store.json exists, adds the format
(experts.formats.aff4_g64), experts.lite {format, layer_file} and the files as parts (role experts, optional). The engine
reads the copies only in the mix rule; exact mode never does. Needs numpy only.
"""
import argparse, hashlib, json, os, shutil, sys

import numpy as np

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--model", required=True)
ap.add_argument("--from", dest="src", default=None)
ap.add_argument("--expert", type=int, default=7)
a = ap.parse_args()
D = os.path.abspath(a.model)
meta = json.load(open(os.path.join(D, "store", "meta.json")))
assert meta.get("format") == "fp8_b128", "an fp8_b128 store expected (convert.py on an FP8 release)"
H, I, NL, NE, FB = meta["hidden"], meta["intermediate"], meta["layers"], meta["experts"], meta["block"][0]
REC8, S32 = meta["record_bytes"], meta["scale_dtype"] == "float32"
PAGE, G = 16384, 64
SHAPES = {"gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}
OFF, SOFF, BOFF, pos = {}, {}, {}, 0
for kind, (r, c) in SHAPES.items():  # convert.py's 4-bit record: codes, fp16 scales, fp16 biases per matrix
    OFF[kind] = pos
    pos += r * c // 2
    SOFF[kind] = pos
    pos += r * (c // G) * 2
    BOFF[kind] = pos
    pos += r * (c // G) * 2
REC_USED, REC = pos, -(-pos // PAGE) * PAGE
OUT = os.path.join(D, "store_lite")
os.makedirs(OUT, exist_ok=True)

E4M3 = np.zeros(256, dtype=np.float32)
for b in range(256):
    x = (b & 7) / 8.0 * 2.0 ** -6 if (b >> 3) & 15 == 0 else (1 + (b & 7) / 8.0) * 2.0 ** (((b >> 3) & 15) - 7)
    E4M3[b] = np.nan if (b & 0x7F) == 0x7F else (-x if b >> 7 else x)


def fp8_weights(rec, kind):
    r, c = SHAPES[kind]
    codes = np.frombuffer(rec, dtype=np.uint8, count=r * c, offset=meta["offsets"][kind]).reshape(r, c)
    n = (r // FB) * (c // FB)
    sb = np.frombuffer(rec, dtype="<u4" if S32 else "<u2", count=n, offset=meta["scale_offsets"][kind]).reshape(r // FB, c // FB)
    sc = sb.view(np.float32) if S32 else (sb.astype(np.uint32) << 16).view(np.float32)
    return E4M3[codes] * np.repeat(np.repeat(sc, FB, 0), FB, 1)


def q4(w):
    """convert.py's q4 in numpy: per group of 64 along cols, scale = (max - min) / 15 and bias = min rounded to fp16,
    codes round-half-even((w - bias) / scale) clamped to 0..15, packed two per byte (element 2j in the low nibble)."""
    r, c = w.shape
    wg = w.reshape(r, c // G, G)
    lo, hi = wg.min(-1), wg.max(-1)
    s16, b16 = ((hi - lo) / np.float32(15.0)).astype(np.float16), lo.astype(np.float16)
    s, b = s16.astype(np.float32), b16.astype(np.float32)
    q = np.clip(np.round((wg - b[..., None]) / np.where(s > 0, s, 1)[..., None]), 0, 15).astype(np.uint8).reshape(r, c)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8), s16, b16


def a4_weights(rec, kind):
    r, c = SHAPES[kind]
    p = np.frombuffer(rec, dtype=np.uint8, count=r * c // 2, offset=OFF[kind]).reshape(r, c // 2)
    q = np.empty((r, c), dtype=np.float32)
    q[:, 0::2], q[:, 1::2] = p & 15, p >> 4
    s = np.frombuffer(rec, dtype="<f2", count=r * c // G, offset=SOFF[kind]).reshape(r, c // G).astype(np.float32)
    b = np.frombuffer(rec, dtype="<f2", count=r * c // G, offset=BOFF[kind]).reshape(r, c // G).astype(np.float32)
    return (q.reshape(r, c // G, G) * s[..., None] + b[..., None]).reshape(r, c)


src_note = None
if a.src:
    sm = json.load(open(os.path.join(a.src, "store", "meta.json")))
    want = {"hidden": H, "intermediate": I, "layers": NL, "experts": NE, "record_bytes": REC, "offsets": OFF, "scale_offsets": SOFF,
            "bias_offsets": BOFF}
    bad = {k: (sm.get(k), v) for k, v in want.items() if sm.get(k) != v}
    assert sm.get("bits", 4) == 4 and not bad, f"--from: not a 4-bit store of this model: {bad}"
    for L in range(NL):
        shutil.copyfile(os.path.join(a.src, "store", f"layer_{L:02d}.bin"), os.path.join(OUT, f"layer_{L:02d}.bin"))
    src_note = f"copied from the 4-bit store {os.path.abspath(a.src)} ({sm.get('repo')}@{sm.get('revision')})"
else:
    for L in range(NL):
        with open(os.path.join(D, "store", f"layer_{L:02d}.bin"), "rb") as fi, open(os.path.join(OUT, f"layer_{L:02d}.bin"), "wb") as fo:
            for e in range(NE):
                rec8 = fi.read(REC8)
                out = bytearray(REC)
                for kind in SHAPES:
                    codes, s16, b16 = q4(fp8_weights(rec8, kind))
                    for off, arr in ((OFF[kind], codes), (SOFF[kind], s16), (BOFF[kind], b16)):
                        raw = arr.tobytes()
                        out[off: off + len(raw)] = raw
                fo.write(out)
        print(f"layer {L}: {NE} light copies", flush=True)
    src_note = "the FP8 records dequantised (e4m3 x scale, fp32) and quantised with convert.py's 4-bit rule"
lm = {"format": "aff4_g64", "of": "fp8_b128", "source": src_note, "hidden": H, "intermediate": I, "layers": NL, "experts": NE,
      "record_bytes": REC, "record_bytes_used": REC_USED, "page": PAGE, "offsets": OFF, "scale_offsets": SOFF, "bias_offsets": BOFF,
      "dtype": "int4", "bits": 4, "group": G, "scale_dtype": "float16", "record_order": list(SHAPES), "shapes": {k: list(v) for k, v in SHAPES.items()},
      "layer_file": "store_lite/layer_{L:02d}.bin"}
json.dump(lm, open(os.path.join(OUT, "meta.json"), "w"), indent=1)

# the check: one expert's copy against its FP8 record
ok = True
with open(os.path.join(D, "store", "layer_00.bin"), "rb") as f8, open(os.path.join(OUT, "layer_00.bin"), "rb") as f4:
    assert os.path.getsize(os.path.join(OUT, "layer_00.bin")) == NE * REC
    e, nb = a.expert % NE, (a.expert + 1) % NE
    r8 = (f8.seek(e * REC8), f8.read(REC8))[1]
    r4, n4 = (f4.seek(e * REC), f4.read(REC))[1], (f4.seek(nb * REC), f4.read(REC))[1]
for kind in SHAPES:
    w, w4, wn = fp8_weights(r8, kind), a4_weights(r4, kind), a4_weights(n4, kind)
    rel = float(np.sqrt(((w4 - w) ** 2).sum() / (w ** 2).sum()))
    ctl = float(np.sqrt(((wn - w) ** 2).sum() / (w ** 2).sum()))
    print(f"  {kind:10s} light copy vs the FP8 weights: rel RMS {rel * 100:.2f}%  (expert {nb}'s copy: {ctl * 100:.0f}%, must be large)")
    if rel > 0.15 or ctl < 0.5:
        ok = False
        print("FAIL", kind)
if any(r4[REC_USED:]):
    ok = False
    print("FAIL padding not zero")
print("LITE CHECK", "PASS" if ok else "FAIL")
if not ok:
    sys.exit(1)

mp = os.path.join(D, "moved-store.json")
if os.path.exists(mp):  # the manifest: the format, experts.lite and the parts
    m = json.load(open(mp))
    f = {"kind": "affine", "bits": 4, "group": G, "code_packing": "two per byte, element 2j in the low nibble", "scale_dtype": "float16",
         "bias_dtype": "float16", "dequant": "w = code x scale + bias", "record_bytes": REC, "record_bytes_used": REC_USED,
         "matrices": [{"name": n, "shape": list(SHAPES[k]), "codes": OFF[k], "scales": SOFF[k], "biases": BOFF[k]}
                      for n, k in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj"))]}
    m["experts"]["formats"]["aff4_g64"] = f
    m["experts"]["lite"] = {"format": "aff4_g64", "layer_file": "store_lite/layer_{L:02d}.bin", "source": src_note}
    m["parts"] = [p for p in m["parts"] if not p["path"].startswith("store_lite/")]
    for rel in [f"store_lite/layer_{L:02d}.bin" for L in range(NL)] + ["store_lite/meta.json"]:
        h = hashlib.sha256()
        with open(os.path.join(D, rel), "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        m["parts"].append({"path": rel, "bytes": os.path.getsize(os.path.join(D, rel)), "sha256": h.hexdigest(),
                           "role": "experts" if rel.endswith(".bin") else "meta", "precision": "aff4_g64" if rel.endswith(".bin") else "text",
                           "optional": True})
    m["parts"].sort(key=lambda p: p["path"])
    json.dump(m, open(mp, "w"), indent=1)
    print("moved-store.json: experts.lite and", NL + 1, "parts added")
