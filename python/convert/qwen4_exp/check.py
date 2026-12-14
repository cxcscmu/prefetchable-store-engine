"""Gate G1 check for the Qwen3.8-Flash-Next / Qwen4-35B-A3B store (run by convert.py once layer 0 and n-gram part 0 are
written), int4 experts (int8 with EXPERT_BITS=8).

  python check.py --out <OUT> --ref <STATE_DIR>/_ref [--expert 7]

1. Expert record: reads expert E of store/layer_00.bin, unpacks the int4 codes with its own bit arithmetic (uint32, element
   i at bits 4i; int8: one byte per element), dequantises w = code * scale + bias per group of 64, and compares with the bf16 originals (gate = rows
   0:I of experts.gate_up_proj[E], up = rows I:2I, down = experts.down_proj[E]) saved during conversion: max abs error and
   relative RMS error. It also re-quantises the originals independently (numpy) and requires bit-identical codes, scales
   and biases, so the numbers measure 4-bit (8-bit) group-64 rounding and nothing else. Record padding must be zero, and the
   first and last records of the layer must be populated.
2. N-gram part 0: 1,000 random rows (fixed seed in convert.py) read back from ngram/part_00.bin (fp16 scale | int8 codes),
   dequantised and compared with the bf16 rows; independent re-quantisation must match exactly.
From the FP8 release (store/meta.json format fp8_b128): 1. instead requires expert E's record to hold the release's bytes
(codes and block scales, bf16 or fp32 as released, saved during conversion) exactly, every code finite under this file's own
E4M3 table, a neighbouring record decoding to a different matrix, padding zero, first and last records populated
(python/convert/qwen3_5_moe/check.py's FP8 check). The FP8 n-gram table (ngram/meta.json precision fp8_e4m3_rows): 2.
instead requires the rows to be the release's bytes exactly, the table's one bf16 scale recorded, every row finite.
3. The 4-bit n-gram rows (ngram4/meta.json, NGRAM4=1 in convert.py): the same 1,000 rows of ngram4/part_00.bin (fp16
   scale | fp16 bias | 4-bit codes) against an independent re-quantisation of the bf16 rows (min/max per row, round half
   to even, scale 0 -> code 0): bit-identical scale, bias and codes; the dequantisation error reported.

A store whose expert codes were not made by the min/max rule (store/meta.json `quantizer`, or --quantizer: e.g. "c3",
an importance-weighted error-feedback quantiser; such a store is another layer folder, --store store_c3, byte-compatible
with store/): 1. instead validates the store structurally: its meta.json's record layout equal to store/meta.json's (when
there), every layer file present of experts x record bytes, in the checked layer every record's padding zero and every
scale and bias finite, the first and last records populated; expert E dequantised (w = code * scale + bias) within --tol
relative RMS of its bf16 original, beside the min/max rule's error on the same matrix (information), and layout controls
(the gate and up of the bf16 expert, and the neighbouring expert's bf16 when the release is given, much farther). The
bf16 originals come from --ref (the converter's copies of layer 0's expert --expert) or --release (a local bf16 release
folder with model.safetensors.index.json: any --layer and --expert). Without references the n-gram checks are skipped.

  python check.py --out DIR --store store_c3 --quantizer c3 --release RELEASE_DIR [--layer L] [--expert E] [--all-layers]

Exit 0 only if every check passes.
"""
import argparse, glob, json, os, sys

import numpy as np
import torch
from safetensors.torch import load_file

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--ref", default=None, help="the converter's bf16 copies (STATE_DIR/_ref)")
ap.add_argument("--release", default=None, help="a local bf16 release folder (model.safetensors.index.json): the bf16 experts from it")
ap.add_argument("--expert", type=int, default=7)
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--store", default="store", help="the layer folder to check (default store; e.g. store_c3)")
ap.add_argument("--quantizer", default=None, help="minmax (codes re-derived bit for bit) or another rule's name (structural "
                "check); default: the store's meta.json quantizer, else minmax")
ap.add_argument("--tol", type=float, default=None, help="structural check: the largest relative RMS error against bf16 "
                "(default 0.15 at 4 bits, the same in quantisation steps at 8)")
ap.add_argument("--all-layers", action="store_true", help="structural check: padding and finite scales in every layer, not only --layer")
a = ap.parse_args()
assert a.ref or a.release, "--ref or --release: where the bf16 originals are"
meta = json.load(open(os.path.join(a.out, a.store, "meta.json")))
ngm = json.load(open(os.path.join(a.out, "ngram", "meta.json")))
G, REC, I, H, NE = meta["group"], meta["record_bytes"], meta["intermediate"], meta["hidden"], meta["experts"]
BITS = meta.get("bits", 4)
LEVELS = (1 << BITS) - 1
FP8 = meta.get("format") == "fp8_b128"
QUANT = (a.quantizer or str(meta.get("quantizer") or "minmax")).lower()
MINMAX = QUANT == "minmax"
assert (FP8 or meta["dtype"] == f"int{BITS}") and BITS in (4, 8) and meta["record_order"] == ["gate_proj", "up_proj", "down_proj"], meta
assert not (FP8 and not MINMAX), "an FP8 store holds the release's bytes: no quantiser to name"
ok = True


def fail(msg):
    global ok
    ok = False
    print("FAIL", msg)


def stats(name, w, w_hat):
    err = w_hat - w
    rel = float(np.sqrt((err.astype(np.float64) ** 2).sum() / (w.astype(np.float64) ** 2).sum()))
    print(f"  {name:10s} shape {list(w.shape)}  max|w| {np.abs(w).max():.4g}  max abs err {np.abs(err).max():.4g}  "
          f"rel RMS err {rel * 100:.3f}%  mean abs err {np.abs(err).mean():.3g}")
    return rel


def bf16_expert(L, E):
    """the bf16 originals of expert E of layer L: {gate_proj, up_proj, down_proj} float32, from --release or --ref"""
    if a.release:
        from safetensors import safe_open
        wm = json.load(open(os.path.join(a.release, "model.safetensors.index.json")))["weight_map"]
        out = {}
        for name in ("gate_up_proj", "down_proj"):
            k = f"model.language_model.layers.{L}.mlp.experts.{name}"
            with safe_open(os.path.join(a.release, wm[k]), framework="pt") as f:
                out[name] = f.get_slice(k)[E].float().numpy()
        gu, dn = out["gate_up_proj"], out["down_proj"]
    else:
        assert (L, E) == (a.layer, a.expert)
        gu = load_file(os.path.join(a.ref, f"l{L}_e{E}_gate_up_proj.safetensors"))["gate_up_proj"].float().numpy()
        dn = load_file(os.path.join(a.ref, f"l{L}_e{E}_down_proj.safetensors"))["down_proj"].float().numpy()
    return {"gate_proj": gu[:I], "up_proj": gu[I:], "down_proj": dn}


def unpack(rec, kind):
    """codes (uint32 [r, c]), scales, biases (fp16 [r, c / G]) of one matrix of a record, with this file's own bit arithmetic"""
    r, c = meta["shapes"][kind]
    if BITS == 8:
        codes = np.frombuffer(rec, dtype=np.uint8, count=r * c, offset=meta["offsets"][kind]).reshape(r, c).astype(np.uint32)
    else:
        words = np.frombuffer(rec, dtype="<u4", count=r * c // 8, offset=meta["offsets"][kind]).reshape(r, c // 8)
        codes = ((words[:, :, None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).reshape(r, c)
    sc = np.frombuffer(rec, dtype="<f2", count=r * c // G, offset=meta["scale_offsets"][kind]).reshape(r, c // G)
    bi = np.frombuffer(rec, dtype="<f2", count=r * c // G, offset=meta["bias_offsets"][kind]).reshape(r, c // G)
    return codes, sc, bi


def dequant(codes, sc, bi):
    return codes.astype(np.float32) * np.repeat(sc.astype(np.float32), G, axis=1) + np.repeat(bi.astype(np.float32), G, axis=1)


def minmax_quant(w):
    """independent re-quantisation (numpy): min/max per group of 64, fp16 scale = (max - min) / 15 (255) and bias = min,
    codes round half to even -> codes, fp16 scales, fp16 biases"""
    r, c = w.shape
    wg = w.reshape(r, c // G, G)
    lo, hi = wg.min(-1), wg.max(-1)
    s16, b16 = ((hi - lo) / np.float32(LEVELS)).astype(np.float16), lo.astype(np.float16)
    s, b = s16.astype(np.float32), b16.astype(np.float32)
    q = np.clip(np.round((wg - b[..., None]) / np.where(s > 0, s, 1)[..., None]), 0, LEVELS).reshape(r, c)
    return q, s16, b16


def rel_rms(w, w_hat):
    return float(np.sqrt(((w_hat - w).astype(np.float64) ** 2).sum() / max(1e-30, (w.astype(np.float64) ** 2).sum())))


# ---------- 1. expert record ----------
lay = os.path.join(a.out, a.store, f"layer_{a.layer:02d}.bin")
assert os.path.getsize(lay) == NE * REC, (lay, os.path.getsize(lay), NE * REC)
with open(lay, "rb") as fh:
    fh.seek(a.expert * REC)
    rec = fh.read(REC)
    first, last = (fh.seek(0), fh.read(REC))[1], (fh.seek((NE - 1) * REC), fh.read(REC))[1]


def e4m3_table():
    """float32 value of every E4M3 (e4m3fn) byte by its definition: sign, 4 exponent bits (bias 7), 3 mantissa bits;
    exponent 0 subnormal (m / 8 x 2^-6); 0x7f / 0xff NaN."""
    v = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sg, ex, m = b >> 7, (b >> 3) & 15, b & 7
        x = (m / 8.0) * 2.0 ** -6 if ex == 0 else (1 + m / 8.0) * 2.0 ** (ex - 7)
        v[b] = np.nan if (b & 0x7F) == 0x7F else (-x if sg else x)
    return v


def st_raw(path, name):
    """(dtype, shape, raw bytes) of one tensor of a safetensors file, from its header."""
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        info = json.loads(fh.read(n))[name]
        s, e = info["data_offsets"]
        fh.seek(8 + n + s)
        return info["dtype"], info["shape"], fh.read(e - s)


T8 = e4m3_table()
used = 0
if FP8:  # the FP8 release's bytes as released
    FB = meta["block"][0]
    S32 = meta["scale_dtype"] == "float32"  # (else bfloat16)
    assert meta["scale_dtype"] in ("bfloat16", "float32"), meta["scale_dtype"]
    with open(lay, "rb") as fh:
        nb_rec = (fh.seek(((a.expert + 1) % NE) * REC), fh.read(REC))[1]

    def deq(rec, kind):
        r, c = meta["shapes"][kind]
        codes = np.frombuffer(rec, dtype=np.uint8, count=r * c, offset=meta["offsets"][kind]).reshape(r, c)
        sb = np.frombuffer(rec, dtype="<u4" if S32 else "<u2", count=(r // FB) * (c // FB), offset=meta["scale_offsets"][kind]).reshape(r // FB, c // FB)
        sc = sb.view(np.float32) if S32 else (sb.astype(np.uint32) << 16).view(np.float32)
        return codes, sb, T8[codes] * np.repeat(np.repeat(sc, FB, 0), FB, 1)

    print(f"== FP8 expert record: layer {a.layer} expert {a.expert}, record {REC} B, offsets {meta['offsets']}, scale_offsets {meta['scale_offsets']}")
    ws = {}
    for kind, (r, c) in meta["shapes"].items():
        codes, sb, w = deq(rec, kind)
        ws[kind] = w
        used = max(used, meta["scale_offsets"][kind] + sb.size * (4 if S32 else 2))
        dt, shp, raw = st_raw(os.path.join(a.ref, f"l{a.layer}_e{a.expert}_{kind}.weight.safetensors"), "weight")
        dts, shps, raws = st_raw(os.path.join(a.ref, f"l{a.layer}_e{a.expert}_{kind}.weight_scale_inv.safetensors"), "weight_scale_inv")
        same_c, same_s = raw == codes.tobytes(), raws == sb.tobytes()
        print(f"  {kind:10s} shape {[r, c]}  release {dt} {shp} / {dts} {shps}: codes identical {same_c}, scales identical {same_s}; "
              f"max|w| {np.nanmax(np.abs(w)):.4g}, NaN codes {int(np.isnan(w).sum())}")
        if dt != "F8_E4M3" or dts != ("F32" if S32 else "BF16") or shp != [r, c] or shps != [r // FB, c // FB]:
            fail(f"{kind}: release tensor dtype / shape")
        if not (same_c and same_s):
            fail(f"{kind}: record bytes differ from the release's")
        if np.isnan(w).any():
            fail(f"{kind}: NaN codes")
    for kind in meta["shapes"]:  # layout controls: the neighbouring expert's record decodes to something else
        d = float(np.abs(deq(nb_rec, kind)[2] - ws[kind]).mean() / max(1e-30, np.abs(ws[kind]).mean()))
        print(f"  control {kind}: expert {(a.expert + 1) % NE}'s record differs by {d * 100:.1f}% of the mean |w| (must be large)")
        if d < 0.5:
            fail(f"{kind}: a neighbouring record decodes to the same matrix")
    d = float(np.abs(ws["up_proj"] - ws["gate_proj"]).mean() / max(1e-30, np.abs(ws["gate_proj"]).mean()))
    print(f"  control gate vs up of one record: differ by {d * 100:.1f}% (must be large)")
    if d < 0.5:
        fail("layout control: the gate and up fields hold the same matrix")
elif not MINMAX:  # codes from another quantiser (e.g. c3): the structure, the values against bf16, no min/max codes required
    print(f"== {a.store}/ expert records, quantizer {QUANT} (structural check: codes not re-derived): layer {a.layer} expert {a.expert}, "
          f"record {REC} B")
    base_meta = os.path.join(a.out, "store", "meta.json")
    if a.store != "store" and os.path.exists(base_meta):  # byte-compatible with store/: the same records at the same offsets
        bm = json.load(open(base_meta))
        diff = [k for k in ("record_bytes", "offsets", "scale_offsets", "bias_offsets", "shapes", "bits", "group", "record_order") if bm.get(k) != meta.get(k)]
        print(f"  layout vs store/meta.json: {'identical' if not diff else 'DIFFERS in ' + ', '.join(diff)}")
        if diff:
            fail(f"{a.store}/meta.json's record layout differs from store/meta.json's: {diff}")
    NL = meta["layers"]
    sizes = [os.path.getsize(os.path.join(a.out, a.store, f"layer_{L:02d}.bin")) if os.path.exists(os.path.join(a.out, a.store, f"layer_{L:02d}.bin")) else None
             for L in range(NL)]
    nmiss, nbad = sum(x is None for x in sizes), sum(x is not None and x != NE * REC for x in sizes)
    print(f"  layer files: {NL - nmiss} of {NL} present, {nbad} of the wrong size (experts x record bytes = {NE * REC})")
    if nmiss or nbad:
        fail(f"{a.store}: {nmiss} layer files missing, {nbad} of the wrong size")
    used = max(meta["bias_offsets"][k] + (r * c // G) * 2 for k, (r, c) in meta["shapes"].items())
    for L in (range(NL) if a.all_layers else [a.layer]):
        path = os.path.join(a.out, a.store, f"layer_{L:02d}.bin")
        if not os.path.exists(path) or os.path.getsize(path) != NE * REC:
            continue
        recs = np.memmap(path, dtype=np.uint8, mode="r", shape=(NE, REC))
        pad_bad = int(np.asarray(recs[:, used:]).any(axis=1).sum())
        nonfin = neg = zero = 0
        for kind, (r, c) in meta["shapes"].items():
            for off in (meta["scale_offsets"][kind], meta["bias_offsets"][kind]):
                v = np.asarray(recs[:, off: off + r * c // G * 2]).copy().view("<f2").astype(np.float32)
                nonfin += int((~np.isfinite(v)).sum())
                if off == meta["scale_offsets"][kind]:
                    neg, zero = neg + int((v < 0).sum()), zero + int((v == 0).sum())
        empty = int((~np.asarray(recs[[0, NE - 1]]).any(axis=1)).sum())
        print(f"  layer {L:2d}: records with non-zero padding {pad_bad}, non-finite scales / biases {nonfin}, scales < 0 {neg} and = 0 {zero} "
              f"(information), first / last record empty {empty}")
        if pad_bad or nonfin or empty:
            fail(f"{a.store} layer {L}: padding {pad_bad}, non-finite {nonfin}, empty first / last {empty}")
        del recs
    TOL = a.tol if a.tol is not None else 0.15 * 15 / LEVELS
    orig = bf16_expert(a.layer, a.expert)
    nb = bf16_expert(a.layer, (a.expert + 1) % NE) if a.release else None
    for kind, (r, c) in meta["shapes"].items():
        w = orig[kind]
        assert w.shape == (r, c), (kind, w.shape, (r, c))
        codes, sc, bi = unpack(rec, kind)
        w_hat = dequant(codes, sc, bi)
        rel = rel_rms(w, w_hat)
        q, s16, b16 = minmax_quant(w)
        rel_mm = rel_rms(w, dequant(q, s16, b16))
        same = float((q == codes).mean())
        wrong = {"gate vs up": rel_rms(orig["up_proj" if kind == "gate_proj" else "gate_proj"], w_hat) if kind != "down_proj" else None,
                 "neighbouring expert": rel_rms(nb[kind], w_hat) if nb else None}
        ctl = [f"{n} {v * 100:.1f}%" for n, v in wrong.items() if v is not None]
        print(f"  {kind:10s} rel RMS err vs bf16 {rel * 100:.3f}% (limit {TOL * 100:.1f}%); the min/max rule's on the same matrix {rel_mm * 100:.3f}%; "
              f"codes equal to min/max's {same * 100:.1f}% (information); controls, the wrong original: {', '.join(ctl) or '-'}")
        if not rel <= TOL:
            fail(f"{kind}: rel RMS {rel:.4f} beyond {TOL}")
        if any(v is not None and v < max(0.5, 3 * rel) for v in wrong.values()):
            fail(f"{kind}: a layout control is as close as the matrix itself")
    print(f"  record 0 populated: {any(first)}; record {NE - 1} populated: {any(last)}")
    if not any(first) or not any(last):
        fail("first/last record empty")
else:
    orig = bf16_expert(a.layer, a.expert)
    print(f"== expert record: layer {a.layer} expert {a.expert}, record {REC} B, offsets {meta['offsets']}, "
          f"scale_offsets {meta['scale_offsets']}, bias_offsets {meta['bias_offsets']}")
for kind, (r, c) in ([] if FP8 or not MINMAX else meta["shapes"].items()):
    w = orig[kind]
    assert w.shape == (r, c), (kind, w.shape, (r, c))
    if BITS == 8:
        codes = np.frombuffer(rec, dtype=np.uint8, count=r * c, offset=meta["offsets"][kind]).reshape(r, c).astype(np.uint32)
    else:
        words = np.frombuffer(rec, dtype="<u4", count=r * c // 8, offset=meta["offsets"][kind]).reshape(r, c // 8)
        codes = ((words[:, :, None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).reshape(r, c)
    sc = np.frombuffer(rec, dtype="<f2", count=r * c // G, offset=meta["scale_offsets"][kind]).reshape(r, c // G)
    bi = np.frombuffer(rec, dtype="<f2", count=r * c // G, offset=meta["bias_offsets"][kind]).reshape(r, c // G)
    used = max(used, meta["bias_offsets"][kind] + r * c // G * 2)
    w_hat = codes.astype(np.float32) * np.repeat(sc.astype(np.float32), G, axis=1) + np.repeat(bi.astype(np.float32), G, axis=1)
    rel = stats(kind, w, w_hat)
    # independent re-quantisation (numpy): min/max per group of 64, fp16 scale=(max-min)/15 (255) and bias=min, round half-even
    wg = w.reshape(r, c // G, G)
    lo, hi = wg.min(-1), wg.max(-1)
    s16, b16 = ((hi - lo) / np.float32(LEVELS)).astype(np.float16), lo.astype(np.float16)
    s, b = s16.astype(np.float32), b16.astype(np.float32)
    q = np.clip(np.round((wg - b[..., None]) / np.where(s > 0, s, 1)[..., None]), 0, LEVELS).reshape(r, c)
    n_code = int((q != codes).sum())
    n_s, n_b = int((s16.view(np.uint16) != sc.view(np.uint16)).sum()), int((b16.view(np.uint16) != bi.view(np.uint16)).sum())
    print(f"             vs independent re-quantisation: code mismatches {n_code}/{codes.size}, scale mismatches {n_s}, bias mismatches {n_b}")
    # the rounding bound: every element within half a step (+ fp16 slack) of the original
    bound = np.repeat(s, G, axis=1) * 0.5 + np.abs(np.repeat(b, G, axis=1)) * 2 ** -10 + 1e-7
    over = int((np.abs(w_hat - w) > bound + np.repeat(s, G, axis=1) * 0.02).sum())
    print(f"             elements beyond half a quantisation step: {over}")
    if n_code or n_s or n_b:
        fail(f"{kind}: record differs from the independent quantisation")
    if rel > 0.15 * 15 / LEVELS:  # 15% at 4 bits, the same bound in quantisation steps at 8
        fail(f"{kind}: rel RMS {rel:.4f} too large for {BITS}-bit group-64")
if any(rec[used:]):
    fail("record padding is not zero")
if MINMAX:
    print(f"  record bytes used {used}, padding {REC - used} B zero: {not any(rec[used:])}; "
          f"record 0 populated: {any(first)}; record {NE - 1} populated: {any(last)}")
    if not any(first) or not any(last):
        fail("first/last record empty")

# ---------- 2. n-gram part 0 ----------
refs = sorted(glob.glob(os.path.join(a.ref, "ng_*.safetensors"))) if a.ref else []
if not refs:
    print("== n-gram rows: no reference rows (--ref with the converter's ng_*.safetensors): not checked")
    print("CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
BPR, D, NR0 = ngm["bytes_per_row"], ngm["dim"], ngm["part_rows"][0]
part = np.memmap(os.path.join(a.out, "ngram", "part_00.bin"), dtype=np.uint8, mode="r", shape=(NR0, BPR))
if ngm.get("precision") == "fp8_e4m3_rows":  # the FP8 release's rows, copied as released
    idx = np.concatenate([load_file(p)["idx"].numpy() for p in refs])
    rows = np.concatenate([load_file(p)["rows"].numpy() for p in refs])
    order = np.argsort(idx)
    idx, rows = idx[order], rows[order]
    recs = np.asarray(part[idx])
    sbits = ngm.get("scale_bf16_bits")
    print(f"== n-gram part 0 (FP8 rows as released): {len(idx)} random rows of {NR0} (from {len(refs)} shard refs), {BPR} B/row, "
          f"scale {ngm.get('scale')} (bf16 bits {sbits})")
    same = rows.dtype == np.uint8 and rows.shape == recs.shape and np.array_equal(rows, recs)
    sc = float(np.array([(sbits or 0) << 16], dtype=np.uint32).view(np.float32)[0])
    x = T8[recs] * np.float32(sc)
    print(f"             rows identical to the release's bytes: {same}; NaN codes {int(np.isnan(x).sum())}; "
          f"max|x| {np.nanmax(np.abs(x)):.4g}; zero rows {int((~recs.any(1)).sum())}")
    if BPR != D:
        fail(f"n-gram FP8 rows: {BPR} B/row for dim {D}")
    if not same:
        fail("n-gram rows differ from the release's bytes")
    if sbits is None or not (sc > 0 and np.isfinite(sc)) or ngm.get("scale") != sc:
        fail("n-gram scale missing or inconsistent")
    if np.isnan(x).any():
        fail("n-gram NaN codes")
    if len(idx) != min(1000, NR0):
        fail(f"expected {min(1000, NR0)} reference rows, found {len(idx)}")
    print("CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
idx = np.concatenate([load_file(p)["idx"].numpy() for p in refs])
rows = np.concatenate([load_file(p)["rows"].float().numpy() for p in refs])
order = np.argsort(idx)
idx, rows = idx[order], rows[order]
print(f"== n-gram part 0: {len(idx)} random rows of {NR0} (from {len(refs)} shard refs), {BPR} B/row")
recs = np.asarray(part[idx])
scale = recs[:, :2].copy().view("<f2")[:, 0]
codes = recs[:, 2:].copy().view(np.int8)
x_hat = codes.astype(np.float32) * scale.astype(np.float32)[:, None]
rel = stats("ngram", rows, x_hat)
per_row = np.sqrt(((x_hat - rows) ** 2).sum(1) / np.maximum((rows ** 2).sum(1), 1e-30))
print(f"             per-row rel RMS: median {np.median(per_row) * 100:.3f}%  p99 {np.percentile(per_row, 99) * 100:.3f}%  "
      f"max {per_row.max() * 100:.3f}%; scale range [{scale.min():.3g}, {scale.max():.3g}], zero rows {int((scale == 0).sum())}")
s16 = (np.abs(rows).max(1) / np.float32(127.0)).astype(np.float16)
s = s16.astype(np.float32)
q = np.clip(np.round(rows / np.where(s > 0, s, 1)[:, None]), -127, 127).astype(np.int8)
n_code, n_s = int((q != codes).sum()), int((s16.view(np.uint16) != scale.view(np.uint16)).sum())
print(f"             vs independent re-quantisation: code mismatches {n_code}/{codes.size}, scale mismatches {n_s}")
if n_code or n_s:
    fail("n-gram rows differ from the independent quantisation")
if rel > 0.01:
    fail(f"n-gram rel RMS {rel:.4f} >= 1%")
if len(idx) != min(1000, NR0):
    fail(f"expected {min(1000, NR0)} reference rows, found {len(idx)}")

# ---------- 3. the 4-bit n-gram rows (NGRAM4=1) ----------
n4p = os.path.join(a.out, "ngram4", "meta.json")
if os.path.exists(n4p):
    n4 = json.load(open(n4p))
    B4 = n4["bytes_per_row"]
    print(f"== ngram4 part 0: the same {len(idx)} rows, {B4} B/row (fp16 scale | fp16 bias | {D // 2} B codes)")
    if B4 != 4 + D // 2 or n4["dim"] != D or n4["part_rows"] != ngm["part_rows"] or n4["rows"] != ngm["rows"]:
        fail("ngram4/meta.json: bytes_per_row, dim or rows differ from the int8 table's")
    p4 = np.memmap(os.path.join(a.out, "ngram4", "part_00.bin"), dtype=np.uint8, mode="r", shape=(NR0, B4))
    r4 = np.asarray(p4[idx])
    s4, b4 = r4[:, 0:2].copy().view("<f2")[:, 0], r4[:, 2:4].copy().view("<f2")[:, 0]
    c4 = np.empty((len(idx), D), dtype=np.uint8)
    c4[:, 0::2], c4[:, 1::2] = r4[:, 4:] & 15, r4[:, 4:] >> 4
    x4 = c4.astype(np.float32) * s4.astype(np.float32)[:, None] + b4.astype(np.float32)[:, None]
    rel4 = stats("ngram4", rows, x4)
    lo, hi = rows.min(1), rows.max(1)  # the independent re-quantisation: min/max per row, round half to even, scale 0 -> 0
    es16, eb16 = ((hi - lo) / np.float32(15)).astype(np.float16), lo.astype(np.float16)
    es, eb = es16.astype(np.float32), eb16.astype(np.float32)
    eq = np.clip(np.round((rows - eb[:, None]) / np.where(es > 0, es, 1)[:, None]), 0, 15)
    eq = np.where((es > 0)[:, None], eq, 0).astype(np.uint8)
    n_c, n_s, n_b = int((eq != c4).sum()), int((es16.view(np.uint16) != s4.view(np.uint16)).sum()), int((eb16.view(np.uint16) != b4.view(np.uint16)).sum())
    print(f"             vs independent re-quantisation: code mismatches {n_c}/{c4.size}, scale mismatches {n_s}, bias mismatches {n_b}; "
          f"zero-scale rows {int((s4 == 0).sum())}")
    if n_c or n_s or n_b:
        fail("ngram4 rows differ from the independent quantisation")
    if rel4 > 0.2:
        fail(f"ngram4 rel RMS {rel4:.4f} >= 20%")
print("CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
