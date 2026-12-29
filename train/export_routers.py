"""From a router trainer's export to the files the weight repositories publish and the engine reads.

  python train/export_routers.py fp16 EXPORT.npz [...]                       # -> EXPORT_fp16.npz beside each file
  python train/export_routers.py container FAMILY MODEL_DIR SOURCE [--run RUN] [--suffix -NAME] [--dry]
  python train/export_routers.py xtok NPZ OUT.safetensors [--run RUN]
  python train/export_routers.py flash-npz ROUTER.pt OUT.npz

fp16       Every float32 array of a trainer's npz cast to float16, everything else (the __*__ keys) as it is: the step
           that made the published routers' sources.
container  An "in-token" router set (feature set "full": train_prefetch_router.py full_k<k>_h<H> / lin_k<k>) -> the
           common router container
           MODEL_DIR/routers/<form>_k<lag>[_h<hidden>][<suffix>].safetensors: matrices f16, vectors (emb_norm, biases) f32,
           tensor names = the npz keys, `__metadata__` = the router's description (format_version, family, id, form, lag,
           hidden, index, targets, features, dtypes) plus provenance (source file, its sha256, the npz's own __*__ keys, run,
           variant). FAMILY is qwen4_moe, inkling2_loop, qwen4_exp or deepseek_v41; SOURCE an npz file or a folder (every
           *_fp16.npz in it with the "full" feature set). An existing file is never overwritten. The engine derives its 8-bit
           router file from the container (tools/ms_derive router DIR ID, or on first use; python/derive/inkling2_loop_routers.py
           is the Inkling Python reference).
xtok       A cross-token router (train_prefetch_router.py --xtok-sources, variant xtok_s<S>) ->
           routers/xtok_s<S>_h<hidden>.safetensors, the same container rules; the engine file is made from it by
           python/derive/inkling2_loop_xtok.py --from (kind ink_xtok, read by Xtok for any family).
flash-npz  A router .pt checkpoint (<stem>_mlp_k4.pt) -> routers_k4.npz (float32, keys L.emb_norm.weight, L.lin.*,
           L.mlp.*, and __lag__), read by the engine as it is.
Needs numpy (and torch for flash-npz).
"""
import argparse
import glob
import hashlib
import json
import os
import re
import struct
import sys
import zipfile

import numpy as np
import numpy.lib.format as npf

FORMAT_VERSION = "1.0"
ST_DT = {"F16": np.float16, "F32": np.float32, "BF16": np.uint16, "U8": np.uint8, "I64": np.int64}

FEATURES = {
    "qwen3_5_moe": {
        "inputs": ["emb", "h_prev", "h_lag"],
        "layout": "x = [rmsnorm(emb) * emb_norm.weight, h_prev, h_lag]; h_lag absent for targets t < lag",
        "emb": "the embed_tokens row of the token (bf16 widened to f32)",
        "h": "the MoE block input (post_attention_layernorm output); h_prev at target t for the previous token (zero at "
             "position 0), h_lag at target t - lag for this token",
        "rms_eps": 1.1920929e-07,
        "activation": "gelu_erf",
        "output": "z = lin.weight @ x + lin.bias [+ mlp.2.weight @ gelu(mlp.0.weight @ x + mlp.0.bias) + mlp.2.bias]; the "
                  "top m of z name the experts of target t",
    },
    "qwen4_moe": {
        "inputs": ["emb", "h_prev", "h_lag"],
        "layout": "x = [rmsnorm(emb) * emb_norm.weight, h_prev, h_lag]; h_lag absent for targets t < lag",
        "emb": "the embed_tokens row of the token (bf16 widened to f32)",
        "h": "the MoE block input: the first output of the layer's mlp_hyper_connection (the 4 streams normed, mixed and "
             "averaged; what the released router reads); h_prev at target t for the previous token (zero at position 0), "
             "h_lag at target t - lag for this token",
        "rms_eps": 1.1920929e-07,
        "activation": "gelu_erf",
        "output": "z = lin.weight @ x + lin.bias [+ mlp.2.weight @ gelu(mlp.0.weight @ x + mlp.0.bias) + mlp.2.bias]; the "
                  "top m of z name the experts of target t",
    },
    "inkling2_loop": {
        "inputs": ["emb", "h_prev", "h_lag"],
        "layout": "x = [rmsnorm(emb) * emb_norm.weight, h_prev, h_lag]; h_lag absent for applications a < lag",
        "emb": "embed_norm(embedding row) (the embed_tokens output of transformers PR 51050); the router normalises it "
               "again with its own weight",
        "h": "the MoE block input of the application; h_prev at application a for the previous token (zero at position 0), "
             "h_lag at application a - lag for this token",
        "rms_eps": 1.1920929e-07,
        "activation": "gelu_erf",
        "output": "z = lin.weight @ x + lin.bias + mlp.2.weight @ gelu(mlp.0.weight @ x + mlp.0.bias) + mlp.2.bias; the top m "
                  "of z name the experts of application a",
    },
    "qwen4_exp": {
        "inputs": ["emb", "h_prev", "h_lag"],
        "layout": "x = [rmsnorm(emb) * emb_norm.weight, h_prev, h_lag]; h_lag absent for targets t < lag",
        "emb": "the embed_tokens row of the token (bf16 widened to f32)",
        "h": "the MoE block input: the first output of the layer's mlp_hyper_connection (the 4 streams normed, mixed and "
             "averaged; what the released router reads); h_prev at target t for the previous token (zero at position 0), "
             "h_lag at target t - lag for this token",
        "rms_eps": 1.1920929e-07,
        "activation": "gelu_erf",
        "output": "z = lin.weight @ x + lin.bias [+ mlp.2.weight @ gelu(mlp.0.weight @ x + mlp.0.bias) + mlp.2.bias]; the "
                  "top m of z name the experts of target t",
    },
    "deepseek_v41": {
        "inputs": ["emb", "h_prev", "h_lag"],
        "layout": "x = [rmsnorm(emb) * emb_norm.weight, h_prev, h_lag]; h_lag absent for layers L < lag",
        "emb": "the embed row of the token (bf16 widened to f32)",
        "h": "the MoE block input (ffn_norm(hc_pre(x, attn_pre))); h_prev at layer L for the previous token (zero at "
             "position 0), h_lag at layer L - lag for this token",
        "rms_eps": 1.1920929e-07,
        "activation": "gelu_erf",
        "output": "z = lin.weight @ x + lin.bias [+ mlp.2.weight @ gelu(mlp.0.weight @ x + mlp.0.bias) + mlp.2.bias]; the "
                  "top m of z name the experts of layer L",
    },
}
INDEX = {"qwen3_5_moe": "layer", "qwen4_moe": "layer", "qwen4_exp": "layer", "inkling2_loop": "application", "deepseek_v41": "layer"}
PARTS = ["emb_norm.weight", "lin.weight", "lin.bias", "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias"]
XPARTS = ["lin.weight", "lin.bias", "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias"]


# ---------------------------------------------------------------- helpers
def npz_header(zf, key):
    with zf.open(key + ".npy") as fh:
        v = npf.read_magic(fh)
        shape, fortran, dt = (npf.read_array_header_1_0 if v == (1, 0) else npf.read_array_header_2_0)(fh)
    assert not fortran, key
    return tuple(shape), dt


def scalar(v):
    v = v.item() if hasattr(v, "item") and np.ndim(v) == 0 else v
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return n, h


def st_read(path, name, hdr=None):
    """one tensor of a safetensors file as a numpy array"""
    n, h = hdr or st_header(path)
    e = h[name]
    a, b = e["data_offsets"]
    with open(path, "rb") as f:
        f.seek(8 + n + a)
        buf = f.read(b - a)
    return np.frombuffer(buf, dtype=ST_DT[e["dtype"]]).reshape(e["shape"])


def write_container(out, meta, specs, z):
    """header first (shapes are known), then the tensors one at a time; read back and compared"""
    hdr, off = {"__metadata__": meta}, 0
    for k, s, d in specs:
        nb = int(np.prod(s)) * np.dtype(d).itemsize
        hdr[k] = {"dtype": "F16" if d == np.float16 else "F32", "shape": list(s), "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = out + ".tmp"
    worst = 0.0
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k, s, d in specs:
            a = z[k]
            b = a.astype(d)
            if a.dtype == np.float32 and d == np.float16 and a.size:
                worst = max(worst, float(np.abs(b.astype(np.float32) - a).max() / max(1e-30, float(np.abs(a).max()))))
            assert np.array_equal(b.astype(a.dtype), a) or (a.dtype == np.float32 and d == np.float16), k  # vectors exact
            f.write(np.ascontiguousarray(b).tobytes())
    os.replace(tmp, out)
    n, h = st_header(out)
    for k, s, d in specs:
        assert np.array_equal(st_read(out, k, (n, h)), z[k].astype(d)), k
    return worst


# ---------------------------------------------------------------- fp16
def to_fp16(src, dst=None):
    z = np.load(src)
    out, worst = {}, 0.0
    for k in z.files:
        a = z[k]
        if a.dtype == np.float32:
            h = a.astype(np.float16)
            if a.size:
                worst = max(worst, float(np.abs(h.astype(np.float32) - a).max() / max(1e-30, np.abs(a).max())))
            out[k] = h
        else:
            out[k] = a
    dst = dst or (src[: -len(".npz")] + "_fp16.npz")
    np.savez(dst, **out)
    return {"src": src, "dst": dst, "bytes": os.path.getsize(dst), "sha256": sha256(dst), "fp16_rel_err_max": worst,
            "meta": {k: str(z[k]) for k in z.files if k.startswith("__")}}


# ---------------------------------------------------------------- container (in-token routers)
def convert(family, model_dir, npz, suffix="", run=None, dry=False):
    zf = zipfile.ZipFile(npz)
    z = np.load(npz)
    keys = [n[:-4] for n in zf.namelist()]
    meta_src = {k: scalar(z[k]) for k in keys if k.startswith("__")}
    targets = 1 + max(int(k.split(".")[0]) for k in keys if not k.startswith("__"))
    lag = int(meta_src["__lag__"])
    feats = str(meta_src.get("__feats__", "full"))
    assert feats == "full", f"{npz}: only the 'full' feature set has a container (got {feats})"
    if family == "inkling2_loop":
        assert not meta_src.get("__shared__") and not meta_src.get("__pp__"), "shared / pp variants have no container"
        assert meta_src["__router_of_app__"] == list(range(targets)), "per-application routers expected"
    form = "mlp" if "0.mlp.0.weight" in keys else "linear"
    hidden = npz_header(zf, "0.mlp.0.weight")[0][0] if form == "mlp" else 0
    H = npz_header(zf, "0.emb_norm.weight")[0][0]
    rid = f"{form}_k{lag}" + (f"_h{hidden}" if form == "mlp" else "") + suffix
    out = os.path.join(model_dir, "routers", rid + ".safetensors")
    specs = []  # (name, shape, out dtype)
    for t in range(targets):
        for p in PARTS:
            k = f"{t}.{p}"
            if k not in keys:
                assert form == "linear" and p.startswith("mlp."), (npz, k)
                continue
            shape, dt = npz_header(zf, k)
            assert dt in (np.float16, np.float32), (k, dt)
            w = shape[1] if p == "lin.weight" or p == "mlp.0.weight" else None
            if w is not None:
                assert w == (3 * H if t >= lag else 2 * H), (k, shape, lag)
            specs.append((k, shape, np.float16 if len(shape) == 2 else np.float32))
    if run is None:
        run = os.path.basename(os.path.dirname(os.path.abspath(npz))) if family == "inkling2_loop" else None
    meta = {
        "format": "moved-store-router",
        "format_version": FORMAT_VERSION,
        "family": family,
        "id": rid,
        "form": form,
        "lag": str(lag),
        "hidden": str(hidden),
        "index": INDEX[family],
        "targets": str(targets),
        "features": FEATURES[family],
        "dtypes": "matrices f16, vectors (emb_norm, biases) f32",
        "source": os.path.basename(npz),
        "source_sha256": sha256(npz),
        "source_meta": meta_src,
    }
    if run:
        meta["run"] = run
    if "__variant__" in meta_src:
        meta["variant"] = str(meta_src["__variant__"])
    summary = {"id": rid, "out": out, "targets": targets, "lag": lag, "hidden": hidden, "tensors": len(specs),
               "bytes": sum(int(np.prod(s)) * np.dtype(d).itemsize for _, s, d in specs)}
    if dry:
        return summary
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: not overwritten (use --suffix for a second set with the same shape)")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = {k: (v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))) for k, v in meta.items()}
    worst = write_container(out, meta, specs, z)
    summary.update(bytes=os.path.getsize(out), sha256=sha256(out), f16_rounding_max_rel=worst)
    return summary


def sources(src):
    if os.path.isfile(src):
        return [src]
    fs = sorted(glob.glob(os.path.join(src, "*_fp16.npz")), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p)])
    keep = []
    for f in fs:
        z = np.load(f)
        feats = str(z["__feats__"]) if "__feats__" in z.files else "full"
        if feats == "full":
            keep.append(f)
        else:
            print(json.dumps({"skipped": f, "feats": feats}), flush=True)
    assert keep, f"no in-token router npz (*_fp16.npz, feature set full) under {src}"
    return keep


# ---------------------------------------------------------------- xtok
def convert_xtok(npz, out, run=None, family="inkling2_loop", steps=None):
    zf = zipfile.ZipFile(npz)
    z = np.load(npz)
    keys = [n[:-4] for n in zf.namelist()]
    meta_src = {k: scalar(z[k]) for k in keys if k.startswith("__")}
    assert int(meta_src["__lag__"]) == -1 and meta_src["__feats__"] == "xtok", meta_src
    if family != "inkling2_loop":  # a layer family (train_prefetch_router.py): the engine's steps are the layers
        assert steps, "--steps (the model's layer count) is needed for a layer family"
        meta_src.setdefault("__source_app__", meta_src.get("__source_layer__"))  # the key python/derive/inkling2_loop_xtok.py reads
        meta_src.setdefault("__n_apps__", int(steps))
        assert meta_src["__source_app__"] is not None and max(meta_src["__targets__"]) < meta_src["__source_app__"] < int(steps), meta_src
    n_t = 1 + max(int(k.split(".")[0]) for k in keys if not k.startswith("__"))
    assert list(meta_src["__targets__"]) == list(range(n_t)), meta_src["__targets__"]
    S, hid = int(meta_src["__source_app__"]), int(meta_src["__hidden__"])
    rid = f"xtok_s{S}_h{hid}"
    run = run or os.path.basename(os.path.dirname(os.path.abspath(npz)))
    specs = []
    for t in range(n_t):
        for p in XPARTS:
            k = f"{t}.{p}"
            shape, dt = npz_header(zf, k)
            assert dt in (np.float16, np.float32), (k, dt)
            specs.append((k, shape, np.float16 if len(shape) == 2 else np.float32))
    H = npz_header(zf, "0.lin.weight")[0][1] // 2
    meta = {
        "format": "moved-store-router",
        "format_version": FORMAT_VERSION,
        "family": family,
        "id": rid,
        "form": "xtok",
        "lag": "-1",
        "hidden": str(hid),
        "index": INDEX[family],
        "source_app": str(S),
        "targets": json.dumps(list(range(n_t))),
        "features": json.dumps({
            "inputs": ["h_src", "h_target"],
            "layout": f"x = [h_t@S, h_t@a]: token t's MoE-block inputs at the source {INDEX[family]} S and at the target a",
            "output": "z = lin.weight @ x + lin.bias + mlp.2.weight @ gelu(mlp.0.weight @ x + mlp.0.bias) + mlp.2.bias; the top "
                      "m of z name token t+1's experts at application a",
            "activation": "gelu_erf"}, separators=(",", ":")),
        "dtypes": "matrices f16, vectors (biases) f32",
        "source": os.path.basename(npz),
        "source_sha256": sha256(npz),
        "source_meta": json.dumps(meta_src, separators=(",", ":")),
        "run": run,
        "variant": str(meta_src["__variant__"]),
    }
    assert not os.path.exists(out), f"{out} exists: not overwritten"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for k, s, d in specs:  # exact: f16 stays f16, f16 vectors widen to f32 (the source is the fp16 npz)
        assert np.array_equal(z[k].astype(d).astype(z[k].dtype), z[k]), k
    write_container(out, meta, specs, z)
    return {"id": rid, "out": out, "bytes": os.path.getsize(out), "targets": n_t, "source_app": S, "hidden_mlp": hid, "H": H,
            "sha256": sha256(out)}


# ---------------------------------------------------------------- flash-npz
def flash_npz(pt, out):
    """the conversion the Qwen3.8-Flash-Next router file went through: the .pt's state dict as float32 arrays, __lag__"""
    import torch

    b = torch.load(pt, map_location="cpu")
    sd = b["state"] if "state" in b else b
    np.savez(out, __lag__=np.array(b.get("lag", 0) if "state" in b else 0), **{k: v.float().numpy() for k, v in sd.items()})
    return {"src": pt, "out": out, "bytes": os.path.getsize(out), "sha256": sha256(out), "lag": int(b.get("lag", 0)) if "state" in b else 0,
            "routers": 1 + max(int(k.split(".")[0]) for k in sd)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("fp16", help="cast a trainer export's float32 arrays to float16")
    a1.add_argument("npz", nargs="+")
    a2 = sub.add_parser("container", help="in-token router npz -> MODEL_DIR/routers/<id>.safetensors")
    a2.add_argument("family", choices=sorted(FEATURES))
    a2.add_argument("model_dir")
    a2.add_argument("source")
    a2.add_argument("--suffix", default="", help="appended to the id, e.g. -RUN (a second set of the same shape)")
    a2.add_argument("--run", default=None, help="training run name recorded in the metadata (Inkling default: the npz's folder name)")
    a2.add_argument("--dry", action="store_true")
    a3 = sub.add_parser("xtok", help="cross-token router npz -> routers/xtok_s<S>_h<H>.safetensors")
    a3.add_argument("npz")
    a3.add_argument("out")
    a3.add_argument("--family", default="inkling2_loop", choices=sorted(FEATURES))
    a3.add_argument("--steps", type=int, default=None, help="layer families: the model's layer count (the engine's steps)")
    a3.add_argument("--run", default=None, help="training run (default: the npz's folder name)")
    a4 = sub.add_parser("flash-npz", help="legacy .pt router checkpoint -> routers_k<lag>.npz")
    a4.add_argument("pt")
    a4.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "fp16":
        for f in a.npz:
            print(json.dumps(to_fp16(f)), flush=True)
    elif a.cmd == "container":
        if a.suffix and not a.suffix.startswith("-"):
            a.suffix = "-" + a.suffix
        for f in sources(a.source):
            print(json.dumps(convert(a.family, os.path.abspath(a.model_dir), f, a.suffix, a.run, a.dry)), flush=True)
    elif a.cmd == "xtok":
        print(json.dumps(convert_xtok(a.npz, a.out, a.run, a.family, a.steps)), flush=True)
    else:
        print(json.dumps(flash_npz(a.pt, a.out)), flush=True)
    sys.exit(0)
