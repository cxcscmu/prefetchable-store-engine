"""DeepSeek-V4.1-Flash (Hugging Face safetensors release) -> dmeng's model folder (family deepseek_v41).

  python3 python/convert/deepseek_v41/convert.py SRC OUT [--resident-bits 8|16] [--engram-hash HASH.npz]
                                                 [--template python/convert/deepseek_v41/moved-store.json]

(python: numpy only. The release is read through memory maps; one layer's experts are in memory at a time.)

SRC is the release folder: inference/config.json (the reference code's ModelArgs; config.json is used when absent),
the *.safetensors shards (model.safetensors.index.json or every *.safetensors file), and the tokenizer files (copied).
OUT receives:

  dmeng_resident.bin            DMENGRES1: every in-memory tensor under the names src/models/deepseek_v41 reads, and the
                                architecture as cfg lines. Projections 8-bit affine (group 64; --resident-bits 16: bf16
                                as released or dequantised), the router (ffn.gate) and the mHC mixes kept exact, norms
                                and vectors f32, the Engram hash constants i64.
  embeddings.safetensors        the bf16 embedding table (embed.weight); the engine reads one row per token
  store/layer_LL.bin            per layer, experts_per_layer records of record_bytes (16 KB pages): the MXFP4 experts
                                [gate/up rows interleaved: codes, scales | down codes, scales], the release's E2M1 bytes
                                and UE8M0 scales copied unchanged
  engram/layer_LL.rows          per Engram layer, the FP8 E4M3 rows [rows, engram_head_dim]
  engram/layer_LL.scales        and their UE8M0 exponents, one per 32 codes (absent when the release stores one scale)
  moved-store.json              the template filled in: shapes, record layout, parts with bytes and sha256

Tensor names: the release's parameter names (an optional leading "model." is dropped). Quantised tensors carry a
companion NAME.scale (FP8 E4M3 projections: one scale per 128 x 128 block, or 32 x 32 for wo_a; experts: one UE8M0
per 32 inputs; Engram rows: one per 32 codes). Experts given in bf16/f32 instead (a test release) are quantised to MXFP4
here (OCP MX rule); the release's MXFP4 bytes are copied unchanged.

The Engram hash (per layer multipliers [n], primes and offsets [(n - 1) * heads], the compressed token map [vocab]) is
computed by the release's NgramHashState from its tokenizer, not stored in the checkpoint. Give it as --engram-hash
HASH.npz (keys token_map, and L.multipliers / L.primes / L.offsets for each Engram layer L); without it the converter
looks for the same names as tensors of the checkpoint (layers.L.engram.multipliers, ..., engram.token_map).
"""
import argparse, hashlib, json, math, mmap, os, shutil, struct, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ALIGN = 16384
PAGE = 16384

# ---------------------------------------------------------------- number formats
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3_table():
    """the 256 E4M3 (fn) values as the engine decodes them (src/models/deepseek_v41 e4m3: no NaN special case)"""
    t = np.zeros(256, np.float32)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        v = math.ldexp(1 + m / 8, e - 7) if e else math.ldexp(m, -9)
        t[b] = -v if b & 128 else v
    return t


E4M3 = e4m3_table()


def bf16_to_f32(u16):
    return (np.asarray(u16, np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """round to nearest even, as torch / the release do"""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype(np.uint16)


def ue8m0_scale(e):
    e = np.asarray(e, np.uint8)
    return np.where(e == 255, 0.0, np.ldexp(1.0, e.astype(np.int32) - 127)).astype(np.float32)


def f32_to_e4m3(x):
    """nearest E4M3 code of each value (ties to the even code), saturating at +-448"""
    x = np.asarray(x, np.float32)
    pos = E4M3[:127]  # codes 0..126: 0 .. 448, increasing
    a = np.minimum(np.abs(x), 448.0)
    i = np.clip(np.searchsorted(pos, a), 1, 126)
    lo, hi = pos[i - 1], pos[i]
    pick_hi = (a - lo > hi - a) | ((a - lo == hi - a) & ((i & 1) == 0))
    code = np.where(pick_hi, i, i - 1).astype(np.uint8)
    return code | np.where(np.signbit(x) & (code != 0), 128, 0).astype(np.uint8)


def mxfp4_quantise(w):
    """w [R, C] (C % 32 == 0) -> codes [R, C/2] (element 2j in the low nibble), UE8M0 scales [R, C/32]: the OCP MX rule
    (shared exponent floor(log2(amax)) - 2, E2M1 round to nearest, ties to even, saturating at 6)"""
    R, C = w.shape
    g = w.reshape(R, C // 32, 32).astype(np.float32)
    amax = np.abs(g).max(-1)
    ex = np.where(amax > 0, np.floor(np.log2(np.maximum(amax, 1e-38))) - 2, -127).astype(np.int32)
    ex = np.clip(ex, -127, 127)
    v = g / np.ldexp(1.0, ex)[..., None]
    mag = E2M1[:8]
    a = np.minimum(np.abs(v), 6.0)
    i = np.clip(np.searchsorted(mag, a), 1, 7)
    lo, hi = mag[i - 1], mag[i]
    pick_hi = (a - lo > hi - a) | ((a - lo == hi - a) & ((i & 1) == 0))
    c = np.where(pick_hi, i, i - 1).astype(np.uint8)
    c |= np.where(np.signbit(v) & (c != 0), 8, 0).astype(np.uint8)
    c = c.reshape(R, C)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8), (ex + 127).astype(np.uint8)


def mxfp4_dequant(codes, scales):
    """codes [R, C/2], scales [R, C/32] -> f32 [R, C] (the engine's kref_mxfp4 values)"""
    R = codes.shape[0]
    c = np.empty((R, codes.shape[1] * 2), np.uint8)
    c[:, 0::2], c[:, 1::2] = codes & 15, codes >> 4
    return (E2M1[c] * 1.0).reshape(R, -1, 32) * ue8m0_scale(scales)[..., None]


def aff8(w):
    """f32 [R, C] (C % 64 == 0) -> (codes u8 [R, C], scales f16 [R, C/64], biases f16 [R, C/64]): src/core quant_aff8's
    rule (b = the group's min, s = (max - min) / 255, both rounded to f16 first; code = round((w - b) / s))"""
    R, C = w.shape
    g = w.reshape(R, C // 64, 64).astype(np.float32)
    mn, mx = g.min(-1), g.max(-1)
    b = mn.astype(np.float16)
    s = ((mx - mn) / np.float32(255)).astype(np.float16)
    bf, sf = b.astype(np.float32)[..., None], s.astype(np.float32)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(sf > 0, np.floor((g - bf) / sf + 0.5), 0)
    return np.clip(q, 0, 255).astype(np.uint8).reshape(R, C), s, b


def aff8_dequant(q, s, b):
    R, C = q.shape
    return (q.reshape(R, C // 64, 64).astype(np.float32) * s.astype(np.float32)[..., None] + b.astype(np.float32)[..., None]).reshape(R, C)


# ---------------------------------------------------------------- safetensors
ST_DT = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16, "I64": np.int64, "I32": np.int32,
         "I16": np.int16, "I8": np.int8, "U8": np.uint8, "BOOL": np.uint8, "F8_E4M3": np.uint8, "F8_E8M0": np.uint8,
         "F8_E5M2": np.uint8, "F4": np.uint8}


class Release:
    """every tensor of the release's shards, memory-mapped (names without a leading model.)"""

    def __init__(self, src):
        idx = os.path.join(src, "model.safetensors.index.json")
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else \
            sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
        if not files:
            raise SystemExit(f"{src}: no safetensors files")
        self.t, self.maps = {}, []
        for fn in files:
            f = open(os.path.join(src, fn), "rb")
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.maps.append((f, mm))
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                name = k[len("model."):] if k.startswith("model.") else k
                a, b = v["data_offsets"]
                self.t[name] = (mm, 8 + n + a, b - a, v["dtype"], tuple(v["shape"]))

    def has(self, n):
        return n in self.t

    def raw(self, n):
        mm, off, nb, dt, shape = self.t[n]
        a = np.frombuffer(mm, ST_DT[dt], nb // np.dtype(ST_DT[dt]).itemsize, off)
        if dt in ("F4",):
            shape = shape[:-1] + (shape[-1] // 2,) if a.size * 2 == int(np.prod(shape)) else shape
        return dt, a.reshape(shape) if shape else a

    def f32(self, n):
        """a tensor's values in f32; an FP8 E4M3 tensor with a NAME.scale companion block-dequantised"""
        dt, a = self.raw(n)
        if dt == "BF16":
            return bf16_to_f32(a)
        if dt in ("F32", "F16", "F64"):
            return a.astype(np.float32)
        if dt == "F8_E4M3":
            v = E4M3[a]
            sn = n[: -len(".weight")] + ".scale" if n.endswith(".weight") else n + ".scale"
            if not self.has(sn):
                return v
            return block_dequant(v, self.scale_f32(sn))
        raise SystemExit(f"{n}: dtype {dt} is not a dense tensor")

    def scale_f32(self, n):
        dt, a = self.raw(n)
        if dt in ("F8_E8M0", "U8"):
            return ue8m0_scale(a)
        if dt == "BF16":
            return bf16_to_f32(a)
        return a.astype(np.float32)

    def scale_e8m0(self, n):
        """a scale tensor as UE8M0 exponent bytes (an f32 / bf16 one must hold powers of two)"""
        dt, a = self.raw(n)
        if dt in ("F8_E8M0", "U8"):
            return np.ascontiguousarray(a, np.uint8)
        v = self.scale_f32(n)
        m, e = np.frexp(v)
        if not np.all((m == 0.5) | (v == 0)):
            raise SystemExit(f"{n}: scales are not powers of two (cannot be UE8M0)")
        return np.where(v == 0, 255, e - 1 + 127).astype(np.uint8)


def block_dequant(v, s):
    R, C = v.shape
    br, bc = -(-R // s.shape[0]), -(-C // s.shape[1])
    full = np.repeat(np.repeat(s, br, 0), bc, 1)[:R, :C]
    return (v * full).astype(np.float32)


# ---------------------------------------------------------------- the engine's files
class Resident:
    """DMENGRES1 (src/core weights.cpp ResFile): a 1 MiB text header, then every tensor 16 KB-aligned"""

    RESERVE = 1 << 20

    def __init__(self, path):
        self.path, self.tmp = path, path + ".tmp"
        self.f = open(self.tmp, "wb")
        self.f.write(b"\0" * self.RESERVE)
        self.cfg, self.tab, self.off = [], [], 0

    def add(self, name, a, dtype):
        a = np.ascontiguousarray(a)
        assert a.dtype.itemsize == {"u8": 1, "f16": 2, "bf16": 2, "f32": 4, "i64": 8}[dtype], (name, a.dtype, dtype)
        self.tab.append((name, dtype, self.off, a.nbytes, a.shape))
        self.f.write(a.tobytes())
        end = -(-(self.off + a.nbytes) // ALIGN) * ALIGN
        self.f.write(b"\0" * (end - self.off - a.nbytes))
        self.off = end

    def f32(self, name, a):
        self.add(name, np.asarray(a, np.float32), "f32")

    def i64(self, name, a):
        self.add(name, np.asarray(a, np.int64), "i64")

    def matrix(self, name, w, bits, exact=False):
        """a projection [rows, cols]: 8-bit affine (NAME.q/.s/.b), else bf16 (exact: bf16 when the values are bf16, else f32)"""
        w = np.asarray(w, np.float32)
        if bits == 8 and not exact and w.shape[0] >= 64 and w.shape[1] % 64 == 0:
            q, s, b = aff8(w)
            self.add(name + ".q", q, "u8")
            self.add(name + ".s", s.view(np.uint16), "f16")
            self.add(name + ".b", b.view(np.uint16), "f16")
        elif exact and not np.array_equal(bf16_to_f32(f32_to_bf16(w)), w):
            self.add(name, w, "f32")
        else:
            self.add(name, f32_to_bf16(w), "bf16")

    def close(self):
        lines = ["cfg %s %s" % kv for kv in self.cfg]
        lines += ["t %s %s %d %d %d %s" % (n, d, o, nb, len(sh), " ".join(map(str, sh))) for n, d, o, nb, sh in self.tab]
        lines.append("end")
        head = ("DMENGRES1 %d\n" % self.RESERVE + "\n".join(lines) + "\n").encode()
        assert len(head) <= self.RESERVE, "header larger than its reserved region"
        self.f.seek(0)
        self.f.write(head)
        self.f.close()
        os.replace(self.tmp, self.path)


def write_safetensors(path, tensors):
    """tensors: {name: (dtype, np array)} -> a safetensors file; returns {name: absolute data offset}"""
    hdr, off, blobs = {}, 0, []
    for n, (dt, a) in tensors.items():
        b = np.ascontiguousarray(a).tobytes()
        hdr[n] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)
    return {n: 8 + len(h) + v["data_offsets"][0] for n, v in hdr.items()}


def record_layout(H, I):
    """the MXFP4 record (src/core store.cpp parse_expert_format mxfp4_g32): offsets and the page-rounded size"""
    n = H * I
    gu_s = n
    dn_c = gu_s + 2 * n // 32
    dn_s = dn_c + n // 2
    used = dn_s + n // 32
    return {"gu_c": 0, "gu_s": gu_s, "dn_c": dn_c, "dn_s": dn_s, "used": used, "rec": -(-used // PAGE) * PAGE}


def pack_record(lay, g, u, d):
    """g, u: (codes [I, H/2], scales [I, H/32]) of w1 and w3; d: (codes [H, I/2], scales [H, I/32]) of w2"""
    rec = np.zeros(lay["rec"], np.uint8)
    I = g[0].shape[0]
    gu_c = np.empty((2 * I, g[0].shape[1]), np.uint8)
    gu_c[0::2], gu_c[1::2] = g[0], u[0]
    gu_s = np.empty((2 * I, g[1].shape[1]), np.uint8)
    gu_s[0::2], gu_s[1::2] = g[1], u[1]
    for off, a in ((lay["gu_c"], gu_c), (lay["gu_s"], gu_s), (lay["dn_c"], d[0]), (lay["dn_s"], d[1])):
        b = np.ascontiguousarray(a).reshape(-1)
        rec[off: off + b.size] = b
    return rec


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- conversion
def config_of(src):
    p = os.path.join(src, "inference", "config.json")
    a = json.load(open(p if os.path.exists(p) else os.path.join(src, "config.json")))
    a = a.get("text_config", a)
    hf = json.load(open(os.path.join(src, "config.json"))) if os.path.exists(os.path.join(src, "config.json")) else {}
    return a, hf


def ints(v):
    return ",".join(str(int(x)) for x in (v or []))


def expert_mx(R, base, rows, cols):
    """(codes, scales) of one expert matrix: the release's MXFP4 bytes, or a dense one quantised here"""
    w = base + ".weight"
    dt, a = R.raw(w)
    if dt in ("I8", "U8", "F4"):
        codes = np.ascontiguousarray(a.view(np.uint8).reshape(rows, cols // 2))
        return codes, R.scale_e8m0(base + ".scale").reshape(rows, cols // 32)
    return mxfp4_quantise(R.f32(w).reshape(rows, cols))


def convert(src, out, bits=8, engram_hash=None, template=None, log=print):
    a, hf = config_of(src)
    R = Release(src)
    H, NL, V = int(a["dim"]), int(a["n_layers"]), int(a["vocab_size"])
    NE, K, I = int(a["n_routed_experts"]), int(a["n_activated_experts"]), int(a["moe_inter_dim"])
    if a.get("score_func", "sqrtsoftplus") != "sqrtsoftplus":
        raise SystemExit(f"score_func {a.get('score_func')}: the engine computes sqrtsoftplus")
    if int(a.get("hc_mult", 4)) != 4 or int(a.get("hc_sinkhorn_iters", 20)) != 20:
        raise SystemExit("the engine computes 4 hyper-connection streams with 20 Sinkhorn iterations")
    if int(a.get("n_shared_experts", 1)) != 1:
        raise SystemExit("the engine computes one shared expert")
    eng = [int(x) for x in a.get("engram_layer_ids", []) or []]
    ng = int(a.get("engram_max_ngram_size", 1 if not eng else 3))
    nh, ed = int(a.get("engram_n_heads", 0)), int(a.get("engram_head_dim", 0))
    pad = int(a.get("engram_pad_id", hf.get("pad_token_id", 0) or 0))
    eos = hf.get("eos_token_id", a.get("eos_token_id", -1))
    eos = eos[0] if isinstance(eos, list) else eos
    eos = -1 if eos is None else int(eos)
    lay = record_layout(H, I)
    os.makedirs(os.path.join(out, "store"), exist_ok=True)
    hashes = dict(np.load(engram_hash)) if engram_hash else {}

    def hash_tensor(key, tensor):
        if key in hashes:
            return np.asarray(hashes[key], np.int64)
        if R.has(tensor):
            return R.raw(tensor)[1].astype(np.int64)
        raise SystemExit(f"Engram hash constant {key} absent (--engram-hash HASH.npz with the release's NgramHashState values)")

    # the embedding table: the release's bf16 bytes, in a file of their own
    dt, emb = R.raw("embed.weight")
    emb = emb if dt == "BF16" else f32_to_bf16(R.f32("embed.weight"))
    eoff = write_safetensors(os.path.join(out, "embeddings.safetensors"), {"embed.weight": ("BF16", emb.reshape(V, H))})["embed.weight"]
    del emb

    W = Resident(os.path.join(out, "dmeng_resident.bin"))
    cfg = {"model": "deepseek_v41", "hidden": H, "layers": NL, "vocab": V, "experts": NE, "topk": K, "inter": I,
           "head_dim": a["head_dim"], "n_heads": a["n_heads"], "q_lora_rank": a["q_lora_rank"], "o_groups": a["o_groups"],
           "o_lora_rank": a["o_lora_rank"], "rope_head_dim": a["rope_head_dim"], "window_size": a["window_size"],
           "index_n_heads": a.get("index_n_heads", 1), "index_head_dim": a.get("index_head_dim", a["rope_head_dim"]),
           "index_topk": a.get("index_topk", 1), "candidate_source_layer": a.get("candidate_source_layer", -1),
           "candidate_topk_blocks": a.get("candidate_topk_blocks", 1), "candidate_block_size": a.get("candidate_block_size", 1),
           "engram_max_ngram_size": ng, "engram_n_heads": nh, "engram_head_dim": ed, "engram_pad_id": pad,
           "norm_eps": a.get("norm_eps", 1e-6), "hc_eps": a.get("hc_eps", 1e-6), "hc_mult": 4, "hc_sinkhorn_iters": 20,
           "route_scale": a.get("route_scale", 1.5), "swiglu_limit": a.get("swiglu_limit", 10.0), "eos": eos,
           "compress_ratios": ints(list(a.get("compress_ratios", [0] * NL))[:NL]),
           "kv_source_layers": ints(a.get("kv_source_layers")), "index_source_layers": ints(a.get("index_source_layers")),
           "engram_layers": ints(eng), "rope_theta": a.get("rope_theta", 10000.0),
           "compress_rope_theta": a.get("compress_rope_theta", a.get("rope_theta", 10000.0)),
           "original_seq_len": a.get("original_seq_len", 0), "rope_factor": a.get("rope_factor", 1.0),
           "beta_fast": a.get("beta_fast", 32), "beta_slow": a.get("beta_slow", 1), "record_bytes": lay["rec"],
           "layer_file": "store/layer_%02d.bin", "emb_file": "embeddings.safetensors", "emb_off": eoff,
           "resident_bits": bits}
    W.cfg = [(k, repr(float(v)) if isinstance(v, float) else str(v)) for k, v in cfg.items()]
    kv_src, ix_src = set(map(int, a.get("kv_source_layers") or [])), set(map(int, a.get("index_source_layers") or []))
    ratios = list(a.get("compress_ratios", [0] * NL))[:NL]

    W.matrix("head.weight", R.f32("head.weight"), bits)
    W.f32("norm.weight", R.f32("norm.weight"))
    if eng:
        W.i64("engram.token_map", hash_tensor("token_map", "engram.token_map").reshape(V))
    engram_parts = []
    for L in range(NL):
        p = f"layers.{L}."
        for j in ("attn", "ffn"):
            W.matrix(p + f"hc_{j}_fn", R.f32(p + f"hc_{j}_fn"), bits, exact=True)
            W.f32(p + f"hc_{j}_base", R.f32(p + f"hc_{j}_base"))
            W.f32(p + f"hc_{j}_scale", R.f32(p + f"hc_{j}_scale"))
            W.f32(p + f"{j}_norm.weight", R.f32(p + f"{j}_norm.weight"))
        for n in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
            W.matrix(p + f"attn.{n}.weight", R.f32(p + f"attn.{n}.weight"), bits)
        for n in ("q_norm.weight", "kv_norm.weight", "attn_sink"):
            W.f32(p + "attn." + n, R.f32(p + "attn." + n))
        W.matrix(p + "ffn.gate.weight", R.f32(p + "ffn.gate.weight"), bits, exact=True)
        W.f32(p + "ffn.gate.bias", R.f32(p + "ffn.gate.bias") if R.has(p + "ffn.gate.bias") else np.zeros(NE))
        for n in ("w1", "w3", "w2"):
            W.matrix(p + f"ffn.shared_experts.{n}.weight", R.f32(p + f"ffn.shared_experts.{n}.weight"), bits)
        if L in kv_src:
            W.matrix(p + "attn.compressor.wkv.weight", R.f32(p + "attn.compressor.wkv.weight"), bits)
            W.f32(p + "attn.compressor.norm.weight", R.f32(p + "attn.compressor.norm.weight"))
            if int(ratios[L]) > 1:
                W.matrix(p + "attn.compressor.wgate.weight", R.f32(p + "attn.compressor.wgate.weight"), bits)
        if L in ix_src:
            W.matrix(p + "attn.indexer.wq_b.weight", R.f32(p + "attn.indexer.wq_b.weight"), bits)
            W.matrix(p + "attn.indexer.weights_proj.weight", R.f32(p + "attn.indexer.weights_proj.weight"), bits)
            if L in kv_src:
                W.matrix(p + "attn.indexer.wk.weight", R.f32(p + "attn.indexer.wk.weight"), bits)
                W.f32(p + "attn.indexer.k_norm.weight", R.f32(p + "attn.indexer.k_norm.weight"))
        if L in eng:
            e = p + "engram."
            W.matrix(e + "wkv.weight", R.f32(e + "wkv.weight"), bits)
            W.f32(e + "q_weight", R.f32(e + "q_weight"))
            W.f32(e + "k_weight", R.f32(e + "k_weight"))
            for k in ("multipliers", "primes", "offsets"):
                W.i64(e + k, hash_tensor(f"{L}.{k}", e + k))
            os.makedirs(os.path.join(out, "engram"), exist_ok=True)
            rows_rel = f"engram/layer_{L:02d}.rows"
            dt, rows = R.raw(e + "embed.weight")
            rows = np.ascontiguousarray(rows.view(np.uint8) if dt == "F8_E4M3" else f32_to_e4m3(R.f32(e + "embed.weight")))
            rows = rows.reshape(-1, ed)
            rows.tofile(os.path.join(out, rows_rel))
            W.cfg.append((e + "file", rows_rel))
            W.cfg.append((e + "rows", str(rows.shape[0])))
            engram_parts.append(rows_rel)
            sn = e + "embed.scale"
            if R.has(sn):
                s = R.scale_e8m0(sn).reshape(rows.shape[0], -1)
                if s.shape[1] == 1:  # one scale per row: repeated per 32 codes
                    s = np.repeat(s, ed // 32, 1)
                if s.shape[1] != ed // 32:
                    raise SystemExit(f"{sn}: {s.shape[1]} scales per row, the engine reads one per 32 codes")
                sc_rel = f"engram/layer_{L:02d}.scales"
                np.ascontiguousarray(s, np.uint8).tofile(os.path.join(out, sc_rel))
                W.cfg.append((e + "scales_file", sc_rel))
                W.cfg.append((e + "weight_scale", "1.0"))
                engram_parts.append(sc_rel)
            else:
                W.cfg.append((e + "weight_scale", repr(float(a.get("engram_weight_scale", 1.0)))))
        # the experts: one record per expert, in expert order
        with open(os.path.join(out, "store", f"layer_{L:02d}.bin"), "wb") as f:
            for x in range(NE):
                b = p + f"ffn.experts.{x}."
                f.write(pack_record(lay, expert_mx(R, b + "w1", I, H), expert_mx(R, b + "w3", I, H), expert_mx(R, b + "w2", H, I)).tobytes())
        log(f"layer {L + 1}/{NL}")
    W.close()

    for fn in ("tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json", "LICENSE", "README.md",
               "chat_template.jinja"):
        if os.path.exists(os.path.join(src, fn)) and not os.path.exists(os.path.join(out, fn)):
            shutil.copy(os.path.join(src, fn), os.path.join(out, fn))
    if os.path.isdir(os.path.join(src, "encoding")) and not os.path.exists(os.path.join(out, "encoding")):
        shutil.copytree(os.path.join(src, "encoding"), os.path.join(out, "encoding"))  # the release's prompt encoder
    manifest(out, template or os.path.join(HERE, "moved-store.json"), H=H, NL=NL, V=V, NE=NE, K=K, I=I, lay=lay, eng=eng,
             bits=bits, route_scale=float(cfg["route_scale"]), cap=float(cfg["swiglu_limit"]), engram_parts=engram_parts)
    return cfg


def manifest(out, template, H, NL, V, NE, K, I, lay, eng, bits, route_scale, cap, engram_parts):
    m = json.load(open(template))
    md = m["model"]
    md.update(hidden=H, vocab=V, physical_layers=NL, steps=NL, layer_types="A" * NL)
    ex = m["experts"]
    ex.update(experts_per_layer=NE, top_k=K, route_scale=route_scale, activation_caps={"gate": cap, "up": cap})
    fm = ex["formats"]["mxfp4_g32"]
    fm.update(record_bytes=lay["rec"], record_bytes_used=lay["used"])
    fm["matrices"] = [{"name": "gate_up", "shape": [2 * I, H], "codes": lay["gu_c"], "scales": lay["gu_s"],
                       "interleave": "rows 2j = gate (w1) row j, 2j + 1 = up (w3) row j"},
                      {"name": "down", "shape": [H, I], "codes": lay["dn_c"], "scales": lay["dn_s"]}]
    if "engram" in m.get("extras", {}):
        m["extras"]["engram"]["layers"] = eng
        m["extras"]["engram"]["required"] = bool(eng)
        m["extras"]["engram"].pop("bytes", None)
    m["resident"]["precision"] = "8-bit" if bits == 8 else "bf16"
    if "mac" in m.get("profiles", {}):
        m["profiles"]["mac"]["precision"] = m["resident"]["precision"]
    m["modes"]["exact"]["definition"] = m["modes"]["exact"]["definition"].replace("picks 6 experts", f"picks {K} experts")
    parts = []
    for q in m["parts"]:
        files = [q["path"].replace("{L:02d}", f"{L:02d}") for L in range(NL)] if "{L:02d}" in q["path"] else [q["path"]]
        if q["role"] == "engram":
            files = [f for f in engram_parts if f.endswith(os.path.splitext(q["path"])[1])]
        for f in files:
            p = os.path.join(out, f)
            if os.path.exists(p):
                parts.append({"path": f, "bytes": os.path.getsize(p), "sha256": sha256(p), "role": q["role"], "precision": q["precision"]})
    m["parts"] = parts
    res = os.path.join(out, "dmeng_resident.bin")
    for d in m["derived"]:
        if d["id"] == "resident_q8":
            d.update(sha256=sha256(res), bytes=os.path.getsize(res), path="dmeng_resident.bin")
    m["complete"] = all(q.get("sha256") for q in parts)
    m["generated"] = {"by": "python/convert/deepseek_v41/convert.py", "date": None}
    json.dump(m, open(os.path.join(out, "moved-store.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--resident-bits", type=int, choices=(8, 16), default=8)
    ap.add_argument("--engram-hash", default=None)
    ap.add_argument("--template", default=None)
    o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True)
    convert(o.src, o.out, o.resident_bits, o.engram_hash, o.template)
    print(f"{o.out}: deepseek_v41 model folder written")


if __name__ == "__main__":
    main()
