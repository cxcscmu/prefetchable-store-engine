"""dmeng on the tiny random DeepSeek-V4.1-Flash (tests/deepseek_v41/make_tiny.py) against a pure-PyTorch reference
forward pass, token by token, computed in float64 from the synthetic RELEASE's tensors (not from the converted files):

  python3 tests/deepseek_v41/tiny_check.py [--dmeng build/dmeng] [--tiny OUT_OF_make_tiny] [--out DIR]
  (python: torch, numpy. TINY / TINY_OUT / DMENG_BIN set the same from the environment, as tests/tiny_all.sh passes them;
  without a tiny model one is generated under the output folder. TORCH_PY: re-run under that python when this one lacks
  torch or numpy.)

The reference follows the model as src/models/deepseek_v41 runs it, written independently from the release's tensors:
bf16 projections as released; FP8 E4M3 projections dequantised with their block scales and rounded to bf16 (what the
16-bit resident file holds); MXFP4 experts decoded from E2M1 codes and UE8M0 scales; FP8 Engram rows with their weight
scale or per-32 exponents; the Engram hash, single-pass mHC with Sinkhorn, CSA2 attention (window, compressor, indexer,
candidate blocks, attention sinks, inverse RoPE on the output, grouped wo_a), the sqrt(softplus) router with selection bias,
clamped SwiGLU routed + shared experts.

  A. dmeng --prec f32 (the exact reference path) vs the reference, teacher-forced: max |logit diff| < 1e-4
     (40 tokens with every expert held; 120 tokens with few slots: evictions and re-reads, window and compressed KV)
  B. exact mode is lossless: --prec f32 logits bit-identical whatever the expert cache holds
  C. dmeng --prec i16 (the speed path), greedy decoding: the generated ids equal the reference's greedy ids (100%)
  D. fast mode (--profile mac --mode fast: the manifest's Paper-2 preset) runs cleanly (exit 0, ids in range, finite
     logits) and reads fewer MB from the store than exact mode with the same cache
  E. the batched prefill (layer-major chunk pass) equals single steps bit for bit: dmserve --check (the logits after the
     prompt, every byte of the fixed state and of the KV, the greedy continuation) over sub-chunks of 64 / 7, several
     spans, few slots; dmeng --prefill-chunk N vs 1 on the f32 and i16 paths (logits after the prompt, generated ids,
     --state-check); dmserve --check-ckpt (the prefix cache's captured checkpoints)
  F. multi-position verify + commit equals single steps: dmeng --verify-check (passes of 2-8 positions, every third with a
     wrong last draft rolled back: every kept position's logits and the final state bit for bit; f32 and i16, few
     slots), and --draft fixed / lookup / comp generate exactly plain decoding's ids
  G. the screened head (fast_head, on an 8-bit resident copy of the tiny model: make_tiny.py --resident-bits 8): greedy
     ids equal the full head's (plain, after a batched prefill, under --draft fixed / lookup), --verify-check with the
     screened head (each verify position screened as its single step), exact top-k sampling equal to the full head's
"""
import argparse, json, math, os, struct, subprocess, sys, tempfile

try:
    import numpy as np
    import torch
except ImportError:
    py = os.environ.get("TORCH_PY")
    if py and not os.environ.get("_DSV41_REEXEC"):  # (a venv's python may resolve to this same binary: no path test)
        os.environ["_DSV41_REEXEC"] = "1"
        os.execv(py, [py] + sys.argv)
    raise SystemExit("tiny_check.py needs torch and numpy (or TORCH_PY=<a python with them>)")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_default_dtype(torch.float64)
F64 = torch.float64

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--dmeng", default=os.environ.get("DMENG_BIN", os.path.join(REPO, "build", "dmeng")))
ap.add_argument("--tiny", default=os.environ.get("TINY"))
ap.add_argument("--out", default=os.environ.get("TINY_OUT", os.path.join(REPO, "build", "tests", "deepseek_v41")))
o = ap.parse_args()
BIN = os.path.abspath(o.dmeng)
os.makedirs(o.out, exist_ok=True)
if not o.tiny:
    o.tiny = os.path.join(o.out, "tiny")
    r = subprocess.run([sys.executable, os.path.join(REPO, "tests", "deepseek_v41", "make_tiny.py"), o.tiny], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"make_tiny.py failed:\n{r.stdout}\n{r.stderr}")
REL, MOD = os.path.join(o.tiny, "release"), os.path.join(o.tiny, "model")
TMP = tempfile.mkdtemp()
lines, fails, res = [], [], {}


def say(s):
    print(s, flush=True)
    lines.append(s)


# ---------------------------------------------------------------- the release's tensors (own reader: no converter code)
def load_release(path):
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = (v["dtype"], tuple(v["shape"]), data[a:b])
    return out


RT = load_release(os.path.join(REL, "model.safetensors"))
A = json.load(open(os.path.join(REL, "inference", "config.json")))
HASH = dict(np.load(os.path.join(REL, "engram_hash.npz")))
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def raw(name, np_dtype):
    dt, shape, b = RT[name]
    return torch.from_numpy(np.frombuffer(b, np_dtype).copy().reshape(shape)), dt


def e4m3(codes_u8):
    return codes_u8.view(torch.float8_e4m3fn).to(torch.float32)


def resident_bits():
    with open(os.path.join(MOD, "dmeng_resident.bin"), "rb") as f:
        head = f.read(1 << 20).split(b"\nend\n")[0].decode()
    cfg = dict(l.split(" ", 2)[1:] for l in head.splitlines() if l.startswith("cfg "))
    return int(cfg.get("resident_bits", "16"))


RES_BITS = resident_bits()
EXACT = ("hc_attn_fn", "hc_ffn_fn", "ffn.gate.weight")  # kept exact in the resident file whatever its bits


def q8(w):
    """the converter's 8-bit rule (src/core quant_aff8): per 64 inputs b = min, s = (max - min) / 255, both f16, the
    code round((w - b) / s), computed in f32; the engine reads q * s + b"""
    R_, C_ = w.shape
    g = w.reshape(R_, C_ // 64, 64)
    mn, mx = g.min(-1, keepdim=True).values, g.max(-1, keepdim=True).values
    b = mn.to(torch.float16).to(torch.float32)
    s = ((mx - mn) / 255).to(torch.float16).to(torch.float32)
    q = torch.where(s > 0, torch.floor((g - b) / s + 0.5), torch.zeros(()))
    return (q.clamp(0, 255).to(F64) * s.to(F64) + b.to(F64)).reshape(R_, C_)


def W(name):
    """a dense tensor as the engine holds it, in float64: as released (bf16 / f32), an FP8 one block-dequantised in f32;
    a projection then as the resident file holds it (16-bit: bf16; 8-bit: the q8 rule on the f32 values)"""
    dt = RT[name][0]
    if dt == "BF16":
        u, _ = raw(name, np.int16)
        v = u.view(torch.bfloat16).to(torch.float32)
    elif dt == "F32":
        v = raw(name, np.float32)[0]
    elif dt == "F8_E4M3":
        v = e4m3(raw(name, np.uint8)[0])
        s = raw(name[: -len(".weight")] + ".scale", np.float32)[0]
        br, bc = -(-v.shape[0] // s.shape[0]), -(-v.shape[1] // s.shape[1])
        v = v * s.repeat_interleave(br, 0).repeat_interleave(bc, 1)[: v.shape[0], : v.shape[1]]
    else:
        raise SystemExit(f"{name}: {dt}")
    proj = v.dim() == 2 and not name.endswith(EXACT) and name != "embed.weight"
    if proj and RES_BITS == 8 and v.shape[0] >= 64 and v.shape[1] % 64 == 0:
        return q8(v)
    if proj or dt == "BF16":
        return v.to(torch.bfloat16).to(F64)  # (bf16 values unchanged; an FP8 product rounded to bf16)
    return v.to(F64)


def MX(name, rows, cols):
    codes, _ = raw(name + ".weight", np.uint8)
    sc, _ = raw(name + ".scale", np.uint8)
    c = torch.stack([codes & 15, codes >> 4], -1).reshape(rows, cols).long()
    s = torch.where(sc == 255, torch.zeros((), dtype=F64), torch.pow(2.0, sc.to(F64) - 127))
    return (E2M1[c].to(F64).reshape(rows, cols // 32, 32) * s.reshape(rows, cols // 32, 1)).reshape(rows, cols)


H, NL, V, NE, K, I = A["dim"], A["n_layers"], A["vocab_size"], A["n_routed_experts"], A["n_activated_experts"], A["moe_inter_dim"]
D, NH, QR, OG, OR, RD = A["head_dim"], A["n_heads"], A["q_lora_rank"], A["o_groups"], A["o_lora_rank"], A["rope_head_dim"]
IH, ID, TOPK = A["index_n_heads"], A["index_head_dim"], A["index_topk"]
WIN, CAND, NBLK, BS = A["window_size"], A["candidate_source_layer"], A["candidate_topk_blocks"], A["candidate_block_size"]
NG, ENH, ED, PAD = A["engram_max_ngram_size"], A["engram_n_heads"], A["engram_head_dim"], A["engram_pad_id"]
EPS, HC_EPS, SCALE, CAP = A["norm_eps"], A["hc_eps"], A["route_scale"], A["swiglu_limit"]
RATIOS, KVS, IXS, ENG = A["compress_ratios"], A["kv_source_layers"], A["index_source_layers"], A["engram_layer_ids"]
M64 = (1 << 64) - 1


def rope_tables():
    """inv / compressed inv as the engine stores them (computed in double, kept in float)"""
    th, cth, orig, fac = A["rope_theta"], A["compress_rope_theta"], A["original_seq_len"], A["rope_factor"]
    inv, cinv = [], []
    for j in range(RD // 2):
        a, c = th ** (-2.0 * j / RD), cth ** (-2.0 * j / RD)
        if orig > 0:
            corr = lambda b: RD * math.log(orig / (b * 2 * math.pi)) / (2 * math.log(cth))
            low, high = max(0.0, math.floor(corr(A["beta_fast"]))), min(RD - 1.0, math.ceil(corr(A["beta_slow"])))
            ramp = min(1.0, max(0.0, (j - low) / max(high - low, 1e-3)))
            c *= (1 - ramp) + ramp / fac
        inv.append(np.float32(a))
        cinv.append(np.float32(c))
    return inv, cinv


INV, CINV = rope_tables()


def rotate(x, freq, p, inverse=False):
    """the last RD values of x in interleaved pairs, by the float32 angle p * freq[i] (as the engine rounds it)"""
    x = x.clone()
    for i in range(RD // 2):
        ang = float(np.float32(np.float32(p) * freq[i])) * (-1 if inverse else 1)
        c, s = math.cos(ang), math.sin(ang)
        k0 = x.shape[-1] - RD + 2 * i
        u, v = x[..., k0].clone(), x[..., k0 + 1].clone()
        x[..., k0], x[..., k0 + 1] = u * c - v * s, u * s + v * c
    return x


def rms(x, w=None):
    y = x / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS)
    return y * w if w is not None else y


class Ref:
    def __init__(self):
        self.L = []
        for l in range(NL):
            p = f"layers.{l}."
            g = {k: W(p + k) for k in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
                                       "attn_norm.weight", "ffn_norm.weight", "attn.wq_a.weight", "attn.wq_b.weight",
                                       "attn.wkv.weight", "attn.wo_a.weight", "attn.wo_b.weight", "attn.q_norm.weight",
                                       "attn.kv_norm.weight", "attn.attn_sink", "ffn.gate.weight", "ffn.gate.bias",
                                       "ffn.shared_experts.w1.weight", "ffn.shared_experts.w3.weight", "ffn.shared_experts.w2.weight")}
            for k in ("attn.compressor.wkv.weight", "attn.compressor.norm.weight", "attn.compressor.wgate.weight",
                      "attn.indexer.wq_b.weight", "attn.indexer.weights_proj.weight", "attn.indexer.wk.weight",
                      "attn.indexer.k_norm.weight", "engram.wkv.weight", "engram.q_weight", "engram.k_weight"):
                if p + k in RT:
                    g[k] = W(p + k)
            g["experts"] = [(MX(p + f"ffn.experts.{e}.w1", I, H), MX(p + f"ffn.experts.{e}.w3", I, H), MX(p + f"ffn.experts.{e}.w2", H, I))
                            for e in range(NE)]
            if l in ENG:
                rows = e4m3(raw(p + "engram.embed.weight", np.uint8)[0]).to(F64)
                if p + "engram.embed.scale" in RT:
                    s = raw(p + "engram.embed.scale", np.float32)[0].to(F64)
                    rows = (rows.reshape(rows.shape[0], -1, 32) * s.reshape(rows.shape[0], -1, 1)).reshape(rows.shape[0], ED)
                else:
                    rows = rows * A["engram_weight_scale"]
                g["table"] = rows
                g["mult"] = [int(x) for x in HASH[f"{l}.multipliers"]]
                g["primes"] = [int(x) for x in HASH[f"{l}.primes"]]
                g["offsets"] = [int(x) for x in HASH[f"{l}.offsets"]]
            # the layer's KV source (the last at or before it) and index source
            g["source"] = max([s for s in KVS if s <= l], default=-1)
            g["index"] = max([s for s in IXS if s <= l], default=-1)
            self.L.append(g)
        self.emb = W("embed.weight")
        self.head, self.norm = W("head.weight"), W("norm.weight")
        self.tmap = [int(x) for x in HASH["token_map"]]
        self.cov = {"clamped": 0, "compressed_keys": 0, "candidate_filtered": 0, "index_ties_at_zero": 0}
        self.reset()

    def reset(self):
        self.pos = 0
        self.hist = [self.tmap[PAD]] * (NG - 1)
        self.kv = [{} for _ in range(NL)]     # per layer, position -> rotated kv
        self.ck = [{} for _ in range(NL)]     # compressor inputs (kv, gate)
        self.comp = [{} for _ in range(NL)]   # position -> (compressed rotated kv, index key)

    def mixes(self, g, j, h):
        n = "attn" if j == 0 else "ffn"
        fn, base, sc = g[f"hc_{n}_fn"], g[f"hc_{n}_base"], g[f"hc_{n}_scale"]
        hf = h.reshape(-1)
        r = 1.0 / math.sqrt(float((hf * hf).mean()) + EPS)
        z = fn @ hf
        pre = torch.sigmoid(z[:4] * r * sc[0] + base[:4]) + HC_EPS
        post = 2 * torch.sigmoid(z[4:8] * r * sc[1] + base[4:8])
        comb = torch.softmax((z[8:] * r * sc[2] + base[8:]).reshape(4, 4), -1) + HC_EPS
        for it in range(A["hc_sinkhorn_iters"]):
            if it:
                comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
            comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
        return pre, post, comb

    def engram(self, g, tok, h):
        hsh = (self.tmap[tok] * g["mult"][0]) & M64
        parts = []
        for n in range(1, NG):
            hsh ^= (self.hist[n - 1] * g["mult"][n]) & M64
            for a in range(ENH):
                col = (n - 1) * ENH + a
                parts.append(g["table"][hsh % g["primes"][col] + g["offsets"][col]])
        kv = g["engram.wkv.weight"] @ torch.cat(parts)
        qk = g["engram.q_weight"] * g["engram.k_weight"]
        for a in range(4):
            ha, ka = h[a], kv[a * H:(a + 1) * H]
            dot = float((ha * qk[a * H:(a + 1) * H] * ka).sum())
            dot /= math.sqrt(float((ha * ha).sum()) / H + EPS) * math.sqrt(float((ka * ka).sum()) / H + EPS) * math.sqrt(H)
            gate = 1 / (1 + math.exp(-math.copysign(math.sqrt(max(abs(dot), 1e-6)), dot)))
            h[a] = ha + gate * kv[4 * H:]
        return h

    def attention(self, l, x, sel):
        g, p, ratio = self.L[l], self.pos, RATIOS[l]
        freq = CINV if ratio else INV
        qr = rms(g["attn.wq_a.weight"] @ x, g["attn.q_norm.weight"])
        q = rotate((g["attn.wq_b.weight"] @ qr).reshape(NH, D), freq, p)
        self.kv[l][p] = rotate(rms(g["attn.wkv.weight"] @ x, g["attn.kv_norm.weight"]), freq, p)
        if ratio and g["source"] == l:
            gate = g["attn.compressor.wgate.weight"] @ x if ratio > 1 else torch.zeros(D)
            self.ck[l][p] = (g["attn.compressor.wkv.weight"] @ x, gate)
            if (p + 1) % ratio == 0:
                ts = range(p + 1 - ratio, p + 1)
                gs = torch.stack([self.ck[l][t][1] for t in ts])
                vs = torch.stack([self.ck[l][t][0] for t in ts])
                c = rms((torch.softmax(gs, 0) * vs).sum(0), g["attn.compressor.norm.weight"])
                ik = rms(g["attn.indexer.wk.weight"] @ c, g["attn.indexer.k_norm.weight"])
                self.comp[l][p] = (rotate(c, freq, p + 1 - ratio), rotate(ik, freq, p + 1 - ratio))
        if ratio and g["index"] == l:
            src, n = g["source"], (p + 1) // ratio
            iq = rotate((g["attn.indexer.wq_b.weight"] @ qr).reshape(IH, ID), freq, p)
            iw = g["attn.indexer.weights_proj.weight"] @ x
            score = []
            for t in range(n):
                k = self.comp[src][(t + 1) * ratio - 1][1]
                score.append(sum(max(float(iq[a] @ k), 0.0) * float(iw[a]) / math.sqrt(ID * IH) for a in range(IH)))
            if l == CAND and n:
                nb = -(-n // BS)
                bs = [-math.inf] * nb
                for t in range(n):
                    bs[t // BS] = max(bs[t // BS], score[t])
                bs[-1] = math.inf
                order = sorted(range(nb), key=lambda b: -bs[b])  # stable: ties keep the lower block
                sel["cand"] = [0] * nb
                for b in order[:NBLK]:
                    sel["cand"][b] = 1
            cand = sel.get("cand", [])
            s = [t for t in range(n) if CAND < 0 or l <= CAND or (t // BS < len(cand) and cand[t // BS])]
            self.cov["candidate_filtered"] += n - len(s)
            self.cov["index_ties_at_zero"] += max(0, sum(1 for t in s if score[t] == 0.0) - 1)
            s = sorted(s, key=lambda t: -score[t])[:TOPK]
            sel["sel"] = sorted(s)
        keys = [self.kv[l][t] for t in range(max(0, p - WIN + 1), p + 1)]
        if ratio:
            keys += [self.comp[g["source"]][(t + 1) * ratio - 1][0] for t in sel.get("sel", [])]
            self.cov["compressed_keys"] += len(sel.get("sel", []))
        Kt = torch.stack(keys)
        out = torch.zeros(NH, D)
        for a in range(NH):
            sc = (Kt @ q[a]) / math.sqrt(D)
            sink = float(g["attn.attn_sink"][a])
            m = max(sink, float(sc.max()))
            e = torch.exp(sc - m)
            den = math.exp(sink - m) + float(e.sum())
            out[a] = rotate((e / den) @ Kt, freq, p, inverse=True)
        o_ = out.reshape(-1)
        wd = NH * D // OG
        low = torch.cat([g["attn.wo_a.weight"][j * OR:(j + 1) * OR] @ o_[j * wd:(j + 1) * wd] for j in range(OG)])
        return g["attn.wo_b.weight"] @ low

    def act(self, gg, uu):
        self.cov["clamped"] += int((gg > CAP).sum() + (uu.abs() > CAP).sum())
        gg = torch.clamp(gg, max=CAP)
        return gg * torch.sigmoid(gg) * torch.clamp(uu, -CAP, CAP)

    def moe(self, l, x):
        g = self.L[l]
        lg = g["ffn.gate.weight"] @ x
        sc = torch.sqrt(torch.nn.functional.softplus(lg, threshold=20))
        bz = (sc + g["ffn.gate.bias"]).tolist()
        pick = sorted(range(NE), key=lambda e: (-bz[e], e))[:K]
        w = sc[pick] / (sc[pick].sum() + 1e-20) * SCALE
        y = torch.zeros(H)
        for j, e in enumerate(pick):
            w1, w3, w2 = g["experts"][e]
            y = y + w[j] * (w2 @ self.act(w1 @ x, w3 @ x))
        s1, s3, s2 = g["ffn.shared_experts.w1.weight"], g["ffn.shared_experts.w3.weight"], g["ffn.shared_experts.w2.weight"]
        return y + s2 @ self.act(s1 @ x, s3 @ x), pick

    def step(self, tok):
        h = self.emb[tok].repeat(4, 1)
        pre, sel = torch.full((4,), 0.25), {}
        for l in range(NL):
            g = self.L[l]
            if l in ENG:
                h = self.engram(g, tok, h)
            for j in range(2):
                nxt, post, comb = self.mixes(g, j, h)
                x = rms(pre @ h, g["attn_norm.weight" if j == 0 else "ffn_norm.weight"])
                y = self.attention(l, x, sel) if j == 0 else self.moe(l, x)[0]
                h = post[:, None] * y[None, :] + comb.T @ h
                pre = nxt
        logits = self.head @ rms(pre @ h, self.norm)
        self.hist = [self.tmap[tok]] + self.hist[:-1]
        self.pos += 1
        return logits

    def teacher(self, ids):
        self.reset()
        return np.stack([self.step(t).numpy() for t in ids])

    def greedy(self, prompt, n):
        self.reset()
        for t in prompt:
            lg = self.step(t)
        out = []
        for _ in range(n):
            out.append(int(torch.argmax(lg)))
            lg = self.step(out[-1])
        return out


# ---------------------------------------------------------------- dmeng
BASE = ["--ctx", "512", "--threads", "2", "--readers", "2", "--mem", "plain", "--res-mem", "plain"]


def dmeng(*flags, name="run", ids=None, teacher=True, n=0, profile="none", model=None):
    cmd = [BIN, "--model", model or MOD, "--profile", profile, *BASE]
    lp = os.path.join(TMP, name + ".f32")
    ip = os.path.join(TMP, name + ".ids")
    open(ip, "w").write(",".join(map(str, ids)))
    if teacher:
        cmd += ["--teacher", ip, "--dump-logits", lp]
    else:
        op = os.path.join(TMP, name + ".out")
        cmd += ["--prompt-file", ip, "--n", str(n), "--out-ids", op, "--dump-logits", lp]
    cmd += list(flags)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"dmeng failed ({r.returncode}): {' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
    info = json.loads(r.stdout.strip().splitlines()[-1])
    logits = np.fromfile(lp, dtype=np.float32)
    if teacher:
        return logits.reshape(len(ids), V), info
    gen = [int(x) for x in open(op).read().strip().split(",") if x]
    return gen, logits, info


def compare(name, got, want, tol):
    d = np.abs(got - want)
    agree = int((got.argmax(1) == want.argmax(1)).sum())
    ok = tol is None or float(d.max()) <= tol
    res[name] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "argmax_agree": agree, "positions": len(got), "tol": tol, "pass": ok}
    say(f"{'INFO' if tol is None else ('PASS' if ok else 'FAIL')}  {name:72s} max|diff| {d.max():.2e} mean {d.mean():.1e} "
        f"(tol {tol})  argmax {agree}/{len(got)}  max|logit| {np.abs(want).max():.2f}")
    if not ok:
        fails.append(name)
        say("      per position: " + " ".join(f"{x:.1e}" for x in d.max(1)[:48]))


def check(name, ok, detail):
    res[name] = {"pass": bool(ok), "detail": detail}
    say(f"{'PASS' if ok else 'FAIL'}  {name:72s} {detail}")
    if not ok:
        fails.append(name)


rng = np.random.default_rng(0)
ids40 = rng.integers(2, V, 40).tolist()
ids120 = rng.integers(2, V, 120).tolist()
ALL = ["--cache-gb", "0.01"]      # 64 slots: every record of the 4 x 16 held
FEW = ["--cache-gb", "0.0002"]    # a handful of slots: evictions and re-reads
ref = Ref()
picks = []

say(f"== tiny deepseek_v41: {o.tiny}  (dmeng {BIN}, resident {RES_BITS}-bit)")
say("== A. exact reference path (--prec f32) vs the float64 reference, teacher-forced")
want40 = ref.teacher(ids40)
got40, info40 = dmeng("--prec", "f32", *ALL, ids=ids40, name="a40")
compare("A f32, all experts held, 40 tokens", got40, want40, 1e-4)
want120 = ref.teacher(ids120)
got120, info120 = dmeng("--prec", "f32", *FEW, ids=ids120, name="a120")
compare(f"A f32, few slots ({info120['reads']} reads), 120 tokens", got120, want120, 1e-4)
# coverage of the paths the reference took over A (so a pass is not vacuous)
cv = ref.cov
check("A coverage: clamped SwiGLU, compressed keys, candidate filtering all exercised",
      cv["clamped"] > 0 and cv["compressed_keys"] > 0 and cv["candidate_filtered"] > 0, json.dumps(cv))

say("== B. exact mode is lossless: logits identical whatever the cache holds")
got40few, infof = dmeng("--prec", "f32", *FEW, ids=ids40, name="b40")
check("B f32 logits bit-identical, all held vs few slots", np.array_equal(got40few, got40),
      f"max|diff| {np.abs(got40few - got40).max():.1e}, reads {info40['reads']} vs {infof['reads']}")
got40i, _ = dmeng("--prec", "i16", *ALL, ids=ids40, name="b40i")
got40if, _ = dmeng("--prec", "i16", *FEW, ids=ids40, name="b40if")
check("B i16 logits bit-identical, all held vs few slots", np.array_equal(got40i, got40if), f"max|diff| {np.abs(got40i - got40if).max():.1e}")
compare("B' i16 vs the reference (info: activation rounding)", got40i, want40, None)

say("== C. the speed path (--prec i16): greedy decoding equals the reference's greedy decoding")
for k, (plen, n) in enumerate(((8, 32), (24, 40))):
    prompt = rng.integers(2, V, plen).tolist()
    want = ref.greedy(prompt, n)
    gen, _, _ = dmeng("--prec", "i16", *FEW, ids=prompt, teacher=False, n=n, name=f"c{k}")
    gen = gen[-n:]
    same = sum(int(a == b) for a, b in zip(gen, want))
    check(f"C i16 greedy, prompt {plen}, {n} tokens: ids equal the reference's", gen == want, f"{same}/{n} equal; first diverging at "
          f"{next((i for i, (a, b) in enumerate(zip(gen, want)) if a != b), None)}")

say("== D. fast mode (the manifest's preset) vs exact, same small cache")
man = json.load(open(os.path.join(MOD, "moved-store.json")))
fast_engine = man["modes"]["fast"]["engine"]
prompt = rng.integers(2, V, 16).tolist()
CACHE = ["--cache-gb", "0.00025"]
gx, lx, ix = dmeng("--mode", "exact", *CACHE, ids=prompt, teacher=False, n=64, name="dx", profile="mac")
gf, lf, ifa = dmeng("--mode", "fast", *CACHE, ids=prompt, teacher=False, n=64, name="df", profile="mac")
check("D fast resolves to the manifest's modes.fast.engine", ifa["resolved"]["mode"] == fast_engine, ifa["resolved"]["mode"])
check("D exact resolves to lossless", ix["resolved"]["mode"] == "lossless", ix["resolved"]["mode"])
ok = len(gf) >= 64 and all(0 <= t < V for t in gf) and np.isfinite(lf).all()
check("D fast runs cleanly: 64 ids in range, finite logits", ok, f"{len(gf)} ids")
def store_mb(i):
    """MB read from the store over the run: the prompt's and the decode's"""
    return i.get("prefill_mb_read", 0.0) + i["mb_read_per_token"] * i.get("tokens", 0)


mbx, mbf = store_mb(ix), store_mb(ifa)
ap_ = ifa.get("approx", {})
check("D fast reads fewer store bytes than exact", mbf < mbx,
      f"MB read {mbf:.3f} vs {mbx:.3f} ({100 * (1 - mbf / mbx):.0f}% less); picks left out per token "
      f"{ap_.get('replaced_per_token', 0):.2f}; ids equal to exact {sum(int(a == b) for a, b in zip(gf, gx))}/{len(gx)}")
res["D"] = {"exact": {"mb_read": mbx, "hit_rate": ix["hit_rate"], "picks": ix["picks"]},
            "fast": {"mb_read": mbf, "hit_rate": ifa["hit_rate"], "picks": ifa["picks"]}, "fast_approx": ap_, "engine": fast_engine}

# ---------------------------------------------------------------- E, F, G: the chunk pass, verify + commit, screened head
SRV = os.path.abspath(os.environ.get("DMSERVE_BIN", os.path.join(os.path.dirname(BIN), "dmserve")))


def run_json(cmd, env=None):
    """a command's exit code and its last stdout line as JSON (None when it is not JSON)"""
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    try:
        js = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        js = None
    return r.returncode, js, (r.stdout[-1500:] + "\n" + r.stderr[-2500:])


def ids_file(ids, name):
    p = os.path.join(TMP, name + ".ids")
    open(p, "w").write(",".join(map(str, ids)))
    return p


say("== E. the batched prefill equals single steps, bit for bit")
rng_e = np.random.default_rng(7)
ids300 = rng_e.integers(2, V, 300).tolist()
ip300 = ids_file(ids300, "e300")
if os.path.exists(SRV):
    for nm, extra in (("sub-chunks of 64", ["--chunk", "64", "--span", "8192"]),
                      ("sub-chunks of 7", ["--chunk", "7", "--span", "8192"]),
                      ("3 spans of 100, sub-chunks of 32", ["--chunk", "32", "--span", "100"]),
                      ("few slots, sub-chunks of 64", ["--chunk", "64", "--span", "8192", "--cache-gb", "0.0002"])):
        cmd = [SRV, "--model", MOD, "--profile", "none", "--cache-gb", "0.01", "--mem", "plain", "--res-mem", "plain", "--ctx", "512",
               "--threads", "2", "--readers", "2", "--check", ip300, "--gen", "16", *extra]
        rc, js, tail = run_json(cmd)
        ok = bool(js) and js.get("logit_bits_differ") == 0 and js.get("fixed_state_bytes_differ") == 0 and js.get("kv_bytes_differ") == 0 \
            and js.get("greedy_identical") is True
        keys = ("logit_bits_differ", "fixed_state_bytes_differ", "kv_bytes_differ", "kv_first_differing_position", "greedy_identical")
        check(f"E dmserve --check, 300 tokens, {nm}", ok, json.dumps({k: js.get(k) for k in keys}) if js else tail)
    # the prefix cache: checkpoints captured inside batched spans (the Engram history delivered through the sink), each
    # restored request equal to a cold computation
    ck = ids_file(rng_e.integers(2, V, 400).tolist(), "eck")
    rc, js, tail = run_json([SRV, "--model", MOD, "--profile", "none", "--cache-gb", "0.01", "--mem", "plain", "--res-mem", "plain", "--ctx", "512",
                             "--chunk", "32", "--span", "8192", "--ckpt-every", "64", "--ckpt-min", "64", "--ckpt-gb", "0", "--check-ckpt", ck, "--gen", "8",
                             "--threads", "2", "--readers", "2"])
    check("E dmserve --check-ckpt (captured checkpoints, restored requests equal to cold ones)", bool(js) and bool(js.get("passed")),
          json.dumps({k: js.get(k) for k in ("passed", "long", "identical", "diverging") if k in js}) if js else tail)
else:
    check("E dmserve found (the batched prefill checks need it)", False, SRV)
for prec in ("f32", "i16"):
    prompt = ids300[:180]
    g1, l1, i1 = dmeng("--prec", prec, *FEW, "--prefill-chunk", "1", ids=prompt, teacher=False, n=24, name=f"e1{prec}")
    for pc in ("32", "5"):
        gb, lb, ib = dmeng("--prec", prec, *FEW, "--prefill-chunk", pc, ids=prompt, teacher=False, n=24, name=f"eb{prec}{pc}")
        check(f"E dmeng {prec}: --prefill-chunk {pc} == 1: logits after a 180-token prompt bit-identical, 24 ids equal",
              np.array_equal(lb, l1) and gb == g1, f"logit bits differ {int((lb.view(np.uint32) != l1.view(np.uint32)).sum())}, "
              f"ids equal {sum(int(a == b) for a, b in zip(gb, g1))}/{len(g1)}; prefill {ib.get('prefill', ib.get('prefill_s'))}")
    gs, _, isc = dmeng("--prec", prec, *FEW, "--prefill-chunk", "32", "--state-check", ids=prompt, teacher=False, n=16, name=f"es{prec}")
    sc = isc.get("state_check", {})
    check(f"E dmeng {prec} --state-check after a batched prefill: the saved state restored decodes the same ids", sc.get("same_ids") is True, json.dumps(sc))

say("== F. multi-position verify + commit equals single steps (rejected drafts rolled back exactly)")
prompt_f = ids300[:40]
for prec, cache in (("f32", ALL), ("i16", ALL), ("i16", FEW), ("f32", FEW)):
    cmd = [BIN, "--model", MOD, "--profile", "none", *BASE, "--prec", prec, *cache, "--prompt-file", ids_file(prompt_f, "fv"), "--n", "4",
           "--verify-check", "48"]
    rc, js, tail = run_json(cmd)
    vc = (js or {}).get("verify_check", {})
    ok = rc == 0 and vc.get("ok") is True and vc.get("rollbacks", 0) > 0 and vc.get("logits_compared", 0) >= 40
    check(f"F --verify-check 48, {prec}, {'few slots' if cache is FEW else 'all held'}: logits and state bit for bit, rollbacks exercised",
          ok, json.dumps(vc) if vc else tail)
# drafting: a repetitive prompt (the lookup finds earlier matches), greedy; the ids must be plain decoding's
pat = rng_e.integers(2, V, 10).tolist()
prompt_d = pat * 6
for prec in ("i16", "f32"):
    base_ids, _, _ = dmeng("--prec", prec, *FEW, ids=prompt_d, teacher=False, n=64, name=f"fp{prec}")
    for mode, extra in (("fixed", ["--draft-gate", "0"]), ("lookup", ["--draft-gate", "0"]), ("comp", ["--mode", "lossless"])):
        g, _, inf = dmeng("--prec", prec, *FEW, "--draft", mode, *extra, ids=prompt_d, teacher=False, n=64, name=f"fd{prec}{mode}")
        dj = inf.get("draft", {})
        ok = g[:len(base_ids)] == base_ids
        check(f"F --draft {mode}, {prec}: 64 ids equal plain decoding's", ok,
              f"ids equal {sum(int(a == b) for a, b in zip(g, base_ids))}/{len(base_ids)}; verifies {dj.get('verifies')}, drafted "
              f"{dj.get('drafted')}, accepted {dj.get('accepted')}")

say("== G. the screened head (8-bit resident): exact greedy and top-k")
T8 = os.path.join(o.out, "tiny8")
if not os.path.exists(os.path.join(T8, "model", "moved-store.json")):
    r = subprocess.run([sys.executable, os.path.join(REPO, "tests", "deepseek_v41", "make_tiny.py"), T8, "--resident-bits", "8"],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"make_tiny.py --resident-bits 8 failed:\n{r.stdout}\n{r.stderr}")
M8 = os.path.join(T8, "model")
prompt_g = rng_e.integers(2, V, 24).tolist()
g0, _, i0 = dmeng("--prec", "i16", *FEW, "--fast-head", "0", ids=prompt_g, teacher=False, n=48, name="g0", model=M8)
g1, _, i1 = dmeng("--prec", "i16", *FEW, "--fast-head", "1", ids=prompt_g, teacher=False, n=48, name="g1", model=M8)
fh = i1.get("model", {}).get("fast_head")
check("G screened head ran (stats present) and its greedy ids equal the full head's (48 tokens)", fh is not None and g1 == g0,
      f"ids equal {sum(int(a == b) for a, b in zip(g1, g0))}/{len(g0)}; fast_head {json.dumps(fh)}")
gp, _, _ = dmeng("--prec", "i16", *FEW, "--fast-head", "1", "--prefill-chunk", "8", ids=prompt_g, teacher=False, n=48, name="gp", model=M8)
check("G screened head after a batched prefill: ids equal the full head's single-step run", gp == g0,
      f"ids equal {sum(int(a == b) for a, b in zip(gp, g0))}/{len(g0)}")
rc, js, tail = run_json([BIN, "--model", M8, "--profile", "none", *BASE, "--prec", "i16", *FEW, "--fast-head", "1",
                         "--prompt-file", ids_file(prompt_g, "gv"), "--n", "4", "--verify-check", "40"])
vc = (js or {}).get("verify_check", {})
check("G --verify-check 40 with the screened head: each verify position's screened logits are its single step's, state exact",
      rc == 0 and vc.get("ok") is True and vc.get("rollbacks", 0) > 0, json.dumps(vc) if vc else tail)
prompt_gd = pat * 4 + rng_e.integers(2, V, 4).tolist()
gd0, _, _ = dmeng("--prec", "i16", *FEW, "--fast-head", "0", ids=prompt_gd, teacher=False, n=48, name="gd0", model=M8)
for mode, extra in (("fixed", []), ("lookup", ["--draft-gate", "0"])):
    g, _, inf = dmeng("--prec", "i16", *FEW, "--fast-head", "1", "--draft", mode, *extra, ids=prompt_gd, teacher=False, n=48,
                      name=f"gd{mode}", model=M8)
    dj, fh = inf.get("draft", {}), inf.get("model", {}).get("fast_head")
    check(f"G screened head under --draft {mode}: ids equal the full head's plain decoding", g[:len(gd0)] == gd0 and fh is not None,
          f"ids equal {sum(int(a == b) for a, b in zip(g, gd0))}/{len(gd0)}; verifies {dj.get('verifies')}, accepted {dj.get('accepted')}; "
          f"verify {json.dumps(inf.get('model', {}).get('verify'))}")
samp = ["--temp", "0.9", "--top-k", "8", "--seed", "3"]
gs0, _, _ = dmeng("--prec", "i16", *FEW, "--fast-head", "0", *samp, ids=prompt_g, teacher=False, n=48, name="gs0", model=M8)
gs1, _, is1 = dmeng("--prec", "i16", *FEW, "--fast-head", "1", *samp, ids=prompt_g, teacher=False, n=48, name="gs1", model=M8)
check("G screened exact top-8 (head_topk 8): sampled ids equal the full head's for the same seed",
      gs1 == gs0 and is1.get("model", {}).get("fast_head") is not None, f"ids equal {sum(int(a == b) for a, b in zip(gs1, gs0))}/{len(gs0)}")

json.dump({"checks": res, "fails": fails}, open(os.path.join(o.out, "tiny_check.json"), "w"), indent=1)
open(os.path.join(o.out, "tiny_check.txt"), "w").write("\n".join(lines) + "\n")
say(f"TINY CHECK deepseek_v41 {'PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
