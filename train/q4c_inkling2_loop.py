"""Calibrated 4-bit in-memory weights of thinkingmachines/Inkling-2-Mini for memory-limited iPhones, adapted from
q4c_qwen3_5_moe.py (the 35B's export): same format, same fit, Inkling's matrices, names and loader. The weight
repository's derived/resident_q4...bin is made from this file by `ms_derive resident DIR --bits 4 --from-calibrated FILE`.

Matrix set = exactly what `ms_derive resident DIR --bits 4` quantises for inkling2_loop (src/format/derive.cpp,
resident_inkling2_loop): the output head model.llm.unembed (all 201,024 release rows) and, in each of the 24
physical layers, the six attention projections attn.{wq_du, wk_dv, wv_dv, wr_du, wo_ud, gate_attn} = 145 matrices,
4-bit affine, group 64 along the input. Everything else stays as the 8-bit file keeps it (derive.cpp, unchanged).

Loader: draft_head_inkling2_loop.py's (transformers PR 51050 at 6173a2f6, Inkling2LoopForCausalLM on the text config,
bf16, experts re-dequantised from the release with the float32 amax). PyTorch modules of the release keys (the PR's plain renames,
conversion_mapping.py "inkling2"): wq_du -> self_attn.q_proj.linear, wk_dv -> k_proj.linear, wv_dv -> v_proj.linear,
wr_du -> relative_position_bias.linear, wo_ud -> o_proj.linear, gate_attn -> o_proj.gate_proj, unembed -> lm_head (the
PR drops the padded rows 200,058..; checked equal to the release's first rows). Each module's weight is checked equal to
the release tensor bit for bit; the weights quantised are the release's bf16 values read from the release files.

Calibration (as the 35B): per input column, sum of x^2 over the first 16 TRAINING windows per domain of the router run's
data cache (--data-dir; the default run of router_inkling2_loop.py, 1024 tokens each), collected by forward pre-hooks
on the 144 projections (the looped layers 6..17 run three passes: all three passes count) and from last_hidden_state for the head (its input), floored at 0.1 of the mean.
Fit (q4c_qwen3_5_moe.fq_fit_parts, one change): per group fp16 scale and bias minimising the calibration-weighted squared
error; candidates = the PLAIN file's own scale/bias (the engine's BF16 rule, reproduced here) and min/max ranges
shrunk by FIT_SHRINK, each refined by weighted least squares; codes = nearest level (half to even), clamped to 0..15.
Change vs the 35B: the weights are fitted as released (bf16, exact in fp32) instead of after a cast to fp16, and the plain
candidate is the BF16 rule (Inkling's plain file) instead of MLX's fp16 rule.

Reported per matrix and per kind (q k v r o g head): weight relative RMS error and the calibration-weighted relative output
error sum_c e_c |dW[:, c]|^2 / sum_c e_c |W[:, c]|^2 (e = raw energy, no floor), for the plain file's values and the fit.
No quality scoring here (the agreement with the 8-bit engine is measured in the engine); after the file is reloaded and
checked bitwise against the fit, the fitted weights go into the model for the known-token check only ("Paris" in the
top 5; KNOWN_CHECK=0 skips it, for a tiny test model).

Output (--out-dir, default runs/q4c): ink_resident_q4c_g64.safetensors (~0.62 GB; refused if < 2 GB free there),
format as the 35B's: <base>.codes uint8 [R, C/2] (element 2j in the low nibble of byte j), <base>.scales / .biases
float16 [R, C/64], <base>.shape int64 [R, C]; <base> = release key without ".weight"; metadata "ink_q4c" (JSON);
and RUN.json. Needs the PyTorch model of transformers pull request 51050 (train/README.md). Without a GPU the model is
loaded on the CPU.
"""
import hashlib, json, math, os, re, shutil, signal, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402
from quantizers import round_half_away  # noqa: E402

_cli.parse(__doc__, __file__, [
    ("--repo", "REPO", None, "Hugging Face repository of the release (default thinkingmachines/Inkling-2-Mini at REVISION)"),
    ("--model-dir", "LOCAL_SRC", None, "a local copy of the release instead of downloading REPO"),
    ("--data-dir", "DATA_DIR", None, "the router run's tokenized data cache (<run dir>/data)"),
    ("--out-dir", "OUT_DIR", None, "where the safetensors file and RUN.json go (default runs/q4c)"),
    ("--hf-cache", "HF_CACHE", None, "where the release is downloaded (default: the Hugging Face cache)"),
])

t00 = time.time()
E = os.environ.get
REPO, REVISION = E("REPO", "thinkingmachines/Inkling-2-Mini"), E("REVISION", "ed40e7da625f594fc9c4990f5f66be24873c22d7")
RUN = E("RUN", "ink_q4c")
DATA_DIR = E("DATA_DIR", os.path.join("runs", "ink_r_main", "data"))
OUT_DIR = E("OUT_DIR", os.path.join("runs", "q4c"))
OUT_COPY = E("OUT_COPY", os.path.join(OUT_DIR, f"{RUN}.json"))
KNOWN_CHECK = bool(int(E("KNOWN_CHECK", "1")))
FNAME = E("FNAME", "ink_resident_q4c_g64.safetensors")
PARTS = "wiki web chat code agent".split()
CAL_WIN = int(E("CAL_WIN", "16"))
BATCH = int(E("BATCH", "8"))
G = 64
FIT_SHRINK = [1.0, 0.95, 0.9, 0.85, 0.8, 0.7]
FIT_ITERS = 4
CAL_FLOOR = 0.1
ROWS = 4096
PROJ = {"wq_du": ("q", "self_attn.q_proj.linear"), "wk_dv": ("k", "self_attn.k_proj.linear"), "wv_dv": ("v", "self_attn.v_proj.linear"),
        "wr_du": ("r", "self_attn.relative_position_bias.linear"), "wo_ud": ("o", "self_attn.o_proj.linear"),
        "gate_attn": ("g", "self_attn.o_proj.gate_proj")}  # src/format/derive.cpp's proj[6] order: q k v r o g
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
N_GPU = torch.cuda.device_count()


def log(_tag, **kw):
    print(f"[{time.time() - t00:7.0f}s] {_tag} " + json.dumps(kw), flush=True)


log("START", run=RUN, n_gpu=N_GPU, gpus=[torch.cuda.get_device_name(i) for i in range(N_GPU)], node=os.uname().nodename,
    job=E("JOB_ID"), launch_blocking=E("CUDA_LAUNCH_BLOCKING", "0"))
os.makedirs(OUT_DIR, exist_ok=True)
free_ = shutil.disk_usage(OUT_DIR).free
assert free_ >= 2 * 2**30, f"only {free_ / 2**30:.1f} GB free under {OUT_DIR}"

from huggingface_hub import get_token, snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

# ---------------------------------------------------------------- data
CALS = {}
for p in PARTS:
    blob = torch.load(os.path.join(DATA_DIR, f"{p}.pt"), weights_only=False)
    CALS[p] = blob["train"][:CAL_WIN].clone()
    del blob
log("DATA", cal_windows={p: len(v) for p, v in CALS.items()}, seq=int(CALS[PARTS[0]].shape[1]), cal_sum={p: int(v.long().sum()) for p, v in CALS.items()})

# ---------------------------------------------------------------- model (draft_head_inkling2_loop.py's loader)
HF_TOKEN = get_token()  # never printed
ALLOW = ["*.json", "*.jinja", "tiktoken/*", "model-*.safetensors"]
t_dl = time.time()
if os.path.isdir(E("LOCAL_SRC", "")):
    SRC = E("LOCAL_SRC")
else:
    for i in range(6):
        try:
            SRC = snapshot_download(REPO, revision=REVISION, cache_dir=E("HF_CACHE"), max_workers=16, token=HF_TOKEN, allow_patterns=ALLOW)
            break
        except Exception as e:  # noqa: BLE001
            log("DOWNLOAD_RETRY", attempt=i + 1, error=repr(e)[:300])
            time.sleep(30)
    else:
        raise SystemExit("download kept failing")
log("SOURCE", src=SRC, s=round(time.time() - t_dl))
tok = AutoTokenizer.from_pretrained(SRC)
TC = dict(json.load(open(os.path.join(SRC, "config.json")))["text_config"])
TCFG = Inkling2LoopTextConfig(**TC)
if "local_layer_ids" in TC:
    lt = ["hybrid_sliding" if i in TC["local_layer_ids"] else "hybrid" for i in range(TCFG.num_hidden_layers)]
    assert lt == TCFG.layer_types, "the release's local_layer_ids disagree with the PyTorch default layer_types"
NL = TCFG.num_hidden_layers
VU = int(TC.get("unpadded_vocab_size", TC["vocab_size"]))
split = E("LAYER_SPLIT")
LAYER_SPLIT, DMAP = [NL], None  # no GPU: everything on the CPU
if N_GPU:
    LAYER_SPLIT = [int(v) for v in split.split()] if split else [NL // N_GPU + (1 if i < NL % N_GPU else 0) for i in range(N_GPU)]
    assert sum(LAYER_SPLIT) == NL and len(LAYER_SPLIT) <= N_GPU, (LAYER_SPLIT, NL, N_GPU)
    NG_ = len(LAYER_SPLIT)
    DMAP, L0 = {"model.embed_tokens": 0, "model.message_input": 0}, 0
    for gi, n in enumerate(LAYER_SPLIT):
        for L in range(L0, L0 + n):
            DMAP[f"model.layers.{L}"] = gi
        L0 += n
    DMAP["model.norm"] = DMAP["model.final_input"] = DMAP["lm_head"] = NG_ - 1
    with torch.device("meta"):
        mm = Inkling2LoopForCausalLM(TCFG)
    for nm in [k for k, _ in mm.named_parameters()] + [k for k, _ in mm.named_buffers()]:
        if not any(nm == k or nm.startswith(k + ".") for k in DMAP):
            DMAP[".".join(nm.split(".")[:2])] = NG_ - 1
            log("DEVICE_MAP_ADDED", module=".".join(nm.split(".")[:2]))
    del mm
t_ld = time.time()
model, info = Inkling2LoopForCausalLM.from_pretrained(SRC, config=TCFG, dtype=torch.bfloat16, device_map=DMAP,
                                                     experts_implementation=E("EXPERTS_IMPL", "grouped_mm" if N_GPU else "eager"), output_loading_info=True)
assert not {k: v for k, v in info.items() if v and k != "unexpected_keys"}, info
assert all(k.startswith("model.visual.") for k in info.get("unexpected_keys", [])), "unexpected non-vision keys"
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)

WMAP = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


@torch.no_grad()
def exact_dequant():  # draft_head_inkling2_loop.py / router_inkling2_loop.py, unchanged
    dev_rel, luts = {}, {}
    for L, layer in enumerate(model.model.layers):
        ex = layer.mlp.experts
        dev = ex.gate_up_proj.device
        for srcn, dst, inter in (("w13", ex.gate_up_proj, True), ("w2", ex.down_proj, False)):
            pre = f"model.llm.layers.{L}.mlp.experts.{srcn}_weight"
            with safe_open(os.path.join(SRC, WMAP[pre]), framework="pt", device="cpu") as f:
                w, s = f.get_tensor(pre), f.get_tensor(pre + "_scale")
                nv = w.dtype == torch.uint8
                if nv:
                    amax = f.get_tensor(pre + "_amax").float()
                    den = f.get_tensor(pre + "_outer_scale_denominator").float()
            wu = w.view(torch.uint8) if w.dtype != torch.uint8 else w
            su = s.view(torch.uint8) if s.dtype != torch.uint8 else s
            if nv:
                if str(dev) not in luts:
                    byte = torch.arange(256)
                    luts[str(dev)] = torch.stack((E2M1[byte & 0xF], E2M1[byte >> 4]), dim=-1).to(dev)
                lut, fac = luts[str(dev)], (amax / den).to(dev)
            dmax, rmax = 0.0, 0.0
            for e0 in range(0, wu.shape[0], 16):
                sl = slice(e0, min(wu.shape[0], e0 + 16))
                if nv:
                    c = wu[sl].to(dev).long()
                    bs = su[sl].to(dev).view(torch.float8_e4m3fn).float()
                    v = (lut[c].view(*bs.shape, 16) * bs[..., None] * fac[sl, None, None, None]).reshape(c.shape[0], c.shape[1], -1)
                else:
                    v = wu[sl].to(dev).view(torch.float8_e4m3fn).float().view(*su[sl].shape, 32) * torch.exp2(su[sl].to(dev).float() - 127)[..., None]
                    v = v.reshape(v.shape[0], v.shape[1], -1)
                if inter:
                    v = v.view(v.shape[0], v.shape[1] // 2, 2, v.shape[2]).transpose(1, 2).reshape(v.shape)
                dmax = max(dmax, float((dst[sl].float() - v).abs().max()))
                rmax = max(rmax, float(v.abs().max()))
                dst[sl] = v.to(dst.dtype)
            dev_rel[f"L{L}.{srcn}"] = dmax / max(rmax, 1e-30)
    return dev_rel


DEQ = exact_dequant()
log("EXACT_DEQUANT", pr_rel_dev_max=round(max(DEQ.values()), 6))
assert max(DEQ.values()) < 0.02, "exact dequant far from the PR's values: decode error"
IN_DEV = model.model.embed_tokens.weight.device
HEAD = model.lm_head
log("LOADED", s=round(time.time() - t_ld), VU=VU, layer_split=LAYER_SPLIT, mem_gb=[round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(N_GPU)])


@torch.no_grad()
def known():
    s_ = tok("The capital of France is", return_tensors="pt", add_special_tokens=False).input_ids.to(IN_DEV)
    h = model.model(input_ids=s_, use_cache=False).last_hidden_state[0, -1:].to(HEAD.weight.device)
    return [tok.decode([t]) for t in HEAD(h).float()[0].topk(5).indices.tolist()]


top5_ref = known()
log("KNOWN", top5=top5_ref)
assert not KNOWN_CHECK or any("Paris" in t for t in top5_ref), top5_ref

# ---------------------------------------------------------------- the matrix set (src/format/derive.cpp resident_inkling2_loop)
MODS = dict(model.named_modules())
MATS = []  # (release key, engine name, kind, module)
MATS.append(("model.llm.unembed.weight", "head", "head", HEAD))
for L in range(NL):
    for rk, (short, mod) in PROJ.items():
        MATS.append((f"model.llm.layers.{L}.attn.{rk}.weight", f"{L}.{short}", short, MODS[f"model.layers.{L}.{mod}"]))
rel_attn = sorted(k for k in WMAP if re.fullmatch(r"model\.llm\.layers\.\d+\.attn\.(wq_du|wk_dv|wv_dv|wr_du|wo_ud|gate_attn)\.weight", k))
assert rel_attn == sorted(k for k, _, kind, _ in MATS if kind != "head"), "release attention projections differ from the set"
assert len(MATS) == 1 + 6 * NL, len(MATS)


def release(key):
    with safe_open(os.path.join(SRC, WMAP[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


for key, en, kind, m in MATS:  # the PyTorch module holds exactly the release's values (the head: its first VU rows)
    w = release(key)
    assert w.dtype == torch.bfloat16 and w.dim() == 2 and w.shape[1] % G == 0, (key, w.dtype, tuple(w.shape))
    mw = m.weight.data.cpu()
    ok = torch.equal(mw, w[:VU]) and mw.shape[0] == VU if kind == "head" else torch.equal(mw, w)
    assert ok, f"{key}: the module's weight is not the release tensor"
log("SET", matrices=len(MATS), params=sum(int(m.weight.numel()) for *_, m in MATS), head_release_rows=int(release("model.llm.unembed.weight").shape[0]))

# ---------------------------------------------------------------- calibration
acc = {en: torch.zeros(m.weight.shape[1], dtype=torch.float64, device=m.weight.device) for _, en, _, m in MATS}
calls = {en: 0 for _, en, _, _ in MATS}


def energy(en_):
    def h(mod, a):
        x = a[0].reshape(-1, a[0].shape[-1])
        acc[en_].add_(x.double().pow(2).sum(0))
        calls[en_] += x.shape[0]
    return h


hooks = [m.register_forward_pre_hook(energy(en)) for _, en, kind, m in MATS if kind != "head"]
t_c = time.time()
with torch.no_grad():
    for p, data in CALS.items():
        for i in range(0, len(data), BATCH):
            x = data[i:i + BATCH].long().to(IN_DEV)
            hh = model.model(input_ids=x, use_cache=False).last_hidden_state.to(HEAD.weight.device)
            xx = hh.reshape(-1, hh.shape[-1])
            acc["head"].add_(xx.double().pow(2).sum(0))
            calls["head"] += xx.shape[0]
for h in hooks:
    h.remove()
CALIB = {en: v.float() for en, v in acc.items()}
del acc
tokens = sum(int(v.numel()) for v in CALS.values())
log("CALIB", s=round(time.time() - t_c), tokens=tokens, rows_seen={k: calls[k] for k in ("head", "0.q", f"{TC['loop_config']['core_start']}.q", f"{NL - 1}.q")})
assert all(c > 0 for c in calls.values()), [k for k, c in calls.items() if c == 0]


# ---------------------------------------------------------------- fit
def plain_parts(w, bits=4):
    """the engine's plain rule for Inkling (quant.cpp quantize_rows, Rule::BF16, bf16 source): returns codes [r, c/G, G]
    (from the unrounded fp32 scale/bias, as quant.cpp), and the stored scale/bias (fp32 -> bf16 -> f16) as fp32 values"""
    n_bins = float((1 << bits) - 1)
    wg = w.float().reshape(w.shape[0], -1, G)
    w_min = wg.amin(-1, keepdim=True)
    w_max = wg.amax(-1, keepdim=True).clamp_min(0.0)
    scale = torch.clamp((w_max - w_min) / n_bins, min=1e-7)
    side = w_min.abs() > w_max.abs()
    scale = torch.where(side, scale, -scale)
    edge = torch.where(side, w_min, w_max)
    q0 = round_half_away(edge / scale)
    at_zero = q0 == 0
    scale = torch.where(at_zero, scale, edge / torch.where(at_zero, torch.ones_like(q0), q0))
    bias = torch.where(at_zero, torch.zeros_like(edge), edge)
    q = torch.clamp(round_half_away((wg - bias) / scale), min=0.0, max=n_bins)
    s16 = scale.squeeze(-1).to(torch.bfloat16).to(torch.float16)
    b16 = bias.squeeze(-1).to(torch.bfloat16).to(torch.float16)
    return q, s16.float(), b16.float()


def fq_fit_parts(w, bits, a, s_plain, b_plain):
    """q4c_qwen3_5_moe.fq_fit_parts with the weights as released (exact bf16 in fp32) and the plain BF16-rule candidate"""
    L_ = float((1 << bits) - 1)
    r, c = w.shape
    wg = w.float().reshape(r, c // G, G)
    aw = a.float().reshape(1, c // G, G)
    asum = aw.sum(-1)

    def codes(s16, b16):
        return ((wg - b16[..., None]) / torch.where(s16 != 0, s16, torch.ones_like(s16))[..., None]).round().clamp_(0, L_)

    def werr(s16, b16):
        return (aw * (wg - codes(s16, b16) * s16[..., None] - b16[..., None]) ** 2).sum(-1)

    best_s, best_b = s_plain.clone(), b_plain.clone()
    best_e = werr(best_s, best_b)
    lo, hi = wg.amin(-1), wg.amax(-1)
    for sh in FIT_SHRINK:
        s = (hi - lo) * sh / L_
        b = lo + (hi - lo) * (1 - sh) / 2
        for it in range(FIT_ITERS + 1):
            s16, b16 = s.half().float(), b.half().float()
            q = codes(s16, b16)
            err = (aw * (wg - q * s16[..., None] - b16[..., None]) ** 2).sum(-1)
            better = err < best_e
            best_e = torch.where(better, err, best_e)
            best_s = torch.where(better, s16, best_s)
            best_b = torch.where(better, b16, best_b)
            if it == FIT_ITERS:
                break
            mq = (aw * q).sum(-1) / asum
            mw = (aw * wg).sum(-1) / asum
            vq = (aw * (q - mq[..., None]) ** 2).sum(-1)
            cqw = (aw * (q - mq[..., None]) * (wg - mw[..., None])).sum(-1)
            s_new = torch.where(vq > 0, cqw / vq.clamp_min(1e-30), s16)
            ok = s_new > 0
            s = torch.where(ok, s_new, s16)
            b = torch.where(ok, mw - s_new * mq, b16)
    return codes(best_s, best_b), best_s, best_b


def col_weights(en):
    e = CALIB[en].float()
    m = e.mean()
    return (1 - CAL_FLOOR) * e / m.clamp_min(1e-30) + CAL_FLOOR if m > 0 else torch.ones_like(e)


def pack(q):
    q = q.to(torch.uint8)
    return q[:, 0::2] | (q[:, 1::2] << 4)


def unpack(pk):
    out_ = torch.empty((pk.shape[0], pk.shape[1] * 2), dtype=torch.uint8, device=pk.device)
    out_[:, 0::2] = pk & 0xF
    out_[:, 1::2] = pk >> 4
    return out_


t0 = time.time()
tensors, mats, FITTED = {}, [], {}
KINDS = ["q", "k", "v", "r", "o", "g", "head"]
agg = {k: {"w2": 0.0, "dw2_plain": 0.0, "dw2_cal": 0.0, "ew2": 0.0, "edw2_plain": 0.0, "edw2_cal": 0.0} for k in KINDS + ["all"]}
with torch.no_grad():
    for key, en, kind, m in MATS:
        dev = m.weight.device
        w = release(key).to(dev).float()
        a = col_weights(en).to(dev)
        e_raw = CALIB[en].to(dev).double()
        cs, ss, bs, dps = [], [], [], []
        for r0 in range(0, w.shape[0], ROWS):
            wr = w[r0:r0 + ROWS]
            qp, sp, bp = plain_parts(wr)
            dps.append((qp * sp[..., None] + bp[..., None]).reshape(wr.shape))
            q, s16, b16 = fq_fit_parts(wr, 4, a, sp, bp)
            cs.append(q.reshape(q.shape[0], -1))
            ss.append(s16)
            bs.append(b16)
        q, s16, b16, dplain = torch.cat(cs), torch.cat(ss), torch.cat(bs), torch.cat(dps)
        deq = (q.reshape(q.shape[0], -1, G) * s16[..., None] + b16[..., None]).reshape(w.shape)
        c_w = w.pow(2).sum(0, dtype=torch.float64)  # per input column sums of squares (fp32 squares, fp64 sums)
        c_p = (dplain - w).pow(2).sum(0, dtype=torch.float64)
        c_c = (deq - w).pow(2).sum(0, dtype=torch.float64)
        st = {"w2": float(c_w.sum()), "dw2_plain": float(c_p.sum()), "dw2_cal": float(c_c.sum()),
              "ew2": float((c_w * e_raw).sum()), "edw2_plain": float((c_p * e_raw).sum()), "edw2_cal": float((c_c * e_raw).sum())}
        for k_ in (kind, "all"):
            for f_, v_ in st.items():
                agg[k_][f_] += v_
        base = key[: -len(".weight")]
        tensors[f"{base}.codes"] = pack(q).cpu()
        tensors[f"{base}.scales"] = s16.half().cpu()
        tensors[f"{base}.biases"] = b16.half().cpu()
        tensors[f"{base}.shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
        assert torch.equal(tensors[f"{base}.scales"].float(), s16.cpu()) and torch.equal(tensors[f"{base}.biases"].float(), b16.cpu())
        mats.append({"base": base, "engine_name": en, "kind": kind, "shape": list(w.shape), "group": G, "bits": 4,
                     "weight_rel_rms_plain": math.sqrt(st["dw2_plain"] / st["w2"]), "weight_rel_rms_cal": math.sqrt(st["dw2_cal"] / st["w2"]),
                     "out_rel_err_plain": st["edw2_plain"] / st["ew2"], "out_rel_err_cal": st["edw2_cal"] / st["ew2"]})
        FITTED[en] = deq.to("cpu")  # the head keeps all release rows here; the module gets the first VU
        del w, q, deq, dplain
torch.cuda.empty_cache()
ERR = {k: {"weight_rel_rms_plain": round(math.sqrt(v["dw2_plain"] / v["w2"]), 5), "weight_rel_rms_cal": round(math.sqrt(v["dw2_cal"] / v["w2"]), 5),
           "out_rel_err_plain": round(v["edw2_plain"] / v["ew2"], 6), "out_rel_err_cal": round(v["edw2_cal"] / v["ew2"], 6),
           "out_err_ratio_cal_over_plain": round(v["edw2_cal"] / max(v["edw2_plain"], 1e-300), 4)} for k, v in agg.items()}
fit = {"s": round(time.time() - t0), "matrices": len(mats), "by_kind": ERR}
log("FIT", s=fit["s"], matrices=len(mats))
for k in KINDS + ["all"]:
    log("ERR", kind=k, **ERR[k])

# the metadata strings are kept as in the run that made the published file (so the file's bytes match)
meta = {"format": "aff4_g64 resident (docs/FORMAT.md, section 2.3): per matrix <base>.codes uint8 [rows, cols/2] (two per byte, element 2j "
                  "in the low nibble of byte j), <base>.scales / <base>.biases float16 [rows, cols/64], <base>.shape int64 [rows, cols]; "
                  "container stems in matrices[].engine_name (<L>.q / .k / .v / .r / .o / .g, head) -> <stem>.q4 = codes, .s = scales, .b = biases; "
                  "groups of 64 along the input (cols); w = code * scale + bias (scales may be negative)",
        "fit": "q36_q4c_export.py q4c on Inkling: per group fp16 scale and bias minimising the calibration-weighted squared error "
               "(column weight 0.9 * energy / mean + 0.1, energy = sum of x^2 over 16 training windows per domain of ink_r_main, looped "
               "layers' three passes included); weights as released (bf16); candidates = the engine's plain BF16-rule scale/bias + shrunk min/max",
        "repo": REPO, "revision": REVISION, "matrices": mats, "calibration_tokens": tokens}
os.makedirs(OUT_DIR, exist_ok=True)
path = os.path.join(OUT_DIR, FNAME)
save_file(tensors, path + ".tmp", metadata={"ink_q4c": json.dumps(meta)})
os.replace(path + ".tmp", path)
del tensors
h_ = hashlib.sha256()
with open(path, "rb") as fh:
    for blk in iter(lambda: fh.read(1 << 24), b""):
        h_.update(blk)
written = {"path": path, "bytes": os.path.getsize(path), "sha256": h_.hexdigest(), "free_gb_before": round(free_ / 2**30, 1)}
log("WRITTEN", **written)

out = {"run": RUN, "repo": REPO, "revision": REVISION, "cal_win": CAL_WIN, "calibration_tokens": tokens, "known_top5_ref": top5_ref,
       "fit": fit, "file": written, "matrices": mats, "gpu": [torch.cuda.get_device_name(i) for i in range(N_GPU)], "job": E("JOB_ID")}


def save():
    os.makedirs(os.path.dirname(os.path.abspath(OUT_COPY)), exist_ok=True)
    json.dump(out, open(OUT_COPY + ".tmp", "w"), indent=1)
    os.replace(OUT_COPY + ".tmp", OUT_COPY)


save()

# ---------------------------------------------------------------- load the file back, check bitwise, known-token check
diff = 0
with safe_open(path, framework="pt", device="cpu") as f, torch.no_grad():
    md = json.loads(f.metadata()["ink_q4c"])
    assert [x["engine_name"] for x in md["matrices"]] == [en for _, en, _, _ in MATS]
    assert len(f.keys()) == 4 * len(MATS)
    for x, (key, en, kind, m) in zip(md["matrices"], MATS):
        base = x["base"]
        shp = f.get_tensor(f"{base}.shape").tolist()
        q = unpack(f.get_tensor(f"{base}.codes")).float()
        s16, b16 = f.get_tensor(f"{base}.scales").float(), f.get_tensor(f"{base}.biases").float()
        deq = (q.reshape(shp[0], -1, G) * s16[..., None] + b16[..., None]).reshape(shp)
        if not torch.equal(deq, FITTED[en]):
            diff += 1
        m.weight.data = (deq[:VU] if kind == "head" else deq).to(m.weight.device, torch.bfloat16).contiguous()
out["reload"] = {"matrices_differing_from_fit": diff}
assert diff == 0, "the file does not reproduce the fitted weights"
out["known_top5_q4c"] = known()
log("RELOAD", diff=diff, known_top5_q4c=out["known_top5_q4c"])
save()
log("Q4C_EXPORT_DONE", file=written, s=round(time.time() - t00))
