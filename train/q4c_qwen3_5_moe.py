"""Calibrated 4-bit in-memory weights of Qwen/Qwen3.6-35B-A3B for memory-limited iPhones (the weight repository's
derived/resident_q4...bin is made from this file by `ms_derive resident DIR --bits 4 --from-calibrated FILE`), and a
check that the file is what was measured.

The matrices: the engine's 251-matrix in-memory set (attention q/k/v/o of 10 layers, Gated DeltaNet in_proj_qkv /
in_proj_z / out_proj of 30, shared experts gate/up/down of 40, lm_head; = quantizers.resident_q_rule), 4-bit affine,
group 64 along the input, fp16 scale and bias per group fitted to minimise the squared output error under a diagonal
calibration (per input column: sum of x^2 over the first 16 TRAINING windows per domain of the router run's data cache,
floored at 0.1 of the mean), candidates = the plain MLX q4 scale/bias and min/max ranges shrunk by FIT_SHRINK, each
refined by weighted least squares; codes = nearest level (round half to even), clamped to 0..15.
Scales may be negative (MLX's own affine rule puts the larger-magnitude edge at code 15); w = code * scale + bias holds as is.

Output (safetensors, one group per matrix, the release's tensor name without ".weight" as <base>):
  <base>.codes   uint8 [rows, cols/2]  two codes per byte, element 2j in the LOW nibble of byte j (docs/FORMAT.md, section 2.3, aff4_g64)
  <base>.scales  float16 [rows, cols/64]
  <base>.biases  float16 [rows, cols/64]
  <base>.shape   int64 [2] = [rows (outputs), cols (inputs)]
  metadata "r2_q4c" (JSON): format, revision, calibration, matrix list (base, module, shape), dequant rule.
Then the file is loaded back, dequantised into the model, checked equal to the fitted values bit for bit, and scored
(KL over the reference's top 32 and top-1 agreement on 32 held-out windows per domain; compute path: experts fp16
weights / fp32 accumulation, in-memory linears fp32 weights), beside the same fit scored in memory and an earlier
in-memory measurement of the same fit on an 80 GB GPU (REFERENCE_ROW).
Inputs: the release (downloaded, or --model-dir) and the router run's tokenized data cache (--data-dir: the data/ folder
of router_qwen3_5_moe.py's default run). Outputs in --out-dir: q36_resident_q4c_g64.safetensors (~1.1 GB) and RUN.json.
Without a GPU everything runs on the CPU (for the repository's tiny test model; KNOWN_CHECK=0 skips the known-sentence
check there).
"""
import hashlib, json, math, os, re, sys, time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402
from quantizers import mlx_q_parts  # noqa: E402

_cli.parse(__doc__, __file__, [
    ("--repo", "REPO", None, "Hugging Face repository of the release (default Qwen/Qwen3.6-35B-A3B at REVISION)"),
    ("--model-dir", "LOCAL_SRC", None, "a local copy of the release instead of downloading REPO"),
    ("--data-dir", "DATA_DIR", None, "the router run's tokenized data cache (<run dir>/data: wiki.pt, web.pt, chat.pt, code.pt, agent.pt)"),
    ("--out-dir", "OUT_DIR", None, "where the safetensors file and RUN.json go (default runs/q4c)"),
    ("--hf-cache", "HF_CACHE", None, "where the release is downloaded (default: the Hugging Face cache)"),
])

t00 = time.time()
E = os.environ.get
REPO, REVISION = E("REPO", "Qwen/Qwen3.6-35B-A3B"), E("REVISION", "345d467b117d1fd5eda9b879a5988de9ae5f47a7")
RUN = E("RUN", "q36_r2_q4c")
DATA_DIR = E("DATA_DIR", os.path.join("runs", "q36_r_main", "data"))
OUT_DIR = E("OUT_DIR", os.path.join("runs", "q4c"))
OUT_COPY = E("OUT_COPY", os.path.join(OUT_DIR, f"{RUN}.json"))
FNAME = E("FNAME", "q36_resident_q4c_g64.safetensors")
PARTS = "wiki web chat code agent".split()
SMOKE = bool(int(E("SMOKE", "0")))
N_WIN = int(E("N_WIN", "2" if SMOKE else "32"))
CAL_WIN = int(E("CAL_WIN", "16"))
EVAL_B = 8
TOPK_REF = 32
G = 64
FIT_SHRINK = [1.0, 0.95, 0.9, 0.85, 0.8, 0.7]
FIT_ITERS = 4
CAL_FLOOR = 0.1
ROWS = 4096
REFERENCE_ROW = {"kl": {"wiki": 0.02981, "web": 0.02428, "chat": 0.04041, "code": 0.01465, "agent": 0.30479},
             "top1": {"wiki": 0.9153, "web": 0.9058, "chat": 0.9224, "code": 0.9697, "agent": 0.9094}, "gpu": "H100 80GB"}
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
N_GPU = torch.cuda.device_count()
KNOWN_CHECK = bool(int(E("KNOWN_CHECK", "1")))
os.makedirs(OUT_DIR, exist_ok=True)


def log(_tag, **kw):
    print(f"[{time.time() - t00:7.0f}s] {_tag} " + json.dumps(kw), flush=True)


from huggingface_hub import get_token, snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM  # noqa: E402

HF_TOKEN = get_token()  # never printed
log("START", run=RUN, n_gpu=N_GPU, gpus=[torch.cuda.get_device_name(i) for i in range(N_GPU)], node=os.uname().nodename,
    job=E("JOB_ID"), hf_token_found=HF_TOKEN is not None, smoke=SMOKE)
if os.path.isdir(E("LOCAL_SRC", "")):
    SRC = E("LOCAL_SRC")
else:
    for i in range(6):
        try:
            SRC = snapshot_download(REPO, revision=REVISION, cache_dir=E("HF_CACHE"), max_workers=16, token=HF_TOKEN)
            break
        except Exception as e:  # noqa: BLE001
            log("DOWNLOAD_RETRY", attempt=i + 1, error=repr(e)[:300])
            time.sleep(30)
    else:
        raise SystemExit("download kept failing")
log("DOWNLOADED", src=SRC)
tok = AutoTokenizer.from_pretrained(SRC)
WMAP = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]

EVALS, CALS = {}, {}
for p in PARTS:
    blob = torch.load(os.path.join(DATA_DIR, f"{p}.pt"), weights_only=False)
    EVALS[p], CALS[p] = blob["eval"][:N_WIN].clone(), blob["train"][:CAL_WIN].clone()
    del blob
log("DATA", eval_sum={p: int(v.long().sum()) for p, v in EVALS.items()}, cal_sum={p: int(v.long().sum()) for p, v in CALS.items()})

mm = {i: f"{int(torch.cuda.get_device_properties(i).total_memory / 2**30 - float(E('RESERVE_GB', '9')))}GiB" for i in range(N_GPU)} or None
TCFG = AutoConfig.from_pretrained(SRC)
TCFG = getattr(TCFG, "text_config", TCFG)
model, info = Qwen3_5MoeForCausalLM.from_pretrained(SRC, config=TCFG, dtype=torch.bfloat16, device_map="auto" if N_GPU else None, max_memory=mm,
                                                    experts_implementation=E("EXPERTS_IMPL", "grouped_mm" if N_GPU else "eager"), output_loading_info=True)
assert not {k: v for k, v in info.items() if v and k != "unexpected_keys"}, info
assert not N_GPU or not [p_ for p_ in model.parameters() if p_.device.type != "cuda"], "parameters off the GPU"
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
IN_DEV = model.model.embed_tokens.weight.device
EXPERTS = [layer.mlp.experts for layer in model.model.layers]
HEAD = model.lm_head
for ex in EXPERTS:  # the reference compute path: fp16 expert weights, fp32 accumulation
    for pn in ("gate_up_proj", "down_proj"):
        getattr(ex, pn).data = getattr(ex, pn).data.to(torch.float16)
    ex.register_forward_pre_hook(lambda mod, a: (a[0].to(mod.gate_up_proj.dtype), a[1], a[2].to(mod.gate_up_proj.dtype)))
    ex.register_forward_hook(lambda mod, a, o: o.to(torch.bfloat16))
torch.cuda.empty_cache()


def in_set(name, mod):  # = quantizers.resident_q_rule (the engine's in-memory set), with the head
    if not isinstance(mod, torch.nn.Linear):
        return False
    if name == "lm_head":
        return True
    w = mod.weight
    return w.shape[0] >= 64 and w.shape[1] % 64 == 0 and not name.endswith("mlp.gate")


RES = [(n, m) for n, m in model.named_modules() if in_set(n, m)]
N_FULL = sum(1 for t in TCFG.layer_types if t == "full_attention")  # 10 of 40 in the release
assert len(RES) == (TCFG.num_hidden_layers - N_FULL) * 3 + N_FULL * 4 + TCFG.num_hidden_layers * 3 + 1, len(RES)  # 251 in the release


def release_key(n):
    for k in (n + ".weight", "model.language_model." + n[len("model."):] + ".weight" if n.startswith("model.") else None):
        if k and k in WMAP:
            return k
    return n + ".weight"  # not under that name in the release index (recorded in the metadata as in_release_index: false)


KEY = {n: release_key(n) for n, _ in RES}
SHORT = {"linear_attn.in_proj_qkv": "qkv", "linear_attn.in_proj_z": "z", "linear_attn.out_proj": "o", "self_attn.q_proj": "q",
         "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.o_proj": "o", "mlp.shared_expert.gate_proj": "sg",
         "mlp.shared_expert.up_proj": "su", "mlp.shared_expert.down_proj": "sd"}


def engine_name(n):
    """the resident container's tensor stem (resident_q4.dmres1 header: <L>.<kind>.q4 / .s / .b, head.q4)"""
    if n == "lm_head":
        return "head"
    L_, rest = re.match(r"model\.layers\.(\d+)\.(.+)$", n).groups()
    return f"{L_}.{SHORT[rest]}"


ENAME = {n: engine_name(n) for n, _ in RES}
assert len(set(ENAME.values())) == len(RES), "engine names not unique"
BK = {n: m.weight.data.to("cpu", copy=True) for n, m in RES}  # released bf16
for n, m in RES:
    m.weight.data = BK[n].to(m.weight.device).float()  # reference: fp32 weights of the released values
    m.register_forward_pre_hook(lambda mod, a: (a[0].to(mod.weight.dtype),) + tuple(a[1:]))
    m.register_forward_hook(lambda mod, a, o: o.float() if mod is HEAD else o.to(torch.bfloat16))
torch.cuda.empty_cache()
log("IN_MEMORY_SET", matrices=len(RES), params=sum(m.weight.numel() for _, m in RES))


@torch.no_grad()
def forward_logp(x):
    hs = model.model(input_ids=x, use_cache=False).last_hidden_state
    for b in range(x.shape[0]):
        yield b, F.log_softmax(HEAD(hs[b, :-1]).float(), dim=-1)


s_ = tok("The capital of France is", return_tensors="pt", add_special_tokens=False).input_ids.to(IN_DEV)
with torch.no_grad():
    top5 = [tok.decode([t]) for t in HEAD(model.model(input_ids=s_, use_cache=False).last_hidden_state[0, -1:]).float()[0].topk(5).indices.tolist()]
log("KNOWN", top5=top5)
assert not KNOWN_CHECK or any("Paris" in t for t in top5), top5

# calibration: per input column, sum of x^2 over the calibration windows
acc = {n: torch.zeros(m.weight.shape[1], dtype=torch.float64, device=m.weight.device) for n, m in RES}


def energy(n_):
    def h(mod, a):
        acc[n_].add_(a[0].reshape(-1, a[0].shape[-1]).double().pow(2).sum(0))
    return h


hooks = [m.register_forward_pre_hook(energy(n)) for n, m in RES]
with torch.no_grad():
    for p, data in CALS.items():
        for i in range(0, len(data), EVAL_B):
            x = data[i:i + EVAL_B].long().to(IN_DEV)
            hh = model.model(input_ids=x, use_cache=False).last_hidden_state
            for b in range(x.shape[0]):
                HEAD(hh[b])
for h in hooks:
    h.remove()
CALIB = {n: v.float() for n, v in acc.items()}
del acc
log("CALIB", tokens=sum(int(v.numel()) for v in CALS.values()))

REF = {}
with torch.no_grad():
    for p, data in EVALS.items():
        idx, val, nll = [], [], []
        for i in range(0, len(data), EVAL_B):
            x = data[i:i + EVAL_B].long().to(IN_DEV)
            for b, lp in forward_logp(x):
                v, ix = lp.topk(TOPK_REF, dim=-1)
                idx.append(ix.int().cpu())
                val.append(v.cpu())
                nll.append((-lp.gather(1, x[b, 1:].to(lp.device)[:, None])[:, 0]).cpu())
        REF[p] = {"idx": torch.stack(idx), "val": torch.stack(val), "nll": torch.stack(nll)}
log("REF", loss={p: round(float(r["nll"].mean()), 5) for p, r in REF.items()})


@torch.no_grad()
def evaluate():
    res = {}
    for p, data in EVALS.items():
        r = REF[p]
        kl_w, t1_w, d_w = [], [], []
        for i in range(0, len(data), EVAL_B):
            x = data[i:i + EVAL_B].long().to(IN_DEV)
            for b, lp in forward_logp(x):
                j = i + b
                ri, rv, rn = r["idx"][j].to(lp.device).long(), r["val"][j].to(lp.device), r["nll"][j].to(lp.device)
                kl_w.append(float((rv.exp() * (rv - lp.gather(1, ri))).sum(-1).mean()))
                t1_w.append(float((lp.argmax(-1) == ri[:, 0]).float().mean()))
                d_w.append(float((-lp.gather(1, x[b, 1:].to(lp.device)[:, None])[:, 0] - rn).mean()))
        nw = len(kl_w)
        res[p] = {"kl": float(np.mean(kl_w)), "kl_se": float(np.std(kl_w, ddof=1) / math.sqrt(nw)) if nw > 1 else None,
                  "top1": float(np.mean(t1_w)), "top1_se": float(np.std(t1_w, ddof=1) / math.sqrt(nw)) if nw > 1 else None,
                  "dnll": float(np.mean(d_w)), "windows": nw}
    return res


def fq_fit_parts(w, bits, a):
    """the fit, returning the stored parts: codes (float, 0..15) [r, c//G, G], fp16-valued scale and bias [r, c//G]"""
    L_ = float((1 << bits) - 1)
    r, c = w.shape
    wg = w.to(torch.float16).float().reshape(r, c // G, G)
    aw = a.float().reshape(1, c // G, G)
    asum = aw.sum(-1)

    def codes(s16, b16):
        return ((wg - b16[..., None]) / torch.where(s16 != 0, s16, torch.ones_like(s16))[..., None]).round().clamp_(0, L_)

    def werr(s16, b16):
        return (aw * (wg - codes(s16, b16) * s16[..., None] - b16[..., None]) ** 2).sum(-1)

    _, s0, b0 = mlx_q_parts(w, bits)
    best_s, best_b = s0.float(), b0.float()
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


def col_weights(n):
    en = CALIB[n].float()
    m = en.mean()
    return (1 - CAL_FLOOR) * en / m.clamp_min(1e-30) + CAL_FLOOR if m > 0 else torch.ones_like(en)


def pack(q):  # q [r, c] integer codes 0..15 -> uint8 [r, c/2], element 2j in the low nibble of byte j
    q = q.to(torch.uint8)
    return q[:, 0::2] | (q[:, 1::2] << 4)


def unpack(pk):
    out_ = torch.empty((pk.shape[0], pk.shape[1] * 2), dtype=torch.uint8, device=pk.device)
    out_[:, 0::2] = pk & 0xF
    out_[:, 1::2] = pk >> 4
    return out_


# ---------------------------------------------------------------- fit, pack, write
t0 = time.time()
tensors, mats, err_num, err_den = {}, [], 0.0, 0.0
with torch.no_grad():
    for n, m in RES:
        dev = m.weight.device
        w = BK[n].to(dev).float()
        a = col_weights(n).to(dev)
        cs, ss, bs = [], [], []
        for r0 in range(0, w.shape[0], ROWS):
            q, s16, b16 = fq_fit_parts(w[r0:r0 + ROWS], 4, a)
            cs.append(q.reshape(q.shape[0], -1))
            ss.append(s16)
            bs.append(b16)
        q, s16, b16 = torch.cat(cs), torch.cat(ss), torch.cat(bs)
        deq = (q.reshape(q.shape[0], -1, G) * s16[..., None] + b16[..., None]).reshape(w.shape)  # = the fitted values
        err_num += float(((deq - w) ** 2).sum())
        err_den += float((w ** 2).sum())
        base = KEY[n][: -len(".weight")]
        tensors[f"{base}.codes"] = pack(q).cpu()
        tensors[f"{base}.scales"] = s16.half().cpu()
        tensors[f"{base}.biases"] = b16.half().cpu()
        tensors[f"{base}.shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
        assert torch.equal(tensors[f"{base}.scales"].float(), s16.cpu()) and torch.equal(tensors[f"{base}.biases"].float(), b16.cpu())
        mats.append({"base": base, "module": n, "shape": list(w.shape), "group": G, "bits": 4, "in_release_index": KEY[n] in WMAP,
                     "engine_name": ENAME[n]})
        m.weight.data = deq.contiguous()
        del w, q, deq
torch.cuda.empty_cache()
fit = {"s": round(time.time() - t0), "weight_rel_rms": round(math.sqrt(err_num / err_den), 6), "matrices": len(mats)}
log("FIT", **fit)
# the metadata strings are kept as in the run that made the published file (so the file's bytes match)
meta = {"format": "aff4_g64 resident (docs/FORMAT.md, section 2.3): per matrix <base>.codes uint8 [rows, cols/2] (two per byte, element 2j "
                  "in the low nibble of byte j), <base>.scales / <base>.biases float16 [rows, cols/64], <base>.shape int64 [rows, cols]; container stems in matrices[].engine_name (<L>.qkv / .z / .o / .q / .k / .v / .sg / .su / .sd, head) -> <stem>.q4 = codes, .s = scales, .b = biases; "
                  "groups of 64 along the input (cols); w = code * scale + bias (scales may be negative)",
        "fit": "farm_precision.py q4c: per group fp16 scale and bias minimising the calibration-weighted squared error "
               "(column weight 0.9 * energy / mean + 0.1, energy = sum of x^2 over 16 training windows per domain of q36_r_main)",
        "repo": REPO, "revision": REVISION, "arm": "all_q4c", "matrices": mats}
tbytes = sum(t.numel() * t.element_size() for t in tensors.values())
dst_dir = OUT_DIR
path = os.path.join(dst_dir, FNAME)
save_file(tensors, path + ".tmp", metadata={"r2_q4c": json.dumps(meta)})
os.replace(path + ".tmp", path)
del tensors
h_ = hashlib.sha256()
with open(path, "rb") as fh:
    for blk in iter(lambda: fh.read(1 << 24), b""):
        h_.update(blk)
written = {"path": path, "bytes": os.path.getsize(path), "tensor_bytes": tbytes, "sha256": h_.hexdigest()}
log("WRITTEN", **written)

out = {"run": RUN, "repo": REPO, "revision": REVISION, "n_win": N_WIN, "cal_win": CAL_WIN, "known_top5": top5, "fit": fit,
       "file": written, "reference_row": REFERENCE_ROW, "gpu": [torch.cuda.get_device_name(i) for i in range(N_GPU)], "job": E("JOB_ID")}


def save():
    os.makedirs(os.path.dirname(OUT_COPY), exist_ok=True)
    json.dump(out, open(OUT_COPY + ".tmp", "w"))
    os.replace(OUT_COPY + ".tmp", OUT_COPY)


save()
out["fit_in_memory"] = evaluate()
log("SCORE_FIT", kl={p: round(v["kl"], 5) for p, v in out["fit_in_memory"].items()}, top1={p: round(v["top1"], 4) for p, v in out["fit_in_memory"].items()})
save()

# ---------------------------------------------------------------- load the file back, check, score
t0 = time.time()
diff = 0
with safe_open(path, framework="pt", device="cpu") as f, torch.no_grad():
    md = json.loads(f.metadata()["r2_q4c"])
    assert [x["module"] for x in md["matrices"]] == [n for n, _ in RES]
    for x, (n, m) in zip(md["matrices"], RES):
        base, dev = x["base"], m.weight.device
        shp = f.get_tensor(f"{base}.shape").tolist()
        q = unpack(f.get_tensor(f"{base}.codes").to(dev)).float()
        s16, b16 = f.get_tensor(f"{base}.scales").to(dev).float(), f.get_tensor(f"{base}.biases").to(dev).float()
        deq = (q.reshape(shp[0], -1, G) * s16[..., None] + b16[..., None]).reshape(shp)
        if not torch.equal(deq, m.weight.data):
            diff += 1
        m.weight.data = deq.contiguous()
out["reload"] = {"s": round(time.time() - t0), "matrices_differing_from_fit": diff}
log("RELOAD", **out["reload"])
assert diff == 0, "the file does not reproduce the fitted weights"
out["file_scored"] = evaluate()
fs, fm = out["file_scored"], out["fit_in_memory"]
out["check"] = {"file_equals_fit_bitwise": diff == 0,
                "file_vs_fit_max_abs": {k: max(abs(fs[p][k] - fm[p][k]) for p in PARTS) for k in ("kl", "top1")},
                "file_vs_reference_row": {p: {"kl": round(fs[p]["kl"], 5), "reference_kl": REFERENCE_ROW["kl"][p], "top1": round(fs[p]["top1"], 4),
                                              "reference_top1": REFERENCE_ROW["top1"][p]} for p in PARTS}}
log("SCORE_FILE", **out["check"])
save()

log("Q4C_EXPORT_DONE", file=out["file"], s=round(time.time() - t00))
