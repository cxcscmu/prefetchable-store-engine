"""Draft heads for Qwen/Qwen3.6-35B-A3B: a small module that proposes the next 3 tokens after the one just chosen, for
dmeng's exact drafting on prose and code (the 35B ships no draft source; text lookup covers file rewrites only). The
weight repository's draft/heads_lr_h2048.safetensors (experimental, `dmeng --draft-light FILE`) is the lr_h2048 variant
of a run of this script.

Inputs at position t (what the engine has after choosing token t+1 from h_t):
  h_t   = model.model(...).last_hidden_state[t], the OUTPUT of the model's final norm (post-norm, what lm_head reads), bf16
  e_1   = embed_tokens[token t+1]  (raw embedding row, bf16)
Head, for draft offset j = 1..3 (z_0 = h_t, e_j = embedding of the previous token: t+1 for j=1, then the head's own draft):
  u_j   = [RMSNorm_z_j(z_{j-1}), RMSNorm_e_j(e_j)]                       (y = x * rsqrt(mean(x^2) + 1e-6) * w, fp32)
  z_j   = z_{j-1} + down_j(silu(up_j(u_j)))                                (up: 4096 -> H, down: H -> 2048, both with bias)
  logits_j = vocab @ (proj @ z_j)      "lr" variants (proj 256 x 2048, vocab 248320 x 256, shared by the offsets,
                                        initialised from the top-R SVD of lm_head (R = 256 unless set per variant): proj = V_r^T, vocab = U_r S_r)
  logits_j = lm_head @ z_j             "full" variants (the model's frozen head; only the MLPs are trained)
  draft_j = argmax logits_j (first index on ties), confidence = max softmax(logits_j)
Targets: the model's greedy token at t+1+j = argmax (fp32 logits from the bf16 lm_head and bf16 h) at position t+j,
computed in this job on real text (teacher forcing: training feeds the TRUE text tokens t+1, t+2, t+3 as e_j).
Loss: sum over j of cross-entropy to that greedy token. Down layers start at zero, so z_j = h_t at step 0.

Evaluation (held-out windows of the router run's data cache, the router trainer's split): the head feeds its own
drafts. A draft is only scored where the teacher-forced pass knows the model's greedy continuation exactly: the chain starts at positions
where text token t+1 == the model's greedy token from h_t (the engine's situation), and draft j+1 is scored only where
drafts 1..j were right AND text token t+1+j equals the model's greedy token there (so the text continuation IS the
model's greedy one). Reported per domain: P(d1 right), P(d2 right | d1 right), P(d3 right | d1, d2 right), expected
kept drafts per pass for draft lengths 1-3 (= sum_k prod_{j<=k} q_j), and the same under confidence thresholds (the
engine offers draft j only while every confidence so far >= tau and stops at the first decline).

SMOKE=1: a few hundred training windows, 8 held-out windows per domain. TINY=1: no model, random states (CPU logic test).
Without a GPU the model runs on the CPU (the repository's tiny test model; KNOWN_CHECK=0 skips the known-sentence check).
Inputs: the release (downloaded, or --model-dir) and the router run's tokenized data cache (--data-dir).
Outputs (--out-dir, default runs/draft/RUN, < 1 GB): results.json, heads_<variant>.safetensors (bf16). Nothing is uploaded.
"""
import json, math, os, signal, sys, time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402

_cli.parse(__doc__, __file__, [
    ("--repo", "REPO", None, "Hugging Face repository of the release (default Qwen/Qwen3.6-35B-A3B at REVISION)"),
    ("--model-dir", "LOCAL_SRC", None, "a local copy of the release instead of downloading REPO"),
    ("--data-dir", "DATA_DIR", None, "the router run's tokenized data cache (<run dir>/data)"),
    ("--run", "RUN", None, "run name (default q36_dh_main, or q36_dh_smoke with SMOKE=1)"),
    ("--out-dir", "OUT_DIR", None, "where results.json and the heads go (default runs/draft/RUN)"),
    ("--hf-cache", "HF_CACHE", None, "where the release is downloaded (default: the Hugging Face cache)"),
    ("--results-copy", "OUT_COPY", None, "also copy results.json to this file"),
])

t00 = time.time()
E = os.environ.get
REPO, REVISION = E("REPO", "Qwen/Qwen3.6-35B-A3B"), E("REVISION", "345d467b117d1fd5eda9b879a5988de9ae5f47a7")
SMOKE = bool(int(E("SMOKE", "0")))
TINY = bool(int(E("TINY", "0")))
RUN = E("RUN", "q36_dh_smoke" if SMOKE else "q36_dh_main")
OUT_DIR = E("OUT_DIR", os.path.join("runs", "draft", RUN))
OUT_COPY = E("OUT_COPY", "")
DATA_DIR = E("DATA_DIR", os.path.join("runs", "q36_r_main", "data"))
PARTS = "wiki web chat code agent".split()
BATCH = int(E("BATCH", "8"))
TRAIN_WINDOWS = int(E("TRAIN_WINDOWS", "240" if SMOKE else "4000"))  # over all parts, equal per part, shuffled
TRAIN_SECONDS = float(E("TRAIN_SECONDS", "1e9"))  # hard stop for the training loop (then eval + export)
EVAL_WINDOWS = int(E("EVAL_WINDOWS", "8" if SMOKE else "64"))  # held-out windows per domain
VARIANTS = E("VARIANTS", "lr:1024 lr:512 lr:2048 full:1024").split()  # kind:hidden[:rank] (lr rank default RANK; name lr_h<H>, or lr_h<H>_r<R> if R != 256)
RANK = int(E("RANK", "256"))
ND = 3
LR = float(E("LR", "1e-3"))
LR_VOCAB = float(E("LR_VOCAB", "3e-4"))  # proj + vocab table
WARMUP = int(E("WARMUP", "20" if SMOKE else "40"))
CHUNK = int(E("CHUNK", "1024"))  # positions per head forward/backward (vocab-sized logits)
LOG_EVERY = int(E("LOG_EVERY", "5" if SMOKE else "25"))
TAUS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SEED = int(E("SEED", "0"))
LAYER_SPLIT = [int(v) for v in E("LAYER_SPLIT", "15 15 10").split()]  # decoder layers per GPU; heads on the last GPU
KNOWN_CHECK = bool(int(E("KNOWN_CHECK", "1")))
torch.backends.cuda.matmul.allow_tf32 = False  # the greedy targets are fp32 matmuls
torch.backends.cudnn.allow_tf32 = False
signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
N_GPU = torch.cuda.device_count()
os.makedirs(OUT_DIR, exist_ok=True)


def log(_tag, **kw):
    print(f"[{time.time() - t00:7.0f}s] {_tag} " + json.dumps(kw), flush=True)


log("START", run=RUN, smoke=SMOKE, tiny=TINY, n_gpu=N_GPU, gpus=[torch.cuda.get_device_name(i) for i in range(N_GPU)],
    node=os.uname().nodename, job=E("JOB_ID"), launch_blocking=E("CUDA_LAUNCH_BLOCKING", "0"), variants=VARIANTS)

# ---------------------------------------------------------------- data (q36_r_main's cache: SEQ 1024 int32 windows)
if TINY:
    V, D, SEQ = 512, 64, 64
    g_ = torch.Generator().manual_seed(0)
    EVALS = {p: torch.randint(0, V, (EVAL_WINDOWS, SEQ), generator=g_, dtype=torch.int32) for p in PARTS}
    TRAIN = torch.randint(0, V, (TRAIN_WINDOWS, SEQ), generator=g_, dtype=torch.int32)
    DATA_META = {"tiny": True}
else:
    EVALS, trains, DATA_META = {}, [], {}
    per = TRAIN_WINDOWS // len(PARTS)
    for p in PARTS:
        blob = torch.load(os.path.join(DATA_DIR, f"{p}.pt"), weights_only=False)
        assert len(blob["eval"]) >= EVAL_WINDOWS and len(blob["train"]) >= per, (p, len(blob["eval"]), len(blob["train"]))
        EVALS[p] = blob["eval"][:EVAL_WINDOWS].clone()
        # the training windows are taken from the END of each part's cache (the calibrated 4-bit export uses the first 16)
        trains.append(blob["train"][len(blob["train"]) - per:].clone())
        DATA_META[p] = {"eval_windows": EVAL_WINDOWS, "train_windows": per, "cache_info": {k: v for k, v in blob["info"].items() if k in ("held_out", "eval", "train", "render")}}
        del blob
    TRAIN = torch.cat(trains)
    TRAIN = TRAIN[torch.randperm(len(TRAIN), generator=torch.Generator().manual_seed(SEED))]
    SEQ = TRAIN.shape[1]
log("DATA", train_windows=len(TRAIN), train_tokens=int(TRAIN.numel()), eval_windows={p: len(v) for p, v in EVALS.items()}, seq=SEQ)

# ---------------------------------------------------------------- model
if TINY:
    HDEV = "cpu"
    g_ = torch.Generator().manual_seed(1)
    EMB = (torch.randn(V, D, generator=g_) * 0.5).to(torch.bfloat16)
    W_HEAD = (torch.randn(V, D, generator=g_) * D**-0.5).to(torch.bfloat16)
    MIX = torch.randn(D, D, generator=g_) * D**-0.5

    @torch.no_grad()
    def hidden(x):  # a toy "model": post-norm state = norm(emb(x_t) + 0.5 emb(x_{t-1}) mixed), bf16
        e = EMB[x.long()].float()
        s = e + 0.5 * F.pad(e, (0, 0, 1, 0))[:, :-1]
        s = s @ MIX
        return (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
else:
    from huggingface_hub import get_token, snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    HF_TOKEN = get_token()  # never printed
    t_dl = time.time()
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
    log("SOURCE", src=SRC, s=round(time.time() - t_dl))
    tok = AutoTokenizer.from_pretrained(SRC)
    TCFG = AutoConfig.from_pretrained(SRC)
    TCFG = getattr(TCFG, "text_config", TCFG)
    NL = TCFG.num_hidden_layers
    DMAP = None  # no GPU: everything on the CPU
    if N_GPU:
        assert sum(LAYER_SPLIT) == NL and len(LAYER_SPLIT) <= N_GPU, (LAYER_SPLIT, NL, N_GPU)
        G = len(LAYER_SPLIT)
        DMAP, L0 = {"model.embed_tokens": 0, "model.rotary_emb": 0}, 0
        for gi, n in enumerate(LAYER_SPLIT):
            for L in range(L0, L0 + n):
                DMAP[f"model.layers.{L}"] = gi
            L0 += n
        DMAP["model.norm"] = G - 1
        DMAP["lm_head"] = G - 1
    t_ld = time.time()
    model, info = Qwen3_5MoeForCausalLM.from_pretrained(SRC, config=TCFG, dtype=torch.bfloat16, device_map=DMAP,
                                                        experts_implementation=E("EXPERTS_IMPL", "grouped_mm" if N_GPU else "eager"), output_loading_info=True)
    assert not {k: v for k, v in info.items() if v and k != "unexpected_keys"}, info
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    IN_DEV = model.model.embed_tokens.weight.device
    HDEV = model.lm_head.weight.device if N_GPU else "cpu"  # "cpu" as a string: the CPU path compares HDEV with "cpu"
    V, D = model.lm_head.weight.shape
    W_HEAD = model.lm_head.weight  # bf16 [V, D]
    EMB = model.model.embed_tokens.weight.to(HDEV)  # bf16 copy beside the heads
    log("LOADED", s=round(time.time() - t_ld), V=V, D=D, layer_split=LAYER_SPLIT, heads_on=str(HDEV),
        mem_gb=[round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(N_GPU)])

    @torch.no_grad()
    def hidden(x):
        return model.model(input_ids=x.long().to(IN_DEV), use_cache=False).last_hidden_state.to(HDEV)

W32 = W_HEAD.float()  # fp32 copy for the greedy targets (2 GB)


@torch.no_grad()
def greedy(h):
    """h [N, D] bf16 -> the model's greedy token per row: argmax of fp32 logits from the bf16 h and bf16 lm_head"""
    return torch.cat([(h[j : j + 2048].float() @ W32.T).argmax(-1) for j in range(0, len(h), 2048)])


if TINY:  # make the toy text mostly the toy model's greedy continuation (20% random tokens), so every path is exercised
    @torch.no_grad()
    def toy_text(n, gen):
        x = torch.randint(0, V, (n, SEQ), generator=gen)
        for t in range(1, SEQ):
            g = greedy(hidden(x[:, :t])[:, -1])
            x[:, t] = torch.where(torch.rand(n, generator=gen) < 0.8, g, x[:, t])
        return x.to(torch.int32)

    g_ = torch.Generator().manual_seed(2)
    TRAIN = toy_text(len(TRAIN), g_)
    EVALS = {p: toy_text(EVAL_WINDOWS, g_) for p in PARTS}
if not TINY:
    s_ = tok("The capital of France is", return_tensors="pt", add_special_tokens=False).input_ids
    top = greedy(hidden(s_)[0, -1:])
    log("KNOWN", greedy=tok.decode(top.tolist()))
    assert not KNOWN_CHECK or "Paris" in tok.decode(top.tolist())


# ---------------------------------------------------------------- heads
class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class Step(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.norm_z, self.norm_e = RMSNorm(D), RMSNorm(D)
        self.up = nn.Linear(2 * D, H)
        self.down = nn.Linear(H, D)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, z, e):
        u = torch.cat([self.norm_z(z), self.norm_e(e)], -1)
        return z + self.down(F.silu(self.up(u))).float()


class DraftHead(nn.Module):
    def __init__(self, kind, H, init=None):
        super().__init__()
        self.kind, self.H = kind, H
        self.mlp = nn.ModuleList([Step(H) for _ in range(ND)])
        if kind == "lr":
            R = init[0].shape[0]
            self.proj = nn.Linear(D, R, bias=False)
            self.vocab = nn.Parameter(torch.zeros(V, R))
            with torch.no_grad():
                self.proj.weight.copy_(init[0])
                self.vocab.copy_(init[1])

    def logits(self, z):
        if self.kind == "lr":
            return self.proj(z) @ self.vocab.T
        return F.linear(z.to(torch.bfloat16), W_HEAD)


@torch.no_grad()
def svd_basis():
    """SVD of lm_head W [V, D] = U S V^T via the Gram matrix: right singular vectors [D, D] by descending value, energies"""
    ev, evec = torch.linalg.eigh(W32.T.double() @ W32.double())
    o = ev.argsort(descending=True)
    ev = ev[o].clamp_min(0)
    return evec[:, o].float(), (ev.cumsum(0) / ev.sum()).float()


def svd_init(R):
    """top-R: proj = V_r^T [R, D], vocab = W V_r = U_r S_r [V, R], energy share"""
    Vr = BASIS[0][:, :R].contiguous()
    return Vr.T.contiguous(), (W32 @ Vr).contiguous(), BASIS[1][R - 1].item()


VARS = {}
SVD, BASIS = {}, None
for v in VARIANTS:
    kind, H, *R_ = v.split(":")
    H, R = int(H), int(R_[0]) if R_ else RANK
    if kind == "lr" and BASIS is None:
        BASIS = svd_basis()
    if kind == "lr" and R not in SVD:
        SVD[R] = svd_init(R)
        log("SVD", rank=R, energy=round(SVD[R][2], 4))
    torch.manual_seed(SEED * 1000 + H + (7 if kind == "full" else 0))
    name = f"{kind}_h{H}" + (f"_r{R}" if kind == "lr" and R != 256 else "")
    VARS[name] = DraftHead(kind, H, SVD[R][:2] if kind == "lr" else None).to(HDEV)


def n_params(h):
    return sum(p.numel() for p in h.parameters())


INFO = {}
for n, h in VARS.items():
    mlp = sum(p.numel() for p in h.mlp.parameters())
    INFO[n] = {"params": n_params(h), "mlp_params": mlp, "mb_8bit": round(n_params(h) / 1e6, 1),
               "uses_model_head": h.kind == "full", "model_head_mb_8bit": round(V * D / 1e6, 1) if h.kind == "full" else 0}
log("HEADS", info=INFO)

OPT = {}
for n, h in VARS.items():
    vocab_p = [p for k, p in h.named_parameters() if k.startswith(("proj", "vocab"))]
    rest = [p for k, p in h.named_parameters() if not k.startswith(("proj", "vocab"))]
    groups = [{"params": rest, "lr": LR}] + ([{"params": vocab_p, "lr": LR_VOCAB}] if vocab_p else [])
    OPT[n] = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0, **({"fused": True} if HDEV != "cpu" else {}))
    for gr in OPT[n].param_groups:
        gr["base_lr"] = gr["lr"]
STEPS = len(TRAIN) // BATCH


def lr_mult(step):
    if step < WARMUP:
        return (step + 1) / WARMUP
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - WARMUP) / max(1, STEPS - WARMUP))))


def batch_inputs(x):
    """x [B, T] int -> z0 [N, D] bf16, prev tokens [3][N], greedy targets [3][N], agree [3][N], all positions t = 0..T-4"""
    B, T = x.shape
    h = hidden(x)
    g = greedy(h.reshape(-1, D)).view(B, T)
    x = x.long().to(HDEV)
    Tn = T - ND
    z0 = h[:, :Tn].reshape(-1, D)
    prev = [x[:, 1 + j : 1 + j + Tn].reshape(-1) for j in range(ND)]  # text tokens t+1, t+2, t+3
    tgt = [g[:, 1 + j : 1 + j + Tn].reshape(-1) for j in range(ND)]   # model greedy at positions t+1.. (tokens t+2..)
    agree = [(x[:, 1 + j : 1 + j + Tn] == g[:, j : j + Tn]).reshape(-1) for j in range(ND)]  # text t+1+j == greedy from position t+j
    return z0, prev, tgt, agree


CURVE = []
amp = torch.autocast("cuda", dtype=torch.bfloat16) if HDEV != "cpu" else torch.autocast("cpu", dtype=torch.bfloat16)
t_tr, tok_seen, step = time.time(), 0, 0
acc_run = {n: [[0, 0] for _ in range(ND)] for n in VARS}
loss_run = {n: 0.0 for n in VARS}
t_fwd = t_head = 0.0
for step in range(STEPS):
    if time.time() - t_tr > TRAIN_SECONDS:
        log("TRAIN_TIME_STOP", step=step, s=round(time.time() - t_tr))
        break
    t1 = time.time()
    z0, prev, tgt, _ = batch_inputs(TRAIN[step * BATCH : (step + 1) * BATCH])
    if HDEV != "cpu":
        torch.cuda.synchronize(HDEV)
    t2 = time.time()
    N = len(z0)
    for n, h in VARS.items():
        for gr in OPT[n].param_groups:
            gr["lr"] = gr["base_lr"] * lr_mult(step)
        tot = 0.0
        for c in range(0, N, CHUNK):
            sl = slice(c, c + CHUNK)
            z = z0[sl].float()
            loss = 0.0
            with amp:
                for j in range(ND):
                    z = h.mlp[j](z, EMB[prev[j][sl]])
                    lg = h.logits(z).float()
                    loss = loss + F.cross_entropy(lg, tgt[j][sl], reduction="sum")
                    with torch.no_grad():
                        acc_run[n][j][0] += int((lg.argmax(-1) == tgt[j][sl]).sum())
                        acc_run[n][j][1] += lg.shape[0]
            (loss / (N * ND)).backward()
            tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0)
        OPT[n].step()
        OPT[n].zero_grad(set_to_none=True)
        loss_run[n] += tot / (N * ND)
    if HDEV != "cpu":
        torch.cuda.synchronize(HDEV)
    t3 = time.time()
    t_fwd += t2 - t1
    t_head += t3 - t2
    tok_seen += N
    if (step + 1) % LOG_EVERY == 0 or step == STEPS - 1:
        rec = {"step": step + 1, "tokens": tok_seen, "lr_mult": round(lr_mult(step), 3), "s": round(time.time() - t_tr),
               "fwd_s_per_step": round(t_fwd / (step + 1), 2), "head_s_per_step": round(t_head / (step + 1), 2),
               "loss": {n: round(loss_run[n] / LOG_EVERY, 4) for n in VARS},
               "tf_acc": {n: [round(a / max(1, b), 4) for a, b in acc_run[n]] for n in VARS}}
        CURVE.append(rec)
        log("TRAIN", **rec)
        acc_run = {n: [[0, 0] for _ in range(ND)] for n in VARS}
        loss_run = {n: 0.0 for n in VARS}
TRAIN_STEPS = step + 1 if step == STEPS - 1 else step
for o in OPT.values():
    o.state.clear()
log("TRAINED", steps=TRAIN_STEPS, tokens=tok_seen, s=round(time.time() - t_tr))


# ---------------------------------------------------------------- evaluation (own drafts)
@torch.no_grad()
def evaluate():
    recs = {n: {p: {"conf": [], "right": [], "agree": []} for p in PARTS} for n in VARS}
    svd_agree = {R: {p: [0, 0] for p in PARTS} for R in SVD}
    for p in PARTS:
        X = EVALS[p]
        for i in range(0, len(X), BATCH):
            z0, prev, tgt, agree = batch_inputs(X[i : i + BATCH])
            g0 = greedy(z0) if SVD else None
            for R, (pj, vt, _) in SVD.items():  # how often the rank-R SVD head (the init) reproduces the model's own greedy token from h_t
                lr0 = torch.cat([((z0[j : j + 2048].float() @ pj.T) @ vt.T).argmax(-1) for j in range(0, len(z0), 2048)])
                svd_agree[R][p][0] += int((lr0 == g0).sum())
                svd_agree[R][p][1] += len(g0)
            for n, h in VARS.items():
                cs, rs = [[] for _ in range(ND)], [[] for _ in range(ND)]
                for c in range(0, len(z0), CHUNK):
                    sl = slice(c, c + CHUNK)
                    z, e_tok = z0[sl].float(), prev[0][sl]
                    with amp:
                        for j in range(ND):
                            z = h.mlp[j](z, EMB[e_tok])
                            pr = torch.softmax(h.logits(z).float(), -1)
                            conf, d = pr.max(-1)
                            cs[j].append(conf.cpu())
                            rs[j].append((d == tgt[j][sl]).cpu())
                            e_tok = d  # the head's own draft feeds the next offset
                rec = recs[n][p]
                rec["conf"].append(torch.stack([torch.cat(c_) for c_ in cs]))
                rec["right"].append(torch.stack([torch.cat(r_) for r_ in rs]))
                rec["agree"].append(torch.stack([a.cpu() for a in agree]))
    out = {}
    for n in VARS:
        out[n] = {}
        for p in PARTS:
            conf = torch.cat(recs[n][p]["conf"], 1)
            right = torch.cat(recs[n][p]["right"], 1)
            agree = torch.cat(recs[n][p]["agree"], 1)
            res = {"positions": conf.shape[1], "text_follows_greedy": round(agree[0].float().mean().item(), 4),
                   "d1_right_all_positions": round(right[0].float().mean().item(), 4), "tau": {}}
            for tau in TAUS:
                S = agree[0].clone()
                qs, os_, ns = [], [], []
                for j in range(ND):
                    off = S & (conf[j] >= tau)
                    keep = off & right[j]
                    n_ = int(S.sum())
                    ns.append(n_)
                    os_.append(int(off.sum()) / max(1, n_))
                    qs.append(int(keep.sum()) / max(1, n_))
                    if j + 1 < ND:
                        S = keep & agree[j + 1]
                kept = [sum(math.prod(qs[: k + 1]) for k in range(L)) for L in range(1, ND + 1)]
                offered = [sum(math.prod(qs[:k]) * os_[k] for k in range(L)) for L in range(1, ND + 1)]
                res["tau"][str(tau)] = {"n": ns, "offered": [round(v, 4) for v in os_], "kept": [round(v, 4) for v in qs],
                                        "exp_kept_L123": [round(v, 4) for v in kept], "exp_offered_L123": [round(v, 4) for v in offered]}
            out[n][p] = res
    return out, {R: {p: round(a / max(1, b), 4) for p, (a, b) in d.items()} for R, d in svd_agree.items()}


t_ev = time.time()
EVAL, SVD_AGREE = evaluate()
log("EVAL_DONE", s=round(time.time() - t_ev), svd_rank_top1_agree=SVD_AGREE)
for n in VARS:
    for p in PARTS:
        r = EVAL[n][p]["tau"]["0.0"]
        log("ACCEPT", variant=n, domain=p, p1=r["kept"][0], p2_given_1=r["kept"][1], p3_given_12=r["kept"][2], exp_kept_L123=r["exp_kept_L123"])

# ---------------------------------------------------------------- export (bf16, plain names)
from safetensors.torch import save_file  # noqa: E402


def export(n, h):
    sd = {}
    for j in range(ND):
        m = h.mlp[j]
        sd[f"mlp.{j + 1}.norm_z.weight"] = m.norm_z.weight
        sd[f"mlp.{j + 1}.norm_e.weight"] = m.norm_e.weight
        sd[f"mlp.{j + 1}.up.weight"] = m.up.weight
        sd[f"mlp.{j + 1}.up.bias"] = m.up.bias
        sd[f"mlp.{j + 1}.down.weight"] = m.down.weight
        sd[f"mlp.{j + 1}.down.bias"] = m.down.bias
    if h.kind == "lr":
        sd["proj.weight"] = h.proj.weight
        sd["vocab.weight"] = h.vocab
    sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in sd.items()}
    path = os.path.join(OUT_DIR, f"heads_{n}.safetensors")
    save_file(sd, path, metadata={"variant": n, "run": RUN})
    return {"path": path, "bytes": os.path.getsize(path), "shapes": {k: list(v.shape) for k, v in sd.items()}}


def score(n):  # mean over the five domains of expected kept drafts at L=3, tau 0
    return sum(EVAL[n][p]["tau"]["0.0"]["exp_kept_L123"][2] for p in PARTS) / len(PARTS)


FILES = {n: export(n, h) for n, h in VARS.items()} if not TINY else {}
BEST = max([n for n in VARS if VARS[n].kind == "lr"] or list(VARS), key=score)
for n in VARS:
    INFO[n]["score_mean_exp_kept_L3"] = round(score(n), 4)
RESULTS = {
    "run": RUN, "repo": REPO, "revision": REVISION, "job": E("JOB_ID"), "node": os.uname().nodename, "smoke": SMOKE,
    "data": {"cache": DATA_DIR, "parts": DATA_META, "train_windows": len(TRAIN), "seq": SEQ, "train_tokens_seen": tok_seen,
             "train_steps": TRAIN_STEPS, "batch": BATCH},
    "train": {"lr": LR, "lr_vocab": LR_VOCAB, "warmup": WARMUP, "schedule": "linear warmup, cosine to 0.1", "optimizer": "AdamW(0.9,0.95), wd 0, clip 1",
              "loss": "sum_j CE(logits_j, model greedy token t+1+j), teacher-forced text tokens as e_j", "seconds": round(time.time() - t_tr)},
    "convention": {
        "h_t": "post-norm final hidden state (output of model.norm = the input of lm_head), position t, bf16",
        "e_1": "embed_tokens row of token t+1 (the token chosen from h_t); e_j (j>1) = embedding of the head's own draft j-1",
        "step_j": "u = cat(RMSNorm_z(z), RMSNorm_e(e)); z_j = z_{j-1} + down(silu(up(u))); RMSNorm y = x*rsqrt(mean(x^2)+1e-6)*w in fp32",
        "logits_lr": "vocab.weight @ (proj.weight @ z_j)  (vocab [V, R], proj [R, D], shared by all offsets)",
        "logits_full": "lm_head.weight @ z_j (the model's own head, frozen)",
        "draft": "argmax (first index on ties); confidence = max softmax",
        "target": "model greedy = argmax of fp32 logits from bf16 h and bf16 lm_head (the bf16 release, not the engine's q4 head)",
        "names": "mlp.{1,2,3}.{norm_z,norm_e}.weight, mlp.{j}.up.{weight,bias} [H, 2D], mlp.{j}.down.{weight,bias} [D, H], proj.weight, vocab.weight",
    },
    "eval_protocol": "held-out windows; chain starts where text token t+1 == model greedy from h_t; draft j+1 scored where drafts 1..j right and text token t+1+j == model greedy (so the text is the model's greedy continuation); own drafts fed back; tau: offer draft j only while every confidence so far >= tau",
    "svd": {str(R): {"energy": round(SVD[R][2], 4), "rank_top1_agree_with_model_greedy": SVD_AGREE[R]} for R in SVD},
    "heads": INFO, "eval": EVAL, "curve": CURVE, "files": FILES, "best": BEST,
    "timing": {"total_s": round(time.time() - t00), "eval_s": round(time.time() - t_ev)},
}
json.dump(RESULTS, open(os.path.join(OUT_DIR, "results.json"), "w"), indent=1)
if OUT_COPY and not TINY:
    os.makedirs(os.path.dirname(os.path.abspath(OUT_COPY)), exist_ok=True)
    json.dump(RESULTS, open(OUT_COPY, "w"), indent=1)
log("DONE", best=BEST, out=OUT_DIR, total_s=round(time.time() - t00))
