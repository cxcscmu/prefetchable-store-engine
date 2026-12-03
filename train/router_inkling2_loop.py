"""Early routers for thinkingmachines/Inkling-2-Mini (model_type inkling2_loop), the recipe of router_qwen3_5_moe.py.
All released weights stay frozen; the released router still makes the real choice at run time.

The published routers come from three runs of this script (commands in train/README.md):
  linear_k2                     the default configuration (variant lin_k2, 120M tokens)
  mlp_k1_h512 .. mlp_k16_h512   FULL_LAGS="1 2 4 8 16" and no other variants, on the first run's data, 8 x 1024 tokens per
                                step split over model replicas (INK_DP_WORLD; the same maths as one process)
  xtok_s47_h512, xtok_s41_h512  XTOK_SOURCES="23 35 41 47" and no in-token variants, 24M tokens

The model (PyTorch: transformers pull request 51050 "Add Inkling2 Mini", head 6173a2f679ff4ed393afc499aefc569da7e68bc1,
models/inkling2_loop/modeling_inkling2_loop.py, Inkling2LoopForCausalLM on the TEXT config): 24 decoder layers, layers
6-17 run three times per token, so a forward makes 48 layer applications in this order: layers 0-5, pass 0 over 6-17,
pass 1 over 6-17, pass 2 over 6-17, layers 18-23. Every application calls its layer's Inkling2LoopSparseMoeBlock once
(input: post_attention_layernorm(...).to(bf16)); Inkling2LoopTopKRouter: logits = x.float() @ W.T (fp32), scores =
sigmoid(logits), top-8 of scores + e_score_correction_bias, weights = the unbiased scores of the 8 renormalised x 8.
No shared expert. The release stores experts in NVFP4 (layers 0-19) / MXFP8 (20-23); the PR dequantises them to bf16 at
load (Inkling2LoopDequantizeExperts), after its loader has cast every source tensor, including the float32 per-expert
amax, to bf16. EXACT_AMAX=1 (default) re-dequantises the experts from the file with the float32 amax (one rounding to
bf16), measures what the PR's rounding changed, and checks a few experts against an independent numpy decoder.

APPLICATION indexing (a = 0..NA-1 in execution order; NA = 48). "k steps early" = k applications earlier in that order,
so a router for pass 1 of layer 6 (a = 18) at k = 1 reads the MoE input of pass 0 of layer 17 (a = 17). The previous
token's state is the MoE input at the SAME application a. Router inputs ("full"): [embedding, previous token's MoE input
at a, this token's MoE input at a-k] (a < k: the first two). "nolast": [embedding, this token's MoE input at a-k].
Variants (one pass; the routers share nothing):
  full_k<k>_h<H>   one router per application (48), RMSNorm(emb) + linear skip + GELU MLP (q36's LagRouter)
  lin_k<k>         full inputs, the linear path only
  shared_k<k>_h<H> one router per PHYSICAL layer for the looped layers (its 3 applications), a one-hot of the pass
                   appended to the input; outer applications keep their own; gradients of the 3 passes are summed and
                   the router steps once per batch (after pass 2)
  pp_k<k>_h<H>     full + for pass p > 0 of a looped layer, the released router's picks at the same layer in pass p-1
                   of the same token (12 applications earlier, so known in time for k <= 12): a 128-vector, K x the
                   renormalised released weights at the picked experts, zero elsewhere
  nolast_k<k>_h<H> without the previous token's state
  transplant_k<k>  no parameters: application a's released router (fp32) on this token's MoE input at a-k, ranked by
                   sigmoid + gate bias like the release (a < k: the previous token's MoE input at a)
  prevtok          no parameters: the released router on the previous token's MoE input at a
Target and loss (sigmoid router): the released top-8 set S and its renormalised weights w (sum 1). Target distribution
pi = 0.5 * uniform over S + 0.5 * w; loss = KL(pi || softmax(router logits)) per application, batchmean / NA. The optimum
of the uniform half is softmax_e = P(e in S | inputs) / 8 (ranking by it maximises expected recall@m BY COUNT at every m),
of the weight half E[w_e | inputs] (expected recall BY WEIGHT); the mix optimises their average. Names: top-m of the
router logits. Metrics: recall@8/12/16 by count (share of S in the top-m) and by released weight (w mass in the top-m),
for all applications, outer (12) and looped (36) ones, and per pass.

Closed loop (released router chooses among the experts in memory; per application, the released unconstrained top-8 =
the "picks"): one slot cache per PHYSICAL layer (a looped layer's three passes share its experts and its cache), C_loop
slots for each of the 12 looped layers, C_out for each of the 12 outer ones, pure LRU over naming (an expert named at an
event is fetched or refreshed; the least recently named is evicted when over budget; the cap decides, as the engine).
Events of a looped layer: (token t, pass p) in order t*3+p; outer: one per token. At each event the early router names m
experts; misses are substituted: the released router takes the top-8 of sigmoid+bias among the experts in memory, weights
renormalised over those 8. Exact sequential semantics in a sequence-parallel forward (pass 0 runs for all tokens before
pass 1, but the cache at (t, pass 0) depends on names at (t-1, passes 1-2)): Jacobi iteration on the names. Iteration 0:
open-loop forward (names only); iteration i: substitute with the memory implied by iteration i-1's names, record new names.
The causal system has one solution, so a fixed point is exact; CL_ITERS (2) iterations, the share of name sets that still
changed in the last one is reported. Per domain: loss gap vs released bf16, share of picks and of released weight in
memory (looped / outer / all), new reads per token, MB per token at the release record sizes (4,489,216 B NVFP4,
8,224,768 B MXFP8, the store's record sizes), experts held and GB held.

Data: q36's five parts and held-out rules (wiki, web, chat, code, agent), tokenized with THIS model's tokenizer; chat and
agent rendered with THIS model's chat template (Inkling: <|message_model|>NAME<|content_invoke_tool_json|>{"name":..,
"args":{..}}, tool results as <|message_tool|>NAME<|content_text|>..; arguments must be parsed objects; tool messages get
the name of the call they answer; reasoning_effort "none" unless an assistant turn carries reasoning_content).
Exports: RUN_DIR/export/ink_router_<variant>.npz, keys "{r}.emb_norm.weight", "{r}.lin.*", "{r}.mlp.*" for router id r
(per-application routers: r = a; shared looped routers: r = the pass-0 application of the layer), plus __lag__, __feats__,
__hidden__, __variant__, __n_apps__, __app_layer__, __app_pass__ (-1 outer), __router_of_app__, __shared__,
__pass_onehot__, __pp__, __loop__ [start, end, passes], __input_layout__.

SMOKE=1: the whole path at small scale (200 steps, small evaluations). TINY=1: a tiny Inkling release (--model-dir) on the
CPU, tokenizer from TOK_SRC (--tokenizer). DATA_ONLY=1: build (and cache) the data, then exit.
Needs the PyTorch model of transformers pull request 51050 at 6173a2f679ff4ed393afc499aefc569da7e68bc1 (train/README.md).
"""
import ast, atexit, json, math, os, random, re, shutil, signal, sys, time, zlib

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402

_cli.parse(__doc__, __file__, [
    ("--repo", "REPO", None, "Hugging Face repository of the release (default thinkingmachines/Inkling-2-Mini at REVISION)"),
    ("--model-dir", "LOCAL_SRC", None, "a local copy of the release (config, tokenizer, safetensors) instead of downloading REPO"),
    ("--tokenizer", "TOK_SRC", None, "a folder with the tokenizer, if not the release folder"),
    ("--run", "RUN", None, "run name (default ink_r_main, or ink_r_smoke with SMOKE=1)"),
    ("--run-dir", "RUN_DIR", None, "where the data cache, checkpoints, exports and results.json go (default runs/RUN)"),
    ("--data-dir", "DATA_DIR", None, "another run's tokenized data cache, read only (its data configuration must match)"),
    ("--work-dir", "LOCAL", None, "scratch space for downloads and dataset streams (default: a new folder in the temp dir, deleted at exit)"),
    ("--hf-cache", "HF_CACHE", None, "where the release is downloaded (default WORK_DIR/hf)"),
    ("--results-copy", "OUT_COPY", None, "also copy results.json to this file after every save"),
])

t00 = time.time()
E = os.environ.get
REPO = E("REPO", "thinkingmachines/Inkling-2-Mini")
REVISION = E("REVISION", "ed40e7da625f594fc9c4990f5f66be24873c22d7")  # the revision the weight repository converts
SMOKE = bool(int(E("SMOKE", "0")))
TINY = bool(int(E("TINY", "0")))
DATA_ONLY = bool(int(E("DATA_ONLY", "0")))
DATA_SYNTH = bool(int(E("DATA_SYNTH", "1" if TINY else "0")))
RUN = E("RUN", "ink_r_smoke" if SMOKE else "ink_r_main")
RUN_DIR = E("RUN_DIR", os.path.join("runs", RUN))
OUT_COPY = E("OUT_COPY", "")  # optional: a copy of results.json
SEQ = int(E("SEQ", "64" if TINY else "1024"))
BATCH = int(E("BATCH", "4" if TINY else "8"))
EVAL_BATCH = int(E("EVAL_BATCH", "4" if TINY else "16"))
PARTS = E("PARTS", "wiki web chat code agent").split()
TRAIN_TOKENS = int(float(E("TRAIN_TOKENS", str(200 * BATCH * SEQ) if (SMOKE or TINY) else "120e6")))
N_HELD = int(E("N_HELD", "8" if (SMOKE or TINY) else "64"))
RECALL_WINDOWS = int(E("RECALL_WINDOWS", "8" if (SMOKE or TINY) else "16"))
GRID_WINDOWS = int(E("GRID_WINDOWS", "8" if (SMOKE or TINY) else "32"))
HOLD_MOD = int(E("HOLD_MOD", "10" if SMOKE else "20"))
AGENT_CAP = int(E("AGENT_CAP", "8192"))
AGENT_MIX = {k: float(v) for k, v in (s.split(":") for s in E("AGENT_MIX", "hermes:0.4 openhands:0.3 swesmith:0.3").split())}
CODE_SHARDS = [int(s) for s in E("CODE_SHARDS", "73 77 81 91 93 50 57 0 9 87 86 34 18 20 38 28 65 85 89").split()]
CODE_MAX_CHARS = int(E("CODE_MAX_CHARS", "32000"))
# variants
FULL_LAGS = [int(k) for k in E("FULL_LAGS", "1 2 4 8").split()]
HID = int(E("HID", "512"))
LIN = [int(k) for k in E("LIN", "2 4").split()]
SHARED = [int(k) for k in E("SHARED", "4").split()]
PP = [int(k) for k in E("PP", "4").split()]
NOLAST = [int(k) for k in E("NOLAST", "4").split()]
TRANSPLANT = [int(k) for k in E("TRANSPLANT", "1 2 3 4").split()]
PREVTOK = bool(int(E("PREVTOK", "1")))
DATA_DIR = E("DATA_DIR", "")
LR = float(E("LR", "1e-3"))
WARMUP = int(E("WARMUP", "200"))
REWARM = int(E("REWARM", "100"))
TF32 = bool(int(E("TF32", "1")))
SEED = int(E("SEED", "0"))
LOG_EVERY = int(E("LOG_EVERY", "10" if (SMOKE or TINY) else "50"))
EVAL_EVERY = int(E("EVAL_EVERY", "100" if (SMOKE or TINY) else "500"))
CKPT_EVERY = int(E("CKPT_EVERY", "100" if (SMOKE or TINY) else "1000"))
CKPT_OPT = bool(int(E("CKPT_OPT", "0")))
STOP_AFTER_STEP = int(E("STOP_AFTER_STEP", "0"))
PLATEAU_TOL = float(E("PLATEAU_TOL", "0"))
PLATEAU_EVALS = int(E("PLATEAU_EVALS", "4"))
MIN_TOKENS = int(float(E("MIN_TOKENS", "100e6")))
K_LIST = tuple(int(v) for v in E("KLIST", "8 12 16").split())  # recall at the top-m named
REC_NVFP4 = int(E("REC_NVFP4", "4489216"))  # record bytes of the store, checked against the dims below
REC_MXFP8 = int(E("REC_MXFP8", "8224768"))
BASE_CELL = E("BASE_CELL", "6:10:8" if TINY else "12:64:16")  # m:C_loop:C_out
GRID_M = [int(v) for v in E("GRID_M", "8 12 16").split()]
GRID_CLOOP = [int(v) for v in E("GRID_CLOOP", "48 64 96").split()]
GRID_COUT = [int(v) for v in E("GRID_COUT", "8 16 32").split()]
GRIDX = E("GRIDX", "")
GRID_VARS = E("GRID_VARS", "auto")
GRID_N_AUTO = int(E("GRID_N_AUTO", "2"))
GRID_LAG = int(E("GRID_LAG", "4"))
BASE_VARS = E("BASE_VARS", "all")
EXPORT_VARS = E("EXPORT_VARS", "all")
CL_ITERS = int(E("CL_ITERS", "2"))
RESERVE_GB = float(E("RESERVE_GB", "6"))
KNOWN_CHECK = bool(int(E("KNOWN_CHECK", "0" if TINY else "1")))
EXACT_AMAX = bool(int(E("EXACT_AMAX", "1")))
PROBE_ONLY = bool(int(E("PROBE_ONLY", "0")))
# model replicas (defaults = one process; train/README.md has the launch loop): INK_DP_WORLD processes, each with a full
# model copy on its own GPU(s) (CUDA_VISIBLE_DEVICES set by the launcher), each runs BATCH / INK_DP_WORLD of every step's
# sequences; every router's gradient is averaged over the replicas (NCCL all-reduce, launched right after its backward)
# and all routers then take one step, so tokens per step, LR schedule and data order are those of one process.
# Rank 0 alone evaluates, checkpoints, exports and runs the closed-loop cells; the other ranks exit after training.
DP = int(E("INK_DP_WORLD", "1"))
DP_RANK = int(E("INK_DP_RANK", "0"))
MAIN = DP_RANK == 0
assert DP == 1 or DATA_DIR, "replicas read a prebuilt DATA_DIR (no concurrent data builds)"
DL_ONLY = bool(int(E("DL_ONLY", "0")))  # download the release to HF_CACHE and exit (the launcher's step before the replicas)
RECALL_BATCH = int(E("RECALL_BATCH", "0")) or None  # batch of the held-out recall during training (default BATCH)
PROFILE = bool(int(E("PROFILE", "0")))  # rank 0, before training: timing of model-only vs training forwards + top CUDA ops
# micro-batches per step in ONE process (INK_ACCUM, default 1 = unchanged): the step's BATCH sequences run as INK_ACCUM
# forwards of BATCH / INK_ACCUM, router gradients accumulate, are divided by INK_ACCUM (= the full-batch mean, equal shares)
# and every router steps once; for a single 80 GB replica, whose 8-sequence forward does not leave room for 5 variants
ACCUM = int(E("INK_ACCUM", "1"))
assert ACCUM == 1 or (DP == 1 and BATCH % ACCUM == 0), (ACCUM, DP, BATCH)
# cross-token routers (XTOK_SOURCES, default empty = off): for target application a in XTOK_TARGETS, router xtok_s<A> reads
# token t's MoE inputs at source application A and at a ([h_t@A, h_t@a], raw, as the "full" state blocks) and names token
# t+1's released routing at a (same loss); it never sees token t+1's embedding. It trains in application A's hook (both
# states exist then). References in the same frame and rows: xemb (token t+1's embedding normalised as in "full" + h_t@a: the
# token-start router) and xprev (no parameters: the released router of a on h_t@a). Rows t = 0..T-2 of each window.
XTOK_SOURCES = [int(v) for v in E("XTOK_SOURCES", "").split()]
XTOK_TARGETS = [int(v) for v in E("XTOK_TARGETS", " ".join(str(i) for i in range(12))).split()] if XTOK_SOURCES else []
XTOK = bool(XTOK_SOURCES)
assert not XTOK or (DP == 1 and ACCUM == 1), "xtok routers step in the hook: one process, no micro-batches"
LOAD_NPZ_DIR = E("LOAD_NPZ_DIR", "")  # trained variants' weights from <dir>/ink_router_<variant>.npz instead of training
# ---- experimental variants (off by default; not used for the published routers)
# LINC = lags of linear routers trained with the cache-aware objective (c: the target restricted to released picks a
# simulated cache of OBJ_CACHE_GB would not hold)
LINC = [int(k) for k in E("LINC", "").split()]
# loop-aligned routers, off by default: LOOP_VARS "loop12" = targets read the same layer's MoE input
# 12 applications earlier (the previous pass) + that pass's released gate logits (passes 1-2; elsewhere a plain lag-12 router);
# "loopk2" = the k2 router + for passes 1-2 the previous pass's MoE input and logits at the same layer, for pass 0 the
# previous token's pass-2 logits at the same layer (pass-0 targets are trained / scored at that layer's pass 2, when those
# logits exist). LOOPSTATS=1: how the three passes and adjacent tokens share experts (released routing), before training.
LOOP_VARS = E("LOOP_VARS", "").split()
LOOP_H = int(E("LOOP_H", "512"))
LOOPSTATS = bool(int(E("LOOPSTATS", "0")))
STEPS_CAP = int(E("STEPS_CAP", "0"))  # > 0: train only the first STEPS_CAP steps of the data, LR schedule over those steps
OBJ_CACHE_GB = float(E("OBJ_CACHE_GB", "6"))
# R2VARS "feats:lag:hidden" (feats full | full2 = + this token's MoE input at a-lag-1 | fullp = + the previous token's released
#   picks at the same application a, K x renormalised weights [NE] | full2p; hidden H or HxD = D hidden layers of H)
#   -> <feats>_k<lag>_h<hidden>; TWVARS "full:lag:hidden" / "lin:lag" -> <variant>_tw (tool-call positions weighted TOOL_UPW,
#   + TOOL_EXTRA extra agent windows) need a tool-call mask module that is not part of this repository (the trainer stops).
#   EXPORT_DIR: where exports go (default RUN_DIR/export)
R2VARS = E("R2VARS", "").split()
TWVARS = E("TWVARS", "").split()
TOOL_UPW = float(E("TOOL_UPW", "4"))
TOOL_EXTRA = int(E("TOOL_EXTRA", "0"))
TOOL_LONG = int(E("TOOL_LONG", "64"))
HF_WINDOWS = int(E("HF_WINDOWS", "0"))  # > 0: heldout_final on this many windows per domain
EXPORT_DIR = E("EXPORT_DIR", "")
N_GPU = torch.cuda.device_count()
if TF32:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
os.makedirs(RUN_DIR, exist_ok=True)


def log(_tag, **kw):
    print(_tag + " " + json.dumps(kw), flush=True)


def pick_local(need_gb):
    """a new scratch folder with need_gb free in TMPDIR or the system temp folder (--work-dir names one instead)"""
    import tempfile

    for c in (os.environ.get("TMPDIR"), tempfile.gettempdir()):
        if not c or not os.path.isdir(c):
            continue
        try:
            if shutil.disk_usage(c).free / 2**30 >= need_gb:
                return tempfile.mkdtemp(prefix="ink_router_", dir=c)
        except Exception as e:  # noqa: BLE001
            print(f"scratch candidate {c}: {e!r}", flush=True)
    raise SystemExit(f"no temp folder with {need_gb} GB free: pass --work-dir")


LOCAL = E("LOCAL") or pick_local(int(E("NEED_GB", "4" if (TINY or DATA_ONLY) else "45")))
os.makedirs(LOCAL, exist_ok=True)
if not E("LOCAL"):
    atexit.register(lambda: shutil.rmtree(LOCAL, ignore_errors=True))

from huggingface_hub import get_token, snapshot_download  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402

HF_TOKEN = None if TINY else get_token()  # passed explicitly to every load; never printed
log("START", run=RUN, run_dir=RUN_DIR, smoke=SMOKE, tiny=TINY, hf_token_found=HF_TOKEN is not None, n_gpu=N_GPU,
    gpus=[torch.cuda.get_device_name(i) for i in range(N_GPU)], node=os.uname().nodename, restart=E("RESTART_COUNT", "0"),
    torch=torch.__version__, transformers=__import__("transformers").__version__, **({"dp": DP, "dp_rank": DP_RANK} if DP > 1 else {}))


def hf_retry(what, fn, tries=int(E("HF_TRIES", "10"))):
    """fn() again after a failure (HF 429s, timeouts), 60-120 s apart; streamed parts restart from their start (same windows)."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            wait = random.uniform(float(E("HF_RETRY_MIN_S", "60")), float(E("HF_RETRY_MAX_S", "120")))
            log("HF_RETRY", what=what, attempt=i + 1, of=tries, error=repr(e)[:300], sleep_s=round(wait))
            time.sleep(wait)


# ---------------------------------------------------------------- weights / tokenizer / config
def stage(src):
    """a single-file release without an index (the tiny one): link it as model.safetensors so from_pretrained finds it"""
    fs = os.listdir(src)
    if "model.safetensors" in fs or "model.safetensors.index.json" in fs:
        return src
    d = os.path.join(LOCAL, "staged_src")
    os.makedirs(d, exist_ok=True)
    for f in fs:
        if not os.path.exists(os.path.join(d, f)):
            os.symlink(os.path.abspath(os.path.join(src, f)), os.path.join(d, f))
    one = [f for f in fs if f.endswith(".safetensors") and f.startswith("model")]
    assert len(one) == 1, one
    if not os.path.exists(os.path.join(d, "model.safetensors")):
        os.symlink(os.path.abspath(os.path.join(src, one[0])), os.path.join(d, "model.safetensors"))
    return d


ALLOW = ["*.json", "*.jinja", "tiktoken/*", "model-*.safetensors"]  # no mtp.safetensors (the draft head is skipped)
if os.path.isdir(E("LOCAL_SRC", "")):
    SRC = stage(E("LOCAL_SRC"))
elif DATA_ONLY:
    SRC = hf_retry("tokenizer", lambda: snapshot_download(REPO, revision=REVISION, cache_dir=E("HF_CACHE") or os.path.join(LOCAL, "hf"),
                                                          token=HF_TOKEN, allow_patterns=["*.json", "*.jinja", "tiktoken/*"]))
else:
    t_dl = time.time()
    for _try in range(int(E("DL_RETRIES", "6"))):  # resumes from what is on disk
        try:
            SRC = snapshot_download(REPO, revision=REVISION, cache_dir=E("HF_CACHE") or os.path.join(LOCAL, "hf"),
                                    max_workers=int(E("DL_WORKERS", "8")), token=HF_TOKEN, allow_patterns=ALLOW)
            break
        except Exception as e:  # noqa: BLE001
            log("DOWNLOAD_RETRY", attempt=_try + 1, error=repr(e)[:300], elapsed_s=round(time.time() - t_dl))
            time.sleep(30)
    else:
        raise SystemExit("snapshot_download kept failing")
    log("DOWNLOADED", s=round(time.time() - t_dl), src=SRC)
if DL_ONLY:
    sys.exit(0)
tok = AutoTokenizer.from_pretrained(E("TOK_SRC") or SRC)
CFG_JSON = json.load(open(os.path.join(SRC, "config.json")))
TC = dict(CFG_JSON["text_config"])
TCFG = Inkling2LoopTextConfig(**TC)
if "local_layer_ids" in TC:  # the release names its sliding layers; the PyTorch config derives layer_types from (i + 1) % 6
    lt = ["hybrid_sliding" if i in TC["local_layer_ids"] else "hybrid" for i in range(TCFG.num_hidden_layers)]
    if lt != TCFG.layer_types:
        log("LAYER_TYPES_FROM_LOCAL_LAYER_IDS", default=TCFG.layer_types, release=lt)
        assert TINY, "the real release's local_layer_ids disagree with the PyTorch default layer_types"
        TCFG.layer_types = lt
D, NL = TCFG.hidden_size, TCFG.num_hidden_layers
NE, K = TCFG.n_routed_experts, TCFG.num_experts_per_tok
ROUTE_SCALE = float(TCFG.route_scale)
LS, LE, P = TCFG.loop_layer_index_start, TCFG.loop_layer_index_end, TCFG.loop_num_passes
NLOOP = LE - LS
APP_LAYER = list(range(LS)) + list(range(LS, LE)) * P + list(range(LE, NL))
APP_PASS = [-1] * LS + [p for p in range(P) for _ in range(NLOOP)] + [-1] * (NL - LE)
NA = len(APP_LAYER)
assert NA == TCFG.total_num_hidden_layers
OUTER_APPS = [a for a in range(NA) if APP_PASS[a] < 0]
LOOP_APPS = [a for a in range(NA) if APP_PASS[a] >= 0]
OUTER_LAYERS = list(range(LS)) + list(range(LE, NL))


def app_of(L, p):
    return LS + p * NLOOP + (L - LS)


# per-layer record bytes (the store's record format), from the release header dtypes
def st_header(path):
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n))


ST_FILE = os.path.join(SRC, "model.safetensors") if os.path.exists(os.path.join(SRC, "model.safetensors")) else \
    os.path.join(SRC, json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]["model.llm.layers.0.mlp.experts.w13_weight"])
HDR = st_header(ST_FILE)
LAYER_FMT = [{"U8": "nvfp4", "F8_E4M3": "mxfp8"}[HDR[f"model.llm.layers.{L}.mlp.experts.w13_weight"]["dtype"]] for L in range(NL)]
I_ = TCFG.moe_intermediate_size


def rec_bytes(fmt):
    al = lambda n: (n + 63) // 64 * 64  # noqa: E731
    f = [2 * I_ * D // 2, 2 * I_ * D // 16, D * I_ // 2, D * I_ // 16, 16] if fmt == "nvfp4" else [2 * I_ * D, 2 * I_ * D // 32, D * I_, D * I_ // 32]
    return (sum(al(x) for x in f) + 16383) // 16384 * 16384


REC = [rec_bytes(f) for f in LAYER_FMT]
if not TINY:
    assert rec_bytes("nvfp4") == REC_NVFP4 and rec_bytes("mxfp8") == REC_MXFP8, (rec_bytes("nvfp4"), rec_bytes("mxfp8"))
log("MODEL_SHAPE", D=D, NL=NL, NE=NE, K=K, loop=[LS, LE, P], n_apps=NA, layer_fmt="".join("4" if f == "nvfp4" else "8" for f in LAYER_FMT),
    record_bytes=sorted(set(REC)), layer_types=TCFG.layer_types)

# ---------------------------------------------------------------- variants
VARS = {}
for k in FULL_LAGS:
    VARS[f"full_k{k}_h{HID}"] = dict(feats="full", k=k, H=HID, shared=False, pp=False)
for k in LIN:
    VARS[f"lin_k{k}"] = dict(feats="full", k=k, H=0, shared=False, pp=False)
for k in LINC:
    VARS[f"linc_k{k}"] = dict(feats="full", k=k, H=0, shared=False, pp=False, obj="c")
if "loop12" in LOOP_VARS:
    VARS[f"loop12_h{LOOP_H}"] = dict(feats="full", k=NLOOP, H=LOOP_H, shared=False, pp=False, loop="a")
if "loopk2" in LOOP_VARS:
    VARS[f"loopk2_h{LOOP_H}"] = dict(feats="full", k=2, H=LOOP_H, shared=False, pp=False, loop="bc")
if "loopk2z" in LOOP_VARS:  # control: loopk2 whose added inputs start at zero weight, so it starts as the k2 router
    VARS[f"loopk2z_h{LOOP_H}"] = dict(feats="full", k=2, H=LOOP_H, shared=False, pp=False, loop="bc", zinit=True)
for k in SHARED:
    assert k <= LS, "shared looped routers need the same input width in every pass (k <= first looped layer)"
    VARS[f"shared_k{k}_h{HID}"] = dict(feats="full", k=k, H=HID, shared=True, pp=False)
for k in PP:
    assert k <= NLOOP, "the previous pass's picks are NLOOP applications back"
    VARS[f"pp_k{k}_h{HID}"] = dict(feats="full", k=k, H=HID, shared=False, pp=True)
for k in NOLAST:
    VARS[f"nolast_k{k}_h{HID}"] = dict(feats="nolast", k=k, H=HID, shared=False, pp=False)
for k in TRANSPLANT:
    VARS[f"transplant_k{k}"] = dict(feats="transplant", k=k, H=0, shared=False, pp=False)
if PREVTOK:
    VARS["prevtok"] = dict(feats="prevtok", k=0, H=0, shared=False, pp=False)
for s_ in R2VARS:
    f_, k_, h_ = s_.split(":")
    assert f_ in ("full", "full2", "fullp", "full2p"), s_
    VARS[f"{f_}_k{int(k_)}_h{h_}"] = dict(feats="full", k=int(k_), H=int(h_.split("x")[0]), shared=False, pp=False, r2feats=f_,
                                          depth=int(h_.split("x")[1]) if "x" in h_ else 1, lag2=int(k_) + 1 if f_ in ("full2", "full2p") else 0,
                                          pt=f_ in ("fullp", "full2p"))
for s_ in TWVARS:
    v_ = s_.split(":")
    VARS[f"lin_k{int(v_[1])}_tw" if v_[0] == "lin" else f"full_k{int(v_[1])}_h{int(v_[2])}_tw"] = dict(
        feats="full", k=int(v_[1]), H=0 if v_[0] == "lin" else int(v_[2]), shared=False, pp=False, tw=True)
TW = {n for n in VARS if VARS[n].get("tw")}
TOOL_MODE = bool(TW) or TOOL_EXTRA > 0
NAMES = list(VARS)
ZERO = [n for n in NAMES if VARS[n]["feats"] in ("transplant", "prevtok")]
TRAINED = [n for n in NAMES if n not in ZERO]
MAXLAG = max([v["k"] for v in VARS.values()] + [v.get("lag2", 0) for v in VARS.values()] + [NLOOP if any(v["pp"] or v.get("loop") for v in VARS.values()) else 0])


def rid_of(n, a):
    """router id of application a: the application itself, or for shared looped routers the layer's pass-0 application"""
    return app_of(APP_LAYER[a], 0) if (VARS[n]["shared"] and APP_PASS[a] >= 0) else a


def in_shape(n, a):
    """(state blocks incl. the embedding, extra columns) of application a's router"""
    v = VARS[n]
    if v["feats"] in ("transplant", "prevtok"):
        return 1, 0
    nb = 1 + (1 if v["feats"] == "full" else 0) + (1 if a >= v["k"] else 0) + (1 if (v.get("lag2") and a >= v["lag2"]) else 0)
    extra = (P if (v["shared"] and APP_PASS[a] >= 0) else 0) + (NE if (v["pp"] and APP_PASS[a] > 0) else 0) + (NE if v.get("pt") else 0)
    if v.get("loop") == "a" and APP_PASS[a] >= 1:
        extra += NE
    elif v.get("loop") == "bc" and APP_PASS[a] >= 1:
        nb, extra = nb + 1, extra + NE
    elif v.get("loop") == "bc" and APP_PASS[a] == 0:
        extra += NE
    return nb, extra


def zero_tail(n, a):
    """trailing input columns that start at zero weight (loopk2z: the previous pass's state + logits, or the previous
    token's logits for pass 0)"""
    if not VARS[n].get("zinit") or APP_PASS[a] < 0:
        return 0
    return D + NE if APP_PASS[a] >= 1 else NE


def deferred(n, a):
    """loopk2's pass-0 targets are trained / scored at the same layer's pass 2 (they read the previous token's pass-2 logits)"""
    return VARS[n].get("loop") == "bc" and APP_PASS[a] == 0


RID, LAST_APP, ROUTER_SHAPE = {}, {}, {}
for n in NAMES:
    RID[n] = [rid_of(n, a) for a in range(NA)]
    LAST_APP[n] = {}
    ROUTER_SHAPE[n] = {}
    for a in range(NA):
        r = RID[n][a]
        LAST_APP[n][r] = a
        s = in_shape(n, a)
        assert ROUTER_SHAPE[n].setdefault(r, s) == s, (n, a, s, ROUTER_SHAPE[n][r])


def var_cost(n):
    v = VARS[n]
    H = v["H"]
    dep = v.get("depth", 1)
    params = flops = 0
    zero = n in ZERO
    for r, (nb, ex) in ROUTER_SHAPE[n].items():
        n_in = nb * D + ex
        if not zero:
            params += D + n_in * NE + NE + ((n_in * H + H + (dep - 1) * (H * H + H) + H * NE + NE) if H else 0)
    for a in range(NA):
        nb, ex = ROUTER_SHAPE[n][RID[n][a]]
        n_in = nb * D + ex
        flops += 2 * n_in * NE if zero else 2 * (n_in * NE + n_in * H + (dep - 1) * H * H + H * NE)
    info = {**v, "params": params, "n_routers": len(ROUTER_SHAPE[n]), "flops_per_token_fwd": flops,
            "fp32_mb": round(params * 4 / 1e6, 1), "fp16_mb": round(params * 2 / 1e6, 1), "trained": not zero,
            "input_width_by_app": [ROUTER_SHAPE[n][RID[n][a]][0] * D + ROUTER_SHAPE[n][RID[n][a]][1] for a in range(NA)]}
    if zero:
        info["inputs"] = "prevtok: h_prev@a" if v["feats"] == "prevtok" else f"h@a-{v['k']}; a<{v['k']}: h_prev@a"
    return info


VAR_INFO = {n: var_cost(n) for n in NAMES}
log("VARIANTS", n=len(NAMES), total_params=sum(v["params"] for v in VAR_INFO.values()), params={n: v["params"] for n, v in VAR_INFO.items()})
XNAMES = ([f"xtok_s{A}" for A in XTOK_SOURCES] + ["xemb", "xprev"]) if XTOK else []
XTRAINED = [n for n in XNAMES if n != "xprev"]
XAT = {n: (int(n[6:]) if n.startswith("xtok_s") else max(XTOK_TARGETS)) for n in XNAMES}  # the application whose hook runs it
XKEEP = set(XTOK_TARGETS)  # MoE inputs and released picks kept through the forward (gc_feats)
LOOP_ANY = any(VARS[n].get("loop") for n in VARS) or LOOPSTATS
if any(VARS[n].get("loop") == "bc" for n in VARS):
    XKEEP |= set(range(max(0, LS - 2), LE))
for A in XTOK_SOURCES:
    assert A > max(XTOK_TARGETS) and A < NA, ("xtok sources must come after every target application", A)


def xparams(n):
    n_in = 2 * D
    return (D if n == "xemb" else 0) + n_in * NE + NE + n_in * HID + HID + HID * NE + NE


XTOK_BYTES = sum(xparams(n) * 12 for n in XTRAINED) * len(XTOK_TARGETS) + (64 << 20 if XTOK else 0)
if XTOK:
    log("XTOK", variants=XNAMES, targets=XTOK_TARGETS, params={n: xparams(n) * len(XTOK_TARGETS) for n in XTRAINED})

# ---------------------------------------------------------------- data (as router_qwen3_5_moe.py, rendered with this model's template)
DATA_VERSION = 1
DCFG = {"version": DATA_VERSION, "repo": REPO, "revision": REVISION, "seq": SEQ, "parts": PARTS, "train_tokens": TRAIN_TOKENS, "n_held": N_HELD,
        "hold_mod": HOLD_MOD, "agent_cap": AGENT_CAP, "agent_mix": AGENT_MIX, "code_shards": CODE_SHARDS,
        "code_max_chars": CODE_MAX_CHARS, "synth": DATA_SYNTH, "tiny": TINY}
N_TRAIN_PART = TRAIN_TOKENS // SEQ // len(PARTS)


def held(key):
    return zlib.crc32(str(key).encode()) % HOLD_MOD == 0


class Packer:
    def __init__(self, n):
        self.n, self.ids, self.buf, self.nbuf, self.docs = n, [], [], 0, 0

    @property
    def full(self):
        return len(self.ids) >= self.n * SEQ

    def add_text(self, text):
        if self.full:
            return
        self.buf.append(text)
        self.nbuf += len(text)
        self.docs += 1
        if self.nbuf > 2_000_000 or len(self.buf) >= 512:
            self.flush()

    def add_ids(self, ids):
        if not self.full:
            self.ids.extend(ids)
            self.docs += 1

    def flush(self):
        if self.buf:
            for ids in tok(self.buf, add_special_tokens=False).input_ids:
                self.ids.extend(ids)
            self.buf, self.nbuf = [], 0

    def windows(self):
        self.flush()
        n = min(self.n, len(self.ids) // SEQ)
        return torch.tensor(self.ids[: n * SEQ], dtype=torch.int32).view(n, SEQ)


def drop_none(o):
    if isinstance(o, dict):
        return {k: drop_none(v) for k, v in o.items() if v is not None}
    if isinstance(o, list):
        return [drop_none(v) for v in o]
    return o


def parse_args(a):
    if isinstance(a, dict):
        return drop_none(a)
    if isinstance(a, str):
        try:
            v = json.loads(a)
            return drop_none(v) if isinstance(v, dict) else {"input": v}
        except Exception:  # noqa: BLE001
            return {"input": a}
    return {} if a is None else {"input": a}


def text_of(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def attach_tool_names(msgs):
    """the Inkling template heads a tool result with the function's name (<|message_tool|>NAME); give each tool message
    the name of the call it answers (the k-th tool message after an assistant turn answers its k-th call)"""
    calls, j = [], 0
    for m in msgs:
        if m["role"] == "assistant":
            calls, j = [tc["function"]["name"] for tc in m.get("tool_calls", [])], 0
        elif m["role"] == "tool" and calls:
            m["name"] = calls[min(j, len(calls) - 1)]
            j += 1
    return msgs


def openai_to_ink(msgs, attach=True):
    """OpenAI-style messages -> the template's input (system messages may appear anywhere in this template)"""
    out = []
    for m in msgs:
        role = m.get("role")
        c = text_of(m.get("content"))
        if role in ("system", "user"):
            out.append({"role": role, "content": c})
        elif role == "assistant":
            msg = {"role": "assistant", "content": c}
            if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]:
                msg["reasoning_content"] = m["reasoning_content"]
            tcs, raw = [], m.get("tool_calls")
            if isinstance(raw, str):  # nebius/SWE-rebench-openhands-trajectories stores it as a JSON string
                try:
                    raw = json.loads(raw)
                except Exception:  # noqa: BLE001
                    raw = None
            for tc in raw if isinstance(raw, list) else []:
                fn = (tc.get("function") or tc) if isinstance(tc, dict) else {}
                if isinstance(fn, str):
                    try:
                        fn = json.loads(fn)
                    except Exception:  # noqa: BLE001
                        fn = {}
                if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
                    tcs.append({"function": {"name": fn["name"], "arguments": parse_args(fn.get("arguments"))}})
            if tcs:
                msg["tool_calls"] = tcs
            out.append(msg)
        elif role in ("tool", "function", "ipython"):
            out.append({"role": "tool", "content": c})
    return attach_tool_names(out) if attach else out


FN_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
PAR_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def inline_fn_to_ink(msgs):
    """SWE-smith "tool" split: <function=NAME><parameter=P>V</parameter></function> in the assistant text, the
    environment's answer in the next user turn ("OBSERVATION: ...") -> native tool_calls and tool messages"""
    out, called = [], False
    for m in openai_to_ink(msgs, attach=False):
        if m["role"] == "assistant":
            fns = FN_RE.findall(m["content"])
            if fns:
                m = {"role": "assistant", "content": m["content"][: m["content"].find("<function=")].strip(),
                     "tool_calls": [{"function": {"name": nm, "arguments": {p: v for p, v in PAR_RE.findall(body)}}} for nm, body in fns]}
            called = bool(fns)
            out.append(m)
        elif m["role"] == "user" and called:
            c = m["content"]
            out.append({"role": "tool", "content": c[len("OBSERVATION:"):].lstrip("\n") if c.startswith("OBSERVATION:") else c})
            called = False
        else:
            out.append(m)
            called = False
    return attach_tool_names(out)


TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
TR_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def hermes_to_ink(row):
    tools = None
    if row.get("tools"):
        try:
            tools = drop_none(json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"])
        except Exception:  # noqa: BLE001
            tools = None
    out = []
    for t in row["conversations"]:
        fr, v = t.get("from"), t.get("value") or ""
        if fr == "system":
            if tools is None:  # json-mode prompts: the system text is the task (a schema); keep it
                out.append({"role": "system", "content": v})
        elif fr == "human":
            out.append({"role": "user", "content": v})
        elif fr == "gpt":
            tcs = []
            for blk in TC_RE.findall(v):
                try:
                    j = json.loads(blk)
                except Exception:  # noqa: BLE001
                    try:
                        j = ast.literal_eval(blk)
                    except Exception:  # noqa: BLE001
                        j = None
                if isinstance(j, dict) and isinstance(j.get("name"), str) and j["name"]:
                    tcs.append({"function": {"name": j["name"], "arguments": parse_args(j.get("arguments"))}})
            msg = {"role": "assistant", "content": TC_RE.sub("", v).strip() if tcs else v}
            if tcs:
                msg["tool_calls"] = tcs
            out.append(msg)
        elif fr == "tool":
            for p in TR_RE.findall(v) or [v]:
                out.append({"role": "tool", "content": p})
    return attach_tool_names(out), tools


TEMPLATE_FAIL = {}


def render(name, msgs, tools=None):
    """this model's chat template; reasoning_effort "none" (0) unless an assistant turn carries reasoning (the datasets'
    answers have no thinking, so the effort header matches them)"""
    effort = None if any(m.get("reasoning_content") for m in msgs if m.get("role") == "assistant") else "none"
    try:
        return tok.apply_chat_template(msgs, tools=tools, tokenize=False, reasoning_effort=effort)
    except Exception as e:  # noqa: BLE001
        TEMPLATE_FAIL[name] = TEMPLATE_FAIL.get(name, 0) + 1
        if TEMPLATE_FAIL[name] <= 3:
            log("TEMPLATE_SKIP", source=name, error=repr(e)[:200])
        return None


def ds_load(*a, **k):
    from datasets import load_dataset

    return load_dataset(*a, token=HF_TOKEN, cache_dir=os.path.join(LOCAL, "ds"), **k)


def split_stream(docs, n_eval, n_train):
    ev, tr = Packer(n_eval), Packer(n_train)
    for key, text in docs:
        (ev if held(key) else tr).add_text(text)
        if ev.full and tr.full:
            break
    return ev, tr


def part_wiki(n_eval, n_train):
    ds = ds_load("Salesforce/wikitext", "wikitext-103-raw-v1")
    ev, tr = Packer(n_eval), Packer(n_train)
    for line in ds["test"]["text"]:
        ev.add_text(line)
        if ev.full:
            break
    for line in ds["train"]["text"]:
        tr.add_text(line)
        if tr.full:
            break
    return ev, tr, {"eval": "test split", "train": "train split"}


def part_web(n_eval, n_train):
    ds = ds_load("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ev, tr = split_stream(((d["id"], d["text"] + "\n\n") for d in ds), n_eval, n_train)
    return ev, tr, {"held_out": f"crc32(id) % {HOLD_MOD} == 0"}


def part_chat(n_eval, n_train):
    def conv(split):
        for d in ds_load("HuggingFaceH4/ultrachat_200k", split=split, streaming=True):
            t = render("ultrachat", openai_to_ink(d["messages"]))
            if t:
                yield t
    ev, tr = Packer(n_eval), Packer(n_train)
    for t in conv("test_sft"):
        ev.add_text(t)
        if ev.full:
            break
    for t in conv("train_sft"):
        tr.add_text(t)
        if tr.full:
            break
    return ev, tr, {"eval": "test_sft", "train": "train_sft", "render": "tokenizer chat template, reasoning_effort none"}


def part_code(n_eval, n_train):
    import gzip

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=HF_TOKEN)

    def shard(i):
        with fs.open(f"datasets/common-pile/stackv2_edu_filtered/stack-edu-{i:04d}.json.gz", "rb", block_size=8 << 20) as fh, gzip.open(fh, "rt", encoding="utf-8") as gz:
            for line in gz:
                yield json.loads(line)

    streams = [shard(i) for i in CODE_SHARDS]
    langs = {}

    def docs():
        alive = list(range(len(streams)))
        while alive:
            for j in list(alive):
                try:
                    d = next(streams[j])
                except StopIteration:
                    alive.remove(j)
                    continue
                m = d.get("metadata")
                if isinstance(m, str):
                    try:
                        m = ast.literal_eval(m)
                    except Exception:  # noqa: BLE001
                        m = {}
                m = m or {}
                langs[m.get("language", "?")] = langs.get(m.get("language", "?"), 0) + 1
                yield (m.get("repo_name") or d.get("id")), d["text"][:CODE_MAX_CHARS] + "\n\n"

    ev, tr = split_stream(docs(), n_eval, n_train)
    return ev, tr, {"held_out": f"crc32(repo_name) % {HOLD_MOD} == 0", "shards": CODE_SHARDS, "docs_by_language": langs}


def part_agent(n_eval, n_train):
    def hermes():
        rows, seen = [], set()
        for cfg in ("func_calling", "glaive_func_calling", "json_mode_agentic", "json_mode_singleturn"):
            for r in ds_load("NousResearch/hermes-function-calling-v1", cfg, split="train"):
                if r["id"] not in seen:
                    seen.add(r["id"])
                    rows.append(r)
        random.Random(SEED).shuffle(rows)
        for r in rows:
            msgs, tools = hermes_to_ink(r)
            yield r["id"], render("hermes", msgs, tools)

    def openhands():
        for r in ds_load("nebius/SWE-rebench-openhands-trajectories", split="train", streaming=True):
            yield r["instance_id"], render("openhands", openai_to_ink(r["trajectory"]), drop_none(r.get("tools")) or None)

    def swesmith():
        for r in ds_load("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True):
            ms = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
            tools = r.get("tools")
            if isinstance(tools, str):
                try:
                    tools = json.loads(tools)
                except Exception:  # noqa: BLE001
                    tools = None
            yield r["instance_id"], render("swesmith", inline_fn_to_ink(ms), drop_none(tools) if tools else None)

    srcs = {"hermes": hermes(), "openhands": openhands(), "swesmith": swesmith()}
    srcs = {k: v for k, v in srcs.items() if AGENT_MIX.get(k, 0) > 0}
    ev, tr = Packer(n_eval), Packer(n_train)
    taken = {k: [0, 0] for k in srcs}
    convs = {k: [0, 0] for k in srcs}
    alive = dict(srcs)
    while alive and not (ev.full and tr.full):
        name = min(alive, key=lambda s: (taken[s][0] + taken[s][1]) / AGENT_MIX[s])
        try:
            key, text = next(alive[name])
        except StopIteration:
            del alive[name]
            continue
        if not text:
            continue
        j = 0 if held(key) else 1
        pk = ev if j == 0 else tr
        if pk.full:
            continue
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) > AGENT_CAP:
            s0 = random.Random(zlib.crc32(f"{name}:{key}:{len(ids)}".encode())).randrange(0, len(ids) - AGENT_CAP + 1)
            ids = ids[s0 : s0 + AGENT_CAP]
        pk.add_ids(ids)
        taken[name][j] += len(ids)
        convs[name][j] += 1
    return ev, tr, {"held_out": f"crc32(task id) % {HOLD_MOD} == 0", "tokens_eval_train": taken, "convs_eval_train": convs,
                    "exhausted": [k for k in srcs if k not in alive], "template_skips": dict(TEMPLATE_FAIL)}


BUILDERS = {"wiki": part_wiki, "web": part_web, "chat": part_chat, "code": part_code, "agent": part_agent}
V_OUT = TCFG.unpadded_vocab_size


def build_data():
    ddir = DATA_DIR or os.path.join(RUN_DIR, "data")
    if not DATA_DIR:
        os.makedirs(ddir, exist_ok=True)
    evals, trains, meta = {}, [], {}
    for p in PARTS:
        path = os.path.join(ddir, f"{p}.pt")
        blob = None
        if os.path.exists(path):
            try:
                blob = torch.load(path, weights_only=False)
                if blob.get("cfg") != DCFG:
                    blob = None
            except Exception:  # noqa: BLE001
                blob = None
        if blob is None and DATA_DIR:
            raise SystemExit(f"DATA_DIR_MISMATCH {path}: missing, unreadable or built with another data config")
        if blob is None:
            t0 = time.time()
            if DATA_SYNTH:
                g = torch.Generator().manual_seed(zlib.crc32(p.encode()))
                hi = min(5000, V_OUT)
                ev_w, tr_w, info = (torch.randint(0, hi, (N_HELD, SEQ), generator=g, dtype=torch.int32),
                                    torch.randint(0, hi, (N_TRAIN_PART, SEQ), generator=g, dtype=torch.int32), {"synthetic": True})
            else:
                ev, tr, info = hf_retry(p, lambda: BUILDERS[p](N_HELD, N_TRAIN_PART))
                ev_w, tr_w = ev.windows(), tr.windows()
                info.update(eval_docs=ev.docs, train_docs=tr.docs)
            info.update(eval_windows=len(ev_w), train_windows=len(tr_w), build_s=round(time.time() - t0),
                        max_id=int(max(ev_w.max(), tr_w.max())) if len(tr_w) else int(ev_w.max()))
            assert info["max_id"] < V_OUT, f"{p}: token id {info['max_id']} >= unpadded vocab {V_OUT}"
            blob = {"cfg": DCFG, "eval": ev_w, "train": tr_w, "info": info}
            torch.save(blob, path + ".tmp")
            os.replace(path + ".tmp", path)
            log("DATA_BUILT", part=p, **{k: v for k, v in info.items()})
        else:
            log("DATA_CACHED", part=p, eval_windows=len(blob["eval"]), train_windows=len(blob["train"]), **({"data_dir": DATA_DIR} if DATA_DIR else {}))
        assert len(blob["eval"]) >= min(N_HELD, GRID_WINDOWS, RECALL_WINDOWS), f"{p}: only {len(blob['eval'])} held-out windows"
        if len(blob["train"]) < N_TRAIN_PART:
            log("DATA_SHORT", part=p, train_windows=len(blob["train"]), wanted=N_TRAIN_PART)
        evals[p] = blob["eval"]
        trains.append(blob["train"])
        meta[p] = blob["info"]
    tr = torch.cat(trains)
    perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(SEED))
    tr = tr[perm]
    global TRAIN_PART  # the part (index into PARTS) of every shuffled training window
    TRAIN_PART = torch.cat([torch.full((len(t_),), i_) for i_, t_ in enumerate(trains)])[perm]
    return evals, tr, meta


EVALS, TRAIN, DATA_META = build_data()
log("DATA", eval_tokens={k: int(v.numel()) for k, v in EVALS.items()}, train_tokens=int(TRAIN.numel()), s=round(time.time() - t00))
if DATA_ONLY:
    for p in PARTS:
        print(f"---- {p} eval[0][:400] ----\n" + tok.decode(EVALS[p][0][:400].tolist()), flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- model
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopSparseMoeBlock  # noqa: E402


class LagRouter(nn.Module):
    """q36's LagRouter: RMSNorm on the embedding, a linear skip path + a GELU MLP; extra columns (pass one-hot, previous
    pass picks) appended after the state blocks"""

    def __init__(self, n_blocks, extra, hidden, zero_tail=0, depth=1):
        super().__init__()
        n_in = n_blocks * D + extra
        self.emb_norm = nn.RMSNorm(D)
        self.lin = nn.Linear(n_in, NE, bias=True)
        nn.init.normal_(self.lin.weight, std=(n_in - zero_tail)**-0.5)
        nn.init.zeros_(self.lin.bias)
        if hidden:  # depth > 1 (R2VARS / TWVARS): more hidden layers of the same width (keys mlp.0, mlp.2, ..., last mlp.<2 depth>)
            mods = [nn.Linear(n_in, hidden), nn.GELU()]
            for _ in range(depth - 1):
                mods += [nn.Linear(hidden, hidden), nn.GELU()]
            self.mlp = nn.Sequential(*mods, nn.Linear(hidden, NE))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        else:
            self.mlp = None
        if zero_tail:
            with torch.no_grad():
                self.lin.weight[:, -zero_tail:].zero_()
                if self.mlp is not None:
                    self.mlp[0].weight[:, -zero_tail:].zero_()

    def forward(self, emb, *states, extra=None):
        parts = [self.emb_norm(emb.float())] + [s.float() for s in states] + ([extra.float()] if extra is not None else [])
        x = torch.cat(parts, dim=-1)
        return self.lin(x) if self.mlp is None else self.lin(x) + self.mlp(x)


def router_bytes(n):
    return VAR_INFO[n]["params"] * 12 + 64 * 2**20


FP32_PATTERNS = list(Inkling2LoopForCausalLM._keep_in_fp32_modules_strict or [])


def plan_devices():
    """routers (whole variants) to GPUs by LPT, then the model's layers contiguously over what is left"""
    if N_GPU == 0:
        return None, {n: "cpu" for n in NAMES}, {}
    with torch.device("meta"):
        mm = Inkling2LoopForCausalLM(TCFG)

    def nbytes(mod, prefix):
        return sum(t.numel() * (4 if any(p in f"{prefix}.{nm}" for p in FP32_PATTERNS) else 2) for nm, t in list(mod.named_parameters()) + list(mod.named_buffers()))
    sizes = [nbytes(layer, f"model.layers.{i}") for i, layer in enumerate(mm.model.layers)]
    head = nbytes(mm.lm_head, "lm_head") + nbytes(mm.model.norm, "model.norm") + nbytes(mm.model.final_input, "model.final_input")
    emb = nbytes(mm.model.embed_tokens, "model.embed_tokens") + nbytes(mm.model.message_input, "model.message_input")
    del mm
    load = [0] * N_GPU
    rdev = {}
    for n in sorted(TRAINED, key=lambda n: -router_bytes(n)):
        g = min(range(N_GPU), key=lambda i: load[i])
        rdev[n] = g
        load[g] += router_bytes(n)
    for n in ZERO:  # the released gates, copied once per device that runs them (MBs)
        rdev[n] = N_GPU - 1
    if XTOK:
        load[N_GPU - 1] += XTOK_BYTES
    total = [torch.cuda.get_device_properties(i).total_memory - (2 << 30) - int(RESERVE_GB * 2**30) for i in range(N_GPU)]
    cap = [total[i] - load[i] for i in range(N_GPU)]
    cap[0] -= emb
    cap[-1] -= head
    share = [sum(sizes) * max(c, 0) / sum(max(c, 1) for c in cap) for c in cap]
    dm, g, used = {"model.embed_tokens": 0, "model.message_input": 0}, 0, 0
    for L, s in enumerate(sizes):
        while g < N_GPU - 1 and (used + s > cap[g] or used + s / 2 > share[g]):
            g, used = g + 1, 0
        if used + s > cap[g]:
            raise SystemExit("MEMORY_PLAN_FAIL " + json.dumps({"layer": L, "gpu": g, "cap_gb": [round(c / 2**30, 1) for c in cap], "router_gb": [round(x / 2**30, 1) for x in load],
                                                               "layers_gb": round(sum(sizes) / 2**30, 1), "hint": "more GPUs, fewer variants or RESERVE_GB"}))
        dm[f"model.layers.{L}"] = g
        used += s
    dm["model.norm"] = dm["model.final_input"] = dm["lm_head"] = N_GPU - 1
    with torch.device("meta"):
        mm = Inkling2LoopForCausalLM(TCFG)
    for nm in [k for k, _ in mm.named_parameters()] + [k for k, _ in mm.named_buffers()]:  # anything not covered above
        if not any(nm == k or nm.startswith(k + ".") for k in dm):
            dm[".".join(nm.split(".")[:2])] = N_GPU - 1
            log("DEVICE_MAP_ADDED", module=".".join(nm.split(".")[:2]))
    del mm
    per = {i: {"router_gb": round(load[i] / 2**30, 1), "layers": [L for L in range(NL) if dm[f"model.layers.{L}"] == i],
               "model_gb": round((sum(s for L, s in enumerate(sizes) if dm[f"model.layers.{L}"] == i) + (emb if i == 0 else 0) + (head if i == N_GPU - 1 else 0)) / 2**30, 1),
               "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1), "variants": [n for n in NAMES if rdev[n] == i]} for i in range(N_GPU)}
    per["model_bf16_gb_computed"] = round((sum(sizes) + emb + head) / 1e9, 2)
    return dm, {n: f"cuda:{g}" for n, g in rdev.items()}, per


t_ld = time.time()
DMAP, RDEV, PLAN = plan_devices()
log("MEMORY_PLAN", plan={str(k): v for k, v in PLAN.items()})
model, info = Inkling2LoopForCausalLM.from_pretrained(SRC, config=TCFG, dtype=torch.bfloat16, device_map=DMAP,
                                                     experts_implementation=E("EXPERTS_IMPL", "grouped_mm"), output_loading_info=True)
bad = {k: list(v)[:8] for k, v in info.items() if v and k != "unexpected_keys"}
assert not bad, f"load problems: {bad}"
unexp = sorted(info.get("unexpected_keys", []))
assert all(k.startswith("model.visual.") for k in unexp), f"unexpected non-vision keys: {[k for k in unexp if not k.startswith('model.visual.')][:8]}"
log("LOADED", s=round(time.time() - t_ld), unexpected_vision_keys=len(unexp), attn=model.config._attn_implementation,
    experts_impl=getattr(model.config, "_experts_implementation", None))
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
IN_DEV = model.model.embed_tokens.weight.device
LAYERS = list(model.model.layers)
blocks = [layer.mlp for layer in LAYERS]
assert all(isinstance(b, Inkling2LoopSparseMoeBlock) for b in blocks)
assert blocks[0].gate.weight.shape == (NE, D) and blocks[0].gate.top_k == K and blocks[0].gate.weight.dtype == torch.float32
MDEV = [b.gate.weight.device for b in blocks]

# ---------------------------------------------------------------- expert dequantisation: measure the PR's, redo it exactly
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def _e4m3_table():
    t = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 0xF, b & 0x7
        t[b] = np.nan if (e == 0xF and m == 0x7) else (s * (m / 8.0) * 2.0**-6 if e == 0 else s * (1.0 + m / 8.0) * 2.0 ** (e - 7))
    return t


E4M3 = _e4m3_table()


def np_dequant(w_u8, s_u8, fmt, amax=None, den=None):
    """independent numpy decode (the store converter's tables, the PR's operation order): [out, in] float32"""
    if fmt == "nvfp4":
        codes = np.empty((w_u8.shape[0], w_u8.shape[1] * 2), dtype=np.uint8)
        codes[:, 0::2], codes[:, 1::2] = w_u8 & 0x0F, w_u8 >> 4
        v = (E2M1[codes].reshape(w_u8.shape[0], -1, 16) * E4M3[s_u8][..., None]).reshape(w_u8.shape[0], -1)
        return (v * np.float32(np.float32(amax) / np.float32(den))).astype(np.float32)
    v = E4M3[w_u8].reshape(w_u8.shape[0], -1, 32) * np.exp2(s_u8.astype(np.float32) - 127)[..., None]
    return v.reshape(w_u8.shape[0], -1).astype(np.float32)


def deinterleave(w):  # release w13 rows alternate gate/up; the PyTorch param is [gate; up] (Interleave(dim=1))
    return w.reshape(w.shape[0] // 2, 2, -1).transpose(1, 0, 2).reshape(w.shape)


E2M1_T = {}


@torch.no_grad()
def exact_dequant():
    """re-dequantise every expert from the file with the float32 amax (the PR's loader casts amax to bf16 first);
    returns the PR's deviation from the exact values (relative to max |w|) and the independent numpy check"""
    from safetensors import safe_open

    rep = {"pr_rel_dev_max": {}, "numpy_check_max_abs": {}}
    chk_layers = sorted({LAYER_FMT.index("nvfp4"), NL - 1})
    with safe_open(ST_FILE, framework="pt", device="cpu") as f:
        for L in range(NL):
            ex = blocks[L].experts
            dev = ex.gate_up_proj.device
            for src, dst, inter in (("w13", ex.gate_up_proj, True), ("w2", ex.down_proj, False)):
                pre = f"model.llm.layers.{L}.mlp.experts.{src}_weight"
                w = f.get_tensor(pre)
                s = f.get_tensor(pre + "_scale")
                fmt = LAYER_FMT[L]
                wu = (w.view(torch.uint8) if w.dtype != torch.uint8 else w)
                su = (s.view(torch.uint8) if s.dtype != torch.uint8 else s)
                if fmt == "nvfp4":
                    amax = f.get_tensor(pre + "_amax").float()
                    den = f.get_tensor(pre + "_outer_scale_denominator").float()
                    if str(dev) not in E2M1_T:
                        byte = torch.arange(256)
                        e2 = torch.tensor(E2M1)
                        E2M1_T[str(dev)] = torch.stack((e2[byte & 0xF], e2[byte >> 4]), dim=-1).to(dev)
                    lut = E2M1_T[str(dev)]
                    fac = (amax / den).to(dev)
                dev_max, ref_max = 0.0, 0.0
                for e0 in range(0, NE, 16):
                    sl = slice(e0, min(NE, e0 + 16))
                    if fmt == "nvfp4":
                        c = wu[sl].to(dev).long()
                        bs = su[sl].to(dev).view(torch.float8_e4m3fn).float()
                        v = lut[c].view(*bs.shape, 16) * bs[..., None]
                        v = (v * fac[sl, None, None, None]).reshape(c.shape[0], c.shape[1], -1)
                    else:
                        v = wu[sl].to(dev).view(torch.float8_e4m3fn).float().view(*su[sl].shape, 32) * torch.exp2(su[sl].to(dev).float() - 127)[..., None]
                        v = v.reshape(v.shape[0], v.shape[1], -1)
                    if inter:
                        v = v.view(v.shape[0], v.shape[1] // 2, 2, v.shape[2]).transpose(1, 2).reshape(v.shape)
                    old = dst[sl].float()
                    dev_max = max(dev_max, float((old - v).abs().max()))
                    ref_max = max(ref_max, float(v.abs().max()))
                    dst[sl] = v.to(dst.dtype)
                rep["pr_rel_dev_max"][f"L{L}.{src}"] = dev_max / max(ref_max, 1e-30)
                if L in chk_layers:
                    for e in (0, NE - 1):
                        a_ = d_ = None
                        if fmt == "nvfp4":
                            a_, d_ = float(f.get_tensor(pre + "_amax")[e]), float(f.get_tensor(pre + "_outer_scale_denominator").reshape(-1)[0])
                        ref = np_dequant(wu[e].numpy(), su[e].numpy(), fmt, a_, d_)
                        ref = deinterleave(ref) if inter else ref
                        got = dst[e].float().cpu()
                        refb = torch.from_numpy(ref).to(dst.dtype).float()
                        rep["numpy_check_max_abs"][f"L{L}.{src}.e{e}"] = float((refb - got).abs().max())
                        rep.setdefault("numpy_check_rel", {})[f"L{L}.{src}.e{e}"] = float((refb - got).abs().max() / refb.abs().max().clamp_min(1e-30))
    rep["numpy_check_bit_exact"] = all(v == 0.0 for v in rep["numpy_check_max_abs"].values())
    return rep


if EXACT_AMAX:
    t0 = time.time()
    DEQ = exact_dequant()
    DEQ["s"] = round(time.time() - t0)
    DEQ["pr_rel_dev_summary"] = {"max": max(DEQ["pr_rel_dev_max"].values()), "mean": float(np.mean(list(DEQ["pr_rel_dev_max"].values())))}
    log("EXACT_DEQUANT", s=DEQ["s"], pr_rel_dev=DEQ["pr_rel_dev_summary"], numpy_check=DEQ["numpy_check_max_abs"], bit_exact=DEQ["numpy_check_bit_exact"])
    if not all(v <= 2.0**-8 for v in DEQ["numpy_check_rel"].values()):  # more than one bf16 step: a wrong decode, not rounding
        print("DEQUANT_FAIL exact dequant disagrees with the independent numpy decoder", flush=True)
        sys.exit(6)
else:
    DEQ = None

# ---------------------------------------------------------------- routers + optimizers
ROUT, OPT = {}, {}
for n in TRAINED:
    torch.manual_seed(SEED * 1000 + zlib.crc32(n.encode()) % 1000)
    ROUT[n] = nn.ModuleDict({str(r): LagRouter(nb, ex, VARS[n]["H"], zero_tail=zero_tail(n, int(r)), depth=VARS[n].get("depth", 1))
                             for r, (nb, ex) in ROUTER_SHAPE[n].items()}).to(RDEV[n])
    assert sum(p.numel() for p in ROUT[n].parameters()) == VAR_INFO[n]["params"], n
for n in NAMES:
    VAR_INFO[n]["device"] = RDEV[n]


class XRouter(nn.Module):
    """an xtok router: LagRouter's linear skip + GELU MLP on [h_t@A, h_t@a] (raw states, no embedding)"""

    def __init__(self, n_in, hidden):
        super().__init__()
        self.lin = nn.Linear(n_in, NE, bias=True)
        nn.init.normal_(self.lin.weight, std=n_in**-0.5)
        nn.init.zeros_(self.lin.bias)
        self.mlp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, NE))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, *states):
        x = torch.cat([s.float() for s in states], dim=-1)
        return self.lin(x) + self.mlp(x)


XR, XOPT = {}, {}
XDEV = (f"cuda:{N_GPU - 1}" if N_GPU else "cpu") if XTOK else None
for n in XTRAINED:
    torch.manual_seed(SEED * 1000 + zlib.crc32(n.encode()) % 1000)
    XR[n] = nn.ModuleDict({str(a): (LagRouter(2, 0, HID) if n == "xemb" else XRouter(2 * D, HID)) for a in XTOK_TARGETS}).to(XDEV)
    assert sum(p.numel() for p in XR[n].parameters()) == xparams(n) * len(XTOK_TARGETS), n


def make_opts():
    for n in TRAINED:
        fused = RDEV[n] != "cpu"
        OPT[n] = {r: torch.optim.AdamW(ROUT[n][r].parameters(), lr=LR, weight_decay=0.0, fused=fused) for r in ROUT[n]}
    for n in XTRAINED:
        XOPT[n] = {r: torch.optim.AdamW(XR[n][r].parameters(), lr=LR, weight_decay=0.0, fused=XDEV != "cpu") for r in XR[n]}


ctx = {"rule": "orig", "emb": None, "hs": [], "fc": {}, "app": 0, "picks": {}}


def on_embed(mod, i, o):
    ctx["emb"], ctx["hs"], ctx["fc"], ctx["app"], ctx["picks"] = o, [], {}, 0, {}
    ctx["lgt"], ctx["ls"] = {}, {}


model.model.embed_tokens.register_forward_hook(on_embed)


def fc(dev):
    return ctx["fc"].setdefault(str(dev), {})


def feat(dev, a):
    c = fc(dev)
    if a not in c:
        c[a] = ctx["hs"][a].to(dev, non_blocking=True)
    return c[a]


def emb_on(dev):
    c = fc(dev)
    if "emb" not in c:
        c["emb"] = ctx["emb"].to(dev, non_blocking=True)
    return c["emb"]


def prev_on(dev, a):
    c = fc(dev)
    if ("prev", a) not in c:
        h = feat(dev, a)
        c[("prev", a)] = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)  # application a at t-1 (zero at t=0)
    return c[("prev", a)]


def on_dev(dev, key, t):
    c = fc(dev)
    if key not in c:
        c[key] = t.to(dev, non_blocking=True)
    return c[key]


def onehot_pass(dev, a, N):
    c = fc(dev)
    if ("onehot", a) not in c:
        c[("onehot", a)] = F.one_hot(torch.full((N,), APP_PASS[a], device=dev), P).float()
    return c[("onehot", a)]


def pp_vec(dev, a):
    """application a's released picks of the previous pass at the same layer: K x renormalised weights, zero elsewhere"""
    src = a - NLOOP
    c = fc(dev)
    if ("pp", a) not in c:
        sel, wn = ctx["picks"][src]
        c[("pp", a)] = torch.zeros((sel.shape[0], NE), device=dev).scatter_(1, sel.to(dev), (K * wn).to(dev))
    return c[("pp", a)]


def ptok_vec(dev, a, B_, T_):
    """R2VARS / TWVARS (fullp): the previous token's released picks at application a, K x renormalised weights (t = 0: zero)"""
    c = fc(dev)
    if ("pt", a) not in c:
        sel, wn = ctx["picks"][a]
        v_ = torch.zeros((sel.shape[0], NE), device=dev).scatter_(1, sel.to(dev), (K * wn).float().to(dev)).view(B_, T_, NE)
        c[("pt", a)] = torch.cat([torch.zeros_like(v_[:, :1]), v_[:, :-1]], dim=1).reshape(-1, NE)
    return c[("pt", a)]


def row_w(dev, n, a):
    """R2VARS / TWVARS: per-position loss weight of a trained variant in the current batch (tool-weighted or control)"""
    return on_dev(dev, ("wtw" if n in TW else "wctl", a), ctx["w_tw"] if n in TW else ctx["w_ctl"])


GATE32 = {}


def gate32(dev, L):
    key = (str(dev), L)
    if key not in GATE32:
        GATE32[key] = (blocks[L].gate.weight.detach().to(dev).float(), blocks[L].gate.e_score_correction_bias.detach().to(dev).float())
    return GATE32[key]


def scores_of(n, a):
    """[N, NE]: the top-m of this are the experts variant n names at application a"""
    v = VARS[n]
    dev = RDEV[n]
    L = APP_LAYER[a]
    if v["feats"] in ("transplant", "prevtok"):
        k = v["k"]
        h = feat(dev, a - k) if (k > 0 and a >= k) else prev_on(dev, a)
        W, b = gate32(dev, L)
        return torch.sigmoid(F.linear(h.reshape(-1, D).float(), W)) + b  # the release's selection score
    e = emb_on(dev)
    N = e.shape[0] * e.shape[1]
    st = []
    if v["feats"] == "full":
        st.append(prev_on(dev, a).reshape(-1, D))
    if a >= v["k"]:
        st.append(feat(dev, a - v["k"]).reshape(-1, D))
    if v.get("lag2") and a >= v["lag2"]:
        st.append(feat(dev, a - v["lag2"]).reshape(-1, D))
    ex = []
    if v["shared"] and APP_PASS[a] >= 0:
        ex.append(onehot_pass(dev, a, N))
    if v["pp"] and APP_PASS[a] > 0:
        ex.append(pp_vec(dev, a))
    if v.get("pt"):
        ex.append(ptok_vec(dev, a, e.shape[0], e.shape[1]))
    if v.get("loop") == "a" and APP_PASS[a] >= 1:
        ex.append(on_dev(dev, ("lgt", a - NLOOP), ctx["lgt"][a - NLOOP]))
    elif v.get("loop") == "bc" and APP_PASS[a] >= 1:
        st.append(feat(dev, a - NLOOP).reshape(-1, D))
        ex.append(on_dev(dev, ("lgt", a - NLOOP), ctx["lgt"][a - NLOOP]))
    elif v.get("loop") == "bc" and APP_PASS[a] == 0:  # the previous token's pass-2 logits at this layer
        src = a + (P - 1) * NLOOP
        c_ = fc(dev)
        if ("lgtprev", src) not in c_:
            lg_ = ctx["lgt"][src].to(dev).view(e.shape[0], e.shape[1], NE)
            c_[("lgtprev", src)] = torch.cat([torch.zeros_like(lg_[:, :1]), lg_[:, :-1]], dim=1).reshape(-1, NE)
        ex.append(c_[("lgtprev", src)])
    return ROUT[n][str(RID[n][a])](e.reshape(-1, D), *st, extra=torch.cat(ex, -1) if ex else None)


def gc_feats(a):
    for c in ctx["fc"].values():
        for key in [q for q in c if (isinstance(q, int) and q < a - MAXLAG) or (isinstance(q, tuple) and isinstance(q[1], int) and q[1] <= a)]:
            del c[key]
    if a - MAXLAG - 1 >= 0 and ctx["rule"] != "probe" and (a - MAXLAG - 1) not in XKEEP:
        ctx["hs"][a - MAXLAG - 1] = None
    for s in [s for s in ctx["picks"] if s < a - NLOOP and s not in XKEEP]:
        del ctx["picks"][s]


# ---------------------------------------------------------------- cross-token routers (XTOK)
def xin(n, tg):
    """router inputs for target application tg, rows t = 0..T-2 (token t's states; xemb: token t+1's embedding)"""
    h = ctx["hs"][tg]
    st = h[:, :-1].reshape(-1, D).to(XDEV)
    if n == "xemb":
        return ctx["emb"][:, 1:].reshape(-1, D).to(XDEV), st
    return ctx["hs"][XAT[n]][:, :-1].reshape(-1, D).to(XDEV), st


def xtarget(tg):
    """token t+1's released picks at tg and their renormalised weights, rows t = 0..T-2"""
    sel, wn = ctx["picks"][tg]
    B_, T_ = ctx["hs"][tg].shape[:2]
    return sel.view(B_, T_, K)[:, 1:].reshape(-1, K).to(XDEV), wn.view(B_, T_, K)[:, 1:].reshape(-1, K).to(XDEV)


def xscores(n, tg):
    if n == "xprev":  # the released router of tg on token t's MoE input at tg, ranked by sigmoid + gate bias
        W, b = gate32(XDEV, APP_LAYER[tg])
        return torch.sigmoid(F.linear(ctx["hs"][tg][:, :-1].reshape(-1, D).to(XDEV).float(), W)) + b
    return XR[n][str(tg)](*xin(n, tg))


def xtok_step(a):
    for n in XTRAINED:
        if XAT[n] != a:
            continue
        for tg in XTOK_TARGETS:
            sel, wn = xtarget(tg)
            tgt = torch.zeros((sel.shape[0], NE), device=XDEV).scatter_(1, sel, 0.5 / K).scatter_add_(1, sel, 0.5 * wn)
            with torch.enable_grad():
                z = xscores(n, tg)
                loss = F.kl_div(F.log_softmax(z, dim=-1), tgt, reduction="batchmean") / NA
                loss.backward()
            o = XOPT[n][str(tg)]
            o.step()
            o.zero_grad(set_to_none=True)
            hit = torch.zeros((sel.shape[0], NE), dtype=torch.bool, device=XDEV).scatter_(1, sel, True)
            xa = ctx["xacc"][n]
            xa[0] += loss.detach()
            xa[1] += hit.gather(1, z.detach().topk(K, dim=-1).indices).float().mean() / len(XTOK_TARGETS)


def xtok_recall(a):
    for n in XNAMES:
        if XAT[n] != a:
            continue
        r = ctx["xrec"][n]
        for i_t, tg in enumerate(XTOK_TARGETS):
            top = xscores(n, tg).topk(max(K_LIST), dim=-1).indices
            sel, wn = xtarget(tg)
            for i, m in enumerate(K_LIST):
                h_ = (sel[:, :, None] == top[:, None, :m]).any(-1)
                r[i_t, i, 0] += h_.float().mean(-1).sum()
                r[i_t, i, 1] += (wn * h_).sum()
                r[i_t, i, 2] += sel.shape[0]


def summarize_x(r):
    """r [targets, len(K_LIST), 3] -> per target and pooled (targets 0-5, 6-11, all) recall@m by count and by weight"""
    res = {"targets": XTOK_TARGETS, "by_target": {}}
    for i, m in enumerate(K_LIST):
        res["by_target"][f"r{m}"] = [round(float(r[j, i, 0] / r[j, i, 2]), 4) for j in range(len(XTOK_TARGETS))]
        res["by_target"][f"w{m}"] = [round(float(r[j, i, 1] / r[j, i, 2]), 4) for j in range(len(XTOK_TARGETS))]
    for g, sel_ in (("a0_5", [j for j, t in enumerate(XTOK_TARGETS) if t < 6]), ("a6_11", [j for j, t in enumerate(XTOK_TARGETS) if t >= 6]),
                    ("all", list(range(len(XTOK_TARGETS))))):
        if sel_:
            nn_ = r[sel_, 0, 2].sum()
            res[g] = {**{f"r{m}": round(float(r[sel_, i, 0].sum() / nn_), 5) for i, m in enumerate(K_LIST)},
                      **{f"w{m}": round(float(r[sel_, i, 1].sum() / nn_), 5) for i, m in enumerate(K_LIST)}}
    return res


def release_select(blk, logits, avail):
    """the released selection among the available experts (all available: bit-identical to Inkling2LoopTopKRouter)"""
    g = blk.gate
    scores = g.score_fn(logits)
    sel = torch.topk((scores + g.e_score_correction_bias).masked_fill(~avail, float("-inf")), g.top_k, dim=-1, sorted=False).indices
    w = scores.gather(1, sel)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
    return sel, w * g.routed_scaling_factor


COMM_DEV = torch.device("cuda:0") if N_GPU else torch.device("cpu")  # every collective runs on the replica's first GPU


def dp_launch(n, r):
    """router r of variant n has its full gradient for this batch: flatten it onto COMM_DEV and start the all-reduce
    (overlaps with the rest of the forward); without replicas (PROFILE) nothing is reduced"""
    ps = list(ROUT[n][r].parameters())
    flat = torch.cat([p.grad.reshape(-1).to(COMM_DEV) for p in ps])
    for p in ps:  # the flat copy is the gradient from here on (no second copy held through the forward)
        p.grad = None
    h = dist.all_reduce(flat, async_op=True) if ctx.get("reduce") else None
    return n, r, ps, flat, h


def dp_finish(step=True):
    """wait for the reductions, write the replica mean back into the gradients, one optimizer step per router"""
    for n, r, ps, flat, h in ctx["pending"]:
        if h is not None:
            h.wait()
            flat.div_(DP)
        if step:
            i = 0
            for p in ps:
                k = p.numel()
                p.grad = flat[i : i + k].view_as(p).to(p.device)
                i += k
            OPT[n][r].step()
        OPT[n][r].zero_grad(set_to_none=True)
    ctx["pending"] = []


def acc_finish(step=True):
    """after the INK_ACCUM micro-batches of a step: mean gradient, one optimizer step per router"""
    for n, r in ctx["pending_acc"]:
        if step:
            for p in ROUT[n][r].parameters():
                p.grad.div_(ACCUM)
            OPT[n][r].step()
        OPT[n][r].zero_grad(set_to_none=True)
    ctx["pending_acc"] = {}


OBJ_CAP = max(K, int(OBJ_CACHE_GB * 1e9 * 0.8 // REC_NVFP4) // max(1, sum(f == "nvfp4" for f in LAYER_FMT)))


def ink_lru_absent(sel, B, T):
    """objective c: [B*T, K] float, 1 if the released pick is NOT among the OBJ_CAP most recently picked distinct experts of
    this application before token t (per window; an approximation of the engine's per-physical-layer pool share)"""
    dev = sel.device
    s3 = sel.view(B, T, K)
    tt = torch.arange(T, device=dev, dtype=torch.float32)[None, :, None].expand(B, T, K)
    mark = torch.full((B, T, NE), -1.0, device=dev).scatter_(2, s3, tt)
    last = torch.cat([torch.full_like(mark[:, :1], -1.0), mark.cummax(dim=1).values[:, :-1]], dim=1)
    key = last + torch.arange(NE, device=dev, dtype=torch.float32) / NE
    held = (key >= key.topk(min(OBJ_CAP, NE), dim=-1).values[..., -1:]) & (last >= 0)
    return (~held.gather(2, s3)).float().view(B * T, K)


def loop_deferred(a, rule):
    """at pass 2 of a looped layer: loopk2's pass-0 target of the same layer (tg = a - 2 NLOOP)"""
    tg = a - (P - 1) * NLOOP
    sel, wn = ctx["picks"][tg]
    for n in TRAINED if rule == "train" else NAMES:
        if not deferred(n, tg):
            continue
        dev = RDEV[n]
        if rule == "train":
            tgt = torch.zeros((sel.shape[0], NE), device=sel.device).scatter_(1, sel, 0.5 / K).scatter_add_(1, sel, 0.5 * wn)
            with torch.enable_grad():
                z = scores_of(n, tg)
                loss = F.kl_div(F.log_softmax(z, dim=-1), tgt.to(dev), reduction="batchmean") / NA
                loss.backward()
            o = OPT[n][str(RID[n][tg])]
            o.step()
            o.zero_grad(set_to_none=True)
            hit = torch.zeros((sel.shape[0], NE), dtype=torch.bool, device=dev).scatter_(1, sel.to(dev), True)
            acc = ctx["acc"][n]
            acc[0] += loss.detach()
            acc[1] += hit.gather(1, z.detach().topk(K, dim=-1).indices).float().mean()
        else:
            top = scores_of(n, tg).topk(max(K_LIST), dim=-1).indices
            s_, w_ = sel.to(dev), wn.to(dev)
            r = ctx["rec"][n]
            for i, m in enumerate(K_LIST):
                h_ = (s_[:, :, None] == top[:, None, :m]).any(-1)
                r[tg, i, 0] += h_.float().mean(-1).sum()
                r[tg, i, 1] += (w_ * h_).sum()
                r[tg, i, 2] += sel.shape[0]


LSTAT = {}


def loop_stat(a, L, blk, logits, sel, wn, B, T):
    """per looped layer: how its three passes (and adjacent tokens) share experts; the free aligned baselines' recall"""
    if APP_PASS[a] < 0:
        return
    g = blk.gate
    bz = g.score_fn(logits) + g.e_score_correction_bias
    ctx["ls"].setdefault(L, {})[APP_PASS[a]] = (sel.view(B, T, K), wn.view(B, T, K), bz.view(B, T, NE))
    if APP_PASS[a] != P - 1:
        return
    S = ctx["ls"].pop(L)
    st = LSTAT.setdefault(L, {})

    def add(k_, v_, n_):
        q = st.setdefault(k_, [0.0, 0.0])
        q[0] += float(v_)
        q[1] += float(n_)

    def overlap(s1, s2, w2):  # share of s2's picks (and of its weight) also in s1, per token
        inn = (s2[..., :, None] == s1[..., None, :]).any(-1)
        return inn.float().mean(-1).sum(), (w2 * inn).sum()

    ntok = B * T
    for p_, q_ in ((0, 1), (1, 2), (0, 2)):
        c_, w_ = overlap(S[p_][0], S[q_][0], S[q_][1])
        add(f"overlap_p{p_}p{q_}_count", c_, ntok)
        add(f"overlap_p{p_}p{q_}_weight", w_, ntok)
    allp = torch.cat([S[p_][0] for p_ in range(P)], -1)  # [B, T, 3K]
    oh = torch.zeros((B, T, NE), dtype=torch.bool, device=allp.device).scatter_(2, allp, True)
    add("union_3passes", oh.sum(-1).float().sum(), ntok)
    oh2 = oh[:, 1:] | oh[:, :-1]
    add("union_3passes_2tokens", oh2.sum(-1).float().sum(), B * (T - 1))
    for p_ in range(P):
        c_, w_ = overlap(S[p_][0][:, :-1], S[p_][0][:, 1:], S[p_][1][:, 1:])
        add(f"adjacent_tokens_p{p_}_count", c_, B * (T - 1))
        add(f"adjacent_tokens_p{p_}_weight", w_, B * (T - 1))
    for m in K_LIST:  # free aligned baselines: pass p's released ranking names pass p+1; previous token's pass 2 names pass 0
        for p_, q_ in ((0, 1), (1, 2)):
            top = S[p_][2].topk(m, dim=-1).indices
            c_, w_ = overlap(top, S[q_][0], S[q_][1])
            add(f"free_p{p_}to_p{q_}_r{m}", c_, ntok)
            add(f"free_p{p_}to_p{q_}_w{m}", w_, ntok)
        top = S[P - 1][2][:, :-1].topk(m, dim=-1).indices
        c_, w_ = overlap(top, S[0][0][:, 1:], S[0][1][:, 1:])
        add(f"free_prevtok_p{P - 1}to_p0_r{m}", c_, B * (T - 1))
        add(f"free_prevtok_p{P - 1}to_p0_w{m}", w_, B * (T - 1))


def make_fwd(L, blk):
    def fwd(hidden_states):
        B, T, d = hidden_states.shape
        a = ctx["app"]
        ctx["app"] = a + 1
        if APP_LAYER[a] != L:
            raise RuntimeError(f"application order: call {a} reached layer {L}, expected {APP_LAYER[a]}")
        ctx["hs"].append(hidden_states)
        x = hidden_states.reshape(-1, d)
        logits, w, sel = blk.gate(x)  # Inkling2LoopTopKRouter: fp32 logits, sigmoid, top-8 of score + bias, renormalised x 8
        wn = w / w.sum(-1, keepdim=True)
        ctx["picks"][a] = (sel, wn)
        if LOOP_ANY:
            ctx["lgt"][a] = logits.float()
        rule = ctx["rule"]
        if rule == "lstat":
            loop_stat(a, L, blk, logits, sel, wn, B, T)
        if rule == "train":
            tgt = torch.zeros((x.shape[0], NE), device=x.device).scatter_(1, sel, 0.5 / K).scatter_add_(1, sel, 0.5 * wn)
            if LINC:  # objective c: the same target restricted to the picks absent from a simulated cache, renormalised
                ab = ink_lru_absent(sel, B, T)
                tgc = torch.zeros((x.shape[0], NE), device=x.device).scatter_(1, sel, (0.5 / K + 0.5 * wn) * ab)
                smc = tgc.sum(-1, keepdim=True)
                tgc, valc = tgc / smc.clamp_min(1e-12), (smc[:, 0] > 0).float()
            hit = torch.zeros((x.shape[0], NE), dtype=torch.bool, device=x.device).scatter_(1, sel, True)
            with torch.enable_grad():
                for n in TRAINED:
                    if deferred(n, a):
                        continue
                    dev = RDEV[n]
                    z = scores_of(n, a)
                    if VARS[n].get("obj") == "c":
                        lq = F.log_softmax(z, dim=-1)
                        tc_, vc_ = on_dev(dev, ("tgc", a), tgc), on_dev(dev, ("valc", a), valc)
                        loss = ((torch.xlogy(tc_, tc_) - tc_ * lq).sum(-1) * vc_).sum() / vc_.sum().clamp_min(1) / NA
                    elif TOOL_MODE:  # R2VARS / TWVARS: per-position weights (tool-weighted variants / controls)
                        klr = F.kl_div(F.log_softmax(z, dim=-1), on_dev(dev, ("tgt", a), tgt), reduction="none").sum(-1)
                        loss = (klr * row_w(dev, n, a)).sum() / klr.shape[0] / NA
                    else:
                        loss = F.kl_div(F.log_softmax(z, dim=-1), on_dev(dev, ("tgt", a), tgt), reduction="batchmean") / NA
                    loss.backward()
                    r = str(RID[n][a])
                    if LAST_APP[n][RID[n][a]] == a and ctx.get("defer") and ACCUM > 1:  # micro-batches: grads accumulate in .grad
                        ctx["pending_acc"][(n, r)] = None
                    elif LAST_APP[n][RID[n][a]] == a and ctx.get("defer"):  # replicas / profile: reduce now, step after the forward
                        ctx["pending"].append(dp_launch(n, r))
                    elif LAST_APP[n][RID[n][a]] == a:  # shared routers: after their last pass (gradients of all 3 summed)
                        o = OPT[n][r]
                        o.step()
                        o.zero_grad(set_to_none=True)
                    acc = ctx["acc"][n]
                    acc[0] += loss.detach()
                    acc[1] += on_dev(dev, ("hit", a), hit).gather(1, z.detach().topk(K, dim=-1).indices).float().mean()
            if XTOK:
                xtok_step(a)
            if LOOP_ANY and APP_PASS[a] == P - 1:
                loop_deferred(a, "train")
        elif rule == "recall":
            if LOOP_ANY and APP_PASS[a] == P - 1:
                loop_deferred(a, "recall")
            for n in NAMES:
                if deferred(n, a):
                    continue
                dev = RDEV[n]
                top = scores_of(n, a).topk(max(K_LIST), dim=-1).indices
                s_, w_ = on_dev(dev, ("sel", a), sel), on_dev(dev, ("wn", a), wn)
                r = ctx["rec"][n]
                for i, m in enumerate(K_LIST):
                    h_ = (s_[:, :, None] == top[:, None, :m]).any(-1)
                    r[a, i, 0] += h_.float().mean(-1).sum()
                    r[a, i, 1] += (w_ * h_).sum()
                    r[a, i, 2] += x.shape[0]
            if XTOK:
                xtok_recall(a)
        elif rule == "probe":
            pr = ctx["probe"]
            pr["sel"].append(sel.detach().cpu())
            pr["in"].append(hidden_states.detach())
            pr["order"].append(L)
            hit = torch.zeros((x.shape[0], NE), dtype=torch.bool, device=x.device).scatter_(1, sel, True)
            for n in NAMES:
                if deferred(n, a):
                    continue
                z = scores_of(n, a)
                pr["recall"].setdefault(n, []).append(float(hit.gather(1, z.topk(K, dim=-1).indices.to(hit.device)).float().mean()))
                if n in TRAINED and a in (0, VARS[n]["k"], LS + NLOOP, NA - 1):
                    pr["width"][f"{n}_a{a}"] = int(ROUT[n][str(RID[n][a])].lin.in_features)
        elif rule == "route":
            names = scores_of(ctx["var"], a).topk(ctx["m"], dim=-1).indices
            ctx["names_new"][a] = names.to(x.device).view(B, T, -1)
            if ctx["it"] > 0:
                av = cache_at(a, B, T).to(x.device)
                hm = av.gather(1, sel)
                ctx["acc"][a] += torch.stack([(wn * hm).sum(), hm.float().sum(), torch.tensor(float(x.shape[0]), device=x.device)]).to(ctx["acc"].device)
                sel, w = release_select(blk, logits, av)
        final = blk.experts(x, sel, w)  # the released experts (bf16, dequantised at load)
        gc_feats(a)
        return final.reshape(B, T, d)

    return fwd


ORIG_FWD = [blk.forward for blk in blocks]
for L, blk in enumerate(blocks):
    blk.forward = make_fwd(L, blk)


def lm_logits(hs):
    return model.logit_softcap(model.lm_head(hs).float())  # Inkling2LoopForCausalLM: lm_head(...).float(), 30 tanh(x / 30)


@torch.no_grad()
def nll(data, batch=EVAL_BATCH):
    tot, n = torch.zeros((), dtype=torch.float64, device=model.lm_head.weight.device), 0
    for i in range(0, len(data), batch):
        x = data[i : i + batch].long().to(IN_DEV)
        hs = model.model(input_ids=x, use_cache=False).last_hidden_state
        tot += chunk_ce(hs, x)
        n += x.shape[0] * (x.shape[1] - 1)
    return float(tot) / n


def chunk_ce(hs, x):
    hs, y = hs[:, :-1].reshape(-1, hs.shape[-1]), x[:, 1:].reshape(-1).to(hs.device)
    tot = torch.zeros((), dtype=torch.float64, device=hs.device)
    for j in range(0, len(y), 1024):
        tot += F.cross_entropy(lm_logits(hs[j : j + 1024]), y[j : j + 1024], reduction="sum").double()
    return tot.to(model.lm_head.weight.device)


def gpu_mem():
    return {f"cuda:{i}": {"alloc_gb": round(torch.cuda.memory_allocated(i) / 2**30, 1), "peak_gb": round(torch.cuda.max_memory_allocated(i) / 2**30, 1),
                          "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)} for i in range(N_GPU)}


out = {"repo": REPO, "revision": REVISION, "run": RUN, "smoke": SMOKE, "tiny": TINY, "data_cfg": DCFG, "data": DATA_META, "seq": SEQ, "batch": BATCH,
       "lr": LR, "warmup": WARMUP, "train_tokens_target": TRAIN_TOKENS,
       "loss": "KL(pi || softmax(z)) per application, batchmean / n_apps; pi = 0.5 uniform over the released top-8 + 0.5 its renormalised weights",
       "tf32": TF32, "variants": VAR_INFO, "memory_plan": PLAN, "record_bytes_by_layer": REC, "layer_format": LAYER_FMT, "k": K, "n_experts": NE,
       "n_layers": NL, "n_apps": NA, "app_layer": APP_LAYER, "app_pass": APP_PASS, "loop": [LS, LE, P], "dequant": DEQ,
       "torch": torch.__version__, "transformers": __import__("transformers").__version__,
       "gpu": [torch.cuda.get_device_name(i) for i in range(N_GPU)] or ["cpu"], "jobs": []}
if DATA_DIR:
    out["data_dir"] = DATA_DIR
RES = os.path.join(RUN_DIR, "results.json")
if os.path.exists(RES):
    try:
        old = json.load(open(RES))
        if old.get("data_cfg") == DCFG and list(old.get("variants", {})) == NAMES:
            for k_ in ("probe", "ref", "closed_loop", "curve", "heldout_final", "training", "grid_vars", "jobs", "loop_stats"):
                if k_ in old:
                    out[k_] = old[k_]
    except Exception as e:  # noqa: BLE001
        log("RESULTS_UNREADABLE", error=repr(e)[:200])
out.setdefault("closed_loop", [])
out["jobs"].append({"job": E("JOB_ID"), "restart": E("RESTART_COUNT", "0"), "node": os.uname().nodename, "gpu": out["gpu"], "start": time.strftime("%Y-%m-%d %H:%M:%S")})


def save():
    if not MAIN:
        return
    json.dump(out, open(RES + ".tmp", "w"))
    os.replace(RES + ".tmp", RES)
    if OUT_COPY and not TINY:
        try:
            os.makedirs(os.path.dirname(OUT_COPY), exist_ok=True)
            shutil.copy(RES, OUT_COPY)
        except Exception as e:  # noqa: BLE001
            log("OUT_COPY_FAIL", error=repr(e)[:200])


# the PR's real-model integration test (tests/models/inkling2_loop/test_modeling_inkling2_loop.py, Inkling2LoopIntegrationTest:
# sglang on one B200, experts dequantised to bf16): first-step logits[:5] (atol 1.5) and the greedy completion
REF_PROMPT = "Explain in one sentence why the sky is usually blue."
REF_LOGITS5 = [-12.755270957946777, -11.535194396972656, -16.171504974365234, -17.790428161621094, -19.750545501708984]
REF_COMPLETION = ("<|message_model|><|content_thinking|>The user asks for one sentence explanation why sky is usually blue. Need answer "
                  "concise. Need ensure accuracy: Rayleigh scattering: shorter blue")


@torch.no_grad()
def run_probe():
    """a few tokens: the application order is the loop's, the block's input is post_attention_layernorm's output, the
    released gate's top-8 equals ours, the replaced forward reproduces the released logits exactly, a known sentence,
    the PR's reference completion, untrained recall, memory"""
    rec = {"gpu_mem_after_load": gpu_mem() if N_GPU else None, "layer_device": sorted({str(d) for d in MDEV}), "router_devices": sorted(set(RDEV.values()))}
    x = EVALS[PARTS[0]][0, :32].long().unsqueeze(0).to(IN_DEV)
    gate_sel, ln_out = [], []
    for L, blk in enumerate(blocks):
        blk.forward = ORIG_FWD[L]
    hooks = [b.gate.register_forward_hook(lambda m, i, o: gate_sel.append(o[2].detach().cpu())) for b in blocks]
    ctx["rule"] = "orig"
    ref = lm_logits(model.model(input_ids=x, use_cache=False).last_hidden_state)
    for h in hooks:
        h.remove()
    for L, blk in enumerate(blocks):
        blk.forward = make_fwd(L, blk)
    hooks = [layer.post_attention_layernorm.register_forward_hook(lambda m, i, o: ln_out.append(o.detach())) for layer in LAYERS]
    ctx["rule"], ctx["probe"] = "probe", {"sel": [], "in": [], "order": [], "recall": {}, "width": {}}
    lg = lm_logits(model.model(input_ids=x, use_cache=False).last_hidden_state)
    for h in hooks:
        h.remove()
    p = ctx["probe"]
    ctx["rule"] = "orig"
    rec["application_order_ok"] = p["order"] == APP_LAYER
    rec["n_applications"] = len(p["order"])
    rec["hook_identity"] = {
        "applications_eq_loop_order": p["order"] == APP_LAYER,
        "post_attention_layernorm_out_eq_block_in": len(ln_out) == len(p["in"]) == NA and all(torch.equal(a.to(b.dtype), b) for a, b in zip(ln_out, p["in"])),
        "released_gate_topk_eq_ours": len(gate_sel) == NA and all(torch.equal(a.sort(-1).values, b.sort(-1).values) for a, b in zip(gate_sel, p["sel"]))}
    rec["passes_differ"] = {f"L{L}": [round(float((p["sel"][app_of(L, q)].sort(-1).values[:, :, None] == p["sel"][app_of(L, q + 1)].sort(-1).values[:, None, :]).any(-1).float().mean()), 3)
                                      for q in range(P - 1)] for L in (LS, LE - 1)}  # share of pass q's picks also picked in pass q+1
    rec["replaced_vs_released_logits_max_abs"] = float((lg - ref).abs().max())
    rec["router_input_width"] = p["width"]
    rec["untrained_router_recall"] = {n: round(float(np.mean(r)), 4) for n, r in p["recall"].items()}
    rec["chance_recall"] = round(K / NE, 4)
    if not TINY:
        s = tok("The capital of France is", return_tensors="pt", add_special_tokens=False).input_ids.to(IN_DEV)
        rec["known_sentence_top5"] = [tok.decode([t]) for t in lm_logits(model.model(input_ids=s, use_cache=False).last_hidden_state)[0, -1].topk(5).indices.tolist()]
        sent = "The quick brown fox jumps over the lazy dog. Water boils at 100 degrees Celsius at sea level."
        ids = tok(sent, return_tensors="pt", add_special_tokens=False).input_ids.to(IN_DEV)
        lg2 = lm_logits(model.model(input_ids=ids, use_cache=False).last_hidden_state)[0, :-1]
        rec["known_sentence_loss"] = float(F.cross_entropy(lg2, ids[0, 1:].to(lg2.device)))
        prompt = tok.apply_chat_template([{"role": "user", "content": REF_PROMPT}], tokenize=False, reasoning_effort="none")
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(IN_DEV)
        gen, first = [], None
        for _ in range(int(E("REF_TOKENS", "24"))):  # greedy, full recompute (no cache)
            lgt = lm_logits(model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1:])[0, -1]
            if first is None:
                first = lgt[:5].tolist()
            nxt = int(lgt.argmax())
            gen.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
        comp = tok.decode(gen, skip_special_tokens=False)
        rec["pr_reference"] = {"first_logits5": [round(v, 3) for v in first], "expected_logits5": [round(v, 3) for v in REF_LOGITS5],
                               "max_abs_vs_expected": round(max(abs(a - b) for a, b in zip(first, REF_LOGITS5)), 3), "completion": comp,
                               "completion_matches_expected_prefix": REF_COMPLETION.startswith(comp) or comp.startswith(REF_COMPLETION)}
    rec["probe_s"] = round(time.time() - t00)
    rec["gpu_mem_after_probe"] = gpu_mem() if N_GPU else None
    log("PROBE", **rec)
    out["probe"] = rec
    ok = all(rec["hook_identity"].values()) and rec["replaced_vs_released_logits_max_abs"] == 0.0
    if KNOWN_CHECK and (not any("Paris" in t for t in rec["known_sentence_top5"]) or not rec["known_sentence_loss"] < 4.5):
        print("PROBE_FAIL known sentence: wrong forward on this node?", flush=True)
        sys.exit(3)
    if not ok:
        print("PROBE_FAIL hooks/exactness", flush=True)
        sys.exit(4)
    print("PROBE_OK", flush=True)


run_probe()
save()
if PROBE_ONLY:
    sys.exit(0)

GROUPS = {"all": list(range(NA)), "outer": OUTER_APPS, "loop": LOOP_APPS, **{f"pass{p}": [a for a in LOOP_APPS if APP_PASS[a] == p] for p in range(P)}}


def summarize(r, per_app=False):
    """r: [NA, len(K_LIST), 3] (sum of per-token count share, sum of weight share, tokens)"""
    res = {}
    for g, apps in GROUPS.items():
        d = {}
        for i, m in enumerate(K_LIST):
            nn_ = r[apps, i, 2].sum()
            d[f"r{m}"] = round(float(r[apps, i, 0].sum() / nn_), 5)
            d[f"w{m}"] = round(float(r[apps, i, 1].sum() / nn_), 5)
        res[g] = d
    if per_app:
        i12 = K_LIST.index(12)
        res["by_app_r12"] = [round(float(r[a, i12, 0] / r[a, i12, 2]), 4) for a in range(NA)]
        res["by_app_w12"] = [round(float(r[a, i12, 1] / r[a, i12, 2]), 4) for a in range(NA)]
    return res


@torch.no_grad()
def heldout_recall(n_windows, batch=RECALL_BATCH or BATCH, per_app=False):
    res = {n: {} for n in NAMES}
    for d, data in EVALS.items():
        ctx["rule"] = "recall"
        ctx["rec"] = {n: torch.zeros((NA, len(K_LIST), 3), dtype=torch.float64, device=RDEV[n]) for n in NAMES}
        if XTOK:
            ctx["xrec"] = {n: torch.zeros((len(XTOK_TARGETS), len(K_LIST), 3), dtype=torch.float64, device=XDEV) for n in XNAMES}
        for i in range(0, min(n_windows, len(data)), batch):
            model.model(input_ids=data[i : min(i + batch, n_windows)].long().to(IN_DEV), use_cache=False)
        ctx["rule"] = "orig"
        for n in NAMES:
            res[n][d] = summarize(ctx["rec"][n].cpu().numpy(), per_app)
        if XTOK:
            for n in XNAMES:
                XRES_LAST.setdefault(n, {})[d] = summarize_x(ctx["xrec"][n].cpu().numpy())
    return res


XRES_LAST = {}  # the xtok part of the last heldout_recall: {variant: {domain: summarize_x}}


def xres_mean(xr):
    """pooled groups averaged over the domains (equal weight), every m"""
    return {n: {g: {k: round(float(np.mean([xr[n][d][g][k] for d in xr[n]])), 4) for k in xr[n][next(iter(xr[n]))][g]}
                for g in ("a0_5", "a6_11", "all") if g in xr[n][next(iter(xr[n]))]} for n in xr}


# ---------------------------------------------------------------- reference losses (released bf16)
REF_KEY = {"windows": GRID_WINDOWS, "batch": EVAL_BATCH, "exact_amax": EXACT_AMAX}
if MAIN and out.get("ref", {}).get("key") != REF_KEY:
    t0 = time.time()
    ctx["rule"] = "orig"
    out["ref"] = {"key": REF_KEY, "loss": {d: nll(v[:GRID_WINDOWS]) for d, v in EVALS.items()}, "s": None}
    out["ref"]["s"] = round(time.time() - t0)
    save()
if MAIN:
    log("REF", **out["ref"])


def sync():
    if N_GPU:
        for i in range(N_GPU):
            torch.cuda.synchronize(i)


@torch.no_grad()
def run_profile():
    """wall time of one replica's share of a step: model only (released routing, no hooks' work) vs the training forward
    (router forward + backward, gradients discarded, no optimizer step, so the recipe is untouched), then the top CUDA ops"""
    make_opts()
    bl = BATCH // DP // ACCUM
    x = TRAIN[:bl].long().to(IN_DEV)
    res = {"seqs": bl, "tokens": int(x.numel())}
    for rule in ("orig", "train", "orig", "train"):
        ctx["acc"] = {n: [torch.zeros((), device=RDEV[n]), torch.zeros((), device=RDEV[n])] for n in TRAINED}
        ctx.update(rule=rule, defer=True, pending=[], pending_acc={})
        sync()
        t0 = time.time()
        model.model(input_ids=x, use_cache=False)
        ctx["rule"] = "orig"
        dp_finish(step=False)
        acc_finish(step=False)
        sync()
        res.setdefault(rule + "_s", []).append(round(time.time() - t0, 3))
    from torch.profiler import ProfilerActivity, profile
    for rule in ("orig", "train"):
        ctx.update(rule=rule, defer=True, pending=[], pending_acc={})
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            model.model(input_ids=x, use_cache=False)
            ctx["rule"] = "orig"
            dp_finish(step=False)
            acc_finish(step=False)
            sync()
        print(f"PROFILE_TABLE {rule}\n" + prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=60), flush=True)
    ctx.update(rule="orig", defer=False, pending=[])
    res["model_tok_per_s_per_replica"] = round(res["tokens"] / min(res["orig_s"]))
    res["train_tok_per_s_per_replica"] = round(res["tokens"] / min(res["train_s"]))
    res["gpu_mem"] = gpu_mem()
    log("PROFILE", **res)
    OPT.clear()


if PROFILE and MAIN:
    run_profile()

# ---------------------------------------------------------------- loop statistics (LOOPSTATS)
@torch.no_grad()
def run_loop_stats():
    LSTAT.clear()
    per_dom = {}
    for d, data in EVALS.items():
        before = {L: {k_: list(v_) for k_, v_ in st.items()} for L, st in LSTAT.items()}
        ctx["rule"] = "lstat"
        for i in range(0, min(GRID_WINDOWS, len(data)), EVAL_BATCH):
            model.model(input_ids=data[i : min(i + EVAL_BATCH, GRID_WINDOWS)].long().to(IN_DEV), use_cache=False)
        ctx["rule"] = "orig"
        per_dom[d] = {k_: round(float(np.mean([(LSTAT[L][k_][0] - before.get(L, {}).get(k_, [0, 0])[0]) / max(1e-9, LSTAT[L][k_][1] - before.get(L, {}).get(k_, [0, 0])[1])
                                               for L in LSTAT])), 4) for k_ in next(iter(LSTAT.values()))}
    by_layer = {str(L): {k_: round(v_[0] / v_[1], 4) for k_, v_ in st.items()} for L, st in sorted(LSTAT.items())}
    mean = {k_: round(float(np.mean([per_dom[d][k_] for d in per_dom])), 4) for k_ in next(iter(per_dom.values()))}
    out["loop_stats"] = {"windows": GRID_WINDOWS, "mean_over_domains_and_layers": mean, "by_domain": per_dom, "by_layer_all_domains": by_layer}
    save()
    log("LOOP_STATS", **mean)


if LOOPSTATS and "loop_stats" not in out:
    run_loop_stats()

# ---------------------------------------------------------------- training
steps = len(TRAIN) // BATCH
if STEPS_CAP:
    steps = min(steps, STEPS_CAP)
if TOOL_MODE:
    try:
        import r2_tools  # noqa: E402  (the tool-call masks of the tool-weighted study)
    except ImportError:
        raise SystemExit("TWVARS / TOOL_EXTRA need the tool-call mask module r2_tools.py, which is not part of this repository")

    TC_OPEN = [tok.convert_tokens_to_ids(s_) for s_ in ("<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>")]
    TC_CLOSE = [tok.convert_tokens_to_ids("<|end_message|>")]
    assert all(isinstance(t_, int) for t_ in TC_OPEN + TC_CLOSE) and len(set(TC_OPEN + TC_CLOSE)) == 3, (TC_OPEN, TC_CLOSE)

    def tool_masks(ids):  # <|end_message|> also ends text messages: no cut-at-start spans here
        return r2_tools.tool_masks(ids, TC_OPEN, TC_CLOSE, TOOL_LONG, cut_start=False)
TRAIN_USE, XFLAG, out_tool_train = TRAIN, None, None
if TOOL_MODE and not LOAD_NPZ_DIR:
    # TWVARS / TOOL_EXTRA (as router_qwen3_5_moe.py): the base windows + TOOL_EXTRA unused agent windows with the most tool-call tokens, shuffled (seed + 1)
    base_n = steps * BATCH
    TRAIN_USE, XFLAG = TRAIN[:base_n], torch.zeros(base_n, dtype=torch.bool)
    out_tool_train = {"base_windows": base_n, "base_tool_tokens": int(tool_masks(TRAIN[:base_n])[0].sum())}
    if TOOL_EXTRA:
        cand = torch.nonzero(TRAIN_PART[base_n:] == PARTS.index("agent"))[:, 0] + base_n
        tm_ = tool_masks(TRAIN[cand])[0].sum(1)
        pick_ = cand[tm_.argsort(descending=True)[:TOOL_EXTRA]]
        TRAIN_USE = torch.cat([TRAIN_USE, TRAIN[pick_]])
        XFLAG = torch.cat([XFLAG, torch.ones(len(pick_), dtype=torch.bool)])
        perm_ = torch.randperm(len(TRAIN_USE), generator=torch.Generator().manual_seed(SEED + 1))
        TRAIN_USE, XFLAG = TRAIN_USE[perm_], XFLAG[perm_]
        out_tool_train.update(extra_windows=len(pick_), extra_candidates=len(cand), extra_tool_tokens=int(tool_masks(TRAIN[pick_])[0].sum()),
                              extra_long_call_tokens=int(tool_masks(TRAIN[pick_])[1].sum()))
    steps = len(TRAIN_USE) // BATCH
    out_tool_train.update(steps=steps, upw=TOOL_UPW, tw_variants=sorted(TW), controls=sorted(n for n in TRAINED if n not in TW))
    log("TOOL_TRAIN", **out_tool_train)
CKPT = os.path.join(RUN_DIR, "ckpt.pt")
TKEY = {"variants": NAMES, "data": DCFG, "lr": LR, "warmup": WARMUP, "steps": steps, "batch": BATCH, "seed": SEED, "exact_amax": EXACT_AMAX}
if TOOL_MODE:
    TKEY["tool"] = {"upw": TOOL_UPW, "extra": TOOL_EXTRA, "long": TOOL_LONG}
if XTOK:
    TKEY["xtok"] = {"variants": XNAMES, "targets": XTOK_TARGETS}
DONE_FLAG = os.path.join(RUN_DIR, "trained.json")


def lr_at(step, rewarm_from):
    base = LR * min(1.0, (step + 1) / max(1, WARMUP)) if step < WARMUP else LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / max(1, steps - WARMUP))))
    if rewarm_from is not None and step - rewarm_from < REWARM:
        base *= (step - rewarm_from + 1) / REWARM
    return base


def save_ckpt(step):
    t0 = time.time()
    blob = {"key": TKEY, "step": step, "state": {n: {k: v.detach().cpu() for k, v in ROUT[n].state_dict().items()} for n in TRAINED}, "curve": out.get("curve", [])}
    if CKPT_OPT:
        blob["opt"] = {n: {r: o.state_dict() for r, o in OPT[n].items()} for n in TRAINED}
    if XTOK:
        blob["xstate"] = {n: {k: v.detach().cpu() for k, v in XR[n].state_dict().items()} for n in XTRAINED}
        if CKPT_OPT:
            blob["xopt"] = {n: {r: o.state_dict() for r, o in XOPT[n].items()} for n in XTRAINED}
    torch.save(blob, CKPT + ".tmp")
    os.replace(CKPT + ".tmp", CKPT)
    log("CKPT", step=step, s=round(time.time() - t0), gb=round(os.path.getsize(CKPT) / 1e9, 2))


def load_ckpt():
    if not os.path.exists(CKPT):
        return 0, False
    try:
        blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001
        log("CKPT_UNREADABLE", error=repr(e)[:200])
        return 0, False
    if blob.get("key") != TKEY:
        log("CKPT_OTHER_CONFIG")
        return 0, False
    for n in TRAINED:
        ROUT[n].load_state_dict(blob["state"][n])
    has_opt = "opt" in blob
    if has_opt:
        for n in TRAINED:
            for r, s in blob["opt"][n].items():
                OPT[n][r].load_state_dict(s)
    if XTOK:
        for n in XTRAINED:
            XR[n].load_state_dict(blob["xstate"][n])
            if has_opt:
                for r, s in blob["xopt"][n].items():
                    XOPT[n][r].load_state_dict(s)
    out["curve"] = blob.get("curve", [])
    log("RESUMED", step=blob["step"], adam_state=has_opt)
    return blob["step"], has_opt


def mean_of(e, key, group="all"):
    return float(np.mean([e["heldout"][n][d][group][key] for n in NAMES for d in EVALS]))


def plateau():
    c = [e for e in out.get("curve", []) if "heldout" in e]
    if PLATEAU_TOL <= 0 or len(c) <= PLATEAU_EVALS or c[-1]["tokens"] < MIN_TOKENS:
        return False
    return mean_of(c[-1], "r12") - mean_of(c[-1 - PLATEAU_EVALS], "r12") < PLATEAU_TOL


trained_now = False
if LOAD_NPZ_DIR:  # routers trained elsewhere (another run's exports): no training here
    for n in TRAINED:  # LOAD_NPZ_DIR may name several export dirs (space separated): the first holding the variant
        z_ = np.load(next(os.path.join(d_, f"ink_router_{n}.npz") for d_ in LOAD_NPZ_DIR.split() if os.path.exists(os.path.join(d_, f"ink_router_{n}.npz"))))
        assert str(z_["__feats__"]) == VARS[n].get("r2feats", VARS[n]["feats"]) and int(z_["__lag__"]) == VARS[n]["k"] and int(z_["__hidden__"]) == VARS[n]["H"], n
        sd = {k: torch.from_numpy(z_[k]) for k in z_.files if not k.startswith("__")}
        ROUT[n].load_state_dict({k: v for k, v in sd.items()}, strict=True)
    out["loaded_npz"] = {"dir": LOAD_NPZ_DIR, "variants": TRAINED}
    log("LOADED_NPZ", dir=LOAD_NPZ_DIR, variants=TRAINED)
elif os.path.exists(DONE_FLAG) and json.load(open(DONE_FLAG)).get("key") == TKEY and os.path.exists(CKPT):
    if not MAIN:
        log("DP_RANK_DONE", rank=DP_RANK, trained_already=True)
        sys.exit(0)
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    for n in TRAINED:
        ROUT[n].load_state_dict(blob["state"][n])
    for n in XTRAINED:
        XR[n].load_state_dict(blob["xstate"][n])
    del blob
    log("TRAINED_ALREADY", ckpt=CKPT)
else:
    trained_now = True
    if DP > 1:
        import datetime
        assert BATCH % DP == 0, (BATCH, DP)
        torch.cuda.set_device(COMM_DEV)
        dist.init_process_group("nccl", rank=DP_RANK, world_size=DP, timeout=datetime.timedelta(seconds=int(E("DP_TIMEOUT_S", "7200"))),
                                device_id=COMM_DEV)
        dist.barrier()
        log("DP_READY", rank=DP_RANK, world=DP, seqs_per_replica=BATCH // DP)
    ctx.update(defer=DP > 1 or ACCUM > 1, reduce=DP > 1, pending=[], pending_acc={})
    if ACCUM > 1:
        log("ACCUM", micro_batches=ACCUM, seqs_per_micro_batch=BATCH // ACCUM)
    make_opts()
    start, had_opt = load_ckpt()
    rewarm = None if (start == 0 or had_opt) else start
    if start == 0:
        out["curve"], out["closed_loop"] = [], []
        out.pop("heldout_final", None)
    tr = out.setdefault("training", {})
    tr.update(steps=steps, tokens_per_step=BATCH * SEQ)
    t0, tok_done, ev_s, logged = time.time(), 0, 0.0, None
    if N_GPU:
        for i in range(N_GPU):
            torch.cuda.reset_peak_memory_stats(i)
    stop = False

    def new_acc():
        if XTOK:
            ctx["xacc"] = {n: [torch.zeros((), device=XDEV), torch.zeros((), device=XDEV)] for n in XTRAINED}
        return {n: [torch.zeros((), device=RDEV[n]), torch.zeros((), device=RDEV[n])] for n in TRAINED}

    ctx["acc"], n_acc = new_acc(), 0
    step = start - 1
    for step in range(start, steps):
        lr = lr_at(step, rewarm)
        for n in TRAINED:
            for o in OPT[n].values():
                for g in o.param_groups:
                    g["lr"] = lr
        xb = TRAIN_USE[step * BATCH : (step + 1) * BATCH]
        if DP > 1:
            xb = xb[DP_RANK * (BATCH // DP) : (DP_RANK + 1) * (BATCH // DP)]
        x = xb.long().to(IN_DEV)
        if TOOL_MODE:  # R2VARS / TWVARS: per-position weights of this batch, flattened [B*T] (one process, no micro-batches)
            assert DP == 1 and ACCUM == 1, "tool weights: one process, no micro-batches"
            ctx["w_tw"] = (1.0 + (TOOL_UPW - 1.0) * tool_masks(xb)[0].float()).reshape(-1).to(IN_DEV)
            ctx["w_ctl"] = (~XFLAG[step * BATCH : (step + 1) * BATCH]).float()[:, None].expand(-1, xb.shape[1]).reshape(-1).to(IN_DEV)
        ctx["rule"] = "train"
        with torch.no_grad():
            if ACCUM > 1:
                for x_ in x.chunk(ACCUM):
                    model.model(input_ids=x_, use_cache=False)
            else:
                model.model(input_ids=x, use_cache=False)
        ctx["rule"] = "orig"
        if ACCUM > 1:
            acc_finish()
        elif ctx["defer"]:
            dp_finish()
        n_acc += ACCUM
        tok_done += x.numel() * DP
        do_eval = (step + 1) % EVAL_EVERY == 0 or step + 1 == steps
        if (step + 1) % LOG_EVERY == 0 or do_eval:
            if DP > 1:  # the train metrics as the mean over the replicas (equal shares of the batch)
                v_ = torch.stack([t.to(COMM_DEV) for n in TRAINED for t in ctx["acc"][n]])
                dist.all_reduce(v_)
                v_ = (v_ / DP).tolist()
                ctx["acc"] = {n: [v_[2 * i], v_[2 * i + 1]] for i, n in enumerate(TRAINED)}
            el = time.time() - t0 - ev_s
            rec = {"step": step + 1, "tokens": (step + 1) * BATCH * SEQ, "lr": lr, "tok_per_s": round(tok_done / max(el, 1e-9)),
                   "train": {n: {"kl_sum": round(float(a[0]) / n_acc, 5), "recall8": round(float(a[1]) / n_acc / NA, 4)} for n, a in ctx["acc"].items()},
                   "eta_h": round((steps - step - 1) * BATCH * SEQ / max(1, tok_done / max(el, 1e-9)) / 3600, 2)}
            if XTOK:
                rec["train_x"] = {n: {"kl_sum": round(float(a[0]) / n_acc, 5), "recall8": round(float(a[1]) / n_acc, 4)} for n, a in ctx["xacc"].items()}
            ctx["acc"], n_acc = new_acc(), 0
            if logged is None and N_GPU:
                rec["gpu_mem"] = gpu_mem()
            logged = True
            if do_eval and MAIN:
                te = time.time()
                rec["heldout"] = heldout_recall(RECALL_WINDOWS)
                if XTOK:
                    rec["heldout_x"] = json.loads(json.dumps(XRES_LAST))
                    rec["heldout_x_mean"] = xres_mean(XRES_LAST)
                rec["heldout_s"] = round(time.time() - te)
                ev_s += time.time() - te
            if MAIN:
                out["curve"].append(rec)
                hm = {}
                if "heldout" in rec:
                    hm = {n: {f"{g}_{m}": round(float(np.mean([rec["heldout"][n][d][g][m] for d in EVALS])), 4) for g, m in
                              (("all", "r8"), ("all", "r12"), ("all", "w12"), ("all", "r16"), ("outer", "r12"), ("loop", "r12"))} for n in NAMES}
                log("STEP", **{k: v for k, v in rec.items() if k not in ("heldout", "heldout_x")}, **({"heldout_mean": hm} if hm else {}))
                save()
            if "heldout" in rec and plateau():
                tr["stopped_on_plateau_at_step"] = step + 1
                log("PLATEAU", step=step + 1)
                stop = True
            if DP > 1 and do_eval:  # rank 0's plateau decision, for every rank
                s_ = torch.tensor([float(stop)], device=COMM_DEV)
                dist.broadcast(s_, 0)
                stop = bool(s_.item())
        if CKPT_EVERY and (step + 1) % CKPT_EVERY == 0 and step + 1 < steps and not stop:
            ts = time.time()
            if MAIN:
                save_ckpt(step + 1)
            ev_s += time.time() - ts
            if STOP_AFTER_STEP and step + 1 >= STOP_AFTER_STEP:
                if DP > 1:
                    dist.barrier()
                log("STOP_AFTER_STEP", step=step + 1)
                save()
                sys.exit(0)
        if stop:
            break
    tr.update(final_step=step + 1, train_s=round(time.time() - t0), mean_tok_per_s=round(tok_done / max(time.time() - t0 - ev_s, 1e-9)),
              gpu_mem_peak=gpu_mem() if N_GPU else None, resumed_from=start, rewarm_from=rewarm, **({"replicas": DP} if DP > 1 else {}))
    if out_tool_train:
        tr["tool_train"] = out_tool_train
    if MAIN and int(E("FINAL_CKPT", "1")):  # FINAL_CKPT=0: no final checkpoint (a full disk); a restart then retrains
        save_ckpt(step + 1)
        json.dump({"key": TKEY, "step": step + 1}, open(DONE_FLAG, "w"))
    save()
    if DP > 1:
        dist.barrier()
        dist.destroy_process_group()
        if not MAIN:
            log("DP_RANK_DONE", rank=DP_RANK, step=step + 1)
            sys.exit(0)
OPT.clear()
if N_GPU:
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- export
EXP_DIR = EXPORT_DIR or os.path.join(RUN_DIR, "export")
os.makedirs(EXP_DIR, exist_ok=True)
exp = [] if LOAD_NPZ_DIR else (TRAINED if EXPORT_VARS == "all" else [n for n in EXPORT_VARS.split() if n in TRAINED])
LAYOUT = ("[emb_norm(embed_tokens output), h_prev@a (MoE-block input at the same application, previous token; 'full' only), "
          "h@a-k (MoE-block input k applications earlier, this token; absent when a < k), pass one-hot [P] (shared looped routers), "
          "previous-pass picks [NE] (pp, pass > 0: K x the released renormalised weights at app a-NLOOP, zero elsewhere)]")
out["export"] = {}
for n in exp:
    v = VARS[n]
    path = os.path.join(EXP_DIR, f"ink_router_{n}.npz")
    if trained_now or not os.path.exists(path):
        arr = {f"{r}.{kk}": t.detach().float().cpu().numpy() for r in ROUT[n] for kk, t in ROUT[n][r].state_dict().items()}
        r2k = {}
        if v.get("r2feats") or v.get("tw"):  # R2VARS / TWVARS: [.. h@a-k, h@a-k-1 (full2*), .., previous-token picks [NE] (*p, after pp)]
            r2k = {"__lag2__": np.array(v.get("lag2", 0) or -1), "__ptok__": np.array(bool(v.get("pt"))), "__depth__": np.array(v.get("depth", 1)),
                   "__tool_weighted__": np.array(bool(v.get("tw")))}
        with open(path + ".tmp", "wb") as fh:
            np.savez(fh, __lag__=np.array(v["k"]), __feats__=np.array(v.get("r2feats", v["feats"])), __hidden__=np.array(v["H"]), __variant__=np.array(n), **r2k,
                     __n_apps__=np.array(NA), __app_layer__=np.array(APP_LAYER), __app_pass__=np.array(APP_PASS),
                     __router_of_app__=np.array(RID[n]), __shared__=np.array(v["shared"]), __pass_onehot__=np.array(v["shared"]),
                     __pp__=np.array(v["pp"]), __loop__=np.array([LS, LE, P]), __input_layout__=np.array(LAYOUT), **arr)
        os.replace(path + ".tmp", path)
        chk = np.load(path)
        r0 = int(chk["__router_of_app__"][0])
        assert str(chk["__feats__"]) == v.get("r2feats", v["feats"]) and int(chk["__lag__"]) == v["k"]
        assert chk[f"{r0}.lin.weight"].shape == (NE, ROUTER_SHAPE[n][r0][0] * D + ROUTER_SHAPE[n][r0][1])
        assert sorted({int(r) for r in chk["__router_of_app__"]}) == sorted(ROUTER_SHAPE[n])
    out["export"][n] = {"path": path, "bytes": os.path.getsize(path), "n_routers": len(ROUTER_SHAPE[n])}
XLAYOUT = {"xemb": "[emb_norm(embed_tokens output of token t+1), h_t@a (token t's MoE-block input at the target application a)]",
           "xtok": "[h_t@A (token t's MoE-block input at the source application A), h_t@a (token t's MoE-block input at the target a)]"}
for n in XTRAINED:  # router id = target application a; names token t+1's experts at a
    path = os.path.join(EXP_DIR, f"ink_router_{n}.npz")
    if trained_now or not os.path.exists(path):
        arr = {f"{r}.{kk}": t.detach().float().cpu().numpy() for r in XR[n] for kk, t in XR[n][r].state_dict().items()}
        fe = "xemb" if n == "xemb" else "xtok"
        with open(path + ".tmp", "wb") as fh:
            np.savez(fh, __lag__=np.array(-1), __feats__=np.array(fe), __hidden__=np.array(HID), __variant__=np.array(n),
                     __source_app__=np.array(XAT[n] if fe == "xtok" else -1), __targets__=np.array(XTOK_TARGETS), __n_apps__=np.array(NA),
                     __app_layer__=np.array(APP_LAYER), __app_pass__=np.array(APP_PASS), __loop__=np.array([LS, LE, P]),
                     __predicts__=np.array("token t+1's released routing at application a"), __input_layout__=np.array(XLAYOUT[fe]), **arr)
        os.replace(path + ".tmp", path)
        chk = np.load(path)
        assert chk[f"{XTOK_TARGETS[0]}.lin.weight"].shape == (NE, 2 * D)
    out["export"][n] = {"path": path, "bytes": os.path.getsize(path), "n_routers": len(XTOK_TARGETS)}
save()
log("EXPORTED", files={n: v["path"] for n, v in out["export"].items()})

if "heldout_final" not in out:
    t0 = time.time()
    out["heldout_final"] = {"windows": HF_WINDOWS or N_HELD, "res": heldout_recall(HF_WINDOWS or N_HELD, EVAL_BATCH, per_app=True)}
    if XTOK:
        out["heldout_final"]["xtok"] = json.loads(json.dumps(XRES_LAST))
        out["heldout_final"]["xtok_mean"] = xres_mean(XRES_LAST)
        log("HELDOUT_FINAL_X", **out["heldout_final"]["xtok_mean"])
    out["heldout_final"]["s"] = round(time.time() - t0)
    save()


# ---------------------------------------------------------------- closed loop
def lru_cache(names, cap):
    """names [R, Ev, m]: expert ids named at each event of one physical layer (cap >= m slots, pure LRU over naming).
    With recency = last naming, the cache after event e is exactly the cap most recently named distinct experts (an
    evicted expert is older than every kept one and returns only when named again; ties inside one event's names: the
    lowest id goes first, as in the sequential walk lru_walk_seq). So: last-named time = cummax over events, then the
    top-cap. -> avail [R, Ev, NE] (in memory at the event, after its names arrived), reads [R, Ev], held [R, Ev]"""
    R, Ev, m = names.shape
    dev = names.device
    assert cap >= m
    tt = torch.arange(Ev, device=dev, dtype=torch.float32)[None, :, None].expand(R, Ev, m)
    mark = torch.full((R, Ev, NE), -1.0, device=dev).scatter_(2, names, tt)
    named = mark >= 0
    last = mark.cummax(dim=1).values
    if cap >= NE:
        avail = last >= 0
    else:
        key = last + torch.arange(NE, device=dev, dtype=torch.float32) / NE  # exact in float32 for Ev < 2^16
        avail = (key >= key.topk(cap, dim=-1).values[..., -1:]) & (last >= 0)
    before = torch.cat([torch.zeros_like(avail[:, :1]), avail[:, :-1]], dim=1)
    return avail, (named & ~before).sum(-1).float(), avail.sum(-1).float()


def lru_walk_seq(names, cap):
    """the sequential LRU walk (the oracle for lru_cache, checked in TINY runs)"""
    R, Ev, m = names.shape
    dev = names.device
    assert cap >= m
    FAR, BIG = -1e18, 1e18
    last = torch.full((R, NE), FAR, dtype=torch.float64, device=dev)
    avail = torch.zeros((R, Ev, NE), dtype=torch.bool, device=dev)
    reads, held, evicted = (torch.zeros(R, dtype=torch.float64, device=dev) for _ in range(3))
    rank = torch.arange(m, device=dev)[None, :]
    tie = torch.arange(NE, device=dev, dtype=torch.float64)[None, :] / NE
    for e in range(Ev):
        nm = torch.zeros((R, NE), dtype=torch.bool, device=dev).scatter_(1, names[:, e], True)
        reads += (nm & ~(last > FAR / 2)).sum(-1)
        last = torch.where(nm, torch.full_like(last, float(e)), last)
        av = last > FAR / 2
        over = (av.sum(-1) - cap).clamp_min(0)
        cand = torch.where(av & ~nm, last + tie, torch.full_like(last, BIG))  # least recently named first, ties to the lowest id
        idx = cand.topk(m, dim=-1, largest=False).indices
        drop = rank < over[:, None]
        last.scatter_(1, idx, torch.where(drop, torch.full_like(idx, FAR, dtype=torch.float64), last.gather(1, idx)))
        av = last > FAR / 2
        avail[:, e] = av
        held += av.sum(-1)
        evicted += over
    return avail, reads, held, evicted


def cache_at(a, B, T):
    """[B*T, NE]: the cache of application a's physical layer at its events of this forward. Outer layers: from this
    forward's names (exact). Looped layers: this forward's names for passes <= p, the previous iteration's for the later
    passes of earlier tokens (the only stale input; Gauss-Seidel on the names)"""
    m, cl, co = ctx["cell"]
    if APP_PASS[a] < 0:
        return lru_cache(ctx["names_new"][a], co)[0].reshape(-1, NE)
    L, p = APP_LAYER[a], APP_PASS[a]
    dev = ctx["names_new"][a].device
    src = [ctx["names_new"][app_of(L, q)] if q <= p else ctx["names_prev"][app_of(L, q)] for q in range(P)]
    ev = torch.stack([s_.to(dev) for s_ in src], 2).reshape(B, T * P, m)  # events t * P + q
    return lru_cache(ev, cl)[0].view(B, T, P, NE)[:, :, p].reshape(-1, NE)


def final_stats(names, B, T, m, cl, co):
    """reads, held experts and evictions of the memory trace of the last iteration's names, per physical layer"""
    def one(x_, cap):
        _, rd, hd = lru_cache(x_, cap)
        ev = (torch.cat([torch.zeros_like(hd[:, :1]), hd[:, :-1]], 1) + rd - hd).sum()
        return float(rd.sum()) / (B * T), float(hd.mean()), float(ev)
    lo = [one(torch.stack([names[app_of(L, q)] for q in range(P)], 2).reshape(B, T * P, m), cl) for L in range(LS, LE)]
    ou = [one(names[a], co) for a in OUTER_APPS]
    return {"reads_tok_loop": np.array([v[0] for v in lo]), "held_loop": np.array([v[1] for v in lo]),
            "reads_tok_outer": np.array([v[0] for v in ou]), "held_outer": np.array([v[1] for v in ou]),
            "evict_tok": sum(v[2] for v in lo + ou) / (B * T)}


def parse_cell(s):
    m, cl, co = (int(v) for v in s.split(":"))
    assert m >= K and cl >= m and co >= m, s
    return m, cl, co


def cell_done(n, cell):
    return any(r["var"] == n and (r["m"], r["c_loop"], r["c_out"]) == cell for r in out["closed_loop"])


STALE_APPS = [a for a in LOOP_APPS if APP_PASS[a] >= 1]  # their names enter earlier passes' caches from the previous iteration


def name_change(a_, b_, apps):
    return float(np.mean([float((a_[a].sort(-1).values != b_[a].sort(-1).values).any(-1).float().mean()) for a in apps]))


@torch.no_grad()
def run_cell(n, cell, tag):
    if cell_done(n, cell):
        return
    m, cl, co = cell
    t0 = time.time()
    r = {"var": n, **{k: VARS[n][k] for k in ("feats", "k", "H", "shared", "pp")}, "m": m, "c_loop": cl, "c_out": co, "tag": tag,
         "windows": GRID_WINDOWS, "iters": CL_ITERS, "domains": {}}
    rec_loop = np.array([REC[L] for L in range(LS, LE)], dtype=np.float64)
    rec_out = np.array([REC[APP_LAYER[a]] for a in OUTER_APPS], dtype=np.float64)
    for d, data in EVALS.items():
        data = data[:GRID_WINDOWS]
        acc = torch.zeros((NA, 3), dtype=torch.float64, device=MDEV[0])
        tot = torch.zeros(CL_ITERS, dtype=torch.float64, device=model.lm_head.weight.device)
        ntok, chg, chg_all, stats = 0, [[] for _ in range(CL_ITERS)], [[] for _ in range(CL_ITERS)], []
        for i in range(0, len(data), EVAL_BATCH):
            x = data[i : i + EVAL_BATCH].long().to(IN_DEV)
            B, T = x.shape
            prev_names = None
            for it in range(CL_ITERS + 1):  # 0: open loop (names only); 1..: substituted, Gauss-Seidel on the names
                ctx.update(rule="route", var=n, m=m, cell=cell, it=it, names_prev=prev_names, names_new={},
                           acc=acc if it == CL_ITERS else torch.zeros((NA, 3), dtype=torch.float64, device=MDEV[0]))
                hs = model.model(input_ids=x, use_cache=False).last_hidden_state
                ctx["rule"] = "orig"
                names = ctx["names_new"]
                if it > 0:
                    tot[it - 1] += chunk_ce(hs, x)
                    chg[it - 1].append(name_change(names, prev_names, STALE_APPS))
                    chg_all[it - 1].append(name_change(names, prev_names, list(range(NA))))
                prev_names = names
            stats.append(final_stats({a: v.to(MDEV[0]) for a, v in prev_names.items()}, B, T, m, cl, co))
            ntok += B * (T - 1)
        losses = [float(v) / ntok for v in tot]
        a = acc.cpu().numpy()
        share = lambda apps, j: float(a[apps, j].sum() / (a[apps, 2].sum() * (K if j == 1 else 1)))  # noqa: E731
        rl = np.mean([s_["reads_tok_loop"] for s_ in stats], 0)
        ro = np.mean([s_["reads_tok_outer"] for s_ in stats], 0)
        hl = np.mean([s_["held_loop"] for s_ in stats], 0)
        ho = np.mean([s_["held_outer"] for s_ in stats], 0)
        mb_l, mb_o = float((rl * rec_loop).sum() / 1e6), float((ro * rec_out).sum() / 1e6)
        r["domains"][d] = {
            "loss": losses[-1], "delta": losses[-1] - out["ref"]["loss"][d], "loss_by_iter": losses,
            "name_change_by_iter": {"stale_inputs": [float(np.mean(c)) for c in chg], "all_apps": [float(np.mean(c)) for c in chg_all]},
            "share_mass": {"all": share(list(range(NA)), 0), "loop": share(LOOP_APPS, 0), "outer": share(OUTER_APPS, 0)},
            "share_count": {"all": share(list(range(NA)), 1), "loop": share(LOOP_APPS, 1), "outer": share(OUTER_APPS, 1)},
            "reads_per_token": {"loop": float(rl.sum()), "outer": float(ro.sum())},
            "mb_per_token": {"loop": mb_l, "outer": mb_o, "total": mb_l + mb_o},
            "held_experts": {"loop": float(hl.sum()), "outer": float(ho.sum())},
            "held_gb": float(((hl * rec_loop).sum() + (ho * rec_out).sum()) / 1e9),
            "evicted_per_token": float(np.mean([s_["evict_tok"] for s_ in stats])),
            "share_mass_by_app": [round(float(a[q, 0] / a[q, 2]), 4) for q in range(NA)]}
    r["s"] = round(time.time() - t0)
    out["closed_loop"].append(r)
    save()
    log("CELL", var=n, m=m, c_loop=cl, c_out=co, tag=tag, s=r["s"],
        **{d: {"delta": round(x["delta"], 4), "mass_loop": round(x["share_mass"]["loop"], 4), "mass_outer": round(x["share_mass"]["outer"], 4),
               "mb_tok": round(x["mb_per_token"]["total"], 1), "loss_it": [round(v, 4) for v in x["loss_by_iter"]],
               "chg": [round(c, 4) for c in x["name_change_by_iter"]["stale_inputs"]]} for d, x in r["domains"].items()})


def mean_delta(n, cell):
    rs = [r for r in out["closed_loop"] if r["var"] == n and (r["m"], r["c_loop"], r["c_out"]) == cell]
    return float(np.mean([x["delta"] for x in rs[0]["domains"].values()])) if rs else float("inf")


if TINY:  # the vectorised cache == the sequential LRU walk; naming every expert must reproduce the released model exactly
    g_ = torch.Generator().manual_seed(3)
    for cap in (K + 2, NE - 3):
        nm_ = torch.stack([torch.stack([torch.randperm(NE, generator=g_)[:K] for _ in range(60)]) for _ in range(5)])
        av1, rd1, hd1 = lru_cache(nm_, cap)
        av2, rd2, hd2, _ = lru_walk_seq(nm_, cap)
        assert torch.equal(av1, av2) and torch.equal(rd1.sum(-1).double(), rd2) and torch.equal(hd1.sum(-1).double(), hd2), cap
    log("TINY_LRU_VECTOR_EQ_SEQUENTIAL", caps=[K + 2, NE - 3], events=60, rows=5)
    zc = (NE, NE, NE)
    run_cell(NAMES[0], zc, "tiny_all_named")
    zr = [r for r in out["closed_loop"] if r["tag"] == "tiny_all_named"][0]
    zd = {d: (x["delta"], x["share_mass"]["all"], x["share_count"]["all"]) for d, x in zr["domains"].items()}
    log("TINY_ALL_NAMED", **zd)
    assert all(v[0] == 0.0 and abs(v[1] - 1.0) < 1e-6 and v[2] == 1.0 for v in zd.values()), zd  # mass: float32 weight sums
base = parse_cell(BASE_CELL)
bvars = NAMES if BASE_VARS == "all" else BASE_VARS.split()
for n in bvars:
    run_cell(n, base, "base")
if GRID_VARS == "auto":
    c1 = sorted([n for n in bvars if n.startswith("full_") and VARS[n]["k"] == GRID_LAG], key=lambda n: mean_delta(n, base))
    rest = sorted([n for n in bvars if n not in c1[:1]], key=lambda n: mean_delta(n, base))
    gv = (c1[:1] + rest)[:GRID_N_AUTO]
elif GRID_VARS.strip() in ("", "none"):
    gv = []
else:
    gv = GRID_VARS.split()
out["grid_vars"] = gv
cells = [parse_cell(c) for c in GRIDX.split()] if GRIDX else \
    [(m, cl, co) for m in GRID_M for cl in GRID_CLOOP for co in GRID_COUT if cl >= m and co >= m]
log("GRID", vars=gv, cells=len(cells), base={n: round(mean_delta(n, base), 4) for n in bvars})
for n in gv:
    for cell in cells:
        run_cell(n, cell, "grid")
out["total_s_last_job"] = round(time.time() - t00)
save()
if SMOKE and int(E("SMOKE_CLEAN", "1")):
    for p_ in (CKPT, DONE_FLAG):
        if os.path.exists(p_):
            os.remove(p_)
print("INK_ROUTER_DONE " + RES, flush=True)
