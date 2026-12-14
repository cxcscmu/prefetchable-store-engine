"""Early routers for Qwen/Qwen4-35B-A3B (qwen4_moe, transformers' Qwen4MoeForCausalLM on the TEXT config).

Trains, by imitation of the frozen model's own routers, the routers that name each layer's experts k layers early, and
exports them as npz (train/export_routers.py turns an export into the weight repository's router container, from which
the engine derives its 8-bit file). One run trains the whole default set in one pass:
  mlp_k1_h512 .. mlp_k4_h512    variants full_k<k>_h512 (the recipe of Qwen3.6-35B-A3B's published routers)
  mlp_k2_h1024, mlp_k4_h1024    variants full_k2_h1024, full_k4_h1024 (larger routers, as Qwen3.8-Flash-Next's)
  linear_k1 .. linear_k4        variants lin_k<k> (the direct path only)
The data mix, losses, schedule, held-out recall and closed-loop evaluation are router_qwen3_5_moe.py's; the model side
is router_qwen4_exp.py's (the same architecture at other sizes).

The model: 40 decoder layers (3 Gated DeltaNet + 1 indexed (QSA) attention, repeated), the residual stream as 4
hyper-connection streams (4 x 2048), an n-gram PLE in layer 1 (ple_layer_ids [2]), 256 experts, top 8 renormalised,
a sigmoid-gated shared expert. Per layer (transformers models/qwen4_moe/modeling_qwen4_moe.py, Qwen4MoeTextDecoderLayer):
  hyper = hyper + ple(hyper)                        (layer 1 only)
  mixed, hyper, inj = attn_hyper_connection(hyper);  hyper = hyper + attn(mixed) * inj   (per stream)
  mixed, hyper, inj = mlp_hyper_connection(hyper);   hyper = hyper + mlp(mixed) * inj
so the MoE block (Qwen4MoeTextSparseMoeBlock) and its router read `mixed`, the first output of mlp_hyper_connection
(GatedResidual: hc_norm over the 4 streams, a learned sigmoid mix per stream and channel, the mean over the streams;
width 2048). No norm comes after it: Qwen4MoeTextTopKRouter computes logits = mixed @ gate.weight.T, softmax in float32,
top-8, renormalised, cast to bf16. That `mixed` is the tensor the engine's family passes to core->moe_step (hc_step(W.mhc)
in src/models/qwen4_exp/qwen4_exp.cpp), which Routers::before_moe keeps as the next token's h_prev and router_rows
multiplies by the lag block; the embedding is the raw embed_tokens row (rows.row(tok) -> core->token_start), which the
router normalises itself (rmsnorm, eps = float32 epsilon, as ROUTER_EPS in src/core/address.cpp). We replace the MoE
block's forward with the same computation plus the training / evaluation rules; the probe checks that the block's input
is exactly mlp_hyper_connection's output, that the released gate's top-8 equals ours, and that the replaced forward
reproduces the released logits.

Router for layer L (LagRouter: RMSNorm on the embedding, a linear skip path + an optional GELU MLP whose output layer
starts at zero):
  feats "full"    [embedding, previous token's MoE input at L, this token's MoE input at L-k]   (L < k: first two only)
  feats "nolast"  [embedding, this token's MoE input at L-k]                                      (L < k: embedding only)
Experimental variants, off by default and named apart from the recipe's (they share nothing with it):
  PLEVARS="2:512 4:512"  fullple_k<k>_h<H>: "full" plus the token's PLE n-gram embedding (the 16 hashed rows of the PLE
                         layer side by side, 2048 wide; known from the last three token ids before any layer runs),
                         normalised with its own RMSNorm, as a last input block at every layer
  XTOK_SOURCES="39"      xtok_s<S> (router_inkling2_loop.py's cross-token routers, for layers): token t's MoE inputs at
                         the source layer S and at the target layer a -> token t+1's released routing at a, for a in
                         XTOK_TARGETS (default 0-5), so the next token's first layers can be read while token t finishes
  TRANSPLANT="1 2", PREVTOK=1   parameter-free references (layer L's released gate on h@L-k, or on h_prev@L)
Target: the released router's distribution; loss: KL(released softmax || router softmax) per layer. Every variant
is trained in ONE pass; they share nothing, so each (variant, layer) router has its own AdamW and steps right after its
backward inside the block forward. ONLY="name ..." trains a subset of the variants (seeds depend on the variant name
only, so splitting the set over processes gives the same routers).

Data: five parts of equal size, 120M tokens, held-out windows disjoint from training, tokenized as a transformers-based
server tokenizes (the release's tokenizer-compat/ tokenizer.json and chat_template.jinja; TOK_SUBFOLDER) and cached
under RUN_DIR/data (BUILD_PARTS with DATA_ONLY=1 builds parts in parallel processes):
  wiki   Salesforce/wikitext wikitext-103-raw-v1 (train / test), plain text
  web    HuggingFaceFW/fineweb-edu sample-10BT, plain text, held out by hash of the doc id
  chat   HuggingFaceH4/ultrachat_200k (train_sft / test_sft) through the chat template (apply_chat_template, tokenize=True)
  code   common-pile/stackv2_edu_filtered, 19 shards round-robin over 15 languages, held out by hash of the repository
  agent  the chat template with native tools / tool calls (the template's XML form): NousResearch/hermes-function-calling-v1,
         nebius/SWE-rebench-openhands-trajectories, SWE-bench/SWE-smith-trajectories (split "tool"), mixed by tokens
         (AGENT_MIX), long transcripts cut to one AGENT_CAP-token slice; held out by hash of the task id
Every chat and agent conversation gets a reasoning effort drawn from EFFORT_MIX (default high 0.75, off 0.25) by a hash
of its id: the template's system turn "Reasoning effort is set to <effort>." and its <think> forms both occur.

During training, every EVAL_EVERY steps, held-out recall@8/12/16, the released top-8 weight mass and the released softmax
mass inside the router's top-m are logged per domain and variant to RUN_DIR/results.json. Checkpoints go to
RUN_DIR/ckpt.pt (a restarted run resumes from it); the trained routers are exported per variant to
RUN_DIR/export/q4m_router_<feats>_k<lag>_h<hidden>.npz (lin_k<k>: q4m_router_lin_k<k>.npz) in the key layout
("{L}.emb_norm.weight", "{L}.lin.*", "{L}.mlp.*", "__lag__", "__feats__"; fullple_*: + "{L}.ple_norm.weight"; xtok:
"{i}.lin.*", "{i}.mlp.*" per target), each with a float16 copy (*_fp16.npz, the published sources' cast) and
export/metrics.json. SNAP_TOKENS (default 15M, 30M, 60M tokens): the same float16 exports and held-out metrics on every
held-out window (recall@8/12/16, weight mass, KL) under RUN_DIR/snap/t<M>M/, metrics.json last. TRACE_WINDOWS=n dumps
the released routing (top-k ids and renormalised weights per layer) of n held-out windows per part to
RUN_DIR/traces/<part>.npz before training. With MIRROR_DIR set, the small files (results.json, metrics, under
MIRROR_MAX_MB) are also copied there. Nothing is uploaded.

Closed loop (released router chooses among the experts in memory; an expert is in memory at t if the router named it
within t-W..t, at most cap per layer, least recently named dropped first): a base cell (BASE_CELL) for every variant,
then the grid (GRID_M x GRID_W x GRID_CAPS) for the GRID_VARS variants.

Memory: the model is laid out over the visible GPUs, layer by layer, at most MAX_GPU_GB per GPU (routers and their Adam
state included; the allocator is capped at the same figure); the 41 GB n-gram table stays in host memory (transformers'
_no_placement_params path) and is looked up on the CPU. Without a GPU everything runs on the CPU (tiny test models).
SMOKE=1: the whole path at small scale. DATA_ONLY=1: build (and cache) the data, then exit. DATA_SYNTH=1: random windows.
"""
import ast, atexit, itertools, json, math, os, random, re, shutil, signal, sys, time, zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402

_cli.parse(__doc__, __file__, [
    ("--repo", "REPO", None, "Hugging Face repository of the release (default Qwen/Qwen4-35B-A3B)"),
    ("--revision", "REVISION", None, "the release's revision to download (default: the one this script was written against)"),
    ("--model-dir", "LOCAL_SRC", None, "a local copy of the release (config, tokenizer, safetensors) instead of downloading REPO"),
    ("--run", "RUN", None, "run name (default q4m_r_main, or q4m_r_smoke with SMOKE=1)"),
    ("--run-dir", "RUN_DIR", None, "where the data cache, checkpoints, exports and results.json go (default runs/RUN)"),
    ("--data-dir", "DATA_DIR", None, "another run's tokenized data cache, read only (its data configuration must match)"),
    ("--mirror-dir", "MIRROR_DIR", None, "optional: a second folder that receives a copy of results.json, the checkpoint, the data cache and the exports"),
    ("--work-dir", "LOCAL", None, "scratch space for downloads and dataset streams (default: a new folder in the temp dir, deleted at exit)"),
    ("--hf-cache", "HF_CACHE", None, "where the release is downloaded (default WORK_DIR/hf)"),
])

t00 = time.time()
E = os.environ.get
REPO = E("REPO", "Qwen/Qwen4-35B-A3B")
REVISION = E("REVISION", "c06f0c19d9411aba77f8d5948f69ae825c7161cb")
SMOKE = bool(int(E("SMOKE", "0")))
DATA_ONLY = bool(int(E("DATA_ONLY", "0")))
DATA_SYNTH = bool(int(E("DATA_SYNTH", "0")))  # random token windows instead of the datasets (tiny tests)
BUILD_PARTS = E("BUILD_PARTS", "").split()  # with DATA_ONLY=1: build only these parts (one process per part, in parallel)
RUN = E("RUN", "q4m_r_smoke" if SMOKE else "q4m_r_main")
RUN_DIR = E("RUN_DIR", os.path.join("runs", RUN))
MIRROR_DIR = E("MIRROR_DIR", "")
SEQ = int(E("SEQ", "1024"))
BATCH = int(E("BATCH", "8"))
EVAL_BATCH = int(E("EVAL_BATCH", "16"))  # closed-loop and reference passes (after training, Adam state freed)
PARTS = E("PARTS", "wiki web chat code agent").split()
TRAIN_TOKENS = int(float(E("TRAIN_TOKENS", str(200 * BATCH * SEQ) if SMOKE else "120e6")))
N_HELD = int(E("N_HELD", "8" if SMOKE else "64"))  # held-out windows per domain
RECALL_WINDOWS = int(E("RECALL_WINDOWS", "8" if SMOKE else "16"))  # per domain, for the training curve
GRID_WINDOWS = int(E("GRID_WINDOWS", "8" if SMOKE else "32"))  # per domain, reference losses and closed-loop cells
HOLD_MOD = int(E("HOLD_MOD", "10" if SMOKE else "20"))  # hash-split sources: 1 in HOLD_MOD documents is held out
AGENT_CAP = int(E("AGENT_CAP", "8192"))
AGENT_MIX = {k: float(v) for k, v in (s.split(":") for s in E("AGENT_MIX", "hermes:0.4 openhands:0.3 swesmith:0.3").split())}
CODE_SHARDS = [int(s) for s in E("CODE_SHARDS", "73 77 81 91 93 50 57 0 9 87 86 34 18 20 38 28 65 85 89").split()]
CODE_MAX_CHARS = int(E("CODE_MAX_CHARS", "32000"))
FEATS = E("FEATS", "full").split()
LAGS = [int(k) for k in E("LAGS", "1 2 3 4").split()]
HIDDEN = [int(h) for h in E("HIDDEN", "512").split()]
EXTRA = E("EXTRA", "full:2:1024 full:4:1024").split()  # feats:lag:hidden
LIN = [int(k) for k in E("LIN", "1 2 3 4").split()]  # lin_k<k>: feats full, the direct path only (hidden 0)
TRANSPLANT = [int(k) for k in E("TRANSPLANT", "").split()]  # transplant_k<k>: no parameters (a reference)
PREVTOK = bool(int(E("PREVTOK", "0")))  # prevtok: no parameters (a reference)
PLEVARS = E("PLEVARS", "").split()  # "lag:hidden" -> fullple_k<lag>_h<hidden>: "full" + the token's PLE n-gram embedding
XTOK_SOURCES = [int(v) for v in E("XTOK_SOURCES", "").split()]  # xtok_s<S>: token t's MoE inputs at S and a -> token t+1's routing at a
XTOK_TARGETS = [int(v) for v in E("XTOK_TARGETS", "0 1 2 3 4 5").split()] if XTOK_SOURCES else []
XHID = int(E("XHID", "512"))
ONLY = E("ONLY", "").split()  # train / evaluate / export only these variants, xtok_s<S> included (empty: all)
SNAP_TOKENS = [int(float(v)) for v in E("SNAP_TOKENS", "" if SMOKE else "15e6 30e6 60e6").split()]  # snapshot exports + metrics
TRACE_WINDOWS = int(E("TRACE_WINDOWS", "0"))  # > 0: dump the released top-k picks and weights of this many held-out windows per part
DATA_DIR = E("DATA_DIR", "")  # another run's tokenized data cache, read only (must match the data config exactly)
LR = float(E("LR", "1e-3"))
WARMUP = int(E("WARMUP", "200"))  # linear warmup steps, then cosine to 0.1 x LR
REWARM = int(E("REWARM", "100"))  # after a resume without Adam state, ramp the LR again over this many steps
TF32 = bool(int(E("TF32", "1")))  # float32 router matmuls on tensor cores (the released model is bf16, unaffected)
SEED = int(E("SEED", "0"))
LOG_EVERY = int(E("LOG_EVERY", "10" if SMOKE else "50"))
EVAL_EVERY = int(E("EVAL_EVERY", "100" if SMOKE else "500"))
CKPT_EVERY = int(E("CKPT_EVERY", "100" if SMOKE else "1000"))
CKPT_OPT = bool(int(E("CKPT_OPT", "0")))  # also checkpoint Adam moments (2x the parameter bytes)
STOP_AFTER_STEP = int(E("STOP_AFTER_STEP", "0"))  # exit 0 right after the checkpoint at this step (the smoke's restart test)
K_LIST = (8, 12, 16)
RECORD_BYTES = int(E("RECORD_BYTES", "1769472"))  # one int4 expert record (3 x 2048 x 512, group 64, f16 scale + bias)
BASE_CELL = E("BASE_CELL", "12:3")
GRID_M = [int(v) for v in E("GRID_M", "8 12 16").split()]
GRID_W = [int(v) for v in E("GRID_W", "3 7 15").split()]
GRID_CAPS = E("GRID_CAPS", "none 32 64 96").split()
GRIDX = E("GRIDX", "")  # explicit cells "m:W[:cNN] ..." instead of the grid
GRID_VARS = E("GRID_VARS", "auto")  # "auto" (the best variants at GRID_LAG by the base cell), "none" or variant names
GRID_N_AUTO = int(E("GRID_N_AUTO", "1" if SMOKE else "3"))
GRID_LAG = int(E("GRID_LAG", str(max(LAGS))))
BASE_VARS = E("BASE_VARS", "lag_max" if SMOKE else "all")  # which variants get the base cell: all, lag_max, or names
EXPORT_VARS = E("EXPORT_VARS", "all")  # all, or names
MIRROR_MAX_MB = float(E("MIRROR_MAX_MB", "64"))  # MIRROR_DIR receives files up to this size only (results, metrics)
MAX_GPU_GB = float(E("MAX_GPU_GB", "0"))  # > 0: plan and cap every GPU at this many GB (shared GPUs)
RESERVE_GB = float(E("RESERVE_GB", "6"))  # per GPU: activations, the routers' transient tensors, allocator slack
KNOWN_CHECK = bool(int(E("KNOWN_CHECK", "1")))
PROBE_ONLY = bool(int(E("PROBE_ONLY", "0")))
DEV0 = "cuda" if torch.cuda.is_available() else "cpu"
N_GPU = torch.cuda.device_count()
if TF32:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
if MAX_GPU_GB > 0:
    for _i in range(N_GPU):  # the caching allocator refuses to grow past the cap (an OOM here, never on the other users)
        torch.cuda.set_per_process_memory_fraction(min(1.0, MAX_GPU_GB * 2**30 / torch.cuda.get_device_properties(_i).total_memory), _i)
signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
os.makedirs(RUN_DIR, exist_ok=True)


def log(_tag, **kw):
    print(_tag + " " + json.dumps(kw), flush=True)


def mirror(path):
    """copy a file of RUN_DIR (or the data cache) to the same relative place under MIRROR_DIR, atomically; never fatal"""
    if not MIRROR_DIR or not os.path.exists(path) or os.path.getsize(path) > MIRROR_MAX_MB * 2**20:
        return
    try:
        base = os.path.abspath(DATA_DIR) if DATA_DIR and os.path.abspath(path).startswith(os.path.abspath(DATA_DIR)) else os.path.abspath(RUN_DIR)
        rel = os.path.relpath(os.path.abspath(path), base)
        dst = os.path.join(MIRROR_DIR, "data" if base != os.path.abspath(RUN_DIR) else "", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(path, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    except Exception as e:  # noqa: BLE001
        log("MIRROR_FAIL", path=path, error=repr(e)[:200])


def pick_local(need_gb):
    """a new scratch folder with need_gb free in TMPDIR or the system temp folder (--work-dir names one instead)"""
    import tempfile

    for c in (os.environ.get("TMPDIR"), tempfile.gettempdir()):
        if not c or not os.path.isdir(c):
            continue
        try:
            if shutil.disk_usage(c).free / 2**30 >= need_gb:
                return tempfile.mkdtemp(prefix="q4m_router_", dir=c)
        except Exception as e:  # noqa: BLE001
            print(f"scratch candidate {c}: {e!r}", flush=True)
    raise SystemExit(f"no temp folder with {need_gb} GB free: pass --work-dir")


LOCAL = E("LOCAL") or pick_local(int(E("NEED_GB", "4" if DATA_ONLY else "130")))
if not E("LOCAL"):
    atexit.register(lambda: shutil.rmtree(LOCAL, ignore_errors=True))

from huggingface_hub import get_token, snapshot_download  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402

HF_TOKEN = get_token()  # passed explicitly to every load (HF 429 rate limits); never printed
log("START", run=RUN, run_dir=RUN_DIR, smoke=SMOKE, hf_token_found=HF_TOKEN is not None, n_gpu=N_GPU, max_gpu_gb=MAX_GPU_GB,
    gpus=[torch.cuda.get_device_name(i) for i in range(N_GPU)], node=os.uname().nodename, restart=E("RESTART_COUNT", "0"),
    torch=torch.__version__, transformers=__import__("transformers").__version__)


def hf_retry(what, fn, tries=int(E("HF_TRIES", "10"))):
    """fn() again after a failure (HF 429 rate limits, timeouts), 60-120 s apart. A streamed part restarts from its
    start, which gives the same windows (every split below is deterministic in the stream order)."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            wait = random.uniform(float(E("HF_RETRY_MIN_S", "60")), float(E("HF_RETRY_MAX_S", "120")))
            log("HF_RETRY", what=what, attempt=i + 1, of=tries, error=repr(e)[:300], sleep_s=round(wait))
            time.sleep(wait)


# ---------------------------------------------------------------- weights / tokenizer
TOK_FILES = ["*.json", "*.jinja", "*.txt", "*.py", "*.model", "LICENSE"]
if os.path.isdir(E("LOCAL_SRC", "")):
    SRC = E("LOCAL_SRC")
elif DATA_ONLY:  # tokenizer and configs only
    SRC = hf_retry("tokenizer", lambda: snapshot_download(REPO, revision=REVISION, cache_dir=E("HF_CACHE") or os.path.join(LOCAL, "hf"), token=HF_TOKEN, allow_patterns=TOK_FILES))
else:
    t_dl = time.time()
    for _try in range(int(E("DL_RETRIES", "6"))):  # resumes from what is on disk
        try:
            SRC = snapshot_download(REPO, revision=REVISION, cache_dir=E("HF_CACHE") or os.path.join(LOCAL, "hf"), max_workers=int(E("DL_WORKERS", "16")), token=HF_TOKEN)
            break
        except Exception as e:  # noqa: BLE001
            log("DOWNLOAD_RETRY", attempt=_try + 1, error=repr(e)[:300], elapsed_s=round(time.time() - t_dl))
            time.sleep(30)
    else:
        raise SystemExit("snapshot_download kept failing")
    log("DOWNLOADED", s=round(time.time() - t_dl), src=SRC)
# The release ships two tokenizers: the reference encoder (tokenization_qwen4.py, tiktoken, remote code) and
# tokenizer-compat/ (tokenizer.json + chat_template.jinja), which is what a transformers-based server uses. The routers
# train on the ids the server will feed the model, so the compat tokenizer and its template are used (TOK_SUBFOLDER).
TOK_SUBFOLDER = E("TOK_SUBFOLDER", "tokenizer-compat")
tok = AutoTokenizer.from_pretrained(SRC, subfolder=TOK_SUBFOLDER) if TOK_SUBFOLDER else AutoTokenizer.from_pretrained(SRC)
TCFG = AutoConfig.from_pretrained(SRC)
TCFG = getattr(TCFG, "text_config", TCFG)  # the release config is the multimodal one
D = TCFG.hidden_size
NL = TCFG.num_hidden_layers
NE, K = TCFG.num_experts, TCFG.num_experts_per_tok
# reasoning efforts of the rendered chats and agent transcripts: the template opens every conversation with a system turn
# "Reasoning effort is set to <effort>." and every assistant turn with <think>; a conversation's effort is drawn from
# EFFORT_MIX by a hash of its id (mostly the default, some off, so both forms are covered)
EFFORT_MIX = [(k, float(v)) for k, v in (s.split(":") for s in E("EFFORT_MIX", "high:0.75 off:0.25").split())]


def effort_of(key):
    u = (zlib.crc32(f"effort:{key}".encode()) % 10**6) / 10**6
    acc = 0.0
    for k, w in EFFORT_MIX:
        acc += w / sum(w_ for _, w_ in EFFORT_MIX)
        if u < acc:
            return k
    return EFFORT_MIX[-1][0]


def enc_texts(texts):
    """plain text -> token ids, as the server's tokenizer encodes a prompt (no BOS: the tokenizer adds none)"""
    return tok(list(texts), add_special_tokens=False).input_ids


def enc(text):
    return enc_texts([text])[0]


TOK_INFO = {"class": type(tok).__name__, "subfolder": TOK_SUBFOLDER, "revision": REVISION if not os.path.isdir(E("LOCAL_SRC", "")) else "local",
            "vocab": len(tok), "chat": "apply_chat_template(tokenize=True, add_generation_prompt=False, reasoning_effort=EFFORT_MIX by conversation)",
            "effort_mix": EFFORT_MIX}
log("TOKENIZER", **TOK_INFO)

# ---------------------------------------------------------------- variants
VARS = {}
for f in FEATS:
    for k in LAGS:
        for H in HIDDEN:
            VARS[f"{f}_k{k}_h{H}"] = (f, k, H)
for s in EXTRA:
    f, k, H = s.split(":")
    VARS.setdefault(f"{f}_k{int(k)}_h{int(H)}", (f, int(k), int(H)))
for k in LIN:
    VARS[f"lin_k{k}"] = ("full", k, 0)
PLE = set()
for s_ in PLEVARS:
    k, H = (int(v) for v in s_.split(":"))
    VARS[f"fullple_k{k}_h{H}"] = ("full", k, H)
    PLE.add(f"fullple_k{k}_h{H}")
for k in TRANSPLANT:
    VARS[f"transplant_k{k}"] = ("transplant", k, 0)
if PREVTOK:
    VARS["prevtok"] = ("prevtok", 0, 0)
XALL = [f"xtok_s{A}" for A in XTOK_SOURCES]
if ONLY:
    assert all(n in VARS or n in XALL for n in ONLY), f"ONLY names variants not in the set: {[n for n in ONLY if n not in VARS and n not in XALL]} (set: {list(VARS) + XALL})"
    VARS = {n: v for n, v in VARS.items() if n in ONLY}
    XALL = [n for n in XALL if n in ONLY]
XNAMES = XALL  # cross-token routers (router_inkling2_loop.py's xtok, for layers)
XTOK = bool(XNAMES)
XAT = {n: int(n[len("xtok_s"):]) for n in XNAMES}  # the source layer, whose hook trains it
XKEEP = set(XTOK_TARGETS) if XTOK else set()  # MoE inputs and released probabilities kept through the forward
for A in XAT.values():
    assert max(XTOK_TARGETS) < A < NL, ("xtok sources must come after every target layer", A)
assert all(f in ("full", "nolast", "transplant", "prevtok") for f, _, _ in VARS.values()), VARS
assert all(k > 0 for f, k, _ in VARS.values() if f != "prevtok"), VARS
NAMES = list(VARS)
ZERO = [n for n in NAMES if VARS[n][0] in ("transplant", "prevtok")]  # the released gate applied early: nothing to train
TRAINED = [n for n in NAMES if n not in ZERO]
MAXLAG = max([0] + [k for _, k, _ in VARS.values()])


def n_blocks(feats, k, L, ple=False):
    """input width of layer L's router, in units of D (fullple_*: + the PLE block, PLE_DIM wide; see n_in_of)"""
    if feats in ("transplant", "prevtok"):
        return 1
    if feats == "full":
        return 3 if (k > 0 and L >= k) else 2
    return 2 if (k > 0 and L >= k) else 1


PLE_DIM = int(getattr(TCFG, "ple_embed_dim", None) or D)


def n_in_of(name, L):
    f, k, _ = VARS[name]
    return n_blocks(f, k, L) * D + (PLE_DIM if name in PLE else 0)


def var_cost(name):
    f, k, H = VARS[name]
    per, flops, params = {}, 0, 0
    zero = name in ZERO
    for L in range(NL):
        n_in = n_in_of(name, L)
        if zero:
            p, fl = 0, 2 * n_in * NE
        else:
            p = D + (PLE_DIM if name in PLE else 0) + n_in * NE + NE + ((n_in * H + H + H * NE + NE) if H else 0)
            fl = 2 * (n_in * NE + n_in * H + H * NE)
        params += p
        flops += fl
        per.setdefault(n_in, []).append(L)
    if zero:
        mm = [{"layers": f"{v[0]}-{v[-1]}", "n_layers": len(v), "released_gate": [n, NE]} for n, v in per.items()]
    else:
        mm = [{"layers": f"{v[0]}-{v[-1]}", "n_layers": len(v), "skip": [n, NE], **({"mlp": [[n, H], [H, NE]]} if H else {})} for n, v in per.items()]
    info = {"feats": f, "lag": k, "hidden": H, "params": params, "flops_per_token_fwd": flops, "macs_per_token_fwd": flops // 2,
            "matmuls_per_layer": mm, "fp32_mb": round(params * 4 / 1e6, 1), "bf16_mb": round(params * 2 / 1e6, 1)}
    if zero:
        info["inputs"] = "prevtok: h_prev@L" if f == "prevtok" else f"h@L-{k}; L<{k}: h_prev@L (the prevtok fallback)"
        info["trained"] = False
    if name in PLE:
        info["inputs"] = f"[emb_norm(emb), h_prev@L, h@L-{k}, ple_norm(ple)]; L<{k}: [emb_norm(emb), h_prev@L, ple_norm(ple)]; ple = the PLE layer's n-gram embedding of the token ({PLE_DIM})"
    return info


VAR_INFO = {n: var_cost(n) for n in NAMES}
XINFO = {n: {"source_layer": XAT[n], "targets": XTOK_TARGETS, "hidden": XHID, "params": len(XTOK_TARGETS) * (2 * D * NE + NE + 2 * D * XHID + XHID + XHID * NE + NE),
             "inputs": "[h_t@S, h_t@a] (token t's MoE inputs at the source S and the target a, raw)", "predicts": "token t+1's released routing at a"} for n in XNAMES}
log("VARIANTS", n=len(NAMES), total_params=sum(v["params"] for v in VAR_INFO.values()), params={n: v["params"] for n, v in VAR_INFO.items()}, xtok={n: v["params"] for n, v in XINFO.items()})

# ---------------------------------------------------------------- data
DATA_VERSION = 1
DCFG = {"version": DATA_VERSION, "family": "qwen4_moe", "repo": REPO, "tokenizer": {k: TOK_INFO[k] for k in ("class", "subfolder", "revision", "vocab", "effort_mix")},
        "seq": SEQ, "parts": PARTS, "train_tokens": TRAIN_TOKENS, "n_held": N_HELD, "hold_mod": HOLD_MOD, "agent_cap": AGENT_CAP,
        "agent_mix": AGENT_MIX, "code_shards": CODE_SHARDS, "code_max_chars": CODE_MAX_CHARS, "synth": DATA_SYNTH}
N_TRAIN_PART = TRAIN_TOKENS // SEQ // len(PARTS)


def held(key):
    return zlib.crc32(str(key).encode()) % HOLD_MOD == 0


class Packer:
    """Token windows of SEQ from a stream of documents (texts are tokenized in batches; a document never straddles
    the eval / train boundary because each split has its own packer)."""

    def __init__(self, n):
        self.n, self.ids, self.buf, self.nbuf, self.docs = n, [], [], 0, 0

    @property
    def full(self):
        return len(self.ids) + (self.nbuf // 3 if self.buf else 0) >= self.n * SEQ and (not self.buf or self.flush() or len(self.ids) >= self.n * SEQ)

    def add_text(self, text):
        if self.full:
            return
        self.buf.append(text)
        self.nbuf += len(text)
        self.docs += 1
        if self.nbuf > 4_000_000 or len(self.buf) >= 1024:
            self.flush()

    def add_ids(self, ids):
        if not self.full:
            self.ids.extend(ids)
            self.docs += 1

    def flush(self):
        if self.buf:
            for ids in enc_texts(self.buf):
                self.ids.extend(ids)
            self.buf, self.nbuf = [], 0
        return False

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


def openai_to_qwen(msgs):
    """OpenAI-style messages (role, content, tool_calls[].function.{name, arguments}) -> the chat encoder's input"""
    out = []
    for m in msgs:
        role = m.get("role")
        c = text_of(m.get("content"))
        if role == "system":
            if out:  # a system message after the first turn becomes a user turn, as for the 35B's template
                out.append({"role": "user", "content": c})
            else:
                out.append({"role": "system", "content": c})
        elif role == "user":
            out.append({"role": "user", "content": c})
        elif role == "assistant":
            msg = {"role": "assistant", "content": c}
            if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]:
                msg["reasoning_content"] = m["reasoning_content"]
            tcs, raw = [], m.get("tool_calls")
            if isinstance(raw, str):  # nebius/SWE-rebench-openhands-trajectories stores it as a JSON string ('null' when absent)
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
                if fn.get("name"):
                    tcs.append({"function": {"name": fn["name"], "arguments": parse_args(fn.get("arguments"))}})
            if tcs:
                msg["tool_calls"] = tcs
            out.append(msg)
        elif role in ("tool", "function", "ipython"):
            out.append({"role": "tool", "content": c})
    return out


FN_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
PAR_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def inline_fn_to_qwen(msgs):
    """SWE-smith "tool" split: <function=NAME><parameter=P>V</parameter></function> in the assistant's text and the
    environment's answer in the next user turn ("OBSERVATION: ...") -> native tool_calls and tool messages"""
    out, called = [], False
    for m in openai_to_qwen(msgs):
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
    return out


TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
TR_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def hermes_to_qwen(row):
    """Hermes ShareGPT turns (system/human/gpt/tool; <tool_call>{json}</tool_call>, <tool_response>...) -> native"""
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
            # function-calling prompts: the Hermes tool instructions are replaced by the model's own (tools=...)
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
                if isinstance(j, dict) and j.get("name"):
                    tcs.append({"function": {"name": j["name"], "arguments": parse_args(j.get("arguments"))}})
            msg = {"role": "assistant", "content": TC_RE.sub("", v).strip() if tcs else v}
            if tcs:
                msg["tool_calls"] = tcs
            out.append(msg)
        elif fr == "tool":
            parts = TR_RE.findall(v) or [v]
            for p in parts:
                out.append({"role": "tool", "content": p})
    return out, tools


TEMPLATE_FAIL = {}


def render(name, msgs, tools=None, key=None):
    """a whole conversation -> its token ids through the chat template (None if the template refuses it)"""
    try:
        ids = tok.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=False, reasoning_effort=effort_of(f"{name}:{key}"))
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(i) for i in ids]
    except Exception as e:  # noqa: BLE001  (e.g. tool arguments that are not JSON)
        TEMPLATE_FAIL[name] = TEMPLATE_FAIL.get(name, 0) + 1
        if TEMPLATE_FAIL[name] <= 3:
            log("TEMPLATE_SKIP", source=name, error=repr(e)[:200])
        return None


def ds_load(*a, **k):
    from datasets import load_dataset

    return load_dataset(*a, token=HF_TOKEN, cache_dir=os.path.join(LOCAL, "ds"), **k)


def split_stream(docs, n_eval, n_train):
    """docs: (key, text) -> (eval windows, train windows), held out by hash of key"""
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
            ids = render("ultrachat", d["messages"], key=d.get("prompt_id"))
            if ids:
                yield ids
    ev, tr = Packer(n_eval), Packer(n_train)
    for ids in conv("test_sft"):
        ev.add_ids(ids)
        if ev.full:
            break
    for ids in conv("train_sft"):
        tr.add_ids(ids)
        if tr.full:
            break
    return ev, tr, {"eval": "test_sft", "train": "train_sft", "render": "chat template, token ids", "template_skips": dict(TEMPLATE_FAIL)}


def part_code(n_eval, n_train):
    # the shards are sorted by language (0-17 Markdown, 18-19 C, ..., 91-94 TypeScript); one stream per chosen shard,
    # read line by line from the gzip over HTTP (only what is used is downloaded), documents taken round-robin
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
            msgs, tools = hermes_to_qwen(r)
            yield r["id"], render("hermes", msgs, tools, key=r["id"])

    def openhands():
        for r in ds_load("nebius/SWE-rebench-openhands-trajectories", split="train", streaming=True):
            yield r["instance_id"], render("openhands", openai_to_qwen(r["trajectory"]), drop_none(r.get("tools")) or None, key=r["instance_id"])

    def swesmith():
        for r in ds_load("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True):
            ms = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
            tools = r.get("tools")
            if isinstance(tools, str):
                try:
                    tools = json.loads(tools)
                except Exception:  # noqa: BLE001
                    tools = None
            yield r["instance_id"], render("swesmith", inline_fn_to_qwen(ms), drop_none(tools) if tools else None, key=r["instance_id"])

    srcs = {"hermes": hermes(), "openhands": openhands(), "swesmith": swesmith()}
    srcs = {k: v for k, v in srcs.items() if AGENT_MIX.get(k, 0) > 0}
    ev, tr = Packer(n_eval), Packer(n_train)
    taken = {k: [0, 0] for k in srcs}  # tokens into eval, train
    convs = {k: [0, 0] for k in srcs}
    alive = dict(srcs)
    while alive and not (ev.full and tr.full):
        # the source furthest below its token share (counted over both splits) goes next
        name = min(alive, key=lambda s: (taken[s][0] + taken[s][1]) / AGENT_MIX[s])
        try:
            key, ids = next(alive[name])
        except StopIteration:
            del alive[name]
            continue
        if not ids:
            continue
        j = 0 if held(key) else 1
        pk = ev if j == 0 else tr
        if pk.full:
            continue
        if len(ids) > AGENT_CAP:
            s0 = random.Random(zlib.crc32(f"{name}:{key}:{len(ids)}".encode())).randrange(0, len(ids) - AGENT_CAP + 1)
            ids = ids[s0 : s0 + AGENT_CAP]
        pk.add_ids(ids)
        taken[name][j] += len(ids)
        convs[name][j] += 1
    return ev, tr, {"held_out": f"crc32(task id) % {HOLD_MOD} == 0", "tokens_eval_train": taken, "convs_eval_train": convs,
                    "exhausted": [k for k in srcs if k not in alive], "template_skips": dict(TEMPLATE_FAIL)}


BUILDERS = {"wiki": part_wiki, "web": part_web, "chat": part_chat, "code": part_code, "agent": part_agent}


def build_data():
    ddir = DATA_DIR or os.path.join(RUN_DIR, "data")
    if not DATA_DIR:
        os.makedirs(ddir, exist_ok=True)
    evals, trains, meta = {}, [], {}
    for p in (BUILD_PARTS if DATA_ONLY and BUILD_PARTS else PARTS):
        path = os.path.join(ddir, f"{p}.pt")
        blob = None
        if os.path.exists(path):
            try:
                blob = torch.load(path, weights_only=False)
                if blob.get("cfg") != DCFG:
                    blob = None
            except Exception:  # noqa: BLE001
                blob = None
        if blob is None and DATA_DIR:  # read only: never rebuild into another run's cache
            raise SystemExit(f"DATA_DIR_MISMATCH {path}: missing, unreadable or built with another data config")
        if blob is None:
            t0 = time.time()
            if DATA_SYNTH:
                g = torch.Generator().manual_seed(zlib.crc32(p.encode()))
                hi = min(5000, TCFG.vocab_size)
                ev_w, tr_w, info = (torch.randint(0, hi, (N_HELD, SEQ), generator=g, dtype=torch.int32),
                                    torch.randint(0, hi, (N_TRAIN_PART, SEQ), generator=g, dtype=torch.int32), {"synthetic": True})
            else:
                ev, tr, info = hf_retry(p, lambda: BUILDERS[p](N_HELD, N_TRAIN_PART))
                ev_w, tr_w = ev.windows(), tr.windows()
                info.update(eval_docs=ev.docs, train_docs=tr.docs)
            info.update(eval_windows=len(ev_w), train_windows=len(tr_w), build_s=round(time.time() - t0))
            blob = {"cfg": DCFG, "eval": ev_w, "train": tr_w, "info": info}
            torch.save(blob, path + ".tmp")
            os.replace(path + ".tmp", path)
            mirror(path)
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
    return evals, tr[perm], meta


EVALS, TRAIN, DATA_META = build_data()
log("DATA", eval_tokens={k: int(v.numel()) for k, v in EVALS.items()}, train_tokens=int(TRAIN.numel()), s=round(time.time() - t00))
if DATA_ONLY:
    for p in EVALS:  # a readable sample of each part, for checking the rendering
        print(f"---- {p} eval[0][:400] ----\n" + tok.decode(EVALS[p][0][:400].tolist()), flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- model
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextSparseMoeBlock  # noqa: E402

NGRAM = "ngram_embedding.weight"  # the PLE's hashed n-gram table (41 GB): host memory, out of the device map


class LagRouter(nn.Module):
    """Logits over one layer's experts from inputs known ahead of that layer (router_qwen3_5_moe.py's LagRouter)."""

    def __init__(self, n_in_blocks, hidden, ple=0):
        super().__init__()
        n_in = n_in_blocks * D + ple
        self.emb_norm = nn.RMSNorm(D)  # eps None = float32 epsilon, the engine's ROUTER_EPS
        self.ple_norm = nn.RMSNorm(ple) if ple else None  # fullple_*: the n-gram embedding normalised with its own weight
        self.lin = nn.Linear(n_in, NE, bias=True)
        nn.init.normal_(self.lin.weight, std=n_in**-0.5)
        nn.init.zeros_(self.lin.bias)
        if hidden:
            self.mlp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, NE))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        else:  # hidden 0: the direct path only (keys emb_norm.*, lin.*; no mlp.*)
            self.mlp = None

    def forward(self, emb, *states, ple=None):
        # only the embedding (and the PLE block) is normalised here; the states are MoE-block inputs (the hyper-connection mix) as they are
        x = torch.cat([self.emb_norm(emb.float())] + [s.float() for s in states] + ([self.ple_norm(ple.float())] if self.ple_norm is not None else []), dim=-1)
        if self.mlp is None:
            return self.lin(x)
        return self.lin(x) + self.mlp(x)


def router_bytes(name):
    return VAR_INFO[name]["params"] * 12 + 64 * 2**20  # fp32 weights + Adam's two moments (gradients are transient)


def plan_devices():
    """Routers (whole variants) to GPUs by longest-processing-time, then the model's layers contiguously over what is
    left on each GPU (at most MAX_GPU_GB per GPU). The n-gram table is left out of the map (host memory)."""
    if N_GPU == 0:
        return None, {n: "cpu" for n in NAMES}, {}
    with torch.device("meta"):
        mm = Qwen4MoeForCausalLM(TCFG)
    nbytes = lambda mod: sum(t.numel() * (2 if t.is_floating_point() else t.element_size()) for n, t in itertools.chain(mod.named_parameters(), mod.named_buffers()) if not n.endswith(NGRAM))  # noqa: E731
    sizes = [nbytes(layer) for layer in mm.model.layers]
    head = nbytes(mm.lm_head) + nbytes(mm.model.hyper_connection_mixer)
    emb = nbytes(mm.model.embed_tokens)
    ple_names = {L: [n for n, _ in itertools.chain(layer.named_parameters(), layer.named_buffers()) if not n.endswith(NGRAM)] for L, layer in enumerate(mm.model.layers) if layer.ple is not None}
    del mm
    load = [0] * N_GPU
    rdev = {}
    for n in sorted(NAMES, key=lambda n: -router_bytes(n)):
        g = min(range(N_GPU), key=lambda i: load[i])
        rdev[n] = g
        load[g] += router_bytes(n)
    if XTOK:  # the xtok routers live on the last GPU (where the source layer runs)
        load[-1] += sum(XINFO[n]["params"] * 12 for n in XNAMES)
    total = [min(torch.cuda.get_device_properties(i).total_memory - (2 << 30), int(MAX_GPU_GB * 2**30) if MAX_GPU_GB > 0 else 1 << 62) - int(RESERVE_GB * 2**30) for i in range(N_GPU)]
    cap = [total[i] - load[i] for i in range(N_GPU)]
    cap[0] -= emb
    cap[-1] -= head + int(float(E("LOGITS_RESERVE_GB", "2")) * 2**30)  # the logits of the evaluation (chunked)
    share = [sum(sizes) * max(c, 0) / sum(max(c, 1) for c in cap) for c in cap]
    dm, g, used = {"model.embed_tokens": 0, "model.rotary_emb": 0}, 0, 0
    for L, s in enumerate(sizes):
        while g < N_GPU - 1 and (used + s > cap[g] or used + s / 2 > share[g]):
            g, used = g + 1, 0
        if used + s > cap[g]:
            raise SystemExit("MEMORY_PLAN_FAIL " + json.dumps({"layer": L, "gpu": g, "cap_gb": [round(c / 2**30, 1) for c in cap], "router_gb": [round(x / 2**30, 1) for x in load],
                                                               "layers_gb": round(sum(sizes) / 2**30, 1), "hint": "more GPUs, fewer variants (ONLY), a larger MAX_GPU_GB or a smaller RESERVE_GB"}))
        if L in ple_names:  # every tensor of the PLE layer except the table, as transformers' own no-placement path expects
            for n in ple_names[L]:
                dm[f"model.layers.{L}.{n}"] = g
        else:
            dm[f"model.layers.{L}"] = g
        used += s
    dm["model.hyper_connection_mixer"] = N_GPU - 1
    dm["lm_head"] = N_GPU - 1
    lay = {L: dm.get(f"model.layers.{L}", dm.get(f"model.layers.{L}.{ple_names[L][0]}") if L in ple_names else None) for L in range(NL)}
    per = {i: {"router_gb": round(load[i] / 2**30, 1), "layers": [L for L in range(NL) if lay[L] == i],
               "model_gb": round((sum(s for L, s in enumerate(sizes) if lay[L] == i) + (emb if i == 0 else 0) + (head if i == N_GPU - 1 else 0)) / 2**30, 1),
               "cap_gb": round((total[i] + int(RESERVE_GB * 2**30)) / 2**30, 1), "variants": [n for n in NAMES if rdev[n] == i]} for i in range(N_GPU)}
    return dm, {n: f"cuda:{g}" for n, g in rdev.items()}, per


t_ld = time.time()
DMAP, RDEV, PLAN = plan_devices()
log("MEMORY_PLAN", plan={str(k): v for k, v in PLAN.items()})
model, info = Qwen4MoeForCausalLM.from_pretrained(SRC, config=TCFG, dtype=torch.bfloat16, device_map=DMAP,
                                                 experts_implementation=E("EXPERTS_IMPL", "grouped_mm" if N_GPU else "eager"), output_loading_info=True)
bad = {k: list(v)[:8] for k, v in info.items() if v and k not in ("unexpected_keys",)}
assert not bad, f"load problems: {bad}"  # every weight of the language model must come from the checkpoint
log("LOADED", s=round(time.time() - t_ld), unexpected_keys=len(info.get("unexpected_keys", [])),
    unexpected_prefixes=sorted({".".join(k.split(".")[:2]) for k in info.get("unexpected_keys", [])})[:10])
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
# a bf16 table left on the CPU can be a view of the safetensors mmap: gathered row by row, that is page faults against
# the file on every forward. Copy it into anonymous host memory once (router_qwen4_exp.py).
t_mat, _mat_gb = time.time(), 0.0
for layer in model.model.layers:
    if layer.ple is not None:
        w = layer.ple.ple_embedding.ngram_embedding.weight
        if w.device.type == "cpu":
            w.data = w.data.clone()
            _mat_gb += w.numel() * w.element_size() / 2**30
log("NGRAM_TABLE", device=[str(l.ple.ple_embedding.ngram_embedding.weight.device) for l in model.model.layers if l.ple is not None], materialized_cpu_gb=round(_mat_gb, 1), s=round(time.time() - t_mat))
IN_DEV = model.model.embed_tokens.weight.device
blocks = [layer.mlp for layer in model.model.layers]
assert all(isinstance(b, Qwen4MoeTextSparseMoeBlock) for b in blocks)
assert blocks[0].gate.weight.shape == (NE, D) and blocks[0].gate.top_k == K
NORM = bool(blocks[0].gate.norm_topk_prob)
MDEV = [b.gate.weight.device for b in blocks]

# ---------------------------------------------------------------- routers + optimizers
ROUT, OPT = {}, {}
for n in TRAINED:
    f, k, H = VARS[n]
    torch.manual_seed(SEED * 1000 + zlib.crc32(n.encode()) % 1000)
    ROUT[n] = nn.ModuleList([LagRouter(n_blocks(f, k, L), H, PLE_DIM if n in PLE else 0) for L in range(NL)]).to(RDEV[n])
for n in NAMES:
    VAR_INFO[n]["device"] = RDEV[n]
    if n in TRAINED:
        assert sum(p.numel() for p in ROUT[n].parameters()) == VAR_INFO[n]["params"], n


class XRouter(nn.Module):
    """xtok router (router_inkling2_loop.py's XRouter): a linear skip + GELU MLP on [h_t@S, h_t@a] (raw states, no embedding)"""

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


XR, XOPT, XRES_LAST = {}, {}, {}
XDEV = (f"cuda:{N_GPU - 1}" if N_GPU else "cpu") if XTOK else None
for n in XNAMES:
    torch.manual_seed(SEED * 1000 + zlib.crc32(n.encode()) % 1000)
    XR[n] = nn.ModuleList([XRouter(2 * D, XHID) for _ in XTOK_TARGETS]).to(XDEV)
    assert sum(p.numel() for p in XR[n].parameters()) == XINFO[n]["params"], n


def make_opts():
    for n in TRAINED:
        fused = RDEV[n] != "cpu"
        OPT[n] = [torch.optim.AdamW(ROUT[n][L].parameters(), lr=LR, weight_decay=0.0, fused=fused) for L in range(NL)]
    for n in XNAMES:
        XOPT[n] = [torch.optim.AdamW(m_.parameters(), lr=LR, weight_decay=0.0, fused=XDEV != "cpu") for m_ in XR[n]]


ctx = {"rule": "orig", "emb": None, "hs": [], "fc": {}, "ple": None}


def on_embed(mod, i, o):
    ctx["emb"], ctx["hs"], ctx["fc"], ctx["ple"], ctx["xp"] = o, [], {}, None, {}


model.model.embed_tokens.register_forward_hook(on_embed)
if PLE:  # the PLE layer's n-gram embedding of each token (its 16 hashed rows side by side), known from the token ids alone:
    # the PLE layer (layer 1) runs after layer 0's experts, so the routers look the rows up themselves from the forward's
    # input ids, with the layer's own module (as the engine reads the rows at the token start)
    _ple_layers = [layer.ple for layer in model.model.layers if layer.ple is not None]
    assert len(_ple_layers) == 1, "fullple_* expects one PLE layer"
    PLE_MOD = _ple_layers[0].ple_embedding
    model.model.register_forward_pre_hook(lambda m, a, kw: ctx.__setitem__("ids", kw.get("input_ids", a[0] if a else None)), with_kwargs=True)


def ple_on(dev):
    c = fc(dev)
    if "ple" not in c:
        if ctx["ple"] is None:
            with torch.no_grad():
                ctx["ple"] = PLE_MOD(ctx["ids"], None)
        c["ple"] = ctx["ple"].to(dev, non_blocking=True)
    return c["ple"]


def fc(dev):
    return ctx["fc"].setdefault(str(dev), {})


def feat(dev, L):
    c = fc(dev)
    if L not in c:
        c[L] = ctx["hs"][L].to(dev, non_blocking=True)
    return c[L]


def emb_on(dev):
    c = fc(dev)
    if "emb" not in c:
        c["emb"] = ctx["emb"].to(dev, non_blocking=True)
    return c["emb"]


def prev_on(dev, L):
    c = fc(dev)
    if ("prev", L) not in c:
        h = feat(dev, L)
        c[("prev", L)] = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)  # this layer at t-1 (zero at t=0)
    return c[("prev", L)]


def on_dev(dev, key, t):
    """t (on the model's device) copied once per layer to dev"""
    c = fc(dev)
    if key not in c:
        c[key] = t.to(dev, non_blocking=True)
    return c[key]


GATE32 = {}


def gate32(dev, L):
    """layer L's released gate matrix [NE, D] in float32 on dev (exact: bf16 -> fp32), copied once"""
    key = (str(dev), L)
    if key not in GATE32:
        GATE32[key] = blocks[L].gate.weight.detach().to(dev).float()
    return GATE32[key]


def transplant_logits(dev, k, L):
    h = feat(dev, L - k) if (k > 0 and L >= k) else prev_on(dev, L)
    return F.linear(h.reshape(-1, D).float(), gate32(dev, L))


def logits_of(n, L):
    f, k, _ = VARS[n]
    dev = RDEV[n]
    if f in ("transplant", "prevtok"):
        return transplant_logits(dev, k, L)
    e = emb_on(dev)
    B, T, d = e.shape
    st = []
    if f == "full":
        st.append(prev_on(dev, L).reshape(-1, d))
    if k > 0 and L >= k:
        st.append(feat(dev, L - k).reshape(-1, d))
    return ROUT[n][L](e.reshape(-1, d), *st, ple=ple_on(dev).reshape(B * T, -1) if n in PLE else None)


def xin(n, i_t):
    """inputs of n for target XTOK_TARGETS[i_t], rows t = 0..T-2 (token t's states)"""
    st = ctx["hs"][XTOK_TARGETS[i_t]][:, :-1].reshape(-1, D).to(XDEV)
    return ctx["hs"][XAT[n]][:, :-1].reshape(-1, D).to(XDEV), st


def xtarget(tg):
    """token t+1's released softmax, top-k and renormalised weights at layer tg, rows t = 0..T-2"""
    p_, sel_ = ctx["xp"][tg]
    B_, T_ = ctx["hs"][tg].shape[:2]
    p_ = p_.view(B_, T_, NE)[:, 1:].reshape(-1, NE).to(XDEV)
    sel_ = sel_.view(B_, T_, K)[:, 1:].reshape(-1, K).to(XDEV)
    w_ = p_.gather(1, sel_)
    return p_, sel_, w_ / w_.sum(-1, keepdim=True)


def xtok_step(L):
    for n in XNAMES:
        if XAT[n] != L:
            continue
        for i_t, tg in enumerate(XTOK_TARGETS):
            p_, sel_, _ = xtarget(tg)
            with torch.enable_grad():
                z = XR[n][i_t](*xin(n, i_t))
                loss = F.kl_div(F.log_softmax(z, dim=-1), p_, reduction="batchmean") / len(XTOK_TARGETS)
                loss.backward()
            XOPT[n][i_t].step()
            XOPT[n][i_t].zero_grad(set_to_none=True)
            hit = torch.zeros((sel_.shape[0], NE), dtype=torch.bool, device=XDEV).scatter_(1, sel_, True)
            xa = ctx["xacc"][n]
            xa[0] += loss.detach()
            xa[1] += hit.gather(1, z.detach().topk(K, dim=-1).indices).float().mean() / len(XTOK_TARGETS)


@torch.no_grad()
def xtok_recall(L):
    for n in XNAMES:
        if XAT[n] != L:
            continue
        r = ctx["xrec"][n]
        for i_t, tg in enumerate(XTOK_TARGETS):
            z = XR[n][i_t](*xin(n, i_t))
            top = z.topk(max(K_LIST), dim=-1).indices
            p_, sel_, wn_ = xtarget(tg)
            for i, m in enumerate(K_LIST):
                h_ = (sel_[:, :, None] == top[:, None, :m]).any(-1)
                r[i_t, i, 0] += h_.float().mean(-1).sum()
                r[i_t, i, 1] += (wn_ * h_).sum()
            r[i_t, 0, 2] += sel_.shape[0]
            r[i_t, 1, 2] += F.kl_div(F.log_softmax(z, dim=-1), p_, reduction="sum")


def summarize_x(r):
    """r [targets, len(K_LIST), 3] -> per target and pooled recall@m by count (r) and by released weight (w), KL"""
    nn_ = r[:, 0, 2]
    res = {"targets": XTOK_TARGETS, "by_target": {f"r{m}": [round(float(r[j, i, 0] / nn_[j]), 4) for j in range(len(XTOK_TARGETS))] for i, m in enumerate(K_LIST)}}
    res["by_target"]["kl"] = [round(float(r[j, 1, 2] / nn_[j]), 4) for j in range(len(XTOK_TARGETS))]
    res["all"] = {**{f"r{m}": round(float(r[:, i, 0].sum() / nn_.sum()), 5) for i, m in enumerate(K_LIST)},
                  **{f"w{m}": round(float(r[:, i, 1].sum() / nn_.sum()), 5) for i, m in enumerate(K_LIST)}, "kl": round(float(r[:, 1, 2].sum() / nn_.sum()), 5)}
    return res


def gc_feats(L):
    """drop the states and copies no later layer needs (lag <= MAXLAG)"""
    for c in ctx["fc"].values():
        for key in [q for q in c if (isinstance(q, int) and q < L - MAXLAG) or (isinstance(q, tuple) and q[1] <= L)]:
            del c[key]
    if L - MAXLAG - 1 >= 0 and ctx["rule"] != "probe" and (L - MAXLAG - 1) not in XKEEP:
        ctx["hs"][L - MAXLAG - 1] = None


def make_fwd(L, blk):
    def fwd(hidden_states):
        B, T, d = hidden_states.shape
        ctx["hs"].append(hidden_states)
        x = hidden_states.reshape(-1, d)
        router_logits = F.linear(x, blk.gate.weight)  # Qwen4MoeTextTopKRouter: softmax(float32), top-k, renormalised
        probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
        w, sel = torch.topk(probs, K, dim=-1)
        rule = ctx["rule"]
        if XTOK and L in XKEEP:  # xtok: the target layers' released softmax and picks, kept until the source layer runs
            ctx["xp"][L] = (probs, sel)
        if XTOK and rule == "train":
            xtok_step(L)
        elif XTOK and rule == "recall":
            xtok_recall(L)
        if rule == "trace":  # the released routing as the model runs it (top-k ids, renormalised weights)
            ctx["trace"].append((sel.view(B, T, K).to(torch.int16).cpu(), (w / w.sum(-1, keepdim=True)).view(B, T, K).half().cpu()))
        elif rule == "train":
            hit = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, sel, True)
            with torch.enable_grad():
                for n in TRAINED:
                    dev = RDEV[n]
                    z = logits_of(n, L)
                    loss = F.kl_div(F.log_softmax(z, dim=-1), on_dev(dev, ("p", L), probs), reduction="batchmean") / NL
                    loss.backward()
                    o = OPT[n][L]
                    o.step()
                    o.zero_grad(set_to_none=True)
                    a = ctx["acc"][n]
                    a[0] += loss.detach()
                    a[1] += on_dev(dev, ("hit", L), hit).gather(1, z.detach().topk(K, dim=-1).indices).float().mean()
        elif rule == "recall":
            wn = w / w.sum(-1, keepdim=True)
            for n in NAMES:
                dev = RDEV[n]
                z = logits_of(n, L)
                top = z.topk(max(K_LIST), dim=-1).indices
                s_, w_, p_ = on_dev(dev, ("sel", L), sel), on_dev(dev, ("wn", L), wn), on_dev(dev, ("p", L), probs)
                r = ctx["rec"][n]
                for i, m in enumerate(K_LIST):
                    hit = (s_[:, :, None] == top[:, None, :m]).any(-1)
                    r[i, 0] += hit.float().mean(-1).sum()
                    r[i, 1] += (w_ * hit).sum()
                    r[i, 2] += p_.gather(1, top[:, :m]).sum()
                r[:, 3] += x.shape[0]
                r[0, 3 + 1] += F.kl_div(F.log_softmax(z, dim=-1), p_, reduction="sum")  # KL(released || router), summed over rows
        elif rule == "probe":
            p = ctx["probe"]
            p["sel"].append(sel.detach().cpu())
            p["in"].append(hidden_states.detach())
            hit = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, sel, True)
            for n in NAMES:
                z = logits_of(n, L)
                p["recall"].setdefault(n, []).append(float(hit.gather(1, z.topk(K, dim=-1).indices.to(hit.device)).float().mean()))
                if L in (0, VARS[n][1], NL - 1) and n in TRAINED:
                    p["width"][f"{n}_L{L}"] = int(ROUT[n][L].lin.in_features)
        elif rule == "route":
            m, W, cap = ctx["m"], ctx["W"], ctx["cap"]
            z = logits_of(ctx["var"], L)
            pred = torch.zeros((x.shape[0], NE), dtype=torch.bool, device=z.device).scatter_(1, z.topk(m, dim=-1).indices, True).to(x.device).view(B, T, NE)
            if cap is None:  # named at t-W..t: in memory at t; a read when named now and not at t-W..t-1
                pf = pred.float()
                c = pf.cumsum(1)
                c_old = torch.cat([torch.zeros_like(c[:, : W + 1]), c[:, : -(W + 1)]], dim=1)[:, :T]
                avail = (c - c_old) > 0
                new = pred & ~((c - pf - c_old) > 0)
                reads = new.float().sum(-1).mean()
                held_ = avail.float().sum(-1).mean()
                evicted = torch.zeros((), device=x.device)
                avail = avail.view(-1, NE)
            else:  # the capped walk of router_qwen3_5_moe.py (no host sync; ties to the lowest expert id)
                assert cap >= m, "cap below the per-token name count"
                far = -(10**6)
                last_named = torch.full((B, NE), far, device=x.device)
                avail_all = torch.zeros_like(pred)
                reads, held_, evicted = (torch.zeros((), device=x.device) for _ in range(3))
                rank = torch.arange(m, device=x.device)[None, :]
                tie = torch.arange(NE, device=x.device)[None, :]
                for t in range(T):
                    nm = pred[:, t]
                    before = (t - last_named) <= W
                    reads += (nm & ~before).float().sum(-1).mean()
                    last_named = torch.where(nm, torch.full_like(last_named, t), last_named)
                    av = (t - last_named) <= W
                    over = (av.sum(-1) - cap).clamp_min(0)
                    cand = torch.where(av & ~nm, last_named, torch.full_like(last_named, 10**6))
                    idx = (cand * NE + tie).topk(m, largest=False).indices  # least recently named first
                    drop = rank < over[:, None]
                    last_named.scatter_(1, idx, torch.where(drop, torch.full_like(idx, far), last_named.gather(1, idx)))
                    av.scatter_(1, idx, av.gather(1, idx) & ~drop)
                    evicted += over.sum()
                    avail_all[:, t] = av
                    held_ += av.float().sum(-1).mean()
                reads, held_, evicted = reads / T, held_ / T, evicted / T / B
                avail = avail_all.view(-1, NE)
            hitm = avail.gather(1, sel)
            a = ctx["acc"]  # per layer: [mass share, count share, reads, held, evicted], summed over batches
            a[L] += torch.stack([(w * hitm).sum() / w.sum(), hitm.float().mean(), reads, held_, evicted]).to(a.device)
            a[NL] += 1 if L == 0 else 0
            w, sel = torch.topk(probs.masked_fill(~avail, 0.0), K, dim=-1)
        if NORM:
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-30)
        w = w.to(router_logits.dtype)
        final = blk.experts(x, sel, w)  # the fused experts (the released kernel)
        final = final + torch.sigmoid(blk.shared_expert_gate(x)) * blk.shared_expert(x)  # sigmoid-gated shared expert
        gc_feats(L)
        return final.reshape(B, T, d)

    return fwd


ORIG_FWD = [blk.forward for blk in blocks]
for L, blk in enumerate(blocks):
    blk.forward = make_fwd(L, blk)


@torch.no_grad()
def nll(data, batch=EVAL_BATCH):
    """mean next-token loss; logits in chunks of 1024 positions (the 248k-vocab logits of a whole batch are GBs)"""
    tot, n = torch.zeros((), dtype=torch.float64, device=model.lm_head.weight.device), 0
    for i in range(0, len(data), batch):
        x = data[i : i + batch].long().to(IN_DEV)
        hs = model.model(input_ids=x, use_cache=False).last_hidden_state
        hs, y = hs[:, :-1].reshape(-1, hs.shape[-1]), x[:, 1:].reshape(-1).to(hs.device)
        for j in range(0, len(y), 1024):
            lg = model.lm_head(hs[j : j + 1024]).float()
            tot += F.cross_entropy(lg, y[j : j + 1024], reduction="sum").double()
        n += len(y)
    return float(tot) / n


def gpu_mem():
    return {f"cuda:{i}": {"alloc_gb": round(torch.cuda.memory_allocated(i) / 2**30, 1), "peak_gb": round(torch.cuda.max_memory_allocated(i) / 2**30, 1),
                          "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)} for i in range(N_GPU)}


out = {"repo": REPO, "revision": REVISION, "run": RUN, "smoke": SMOKE, "data_cfg": DCFG, "data": DATA_META, "seq": SEQ, "batch": BATCH, "lr": LR,
       "warmup": WARMUP, "train_tokens_target": TRAIN_TOKENS, "loss": "KL(released softmax || router softmax) per layer, batchmean / n_layers",
       "router_inputs": {"emb": "embed_tokens output (the raw row)", "h": "mlp_hyper_connection's mixed output = the MoE block's and the released router's input",
                         "layout": "[rmsnorm(emb) * emb_norm, h_prev@L, h@L-k]"},
       "tf32": TF32, "variants": VAR_INFO, "memory_plan": PLAN, "record_bytes": RECORD_BYTES, "k": K, "n_experts": NE, "n_layers": NL,
       "gpu": [torch.cuda.get_device_name(i) for i in range(N_GPU)] or ["cpu"], "jobs": []}
if DATA_DIR:
    out["data_dir"] = DATA_DIR
RES = os.path.join(RUN_DIR, "results.json")
if os.path.exists(RES):
    try:
        old = json.load(open(RES))
        if old.get("data_cfg") == DCFG and list(old.get("variants", {})) == NAMES:
            for k_ in ("probe", "ref", "closed_loop", "curve", "heldout_final", "training", "grid_vars", "jobs"):
                if k_ in old:
                    out[k_] = old[k_]
    except Exception as e:  # noqa: BLE001
        log("RESULTS_UNREADABLE", error=repr(e)[:200])
out.setdefault("closed_loop", [])
out["jobs"].append({"job": E("SLURM_JOB_ID"), "step": E("SLURM_STEP_ID"), "restart": E("RESTART_COUNT", "0"), "node": os.uname().nodename, "gpu": out["gpu"],
                    "start": time.strftime("%Y-%m-%d %H:%M:%S")})


def save():
    json.dump(out, open(RES + ".tmp", "w"))
    os.replace(RES + ".tmp", RES)
    mirror(RES)


@torch.no_grad()
def run_probe():
    """32 tokens: the block's input is mlp_hyper_connection's mixed output, the released gate's top-8 equals ours, the
    replaced forward reproduces the released logits, a known sentence, untrained recall, memory"""
    rec = {"gpu_mem_after_load": gpu_mem() if N_GPU else None, "layer_device": sorted({str(d) for d in MDEV}), "router_devices": sorted(set(RDEV.values()))}
    x = EVALS[PARTS[0]][0, :32].long().unsqueeze(0).to(IN_DEV)
    gate_sel, hc_out = [], []
    hooks = [b.gate.register_forward_hook(lambda m, i, o: gate_sel.append(o[2].detach().cpu())) for b in blocks]  # the released pass only
    for L, blk in enumerate(blocks):
        blk.forward = ORIG_FWD[L]
    ctx["rule"] = "orig"
    ref = model(input_ids=x, use_cache=False).logits.float()
    for h in hooks:
        h.remove()
    for L, blk in enumerate(blocks):
        blk.forward = make_fwd(L, blk)
    hooks = [layer.mlp_hyper_connection.register_forward_hook(lambda m, i, o: hc_out.append(o[0].detach())) for layer in model.model.layers]
    ctx["rule"], ctx["probe"] = "probe", {"sel": [], "in": [], "recall": {}, "width": {}}
    lg = model(input_ids=x, use_cache=False).logits.float()
    for h in hooks:
        h.remove()
    p = ctx["probe"]
    ctx["rule"] = "orig"
    rec["hook_identity"] = {"mlp_hyper_connection_mixed_eq_block_in": len(hc_out) == len(p["in"]) == NL and all(torch.equal(a, b) for a, b in zip(hc_out, p["in"])),
                            "released_gate_topk_eq_ours": len(gate_sel) == NL and all(torch.equal(a.sort(-1).values, b.sort(-1).values) for a, b in zip(gate_sel, p["sel"]))}
    rec["block_input_shape"] = list(p["in"][0].shape)
    rec["replaced_vs_released_logits_max_abs"] = float((lg - ref).abs().max())
    rec["router_input_width"] = p["width"]
    rec["untrained_router_recall"] = {n: round(float(np.mean(r)), 4) for n, r in p["recall"].items()}
    rec["chance_recall"] = round(K / NE, 4)
    s = torch.tensor([enc("The capital of France is")], device=IN_DEV)
    rec["known_sentence_top5"] = [tok.decode([t]) for t in model(input_ids=s, use_cache=False).logits[0, -1].float().topk(5).indices.tolist()]
    ids = torch.tensor([enc("The quick brown fox jumps over the lazy dog. Water boils at 100 degrees Celsius at sea level.")], device=IN_DEV)
    lg2 = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
    rec["known_sentence_loss"] = float(F.cross_entropy(lg2, ids[0, 1:].to(lg2.device)))
    rec["probe_s"] = round(time.time() - t00)
    rec["gpu_mem_after_probe"] = gpu_mem() if N_GPU else None
    log("PROBE", **rec)
    out["probe"] = rec
    ok = all(rec["hook_identity"].values()) and rec["block_input_shape"][-1] == D and rec["replaced_vs_released_logits_max_abs"] < 1e-2
    if KNOWN_CHECK and (not any("Paris" in t for t in rec["known_sentence_top5"]) or not rec["known_sentence_loss"] < 4.0):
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


@torch.no_grad()
def dump_traces(n_windows):
    """the released routing of the first n_windows held-out windows of every part: RUN_DIR/traces/<part>.npz with ids
    [n, SEQ] int32, sel [n, SEQ, layers, k] int16 (expert ids), w [n, SEQ, layers, k] float16 (renormalised weights)"""
    tdir = os.path.join(RUN_DIR, "traces")
    os.makedirs(tdir, exist_ok=True)
    for d, data in EVALS.items():
        path = os.path.join(tdir, f"{d}.npz")
        if os.path.exists(path):
            continue
        x_all = data[:n_windows]
        sels, ws = [], []
        for i in range(0, len(x_all), BATCH):
            ctx["rule"], ctx["trace"] = "trace", []
            model.model(input_ids=x_all[i : i + BATCH].long().to(IN_DEV), use_cache=False)
            ctx["rule"] = "orig"
            assert len(ctx["trace"]) == NL
            sels.append(torch.stack([a for a, _ in ctx["trace"]], dim=2))
            ws.append(torch.stack([b for _, b in ctx["trace"]], dim=2))
        with open(path + ".tmp", "wb") as fh:
            np.savez(fh, ids=x_all.numpy().astype(np.int32), sel=torch.cat(sels).numpy(), w=torch.cat(ws).numpy(), n_experts=np.array(NE), top_k=np.array(K),
                     layers=np.array(NL), repo=np.array(REPO), part=np.array(d), what=np.array("released router top-k (softmax over all experts, renormalised) per layer, held-out windows"))
        os.replace(path + ".tmp", path)
        log("TRACE", part=d, windows=len(x_all), tokens=int(x_all.numel()), path=path, mb=round(os.path.getsize(path) / 2**20, 1))
    ctx["trace"] = None


if TRACE_WINDOWS:
    dump_traces(TRACE_WINDOWS)


@torch.no_grad()
def heldout_recall(n_windows, batch=BATCH):
    """open loop (released routing): per variant and domain, recall@m of the released top-8, its weight mass and the
    released softmax mass inside the router's top-m"""
    res = {n: {} for n in NAMES}
    for d, data in EVALS.items():
        ctx["rule"] = "recall"
        ctx["rec"] = {n: torch.zeros((len(K_LIST), 5), dtype=torch.float64, device=RDEV[n]) for n in NAMES}
        if XTOK:
            ctx["xrec"] = {n: torch.zeros((len(XTOK_TARGETS), len(K_LIST), 3), dtype=torch.float64, device=XDEV) for n in XNAMES}
        for i in range(0, min(n_windows, len(data)), batch):
            model.model(input_ids=data[i : min(i + batch, n_windows)].long().to(IN_DEV), use_cache=False)
        ctx["rule"] = "orig"
        for n in XNAMES:
            XRES_LAST.setdefault(n, {})[d] = summarize_x(ctx["xrec"][n].cpu().numpy())
        for n in NAMES:
            r = ctx["rec"][n].cpu().numpy()
            res[n][d] = {}
            for i, m in enumerate(K_LIST):
                res[n][d].update({f"r{m}": round(r[i, 0] / r[i, 3], 5), f"w{m}": round(r[i, 1] / r[i, 3], 5), f"p{m}": round(r[i, 2] / r[i, 3], 5)})
            res[n][d]["kl"] = round(r[0, 4] / r[0, 3], 5)  # per row and layer (r[0, 3] counts rows x layers)
    for n in XNAMES:
        res[n] = json.loads(json.dumps(XRES_LAST[n]))
    return res


# ---------------------------------------------------------------- reference losses (released bf16)
REF_KEY = {"windows": GRID_WINDOWS, "batch": EVAL_BATCH}
if out.get("ref", {}).get("key") != REF_KEY:
    t0 = time.time()
    ctx["rule"] = "orig"
    out["ref"] = {"key": REF_KEY, "loss": {d: nll(v[:GRID_WINDOWS]) for d, v in EVALS.items()}, "s": None}
    out["ref"]["s"] = round(time.time() - t0)
    save()
log("REF", **out["ref"])

# ---------------------------------------------------------------- training
steps = len(TRAIN) // BATCH
CKPT = os.path.join(RUN_DIR, "ckpt.pt")
TKEY = {"variants": NAMES, "xtok": {n: XINFO[n] for n in XNAMES}, "data": DCFG, "lr": LR, "warmup": WARMUP, "steps": steps, "batch": BATCH, "seed": SEED}
SNAP_AT = {-(-t // (BATCH * SEQ)) * BATCH * SEQ for t in SNAP_TOKENS if t < steps * BATCH * SEQ}  # rounded up to whole steps


def heldout_mean(h):
    r = {n: {m: round(float(np.mean([h[n][d][m] for d in EVALS])), 4) for m in ("r8", "r12", "r16", "w12", "kl")} for n in NAMES}
    r.update({n: {m: round(float(np.mean([h[n][d]["all"][m] for d in EVALS])), 4) for m in ("r8", "r12", "r16", "kl")} for n in XNAMES})
    return r


def export_variant(n, path, fp16):
    """one trained variant -> npz (float32, or float16 as the published sources); returns the path"""
    if n in XNAMES:  # keys {i}.lin.*, {i}.mlp.* for target XTOK_TARGETS[i]
        arr = {f"{i}.{kk}": t_.detach().float().cpu().numpy() for i in range(len(XTOK_TARGETS)) for kk, t_ in XR[n][i].state_dict().items()}
        meta = dict(__lag__=np.array(-1), __feats__=np.array("xtok"), __hidden__=np.array(XHID), __variant__=np.array(n), __source_layer__=np.array(XAT[n]),
                    __targets__=np.array(XTOK_TARGETS), __predicts__=np.array("token t+1's released routing at the target layers"),
                    __input_layout__=np.array("[h_t@S (token t's MoE-block input at the source layer S), h_t@a (at the target layer a)]"))
    else:
        f, k, H = VARS[n]
        arr = {f"{L}.{kk}": v.detach().float().cpu().numpy() for L in range(NL) for kk, v in ROUT[n][L].state_dict().items()}
        meta = dict(__lag__=np.array(k), __feats__=np.array("fullple" if n in PLE else f), __variant__=np.array(n))
        if n in PLE:
            meta["__input_layout__"] = np.array(VAR_INFO[n]["inputs"])
    if fp16:
        arr = {kk: v.astype(np.float16) for kk, v in arr.items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as fh:
        np.savez(fh, **meta, **arr)
    os.replace(path + ".tmp", path)
    return path


def export_name(n):
    if n in XNAMES or n in PLE or n not in VARS:
        return f"q4m_router_{n}"
    f, k, H = VARS[n]
    return f"q4m_router_{f}_k{k}_h{H}" if n == f"{f}_k{k}_h{H}" else f"q4m_router_{n}"


@torch.no_grad()
def snapshot(tokens, step):
    """every variant's routers (float16 npz) and their held-out metrics on every held-out window, under
    RUN_DIR/snap/t<M>M/ (metrics.json written last: a folder with it is complete)"""
    if str(tokens) in out.setdefault("snapshots", {}):
        return
    t0 = time.time()
    sdir = os.path.join(RUN_DIR, "snap", f"t{tokens // 10**6:03d}M")
    files = {n: os.path.basename(export_variant(n, os.path.join(sdir, export_name(n) + "_fp16.npz"), True)) for n in TRAINED + XNAMES}
    h = heldout_recall(N_HELD, EVAL_BATCH)
    met = {"tokens": tokens, "step": step, "windows_per_part": N_HELD, "files": files, "heldout_mean": heldout_mean(h), "heldout": h,
           "metrics": "r<m>: share of the released top-k inside the router's top m; w<m>: their renormalised weight; p<m>: released softmax mass; kl: KL(released || router) per layer"}
    json.dump(met, open(os.path.join(sdir, "metrics.json.tmp"), "w"))
    os.replace(os.path.join(sdir, "metrics.json.tmp"), os.path.join(sdir, "metrics.json"))
    mirror(os.path.join(sdir, "metrics.json"))
    out["snapshots"][str(tokens)] = {"dir": sdir, "step": step, "heldout_mean": met["heldout_mean"], "s": round(time.time() - t0)}
    log("SNAPSHOT", tokens=tokens, step=step, dir=sdir, s=round(time.time() - t0), heldout_mean=met["heldout_mean"])
    save()
DONE_FLAG = os.path.join(RUN_DIR, "trained.json")


def lr_at(step, rewarm_from):
    base = LR * min(1.0, (step + 1) / max(1, WARMUP)) if step < WARMUP else LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / max(1, steps - WARMUP))))
    if rewarm_from is not None and step - rewarm_from < REWARM:
        base *= (step - rewarm_from + 1) / REWARM
    return base


def save_ckpt(step):
    t0 = time.time()
    blob = {"key": TKEY, "step": step, "state": {n: {k: v.detach().cpu() for k, v in ROUT[n].state_dict().items()} for n in TRAINED}, "curve": out.get("curve", []),
            "xstate": {n: {k: v.detach().cpu() for k, v in XR[n].state_dict().items()} for n in XNAMES}, "snaps": out.get("snapshots", {})}
    if CKPT_OPT:
        blob["opt"] = {n: [o.state_dict() for o in OPT[n]] for n in TRAINED}
        blob["xopt"] = {n: [o.state_dict() for o in XOPT[n]] for n in XNAMES}
    torch.save(blob, CKPT + ".tmp")
    os.replace(CKPT + ".tmp", CKPT)
    mirror(CKPT)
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
    for n in XNAMES:
        XR[n].load_state_dict(blob["xstate"][n])
    has_opt = "opt" in blob
    if has_opt:
        for n in TRAINED:
            for o, s in zip(OPT[n], blob["opt"][n]):
                o.load_state_dict(s)
        for n in XNAMES:
            for o, s in zip(XOPT[n], blob["xopt"][n]):
                o.load_state_dict(s)
    out["curve"] = blob.get("curve", [])
    out["snapshots"] = blob.get("snaps", {})
    log("RESUMED", step=blob["step"], adam_state=has_opt)
    return blob["step"], has_opt


trained_now = False
if os.path.exists(DONE_FLAG) and json.load(open(DONE_FLAG)).get("key") == TKEY and os.path.exists(CKPT):
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    for n in TRAINED:
        ROUT[n].load_state_dict(blob["state"][n])
    for n in XNAMES:
        XR[n].load_state_dict(blob["xstate"][n])
    del blob
    log("TRAINED_ALREADY", ckpt=CKPT)
elif TRAINED or XNAMES:
    trained_now = True
    make_opts()
    start, had_opt = load_ckpt()
    rewarm = None if (start == 0 or had_opt) else start
    if start == 0:  # a fresh run: nothing measured with other routers survives
        out["curve"], out["closed_loop"] = [], []
        out.pop("heldout_final", None)
    tr = out.setdefault("training", {})
    tr.update(steps=steps, tokens_per_step=BATCH * SEQ)
    t0, tok_done, ev_s, logged = time.time(), 0, 0.0, None
    if N_GPU:
        for i in range(N_GPU):
            torch.cuda.reset_peak_memory_stats(i)

    def new_acc():
        if XTOK:
            ctx["xacc"] = {n: [torch.zeros((), device=XDEV), torch.zeros((), device=XDEV)] for n in XNAMES}
        return {n: [torch.zeros((), device=RDEV[n]), torch.zeros((), device=RDEV[n])] for n in TRAINED}

    ctx["acc"], n_acc = new_acc(), 0
    step = start - 1
    for step in range(start, steps):
        lr = lr_at(step, rewarm)
        for o in [o for n in TRAINED for o in OPT[n]] + [o for n in XNAMES for o in XOPT[n]]:
            for g in o.param_groups:
                g["lr"] = lr
        x = TRAIN[step * BATCH : (step + 1) * BATCH].long().to(IN_DEV)
        ctx["rule"] = "train"
        with torch.no_grad():
            model.model(input_ids=x, use_cache=False)  # the decoder only; every router steps inside its block
        ctx["rule"] = "orig"
        n_acc += 1
        tok_done += x.numel()
        do_eval = (step + 1) % EVAL_EVERY == 0 or step + 1 == steps
        if (step + 1) % LOG_EVERY == 0 or do_eval:
            el = time.time() - t0 - ev_s
            rec = {"step": step + 1, "tokens": (step + 1) * BATCH * SEQ, "lr": lr, "tok_per_s": round(tok_done / max(el, 1e-9)),
                   "train": {n: {"kl_sum": round(float(a[0]) / n_acc, 5), "recall8": round(float(a[1]) / n_acc / NL, 4)} for n, a in ctx["acc"].items()},
                   "eta_h": round((steps - step - 1) * BATCH * SEQ / max(1, tok_done / max(el, 1e-9)) / 3600, 2)}
            if XTOK:
                rec["train_x"] = {n: {"kl_sum": round(float(a[0]) / n_acc, 5), "recall8": round(float(a[1]) / n_acc, 4)} for n, a in ctx["xacc"].items()}
            ctx["acc"], n_acc = new_acc(), 0
            if logged is None and N_GPU:
                rec["gpu_mem"] = gpu_mem()
            logged = True
            if do_eval:
                te = time.time()
                rec["heldout"] = heldout_recall(RECALL_WINDOWS)
                rec["heldout_s"] = round(time.time() - te)
                ev_s += time.time() - te
            out["curve"].append(rec)
            log("STEP", **{k: v for k, v in rec.items() if k != "heldout"}, **({"heldout_mean": heldout_mean(rec["heldout"])} if "heldout" in rec else {}))
            save()
        if (step + 1) * BATCH * SEQ in SNAP_AT:
            ts = time.time()
            snapshot((step + 1) * BATCH * SEQ, step + 1)
            ev_s += time.time() - ts
        if CKPT_EVERY and (step + 1) % CKPT_EVERY == 0 and step + 1 < steps:
            ts = time.time()
            save_ckpt(step + 1)
            ev_s += time.time() - ts
            if STOP_AFTER_STEP and step + 1 >= STOP_AFTER_STEP:
                log("STOP_AFTER_STEP", step=step + 1)
                save()
                sys.exit(0)
    tr.update(final_step=step + 1, train_s=round(time.time() - t0), mean_tok_per_s=round(tok_done / max(time.time() - t0 - ev_s, 1e-9)),
              gpu_mem_peak=gpu_mem() if N_GPU else None, resumed_from=start, rewarm_from=rewarm)
    save_ckpt(step + 1)
    json.dump({"key": TKEY, "step": step + 1}, open(DONE_FLAG, "w"))
    mirror(DONE_FLAG)
    save()
OPT.clear()  # free the Adam state (half the router memory) before the evaluations
XOPT.clear()
if N_GPU:
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- export
EXP_DIR = os.path.join(RUN_DIR, "export")
os.makedirs(EXP_DIR, exist_ok=True)
exp = (TRAINED + XNAMES) if EXPORT_VARS == "all" else [n for n in EXPORT_VARS.split() if n in TRAINED or n in XNAMES]
out["export"] = {}
for n in exp:
    path = os.path.join(EXP_DIR, export_name(n) + ".npz")
    half = path[:-4] + "_fp16.npz"  # the published routers' sources are float16 (export_routers.py fp16): the same cast
    if trained_now or not os.path.exists(path) or not os.path.exists(half):
        export_variant(n, path, False)
        export_variant(n, half, True)
        chk = np.load(path)
        if n not in XNAMES:
            f, k, H = VARS[n]
            assert int(chk["__lag__"]) == k and chk["0.lin.weight"].shape == (NE, n_in_of(n, 0))
    out["export"][n] = {"path": path, "fp16": half, "bytes": os.path.getsize(path),
                        "inputs": XINFO[n]["inputs"] if n in XNAMES else VAR_INFO[n].get("inputs", "[emb_norm(emb), h_prev@L, h@L-k]; L<k: [emb_norm(emb), h_prev@L]" if VARS[n][0] == "full" else "[emb_norm(emb), h@L-k]; L<k: [emb_norm(emb)]")}
    if n in VARS and not VARS[n][2]:
        out["export"][n]["keys"] = "{L}.emb_norm.weight, {L}.lin.weight, {L}.lin.bias (no mlp.*: the direct path only)"
save()
log("EXPORTED", files={n: v["path"] for n, v in out["export"].items()})

# ---------------------------------------------------------------- held-out recall on every held-out window
if "heldout_final" not in out:
    t0 = time.time()
    out["heldout_final"] = {"windows": N_HELD, "res": heldout_recall(N_HELD, EVAL_BATCH)}
    out["heldout_final"]["mean"] = heldout_mean(out["heldout_final"]["res"])
    out["heldout_final"]["s"] = round(time.time() - t0)
    save()
    met = {"tokens": steps * BATCH * SEQ, "step": steps, "final": True, "windows_per_part": N_HELD, "files": {n: os.path.basename(v["fp16"]) for n, v in out["export"].items()},
           "heldout_mean": out["heldout_final"]["mean"], "heldout": out["heldout_final"]["res"]}
    json.dump(met, open(os.path.join(EXP_DIR, "metrics.json"), "w"))
    mirror(os.path.join(EXP_DIR, "metrics.json"))
log("HELDOUT_FINAL", **out["heldout_final"]["mean"])


# ---------------------------------------------------------------- closed loop
def parse_cell(s):
    v = s.split(":")
    return int(v[0]), int(v[1]), (int(v[2].lstrip("c")) if len(v) > 2 and v[2] not in ("none", "") else None)


def cell_done(n, cell):
    return any(r["var"] == n and (r["m"], r["W"], r["cap"]) == tuple(cell) for r in out["closed_loop"])


def run_cell(n, cell, tag):
    if cell_done(n, cell):
        return
    m, W, cap = cell
    t0 = time.time()
    r = {"var": n, "feats": VARS[n][0], "lag": VARS[n][1], "hidden": VARS[n][2], "m": m, "W": W, "cap": cap, "tag": tag, "windows": GRID_WINDOWS, "domains": {}}
    for d, data in EVALS.items():
        dev = MDEV[0]
        ctx["rule"], ctx["var"], ctx["m"], ctx["W"], ctx["cap"] = "route", n, m, W, cap
        ctx["acc"] = torch.zeros((NL + 1, 5), dtype=torch.float64, device=dev)
        loss = nll(data[:GRID_WINDOWS])
        ctx["rule"] = "orig"
        a = ctx["acc"].cpu().numpy()
        nb = a[NL, 0]
        per = a[:NL] / nb  # per layer means over batches
        reads = float(per[:, 2].mean())
        r["domains"][d] = {"loss": loss, "delta": loss - out["ref"]["loss"][d], "share_mass": float(per[:, 0].mean()), "share_count": float(per[:, 1].mean()),
                           "reads_per_layer": reads, "mb_per_token": reads * NL * RECORD_BYTES / 1e6, "held_experts": float(per[:, 3].sum()),
                           "evicted_per_token": float(per[:, 4].sum()), "share_mass_by_layer": [round(float(v), 4) for v in per[:, 0]]}
    r["s"] = round(time.time() - t0)
    out["closed_loop"].append(r)
    save()
    log("CELL", var=n, m=m, W=W, cap=cap, tag=tag, s=r["s"], **{d: {k: round(v, 4) for k, v in x.items() if k != "share_mass_by_layer"} for d, x in r["domains"].items()})


def mean_delta(n, cell):
    rs = [r for r in out["closed_loop"] if r["var"] == n and (r["m"], r["W"], r["cap"]) == tuple(cell)]
    return float(np.mean([x["delta"] for x in rs[0]["domains"].values()])) if rs else float("inf")


base = parse_cell(BASE_CELL)
if BASE_VARS == "all":
    bvars = NAMES
elif BASE_VARS == "lag_max":
    bvars = [n for n in NAMES if VARS[n][1] == GRID_LAG] or NAMES[:1]
else:
    bvars = [n for n in BASE_VARS.split() if n in NAMES]
for n in bvars:
    run_cell(n, base, "base")
if GRID_VARS == "auto":
    gv = []
    for f in ("full", "nolast"):
        c = sorted([n for n in bvars if VARS[n][0] == f and VARS[n][1] == GRID_LAG], key=lambda n: mean_delta(n, base))
        if c:
            gv.append(c[0])
    rest = sorted([n for n in bvars if n not in gv], key=lambda n: mean_delta(n, base))
    gv = (gv + rest)[:GRID_N_AUTO]
elif GRID_VARS.strip() in ("", "none"):
    gv = []
else:
    gv = [n for n in GRID_VARS.split() if n in NAMES]
out["grid_vars"] = gv
cells = [parse_cell(c) for c in GRIDX.split()] if GRIDX else \
    [(m, W, None) for m in GRID_M for W in GRID_W] + [(m, W, int(c)) for c in GRID_CAPS if c != "none" for m in GRID_M for W in GRID_W if int(c) >= m]
log("GRID", vars=gv, cells=len(cells), base={n: round(mean_delta(n, base), 4) for n in bvars})
for n in gv:
    for cell in cells:
        run_cell(n, cell, "grid")
out["total_s_last_job"] = round(time.time() - t00)
save()
print("Q4M_ROUTER_DONE " + RES, flush=True)
