"""Early routers for Qwen/Qwen3.6-35B-A3B (qwen3_5_moe, transformers' Qwen3_5MoeForCausalLM on the TEXT config).

Trains, by imitation of the frozen model's own routers, the routers that name each layer's experts k layers early, and
exports them as npz (train/export_routers.py turns an export into the weight repository's router container, from which
the engine derives its 8-bit file). The published routers come from two runs of this script:
  mlp_k1_h512 .. mlp_k4_h512   the default configuration (variants full_k<k>_h512, 120M tokens)
  linear_k1 .. linear_k4       LIN="1 2 3 4" (variants lin_k<k>), on the first run's data (DATA_DIR), see train/README.md

The model: 40 decoder layers (3 Gated DeltaNet + 1 gated attention, repeated), each with Qwen3_5MoeSparseMoeBlock
(transformers models/qwen3_5_moe/modeling_qwen3_5_moe.py, 5.23.0.dev0): the block's input is the
post_attention_layernorm output; Qwen3_5MoeTopKRouter computes logits = x @ gate.weight.T, softmax in float32, top-8,
renormalised to sum 1, cast back to the logits' dtype (bf16); Qwen3_5MoeExperts (fused gate_up_proj / down_proj,
grouped_mm) applies them; the shared expert is added with a sigmoid gate (sigmoid(shared_expert_gate(x)) *
shared_expert(x)). We replace the block's forward with the same computation (checked bit for bit in the probe) plus the
router training / evaluation rules. All released weights stay frozen.

Router for layer L (LagRouter, as in router_qwen4_exp.py: RMSNorm on the embedding, a linear skip path + a GELU MLP):
  feats "full"    [embedding, previous token's MoE input at L, this token's MoE input at L-k]   (L < k: first two only)
  feats "nolast"  [embedding, this token's MoE input at L-k]                                      (L < k: embedding only)
"nolast" is for multi-token steps (MTP drafts), where the previous token's state at L does not exist yet.
Cheaper variants (all off by default; the linear routers' run sets LIN): TRANSPLANT="1 2 3 4" -> transplant_k<k>, layer L's
released gate (fp32) on this token's MoE input at L-k, no parameters (L < k: the previous token's MoE input at L, the same
lag-less fallback as "full"); PREVTOK=1 -> prevtok, layer L's released gate on the previous token's MoE input at L;
LIN="1 2 3 4" -> lin_k<k>, "full" inputs, the direct path only (hidden 0); LINGATE="1 2 3 4" -> lingate_k<k>, lin_k with
the lag block (L < k: the prev block) initialised to layer L's released gate and everything else zero (= transplant_k at
step 0, checked in the probe and on held-out windows); MLPGATE="2:512 4:512" -> mlpgate_k<k>_h<H>, the full design with
its direct path initialised as lingate. DATA_DIR: read another run's tokenized data cache (read only).
Target: the released router's distribution; loss: KL(released softmax || router softmax) per layer. Every variant
(FEATS x LAGS x HIDDEN + EXTRA) is trained in ONE pass; they share nothing, so each (variant, layer) router has its own AdamW and steps right after its backward inside the block forward (identical maths
to one step per batch, but no gradient for all 6.7B router parameters is ever held at once: 12 B/param instead of 16).

Data: five parts, held-out windows disjoint from training (separate split, or a hash of the document / repository /
task id), tokenized once and cached under RUN_DIR/data:
  wiki   Salesforce/wikitext wikitext-103-raw-v1 (train / test), plain text
  web    HuggingFaceFW/fineweb-edu sample-10BT, plain text, held out by hash of the doc id
  chat   HuggingFaceH4/ultrachat_200k (train_sft / test_sft), the model's chat template
  code   common-pile/stackv2_edu_filtered (openly licensed Stack v2 files), 19 shards round-robin over 15 languages,
         plain file contents, held out by hash of the repository
  agent  the model's chat template with native tools / tool calls: NousResearch/hermes-function-calling-v1
         (func_calling, glaive_func_calling, json_mode_agentic, json_mode_singleturn; Hermes <tool_call> JSON parsed into
         tool_calls), nebius/SWE-rebench-openhands-trajectories (OpenHands, OpenAI tool format) and
         SWE-bench/SWE-smith-trajectories (split "tool"), mixed by tokens (AGENT_MIX); long transcripts are cut to one
         AGENT_CAP-token slice at a seeded offset; held out by hash of the task id

During training, every EVAL_EVERY steps, held-out recall@8/12/16 (share of the released top-8 inside the router's
top-m), the released top-8 weight mass inside top-m and the released softmax mass inside top-m are logged per domain
and variant to RUN_DIR/results.json. Checkpoints go to RUN_DIR/ckpt.pt (a restarted run resumes from it); the trained
routers are exported per variant to RUN_DIR/export/q36_router_<feats>_k<lag>_h<hidden>.npz (other variants:
q36_router_<variant>.npz) in the key layout ("{L}.emb_norm.weight", "{L}.lin.*", "{L}.mlp.*", "__lag__") plus
"__feats__". Nothing is uploaded anywhere.

Closed loop (released router chooses among the experts in memory; an expert is in memory at t if the router named it
within t-W..t, at most cap per layer, least recently named dropped first): a base cell (BASE_CELL) for every variant,
then the grid (GRID_M x GRID_W x GRID_CAPS) for the GRID_VARS variants (auto: best full and best nolast at the
largest lag by the base cell, and the best other variant). Per domain: loss gap vs released bf16, in-memory share by
count and by mass, new reads per layer per token, MB/token at RECORD_BYTES, experts held.

SMOKE=1: the whole path at small scale (200 steps, small evaluations). TINY=1: a random 8-layer model on the CPU (logic
test). DATA_ONLY=1: build (and cache) the data, then exit. DATA_SYNTH=1: random token windows instead of the datasets.
Without a GPU everything runs on the CPU (slow; for small models such as the repository's tiny test models).
"""
import ast, atexit, itertools, json, math, os, random, re, shutil, signal, sys, time, zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402

_cli.parse(__doc__, __file__, [
    ("--repo", "REPO", None, "Hugging Face repository of the release (default Qwen/Qwen3.6-35B-A3B)"),
    ("--model-dir", "LOCAL_SRC", None, "a local copy of the release (config, tokenizer, safetensors) instead of downloading REPO"),
    ("--run", "RUN", None, "run name (default q36_r_main, or q36_r_smoke with SMOKE=1)"),
    ("--run-dir", "RUN_DIR", None, "where the data cache, checkpoints, exports and results.json go (default runs/RUN)"),
    ("--data-dir", "DATA_DIR", None, "another run's tokenized data cache, read only (its data configuration must match)"),
    ("--work-dir", "LOCAL", None, "scratch space for downloads and dataset streams (default: a new folder in the temp dir, deleted at exit)"),
    ("--hf-cache", "HF_CACHE", None, "where the release is downloaded (default WORK_DIR/hf)"),
    ("--results-copy", "OUT_COPY", None, "also copy results.json to this file after every save"),
])

t00 = time.time()
E = os.environ.get
REPO = E("REPO", "Qwen/Qwen3.6-35B-A3B")
SMOKE = bool(int(E("SMOKE", "0")))
TINY = bool(int(E("TINY", "0")))  # random tiny model on the CPU: a logic test of every path below
DATA_ONLY = bool(int(E("DATA_ONLY", "0")))
DATA_SYNTH = bool(int(E("DATA_SYNTH", "0")))  # random token windows instead of the datasets (TINY tests)
RUN = E("RUN", "q36_r_smoke" if SMOKE else "q36_r_main")
RUN_DIR = E("RUN_DIR", os.path.join("runs", RUN))
OUT_COPY = E("OUT_COPY", "")  # optional: a copy of results.json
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
FEATS = E("FEATS", "full nolast").split()
LAGS = [int(k) for k in E("LAGS", "1 2 3 4").split()]
HIDDEN = [int(h) for h in E("HIDDEN", "1024 2048").split()]
EXTRA = E("EXTRA", "full:1:512 full:2:512 full:3:512 full:4:512").split()  # feats:lag:hidden
# Cheaper variants (the linear routers' run sets LIN). All empty by default, so the default variant set and its behaviour are unchanged.
TRANSPLANT = [int(k) for k in E("TRANSPLANT", "").split()]  # transplant_k<k>: no parameters; layer L's released gate on this token's MoE input at L-k (L<k: as prevtok)
PREVTOK = bool(int(E("PREVTOK", "0")))  # prevtok: no parameters; layer L's released gate on the previous token's MoE input at L
LIN = [int(k) for k in E("LIN", "").split()]  # lin_k<k>: feats full, the direct path only (no hidden layer), default init
LINGATE = [int(k) for k in E("LINGATE", "").split()]  # lingate_k<k>: as lin_k, initialised to transplant_k (see GATE_INIT)
MLPGATE = E("MLPGATE", "").split()  # "lag:hidden" -> mlpgate_k<lag>_h<hidden>: the full design, direct path initialised as lingate
DATA_DIR = E("DATA_DIR", "")  # another run's tokenized data cache, read only (must match the data config exactly)
LR =float(E("LR", "1e-3"))
WARMUP = int(E("WARMUP", "200"))  # linear warmup steps, then cosine to 0.1 x LR (router_qwen4_exp.py: cosine only)
REWARM = int(E("REWARM", "100"))  # after a resume without Adam state, ramp the LR again over this many steps
TF32 = bool(int(E("TF32", "1")))  # float32 router matmuls on tensor cores (the released model is bf16, unaffected)
SEED = int(E("SEED", "0"))
LOG_EVERY = int(E("LOG_EVERY", "10" if SMOKE else "50"))
EVAL_EVERY = int(E("EVAL_EVERY", "100" if SMOKE else "500"))
CKPT_EVERY = int(E("CKPT_EVERY", "100" if SMOKE else "1000"))
CKPT_OPT = bool(int(E("CKPT_OPT", "0")))  # also checkpoint Adam moments (2x the parameter bytes)
STOP_AFTER_STEP = int(E("STOP_AFTER_STEP", "0"))  # exit 0 right after the checkpoint at this step (the smoke's restart test)
PLATEAU_TOL = float(E("PLATEAU_TOL", "0"))  # > 0: stop once mean held-out recall@12 gains < tol over PLATEAU_EVALS evals
PLATEAU_EVALS = int(E("PLATEAU_EVALS", "4"))
MIN_TOKENS = int(float(E("MIN_TOKENS", "100e6")))
K_LIST = (8, 12, 16)
RECORD_BYTES = int(E("RECORD_BYTES", "1769472"))  # one int4 expert record of the store
BASE_CELL = E("BASE_CELL", "12:3")
GRID_M = [int(v) for v in E("GRID_M", "8 12 16").split()]
GRID_W = [int(v) for v in E("GRID_W", "3 7 15").split()]
GRID_CAPS = E("GRID_CAPS", "none 32 64 96").split()
GRIDX = E("GRIDX", "")  # explicit cells "m:W[:cNN] ..." (the smoke: two cells)
GRID_VARS = E("GRID_VARS", "auto")  # "auto" or variant names
GRID_N_AUTO = int(E("GRID_N_AUTO", "1" if SMOKE else "3"))
GRID_LAG = int(E("GRID_LAG", str(max(LAGS))))
BASE_VARS = E("BASE_VARS", "lag_max" if SMOKE else "all")  # which variants get the base cell: all, lag_max, or names
EXPORT_VARS = E("EXPORT_VARS", "first2" if SMOKE else "all")  # smoke: one full and one nolast (the files are GBs)
RESERVE_GB = float(E("RESERVE_GB", "5"))  # per GPU: activations, the routers' transient tensors, allocator slack
KNOWN_CHECK = bool(int(E("KNOWN_CHECK", "0" if TINY else "1")))
PROBE_ONLY = bool(int(E("PROBE_ONLY", "0")))
# ---- experimental variants (off by default; not used for the published routers)
LOAD_NPZ_DIRS = E("LOAD_NPZ_DIRS", "").split()  # trained variants loaded from these runs' export dirs (no training, no export)
STEPS_CAP = int(E("STEPS_CAP", "0"))  # > 0: train only the first STEPS_CAP steps of the data, LR schedule over those steps
LINOBJ = E("LINOBJ", "").split()  # "obj:lag" -> lin<obj>_k<lag>, a linear router ("full" inputs, hidden 0) trained with objective
#   a = the imitation loss (KL to the released softmax); b = KL to the released top-K weights (renormalised, zero elsewhere);
#   c = b restricted to the released picks absent from a simulated cache (per-layer LRU over the released picks, OBJ_CACHE_GB
#       split evenly over the layers); d = a + a heavy-pick head (BCE: released weight > OBJ_HEAVY_W)
OBJ_CACHE_GB = float(E("OBJ_CACHE_GB", "5"))
OBJ_HEAVY_W = float(E("OBJ_HEAVY_W", "0.1"))
# Stand-in for replaced experts: per layer a small resident module S_L([x, m]) -> D, x = the MoE-block input, m = the released
# renormalised weights of the missing light picks (zero elsewhere, [NE]); trained (experts frozen) to output their weighted
# contribution sum_e m_e expert_e(x). Training: STANDIN_HIDDEN sizes, each light pick (weight <= STANDIN_MAXW) dropped with
# probability STANDIN_DROP_P; exports RUN_DIR/export/q36_standin_h<H>.npz.
STANDIN_HIDDEN = [int(v) for v in E("STANDIN_HIDDEN", "").split()]
STANDIN_DROP_P = float(E("STANDIN_DROP_P", "0.3"))
STANDIN_MAXW = float(E("STANDIN_MAXW", "0.3"))
# R2VARS "feats:lag:hidden": feats full | full2 (+ this token's MoE input at L-lag-1) | fullp (+ the previous token's released
#   picks at L: K x renormalised weights, zero elsewhere, [NE]) | full2p (both); hidden H or HxD (D hidden layers of H)
#   -> variant <feats>_k<lag>_h<hidden>
# TWVARS / TOOL_EXTRA (tool-call positions weighted TOOL_UPW, extra agent windows) need a tool-call tokenizer module that is
#   not part of this repository; the trainer stops if they are set.
# EXPORT_DIR: where exports go (default RUN_DIR/export)
R2VARS = E("R2VARS", "").split()
TWVARS = E("TWVARS", "").split()
TOOL_UPW = float(E("TOOL_UPW", "4"))
TOOL_EXTRA = int(E("TOOL_EXTRA", "0"))
TOOL_LONG = int(E("TOOL_LONG", "64"))
HF_WINDOWS = int(E("HF_WINDOWS", "0"))  # > 0: heldout_final on this many windows per domain
EXPORT_DIR = E("EXPORT_DIR", "")
FINAL_CKPT = bool(int(E("FINAL_CKPT", "1")))
# Cross-token routers (as router_inkling2_loop.py's XTOK; off by default, not published for this model): router xtok_s<A> reads token t's MoE
# inputs at source layer A and at target layer a ([h_t@A, h_t@a], raw) and names token t+1's experts at a (imitating its released routing), for a in
# XTOK_TARGETS (default 0-3), so the next token's first layers can be read while token t's last layers / output head run.
# References in the same rows: xemb (token t+1's embedding, normalised as in "full", + h_t@a: the token-start router) and
# xprev (no parameters: layer a's released gate on h_t@a). Loss: the imitation loss (KL to the released softmax). Rows t =
# 0..T-2 of each window. Each trains in its source layer's hook with its own AdamW per target; no checkpoint (CKPT_EVERY=0).
XTOK_SOURCES = [int(v) for v in E("XTOK_SOURCES", "").split()]
XTOK_TARGETS = [int(v) for v in E("XTOK_TARGETS", "0 1 2 3").split()] if XTOK_SOURCES else []
XTOK = bool(XTOK_SOURCES)
XHID = int(E("XHID", "512"))
assert not XTOK or (not E("LOAD_NPZ_DIRS") and int(E("CKPT_EVERY", "1000")) == 0 and not int(E("FINAL_CKPT", "1"))), \
    "xtok routers are not checkpointed or loaded: run them with CKPT_EVERY=0 FINAL_CKPT=0 and no LOAD_NPZ_DIRS"
DEV0 = "cuda" if torch.cuda.is_available() else "cpu"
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
                return tempfile.mkdtemp(prefix="q36_router_", dir=c)
        except Exception as e:  # noqa: BLE001
            print(f"scratch candidate {c}: {e!r}", flush=True)
    raise SystemExit(f"no temp folder with {need_gb} GB free: pass --work-dir")


LOCAL = E("LOCAL") or pick_local(int(E("NEED_GB", "4" if (TINY or DATA_ONLY) else "90")))
if not E("LOCAL"):
    atexit.register(lambda: shutil.rmtree(LOCAL, ignore_errors=True))

from huggingface_hub import get_token, snapshot_download  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402

HF_TOKEN = get_token()  # passed explicitly to every load (HF 429 rate limits); never printed
log("START", run=RUN, run_dir=RUN_DIR, smoke=SMOKE, tiny=TINY, hf_token_found=HF_TOKEN is not None, n_gpu=N_GPU,
    gpus=[torch.cuda.get_device_name(i) for i in range(N_GPU)], node=os.uname().nodename, restart=E("RESTART_COUNT", "0"))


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
if os.path.isdir(E("LOCAL_SRC", "")):
    SRC = E("LOCAL_SRC")
elif TINY or DATA_ONLY:  # tokenizer and configs only
    SRC = hf_retry("tokenizer", lambda: snapshot_download(REPO, cache_dir=E("HF_CACHE") or os.path.join(LOCAL, "hf"), token=HF_TOKEN,
                                                          allow_patterns=["*.json", "*.jinja", "*.txt", "LICENSE"]))
else:
    t_dl = time.time()
    for _try in range(int(E("DL_RETRIES", "6"))):  # resumes from what is on disk
        try:
            SRC = snapshot_download(REPO, cache_dir=E("HF_CACHE") or os.path.join(LOCAL, "hf"), max_workers=int(E("DL_WORKERS", "8")), token=HF_TOKEN)
            break
        except Exception as e:  # noqa: BLE001
            log("DOWNLOAD_RETRY", attempt=_try + 1, error=repr(e)[:300], elapsed_s=round(time.time() - t_dl))
            time.sleep(30)
    else:
        raise SystemExit("snapshot_download kept failing")
    log("DOWNLOADED", s=round(time.time() - t_dl), src=SRC)
tok = AutoTokenizer.from_pretrained(SRC)
TCFG = AutoConfig.from_pretrained(SRC)
TCFG = getattr(TCFG, "text_config", TCFG)  # the release config is the multimodal one
if TINY:
    TCFG.num_hidden_layers, TCFG.hidden_size, TCFG.num_experts, TCFG.num_experts_per_tok = 8, 64, 32, 4
    TCFG.layer_types = TCFG.layer_types[:8]
    TCFG.moe_intermediate_size = TCFG.shared_expert_intermediate_size = 32
    TCFG.num_attention_heads, TCFG.num_key_value_heads, TCFG.head_dim = 4, 2, 16
    TCFG.linear_num_key_heads, TCFG.linear_num_value_heads, TCFG.linear_key_head_dim, TCFG.linear_value_head_dim = 2, 4, 16, 16
D = TCFG.hidden_size
NL = TCFG.num_hidden_layers
NE, K = TCFG.num_experts, TCFG.num_experts_per_tok

# ---------------------------------------------------------------- variants
VARS = {}
for f in FEATS:
    for k in LAGS:
        for H in HIDDEN:
            VARS[f"{f}_k{k}_h{H}"] = (f, k, H)
for s in EXTRA:
    f, k, H = s.split(":")
    VARS.setdefault(f"{f}_k{int(k)}_h{int(H)}", (f, int(k), int(H)))
INIT = {}  # name -> "gate" (GATE_INIT below); every other variant: LagRouter's default init
for k in TRANSPLANT:
    VARS[f"transplant_k{k}"] = ("transplant", k, 0)
if PREVTOK:
    VARS["prevtok"] = ("prevtok", 0, 0)
for k in LIN:
    VARS[f"lin_k{k}"] = ("full", k, 0)
for k in LINGATE:
    VARS[f"lingate_k{k}"] = ("full", k, 0)
    INIT[f"lingate_k{k}"] = "gate"
for s in MLPGATE:
    k, H = (int(v) for v in s.split(":"))
    VARS[f"mlpgate_k{k}_h{H}"] = ("full", k, H)
    INIT[f"mlpgate_k{k}_h{H}"] = "gate"
OBJ = {}
for s_ in LINOBJ:
    o_, k_ = s_.split(":")
    assert o_ in "abcd" and len(o_) == 1, s_
    VARS[f"lin{o_}_k{int(k_)}"] = ("full", int(k_), 0)
    OBJ[f"lin{o_}_k{int(k_)}"] = o_
DEPTH, LAG2, PICKS, TW, R2FEATS = {}, {}, set(), set(), {}
for s_ in R2VARS:
    f_, k_, h_ = s_.split(":")
    nm_ = f"{f_}_k{int(k_)}_h{h_}"
    assert f_ in ("full", "full2", "fullp", "full2p"), s_
    VARS[nm_] = ("full", int(k_), int(h_.split("x")[0]))
    R2FEATS[nm_] = f_
    if "x" in h_:
        DEPTH[nm_] = int(h_.split("x")[1])
    if f_ in ("full2", "full2p"):
        LAG2[nm_] = int(k_) + 1
    if f_ in ("fullp", "full2p"):
        PICKS.add(nm_)
for s_ in TWVARS:
    v_ = s_.split(":")
    nm_ = f"lin_k{int(v_[1])}_tw" if v_[0] == "lin" else f"full_k{int(v_[1])}_h{int(v_[2])}_tw"
    VARS[nm_] = ("full", int(v_[1]), 0 if v_[0] == "lin" else int(v_[2]))
    TW.add(nm_)
TOOL_MODE = bool(TW) or TOOL_EXTRA > 0
if TOOL_MODE:
    try:
        import r2_tools  # noqa: E402  (the tool-call masks of the tool-weighted study)
    except ImportError:
        raise SystemExit("TWVARS / TOOL_EXTRA need the tool-call mask module r2_tools.py, which is not part of this repository")

    TC_OPEN, TC_CLOSE = tok.convert_tokens_to_ids("<tool_call>"), tok.convert_tokens_to_ids("</tool_call>")
    assert isinstance(TC_OPEN, int) and isinstance(TC_CLOSE, int) and TC_OPEN != TC_CLOSE, (TC_OPEN, TC_CLOSE)

    def tool_masks(ids):
        return r2_tools.tool_masks(ids, [TC_OPEN], [TC_CLOSE], TOOL_LONG, cut_start=True)
assert all(f in ("full", "nolast", "transplant", "prevtok") for f, _, _ in VARS.values()), VARS
assert all(k > 0 for f, k, _ in VARS.values() if f != "prevtok"), VARS
NAMES = list(VARS)
ZERO = [n for n in NAMES if VARS[n][0] in ("transplant", "prevtok")]  # the released gate applied early: nothing to train
TRAINED = [n for n in NAMES if n not in ZERO]
MAXLAG = max([0] + [k for _, k, _ in VARS.values()] + list(LAG2.values()))
XNAMES = ([f"xtok_s{A}" for A in XTOK_SOURCES] + ["xemb", "xprev"]) if XTOK else []
XTRAINED = [n for n in XNAMES if n != "xprev"]
XAT = {n: (int(n[6:]) if n.startswith("xtok_s") else max(XTOK_TARGETS)) for n in XNAMES}  # the layer whose hook runs it
XKEEP = set(XTOK_TARGETS)  # MoE inputs and released probabilities kept through the forward
for A in XTOK_SOURCES:
    assert max(XTOK_TARGETS) < A < NL, ("xtok sources must come after every target layer", A)


def n_blocks(feats, k, L):
    """input width of layer L's router, in units of D"""
    if feats in ("transplant", "prevtok"):
        return 1
    if feats == "full":
        return 3 if (k > 0 and L >= k) else 2
    return 2 if (k > 0 and L >= k) else 1


def nb_of(name, L):
    """state blocks (incl. the embedding) of variant name's layer-L router; R2VARS / TWVARS adds the state at L-lag-1"""
    f, k, _ = VARS[name]
    return n_blocks(f, k, L) + (1 if (name in LAG2 and L >= LAG2[name]) else 0)


def n_in_of(name, L):
    return nb_of(name, L) * D + (NE if name in PICKS else 0)


def var_cost(name):
    f, k, H = VARS[name]
    per, flops, params = {}, 0, 0
    zero = name in ZERO
    dep = DEPTH.get(name, 1)
    for L in range(NL):
        n_in = n_blocks(f, k, L) * D if zero else n_in_of(name, L)
        if zero:  # one [D] x [D, NE] product with the released gate, nothing stored beyond the release
            p, fl = 0, 2 * n_in * NE
        else:
            p = D + n_in * NE + NE + ((n_in * H + H + (dep - 1) * (H * H + H) + H * NE + NE) if H else 0)
            fl = 2 * (n_in * NE + n_in * H + (dep - 1) * H * H + H * NE)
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
    if name in INIT:
        info["init"] = INIT[name]
    if name in R2FEATS:
        info.update(r2_feats=R2FEATS[name], depth=dep, lag2=LAG2.get(name), prev_picks=name in PICKS)
    if name in TW:
        info["tool_weighted"] = {"upw": TOOL_UPW, "extra_windows": TOOL_EXTRA}
    return info


VAR_INFO = {n: var_cost(n) for n in NAMES}
log("VARIANTS", n=len(NAMES), total_params=sum(v["params"] for v in VAR_INFO.values()),
    params={n: v["params"] for n, v in VAR_INFO.items()})

# ---------------------------------------------------------------- data
DATA_VERSION = 3
DCFG = {"version": DATA_VERSION, "repo": REPO, "seq": SEQ, "parts": PARTS, "train_tokens": TRAIN_TOKENS, "n_held": N_HELD,
        "hold_mod": HOLD_MOD, "agent_cap": AGENT_CAP, "agent_mix": AGENT_MIX, "code_shards": CODE_SHARDS,
        "code_max_chars": CODE_MAX_CHARS, "synth": DATA_SYNTH, "tiny": TINY}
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


def openai_to_qwen(msgs):
    """OpenAI-style messages (role, content, tool_calls[].function.{name, arguments}) -> the model template's input"""
    out = []
    for m in msgs:
        role = m.get("role")
        c = text_of(m.get("content"))
        if role == "system":
            if out:  # the template allows one system message, first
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
    """SWE-smith "tool" split: the assistant writes <function=NAME><parameter=P>V</parameter></function> in its text and
    the environment answers in the next user turn ("OBSERVATION: ..."). Turned into native tool_calls and tool
    messages, so the template renders them the way the model emits and reads them (<tool_call>, <tool_response>)."""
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


def render(name, msgs, tools=None):
    try:
        return tok.apply_chat_template(msgs, tools=tools, tokenize=False)
    except Exception as e:  # noqa: BLE001  (e.g. no user turn)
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
            t = render("ultrachat", d["messages"])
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
    return ev, tr, {"eval": "test_sft", "train": "train_sft", "render": "tokenizer chat template"}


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
            yield r["id"], render("hermes", msgs, tools)

    def openhands():
        for r in ds_load("nebius/SWE-rebench-openhands-trajectories", split="train", streaming=True):
            yield r["instance_id"], render("openhands", openai_to_qwen(r["trajectory"]), drop_none(r.get("tools")) or None)

    def swesmith():
        for r in ds_load("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True):
            ms = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
            tools = r.get("tools")
            if isinstance(tools, str):
                try:
                    tools = json.loads(tools)
                except Exception:  # noqa: BLE001
                    tools = None
            yield r["instance_id"], render("swesmith", inline_fn_to_qwen(ms), drop_none(tools) if tools else None)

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
        if blob is None and DATA_DIR:  # read only: never rebuild into another run's cache
            raise SystemExit(f"DATA_DIR_MISMATCH {path}: missing, unreadable or built with another data config")
        if blob is None:
            t0 = time.time()
            if DATA_SYNTH:
                g = torch.Generator().manual_seed(zlib.crc32(p.encode()))
                hi = min(5000, TCFG.vocab_size)  # ids below 5000 (below the vocabulary of a tiny test model)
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
    for p in PARTS:  # a readable sample of each part, for checking the rendering
        print(f"---- {p} eval[0][:400] ----\n" + tok.decode(EVALS[p][0][:400].tolist()), flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- model
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeSparseMoeBlock  # noqa: E402


class LagRouter(nn.Module):
    """Logits over one layer's experts from inputs known ahead of that layer (router_qwen4_exp.py's LagRouter, with the
    input width set by the feature set)."""

    def __init__(self, n_in_blocks, hidden, extra=0, depth=1):
        super().__init__()
        n_in = n_in_blocks * D + extra
        self.emb_norm = nn.RMSNorm(D)
        self.lin = nn.Linear(n_in, NE, bias=True)
        nn.init.normal_(self.lin.weight, std=n_in**-0.5)
        nn.init.zeros_(self.lin.bias)
        if hidden:  # depth > 1 (R2VARS / TWVARS): more hidden layers of the same width (keys mlp.0, mlp.2, ..., last mlp.<2 depth>)
            mods = [nn.Linear(n_in, hidden), nn.GELU()]
            for _ in range(depth - 1):
                mods += [nn.Linear(hidden, hidden), nn.GELU()]
            self.mlp = nn.Sequential(*mods, nn.Linear(hidden, NE))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        else:  # hidden 0: the direct path only (keys emb_norm.*, lin.*; no mlp.*)
            self.mlp = None

    def forward(self, emb, *states, extra=None):
        # only the embedding is normalised here; the states are MoE-block inputs (post_attention_layernorm outputs) as is
        x = torch.cat([self.emb_norm(emb.float())] + [s.float() for s in states] + ([extra.float()] if extra is not None else []), dim=-1)
        if self.mlp is None:
            return self.lin(x)
        return self.lin(x) + self.mlp(x)


def router_bytes(name):
    return VAR_INFO[name]["params"] * (24 if OBJ.get(name) == "d" else 12) + 64 * 2**20  # fp32 weights + Adam's two moments (gradients are transient)


def plan_devices():
    """Routers (whole variants) to GPUs by longest-processing-time (balances both memory and router FLOPs, which are
    both proportional to parameters), then the model's layers contiguously over what is left on each GPU."""
    if N_GPU == 0:
        return None, {n: "cpu" for n in NAMES}, {}
    with torch.device("meta"):
        mm = Qwen3_5MoeForCausalLM(TCFG)
    nbytes = lambda mod: sum(t.numel() * t.element_size() // (2 if t.dtype == torch.float32 else 1) for t in itertools.chain(mod.parameters(), mod.buffers()))  # noqa: E731  bf16
    sizes = [nbytes(layer) for layer in mm.model.layers]
    head = nbytes(mm.lm_head) + nbytes(mm.model.norm)
    emb = nbytes(mm.model.embed_tokens)
    del mm
    load = [0] * N_GPU
    rdev = {}
    for n in sorted(NAMES, key=lambda n: -router_bytes(n)):
        g = min(range(N_GPU), key=lambda i: load[i])
        rdev[n] = g
        load[g] += router_bytes(n)
    total = [torch.cuda.get_device_properties(i).total_memory - (2 << 30) - int(RESERVE_GB * 2**30) for i in range(N_GPU)]
    cap = [total[i] - load[i] for i in range(N_GPU)]
    cap[0] -= emb
    cap[-1] -= head
    share = [sum(sizes) * max(c, 0) / sum(max(c, 1) for c in cap) for c in cap]
    dm, g, used = {"model.embed_tokens": 0, "model.rotary_emb": 0}, 0, 0
    for L, s in enumerate(sizes):
        while g < N_GPU - 1 and (used + s > cap[g] or used + s / 2 > share[g]):
            g, used = g + 1, 0
        if used + s > cap[g]:
            raise SystemExit("MEMORY_PLAN_FAIL " + json.dumps({"layer": L, "gpu": g, "cap_gb": [round(c / 2**30, 1) for c in cap], "router_gb": [round(x / 2**30, 1) for x in load],
                                                               "layers_gb": round(sum(sizes) / 2**30, 1), "hint": "more GPUs, fewer variants (FEATS/LAGS/HIDDEN/EXTRA) or RESERVE_GB"}))
        dm[f"model.layers.{L}"] = g
        used += s
    dm["model.norm"] = N_GPU - 1
    dm["lm_head"] = N_GPU - 1
    per = {i: {"router_gb": round(load[i] / 2**30, 1), "layers": [L for L in range(NL) if dm[f"model.layers.{L}"] == i],
               "model_gb": round((sum(s for L, s in enumerate(sizes) if dm[f"model.layers.{L}"] == i) + (emb if i == 0 else 0) + (head if i == N_GPU - 1 else 0)) / 2**30, 1),
               "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1), "variants": [n for n in NAMES if rdev[n] == i]} for i in range(N_GPU)}
    return dm, {n: f"cuda:{g}" for n, g in rdev.items()}, per


t_ld = time.time()
DMAP, RDEV, PLAN = plan_devices()
log("MEMORY_PLAN", plan={str(k): v for k, v in PLAN.items()}, model_layers_gb=None)
if TINY:
    torch.manual_seed(1)
    model = Qwen3_5MoeForCausalLM(TCFG).to(torch.bfloat16)
    with torch.no_grad():  # random init with some spread in the router so top-k is not degenerate
        for p_ in model.parameters():
            p_.normal_(0, 0.05)
else:
    model, info = Qwen3_5MoeForCausalLM.from_pretrained(SRC, config=TCFG, dtype=torch.bfloat16, device_map=DMAP,
                                                        experts_implementation=E("EXPERTS_IMPL", "grouped_mm" if N_GPU else "eager"), output_loading_info=True)
    bad = {k: list(v)[:8] for k, v in info.items() if v and k not in ("unexpected_keys",)}
    assert not bad, f"load problems: {bad}"  # every weight of the language model must come from the checkpoint
    log("LOADED", s=round(time.time() - t_ld), unexpected_keys=len(info.get("unexpected_keys", [])),
        unexpected_prefixes=sorted({".".join(k.split(".")[:2]) for k in info.get("unexpected_keys", [])})[:10])
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
IN_DEV = model.model.embed_tokens.weight.device
blocks = [layer.mlp for layer in model.model.layers]
assert all(isinstance(b, Qwen3_5MoeSparseMoeBlock) for b in blocks)
assert blocks[0].gate.weight.shape == (NE, D) and blocks[0].gate.top_k == K
MDEV = [b.gate.weight.device for b in blocks]

# ---------------------------------------------------------------- routers + optimizers
ROUT, OPT = {}, {}
for n in TRAINED:
    f, k, H = VARS[n]
    torch.manual_seed(SEED * 1000 + zlib.crc32(n.encode()) % 1000)
    ROUT[n] = nn.ModuleList([LagRouter(nb_of(n, L), H, NE if n in PICKS else 0, DEPTH.get(n, 1)) for L in range(NL)]).to(RDEV[n])
GATE_INIT = {}
for n in TRAINED:
    if INIT.get(n) != "gate":
        continue
    # GATE_INIT: the direct path starts as transplant_k. LagRouter normalises only the embedding block; the state blocks
    # are the raw MoE-block inputs (post_attention_layernorm outputs, the kind of tensor the released gate reads), so the
    # gate matrix goes in unscaled. Block order [emb, prev, lag]: L >= k -> the lag block (2); L < k -> the prev block (1),
    # the same fallback transplant_k uses there. Everything else (other blocks, bias) zero; the MLP's output layer is
    # zero already (every variant), so z = h @ gate_L^T at step 0.
    f, k, H = VARS[n]
    assert f == "full", n
    with torch.no_grad():
        for L in range(NL):
            lin = ROUT[n][L].lin
            b = 2 if L >= k else 1
            lin.weight.zero_()
            lin.bias.zero_()
            lin.weight[:, b * D : (b + 1) * D] = blocks[L].gate.weight.detach().float().to(lin.weight.device)
    GATE_INIT[n] = {"lag_block_layers": f"{k}-{NL - 1}", "prev_block_layers": f"0-{k - 1}", "other_blocks": "zero", "bias": "zero"}
for n in NAMES:
    VAR_INFO[n]["device"] = RDEV[n]
    if n in TRAINED:
        assert sum(p.numel() for p in ROUT[n].parameters()) == VAR_INFO[n]["params"], n
HEAVY, HOPT = {}, {}  # objective d: a second linear head per layer (same inputs), BCE on "released weight > OBJ_HEAVY_W"
for n in TRAINED:
    if OBJ.get(n) == "d":
        f, k, H = VARS[n]
        torch.manual_seed(SEED * 1000 + zlib.crc32((n + ":heavy").encode()) % 1000)
        HEAVY[n] = nn.ModuleList([LagRouter(n_blocks(f, k, L), 0) for L in range(NL)]).to(RDEV[n])
for n in OBJ:
    VAR_INFO[n]["objective"] = OBJ[n]
OBJ_CAP = max(K, int(OBJ_CACHE_GB * 1e9 // RECORD_BYTES) // NL)


class XRouter(nn.Module):
    """xtok router (router_inkling2_loop.py's XRouter): a linear skip + GELU MLP on [h_t@A, h_t@a] (raw states, no embedding)"""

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
for n in XTRAINED:
    torch.manual_seed(SEED * 1000 + zlib.crc32(n.encode()) % 1000)
    XR[n] = nn.ModuleList([(LagRouter(2, XHID) if n == "xemb" else XRouter(2 * D, XHID)) for _ in XTOK_TARGETS]).to(XDEV)
if XTOK:
    XINFO = {n: {"params": sum(p.numel() for p in XR[n].parameters()), "source_layer": XAT[n] if n.startswith("xtok_s") else None,
                 "targets": XTOK_TARGETS, "hidden": XHID} for n in XTRAINED}
    XINFO["xprev"] = {"params": 0, "targets": XTOK_TARGETS}
    log("XTOK", variants=XNAMES, targets=XTOK_TARGETS, params={n: v["params"] for n, v in XINFO.items()})


def xin(n, i_t):
    """inputs of n for target XTOK_TARGETS[i_t], rows t = 0..T-2 (token t's states; xemb: token t+1's embedding)"""
    tg = XTOK_TARGETS[i_t]
    st = ctx["hs"][tg][:, :-1].reshape(-1, D).to(XDEV)
    if n == "xemb":
        return ctx["emb"][:, 1:].reshape(-1, D).to(XDEV), st
    return ctx["hs"][XAT[n]][:, :-1].reshape(-1, D).to(XDEV), st


def xtarget(tg):
    """token t+1's released softmax, top-8 and renormalised weights at layer tg, rows t = 0..T-2"""
    p_, sel_ = ctx["xp"][tg]
    B_, T_ = ctx["hs"][tg].shape[:2]
    p_ = p_.view(B_, T_, NE)[:, 1:].reshape(-1, NE).to(XDEV)
    sel_ = sel_.view(B_, T_, K)[:, 1:].reshape(-1, K).to(XDEV)
    w_ = p_.gather(1, sel_)
    return p_, sel_, w_ / w_.sum(-1, keepdim=True)


def xscores(n, i_t):
    if n == "xprev":  # layer tg's released gate on token t's MoE input at tg
        tg = XTOK_TARGETS[i_t]
        return F.linear(ctx["hs"][tg][:, :-1].reshape(-1, D).to(XDEV).float(), gate32(XDEV, tg))
    return XR[n][i_t](*xin(n, i_t))


def xtok_step(L):
    for n in XTRAINED:
        if XAT[n] != L:
            continue
        for i_t, tg in enumerate(XTOK_TARGETS):
            p_, sel_, _ = xtarget(tg)
            with torch.enable_grad():
                z = xscores(n, i_t)
                loss = F.kl_div(F.log_softmax(z, dim=-1), p_, reduction="batchmean") / len(XTOK_TARGETS)
                loss.backward()
            XOPT[n][i_t].step()
            XOPT[n][i_t].zero_grad(set_to_none=True)
            hit = torch.zeros((sel_.shape[0], NE), dtype=torch.bool, device=XDEV).scatter_(1, sel_, True)
            xa = ctx["xacc"][n]
            xa[0] += loss.detach()
            xa[1] += hit.gather(1, z.detach().topk(K, dim=-1).indices).float().mean() / len(XTOK_TARGETS)


def xtok_recall(L):
    for n in XNAMES:
        if XAT[n] != L:
            continue
        r = ctx["xrec"][n]
        for i_t, tg in enumerate(XTOK_TARGETS):
            top = xscores(n, i_t).topk(max(K_LIST), dim=-1).indices
            _, sel_, wn_ = xtarget(tg)
            for i, m in enumerate(K_LIST):
                h_ = (sel_[:, :, None] == top[:, None, :m]).any(-1)
                r[i_t, i, 0] += h_.float().mean(-1).sum()
                r[i_t, i, 1] += (wn_ * h_).sum()
                r[i_t, i, 2] += sel_.shape[0]


def summarize_x(r):
    """r [targets, len(K_LIST), 3] -> per target and pooled recall@m by count (r) and by released weight (w)"""
    res = {"targets": XTOK_TARGETS, "by_target": {}}
    for i, m in enumerate(K_LIST):
        res["by_target"][f"r{m}"] = [round(float(r[j, i, 0] / r[j, i, 2]), 4) for j in range(len(XTOK_TARGETS))]
        res["by_target"][f"w{m}"] = [round(float(r[j, i, 1] / r[j, i, 2]), 4) for j in range(len(XTOK_TARGETS))]
    nn_ = r[:, 0, 2].sum()
    res["all"] = {**{f"r{m}": round(float(r[:, i, 0].sum() / nn_), 5) for i, m in enumerate(K_LIST)},
                  **{f"w{m}": round(float(r[:, i, 1].sum() / nn_), 5) for i, m in enumerate(K_LIST)}}
    return res


class StandIn(nn.Module):
    """stand-in: what the missing light picks of a layer would have added, from the layer's MoE input and their weights"""

    def __init__(self, hidden):
        super().__init__()
        self.fc1 = nn.Linear(D + NE, hidden)
        self.fc2 = nn.Linear(hidden, D)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x, m):
        return self.fc2(F.gelu(self.fc1(torch.cat([x.float(), m.float()], dim=-1)))) * m.sum(-1, keepdim=True).clamp(max=1.0).gt(0)


SI, SIOPT = {}, {}
for H_ in STANDIN_HIDDEN:
    torch.manual_seed(SEED * 1000 + H_)
    SI[H_] = nn.ModuleList([StandIn(H_).to(MDEV[L]) for L in range(NL)])


def make_opts():
    for n in TRAINED:
        fused = RDEV[n] != "cpu"
        OPT[n] = [torch.optim.AdamW(ROUT[n][L].parameters(), lr=LR, weight_decay=0.0, fused=fused) for L in range(NL)]
    for n in HEAVY:
        HOPT[n] = [torch.optim.AdamW(HEAVY[n][L].parameters(), lr=LR, weight_decay=0.0, fused=RDEV[n] != "cpu") for L in range(NL)]
    for H_ in SI:
        SIOPT[H_] = [torch.optim.AdamW(SI[H_][L].parameters(), lr=LR, weight_decay=0.0) for L in range(NL)]
    for n in XTRAINED:
        XOPT[n] = [torch.optim.AdamW(m_.parameters(), lr=LR, weight_decay=0.0, fused=XDEV != "cpu") for m_ in XR[n]]


def lru_absent(sel, B, T, cap):
    """objective c: [B*T, K] bool, released pick NOT among the cap most recently picked distinct experts of this layer before
    token t (per window; a cold start counts as absent)"""
    dev = sel.device
    s3 = sel.view(B, T, K)
    tt = torch.arange(T, device=dev, dtype=torch.float32)[None, :, None].expand(B, T, K)
    mark = torch.full((B, T, NE), -1.0, device=dev).scatter_(2, s3, tt)
    last = mark.cummax(dim=1).values
    last = torch.cat([torch.full_like(last[:, :1], -1.0), last[:, :-1]], dim=1)  # before token t
    key = last + torch.arange(NE, device=dev, dtype=torch.float32) / NE
    held = (key >= key.topk(min(cap, NE), dim=-1).values[..., -1:]) & (last >= 0)
    return ~held.gather(2, s3).view(B * T, K)


def xlogy_kl(tgt, logq):
    """per-row KL(tgt || q) with 0 log 0 = 0"""
    return (torch.xlogy(tgt, tgt) - tgt * logq).sum(-1)


ctx = {"rule": "orig", "emb": None, "hs": [], "fc": {}}


def on_embed(mod, i, o):
    ctx["emb"], ctx["hs"], ctx["fc"] = o, [], {}


model.model.embed_tokens.register_forward_hook(on_embed)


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
    """the released gate of layer L on the current token's MoE input at L-k (k = 0 or L < k: the previous token's MoE
    input at L, the existing lag-less fallback). float32, like the routers (the released router's own logits are bf16)."""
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
    if n in LAG2 and L >= LAG2[n]:
        st.append(feat(dev, L - LAG2[n]).reshape(-1, d))
    return ROUT[n][L](e.reshape(-1, d), *st, extra=pick_prev(dev, L) if n in PICKS else None)


def pick_prev(dev, L):
    """R2VARS / TWVARS (fullp): the previous token's released picks at layer L, K x renormalised weights, zero elsewhere (t = 0: zero)"""
    c = fc(dev)
    if ("pk", L) not in c:
        sel_, wn_ = ctx["cur_pick"]
        B_, T_ = ctx["cur_bt"]
        v_ = torch.zeros((B_ * T_, NE), device=dev).scatter_(1, sel_.to(dev), (K * wn_).float().to(dev)).view(B_, T_, NE)
        c[("pk", L)] = torch.cat([torch.zeros_like(v_[:, :1]), v_[:, :-1]], dim=1).reshape(-1, NE)
    return c[("pk", L)]


def row_w(dev, n, L):
    """R2VARS / TWVARS: per-position loss weight of a trained variant in the current batch (tool-weighted or control)"""
    return on_dev(dev, ("wtw" if n in TW else "wctl", L), ctx["w_tw"] if n in TW else ctx["w_ctl"])


def heavy_of(n, L):
    f, k, _ = VARS[n]
    dev = RDEV[n]
    e = emb_on(dev)
    B, T, d = e.shape
    st = [prev_on(dev, L).reshape(-1, d)]
    if k > 0 and L >= k:
        st.append(feat(dev, L - k).reshape(-1, d))
    return HEAVY[n][L](e.reshape(-1, d), *st)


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
        router_logits = F.linear(x, blk.gate.weight)  # Qwen3_5MoeTopKRouter: softmax(float32), top-k, renormalised
        probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
        w, sel = torch.topk(probs, K, dim=-1)
        if PICKS:
            ctx["cur_pick"], ctx["cur_bt"] = (sel, w / w.sum(-1, keepdim=True)), (B, T)
        if XTOK and L in XKEEP:  # xtok: the target layers' released softmax and picks, kept until the source layers run
            ctx.setdefault("xp", {})[L] = (probs, sel)
        if XTOK and ctx["rule"] == "train":
            xtok_step(L)
        elif XTOK and ctx["rule"] == "recall":
            xtok_recall(L)
        rule = ctx["rule"]
        if rule == "train":
            hit = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, sel, True)
            if OBJ:
                wn_ = w / w.sum(-1, keepdim=True)
                tb = torch.zeros_like(probs).scatter_(1, sel, wn_)
            with torch.enable_grad():
                for n in TRAINED:
                    dev = RDEV[n]
                    z = logits_of(n, L)
                    o_ = OBJ.get(n, "a")
                    if o_ == "a" and TOOL_MODE:  # R2VARS / TWVARS: per-position weights (tool-weighted variants / controls)
                        klr = F.kl_div(F.log_softmax(z, dim=-1), on_dev(dev, ("p", L), probs), reduction="none").sum(-1)
                        loss = (klr * row_w(dev, n, L)).sum() / klr.shape[0] / NL
                    elif o_ in ("a", "d"):
                        loss = F.kl_div(F.log_softmax(z, dim=-1), on_dev(dev, ("p", L), probs), reduction="batchmean") / NL
                    elif o_ == "b":
                        loss = xlogy_kl(on_dev(dev, ("tb", L), tb), F.log_softmax(z, dim=-1)).mean() / NL
                    else:  # c: only the picks a cache of the engine's size would not hold
                        if ("tc", L) not in fc(dev):
                            ab = lru_absent(sel, B, T, OBJ_CAP)
                            tc_ = torch.zeros_like(probs).scatter_(1, sel, wn_ * ab)
                            sm = tc_.sum(-1, keepdim=True)
                            fc(dev)[("tc", L)] = ((tc_ / sm.clamp_min(1e-12)).to(dev), (sm[:, 0] > 0).to(dev))
                        tc_, val = fc(dev)[("tc", L)]
                        loss = (xlogy_kl(tc_, F.log_softmax(z, dim=-1)) * val).sum() / val.sum().clamp_min(1) / NL
                    loss.backward()
                    o = OPT[n][L]
                    o.step()
                    o.zero_grad(set_to_none=True)
                    if o_ == "d":
                        hz = heavy_of(n, L)
                        hl = F.binary_cross_entropy_with_logits(hz, on_dev(dev, ("heavy", L), tb > OBJ_HEAVY_W).float()) / NL
                        hl.backward()
                        HOPT[n][L].step()
                        HOPT[n][L].zero_grad(set_to_none=True)
                    a = ctx["acc"][n]
                    a[0] += loss.detach()
                    a[1] += on_dev(dev, ("hit", L), hit).gather(1, z.detach().topk(K, dim=-1).indices).float().mean()
            if SI:  # stand-in: drop light picks at random; the stand-in learns their weighted output
                wn_s = w / w.sum(-1, keepdim=True)
                drop = (wn_s <= STANDIN_MAXW) & (torch.rand_like(wn_s) < STANDIN_DROP_P)
                wd = (wn_s * drop).to(router_logits.dtype)
                tgt_s = blk.experts(x, sel, wd).float()
                msk = torch.zeros((x.shape[0], NE), device=x.device).scatter_(1, sel, wd.float())
                den = tgt_s.pow(2).sum(-1).mean().clamp_min(1e-8)
                with torch.enable_grad():
                    for H_ in SI:
                        yh = SI[H_][L](x, msk)
                        ls_ = (yh - tgt_s).pow(2).sum(-1).mean() / den
                        (ls_ / NL).backward()
                        SIOPT[H_][L].step()
                        SIOPT[H_][L].zero_grad(set_to_none=True)
                        ctx["sacc"][H_] += ls_.detach().to(ctx["sacc"][H_].device) / NL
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
                if n in GATE_INIT:  # step 0 of a gate-initialised router vs transplant of the same lag
                    zt = transplant_logits(RDEV[n], VARS[n][1], L)
                    p["gate_diff"][n] = max(p["gate_diff"].get(n, 0.0), float((z - zt).abs().max()))
                    p["gate_scale"][n] = max(p["gate_scale"].get(n, 0.0), float(zt.abs().max()))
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
            else:  # router_qwen4_exp.py's vectorised capped walk (no host sync; ties to the lowest expert id)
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


out = {"repo": REPO, "run": RUN, "smoke": SMOKE, "tiny": TINY, "data_cfg": DCFG, "data": DATA_META, "seq": SEQ, "batch": BATCH, "lr": LR, "warmup": WARMUP,
       "train_tokens_target": TRAIN_TOKENS, "loss": "KL(released softmax || router softmax) per layer, batchmean / n_layers",
       "tf32": TF32, "variants": VAR_INFO, "memory_plan": PLAN, "record_bytes": RECORD_BYTES, "k": K, "n_experts": NE, "n_layers": NL,
       "gpu": [torch.cuda.get_device_name(i) for i in range(N_GPU)] or ["cpu"], "jobs": []}
if DATA_DIR:
    out["data_dir"] = DATA_DIR
if GATE_INIT:
    out["gate_init"] = GATE_INIT
RES = os.path.join(RUN_DIR, "results.json")
if os.path.exists(RES):
    try:
        old = json.load(open(RES))
        if old.get("data_cfg") == DCFG and list(old.get("variants", {})) == NAMES:
            for k_ in ("probe", "ref", "closed_loop", "curve", "heldout_final", "training", "grid_vars", "jobs", "step0_check"):
                if k_ in old:
                    out[k_] = old[k_]
    except Exception as e:  # noqa: BLE001
        log("RESULTS_UNREADABLE", error=repr(e)[:200])
out.setdefault("closed_loop", [])
out["jobs"].append({"job": E("JOB_ID"), "restart": E("RESTART_COUNT", "0"), "node": os.uname().nodename, "gpu": out["gpu"], "start": time.strftime("%Y-%m-%d %H:%M:%S")})


def save():
    json.dump(out, open(RES + ".tmp", "w"))
    os.replace(RES + ".tmp", RES)
    if OUT_COPY and not TINY:
        try:
            os.makedirs(os.path.dirname(OUT_COPY), exist_ok=True)
            shutil.copy(RES, OUT_COPY)
        except Exception as e:  # noqa: BLE001
            log("OUT_COPY_FAIL", error=repr(e)[:200])


@torch.no_grad()
def run_probe():
    """a few tokens: the block's input is post_attention_layernorm's output, the released gate's top-8 equals ours,
    the replaced forward reproduces the released logits exactly, a known sentence, untrained recall, memory"""
    rec = {"gpu_mem_after_load": gpu_mem() if N_GPU else None, "layer_device": sorted({str(d) for d in MDEV}), "router_devices": sorted(set(RDEV.values()))}
    x = EVALS[PARTS[0]][0, :32].long().unsqueeze(0).to(IN_DEV)
    gate_sel, ln_out = [], []
    hooks = [b.gate.register_forward_hook(lambda m, i, o: gate_sel.append(o[2].detach().cpu())) for b in blocks]
    for L, blk in enumerate(blocks):
        blk.forward = ORIG_FWD[L]
    ctx["rule"] = "orig"
    ref = model(input_ids=x, use_cache=False).logits.float()
    for h in hooks:
        h.remove()
    for L, blk in enumerate(blocks):
        blk.forward = make_fwd(L, blk)
    hooks = [layer.post_attention_layernorm.register_forward_hook(lambda m, i, o: ln_out.append(o.detach())) for layer in model.model.layers]
    ctx["rule"], ctx["probe"] = "probe", {"sel": [], "in": [], "recall": {}, "width": {}, "gate_diff": {}, "gate_scale": {}}
    lg = model(input_ids=x, use_cache=False).logits.float()
    for h in hooks:
        h.remove()
    p = ctx["probe"]
    ctx["rule"] = "orig"
    rec["hook_identity"] = {"post_attention_layernorm_out_eq_block_in": len(ln_out) == len(p["in"]) == NL and all(torch.equal(a, b) for a, b in zip(ln_out, p["in"])),
                            "released_gate_topk_eq_ours": len(gate_sel) == NL and all(torch.equal(a.sort(-1).values, b.sort(-1).values) for a, b in zip(gate_sel, p["sel"]))}
    rec["replaced_vs_released_logits_max_abs"] = float((lg - ref).abs().max())
    rec["router_input_width"] = p["width"]
    rec["untrained_router_recall"] = {n: round(float(np.mean(r)), 4) for n, r in p["recall"].items()}
    rec["chance_recall"] = round(K / NE, 4)
    if GATE_INIT:  # max |router logits - transplant logits| over the probe tokens and layers, at step 0 (and the logit scale)
        rec["gate_init_logit_max_abs_diff"] = p["gate_diff"]
        rec["transplant_logit_max_abs"] = p["gate_scale"]
    s = tok("The capital of France is", return_tensors="pt", add_special_tokens=False).input_ids.to(IN_DEV)
    rec["known_sentence_top5"] = [tok.decode([t]) for t in model(input_ids=s, use_cache=False).logits[0, -1].float().topk(5).indices.tolist()]
    sent = "The quick brown fox jumps over the lazy dog. Water boils at 100 degrees Celsius at sea level."
    ids = tok(sent, return_tensors="pt", add_special_tokens=False).input_ids.to(IN_DEV)
    lg2 = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
    rec["known_sentence_loss"] = float(F.cross_entropy(lg2, ids[0, 1:].to(lg2.device)))
    rec["probe_s"] = round(time.time() - t00)
    rec["gpu_mem_after_probe"] = gpu_mem() if N_GPU else None
    log("PROBE", **rec)
    out["probe"] = rec
    ok = all(rec["hook_identity"].values()) and rec["replaced_vs_released_logits_max_abs"] < 1e-2
    if KNOWN_CHECK and (not any("Paris" in t for t in rec["known_sentence_top5"]) or not rec["known_sentence_loss"] < 4.0):
        print("PROBE_FAIL known sentence: wrong forward on this node?", flush=True)
        sys.exit(3)
    if not ok:
        print("PROBE_FAIL hooks/exactness", flush=True)
        sys.exit(4)
    if GATE_INIT and not all(v <= 1e-3 * max(1.0, p["gate_scale"][n]) for n, v in p["gate_diff"].items()):
        print("PROBE_FAIL gate-initialised routers do not reproduce transplant at step 0", flush=True)
        sys.exit(5)
    print("PROBE_OK", flush=True)


run_probe()
save()
if PROBE_ONLY:
    sys.exit(0)


@torch.no_grad()
def heldout_recall(n_windows, batch=BATCH):
    """open loop (released routing): per variant and domain, recall@m of the released top-8, its weight mass and the
    released softmax mass inside the router's top-m"""
    res = {n: {} for n in NAMES}
    for d, data in EVALS.items():
        ctx["rule"] = "recall"
        ctx["rec"] = {n: torch.zeros((len(K_LIST), 4), dtype=torch.float64, device=RDEV[n]) for n in NAMES}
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
if STEPS_CAP:
    steps = min(steps, STEPS_CAP)
TRAIN_USE, XFLAG = TRAIN, None
if TOOL_MODE and not LOAD_NPZ_DIRS:
    # R2VARS / TWVARS: the base windows (the first `steps` batches) + TOOL_EXTRA windows of the agent part that the base does not use,
    # those with the most tool-call tokens first; shuffled together (seed + 1); XFLAG marks the extra windows
    base_n = steps * BATCH
    TRAIN_USE, XFLAG = TRAIN[:base_n], torch.zeros(base_n, dtype=torch.bool)
    tinfo = {"base_windows": base_n, "base_tool_tokens": int(tool_masks(TRAIN[:base_n])[0].sum())}
    if TOOL_EXTRA:
        cand = torch.nonzero(TRAIN_PART[base_n:] == PARTS.index("agent"))[:, 0] + base_n
        tm_ = tool_masks(TRAIN[cand])[0].sum(1)
        pick_ = cand[tm_.argsort(descending=True)[:TOOL_EXTRA]]
        TRAIN_USE = torch.cat([TRAIN_USE, TRAIN[pick_]])
        XFLAG = torch.cat([XFLAG, torch.ones(len(pick_), dtype=torch.bool)])
        perm_ = torch.randperm(len(TRAIN_USE), generator=torch.Generator().manual_seed(SEED + 1))
        TRAIN_USE, XFLAG = TRAIN_USE[perm_], XFLAG[perm_]
        tinfo.update(extra_windows=len(pick_), extra_candidates=len(cand), extra_tool_tokens=int(tool_masks(TRAIN[pick_])[0].sum()),
                     extra_long_call_tokens=int(tool_masks(TRAIN[pick_])[1].sum()))
    steps = len(TRAIN_USE) // BATCH
    tinfo.update(steps=steps, upw=TOOL_UPW, tw_variants=sorted(TW), controls=sorted(n for n in TRAINED if n not in TW))
    out_tool_train = tinfo
    log("TOOL_TRAIN", **tinfo)
CKPT = os.path.join(RUN_DIR, "ckpt.pt")
TKEY = {"variants": NAMES, "data": DCFG, "lr": LR, "warmup": WARMUP, "steps": steps, "batch": BATCH, "seed": SEED}
if TOOL_MODE:
    TKEY["tool"] = {"upw": TOOL_UPW, "extra": TOOL_EXTRA, "long": TOOL_LONG}
if SI:
    TKEY["standin"] = {"hidden": STANDIN_HIDDEN, "drop_p": STANDIN_DROP_P, "max_w": STANDIN_MAXW}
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
        blob["opt"] = {n: [o.state_dict() for o in OPT[n]] for n in TRAINED}
    if SI:
        blob["standin"] = {H_: {k: v.detach().cpu() for k, v in SI[H_].state_dict().items()} for H_ in SI}
    if HEAVY:
        blob["heavy"] = {n: {k: v.detach().cpu() for k, v in HEAVY[n].state_dict().items()} for n in HEAVY}
        if CKPT_OPT:
            blob["hopt"] = {n: [o.state_dict() for o in HOPT[n]] for n in HEAVY}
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
            for o, s in zip(OPT[n], blob["opt"][n]):
                o.load_state_dict(s)
    for H_ in SI:
        SI[H_].load_state_dict(blob["standin"][H_])
    for n in HEAVY:
        HEAVY[n].load_state_dict(blob["heavy"][n])
        if has_opt:
            for o, s in zip(HOPT[n], blob["hopt"][n]):
                o.load_state_dict(s)
    out["curve"] = blob.get("curve", [])
    log("RESUMED", step=blob["step"], adam_state=has_opt)
    return blob["step"], has_opt


def plateau():
    c = [e for e in out.get("curve", []) if "heldout" in e]
    if PLATEAU_TOL <= 0 or len(c) <= PLATEAU_EVALS or c[-1]["tokens"] < MIN_TOKENS:
        return False
    mean = lambda e: float(np.mean([e["heldout"][n][d]["r12"] for n in NAMES for d in EVALS]))  # noqa: E731
    return mean(c[-1]) - mean(c[-1 - PLATEAU_EVALS]) < PLATEAU_TOL


def npz_path(dir_, n):
    f, k, H = VARS[n]
    return os.path.join(dir_, f"q36_router_{f}_k{k}_h{H}.npz" if n == f"{f}_k{k}_h{H}" else f"q36_router_{n}.npz")


trained_now = False
if LOAD_NPZ_DIRS:  # routers trained by other runs: no training, no export
    src_ = {}
    for n in TRAINED:
        path = next((npz_path(d_, n) for d_ in LOAD_NPZ_DIRS if os.path.exists(npz_path(d_, n))), None)
        assert path, f"no export for {n} in {LOAD_NPZ_DIRS}"
        z_ = np.load(path)
        assert str(z_["__feats__"]) == R2FEATS.get(n, VARS[n][0]) and int(z_["__lag__"]) == VARS[n][1], (n, path)
        ROUT[n].load_state_dict({k_: torch.from_numpy(z_[k_]) for k_ in z_.files if not k_.startswith("__") and ".heavy." not in k_}, strict=True)
        if n in HEAVY:
            HEAVY[n].load_state_dict({k_.replace(".heavy.", "."): torch.from_numpy(z_[k_]) for k_ in z_.files if ".heavy." in k_}, strict=True)
        src_[n] = path
    out["loaded_npz"] = src_
    log("LOADED_NPZ", **src_)
elif os.path.exists(DONE_FLAG) and json.load(open(DONE_FLAG)).get("key") == TKEY and os.path.exists(CKPT):
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    for n in TRAINED:
        ROUT[n].load_state_dict(blob["state"][n])
    for n in HEAVY:
        HEAVY[n].load_state_dict(blob["heavy"][n])
    del blob
    log("TRAINED_ALREADY", ckpt=CKPT)
else:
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
    stop = False

    if start == 0 and GATE_INIT and "step0_check" not in out:
        # held-out metrics of every gate-initialised router before its first step vs transplant of the same lag
        te = time.time()
        r0 = heldout_recall(RECALL_WINDOWS)
        pairs = {}
        for n in GATE_INIT:
            t_ = f"transplant_k{VARS[n][1]}"
            if t_ in r0:
                pairs[n] = {"vs": t_, "max_abs_metric_diff": max(abs(r0[n][d][m] - r0[t_][d][m]) for d in r0[n] for m in r0[n][d])}
        out["step0_check"] = {"windows": RECALL_WINDOWS, "pairs": pairs, "heldout": {n: r0[n] for n in list(GATE_INIT) + [p_["vs"] for p_ in pairs.values()]},
                              "s": round(time.time() - te)}
        log("STEP0_CHECK", **pairs)
        save()
        ev_s += time.time() - te
        if TINY:
            assert pairs and all(v["max_abs_metric_diff"] <= 1e-4 for v in pairs.values()), pairs

    def new_acc():
        ctx["sacc"] = {H_: torch.zeros((), device=MDEV[0]) for H_ in SI}
        if XTOK:
            ctx["xacc"] = {n: [torch.zeros((), device=XDEV), torch.zeros((), device=XDEV)] for n in XTRAINED}
        return {n: [torch.zeros((), device=RDEV[n]), torch.zeros((), device=RDEV[n])] for n in TRAINED}

    ctx["acc"], n_acc = new_acc(), 0
    step = start - 1
    for step in range(start, steps):
        lr = lr_at(step, rewarm)
        for n in TRAINED:
            for o in OPT[n]:
                for g in o.param_groups:
                    g["lr"] = lr
        for H_ in SIOPT:
            for o in SIOPT[H_]:
                for g in o.param_groups:
                    g["lr"] = lr
        for n in XOPT:
            for o in XOPT[n]:
                for g in o.param_groups:
                    g["lr"] = lr
        xb_ = TRAIN_USE[step * BATCH : (step + 1) * BATCH]
        x = xb_.long().to(IN_DEV)
        if TOOL_MODE:  # R2VARS / TWVARS: per-position weights of this batch, flattened [B*T]
            tm_b = tool_masks(xb_)[0]
            ctx["w_tw"] = (1.0 + (TOOL_UPW - 1.0) * tm_b.float()).reshape(-1).to(IN_DEV)
            ctx["w_ctl"] = (~XFLAG[step * BATCH : (step + 1) * BATCH]).float()[:, None].expand(-1, xb_.shape[1]).reshape(-1).to(IN_DEV)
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
            if SI:
                rec["standin_rel_mse"] = {str(H_): round(float(v) / n_acc, 5) for H_, v in ctx["sacc"].items()}
            if XTOK:
                rec["train_x"] = {n: {"kl_sum": round(float(a[0]) / n_acc, 5), "recall8": round(float(a[1]) / n_acc, 4)} for n, a in ctx["xacc"].items()}
            ctx["acc"], n_acc = new_acc(), 0
            if logged is None and N_GPU:
                rec["gpu_mem"] = gpu_mem()
            logged = True
            if do_eval:
                te = time.time()
                rec["heldout"] = heldout_recall(RECALL_WINDOWS)
                if XTOK:
                    rec["heldout_x"] = json.loads(json.dumps(XRES_LAST))
                    log("HELDOUT_X", step=step + 1, **{n: {d: x["all"] for d, x in v.items()} for n, v in XRES_LAST.items()})
                rec["heldout_s"] = round(time.time() - te)
                ev_s += time.time() - te
            out["curve"].append(rec)
            log("STEP", **{k: v for k, v in rec.items() if k != "heldout"}, **({"heldout_mean": {n: {m: round(float(np.mean([rec["heldout"][n][d][m] for d in EVALS])), 4) for m in ("r8", "r12", "r16", "w12")} for n in NAMES}} if "heldout" in rec else {}))
            save()
            if "heldout" in rec and plateau():
                tr["stopped_on_plateau_at_step"] = step + 1
                log("PLATEAU", step=step + 1)
                stop = True
        if CKPT_EVERY and (step + 1) % CKPT_EVERY == 0 and step + 1 < steps and not stop:
            ts = time.time()
            save_ckpt(step + 1)
            ev_s += time.time() - ts
            if STOP_AFTER_STEP and step + 1 >= STOP_AFTER_STEP:
                log("STOP_AFTER_STEP", step=step + 1)
                save()
                sys.exit(0)
        if stop:
            break
    tr.update(final_step=step + 1, train_s=round(time.time() - t0), mean_tok_per_s=round(tok_done / max(time.time() - t0 - ev_s, 1e-9)),
              gpu_mem_peak=gpu_mem() if N_GPU else None, resumed_from=start, rewarm_from=rewarm)
    if TOOL_MODE:
        tr["tool_train"] = out_tool_train
    if FINAL_CKPT:  # FINAL_CKPT=0: no final checkpoint; a restart retrains
        save_ckpt(step + 1)
        json.dump({"key": TKEY, "step": step + 1}, open(DONE_FLAG, "w"))
    save()
XOPT.clear()
OPT.clear()  # free the Adam state (half the router memory) before the evaluations
HOPT.clear()
SIOPT.clear()
if N_GPU:
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- export
EXP_DIR = EXPORT_DIR or os.path.join(RUN_DIR, "export")
os.makedirs(EXP_DIR, exist_ok=True)
if LOAD_NPZ_DIRS:
    exp = []
elif EXPORT_VARS == "all":
    exp = TRAINED
elif EXPORT_VARS == "first2":
    exp = [next(n for n in TRAINED if VARS[n][0] == f) for f in ("full", "nolast") if any(VARS[m][0] == f for m in TRAINED)]
else:
    exp = [n for n in EXPORT_VARS.split() if n not in ZERO]  # the zero-training variants have nothing to export
out["export"] = {}
for n in exp:
    f, k, H = VARS[n]
    # the original variants keep their file names; the new ones (lin_k*, lingate_k*, mlpgate_*) are named after the variant
    path = os.path.join(EXP_DIR, f"q36_router_{f}_k{k}_h{H}.npz" if n == f"{f}_k{k}_h{H}" else f"q36_router_{n}.npz")
    if trained_now or not os.path.exists(path):
        arr = {f"{L}.{kk}": v.detach().float().cpu().numpy() for L in range(NL) for kk, v in ROUT[n][L].state_dict().items()}
        if n in HEAVY:  # objective d's heavy head: extra keys {L}.heavy.* (a runner that ignores them gets the imitation router)
            arr.update({f"{L}.heavy.{kk}": v.detach().float().cpu().numpy() for L in range(NL) for kk, v in HEAVY[n][L].state_dict().items()})
        r2k = {}
        if n in R2FEATS or n in TW:  # R2VARS / TWVARS: input layout [emb_norm(emb), h_prev@L, h@L-k, h@L-k-1 (full2*), prev-token picks [NE] (*p)]
            r2k = {"__lag2__": np.array(LAG2.get(n, -1)), "__prev_picks__": np.array(n in PICKS), "__depth__": np.array(DEPTH.get(n, 1)),
                   "__hidden__": np.array(H), "__variant__": np.array(n), "__tool_weighted__": np.array(n in TW)}
        with open(path + ".tmp", "wb") as fh:
            np.savez(fh, __lag__=np.array(k), __feats__=np.array(R2FEATS.get(n, f)), **({"__objective__": np.array(OBJ[n])} if n in OBJ else {}), **r2k, **arr)
        os.replace(path + ".tmp", path)
        chk = np.load(path)
        assert str(chk["__feats__"]) == R2FEATS.get(n, f) and int(chk["__lag__"]) == k and chk["0.lin.weight"].shape == (NE, n_in_of(n, 0))
    out["export"][n] = {"path": path, "bytes": os.path.getsize(path),
                        "inputs": ("[emb_norm(emb), h_prev@L, h@L-k]; L<k: [emb_norm(emb), h_prev@L]" if f == "full" else "[emb_norm(emb), h@L-k]; L<k: [emb_norm(emb)]")}
    if not H:
        out["export"][n]["keys"] = "{L}.emb_norm.weight, {L}.lin.weight, {L}.lin.bias (no mlp.*: the direct path only)"
save()
for n in XTRAINED:  # xtok: keys {i}.lin.*, {i}.mlp.* (xemb: + {i}.emb_norm.*) for target XTOK_TARGETS[i]; names token t+1's experts
    path = os.path.join(EXP_DIR, f"q36_router_{n}.npz")
    arr = {f"{i}.{kk}": t_.detach().float().cpu().numpy() for i in range(len(XTOK_TARGETS)) for kk, t_ in XR[n][i].state_dict().items()}
    fe = "xemb" if n == "xemb" else "xtok"
    lay = ("[emb_norm(embedding of token t+1), h_t@a (token t's MoE-block input at the target layer a)]" if fe == "xemb" else
           "[h_t@A (token t's MoE-block input at the source layer A), h_t@a (token t's MoE-block input at the target layer a)]")
    with open(path + ".tmp", "wb") as fh:
        np.savez(fh, __lag__=np.array(-1), __feats__=np.array(fe), __hidden__=np.array(XHID), __variant__=np.array(n),
                 __source_layer__=np.array(XAT[n] if fe == "xtok" else -1), __targets__=np.array(XTOK_TARGETS),
                 __predicts__=np.array("token t+1's released routing at the target layers"), __input_layout__=np.array(lay), **arr)
    os.replace(path + ".tmp", path)
    out["export"][n] = {"path": path, "bytes": os.path.getsize(path), "targets": XTOK_TARGETS}
for H_ in SI:  # stand-ins: keys {L}.fc1.*, {L}.fc2.* (input [x (D), m (NE)], output D; scaled to 0 when m = 0)
    path = os.path.join(EXP_DIR, f"q36_standin_h{H_}.npz")
    arr = {f"{L}.{kk}": v.detach().float().cpu().numpy() for L in range(NL) for kk, v in SI[H_][L].state_dict().items()}
    np.savez(path, __hidden__=np.array(H_), __input__=np.array("[MoE-block input x (D), released renormalised weights of the missing picks (NE)]"), **arr)
    out["export"][f"standin_h{H_}"] = {"path": path, "bytes": os.path.getsize(path)}
save()
log("EXPORTED", files={n: v["path"] for n, v in out["export"].items()})

# ---------------------------------------------------------------- held-out recall on every held-out window
if "heldout_final" not in out:
    t0 = time.time()
    out["heldout_final"] = {"windows": HF_WINDOWS or N_HELD, "res": heldout_recall(HF_WINDOWS or N_HELD, EVAL_BATCH)}
    if XTOK:
        out["heldout_final"]["xtok"] = json.loads(json.dumps(XRES_LAST))
        out["heldout_final"]["xtok_info"] = XINFO
        log("HELDOUT_FINAL_X", **{n: {d: x["all"] for d, x in v.items()} for n, v in XRES_LAST.items()})
    out["heldout_final"]["s"] = round(time.time() - t0)
    save()


# ---------------------------------------------------------------- closed loop
def parse_cell(s):
    v = s.split(":")
    return int(v[0]), int(v[1]), (int(v[2].lstrip("c")) if len(v) > 2 and v[2] not in ("none", "") else None)


def cell_done(n, cell):
    return any(r["var"] == n and (r["m"], r["W"], r["cap"]) == cell for r in out["closed_loop"])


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
    rs = [r for r in out["closed_loop"] if r["var"] == n and (r["m"], r["W"], r["cap"]) == cell]
    return float(np.mean([x["delta"] for x in rs[0]["domains"].values()])) if rs else float("inf")


base = parse_cell(BASE_CELL)
if BASE_VARS == "all":
    bvars = NAMES
elif BASE_VARS == "lag_max":
    bvars = [n for n in NAMES if VARS[n][1] == GRID_LAG]
else:
    bvars = BASE_VARS.split()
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
    gv = GRID_VARS.split()
out["grid_vars"] = gv
cells = [parse_cell(c) for c in GRIDX.split()] if GRIDX else \
    [(m, W, None) for m in GRID_M for W in GRID_W] + [(m, W, int(c)) for c in GRID_CAPS if c != "none" for m in GRID_M for W in GRID_W if int(c) >= m]
log("GRID", vars=gv, cells=len(cells), base={n: round(mean_delta(n, base), 4) for n in bvars})
for n in gv:
    for cell in cells:
        run_cell(n, cell, "grid")
out["total_s_last_job"] = round(time.time() - t00)
save()
if SMOKE and int(E("SMOKE_CLEAN", "1")):
    for p_ in (CKPT, DONE_FLAG):  # 27 GB of smoke routers; the results, curve and the two exported files stay
        if os.path.exists(p_):
            os.remove(p_)
print("Q36_ROUTER_DONE " + RES, flush=True)
