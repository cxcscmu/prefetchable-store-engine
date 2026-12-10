"""Early routers for deepseek-ai/DeepSeek-V4.1-Flash (model_type deepseek_v41), following the recipe of
router_qwen3_5_moe.py and router_inkling2_loop.py. All released weights stay frozen; the released router still makes
the real choice at run time.

The model (inference/model.py from the release): 40 decoder layers (all 40 MoE, 384 MXFP4 routed experts + 1 FP8 shared
expert, top-6), Single-Pass mHC (4 hyper-connection streams, Sinkhorn 20 iters), CSA2 sparse attention (sliding window
128 + compressed/shared KV at kv_source_layers [2, 8, 14, 20], index_source_layers [2, 8, 14, 20, 24, 28, 32, 36],
hierarchical candidate blocks from layer 20), and Engram FP8 conditional memory at layers [1, 14] (202.8 GB, kept in
host RAM with CPU row lookup and GPU dequantization). Vision and DSpark MTP layers are skipped.

MoE block input: ffn_norm(hc_pre(x, attn_pre)) [B, T, 5120] (the exact tensor entering layers[L].ffn).
Released router (Gate): scores = sqrt(softplus(x.float() @ W.T)), indices = topk(scores + bias, 6), weights = unbiased
scores of those 6 renormalized (+ 1e-20) * 1.5. Expert activation: Clamped SwiGLU (up in [-10, 10], gate <= 10),
routing weight applied before w2. Shared expert: unconditional (no scalar gate).

Router for layer L (LagRouter: RMSNorm on embedding, linear skip + GELU MLP with zero-init output layer):
  full_k<k>_h<H>   [rmsnorm(emb), h_prev@L, h@L-k]   (L < k: first two only)
  lin_k<k>         full inputs, direct linear path only (hidden 0)
  nolast_k<k>_h<H> [rmsnorm(emb), h@L-k]             (L < k: embedding only)
  transplant_k<k>  no parameters: layer L's released gate on h@L-k (L < k: h_prev@L), ranked by sqrtsoftplus + bias
  prevtok          no parameters: layer L's released gate on h_prev@L

Target & loss (non-normalized sqrtsoftplus router, matching router_inkling2_loop.py):
  pi = 0.5 * uniform(S) + 0.5 * wn   (S = released top-6 indices, wn = renormalized unbiased scores summing to 1)
  loss = KL(pi || softmax(router logits)) / n_layers.
Every (variant, layer) router has its own AdamW and steps right after its backward inside the MoE forward.

Data: five equal parts (wiki, web, chat, code, agent), 120M tokens by default, tokenized with DeepSeek-V4.1-Flash's
tokenizer and rendered with encoding/encoding.py (DSML tool calls, thinking_mode="chat" or "thinking").

Preemption-safe for ifm_gpu_pool: atomic checkpoints every CKPT_EVERY steps and every CKPT_MINUTES wall-clock minutes,
plus clean checkpoint on SIGTERM; writes DONE_FILE only after training, export, held-out recall and closed-loop eval
all complete.

SMOKE=1: small-scale run (200 steps, small evals). TINY=1: synthetic small model on CPU (logic test of every path).
DATA_ONLY=1: build and cache the tokenized data, then exit. DATA_SYNTH=1: random token windows instead of datasets.
"""
import ast, atexit, importlib, json, math, os, random, re, shutil, signal, sys, tempfile, time, types, zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402

_cli.parse(__doc__, __file__, [
    ("--repo", "REPO", None, "Hugging Face repository of the release (default deepseek-ai/DeepSeek-V4.1-Flash)"),
    ("--model-dir", "LOCAL_SRC", None, "a local copy of the release (config, tokenizer, inference/, encoding/, safetensors)"),
    ("--run", "RUN", None, "run name (default dsv41_r_main, or dsv41_r_smoke with SMOKE=1)"),
    ("--run-dir", "RUN_DIR", None, "where the data cache, checkpoints, exports and results.json go (default runs/RUN)"),
    ("--data-dir", "DATA_DIR", None, "another run's tokenized data cache, read only (its data configuration must match)"),
    ("--work-dir", "LOCAL", None, "scratch space for downloads and dataset streams (default: temp dir, deleted at exit)"),
    ("--hf-cache", "HF_CACHE", None, "Hugging Face hub cache dir"),
    ("--results-copy", "OUT_COPY", None, "also copy results.json to this file after every save"),
    ("--done-file", "DONE_FILE", None, "file created atomically only after training, export and evaluation all succeed"),
])

t00 = time.time()
E = os.environ.get
REPO = E("REPO", "deepseek-ai/DeepSeek-V4.1-Flash")
SMOKE = bool(int(E("SMOKE", "0")))
TINY = bool(int(E("TINY", "0")))
DATA_ONLY = bool(int(E("DATA_ONLY", "0")))
DATA_SYNTH = bool(int(E("DATA_SYNTH", "1" if TINY else "0")))
RUN = E("RUN", "dsv41_r_smoke" if SMOKE else ("dsv41_r_tiny" if TINY else "dsv41_r_main"))
RUN_DIR = E("RUN_DIR", os.path.join("runs", RUN))
OUT_COPY = E("OUT_COPY", "")
DONE_FILE = E("DONE_FILE", "")
SEQ = int(E("SEQ", "64" if TINY else "1024"))
BATCH = int(E("BATCH", "4" if TINY else "8"))
EVAL_BATCH = int(E("EVAL_BATCH", "4" if TINY else "8"))
PARTS = E("PARTS", "wiki web chat code agent").split()
TRAIN_TOKENS = int(float(E("TRAIN_TOKENS", str(20 * BATCH * SEQ) if TINY else (str(200 * BATCH * SEQ) if SMOKE else "120e6"))))
N_HELD = int(E("N_HELD", "4" if TINY else ("8" if SMOKE else "64")))
RECALL_WINDOWS = int(E("RECALL_WINDOWS", "4" if TINY else ("8" if SMOKE else "16")))
GRID_WINDOWS = int(E("GRID_WINDOWS", "4" if TINY else ("8" if SMOKE else "32")))
HOLD_MOD = int(E("HOLD_MOD", "10" if SMOKE else "20"))
AGENT_CAP = int(E("AGENT_CAP", "8192"))
AGENT_MIX = {k: float(v) for k, v in (s.split(":") for s in E("AGENT_MIX", "hermes:0.4 openhands:0.3 swesmith:0.3").split())}
CODE_SHARDS = [int(s) for s in E("CODE_SHARDS", "73 77 81 91 93 50 57 0 9 87 86 34 18 20 38 28 65 85 89").split()]
CODE_MAX_CHARS = int(E("CODE_MAX_CHARS", "32000"))

# Variants: deeper lags (up to 8) because 18.8 MB MXFP4 records need more lead time than 2.8 MB records
FULL_LAGS = [int(k) for k in E("FULL_LAGS", "1 2" if TINY else "1 2 4 6 8").split()]
HID = int(E("HID", "64" if TINY else "512"))
LIN = [int(k) for k in E("LIN", "2" if TINY else "2 4 6 8").split()]
NOLAST = [int(k) for k in E("NOLAST", "").split()]
TRANSPLANT = [int(k) for k in E("TRANSPLANT", "1 2" if TINY else "1 2 4 6 8").split()]
PREVTOK = bool(int(E("PREVTOK", "1")))
DATA_DIR = E("DATA_DIR", "")
LR = float(E("LR", "1e-3"))
WARMUP = int(E("WARMUP", "10" if TINY else "200"))
REWARM = int(E("REWARM", "100"))
TF32 = bool(int(E("TF32", "1")))
SEED = int(E("SEED", "0"))
LOG_EVERY = int(E("LOG_EVERY", "5" if TINY else ("10" if SMOKE else "50")))
EVAL_EVERY = int(E("EVAL_EVERY", "10" if TINY else ("100" if SMOKE else "500")))
CKPT_EVERY = int(E("CKPT_EVERY", "10" if TINY else ("100" if SMOKE else "500")))
CKPT_MINUTES = float(E("CKPT_MINUTES", "15"))  # wall-clock checkpoint interval for preemption safety
CKPT_OPT = bool(int(E("CKPT_OPT", "1")))       # keep Adam moments so preemption resumes seamlessly
STOP_AFTER_STEP = int(E("STOP_AFTER_STEP", "0"))
STEPS_CAP = int(E("STEPS_CAP", "0"))
PLATEAU_TOL = float(E("PLATEAU_TOL", "0"))
PLATEAU_EVALS = int(E("PLATEAU_EVALS", "4"))
MIN_TOKENS = int(float(E("MIN_TOKENS", "100e6")))
K_LIST = tuple(int(v) for v in E("KLIST", "6 10 12 16").split())
RECORD_BYTES = int(E("RECORD_BYTES", "18808832"))  # 3 * 5120 * 2304 MXFP4 (codes + ue8m0/32) padded to 16 KB page
BASE_CELL = E("BASE_CELL", "4:3" if TINY else "10:3")
GRID_M = [int(v) for v in E("GRID_M", "6 10 12 16").split()]
GRID_W = [int(v) for v in E("GRID_W", "3 7 15").split()]
GRID_CAPS = E("GRID_CAPS", "none 16 32 64").split()
GRIDX = E("GRIDX", "4:3 6:3:c8" if TINY else ("10:3 12:3:c32" if SMOKE else ""))
GRID_VARS = E("GRID_VARS", "none" if SMOKE else "auto")
GRID_N_AUTO = int(E("GRID_N_AUTO", "1" if (SMOKE or TINY) else "2"))
GRID_LAG = int(E("GRID_LAG", str(max(FULL_LAGS or LIN or [4]))))
BASE_VARS = E("BASE_VARS", "lag_max" if SMOKE else "all")
EXPORT_VARS = E("EXPORT_VARS", "all")
KNOWN_CHECK = bool(int(E("KNOWN_CHECK", "0" if TINY else "1")))
PROBE_ONLY = bool(int(E("PROBE_ONLY", "0")))
EXPORT_DIR = E("EXPORT_DIR", "")
FINAL_CKPT = bool(int(E("FINAL_CKPT", "1")))
ENGRAM_CPU = bool(int(E("ENGRAM_CPU", "1")))  # keep 202.8 GB FP8 engram tables in host RAM

N_GPU = 0 if TINY else torch.cuda.device_count()
DEV0 = "cuda:0" if N_GPU else "cpu"
if N_GPU == 0:
    torch.set_num_threads(min(8, os.cpu_count() or 8))
if TF32 and N_GPU:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

GOT_SIGTERM = False


def _on_sigterm(signum, frame):
    global GOT_SIGTERM
    GOT_SIGTERM = True
    print("SIGTERM_RECEIVED will checkpoint and exit after current step", flush=True)


signal.signal(signal.SIGTERM, _on_sigterm)
os.makedirs(RUN_DIR, exist_ok=True)


def log(_tag, **kw):
    print(_tag + " " + json.dumps(kw), flush=True)


def pick_local(need_gb):
    for c in (os.environ.get("TMPDIR"), tempfile.gettempdir()):
        if not c or not os.path.isdir(c):
            continue
        try:
            if shutil.disk_usage(c).free / 2**30 >= need_gb:
                return tempfile.mkdtemp(prefix="dsv41_router_", dir=c)
        except Exception as e:  # noqa: BLE001
            print(f"scratch candidate {c}: {e!r}", flush=True)
    raise SystemExit(f"no temp folder with {need_gb} GB free: pass --work-dir")


LOCAL = E("LOCAL") or pick_local(int(E("NEED_GB", "2" if (TINY or DATA_ONLY or os.path.isdir(E("LOCAL_SRC", ""))) else "600")))
if not E("LOCAL"):
    atexit.register(lambda: shutil.rmtree(LOCAL, ignore_errors=True))

from huggingface_hub import get_token, snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

HF_TOKEN = get_token()
log("START", run=RUN, run_dir=RUN_DIR, smoke=SMOKE, tiny=TINY, data_only=DATA_ONLY, hf_token_found=HF_TOKEN is not None,
    n_gpu=N_GPU, gpus=[torch.cuda.get_device_name(i) for i in range(N_GPU)], node=os.uname().nodename,
    pool_attempt=E("POOL_ATTEMPT", "0"))


def hf_retry(what, fn, tries=int(E("HF_TRIES", "10"))):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            wait = random.uniform(float(E("HF_RETRY_MIN_S", "60")), float(E("HF_RETRY_MAX_S", "120")))
            log("HF_RETRY", what=what, attempt=i + 1, of=tries, error=repr(e)[:300], sleep_s=round(wait))
            time.sleep(wait)


# ---------------------------------------------------------------- release files & tokenizer
if os.path.isdir(E("LOCAL_SRC", "")):
    SRC = E("LOCAL_SRC")
else:
    cache_dir = E("HF_CACHE") or os.path.join(LOCAL, "hf")
    if TINY or DATA_ONLY:
        SRC = hf_retry("metadata", lambda: snapshot_download(
            REPO, cache_dir=cache_dir, token=HF_TOKEN,
            allow_patterns=["*.json", "*.py", "*.jinja", "*.txt", "LICENSE"]))
    else:
        SRC = hf_retry("release", lambda: snapshot_download(
            REPO, cache_dir=cache_dir, token=HF_TOKEN, max_workers=int(E("DL_WORKERS", "16"))))

tok = AutoTokenizer.from_pretrained(SRC)
inf_cfg_path = os.path.join(SRC, "inference", "config.json")
with open(inf_cfg_path, encoding="utf-8") as fh:
    RAW_INF_CFG = json.load(fh)

# Prompt encoder from the release
sys.path.insert(0, os.path.join(SRC, "encoding"))
import encoding as ds_encoding  # noqa: E402

if TINY:
    D, NL, NE, K = 128, 6, 16, 4
    VOCAB_SIZE = 5000
else:
    D = int(RAW_INF_CFG["dim"])
    NL = int(RAW_INF_CFG["n_layers"])
    NE = int(RAW_INF_CFG["n_routed_experts"])
    K = int(RAW_INF_CFG["n_activated_experts"])
    VOCAB_SIZE = int(RAW_INF_CFG["vocab_size"])

# ---------------------------------------------------------------- variants
VARS = {}
for k in FULL_LAGS:
    VARS[f"full_k{k}_h{HID}"] = ("full", k, HID)
for k in LIN:
    VARS[f"lin_k{k}"] = ("full", k, 0)
for k in NOLAST:
    VARS[f"nolast_k{k}_h{HID}"] = ("nolast", k, HID)
for k in TRANSPLANT:
    VARS[f"transplant_k{k}"] = ("transplant", k, 0)
if PREVTOK:
    VARS["prevtok"] = ("prevtok", 0, 0)

NAMES = list(VARS)
ZERO = [n for n in NAMES if VARS[n][0] in ("transplant", "prevtok")]
TRAINED = [n for n in NAMES if n not in ZERO]
MAXLAG = max([0] + [k for _, k, _ in VARS.values()])


def n_blocks(feats, k, L):
    if feats in ("transplant", "prevtok"):
        return 1
    if feats == "full":
        return 3 if (k > 0 and L >= k) else 2
    return 2 if (k > 0 and L >= k) else 1


def var_cost(name):
    f, k, H = VARS[name]
    zero = name in ZERO
    params, flops = 0, 0
    for L in range(NL):
        n_in = n_blocks(f, k, L) * D
        if zero:
            fl = 2 * n_in * NE
            p = 0
        else:
            p = D + n_in * NE + NE + ((n_in * H + H + H * NE + NE) if H else 0)
            fl = 2 * (n_in * NE + n_in * H + H * NE)
        params += p
        flops += fl
    return {"feats": f, "lag": k, "hidden": H, "params": params, "flops_per_token_fwd": flops,
            "fp32_mb": round(params * 4 / 1e6, 1), "bf16_mb": round(params * 2 / 1e6, 1), "trained": not zero}


VAR_INFO = {n: var_cost(n) for n in NAMES}
log("VARIANTS", n=len(NAMES), trained=len(TRAINED), total_params=sum(v["params"] for v in VAR_INFO.values()),
    params={n: v["params"] for n, v in VAR_INFO.items()})

# ---------------------------------------------------------------- data (5-part mix, DeepSeek-V4.1 encoding)
DATA_VERSION = 3
DCFG = {"version": DATA_VERSION, "repo": REPO, "seq": SEQ, "parts": PARTS, "train_tokens": TRAIN_TOKENS, "n_held": N_HELD,
        "hold_mod": HOLD_MOD, "agent_cap": AGENT_CAP, "agent_mix": AGENT_MIX, "code_shards": CODE_SHARDS,
        "code_max_chars": CODE_MAX_CHARS, "synth": DATA_SYNTH, "tiny": TINY}
N_TRAIN_PART = max(1, TRAIN_TOKENS // SEQ // len(PARTS))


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


def parse_args_str(a):
    if isinstance(a, dict):
        return json.dumps(drop_none(a), ensure_ascii=False)
    if isinstance(a, str):
        try:
            v = json.loads(a)
            return json.dumps(drop_none(v) if isinstance(v, dict) else {"input": v}, ensure_ascii=False)
        except Exception:  # noqa: BLE001
            return json.dumps({"input": a}, ensure_ascii=False)
    return json.dumps({} if a is None else {"input": a}, ensure_ascii=False)


def text_of(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def norm_tools_openai(tools):
    if not tools:
        return None
    out = []
    for t in tools if isinstance(tools, list) else []:
        if not isinstance(t, dict):
            continue
        if "function" in t and isinstance(t["function"], dict) and t["function"].get("name"):
            out.append({"type": "function", "function": drop_none(t["function"])})
        elif t.get("name"):
            out.append({"type": "function", "function": drop_none(t)})
    return out or None


def openai_to_ds(msgs):
    out, pending_ids, cid = [], [], 0
    for m in msgs:
        role = m.get("role")
        c = text_of(m.get("content"))
        if role == "system":
            out.append({"role": "system", "content": c})
        elif role == "user":
            pending_ids = []
            out.append({"role": "user", "content": c})
        elif role == "assistant":
            msg = {"role": "assistant", "content": c}
            if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]:
                msg["reasoning_content"] = m["reasoning_content"]
            tcs, raw = [], m.get("tool_calls")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:  # noqa: BLE001
                    raw = None
            pending_ids = []
            for tc in raw if isinstance(raw, list) else []:
                fn = (tc.get("function") or tc) if isinstance(tc, dict) else {}
                if isinstance(fn, str):
                    try:
                        fn = json.loads(fn)
                    except Exception:  # noqa: BLE001
                        fn = {}
                if isinstance(fn, dict) and fn.get("name"):
                    cid += 1
                    tid = (tc.get("id") if isinstance(tc, dict) else None) or f"call_{cid}"
                    pending_ids.append(tid)
                    tcs.append({"id": tid, "type": "function",
                                "function": {"name": fn["name"], "arguments": parse_args_str(fn.get("arguments"))}})
            if tcs:
                msg["tool_calls"] = tcs
            out.append(msg)
        elif role in ("tool", "function", "ipython"):
            tid = m.get("tool_call_id") or (pending_ids.pop(0) if pending_ids else f"call_{cid}")
            out.append({"role": "tool", "tool_call_id": tid, "content": c})
    return out


FN_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
PAR_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def inline_fn_to_ds(msgs):
    out, pending_ids, cid = [], [], 0
    for m in openai_to_ds(msgs):
        if m["role"] == "assistant":
            fns = FN_RE.findall(m["content"])
            if fns:
                tcs, pending_ids = [], []
                for nm, body in fns:
                    cid += 1
                    tid = f"call_{cid}"
                    pending_ids.append(tid)
                    tcs.append({"id": tid, "type": "function",
                                "function": {"name": nm, "arguments": json.dumps({p: v for p, v in PAR_RE.findall(body)}, ensure_ascii=False)}})
                m = {"role": "assistant", "content": m["content"][: m["content"].find("<function=")].strip(), "tool_calls": tcs}
            else:
                pending_ids = []
            out.append(m)
        elif m["role"] == "user" and pending_ids:
            c = m["content"]
            tid = pending_ids.pop(0)
            out.append({"role": "tool", "tool_call_id": tid,
                        "content": c[len("OBSERVATION:"):].lstrip("\n") if c.startswith("OBSERVATION:") else c})
        else:
            out.append(m)
            pending_ids = []
    return out


TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
TR_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def hermes_to_ds(row):
    tools = None
    if row.get("tools"):
        try:
            tools = norm_tools_openai(json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"])
        except Exception:  # noqa: BLE001
            tools = None
    out, pending_ids, cid = [], [], 0
    for t in row["conversations"]:
        fr, v = t.get("from"), t.get("value") or ""
        if fr == "system":
            if tools is None:
                out.append({"role": "system", "content": v})
        elif fr == "human":
            pending_ids = []
            out.append({"role": "user", "content": v})
        elif fr == "gpt":
            tcs, pending_ids = [], []
            for blk in TC_RE.findall(v):
                try:
                    j = json.loads(blk)
                except Exception:  # noqa: BLE001
                    try:
                        j = ast.literal_eval(blk)
                    except Exception:  # noqa: BLE001
                        j = None
                if isinstance(j, dict) and j.get("name"):
                    cid += 1
                    tid = f"call_{cid}"
                    pending_ids.append(tid)
                    tcs.append({"id": tid, "type": "function",
                                "function": {"name": j["name"], "arguments": parse_args_str(j.get("arguments"))}})
            msg = {"role": "assistant", "content": TC_RE.sub("", v).strip() if tcs else v}
            if tcs:
                msg["tool_calls"] = tcs
            out.append(msg)
        elif fr == "tool":
            parts = TR_RE.findall(v) or [v]
            for p in parts:
                tid = pending_ids.pop(0) if pending_ids else f"call_{cid}"
                out.append({"role": "tool", "tool_call_id": tid, "content": p})
    return out, tools


TEMPLATE_FAIL = {}


def render(name, msgs, tools=None):
    try:
        if not msgs:
            return None
        ms = [dict(m) for m in msgs]
        if tools:
            if ms[0].get("role") != "system":
                ms.insert(0, {"role": "system", "content": ""})
            ms[0]["tools"] = tools
        has_think = any(m.get("role") == "assistant" and m.get("reasoning_content") for m in ms)
        return ds_encoding.encode_messages(ms, thinking_mode="thinking" if has_think else "chat", drop_thinking=False)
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
            t = render("ultrachat", openai_to_ds(d["messages"]))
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
    return ev, tr, {"eval": "test_sft", "train": "train_sft", "render": "encoding.py"}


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
            msgs, tools = hermes_to_ds(r)
            yield r["id"], render("hermes", msgs, tools)

    def openhands():
        for r in ds_load("nebius/SWE-rebench-openhands-trajectories", split="train", streaming=True):
            yield r["instance_id"], render("openhands", openai_to_ds(r["trajectory"]), norm_tools_openai(drop_none(r.get("tools"))))

    def swesmith():
        for r in ds_load("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True):
            ms = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
            tools = r.get("tools")
            if isinstance(tools, str):
                try:
                    tools = json.loads(tools)
                except Exception:  # noqa: BLE001
                    tools = None
            yield r["instance_id"], render("swesmith", inline_fn_to_ds(ms), norm_tools_openai(drop_none(tools)))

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
                hi = min(5000, VOCAB_SIZE)
                ev_w = torch.randint(0, hi, (N_HELD, SEQ), generator=g, dtype=torch.int32)
                tr_w = torch.randint(0, hi, (N_TRAIN_PART, SEQ), generator=g, dtype=torch.int32)
                info = {"synthetic": True}
            else:
                ev, tr, info = hf_retry(p, lambda: BUILDERS[p](N_HELD, N_TRAIN_PART))
                ev_w, tr_w = ev.windows(), tr.windows()
                info.update(eval_docs=ev.docs, train_docs=tr.docs)
            info.update(eval_windows=len(ev_w), train_windows=len(tr_w), build_s=round(time.time() - t0))
            blob = {"cfg": DCFG, "eval": ev_w, "train": tr_w, "info": info}
            tmp_p = f"{path}.tmp.{os.getpid()}"
            torch.save(blob, tmp_p)
            os.replace(tmp_p, path)
            log("DATA_BUILT", part=p, **{k: v for k, v in info.items()})
        else:
            log("DATA_CACHED", part=p, eval_windows=len(blob["eval"]), train_windows=len(blob["train"]),
                **({"data_dir": DATA_DIR} if DATA_DIR else {}))
        assert len(blob["eval"]) >= min(N_HELD, GRID_WINDOWS, RECALL_WINDOWS), f"{p}: only {len(blob['eval'])} held-out windows"
        evals[p] = blob["eval"]
        trains.append(blob["train"])
        meta[p] = blob["info"]
    tr = torch.cat(trains)
    perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(SEED))
    return evals, tr[perm], meta


EVALS, TRAIN, DATA_META = build_data()
log("DATA", eval_tokens={k: int(v.numel()) for k, v in EVALS.items()}, train_tokens=int(TRAIN.numel()), s=round(time.time() - t00))
if DATA_ONLY:
    for p in PARTS:
        print(f"---- {p} eval[0][:400] ----\n" + tok.decode(EVALS[p][0][:400].tolist()), flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- model (DeepSeek-V4.1-Flash reference inference/model.py)
def _install_cpu_kernel_stub():
    """Pure-PyTorch equivalents of inference/kernel.py for CPU / TINY testing (real GPU runs use TileLang)."""
    mod = types.ModuleType("kernel")

    def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        if inplace:
            return x
        return x, x.new_ones(*x.shape[:-1], x.shape[-1] // block_size, dtype=torch.float32)

    def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float32):
        if inplace:
            return x
        return x, x.new_ones(*x.shape[:-1], x.shape[-1] // block_size, dtype=torch.float32)

    def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
        return F.linear(a.to(b.dtype), b)

    def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
        return F.linear(a.to(b.dtype), b)

    def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        b, s, _ = mixes.size()
        m = mixes.float()
        pre = torch.sigmoid(m[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
        post = 2.0 * torch.sigmoid(m[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
        c = (m[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]).view(b, s, hc_mult, hc_mult)
        c = c.softmax(-1) + eps
        c = c / (c.sum(-2, keepdim=True) + eps)
        for _ in range(sinkhorn_iters - 1):
            c = c / (c.sum(-1, keepdim=True) + eps)
            c = c / (c.sum(-2, keepdim=True) + eps)
        return pre, post, c

    def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        b, s, h, d = q.shape
        valid = topk_idxs >= 0
        safe_idx = topk_idxs.clamp_min(0)
        # gather [b, s, topk, d]
        kv_g = kv.unsqueeze(1).expand(b, s, -1, d).gather(2, safe_idx.long().unsqueeze(-1).expand(-1, -1, -1, d))
        scores = torch.einsum("bshd,bskd->bshk", q.float(), kv_g.float()) * softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(2), -1e30)
        sink = attn_sink.float().view(1, 1, h, 1).expand(b, s, h, 1)
        probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
        probs = probs.masked_fill(~valid.unsqueeze(2), 0.0)
        o = torch.einsum("bshk,bskd->bshd", probs, kv_g.float())
        return o.to(q.dtype)

    mod.act_quant = act_quant
    mod.fp4_act_quant = fp4_act_quant
    mod.fp8_gemm = fp8_gemm
    mod.fp4_gemm = fp4_gemm
    mod.hc_split_sinkhorn = hc_split_sinkhorn
    mod.sparse_attn = sparse_attn
    sys.modules["kernel"] = mod


sys.path.insert(0, os.path.join(SRC, "inference"))
if N_GPU == 0:
    _install_cpu_kernel_stub()
import model as ds_model  # noqa: E402

# Device-aware replacement for model.py's default-device get_window_topk_idxs
_WIN_IDX_CACHE = {}


def _get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int):
    dev = torch.device(f"cuda:{torch.cuda.current_device()}") if N_GPU else torch.device("cpu")
    key = (window_size, bsz, seqlen, start_pos, str(dev))
    res = _WIN_IDX_CACHE.get(key)
    if res is not None:
        return res
    if start_pos == 0:
        end = torch.arange(seqlen, device=dev).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=dev)
        idxs = torch.where(idxs > end, -1, idxs)
    else:
        oldest = start_pos % window_size + 1
        idxs = torch.cat([torch.arange(oldest, window_size, device=dev), torch.arange(oldest, device=dev)])
        idxs = torch.where(idxs > start_pos, -1, idxs)
    res = idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()
    if len(_WIN_IDX_CACHE) > 64:
        _WIN_IDX_CACHE.clear()
    _WIN_IDX_CACHE[key] = res
    return res


ds_model.get_window_topk_idxs = _get_window_topk_idxs


def make_model_args():
    if TINY:
        return ds_model.ModelArgs(
            max_batch_size=max(BATCH, EVAL_BATCH), max_seq_len=max(SEQ, 64),
            dtype="bf16", expert_dtype=None, vocab_size=VOCAB_SIZE,
            dim=D, moe_inter_dim=64, n_layers=NL, n_mtp_layers=0,
            n_heads=8, n_routed_experts=NE, n_shared_experts=1, n_activated_experts=K,
            score_func="sqrtsoftplus", route_scale=1.5, swiglu_limit=10.0,
            q_lora_rank=64, head_dim=64, rope_head_dim=32, o_groups=4, o_lora_rank=32,
            window_size=32, compress_ratios=(0, 0, 2, 2, 1, 1),
            kv_source_layers=(2, 4), index_source_layers=(2, 4),
            index_n_heads=4, index_head_dim=32, index_topk=16,
            candidate_source_layer=4, candidate_topk_blocks=8, candidate_block_size=4,
            hc_mult=4, hc_sinkhorn_iters=10, engram_layer_ids=(),
            vision_n_layers=0, dspark_block_size=0,
        )
    cfg = dict(RAW_INF_CFG)
    cfg["max_batch_size"] = max(BATCH, EVAL_BATCH)
    cfg["max_seq_len"] = SEQ
    cfg["vision_n_layers"] = 0
    cfg["n_mtp_layers"] = 0
    cfg["dspark_block_size"] = 0
    cfg["compress_ratios"] = tuple(cfg["compress_ratios"][: cfg["n_layers"]])
    for k_ in ("kv_source_layers", "index_source_layers", "engram_layer_ids", "engram_num_embeddings", "dspark_target_layer_ids"):
        if k_ in cfg and isinstance(cfg[k_], list):
            cfg[k_] = tuple(cfg[k_])
    return ds_model.ModelArgs(**cfg)


def plan_devices():
    """Layers evenly over all GPUs (5 layers/GPU on 8xH200 -> ~38 GB/GPU); routers spread by LPT."""
    if N_GPU == 0:
        return [torch.device("cpu")] * NL, {n: "cpu" for n in NAMES}, {}
    mdev = [torch.device(f"cuda:{L * N_GPU // NL}") for L in range(NL)]
    load = [0] * N_GPU
    rdev = {}
    for n in sorted(NAMES, key=lambda nm: -VAR_INFO[nm]["params"]):
        g = min(range(N_GPU), key=lambda i: load[i])
        rdev[n] = f"cuda:{g}"
        load[g] += VAR_INFO[n]["params"] * 12
    plan = {i: {"layers": [L for L in range(NL) if mdev[L].index == i],
                "router_gb": round(load[i] / 2**30, 2),
                "variants": [n for n in NAMES if rdev[n] == f"cuda:{i}"],
                "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)} for i in range(N_GPU)}
    return mdev, rdev, plan


MDEV, RDEV, PLAN = plan_devices()
IN_DEV = MDEV[0]
OUT_DEV = MDEV[-1]
log("MEMORY_PLAN", plan={str(k): v for k, v in PLAN.items()}, engram_cpu=ENGRAM_CPU)


def dequant_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_b = weight.size(0) // scale.size(0)
    in_b = weight.size(1) // scale.size(1)
    assert (out_b, in_b) in ((32, 32), (128, 128)), (weight.shape, scale.shape)
    w = weight.unflatten(0, (-1, out_b)).unflatten(-1, (-1, in_b)).float() * scale[:, None, :, None].float()
    return w.flatten(2, 3).flatten(0, 1).bfloat16()


def reattach_scales(mod):
    """Restore Linear.weight.scale after meta->device materialization."""
    for m in mod.modules():
        if isinstance(m, ds_model.Linear) and m.scale is not None:
            m.weight.scale = m.scale


def patch_engram_cpu(layer, target_dev):
    """Keep 202.8 GB FP8 engram table on CPU; look up rows on CPU, dequantize small slice on GPU."""
    emb = layer.engram.embed
    emb.to("cpu")

    def fwd_cpu(indices: torch.Tensor) -> torch.Tensor:
        idx_cpu = indices.cpu()
        vals = F.embedding(idx_cpu, emb.weight).to(target_dev, non_blocking=True)
        scs = F.embedding(idx_cpu, emb.scale).to(target_dev, non_blocking=True)
        out = vals.float().unflatten(-1, (-1, emb.block_size)) * scs.float().unsqueeze(-1)
        return out.flatten(-2).to(torch.bfloat16)

    emb.forward = fwd_cpu


def reinit_buffers(model_obj, args):
    """Re-initialize non-persistent buffers after materializing from meta."""
    ds_model.precompute_freqs_cis.cache_clear()
    for L, layer in enumerate(model_obj.layers):
        dev = MDEV[L]
        attn = layer.attn
        attn.window_kv_cache = torch.zeros(args.max_batch_size, args.window_size, attn.head_dim, dtype=torch.bfloat16, device=dev)
        if attn.is_kv_source:
            attn.compress_kv_cache = torch.zeros(args.max_batch_size, args.max_seq_len // attn.compress_ratio, attn.head_dim,
                                                 dtype=torch.bfloat16, device=dev)
            if attn.compressor.compress_ratio > 1:
                st = (args.max_batch_size, attn.compressor.compress_ratio, attn.head_dim)
                attn.compressor.kv_state = torch.zeros(st, dtype=torch.float32, device=dev)
                attn.compressor.score_state = torch.full(st, -torch.inf, dtype=torch.float32, device=dev)
        if attn.is_index_source and attn.indexer.owns_k:
            attn.indexer.k_cache = torch.zeros(args.max_batch_size, args.max_seq_len // attn.compress_ratio,
                                               args.index_head_dim, dtype=torch.bfloat16, device=dev)
        orig_sl, rtheta = (args.original_seq_len, args.compress_rope_theta) if attn.compress_ratio else (0, args.rope_theta)
        attn.freqs_cis = ds_model.precompute_freqs_cis(
            attn.rope_head_dim, args.max_seq_len, orig_sl, rtheta, args.rope_factor, args.beta_fast, args.beta_slow
        ).to(dev)
        if attn.indexer is not None:
            attn.indexer.freqs_cis = attn.freqs_cis


def build_and_load_model():
    t_ld = time.time()
    args = make_model_args()
    with ds_model.set_dtype(torch.bfloat16):
        return _build_and_load_model_bf16(t_ld, args)


def _build_and_load_model_bf16(t_ld, args):
    if TINY:
        torch.manual_seed(1)
        m = ds_model.Transformer(args, tokenizer=None)
        with torch.no_grad():
            for p_ in m.parameters():
                p_.normal_(0, 0.05)
            for L, layer in enumerate(m.layers):
                layer.to(MDEV[L])
                layer.ffn.gate.bias.zero_()
                layer.attn.attn_sink.zero_()
        reinit_buffers(m, args)
        m.eval()
        for p_ in m.parameters():
            p_.requires_grad_(False)
        return m, args

    # Real model: build on meta, materialize per-layer directly to target GPU (and engram.embed to CPU)
    orig_hash_cls = ds_model.NgramHashState
    ds_model.NgramHashState = lambda *a, **kw: None
    try:
        with torch.device("meta"):
            m = ds_model.Transformer(args, tokenizer=None)
    finally:
        ds_model.NgramHashState = orig_hash_cls
    # Build engram hash state on CPU (real tensors, ~1 MB)
    m.engram_hash = ds_model.NgramHashState(args, m.engram_layout, tok) if m.engram_layout is not None else None
    m.embed.to_empty(device=IN_DEV)
    m.norm.to_empty(device=OUT_DEV)
    m.head.to_empty(device=OUT_DEV)
    for L, layer in enumerate(m.layers):
        engram_mod = layer.engram
        engram_emb = engram_mod.embed if engram_mod is not None else None
        if engram_emb is not None and ENGRAM_CPU:
            engram_mod.embed = None
        layer.to_empty(device=MDEV[L])
        if engram_emb is not None and ENGRAM_CPU:
            engram_emb.to_empty(device="cpu")
            engram_mod.embed = engram_emb
            patch_engram_cpu(layer, MDEV[L])
    reattach_scales(m)
    reinit_buffers(m, args)

    idx_path = os.path.join(SRC, "model.safetensors.index.json")
    wm = json.load(open(idx_path, encoding="utf-8"))["weight_map"]
    shards = {}
    for k, fn in wm.items():
        shards.setdefault(fn, []).append(k)

    sd = dict(m.named_parameters())
    expected = set(sd.keys())
    loaded, skipped = set(), [0]
    wo_a_pend = {}  # handle wo_a.weight / wo_a.scale even if across shards

    import concurrent.futures
    import threading

    meta_lock = threading.Lock()
    dev_locks = {str(p.device): threading.Lock() for p in sd.values()}
    load_workers = max(1, int(E("LOAD_WORKERS", "8")))
    # Schedule largest shards (101.5 GB Engram shards) first so they overlap with GPU shards
    ordered_shards = sorted(shards, key=lambda fn: -os.path.getsize(os.path.join(SRC, fn)))

    def _load_shard(fn):
        fpath = os.path.join(SRC, fn)
        local_loaded, local_skipped = [], 0
        with safe_open(fpath, framework="pt", device="cpu") as f:
            for k in shards[fn]:
                name = k[len("model."):] if k.startswith("model.") else k
                if name.startswith(("vision.", "aligner.", "mtp.", "image_")) or name.endswith(".bias_vl"):
                    local_skipped += 1
                    continue
                if name.endswith("wo_a.weight") or name.endswith("wo_a.scale"):
                    base = name.rsplit(".", 1)[0]
                    t_w = f.get_tensor(k)
                    pair = None
                    with meta_lock:
                        wo_a_pend.setdefault(base, {})[name.rsplit(".", 1)[1]] = t_w
                        if len(wo_a_pend[base]) == 2:
                            pair = wo_a_pend.pop(base)
                    if pair is not None:
                        w_bf16 = dequant_wo_a(pair["weight"], pair["scale"])
                        wkey = base + ".weight"
                        p = sd[wkey]
                        with dev_locks[str(p.device)]:
                            if p.device.type == "cuda":
                                torch.cuda.set_device(p.device)
                            p.data.copy_(w_bf16.to(p.device))
                        local_loaded.append(wkey)
                    continue
                if name not in sd:
                    raise RuntimeError(f"unexpected checkpoint tensor {k} -> {name}")
                t = f.get_tensor(k)
                p = sd[name]
                if "experts." in name and "shared_experts" not in name and t.dtype == torch.int8:
                    t = t.view(torch.float4_e2m1fn_x2)
                elif t.dtype != p.dtype:
                    t = t.to(p.dtype)
                assert tuple(t.shape) == tuple(p.shape), (name, t.shape, p.shape)
                with dev_locks[str(p.device)]:
                    if p.device.type == "cuda":
                        torch.cuda.set_device(p.device)
                    p.data.copy_(t.to(p.device))
                local_loaded.append(name)
        with meta_lock:
            loaded.update(local_loaded)
            skipped[0] += local_skipped

    if load_workers > 1 and len(ordered_shards) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=load_workers) as ex:
            for fut in [ex.submit(_load_shard, fn) for fn in ordered_shards]:
                fut.result()
    else:
        for fn in ordered_shards:
            _load_shard(fn)
    skipped = skipped[0]

    assert not wo_a_pend, f"unpaired wo_a tensors: {list(wo_a_pend)}"
    missing = expected - loaded
    assert not missing, f"missing {len(missing)} tensors: {sorted(missing)[:10]}"
    m.eval()
    for p_ in m.parameters():
        p_.requires_grad_(False)
    log("LOADED", s=round(time.time() - t_ld), tensors=len(loaded), skipped=skipped, shards=len(shards))
    return m, args


model, MARGS = build_and_load_model()
blocks = [layer.ffn for layer in model.layers]
assert all(isinstance(b, ds_model.MoE) for b in blocks)
assert blocks[0].gate.weight.shape == (NE, D) and blocks[0].gate.topk == K


def forward_backbone(input_ids: torch.Tensor, return_logits: bool = False):
    """Pipeline-parallel forward over layers 0..NL-1 on MDEV[L], keeping Engram lookup on CPU."""
    with ds_model.set_dtype(torch.bfloat16):
        ds_model.shared_attn.compress_kv = None
        ds_model.shared_attn.index_k = None
        ds_model.shared_attn.topk_idxs = None
        ds_model.shared_attn.candidates = None

        ids_cpu = input_ids.cpu() if input_ids.device.type != "cpu" else input_ids
        engram_hashes = model.engram_hash(ids_cpu, 0, None) if model.engram_hash is not None else None

        if N_GPU:
            torch.cuda.set_device(IN_DEV)
        h0 = model.embed(input_ids.to(IN_DEV))
        ctx["emb"], ctx["hs"], ctx["fc"] = h0, [], {}
        h = h0.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
        pre_mix = ds_model.make_identity_pre_mix(h, model.hc_mult)

        cur_dev = IN_DEV
        for L, layer in enumerate(model.layers):
            dev = MDEV[L]
            if N_GPU:
                torch.cuda.set_device(dev)
            if dev != cur_dev:
                h = h.to(dev)
                pre_mix = pre_mix.to(dev)
                sa = ds_model.shared_attn
                if sa.compress_kv is not None and sa.compress_kv.device != dev:
                    sa.compress_kv = sa.compress_kv.to(dev)
                if sa.index_k is not None and sa.index_k.device != dev:
                    sa.index_k = sa.index_k.to(dev)
                if sa.topk_idxs is not None and sa.topk_idxs.device != dev:
                    sa.topk_idxs = sa.topk_idxs.to(dev)
                if sa.candidates is not None and sa.candidates.device != dev:
                    sa.candidates = sa.candidates.to(dev)
                cur_dev = dev
            if layer.engram is not None:
                eh = engram_hashes[:, :, layer.engram.layer_hash_index, :]
                h = layer.engram(h, eh if ENGRAM_CPU else eh.to(dev), None)
            h, pre_mix = layer(h, 0, pre_mix, None)

        if not return_logits:
            return None
        if N_GPU:
            torch.cuda.set_device(OUT_DEV)
        if h.device != OUT_DEV:
            h, pre_mix = h.to(OUT_DEV), pre_mix.to(OUT_DEV)
        h = model.layers[-1].hc_pre(h, pre_mix)
        h = model.norm(h)
        return h  # [B, T, D] ready for model.head (chunked in nll)


# ---------------------------------------------------------------- routers + optimizers (explicitly fp32!)
class LagRouter(nn.Module):
    def __init__(self, n_in_blocks, hidden):
        super().__init__()
        n_in = n_in_blocks * D
        self.emb_norm = nn.RMSNorm(D, dtype=torch.float32)
        self.lin = nn.Linear(n_in, NE, bias=True, dtype=torch.float32)
        nn.init.normal_(self.lin.weight, std=n_in**-0.5)
        nn.init.zeros_(self.lin.bias)
        if hidden:
            self.mlp = nn.Sequential(
                nn.Linear(n_in, hidden, dtype=torch.float32),
                nn.GELU(),
                nn.Linear(hidden, NE, dtype=torch.float32),
            )
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)
        else:
            self.mlp = None

    def forward(self, emb, *states):
        x = torch.cat([self.emb_norm(emb.float())] + [s.float() for s in states], dim=-1)
        return self.lin(x) if self.mlp is None else self.lin(x) + self.mlp(x)


ROUT, OPT = {}, {}
with ds_model.set_dtype(torch.float32):
    for n in TRAINED:
        f, k, H = VARS[n]
        torch.manual_seed(SEED * 1000 + zlib.crc32(n.encode()) % 1000)
        ROUT[n] = nn.ModuleList([LagRouter(n_blocks(f, k, L), H) for L in range(NL)]).to(RDEV[n])
        assert sum(p.numel() for p in ROUT[n].parameters()) == VAR_INFO[n]["params"], n


def make_opts():
    for n in TRAINED:
        fused = RDEV[n] != "cpu"
        OPT[n] = [torch.optim.AdamW(ROUT[n][L].parameters(), lr=LR, weight_decay=0.0, fused=fused) for L in range(NL)]


ctx = {"rule": "orig", "emb": None, "hs": [], "fc": {}}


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
        c[("prev", L)] = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
    return c[("prev", L)]


def on_dev(dev, key, t):
    c = fc(dev)
    if key not in c:
        c[key] = t.to(dev, non_blocking=True)
    return c[key]


GATE32 = {}


def gate32(dev, L):
    key = (str(dev), L)
    if key not in GATE32:
        g = blocks[L].gate
        GATE32[key] = (g.weight.detach().to(dev).float(), g.bias.detach().to(dev).float(), float(g.gate_temp))
    return GATE32[key]


def transplant_scores(dev, k, L):
    h = feat(dev, L - k) if (k > 0 and L >= k) else prev_on(dev, L)
    w, b, temp = gate32(dev, L)
    sc = F.softplus(F.linear(h.reshape(-1, D).float(), w) / temp).sqrt()
    return sc + b


def scores_of(n, L):
    f, k, _ = VARS[n]
    dev = RDEV[n]
    if f in ("transplant", "prevtok"):
        return transplant_scores(dev, k, L)
    e = emb_on(dev)
    d = e.shape[-1]
    st = []
    if f == "full":
        st.append(prev_on(dev, L).reshape(-1, d))
    if k > 0 and L >= k:
        st.append(feat(dev, L - k).reshape(-1, d))
    return ROUT[n][L](e.reshape(-1, d), *st)


def gc_feats(L):
    for c in ctx["fc"].values():
        for key in [q for q in c if (isinstance(q, int) and q < L - MAXLAG) or (isinstance(q, tuple) and q[1] <= L)]:
            del c[key]
    if L - MAXLAG - 1 >= 0 and ctx["rule"] != "probe":
        ctx["hs"][L - MAXLAG - 1] = None


def make_fwd(L, blk):
    def fwd(hidden_states, image_mask=None):
        B, T, d = hidden_states.shape
        ctx["hs"].append(hidden_states)
        x = hidden_states.view(-1, d)
        g = blk.gate
        # Exact DeepSeek-V4.1-Flash Gate arithmetic (sqrtsoftplus + bias, renorm + 1e-20, * route_scale)
        raw_logits = F.linear(x.float(), g.weight.float()) / g.gate_temp
        scores = F.softplus(raw_logits).sqrt()
        sel_scores = scores + g.bias
        sel = sel_scores.topk(K, dim=-1).indices
        w_unnorm = scores.gather(1, sel)
        wn = w_unnorm / (w_unnorm.sum(dim=-1, keepdim=True) + 1e-20)
        weights = wn * g.route_scale

        rule = ctx["rule"]
        if rule == "train":
            # Target pi = 0.5 * uniform(top-K) + 0.5 * wn (Inkling sigmoid/non-normalized target)
            tgt = torch.zeros((x.shape[0], NE), dtype=torch.float32, device=x.device).scatter_(1, sel, 0.5 / K).scatter_add_(1, sel, 0.5 * wn)
            hit = torch.zeros((x.shape[0], NE), dtype=torch.bool, device=x.device).scatter_(1, sel, True)
            with torch.enable_grad():
                for n in TRAINED:
                    dev = RDEV[n]
                    if N_GPU:
                        torch.cuda.set_device(dev)
                    z = scores_of(n, L)
                    loss = F.kl_div(F.log_softmax(z, dim=-1), on_dev(dev, ("tgt", L), tgt), reduction="batchmean") / NL
                    loss.backward()
                    o = OPT[n][L]
                    o.step()
                    o.zero_grad(set_to_none=True)
                    a = ctx["acc"][n]
                    a[0] += loss.detach()
                    a[1] += on_dev(dev, ("hit", L), hit).gather(1, z.detach().topk(K, dim=-1).indices).float().mean()
            if N_GPU:
                torch.cuda.set_device(MDEV[L])
        elif rule == "recall":
            for n in NAMES:
                dev = RDEV[n]
                if N_GPU:
                    torch.cuda.set_device(dev)
                z = scores_of(n, L)
                top = z.topk(max(K_LIST), dim=-1).indices
                s_, w_ = on_dev(dev, ("sel", L), sel), on_dev(dev, ("wn", L), wn)
                r = ctx["rec"][n]
                for i, m in enumerate(K_LIST):
                    h_ = (s_[:, :, None] == top[:, None, :m]).any(-1)
                    r[i, 0] += h_.float().mean(-1).sum()
                    r[i, 1] += (w_ * h_).sum()
                r[:, 2] += x.shape[0]
            if N_GPU:
                torch.cuda.set_device(MDEV[L])
        elif rule == "probe":
            p = ctx["probe"]
            p["sel"].append(sel.detach().cpu())
            p["in"].append(hidden_states.detach())
            hit = torch.zeros((x.shape[0], NE), dtype=torch.bool, device=x.device).scatter_(1, sel, True)
            for n in NAMES:
                dev = RDEV[n]
                if N_GPU:
                    torch.cuda.set_device(dev)
                z = scores_of(n, L)
                p["recall"].setdefault(n, []).append(float(hit.gather(1, z.topk(K, dim=-1).indices.to(hit.device)).float().mean()))
                if L in (0, VARS[n][1], NL - 1) and n in TRAINED:
                    p["width"][f"{n}_L{L}"] = int(ROUT[n][L].lin.in_features)
            if N_GPU:
                torch.cuda.set_device(MDEV[L])
        elif rule == "route":
            m, W, cap = ctx["m"], ctx["W"], ctx["cap"]
            dev = RDEV[ctx["var"]]
            if N_GPU:
                torch.cuda.set_device(dev)
            z = scores_of(ctx["var"], L)
            if N_GPU:
                torch.cuda.set_device(MDEV[L])
            pred = torch.zeros((x.shape[0], NE), dtype=torch.bool, device=z.device).scatter_(1, z.topk(m, dim=-1).indices, True).to(x.device).view(B, T, NE)
            if cap is None:
                pf = pred.float()
                c = pf.cumsum(1)
                c_old = torch.cat([torch.zeros_like(c[:, : W + 1]), c[:, : -(W + 1)]], dim=1)[:, :T]
                avail = (c - c_old) > 0
                new = pred & ~((c - pf - c_old) > 0)
                reads = new.float().sum(-1).mean()
                held_ = avail.float().sum(-1).mean()
                evicted = torch.zeros((), dtype=torch.float64, device=x.device)
                avail = avail.view(-1, NE)
            else:
                assert cap >= m, "cap below m"
                far = -(10**6)
                last_named = torch.full((B, NE), far, device=x.device)
                avail_all = torch.zeros_like(pred)
                reads, held_, evicted = (torch.zeros((), dtype=torch.float64, device=x.device) for _ in range(3))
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
                    idx = (cand * NE + tie).topk(m, largest=False).indices
                    drop = rank < over[:, None]
                    last_named.scatter_(1, idx, torch.where(drop, torch.full_like(idx, far), last_named.gather(1, idx)))
                    av.scatter_(1, idx, av.gather(1, idx) & ~drop)
                    evicted += over.sum()
                    avail_all[:, t] = av
                    held_ += av.float().sum(-1).mean()
                reads, held_, evicted = reads / T, held_ / T, evicted / T / B
                avail = avail_all.view(-1, NE)
            hitm = avail.gather(1, sel)
            a = ctx["acc"]
            a[L] += torch.stack([(wn * hitm).sum() / wn.shape[0], hitm.float().mean(), reads, held_, evicted]).to(a.device)
            a[NL] += 1 if L == 0 else 0
            # Closed-loop substitution: released router picks top-K among available experts
            sel = sel_scores.masked_fill(~avail, -1e30).topk(K, dim=-1).indices
            w_sub = scores.gather(1, sel)
            weights = (w_sub / (w_sub.sum(dim=-1, keepdim=True) + 1e-20)) * g.route_scale

        # Exact MoE expert dispatch (sorted by expert: 0 torch.where GPU->CPU syncs;
        # hoisted row-wise act_quant + fused w1/w3 fp4_gemm on GPU, verified by PROBE_OK)
        flat_e = sel.reshape(-1)
        order = flat_e.argsort(stable=True)
        tok_ord = order // K
        top_ord = order % K
        counts = torch.bincount(flat_e, minlength=NE).tolist()
        y = torch.zeros_like(x, dtype=torch.float32)
        fe = FAST_EXP[L]
        if fe is not None:
            w13_list, s13_list, w2_list, s2_list, k_up, k_down, inter_dim, swiglu_lim = fe
            xq, xs = ds_model.act_quant(x, ds_model.fp8_block_size, ds_model.scale_fmt, ds_model.scale_dtype)
            xq_ord = xq.view(torch.uint8).index_select(0, tok_ord).view(xq.dtype)
            xs_ord = xs.view(torch.uint8).index_select(0, tok_ord).view(xs.dtype)
            w_ord = weights[tok_ord, top_ord].unsqueeze(-1)
            m_tot = flat_e.numel()
            gu_all = torch.empty((m_tot, 2 * inter_dim), dtype=torch.bfloat16, device=x.device)
            off = 0
            for i, c in enumerate(counts):
                if c == 0:
                    continue
                nxt = off + c
                k_up(xq_ord[off:nxt], w13_list[i], gu_all[off:nxt], xs_ord[off:nxt], s13_list[i])
                off = nxt
            gate_f = gu_all[:, :inter_dim].float()
            up_f = gu_all[:, inter_dim:].float()
            if swiglu_lim > 0:
                up_f = torch.clamp(up_f, min=-swiglu_lim, max=swiglu_lim)
                gate_f = torch.clamp(gate_f, max=swiglu_lim)
            h_all = (w_ord * (F.silu(gate_f) * up_f)).to(torch.bfloat16)
            hq, hs = ds_model.act_quant(h_all, ds_model.fp8_block_size, ds_model.scale_fmt, ds_model.scale_dtype)
            out_all = torch.empty((m_tot, d), dtype=torch.bfloat16, device=x.device)
            off = 0
            for i, c in enumerate(counts):
                if c == 0:
                    continue
                nxt = off + c
                k_down(hq[off:nxt], w2_list[i], out_all[off:nxt], hs[off:nxt], s2_list[i])
                off = nxt
            y.index_add_(0, tok_ord, out_all.float())
        else:
            off = 0
            for i, c in enumerate(counts):
                if c == 0:
                    continue
                nxt = off + c
                idx = tok_ord[off:nxt]
                top = top_ord[off:nxt]
                y.index_add_(0, idx, blk.experts[i](x[idx], weights[idx, top, None]).float())
                off = nxt
        y += blk.shared_experts(x)
        gc_feats(L)
        return y.type_as(hidden_states).view(B, T, d)

    return fwd


def prepare_fast_experts():
    """Pre-pack [w1; w3] + TileLang fp4_gemm kernels once per layer (GPU fp4 only)."""
    if N_GPU == 0 or TINY or blocks[0].experts[0].w1.weight.dtype != torch.float4_e2m1fn_x2:
        return [None] * NL
    t_fe = time.time()
    import kernel as ds_kernel  # noqa: E402

    inter_dim = blocks[0].experts[0].w1.out_features
    swiglu_lim = float(blocks[0].experts[0].swiglu_limit)
    tl_dtype = ds_kernel.FE8M0 if ds_model.scale_dtype == torch.float8_e8m0fnu else ds_kernel.FP32
    torch.cuda.set_device(MDEV[0])
    k_up = ds_kernel.fp4_gemm_kernel(2 * inter_dim, D, act_block_size=ds_model.fp8_block_size, scale_dtype=tl_dtype)
    k_down = ds_kernel.fp4_gemm_kernel(D, inter_dim, act_block_size=ds_model.fp8_block_size, scale_dtype=tl_dtype)
    res = []
    for L, blk in enumerate(blocks):
        torch.cuda.set_device(MDEV[L])
        w13_list, s13_list, w2_list, s2_list = [], [], [], []
        for e in blk.experts:
            w13 = torch.cat([e.w1.weight.data.view(torch.uint8), e.w3.weight.data.view(torch.uint8)], dim=0).contiguous().view(torch.float4_e2m1fn_x2)
            s13 = torch.cat([e.w1.scale.data.view(torch.uint8), e.w3.scale.data.view(torch.uint8)], dim=0).contiguous().view(torch.float8_e8m0fnu)
            w13_list.append(w13)
            s13_list.append(s13)
            w2_list.append(e.w2.weight.data)
            s2_list.append(e.w2.scale.data)
        res.append((w13_list, s13_list, w2_list, s2_list, k_up, k_down, inter_dim, swiglu_lim))
    log("FAST_EXPERTS_READY", s=round(time.time() - t_fe, 1), inter_dim=inter_dim, swiglu_lim=swiglu_lim)
    return res


FAST_EXP = prepare_fast_experts()
ORIG_FWD = [blk.forward for blk in blocks]
for L, blk in enumerate(blocks):
    blk.forward = make_fwd(L, blk)


@torch.no_grad()
def nll(data, batch=EVAL_BATCH):
    tot, n = torch.zeros((), dtype=torch.float64, device=OUT_DEV), 0
    for i in range(0, len(data), batch):
        xb = data[i : i + batch].long()
        hs = forward_backbone(xb, return_logits=True)
        hs_flat, y = hs[:, :-1].reshape(-1, D), xb[:, 1:].reshape(-1).to(OUT_DEV)
        for j in range(0, len(y), 1024):
            lg = F.linear(hs_flat[j : j + 1024].float(), model.head.weight)
            tot += F.cross_entropy(lg, y[j : j + 1024], reduction="sum").double()
        n += len(y)
    return float(tot) / n


def gpu_mem():
    return {f"cuda:{i}": {"alloc_gb": round(torch.cuda.memory_allocated(i) / 2**30, 1),
                          "peak_gb": round(torch.cuda.max_memory_allocated(i) / 2**30, 1),
                          "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)} for i in range(N_GPU)}


out = {"repo": REPO, "run": RUN, "smoke": SMOKE, "tiny": TINY, "data_cfg": DCFG, "data": DATA_META,
       "seq": SEQ, "batch": BATCH, "lr": LR, "warmup": WARMUP, "train_tokens_target": TRAIN_TOKENS,
       "loss": "KL(0.5*uniform(top-6) + 0.5*wn || router softmax) per layer, batchmean / n_layers",
       "tf32": TF32, "variants": VAR_INFO, "memory_plan": PLAN, "record_bytes": RECORD_BYTES,
       "k": K, "n_experts": NE, "n_layers": NL,
       "gpu": [torch.cuda.get_device_name(i) for i in range(N_GPU)] or ["cpu"], "jobs": []}
if DATA_DIR:
    out["data_dir"] = DATA_DIR
RES = os.path.join(RUN_DIR, "results.json")
if os.path.exists(RES):
    try:
        old = json.load(open(RES, encoding="utf-8"))
        if old.get("data_cfg") == DCFG and list(old.get("variants", {})) == NAMES:
            for k_ in ("probe", "ref", "closed_loop", "curve", "heldout_final", "training", "grid_vars", "jobs"):
                if k_ in old:
                    out[k_] = old[k_]
    except Exception as e:  # noqa: BLE001
        log("RESULTS_UNREADABLE", error=repr(e)[:200])
out.setdefault("closed_loop", [])
out["jobs"].append({"job": E("POOL_JOB_ID") or E("SLURM_JOB_ID"), "attempt": E("POOL_ATTEMPT", "0"),
                    "node": os.uname().nodename, "gpu": out["gpu"], "start": time.strftime("%Y-%m-%d %H:%M:%S")})


def save():
    with open(RES + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    os.replace(RES + ".tmp", RES)
    if OUT_COPY and not TINY:
        try:
            os.makedirs(os.path.dirname(OUT_COPY), exist_ok=True)
            shutil.copy(RES, OUT_COPY)
        except Exception as e:  # noqa: BLE001
            log("OUT_COPY_FAIL", error=repr(e)[:200])


@torch.no_grad()
def run_probe():
    rec = {"gpu_mem_after_load": gpu_mem() if N_GPU else None,
           "layer_device": sorted({str(d) for d in MDEV}), "router_devices": sorted(set(RDEV.values()))}
    x = EVALS[PARTS[0]][0, : min(32, SEQ)].long().unsqueeze(0)
    gate_sel, ln_out = [], []
    hooks = [b.gate.register_forward_hook(lambda m, i, o: gate_sel.append(o[1].detach().cpu())) for b in blocks]
    for L, blk in enumerate(blocks):
        blk.forward = ORIG_FWD[L]
    ctx["rule"] = "orig"
    hs_ref = forward_backbone(x, return_logits=True)
    ref = F.linear(hs_ref.float(), model.head.weight)
    for h in hooks:
        h.remove()
    for L, blk in enumerate(blocks):
        blk.forward = make_fwd(L, blk)
    hooks = [layer.ffn_norm.register_forward_hook(lambda m, i, o: ln_out.append(o.detach())) for layer in model.layers]
    ctx["rule"], ctx["probe"] = "probe", {"sel": [], "in": [], "recall": {}, "width": {}}
    hs_new = forward_backbone(x, return_logits=True)
    lg = F.linear(hs_new.float(), model.head.weight)
    for h in hooks:
        h.remove()
    p = ctx["probe"]
    ctx["rule"] = "orig"
    rec["hook_identity"] = {
        "ffn_norm_out_eq_block_in": len(ln_out) == len(p["in"]) == NL and all(torch.equal(a, b) for a, b in zip(ln_out, p["in"])),
        "released_gate_topk_eq_ours": len(gate_sel) == NL and all(torch.equal(a.sort(-1).values, b.sort(-1).values) for a, b in zip(gate_sel, p["sel"])),
    }
    rec["replaced_vs_released_logits_max_abs"] = float((lg - ref).abs().max())
    rec["router_input_width"] = p["width"]
    rec["untrained_router_recall"] = {n: round(float(np.mean(r)), 4) for n, r in p["recall"].items()}
    rec["chance_recall"] = round(K / NE, 4)

    s = tok("The capital of France is", return_tensors="pt", add_special_tokens=False).input_ids % VOCAB_SIZE
    lg_s = F.linear(forward_backbone(s, return_logits=True)[0, -1].float(), model.head.weight)
    rec["known_sentence_top5"] = [tok.decode([t]) for t in lg_s.topk(5).indices.tolist()]
    sent = "The quick brown fox jumps over the lazy dog. Water boils at 100 degrees Celsius at sea level."
    ids = tok(sent, return_tensors="pt", add_special_tokens=False).input_ids % VOCAB_SIZE
    lg2 = F.linear(forward_backbone(ids, return_logits=True)[0, :-1].float(), model.head.weight)
    rec["known_sentence_loss"] = float(F.cross_entropy(lg2, ids[0, 1:].to(lg2.device)))
    rec["probe_s"] = round(time.time() - t00)
    rec["gpu_mem_after_probe"] = gpu_mem() if N_GPU else None
    log("PROBE", **rec)
    out["probe"] = rec
    ok = all(rec["hook_identity"].values()) and rec["replaced_vs_released_logits_max_abs"] < 1e-2
    if KNOWN_CHECK and (not any("Paris" in t for t in rec["known_sentence_top5"]) or not rec["known_sentence_loss"] < 4.0):
        print("PROBE_FAIL known sentence: wrong forward?", flush=True)
        sys.exit(3)
    if not ok:
        print("PROBE_FAIL hooks/exactness", flush=True)
        sys.exit(4)
    print("PROBE_OK", flush=True)


_ckpt_path = os.path.join(RUN_DIR, "ckpt.pt")
_p = out.get("probe")
_probe_cached = (
    not PROBE_ONLY and not TINY and os.path.exists(_ckpt_path) and isinstance(_p, dict)
    and all(_p.get("hook_identity", {}).values()) and _p.get("replaced_vs_released_logits_max_abs", 1.0) < 1e-2
)
if _probe_cached:
    log("PROBE_SKIPPED_RESUMING", prev_max_abs=_p.get("replaced_vs_released_logits_max_abs"))
else:
    run_probe()
    save()
if PROBE_ONLY:
    sys.exit(0)


@torch.no_grad()
def heldout_recall(n_windows, batch=BATCH):
    res = {n: {} for n in NAMES}
    for d, data in EVALS.items():
        ctx["rule"] = "recall"
        ctx["rec"] = {n: torch.zeros((len(K_LIST), 3), dtype=torch.float64, device=RDEV[n]) for n in NAMES}
        for i in range(0, min(n_windows, len(data)), batch):
            forward_backbone(data[i : min(i + batch, n_windows)].long(), return_logits=False)
        ctx["rule"] = "orig"
        for n in NAMES:
            r = ctx["rec"][n].cpu().numpy()
            res[n][d] = {}
            for i, m in enumerate(K_LIST):
                res[n][d].update({f"r{m}": round(r[i, 0] / r[i, 2], 5), f"w{m}": round(r[i, 1] / r[i, 2], 5)})
    return res


# ---------------------------------------------------------------- reference losses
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
CKPT = os.path.join(RUN_DIR, "ckpt.pt")
TKEY = {"variants": NAMES, "data": DCFG, "lr": LR, "warmup": WARMUP, "steps": steps, "batch": BATCH, "seed": SEED}
DONE_FLAG = os.path.join(RUN_DIR, "trained.json")


def lr_at(step, rewarm_from):
    base = LR * min(1.0, (step + 1) / max(1, WARMUP)) if step < WARMUP else LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / max(1, steps - WARMUP))))
    if rewarm_from is not None and step - rewarm_from < REWARM:
        base *= (step - rewarm_from + 1) / REWARM
    return base


def save_ckpt(step):
    t0 = time.time()
    blob = {"key": TKEY, "step": step,
            "state": {n: {k: v.detach().cpu() for k, v in ROUT[n].state_dict().items()} for n in TRAINED},
            "curve": out.get("curve", [])}
    if CKPT_OPT:
        blob["opt"] = {n: [o.state_dict() for o in OPT[n]] for n in TRAINED}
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
    out["curve"] = blob.get("curve", [])
    log("RESUMED", step=blob["step"], adam_state=has_opt)
    return blob["step"], has_opt


def plateau():
    c = [e for e in out.get("curve", []) if "heldout" in e]
    if PLATEAU_TOL <= 0 or len(c) <= PLATEAU_EVALS or c[-1]["tokens"] < MIN_TOKENS:
        return False
    mkey = f"r{K_LIST[min(1, len(K_LIST) - 1)]}"
    mean = lambda e: float(np.mean([e["heldout"][n][d][mkey] for n in NAMES for d in EVALS]))  # noqa: E731
    return mean(c[-1]) - mean(c[-1 - PLATEAU_EVALS]) < PLATEAU_TOL


trained_now = False
if os.path.exists(DONE_FLAG) and json.load(open(DONE_FLAG, encoding="utf-8")).get("key") == TKEY and os.path.exists(CKPT):
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    for n in TRAINED:
        ROUT[n].load_state_dict(blob["state"][n])
    del blob
    log("TRAINED_ALREADY", ckpt=CKPT)
else:
    trained_now = True
    make_opts()
    start, had_opt = load_ckpt()
    rewarm = None if (start == 0 or had_opt) else start
    if start == 0:
        out["curve"], out["closed_loop"] = [], []
        out.pop("heldout_final", None)
    tr = out.setdefault("training", {})
    tr.update(steps=steps, tokens_per_step=BATCH * SEQ)
    t0, last_ckpt_t, tok_done, ev_s, logged = time.time(), time.time(), 0, 0.0, None
    if N_GPU:
        for i in range(N_GPU):
            torch.cuda.reset_peak_memory_stats(i)
    stop = False

    def new_acc():
        return {n: [torch.zeros((), dtype=torch.float64, device=RDEV[n]), torch.zeros((), dtype=torch.float64, device=RDEV[n])] for n in TRAINED}

    ctx["acc"], n_acc = new_acc(), 0
    step = start - 1
    for step in range(start, steps):
        lr = lr_at(step, rewarm)
        for n in TRAINED:
            for o in OPT[n]:
                for g in o.param_groups:
                    g["lr"] = lr
        xb = TRAIN[step * BATCH : (step + 1) * BATCH].long()
        ctx["rule"] = "train"
        with torch.no_grad():
            forward_backbone(xb, return_logits=False)
        ctx["rule"] = "orig"
        n_acc += 1
        tok_done += xb.numel()
        do_eval = (step + 1) % EVAL_EVERY == 0 or step + 1 == steps
        if (step + 1) % LOG_EVERY == 0 or do_eval:
            el = time.time() - t0 - ev_s
            tps = tok_done / max(el, 1e-9)
            rec = {"step": step + 1, "tokens": (step + 1) * BATCH * SEQ, "lr": lr, "tok_per_s": round(tps),
                   "train": {n: {"kl_sum": round(float(a[0]) / n_acc, 5), f"recall{K}": round(float(a[1]) / n_acc / NL, 4)} for n, a in ctx["acc"].items()},
                   "eta_h": round((steps - step - 1) * BATCH * SEQ / max(1, tps) / 3600, 2)}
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
            log("STEP", **{k: v for k, v in rec.items() if k != "heldout"},
                **({"heldout_mean": {n: {f"r{m}": round(float(np.mean([rec["heldout"][n][d][f"r{m}"] for d in EVALS])), 4) for m in K_LIST} for n in NAMES}} if "heldout" in rec else {}))
            save()
            if "heldout" in rec and plateau():
                tr["stopped_on_plateau_at_step"] = step + 1
                log("PLATEAU", step=step + 1)
                stop = True

        time_for_ckpt = CKPT_MINUTES > 0 and (time.time() - last_ckpt_t) >= CKPT_MINUTES * 60
        step_for_ckpt = CKPT_EVERY and (step + 1) % CKPT_EVERY == 0
        if (GOT_SIGTERM or time_for_ckpt or step_for_ckpt) and step + 1 < steps and not stop:
            ts = time.time()
            save_ckpt(step + 1)
            last_ckpt_t = time.time()
            ev_s += last_ckpt_t - ts
            save()
            if GOT_SIGTERM:
                log("SIGTERM_EXIT", step=step + 1)
                sys.exit(143)
            if STOP_AFTER_STEP and step + 1 >= STOP_AFTER_STEP:
                log("STOP_AFTER_STEP", step=step + 1)
                sys.exit(0)
        if stop:
            break

    tr.update(final_step=step + 1, train_s=round(time.time() - t0),
              mean_tok_per_s=round(tok_done / max(time.time() - t0 - ev_s, 1e-9)),
              gpu_mem_peak=gpu_mem() if N_GPU else None, resumed_from=start, rewarm_from=rewarm)
    if FINAL_CKPT:
        save_ckpt(step + 1)
        with open(DONE_FLAG + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"key": TKEY, "step": step + 1}, fh)
        os.replace(DONE_FLAG + ".tmp", DONE_FLAG)
    save()

OPT.clear()
if N_GPU:
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- export
EXP_DIR = EXPORT_DIR or os.path.join(RUN_DIR, "export")
os.makedirs(EXP_DIR, exist_ok=True)
exp = TRAINED if EXPORT_VARS == "all" else [n for n in EXPORT_VARS.split() if n not in ZERO]
out["export"] = {}
for n in exp:
    f, k, H = VARS[n]
    path = os.path.join(EXP_DIR, f"dsv41_router_{n}.npz")
    if trained_now or not os.path.exists(path):
        arr = {f"{L}.{kk}": v.detach().float().cpu().numpy() for L in range(NL) for kk, v in ROUT[n][L].state_dict().items()}
        with open(path + ".tmp", "wb") as fh:
            np.savez(fh, __lag__=np.array(k), __feats__=np.array(f), __hidden__=np.array(H), __variant__=np.array(n), **arr)
        os.replace(path + ".tmp", path)
        chk = np.load(path)
        assert str(chk["__feats__"]) == f and int(chk["__lag__"]) == k and chk["0.lin.weight"].shape == (NE, n_blocks(f, k, 0) * D)
    out["export"][n] = {"path": path, "bytes": os.path.getsize(path)}
save()
log("EXPORTED", files={n: v["path"] for n, v in out["export"].items()})

# ---------------------------------------------------------------- held-out recall (all windows)
if "heldout_final" not in out:
    t0 = time.time()
    out["heldout_final"] = {"windows": N_HELD, "res": heldout_recall(N_HELD, EVAL_BATCH)}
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
    r = {"var": n, "feats": VARS[n][0], "lag": VARS[n][1], "hidden": VARS[n][2], "m": m, "W": W, "cap": cap,
         "tag": tag, "windows": GRID_WINDOWS, "domains": {}}
    for d, data in EVALS.items():
        ctx["rule"], ctx["var"], ctx["m"], ctx["W"], ctx["cap"] = "route", n, m, W, cap
        ctx["acc"] = torch.zeros((NL + 1, 5), dtype=torch.float64, device=MDEV[0])
        loss = nll(data[:GRID_WINDOWS])
        ctx["rule"] = "orig"
        a = ctx["acc"].cpu().numpy()
        nb = a[NL, 0]
        per = a[:NL] / nb
        reads = float(per[:, 2].mean())
        r["domains"][d] = {"loss": loss, "delta": loss - out["ref"]["loss"][d], "share_mass": float(per[:, 0].mean()),
                           "share_count": float(per[:, 1].mean()), "reads_per_layer": reads,
                           "mb_per_token": reads * NL * RECORD_BYTES / 1e6, "held_experts": float(per[:, 3].sum()),
                           "evicted_per_token": float(per[:, 4].sum()),
                           "share_mass_by_layer": [round(float(v), 4) for v in per[:, 0]]}
    r["s"] = round(time.time() - t0)
    out["closed_loop"].append(r)
    save()
    log("CELL", var=n, m=m, W=W, cap=cap, tag=tag, s=r["s"],
        **{d: {k: round(v, 4) for k, v in x.items() if k != "share_mass_by_layer"} for d, x in r["domains"].items()})


def mean_delta(n, cell):
    rs = [r for r in out["closed_loop"] if r["var"] == n and (r["m"], r["W"], r["cap"]) == cell]
    return float(np.mean([x["delta"] for x in rs[0]["domains"].values()])) if rs else float("inf")


base = parse_cell(BASE_CELL)
if BASE_VARS == "all":
    bvars = NAMES
elif BASE_VARS == "lag_max":
    bvars = [n for n in NAMES if VARS[n][1] == GRID_LAG]
elif BASE_VARS.strip() in ("", "none"):
    bvars = []
else:
    bvars = BASE_VARS.split()
for n in bvars:
    run_cell(n, base, "base")

if GRID_VARS == "auto":
    gv = sorted([n for n in bvars if VARS[n][1] == GRID_LAG], key=lambda n: mean_delta(n, base))[:GRID_N_AUTO]
elif GRID_VARS.strip() in ("", "none"):
    gv = []
else:
    gv = GRID_VARS.split()
out["grid_vars"] = gv
cells = [parse_cell(c) for c in GRIDX.split()] if GRIDX else \
    [(m, W, None) for m in GRID_M for W in GRID_W] + [(m, W, int(c)) for c in GRID_CAPS if c != "none" for m in GRID_M for W in GRID_W if int(c) >= m]
for n in gv:
    for cell in cells:
        run_cell(n, cell, "grid")

out["total_s_last_job"] = round(time.time() - t00)
save()
if DONE_FILE:
    os.makedirs(os.path.dirname(os.path.abspath(DONE_FILE)), exist_ok=True)
    with open(DONE_FILE + ".tmp", "w", encoding="utf-8") as fh:
        json.dump({"run": RUN, "results": RES, "exports": out["export"], "done_at": time.strftime("%Y-%m-%d %H:%M:%S")}, fh)
    os.replace(DONE_FILE + ".tmp", DONE_FILE)
print("DSV41_ROUTER_DONE " + RES, flush=True)
