"""Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, inkling2_loop) on Apple Silicon, in MLX, with the routed experts
read from the store (store/: one record per expert, the released NVFP4 / MXFP8 bytes). In this repository it is the
independent reference of tests/inkling2_loop/compare_mlx.py: --check-ids runs the released model over the store (the
released router's choice, a missing expert read on the spot) and saves its logits.

  python mlx_run.py --dir MODEL --check-ids ids.json --check-save mlx.npz           # logits of given ids, position by position
  python mlx_run.py --dir MODEL --bench --max-new 120 --core-slots 64 --outer-slots 8    # timing JSON (token-by-token prefill, argmax)
  python mlx_run.py --dir MODEL --prompt "The capital of France is" --no-chat --greedy    # one completion
  python mlx_run.py --dir MODEL --prompt "What is 2+2?" --reasoning-effort none --greedy  # one chat turn (the release's template)
  python mlx_run.py --dir MODEL                                                           # chat loop

Needs mlx and mlx-lm with the Inkling 2 model (mlx-lm pull request 2086), numpy, tokenizers and jinja2; the record helpers
are the converter's (python/convert/inkling2_loop/store.py).

What it runs:
- The model code is mlx-lm pull request 2086 (head 0c4c99192230f1943dd468d297f0b8a64ae7b7c2): its Model, layers, kernels
  and checkpoint.sanitize are imported UNCHANGED. Vendored here, with changes: (1) TextModel._run_loop (model.py:74-103)
  as `forward`: same wiring (prelude 0-5, three passes over 6-17 each restarting from the prelude output with the
  previous pass's bank as messages, tail 18-23), plus the visit index each layer application runs as (the MoE block
  needs it), the head on the last position only, and the embedding row read from disk; (2) DecoderLayer.__call__
  (layers.py:624-676) as `run_layer`: same operations in the same order, with the MoE block replaced by StoreMoE and
  stage hooks for --profile; (3) SparseMoeBlock / Experts (layers.py:462-535) as `store_moe` / `experts_apply`: the same
  router (TopKRouter, the released weights and bias), the same gather_qmm calls and softcapped SwiGLU and the same
  float32 weighted sum, but the expert matrices are rows of the layer's slab (index = slot, not expert id) with a
  per-slot float32 global scale.
- The store: per-layer expert slabs fed to mx.gather_qmm packed and zero-copy (records pread straight into the rows of an
  evaluated MLX buffer through a numpy view, fields as mx.as_strided views), reader threads with F_NOCACHE, an LRU over a
  fixed number of slots per layer, exact mode (the released router's choice; a missing expert is read on the spot),
  resident weights quantised at the first load and cached in the model folder (resident_q8.safetensors), embedding rows
  read from disk, the macOS page keeper and wiring, --bench / --profile.
- Not here: names from early routers, the draft head (mtp.safetensors), the vision tower, the embedding table in memory
  (rows are read per token).

Memory plan: the 12 looped layers (6-17, run 3 times per token) hold --core-slots experts each (128 = all, 6.88 GB,
loaded at start), the 12 outer layers --outer-slots each; --pin FILE adds (layer, expert) pairs loaded at start and
never evicted, in rows of their own on top of the slots. Eviction: least recently used outside the current layer
application's picks (--keep N additionally releases an expert not picked for N tokens; off by default, since with a
fixed slot count the window only loses hits).
"""
import argparse, json, os, re, struct, sys, threading, time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# ============================================================================================================ 0. flags
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
g = ap.add_argument_group("model and store")
g.add_argument("--dir", required=True, help="folder with config.json, resident.safetensors, store/ and the tokenizer")
g.add_argument("--core-slots", type=int, default=64, help="experts held per looped layer (6-17); 128 = all (6.88 GB), loaded at start")
g.add_argument("--outer-slots", type=int, default=8, help="experts held per outer layer (0-5, 18-23)")
g.add_argument("--pin", default=None, help="JSON list of [layer, expert] loaded at start and never evicted (rows on top of the slots)")
g.add_argument("--keep", type=int, default=0, help="release an expert not picked for this many tokens (0: off, pure LRU under the cap)")
g.add_argument("--mode", default="exact", choices=["exact"], help="exact: the released router's choice, a missing expert read on the spot")
g.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="activations and unquantised resident weights (float32: validation)")
g.add_argument("--resident-bits", type=int, default=8, choices=[0, 4, 8], help="attention projections and the output head as MLX affine g64 at this many bits (quantised at the first load, cached next to the model); 0: as released")
g = ap.add_argument_group("generation")
g.add_argument("--prompt", default=None)
g.add_argument("--prompt-file", default=None, help="read the prompt from this file (long-context runs)")
g.add_argument("--chat", action="store_true", default=None)
g.add_argument("--no-chat", action="store_false", dest="chat")
g.add_argument("--reasoning-effort", default=None, help="the template's reasoning_effort (none, minimal, low, medium, high, xhigh, or a number; default as released, 0.9)")
g.add_argument("--max-new", type=int, default=None)
g.add_argument("--greedy", action="store_true")
g.add_argument("--temp", type=float, default=None)
g.add_argument("--top-p", type=float, default=None)
g.add_argument("--seed", type=int, default=0)
g.add_argument("--chunk", type=int, default=None, help="prompts of at least this many tokens are prefilled in batches (default 32; 0 = token by token, the --bench default)")
g.add_argument("--prefill-step", type=int, default=256, help="batch size of a batched prefill")
g = ap.add_argument_group("machine")
g.add_argument("--threads", type=int, default=6, help="reader threads")
g.add_argument("--cache-mb", type=int, default=64, help="MLX buffer cache limit")
g.add_argument("--no-wire", action="store_true", help="do not ask MLX to wire its memory")
g.add_argument("--no-keep-hot", action="store_true", help="do not touch the model's pages from the CPU (PageKeeper)")
g.add_argument("--os-cache", action="store_true", help="allow the OS page cache on the store (default F_NOCACHE: every read hits the drive)")
g = ap.add_argument_group("research and diagnostics")
g.add_argument("--bench", action="store_true", help="timing JSON line: token-by-token prefill of the standard prompt, argmax, stop tokens ignored")
g.add_argument("--profile", action="store_true", help="per-stage ms per token, host (graph building) and GPU separately (syncs at stage boundaries)")
g.add_argument("--check-ids", default=None, help="validation: JSON {ids, batch, step}: prefill ids[:batch] in batches of step, the rest token by token; save logits")
g.add_argument("--check-save", default=None, help="with --check-ids: .npz of the logits (float32) at every position computed")
g.add_argument("--json-out", default=None, help="append the result JSON line to this file too")
g.add_argument("-v", "--verbose", action="store_true")
a = ap.parse_args()
HERE = os.path.abspath(a.dir)
if a.prompt_file:
    a.prompt = open(a.prompt_file).read()
DT = getattr(mx, a.dtype)
if a.chunk is None:
    a.chunk = 0 if a.bench else 32
t00 = time.time()


def log(msg):
    print(msg, flush=True)


# ===================================================================================== 1. the machine: memory and threads
mx.set_cache_limit(a.cache_mb << 20)
WIRED = 0
if not a.no_wire:  # GPU reads produce no CPU references, so the macOS pager would age the model out under pressure
    try:
        WIRED = int(mx.device_info().get("max_recommended_working_set_size", 0))
        if WIRED:
            mx.set_wired_limit(WIRED)
    except Exception:
        WIRED = 0


def set_qos_user_interactive():
    try:
        import ctypes

        ctypes.CDLL("/usr/lib/libSystem.B.dylib").pthread_set_qos_class_self_np(ctypes.c_int(0x21), ctypes.c_int(0))
    except Exception:
        pass


set_qos_user_interactive()
pool = ThreadPoolExecutor(a.threads, initializer=set_qos_user_interactive)

# ======================================================================================= 2. model skeleton and tokenizer
sys.path.insert(0, os.path.join(REPO, "python", "convert", "inkling2_loop"))
import store as S  # noqa: E402  (the converter's record helpers)
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import inkling2  # noqa: E402
from mlx_lm.models.inkling2.layers import _gather_sort, _scatter_unsort, _softcapped_swiglu, _conv_state, unweighted_rms_norm  # noqa: E402

cfg_full = json.load(open(os.path.join(HERE, "config.json")))
cfg = cfg_full["text_config"]
meta = json.load(open(os.path.join(HERE, "store", "meta.json")))
assert cfg_full.get("model_type") == "inkling2_loop", f"this runner serves inkling2_loop, not {cfg_full.get('model_type')}"
H, I, NL, NE, K = meta["hidden"], meta["intermediate"], meta["layers"], meta["experts"], meta["top_k"]
assert (H, I, NL, NE, K) == (cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"], cfg["n_routed_experts"], cfg["num_experts_per_tok"])
LOOP = cfg["loop_config"]
CS, CE, NPASS = LOOP["core_start"], LOOP["core_end"], LOOP["num_passes"]
CORE = range(CS, CE)
VISITS = [(L, 0) for L in range(CS)] + [(L, p) for p in range(NPASS) for L in CORE] + [(L, 0) for L in range(CE, NL)]  # the PR's layer_visits
NV = len(VISITS)
V_UNPAD = cfg["unpadded_vocab_size"]
SOFTCAP = cfg["final_logit_softcapping"]
GATE_CAP, UP_CAP = cfg["mlp_gate_softcap"], cfg["mlp_up_softcap"]

args_d = {k: v for k, v in cfg_full.items() if k != "vision_config"}
model = inkling2.Model(inkling2.ModelArgs.from_dict(args_d))  # text only; lazily initialised, replaced below
TM = model.model.language_model
LAYERS = TM.layers


class RouterOnly(nn.Module):
    """The released MoE block without its experts: the router (TopKRouter: sigmoid scores, top-k of scores + bias,
    renormalised x route_scale) under the released parameter names (mlp.gate.weight, mlp.gate.e_score_correction_bias)."""

    def __init__(self, gate):
        super().__init__()
        self.gate = gate


class NoEmbedding(nn.Module):
    """Stands in for embed_tokens: the rows are read from the resident file (embed_rows)."""


for layer in LAYERS:
    layer.mlp = RouterOnly(layer.mlp.gate)  # the 128 x 3 x 2304 x 1152 expert weights are never materialised
TM.embed_tokens = NoEmbedding()

# -- tokenizer and chat template (absent for the tiny test model)
TOK = None
if os.path.exists(os.path.join(HERE, "tokenizer.json")):
    from tokenizers import Tokenizer

    TOK = Tokenizer.from_file(os.path.join(HERE, "tokenizer.json"))


def render_chat(messages, **kw):
    """The release's chat_template.jinja (plain jinja2; its {% generation %} block, a transformers extension, renders its
    body). The template has no generation prompt: the model's turn starts with its own <|message_model|>."""
    import jinja2
    from jinja2.ext import Extension

    class Generation(Extension):
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(["name:endgeneration"], drop_needle=True)

    def raise_exception(msg):
        raise ValueError(msg)

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, sort_keys=False, separators=None, **_: json.dumps(x, sort_keys=sort_keys, separators=separators, ensure_ascii=False)
    tpl = env.from_string(open(os.path.join(HERE, "chat_template.jinja")).read())
    return tpl.render(messages=messages, **{k: v for k, v in kw.items() if v is not None})


def encode(text):
    return TOK.encode(text, add_special_tokens=False).ids


def decode(ids):
    return TOK.decode(ids, skip_special_tokens=False)


GEN = json.load(open(os.path.join(HERE, "generation_config.json"))) if os.path.exists(os.path.join(HERE, "generation_config.json")) else {}
STOP = {GEN.get("eos_token_id", cfg_full.get("eos_token_id"))} - {None}

# ============================================================================ 3. the store: records, slabs, slots, reads
FMTS, LFMT, RECB = meta["formats"], meta["layer_format"], meta["record_bytes"]
fds = []
for L in range(NL):
    fd = os.open(os.path.join(HERE, meta["layer_file"].format(L=L)), os.O_RDONLY)
    assert os.fstat(fd).st_size == NE * RECB[L], f"layer {L}: store file size"
    if not a.os_cache:
        S.nocache(fd)
    fds.append(fd)

PINS = [[] for _ in range(NL)]
if a.pin:
    for L, e in json.load(open(a.pin)):
        if e not in PINS[L]:
            PINS[L].append(int(e))
    PINS = [sorted(p) for p in PINS]
SLOTS_REQ = [a.core_slots if L in CORE else a.outer_slots for L in range(NL)]
LRU_N = [max(0, min(SLOTS_REQ[L], NE - len(PINS[L]))) for L in range(NL)]  # least-recently-used slots per layer
ROWS = [len(PINS[L]) + LRU_N[L] for L in range(NL)]
FULL = [ROWS[L] >= NE for L in range(NL)]  # every expert held: row e = expert e, no reads, no host round trip
for L in range(NL):
    if FULL[L]:
        PINS[L], LRU_N[L], ROWS[L] = [], 0, NE
    assert FULL[L] or LRU_N[L] >= K, f"layer {L}: {LRU_N[L]} free slots, fewer than the {K} experts one token needs"


class Fmt:
    def __init__(self, f):
        self.kind, self.bits, self.group, self.mode, self.gscale = f["kind"], f["bits"], f["group"], f["mode"], f["global_scale"]
        self.rec = f["record_bytes"]
        fl = f["fields"]
        self.off = {k: fl[k]["offset"] for k in fl}
        self.trailer = fl["trailer"]["offset"] if "trailer" in fl else None
        assert all(fl[k]["offset"] % 4 == 0 for k in ("gate_up.weight", "down.weight")) and self.rec % 16384 == 0


FMT = {k: Fmt(v) for k, v in FMTS.items()}
LF = [FMT[LFMT[L]] for L in range(NL)]
SLAB = [None] * NL  # [rows, rec/4] uint32, evaluated; the record bytes as on disk, row = slot
SLAB_NP = [None] * NL  # [rows, rec] uint8 zero-copy host views (reader threads write rows)
GS = [None] * NL  # nvfp4: (gate_up, down) float32 [rows] global scales, and their host views
TAB = [np.full(NE, -1, dtype=np.int64) for _ in range(NL)]  # expert -> row (-1: not in memory)
LRU = [OrderedDict() for _ in range(NL)]  # expert -> row, least recently used first (pinned experts are not in it)
FREE = [[] for _ in range(NL)]
LASTTOK = [dict() for _ in range(NL)]  # expert -> token of its last pick (--keep)
for L in range(NL):
    f = LF[L]
    SLAB[L] = mx.zeros((ROWS[L], f.rec // 4), dtype=mx.uint32)
    mx.eval(SLAB[L])
    SLAB_NP[L] = np.asarray(SLAB[L]).view(np.uint8)
    assert SLAB_NP[L].flags.writeable and not SLAB_NP[L].flags.owndata and SLAB_NP[L].strides == (f.rec, 1)
    if f.gscale:
        gs = (mx.zeros((ROWS[L],), dtype=mx.float32), mx.zeros((ROWS[L],), dtype=mx.float32))
        mx.eval(*gs)
        gsn = tuple(np.asarray(x) for x in gs)
        assert all(v.flags.writeable and not v.flags.owndata and v.strides == (4,) for v in gsn)
        GS[L] = (gs, gsn)
    FREE[L] = list(range(len(PINS[L]), ROWS[L]))[::-1]


def slab_fields(L):
    """Layer L's slab as gather_qmm operands: strided views of the record rows (no copy), plus the global scales."""
    f, base, n = LF[L], SLAB[L], ROWS[L]
    b8 = base.view(mx.uint8)
    r4 = f.rec // 4
    w13 = mx.as_strided(base, (n, 2 * I, H * f.bits // 32), (r4, H * f.bits // 32, 1), f.off["gate_up.weight"] // 4)
    s13 = mx.as_strided(b8, (n, 2 * I, H // f.group), (f.rec, H // f.group, 1), f.off["gate_up.scales"])
    w2 = mx.as_strided(base, (n, H, I * f.bits // 32), (r4, I * f.bits // 32, 1), f.off["down.weight"] // 4)
    s2 = mx.as_strided(b8, (n, H, I // f.group), (f.rec, I // f.group, 1), f.off["down.scales"])
    g13, g2 = GS[L][0] if GS[L] else (None, None)
    return w13, s13, g13, w2, s2, g2


st = {"t": -1, "bytes": 0, "reads": 0, "wait": 0.0, "sync_wait": 0.0, "picks": [0, 0], "hits": [0, 0], "head_wait": 0.0}
REG = lambda L: 0 if L in CORE else 1  # noqa: E731  stats index: 0 looped core, 1 outer


def read_record(L, e, row, startup=False):
    """Expert e of layer L straight into its slab row (one pread, no host copy), then its global scales."""
    f = LF[L]
    view = SLAB_NP[L][row]
    n = os.preadv(fds[L], [view], e * f.rec)
    assert n == f.rec, f"short read: {n} of {f.rec}"
    if f.gscale:
        tr = view[f.trailer : f.trailer + 16].view("<f4")
        gsn = GS[L][1]
        gsn[0][row] = S.global_scale_f32(tr[0], tr[2])
        gsn[1][row] = S.global_scale_f32(tr[1], tr[3])


def read_many(jobs, startup=False):
    """[(L, e, row)] read in parallel on the reader pool; returns when all are in."""
    t0 = time.perf_counter()
    for f in [pool.submit(read_record, L, e, row, startup) for L, e, row in jobs]:
        f.result()
    if not startup:
        st["bytes"] += sum(LF[L].rec for L, _, _ in jobs)
        st["reads"] += len(jobs)
        st["wait"] += time.perf_counter() - t0


def take_slot(L, protect):
    """A row for a new expert: a free one, else the least recently used held expert not in `protect`."""
    if FREE[L]:
        return FREE[L].pop()
    for e in LRU[L]:
        if e not in protect:
            row = LRU[L].pop(e)
            TAB[L][e] = -1
            LASTTOK[L].pop(e, None)
            return row
    raise RuntimeError(f"layer {L}: no evictable slot")


def make_resident(L, experts, protect):
    """Bring `experts` of layer L into memory (reads on the spot, in parallel); mark them most recently used."""
    jobs = []
    for e in experts:
        if TAB[L][e] < 0:
            row = take_slot(L, protect)
            TAB[L][e] = row
            LRU[L][e] = row
            jobs.append((L, e, row))
        elif e in LRU[L]:
            LRU[L].move_to_end(e)
        LASTTOK[L][e] = st["t"]
    if jobs:
        read_many(jobs)


def startup_loads():
    jobs = []
    for L in range(NL):
        if FULL[L]:
            jobs += [(L, e, e) for e in range(NE)]
            TAB[L][:] = np.arange(NE)
        else:
            for row, e in enumerate(PINS[L]):
                jobs.append((L, e, row))
                TAB[L][e] = row
    t0 = time.time()
    read_many(jobs, startup=True)
    return len(jobs), time.time() - t0


def keep_window():
    """--keep N: release experts not picked for N tokens."""
    t = st["t"]
    for L in range(NL):
        for e in [e for e in LRU[L] if LASTTOK[L].get(e, -1) < t - a.keep]:
            FREE[L].append(LRU[L].pop(e))
            TAB[L][e] = -1
            LASTTOK[L].pop(e, None)


# ============================================================================ 4. the layer, the MoE block, the loop
PROF = {}


class stage:
    """with stage("x", arrays...): host time; under --profile the arrays are evaluated at exit and the GPU time kept apart."""

    def __init__(self, k, *arrs):
        self.k, self.arrs = k, arrs

    def __enter__(self):
        self.t0, self.g = time.perf_counter(), 0.0
        return self

    def sync(self, *arrs):
        """Under --profile: evaluate now and count it as GPU time (before a host round trip that would hide it)."""
        if a.profile:
            t = time.perf_counter()
            mx.eval(*arrs)
            self.g += time.perf_counter() - t

    def __exit__(self, *_):
        t1 = time.perf_counter()
        p = PROF.setdefault(self.k, [0.0, 0.0])
        p[0] += t1 - self.t0 - self.g
        p[1] += self.g
        if a.profile and self.arrs:
            mx.eval(*self.arrs)
            p[1] += time.perf_counter() - t1


def experts_apply(F, x, idx, do_sort):
    """The PR's Experts.__call__ (layers.py:472-484) on slab rows: x [..., 1, 1, H] (or [P, 1, H] with sorted idx [P])."""
    w13, s13, g13, w2, s2, g2, f = F
    inv = None
    if do_sort == "pre":  # pairs already sorted by row
        srt = True
    else:
        srt = do_sort
        if do_sort:
            shape = idx.shape
            x, idx, inv = _gather_sort(x, idx)
    kw = dict(transpose=True, group_size=f.group, bits=f.bits, mode=f.mode, sorted_indices=srt)
    gate_up = mx.gather_qmm(x, w13, s13, None, rhs_indices=idx, global_scale=g13, **kw)
    y = _softcapped_swiglu(gate_up[..., 0::2], gate_up[..., 1::2], GATE_CAP, UP_CAP)
    y = mx.gather_qmm(y, w2, s2, None, rhs_indices=idx, global_scale=g2, **kw)
    if inv is not None:
        y = _scatter_unsort(y, inv, shape)
    return y.squeeze(-2)


def fields(L):
    return (*slab_fields(L), LF[L])


def store_moe(v, L, x):
    """SparseMoeBlock.__call__ (layers.py:523-535) with the experts from the slab. x: the MoE input [1, T, H]."""
    B, T, _ = x.shape
    with stage("router") as s_:
        inds, weights = LAYERS[L].mlp.gate(x)  # [1, T, K] uint32, float32
        s_.sync(inds, weights)
        if not FULL[L]:
            t0 = time.perf_counter()
            ih = np.array(inds).reshape(T, K)  # the host round trip of exact mode
            st["sync_wait"] += time.perf_counter() - t0
        s_.arrs = (inds, weights)
    if FULL[L]:
        if T == 1:
            st["picks"][REG(L)] += K
            st["hits"][REG(L)] += K
        with stage("experts") as s_:
            y = experts_apply(fields(L), mx.expand_dims(x, (-2, -3)), inds, inds.size >= 64)
            out = (y.astype(mx.float32) * weights[..., None]).sum(axis=-2).astype(x.dtype)
            s_.arrs = (out,)
        return out
    if T == 1:
        picks = ih[0].tolist()
        with stage("bookkeeping"):
            st["picks"][REG(L)] += K
            st["hits"][REG(L)] += int((TAB[L][ih[0]] >= 0).sum())
            prot = set(picks)
        with stage("reads"):
            make_resident(L, picks, prot)
        with stage("experts") as s_:
            rows = mx.array(TAB[L][ih].reshape(1, 1, K).astype(np.uint32))
            y = experts_apply(fields(L), mx.expand_dims(x, (-2, -3)), rows, False)
            out = (y.astype(mx.float32) * weights[..., None]).sum(axis=-2).astype(x.dtype)
            s_.arrs = (out,)
        return out
    # a batch: every needed expert in memory at once if the slots allow (then the PR's call exactly), else in pieces
    uniq = np.unique(ih).tolist()
    missing = [e for e in uniq if TAB[L][e] < 0]
    held_lru = sum(1 for e in uniq if e in LRU[L])
    if len(missing) <= LRU_N[L] - held_lru:
        make_resident(L, uniq, set(uniq))
        rows = mx.array(TAB[L][ih].reshape(1, T, K).astype(np.uint32))
        y = experts_apply(fields(L), mx.expand_dims(x, (-2, -3)), rows, rows.size >= 64)
    else:
        xf = x.reshape(T, H)
        flat = ih.reshape(-1)
        Y = mx.zeros((T * K, H), dtype=x.dtype)
        resident = [e for e in uniq if TAB[L][e] >= 0]
        groups = [resident] + [missing[i : i + LRU_N[L]] for i in range(0, len(missing), LRU_N[L])]
        for grp in groups:
            if not grp:
                continue
            make_resident(L, grp, set(grp))
            pos = np.flatnonzero(np.isin(flat, grp))
            rws = TAB[L][flat[pos]]
            o = np.argsort(rws, kind="stable")
            pos, rws = pos[o], rws[o]
            yp = experts_apply(fields(L), xf[mx.array(pos // K)][:, None, :], mx.array(rws.astype(np.uint32)), "pre")
            Y[mx.array(pos)] = yp.reshape(-1, H)
            mx.eval(Y)  # the next group may overwrite these rows
        y = Y.reshape(1, T, K, H)
    return (y.astype(mx.float32) * weights[..., None]).sum(axis=-2).astype(x.dtype)


def run_layer(v, L, hidden_states, block_states, cache, conv_mask, messages):
    """DecoderLayer.__call__ (layers.py:624-676), the MoE block from the store."""
    self = LAYERS[L]
    with stage("attention") as s_:
        dtype = hidden_states.dtype
        conv = cache[1] if cache is not None else None
        conv_states = list(conv.cache) if conv is not None else [None] * 4
        block_residual = hidden_states
        normed_residual = unweighted_rms_norm(block_residual.astype(mx.float32))
        attention_inputs = None
        if self.attention_input is not None:
            attention_inputs = self.attention_input(block_states, normed_residual)
        hidden_states = self._self_attention(hidden_states, attention_inputs, cache, conv_states, conv_mask, messages)
        hidden_states, conv_states[2] = self.post_attention_convolution(hidden_states, conv_states[2], conv_mask)
        residual = hidden_states = hidden_states.astype(mx.float32)
        if self.is_block_boundary:
            block = normed_residual[None]
            block_states = block if block_states is None else mx.concatenate([block_states, block])
        else:
            residual = hidden_states = block_residual.astype(mx.float32) + hidden_states
        normed_states = unweighted_rms_norm(hidden_states)
        hidden_states = self.mlp_input(block_states, normed_states)[..., 0, :]
        if messages is not None:
            hidden_states = self.mlp_message_gate(hidden_states, messages[..., 3, :])
        x = self.post_attention_layernorm(hidden_states).astype(dtype)
        s_.arrs = (x,)
    hidden_states = store_moe(v, L, x)
    with stage("post") as s_:
        hidden_states, conv_states[3] = self.post_mlp_convolution(hidden_states, conv_states[3], conv_mask)
        if conv is not None:
            n = self.post_mlp_convolution.kernel_size - 1
            for i, window in enumerate(conv_states):
                conv[i] = _conv_state(window, conv.lengths, n)
            conv.advance(block_residual.shape[1])
        hidden_states = residual + hidden_states.astype(mx.float32)
        out = hidden_states.astype(dtype)
        s_.arrs = (out,)
    return out, block_states


def forward(h, cache):
    """TextModel._run_loop + the head (model.py:74-103, 152-154, 234-241). h: input embeddings [1, T, H].
    Returns the float32 logits of the last position [V_unpad]."""
    conv_mask = cache[0][1].make_mask(h.shape[1]) if cache[0] is not None else None
    vi = iter(range(NV))

    def run(layer_ids, h, bs, bank=None):
        for i, L in enumerate(layer_ids):
            v = next(vi)
            with stage("messages") as s_:
                messages = None if bank is None else TM.message_input(bank, i)
                s_.arrs = () if messages is None else (messages,)
            h, bs = run_layer(v, L, h, bs, cache[v], conv_mask, messages)
        return h, bs

    prelude = run(range(CS), h, None)
    h, bs = prelude
    for p in range(NPASS):
        bank = None
        if p > 0:
            bank = (bs[prelude[1].shape[0] + 1 :], unweighted_rms_norm(h.astype(mx.float32)))
            h, bs = prelude
        h, bs = run(CORE, h, bs, bank)
    h, bs = run(range(CE, NL), h, bs)
    with stage("head") as s_:
        h, bs = h[:, -1:], bs[:, :, -1:]
        normed = unweighted_rms_norm(h.astype(mx.float32))
        h = TM.final_input(bs, normed)[..., 0, :]
        h = TM.norm(h).astype(DT)
        logits = model.lm_head(h).astype(mx.float32)
        logits = (mx.tanh(logits / SOFTCAP) * SOFTCAP)[0, -1, :V_UNPAD]
        s_.arrs = (logits,)
    return logits


# ============================================================================ 5. resident weights, embeddings, page keeper
RES = os.path.join(HERE, "resident.safetensors")
rhdr, _, rdata = S.read_header(RES)
EMB_KEY = "model.llm.embed.weight"
assert rhdr[EMB_KEY]["dtype"] == "BF16" and rhdr[EMB_KEY]["shape"] == [cfg["vocab_size"], H]
EMB_BASE, EMB_FD = rdata + rhdr[EMB_KEY]["data_offsets"][0], os.open(RES, os.O_RDONLY)


def embed_rows(ids):
    """embed_norm(embed_tokens(ids)) with the rows read from the resident file (4.6 KB per token)."""
    rows = np.concatenate([np.frombuffer(os.pread(EMB_FD, 2 * H, EMB_BASE + t * 2 * H), dtype=np.uint16) for t in ids])
    e = mx.array(rows).view(mx.bfloat16).reshape(1, len(ids), H)
    return TM.embed_norm(e.astype(DT))


QPATHS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.r_proj", "self_attn.o_proj", "self_attn.gate_proj")


def qpred(path, m):
    """Quantised: the six big attention projections of every layer and the output head. Kept as released: routers, message
    gates, depth-attention queries, norms, convolutions (and their dynamic weight_proj), the per-head sink projection."""
    return isinstance(m, nn.Linear) and (path == "lm_head" or (path.startswith("model.language_model.") and path.endswith(QPATHS)))


def load_resident():
    raw = mx.load(RES)  # lazy
    raw.pop(EMB_KEY)
    w = model.sanitize(raw)
    w = {k: v for k, v in w.items() if not k.endswith(".global_scale")}  # the experts' scales come from the records
    if DT == mx.float32:
        w = {k: (v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v) for k, v in w.items()}
    want = {k for k, _ in tree_flatten(model.parameters())}
    missing, extra = want - set(w), set(w) - want
    assert not missing and not extra, f"resident: missing {sorted(missing)[:4]}, unexpected {sorted(extra)[:4]}"
    model.load_weights(list(w.items()), strict=True)


model.eval()
if a.resident_bits:
    QPATH = os.path.join(HERE, f"resident_q{a.resident_bits}.safetensors")
    QSRC = f"{os.path.getsize(RES)}:{int(os.path.getmtime(RES))}:g64 b{a.resident_bits}:{','.join(QPATHS)},lm_head:{a.dtype}"
    qmeta = mx.load(QPATH, return_metadata=True)[1] if os.path.exists(QPATH) else {}
    if qmeta.get("source") == QSRC:
        nn.quantize(model, group_size=64, bits=a.resident_bits, class_predicate=qpred)  # structure only; values from the cache
        model.load_weights(QPATH, strict=True)
        RES_HOW = f"affine {a.resident_bits}-bit g64 (cached)"
    else:
        t_q = time.time()
        load_resident()
        nn.quantize(model, group_size=64, bits=a.resident_bits, class_predicate=qpred)
        for m_ in list(LAYERS) + [model.lm_head]:  # one layer's bf16 in flight at a time
            mx.eval(m_.parameters())
        mx.eval(model.parameters())
        tmp = QPATH[: -len(".safetensors")] + ".tmp.safetensors"
        mx.save_safetensors(tmp, dict(tree_flatten(model.parameters())), metadata={"source": QSRC})
        os.replace(tmp, QPATH)
        RES_HOW = f"affine {a.resident_bits}-bit g64 (quantised now in {time.time() - t_q:.0f}s, cached)"
        mx.clear_cache()
else:
    load_resident()
    RES_HOW = f"as released ({a.dtype})"
mx.eval(model.parameters())
RES_GB = sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9
n_start, t_start = startup_loads()
EXP_GB = sum(ROWS[L] * LF[L].rec for L in range(NL)) / 1e9


class PageKeeper:
    """Touches one byte per 16 KB page of the weights (background thread) and the slabs (model thread, a slice per token)
    from the CPU, so the macOS pager does not age out memory that only the GPU reads."""

    SLICES, SLAB_SLICES = 16, 32

    def __init__(self):
        self.static = [v for _, v in tree_flatten(model.parameters()) if isinstance(v, mx.array) and v.nbytes >= 1 << 20]
        self.i = self.j = 0
        self.on = not a.no_keep_hot
        if self.on:
            threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _touch(arrs):
        for v in arrs:
            try:
                np.asarray(v).view(np.uint8).reshape(-1)[::16384].sum()
            except Exception:
                pass

    def _loop(self):
        while True:
            time.sleep(1.0)
            self._touch(self.static[self.i :: self.SLICES])
            self.i = (self.i + 1) % self.SLICES

    def touch_slabs(self):
        if self.on:
            self._touch(SLAB[self.j :: self.SLAB_SLICES])
            self.j = (self.j + 1) % self.SLAB_SLICES


KEEPER = PageKeeper()
KV_GLOBAL = sum(1 for L, _ in VISITS if L not in cfg["local_layer_ids"])
LOADED = (f"loaded in {time.time() - t00:.1f}s | resident {RES_HOW}, {RES_GB:.2f} GB | experts held: core {a.core_slots}/layer, outer {a.outer_slots}/layer, "
          f"pinned {sum(len(p) for p in PINS)}, {EXP_GB:.2f} GB ({n_start} loaded at start in {t_start:.1f}s) | {NV} layer applications per token, "
          f"{KV_GLOBAL} global KV caches | in memory {mx.get_active_memory() / 1e9:.2f} GB, wired limit {WIRED / 1e9:.1f} GB")
log(LOADED)


# ======================================================================================= 6. steps, prefill, generation
def make_cache():
    return model.make_cache()


def step(tok, cache):
    """One token: embedding row, 48 layer applications, the head. Returns the logits (evaluated)."""
    st["t"] += 1
    if a.keep:
        keep_window()
    with stage("embed") as s_:
        h = embed_rows([tok])
        s_.arrs = (h,)
    logits = forward(h, cache)
    t0 = time.perf_counter()
    mx.eval(logits)
    st["head_wait"] += time.perf_counter() - t0
    KEEPER.touch_slabs()
    return logits


def prefill(ids, cache):
    """A prompt: in batches of --prefill-step when it has at least --chunk tokens, else token by token."""
    logits = None
    if a.chunk and len(ids) >= a.chunk:
        for i in range(0, len(ids), a.prefill_step):
            seg = ids[i : i + a.prefill_step]
            logits = forward(embed_rows(seg), cache)
            mx.eval(logits)
            st["t"] += len(seg)
            mx.clear_cache()
        return logits
    for t in ids:
        logits = step(t, cache)
    return logits


def sample(logits):
    if a.greedy or a.bench or (a.temp is None and not GEN.get("do_sample", False)):
        return int(mx.argmax(logits).item())
    temp = a.temp if a.temp is not None else GEN.get("temperature", 1.0)
    if temp <= 0:
        return int(mx.argmax(logits).item())
    lg = logits / temp
    top_p = a.top_p if a.top_p is not None else GEN.get("top_p", 1.0)
    if top_p < 1.0:
        order = mx.argsort(-lg)
        probs = mx.softmax(lg[order])
        keep = mx.cumsum(probs) - probs < top_p
        lg = mx.put_along_axis(mx.full(lg.shape, -mx.inf), order, mx.where(keep, lg[order], -mx.inf), axis=0)
    return int(mx.random.categorical(lg).item())


def reset_stats():
    st.update(bytes=0, reads=0, wait=0.0, sync_wait=0.0, picks=[0, 0], hits=[0, 0], head_wait=0.0)
    PROF.clear()


def generate(cache, logits, max_new, on_text=None, stop=True):
    new, times = [], []
    t0 = time.perf_counter()
    for _ in range(max_new):
        t = sample(logits)
        if stop and t in STOP:
            break
        new.append(t)
        if on_text:
            on_text(new)
        logits = step(t, cache)
        times.append(time.perf_counter())
    return new, logits, time.perf_counter() - t0, [t0] + times


def emit(obj):
    line = json.dumps(obj)
    log(line)
    if a.json_out:
        with open(a.json_out, "a") as f:
            f.write(line + "\n")


def run_summary(n, dt, times):
    n = max(1, n)
    half = n // 2
    tail = (times[-1] - times[half]) / max(1, n - half) if n > 1 else dt
    pk, ht = st["picks"], st["hits"]
    out = {"tokens": n, "tok_per_s": round(n / dt, 3), "tok_per_s_second_half": round(1 / tail, 3), "ms_per_token": round(1000 * dt / n, 1),
           "mb_read_per_token": round(st["bytes"] / n / 1e6, 1), "sync_reads_per_token": round(st["reads"] / n, 2),
           "picks_in_memory": round((ht[0] + ht[1]) / max(1, pk[0] + pk[1]), 4), "picks_in_memory_core": round(ht[0] / max(1, pk[0]), 4), "picks_in_memory_outer": round(ht[1] / max(1, pk[1]), 4),
           "ms_waiting_reads": round(1000 * st["wait"] / n, 1), "ms_waiting_router_sync": round(1000 * st["sync_wait"] / n, 1), "ms_waiting_head": round(1000 * st["head_wait"] / n, 1),
           "peak_gb": round(mx.get_peak_memory() / 1e9, 2), "active_gb": round(mx.get_active_memory() / 1e9, 2)}
    if PROF:
        out["ms_per_token_by_stage"] = {k: round(1000 * (v[0] + v[1]) / n, 2) for k, v in PROF.items()}
        if a.profile:
            out["profile_host_ms"] = {k: round(1000 * v[0] / n, 2) for k, v in PROF.items()}
            out["profile_gpu_ms"] = {k: round(1000 * v[1] / n, 2) for k, v in PROF.items()}
    return out


PLAN = {"core_slots": a.core_slots, "outer_slots": a.outer_slots, "pinned": sum(len(p) for p in PINS), "expert_gb": round(EXP_GB, 2), "resident_bits": a.resident_bits,
        "resident_gb": round(RES_GB, 2), "dtype": a.dtype, "threads": a.threads, "keep": a.keep, "profile": a.profile}

# ============================================================================================================ 7. front-ends
if a.check_ids:  # validation (tests/inkling2_loop/compare_mlx.py)
    spec = json.load(open(a.check_ids))
    ids, nb, stp = spec["ids"], spec.get("batch", 0), spec.get("step", 0)
    cache = make_cache()
    saved = {}
    if nb:
        for i in range(0, nb, stp):
            seg = ids[i : min(i + stp, nb)]
            lg = forward(embed_rows(seg), cache)
            mx.eval(lg)
            st["t"] += len(seg)
            saved[i + len(seg) - 1] = np.array(lg)
    for p in range(nb, len(ids)):
        lg = step(ids[p], cache)
        saved[p] = np.array(lg)
    pos = sorted(saved)
    np.savez(a.check_save, positions=np.array(pos), logits=np.stack([saved[p] for p in pos]))
    emit({"check": os.path.basename(a.check_ids), "positions": len(pos), "reads": st["reads"], "evictable_slots": sum(LRU_N), **PLAN})
    raise SystemExit(0)

if a.chat is None or a.bench:
    a.chat = not a.bench and TOK is not None
a.max_new = a.max_new or (120 if a.bench else 512 if a.chat else 64)

if a.bench or not a.chat:  # one prompt: --bench timing JSON, or a plain completion
    prompt = a.prompt if a.prompt is not None else "The history of the city of Pittsburgh begins with"
    ids = encode(prompt)
    cache = make_cache()
    t_pre = time.time()
    if a.bench:
        a.chunk = 0
    logits = prefill(ids, cache)
    t_pre = time.time() - t_pre
    reset_stats()
    if not a.bench:
        print(prompt if len(prompt) < 2000 else f"[{len(ids)}-token prompt, prefilled in {t_pre:.0f}s; KV {sum(c[0].keys.nbytes + c[0].values.nbytes for c in cache if c[0].keys is not None) / 1e9:.2f} GB] ...{prompt[-200:]}", end="", flush=True)
    shown = [""]

    def show(new):
        txt = decode(new)
        if not txt.endswith("�"):
            print(txt[len(shown[0]) :], end="", flush=True)
            shown[0] = txt

    new, logits, dt, times = generate(cache, logits, a.max_new, on_text=None if a.bench else show, stop=not a.bench)
    if not a.bench:
        print()
    emit({"engine": "inkling-mlx", "mode": a.mode, "bench": a.bench, "prompt_tokens": len(ids), "prefill_s": round(t_pre, 2), **run_summary(len(new), dt, times), **PLAN,
          "text": decode(new)[:200]})
    raise SystemExit(0)

# -- the chat loop (the release's template; a turn ends at <|content_model_end_sampling|>; each turn is prefilled anew)
msgs = []
turns = [a.prompt] if a.prompt is not None else None
while True:
    if turns is not None:
        if not turns:
            break
        user = turns.pop(0)
        print(f"user> {user}", flush=True)
    else:
        try:
            user = input("\nuser> ").strip()
        except EOFError:
            break
        if user in ("", "/quit", "/exit"):
            break
    msgs.append({"role": "user", "content": user})
    ids = encode(render_chat(msgs, reasoning_effort=a.reasoning_effort))
    cache = make_cache()
    t_pre = time.time()
    logits = prefill(ids, cache)
    t_pre = time.time() - t_pre
    reset_stats()
    print("assistant> ", end="", flush=True)
    shown = [""]

    def show(new):
        txt = decode(new)
        if not txt.endswith("\ufffd"):
            print(txt[len(shown[0]) :], end="", flush=True)
            shown[0] = txt

    new, logits, dt, times = generate(cache, logits, a.max_new, on_text=show)
    txt = decode(new)
    m = re.findall(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", txt, flags=re.S)
    r = re.findall(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", txt, flags=re.S)
    msgs.append({"role": "assistant", "content": "".join(m), **({"reasoning_content": "".join(r)} if r else {})})
    print()
    emit({"engine": "inkling-mlx", "chat_turn": len(msgs) // 2, "prompt_tokens": len(ids), "prefill_s": round(t_pre, 2), **run_summary(len(new), dt, times), **PLAN, "text": txt[:300]})
    del cache
    mx.clear_cache()
