"""Early routers for Qwen/Qwen3.8-Flash-Next (qwen4_exp, transformers' Qwen4ExpForCausalLM on the TEXT config), and,
with QUANT=1, the loss of the model as the store ships it (4-bit experts, 8-bit n-gram rows, 8-bit in-memory weights).

The published router set (routers_k4.npz of the weight repository, router id mlp_k4) comes from one run of this script:
LAGS=4 ARCHS=mlp HIDDEN=1024 DATA=mixchat TRAIN_WINDOWS=20000 BATCH=8 (20.5M tokens), on one 48 GB GPU with OFFLOAD=1 and
INDEXER_BYPASS=1 (see train/README.md). The trained routers are written as <CKPT_DIR>/<OUT stem>_<variant>.pt ({"arch",
"lag", "hidden", "repo", "cfg", "state"}); train/export_routers.py flash-npz turns mlp_k4.pt into routers_k4.npz.
results/flash_next/router_eval.json is this run's results file and results/flash_next/quantization_loss.json the
QUANT=1 run's.

How the model is used:
  - The model is Qwen4ExpForCausalLM loaded with the TEXT config only (the visual tower and the MTP head in the release
    checkpoint are skipped by the class; the checkpoint's model.language_model.* keys and the 128 n-gram shards are
    mapped by transformers' qwen4_exp_text conversion). The 51B n-gram table (ple.ple_embedding.ngram_embedding,
    102 GB bf16) stays in host memory: it is left out of the explicit device map (transformers' _no_placement_params
    path) and looked up on the CPU; every other weight goes to the GPUs, layer by layer, GPU 0 lightest (it also holds
    the routers and their Adam state).
  - The residual stream is 4 hyper-connection streams (10240 wide). The expert block's input is `mixed` (2560), the
    first output of layers[L].mlp_hyper_connection (GatedResidual), passed straight into layers[L].mlp
    (Qwen4ExpTextSparseMoeBlock). We replace that block's forward, as before, so its input IS the mixed tensor; the
    released choice is softmax(mixed @ mlp.gate.weight.T) top-10, renormalised (Qwen4ExpTextTopKRouter); experts run
    through the block's fused Qwen4ExpTextExperts (grouped_mm), the shared expert is gated by a sigmoid. The block
    returns one tensor (no router logits tuple).
  - Router features: token embedding (embed_tokens output, 2560), the previous token's mixed at L, this token's mixed
    at L-k (k = 4). Target: the released top-10.
  - A probe runs right after the load on 32 tokens (shapes, hook-point identity checks, exact match of the replaced
    block against the released forward, a known-sentence check, recall of an untrained router, memory per GPU).
    PROBE_ONLY=1 stops there.
  - The weights are downloaded to HF_CACHE (default: the scratch folder) unless --model-dir names a local copy. Trained
    routers and checkpoints go to CKPT_DIR (default: the folder of OUT); with HF_REPO set and no CKPT_DIR they are pushed
    to that Hugging Face repository under HF_DIR instead (created private if missing; a failed push is kept under
    FALLBACK_DIR).
  - Without a GPU everything runs on the CPU (for the repository's tiny test model); DATA_SYNTH=1 uses random token
    windows instead of the datasets.

The method:
Which router, and how long to keep what was read?

The prefetch mode commits to the experts before they are needed: a router names m experts per layer, they are read
while earlier computation runs, and the released router (resident) picks its top-8 among the experts in memory. There
is no on-the-spot read, so a wrong guess changes the output instead of stalling. Two levers, both about lead time and
traffic rather than about the router's shape:

  LAG k   Where the router for layer L reads from. k = 0 is a previous-step router: the token's embedding and
          this layer's state at the previous position, known before layer 0 (lead: the whole forward pass). k > 0 adds
          the CURRENT token's state k layers earlier (the input of layer L-k's expert block), which is what the released
          router reads, k layers sooner: lead time is k layers of compute. Layers L < k keep the k = 0 inputs.
  KEEP W  An expert that was fetched stays in memory while it is named again within the next W tokens. W = 0 is the
          plain serving (nothing kept). W > 0 lets the released router choose among everything still in memory and
          makes a re-named expert free, so fewer than 8 new reads per layer can be enough.

All routers (every LAG x ARCH) are trained in ONE pass by imitation of the released router, model frozen; they do not
interact. Evaluation is closed-loop and reports the loss gap, the share of released routing mass in memory, the new
reads per token and the experts held. A restarted run loads the routers of its configuration if they are already
written (and resumes from the last checkpoint with CKPT_EVERY > 0).
"""
import atexit, itertools, json, os, shutil, signal, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _cli  # noqa: E402

_cli.parse(__doc__, __file__, [
    ("--repo", "REPO", None, "Hugging Face repository of the release, or a local folder (default Qwen/Qwen3.8-Flash-Next)"),
    ("--model-dir", "LOCAL_SRC", None, "a local copy of the release (config, tokenizer, safetensors) instead of downloading REPO"),
    ("--out", "OUT", None, "the results file (default runs/flash_router3.json; QUANT=1: runs/flash_g4.json; G4P=1: runs/flash_g4_perpos.json)"),
    ("--ckpt-dir", "CKPT_DIR", None, "where trained routers and checkpoints are written and read (default: the folder of OUT)"),
    ("--work-dir", "LOCAL", None, "scratch space for downloads and dataset streams (default: a new folder in the temp dir, deleted at exit)"),
    ("--hf-cache", "HF_CACHE", None, "where the release is downloaded (default WORK_DIR/hf)"),
    ("--hub-repo", "HF_REPO", None, "optional: a Hugging Face repository to push routers and checkpoints to (only without CKPT_DIR)"),
    ("--store-dir", "G4_STORE_DIR", None, "QUANT=1: a local copy of the store (store/, ngram/ with their meta.json) for the store check"),
    ("--evalwin", "G4P_EVALWIN", None, "G4P=1: optional evaluation-window file to compare the windows with"),
])

REPO = os.environ.get("REPO", "Qwen/Qwen3.8-Flash-Next")
SMOKE = bool(int(os.environ.get("SMOKE", "0")))
# QUANT=1 (gate G4): the loss of the model as shipped in the store, in cumulative stages bf16 -> int4_experts ->
# int8_ngram -> int8_resident -> routed (see run_g4 at the end). Evaluation only: never trains, never writes to the hub.
# With QUANT unset nothing below changes.
QUANT = bool(int(os.environ.get("QUANT", "0")))
if QUANT:
    os.environ["REF_GEN"], os.environ["REF_PUSH"] = "0", "0"  # no exact-mode reference, no ref_released.json push
# G4P=1 (with QUANT=1): G4 resolved by position, on the fully quantized model (g4p() inside run_g4). The three weight stages
# are applied without evaluating their losses (bf16 is not evaluated either); the int8_resident reference is evaluated with
# per-token losses; then every GRID cell is a routed config ("m,W,cNN" as in G4, or "m,W,cNN,pP": the prefix-exact rule,
# see the cap walk in make_fwd), each domain saved when it finishes. Output default runs/flash_g4_perpos.json.
# With G4P unset nothing below changes.
G4P = QUANT and bool(int(os.environ.get("G4P", "0")))
DATA = os.environ.get("DATA", "mix")  # mix: wikitext-103 + FineWeb-Edu; mixchat: a third each with UltraChat in the chat template
LAGS = [int(k) for k in os.environ.get("LAGS", "0 2" if SMOKE else "0 1 2 4 8").split()]
ARCHS = os.environ.get("ARCHS", "mlp linear").split()
HIDDEN = int(os.environ.get("HIDDEN", "1024"))
SEQ, BATCH = 1024, int(os.environ.get("BATCH", "8"))
NEED_GB = int(os.environ.get("NEED_GB", "24"))  # free scratch disk needed for the weights and datasets
CKPT_EVERY = int(os.environ.get("CKPT_EVERY", "0"))  # steps between checkpoints (0: none)
CKPT_DIR = os.environ.get("CKPT_DIR")  # where checkpoints and final routers go when the repository cannot take them (a folder with room)
TRAIN_WINDOWS = int(os.environ.get("TRAIN_WINDOWS", "64" if SMOKE else "10000"))
EVAL_WINDOWS = 8 if SMOKE else 10**9
LR = float(os.environ.get("LR", "1e-3"))
# (m, W) cells evaluated for every mlp router; linear routers get the first cell only
# cells "m,W" keep an expert while it is NAMED within W tokens; "m,Wn,Wu" keep it while named within Wn or USED within Wu
GRID = [tuple(int(v.lstrip("c")) if not v.startswith(("c", "p")) else v for v in c.split(",")) for c in os.environ.get("GRID", "8,0 4,3" if SMOKE else "8,0 12,0 8,3 6,3 4,3 6,7 4,7").split()]
# a cell "m,W,cNN" holds at most NN experts per layer: when the window would hold more, the least recently named ones
# outside the current token's set are dropped (a fixed number of slots per layer, as the engine); evaluated sequentially
# a cell "m,W,cNN,pP" (G4P=1 only): positions t < P use the released routing, the rule applies from P on (see make_fwd)
for _c in GRID:
    _hasp = any(isinstance(v, str) and v.startswith("p") for v in _c)
    if _hasp and not G4P:
        raise SystemExit(f"prefix cells (m,W,cNN,pP) are evaluated with QUANT=1 G4P=1 only: {_c}")
    if G4P and not (len(_c) in (3, 4) and isinstance(_c[2], str) and _c[2].startswith("c") and (len(_c) == 3 or (isinstance(_c[3], str) and _c[3].startswith("p") and _c[3][1:].isdigit()))):
        raise SystemExit(f"G4P cells are m,W,cNN or m,W,cNN,pP (P >= 0): {_c}")


def cell_key(c):
    return ":".join(str(v) for v in c)  # "10:3:c24:p400", the GRIDX spelling


EVAL_WINDOWS = int(os.environ.get("EVAL_WINDOWS", str(EVAL_WINDOWS)))
OUT = os.environ.get("OUT", os.path.join("runs", ("flash_g4_perpos.json" if G4P else "flash_g4.json") if QUANT else "flash_router3" + ("_smoke" if SMOKE else "") + ".json"))
if not OUT.endswith(".json"):  # OUT may name a folder: the result file goes inside it
    OUT = os.path.join(OUT, os.path.basename(OUT.rstrip("/")) + ".json")
STEM = OUT[: -len(".json")]
if QUANT and os.path.basename(OUT) in ("flash_router3_off.json", "flash_router3.json"):
    raise SystemExit("QUANT=1 never writes the router results file; set OUT (default runs/flash_g4.json)")
if G4P and os.path.basename(OUT) in ("flash_g4.json", "flash_router3_off.json", "flash_router3.json"):
    raise SystemExit("G4P=1 never writes the G4 or router results files; set OUT (default runs/flash_g4_perpos.json)")
# G4P: DUMP="chat:0,wiki:3" -> the per-token losses (and the walk's per-position statistics) of these windows are saved;
# window i of a domain is EVALS[domain][i], the same as sets.<domain>[i] of flash_bench_evalwin.json (checked in the job)
DUMP = [(s.split(":")[0].strip(), int(s.split(":")[1])) for s in os.environ.get("DUMP", "").split(",") if s.strip()] if G4P else []
G4P_SPLIT, G4P_BUCKET = 400, 64  # loss over positions >= 400; buckets of 64 positions


def g4p_all_done():
    """G4P: True if OUT (same configuration, same DUMP list) already holds the int8_resident reference and every GRID cell.
    Checked before anything is loaded, so a restart after the last save exits at once."""
    if not os.path.exists(OUT):
        return False
    try:
        old = json.load(open(OUT))
    except Exception:  # noqa: BLE001  unreadable: not done
        return False
    cfg0 = {"repo": REPO, "data": DATA, "lags": LAGS, "archs": ARCHS, "hidden": HIDDEN, "lr": LR, "train_tokens": TRAIN_WINDOWS * SEQ, "smoke": SMOKE}  # = cfg below
    gp = old.get("g4p", {})
    return (all(old.get(k) == v for k, v in cfg0.items()) and gp.get("dump_spec") == [f"{d}:{i}" for d, i in DUMP] and bool(gp.get("ref", {}).get("done"))
            and all(gp.get("configs", {}).get(cell_key(c), {}).get("done") for c in GRID))


if G4P:
    if g4p_all_done():
        print("G4P_ALREADY_DONE " + json.dumps({"out": OUT, "configs": [cell_key(c) for c in GRID], "restart": os.environ.get("RESTART_COUNT", "0")}), flush=True)
        sys.exit(0)
    if int(os.environ.get("G4_CHECK_DONE_ONLY", "0")):  # the job script asks before staging the snapshot
        print("G4P_NOT_DONE " + json.dumps({"out": OUT, "exists": os.path.exists(OUT)}), flush=True)
        sys.exit(10)
HF_REPO = os.environ.get("HF_REPO", "")  # optional: push routers and checkpoints there (only without CKPT_DIR)
if not CKPT_DIR and not HF_REPO:
    CKPT_DIR = os.path.dirname(os.path.abspath(OUT))  # the default: routers and checkpoints next to the results file
FALLBACK_DIR = os.environ.get("FALLBACK_DIR", os.path.join(os.path.dirname(os.path.abspath(OUT)), "push_fallback"))  # a failed push lands here
PROBE_ONLY = bool(int(os.environ.get("PROBE_ONLY", "0")))
HF_DIR = os.environ.get("HF_DIR", "routers3/" + os.path.basename(STEM))
# the trained routers' file names in CKPT_DIR: <ROUTER_NAME>_<variant>.pt (default: the stem of OUT). A QUANT=1 run sets it
# to the router run's stem (ROUTER_NAME=flash_router3) to read that run's routers.
ROUTER_NAME = os.environ.get("ROUTER_NAME", os.path.basename(STEM))
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # cpu: small models only (the tiny test model)
# OFFLOAD=1: the layers that do not fit on the GPU(s) stay in host RAM and are copied to GPU 0 for each forward (accelerate's
# CPU offload; see device_map_for and pin_offloaded), so the trainer runs on one or two GPUs instead of a full node. The
# per-token compute is small (~6B active), so the cost is one host->GPU pass over the offloaded weights per forward, paid
# once per BATCH windows. OFFLOAD_GPU_LAYERS caps the resident layers (the smoke uses it to force offload on a tiny model).
# With OFFLOAD unset nothing below changes.
OFFLOAD = bool(int(os.environ.get("OFFLOAD", "0")))
# OFFLOAD_PREFETCH=1 (default under OFFLOAD): our own hook on each offloaded decoder layer instead of accelerate's; the
# layer's weights arrive as one copy of its pinned region into a GPU staging slot, issued on a side stream while the
# previous layer computes (two slots, see Prefetcher). 0: accelerate's per-tensor synchronous copies (the old path).
OFFLOAD_PREFETCH = OFFLOAD and bool(int(os.environ.get("OFFLOAD_PREFETCH", "1")))
# BENCH_FORWARDS=N: after PROBE_OK, time N eval and N training-style forwards in each offload mode, print BENCH, exit 0
BENCH_FORWARDS = int(os.environ.get("BENCH_FORWARDS", "0"))
t00 = time.time()


def pick_local(need_gb=24):
    """a new scratch folder with need_gb free in TMPDIR or the system temp folder (--work-dir names one instead)"""
    import tempfile

    for c in (os.environ.get("TMPDIR"), tempfile.gettempdir()):
        if not c or not os.path.isdir(c):
            continue
        try:
            if shutil.disk_usage(c).free / 2**30 >= need_gb:
                return tempfile.mkdtemp(prefix="flash_router_", dir=c)
        except Exception as e:  # noqa: BLE001
            print(f"scratch candidate {c}: {e!r}", flush=True)
    raise SystemExit(f"no temp folder with {need_gb} GB free: pass --work-dir")


LOCAL = os.environ.get("LOCAL") or pick_local(NEED_GB)
os.makedirs(LOCAL, exist_ok=True)
if not os.environ.get("LOCAL"):
    atexit.register(lambda: shutil.rmtree(LOCAL, ignore_errors=True))
signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))

from datasets import load_dataset  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM  # noqa: E402

if QUANT:  # hard guard: nothing in this process may write to the Hugging Face hub (reads and range reads still work)
    import huggingface_hub as _hfh
    from huggingface_hub import HfApi as _HfApi

    def _no_hub_writes(*a, **k):
        raise RuntimeError("QUANT=1: hub writes are disabled")

    for _m in ("upload_file", "upload_folder", "upload_large_folder", "create_commit", "create_repo", "delete_file", "delete_folder", "delete_repo", "create_branch"):
        if hasattr(_HfApi, _m):
            setattr(_HfApi, _m, _no_hub_writes)
        if hasattr(_hfh, _m):  # the module-level helpers are bound to an HfApi made at import time
            setattr(_hfh, _m, _no_hub_writes)

HF_CACHE = os.environ.get("HF_CACHE") or os.path.join(LOCAL, "hf")
if os.path.isdir(os.environ.get("LOCAL_SRC", "")):
    SRC = os.environ["LOCAL_SRC"]  # a local copy of the release
elif os.path.isdir(REPO):
    SRC = REPO
else:
    from huggingface_hub import snapshot_download

    t_dl = time.time()
    # a 336 GiB first download onto a network file system with many workers can lose a symlink/rename race;
    # snapshot_download resumes from the blobs already on disk, so retrying is cheap -- retry up to DL_RETRIES times
    for _try in range(int(os.environ.get("DL_RETRIES", "6"))):
        try:
            SRC = snapshot_download(REPO, cache_dir=HF_CACHE, max_workers=int(os.environ.get("DL_WORKERS", "8")))
            break
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"download_retry": _try + 1, "error": repr(e)[:300], "elapsed_s": round(time.time() - t_dl)}), flush=True)
            time.sleep(30)
    else:
        raise SystemExit("snapshot_download kept failing")
    print(json.dumps({"download_s": round(time.time() - t_dl), "src": SRC}), flush=True)
tok = AutoTokenizer.from_pretrained(SRC)
TCFG = AutoConfig.from_pretrained(SRC)
TCFG = getattr(TCFG, "text_config", TCFG)  # the release config is the multimodal one; the text config is the language model
N_GPU = torch.cuda.device_count()
NGRAM = "ple.ple_embedding.ngram_embedding.weight"  # the 102 GB table: host memory, out of the device map


def device_map_for(n_gpu):
    """Every weight except the n-gram table on a GPU, layers in order, GPU 0 lightest; None on a CPU-only host."""
    if n_gpu == 0:
        return None
    with torch.device("meta"):
        mm = Qwen4ExpForCausalLM(TCFG)
    nbytes = lambda mod: sum(t.numel() * (2 if t.is_floating_point() else t.element_size()) for n, t in itertools.chain(mod.named_parameters(), mod.named_buffers()) if not n.endswith("ngram_embedding.weight"))  # noqa: E731
    cap = [torch.cuda.get_device_properties(i).total_memory - (2 << 30) for i in range(n_gpu)]
    cap[0] -= int(float(os.environ.get("GPU0_RESERVE_GB", "16")) * 2**30) + nbytes(mm.model.embed_tokens)  # routers + Adam
    cap[-1] -= int(float(os.environ.get("LAST_RESERVE_GB", "8")) * 2**30) + nbytes(mm.lm_head) + nbytes(mm.model.hyper_connection_mixer)  # logits
    sizes = [nbytes(layer) for layer in mm.model.layers]
    if OFFLOAD:
        # GPU 0 is the execution device of every offloaded layer: room for one staged layer (its weights are dropped after
        # its forward and the allocator reuses the block), and for the PLE layer, which always stays resident (its 102 GB
        # table is out of the map and looked up on the CPU; we never let accelerate's offload hook see that layer).
        cap[0] -= int(1.25 * max(sizes)) + (1 << 30) + sum(s for s, layer in zip(sizes, mm.model.layers) if layer.ple is not None)
        if OFFLOAD_PREFETCH or BENCH_FORWARDS:
            cap[0] -= max(sizes)  # the second staging slot: the next layer's weights arrive while this one runs
        max_res, n_res = int(os.environ.get("OFFLOAD_GPU_LAYERS", "1000000")), 0
    share = [sum(sizes) * c / sum(cap) for c in cap]
    dm, g, used = {"model.embed_tokens": 0, "model.rotary_emb": 0}, 0, 0
    for L, layer in enumerate(mm.model.layers):
        if OFFLOAD and layer.ple is not None:
            dev = 0  # reserved above
        else:
            while g < n_gpu - 1 and (used + sizes[L] > cap[g] or used + sizes[L] / 2 > share[g]):
                g, used = g + 1, 0
            if OFFLOAD and (n_res >= max_res or used + sizes[L] > cap[g]):
                dm[f"model.layers.{L}"] = "cpu"  # host RAM; streamed to GPU 0 per forward
                continue
            assert used + sizes[L] <= cap[g], f"the model does not fit on {n_gpu} GPUs (layer {L}); OFFLOAD=1 streams the rest from host RAM"
            used += sizes[L]
            dev = g
            if OFFLOAD:
                n_res += 1
        if layer.ple is None:
            dm[f"model.layers.{L}"] = dev
        else:  # name every tensor of this layer except the table, as transformers' own no-placement path does
            for n, _ in itertools.chain(layer.named_parameters(), layer.named_buffers()):
                if n != NGRAM:
                    dm[f"model.layers.{L}.{n}"] = dev
    dm["model.hyper_connection_mixer"] = n_gpu - 1
    dm["lm_head"] = n_gpu - 1
    del mm
    return dm


t_ld = time.time()
DMAP = device_map_for(N_GPU)
if OFFLOAD:
    import functools

    import accelerate
    import transformers.integrations.accelerate as hf_acc

    # accelerate's offload hooks fetch weights per leaf module by default, which breaks any forward that reads a child's
    # weight without calling the child (our replaced MoE forward reads mlp.gate.weight directly). Treat the decoder layer
    # as one unit instead (preload_module_classes): all of a layer's weights go to the GPU at the start of its forward and
    # are dropped at the end, so every hook inside the layer, ours included, sees GPU tensors, and it is one copy per layer.
    hf_acc.dispatch_model = functools.partial(accelerate.dispatch_model, preload_module_classes=["Qwen4ExpTextDecoderLayer"])
model, info = Qwen4ExpForCausalLM.from_pretrained(SRC, config=TCFG, dtype=torch.bfloat16, device_map=DMAP, experts_implementation=os.environ.get("EXPERTS_IMPL", "grouped_mm" if N_GPU else "eager"), output_loading_info=True)
model.eval()
bad = {k: list(v)[:8] for k, v in info.items() if v and k != "unexpected_keys"}
assert not bad, f"load problems: {bad}"  # every weight of the language model must come from the checkpoint
print(json.dumps({"load_model_s": round(time.time() - t_ld), "unexpected_keys": len(info.get("unexpected_keys", []))}), flush=True)
EC = {"on": False, "skipped": 0}  # OFFLOAD: whether accelerate's per-tensor empty_cache still runs (only the bench turns it on)
if OFFLOAD:
    import accelerate.hooks
    import accelerate.utils.modeling as acc_modeling

    # set_module_tensor_to_device (called by the offload hook for every tensor it moves) ends with clear_device_cache(),
    # i.e. torch.cuda.empty_cache(): ~20 synchronising flushes per layer, each handing the just-freed 4 GB blocks back
    # to the driver so the next layer cudaMallocs them again. It looks the name up in its module's globals at call time,
    # so replacing that global is enough (patched after the load, so the load itself is unchanged).
    _clear_device_cache = acc_modeling.clear_device_cache

    def _no_clear_device_cache(*a, **k):
        if EC["on"]:
            return _clear_device_cache(*a, **k)
        EC["skipped"] += 1

    acc_modeling.clear_device_cache = _no_clear_device_cache
    assert accelerate.hooks.set_module_tensor_to_device.__globals__["clear_device_cache"] is _no_clear_device_cache
for p in model.parameters():
    p.requires_grad_(False)
# transformers keeps bf16 weights that stay on the CPU as views of the safetensors mmap. For the n-gram table (102 GB,
# gathered row by row) and the offloaded layers that means page faults against the file on every forward -- ~30 MB/s
# from a network file system (a 32-token probe did not finish). Copy them into anonymous host memory once.
t_mat = time.time()
_mat_gb = 0.0
for layer in model.model.layers:
    if layer.ple is not None:
        w = layer.ple.ple_embedding.ngram_embedding.weight
        if w.device.type == "cpu":
            w.data = w.data.clone()
            _mat_gb += w.numel() * w.element_size() / 2**30
if _mat_gb:
    print(json.dumps({"materialized_cpu_gb": round(_mat_gb, 1), "s": round(time.time() - t_mat)}), flush=True)


def host_rss_gb():
    if not os.path.exists("/proc/self/status"):  # not Linux: not reported
        return None
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return round(int(line.split()[1]) / 2**20, 1)


def pin_offloaded():
    """OFFLOAD: copy each offloaded layer's host weights into one page-aligned buffer per layer and register it with CUDA
    (page-locked), so the per-forward host->GPU copies are DMA at full PCIe rate instead of going through a pageable bounce
    buffer. accelerate has no pinning option for CPU offload; its hooks look the weights up by name in one shared
    OffloadedWeightsLoader.state_dict on every forward, so replacing the entries is enough. One buffer per layer (not
    per tensor, not torch's pin_memory) because cudaHostRegister fails on pages already registered by a neighbour and
    the pinned caching allocator rounds each block up to a power of two. Falls back to pageable (but still copied out
    of the safetensors mmap) if registering fails."""
    from accelerate.utils import PrefixedDataset

    loaders = {}
    for m in model.modules():
        h = getattr(m, "_hf_hook", None)
        for hk in getattr(h, "hooks", [h]):
            wm = getattr(hk, "weights_map", None)
            if getattr(hk, "offload", False) and isinstance(wm, PrefixedDataset):
                loaders[id(wm.dataset)] = wm.dataset
    info = {"loaders": len(loaders), "pinned_gb": 0.0, "pageable_gb": 0.0, "pin_s": 0.0, "rss_before_gb": host_rss_gb(), "errors": []}
    if not int(os.environ.get("OFFLOAD_PIN", "1")) or not N_GPU:
        return info
    t0, rt, keep, first = time.time(), torch.cuda.cudart(), [], None
    for loader in loaders.values():
        sd = loader.state_dict
        groups = {}
        for k in sd:
            groups.setdefault(".".join(k.split(".")[:3]), []).append(k)  # model.layers.L
        rss0, stop = host_rss_gb(), False
        for grp, keys in groups.items():
            nb = [sd[k].numel() * sd[k].element_size() for k in keys]
            if stop:
                info["pageable_gb"] += sum(nb) / 2**30
                continue
            offs, tot = [], 0
            for n in nb:
                offs.append(tot)
                tot += -(-n // 4096) * 4096
            buf = torch.empty(tot + 4096, dtype=torch.uint8)
            base = (-buf.data_ptr()) % 4096
            for k, o, n in zip(keys, offs, nb):
                v = buf[base + o : base + o + n].view(sd[k].dtype).view(sd[k].shape)
                v.copy_(sd[k])
                sd[k] = v  # the original is freed here (accelerate's hook holds only the name)
                first = v if first is None else first
            err = rt.cudaHostRegister(buf.data_ptr() + base, tot, 0)
            if int(err) != 0:
                info["errors"].append(rt.cudaGetErrorString(err))
                info["pageable_gb"] += sum(nb) / 2**30
            else:
                info["pinned_gb"] += sum(nb) / 2**30
                LAYOUT[grp] = (buf[base : base + tot], {k: (o, n) for k, o, n in zip(keys, offs, nb)})  # what the prefetch copies
            keep.append(buf)
            # no RSS guard: the originals are safetensors mmap views, so copying them faults the file pages in and the
            # freed mapping lingers as page cache (RSS counts it); every layer must be copied out of the mmap regardless
    info.update(pin_s=round(time.time() - t0, 1), rss_after_gb=host_rss_gb(), pinned_gb=round(info["pinned_gb"], 2), pageable_gb=round(info["pageable_gb"], 2),
                first_is_pinned=None if first is None else bool(first.is_pinned()))
    if first is not None:
        # is_pinned() asks about the STORAGE's first byte (buf.data_ptr()), which lies up to a page before the registered
        # range (it starts at the first aligned page); ask the runtime about both addresses. 1 = page-locked host memory
        info["first_ptr_type"] = {"storage_start": cuda_ptr_type(first.untyped_storage().data_ptr()), "registered_start": cuda_ptr_type(first.data_ptr())}
    PINNED.extend(keep)
    return info


def cuda_ptr_type(ptr):
    """cudaPointerGetAttributes(ptr).type: 0 unregistered host, 1 page-locked host, 2 device, 3 managed; None if the
    runtime library cannot be reached (torch does not expose the call; libcudart is already loaded by torch)."""
    try:
        import ctypes
        import glob

        try:
            lib = ctypes.CDLL("libcudart.so.12")
        except OSError:
            import nvidia.cuda_runtime

            lib = ctypes.CDLL(glob.glob(os.path.join(list(nvidia.cuda_runtime.__path__)[0], "lib", "libcudart.so*"))[0])
        attr = (ctypes.c_int * 16)()  # struct cudaPointerAttributes {int type; int device; void *devicePointer, *hostPointer;}
        if lib.cudaPointerGetAttributes(attr, ctypes.c_void_p(ptr)) != 0:
            lib.cudaGetLastError()
            return None
        return int(attr[0])
    except Exception:  # noqa: BLE001
        return None


PINNED = []  # the registered buffers live as long as the process
LAYOUT = {}  # "model.layers.L" -> (the layer's registered region as uint8, {state_dict key: (offset, nbytes)}); pinned layers only
PF = None  # the Prefetcher when our hooks are installed
if OFFLOAD:
    offl = [L for L in range(len(model.model.layers)) if DMAP and DMAP.get(f"model.layers.{L}") == "cpu"]
    OFFLOAD_INFO = {"offloaded_layers": offl, "resident_layers": [L for L in range(len(model.model.layers)) if L not in offl], **pin_offloaded()}
    from accelerate.hooks import AlignDevicesHook, ModelHook
    from accelerate.utils import PrefixedDataset, find_device, send_to_device

    class Prefetcher:
        """Two GPU staging slots and a copy stream. A layer's upload is issued at the start of the previous offloaded layer's
        forward (into the slot that layer is not using), after the compute stream's queued work: that is the slot's
        previous user, the layer before, so at most two layers of weights are resident. The compute stream waits on the
        upload's event before the layer runs. The pinned sources are the PINNED buffers, alive for the whole process.
        The slots are freed after the forward's last offloaded layer (the logits need the room) and come back from the
        caching allocator at the next forward (no empty_cache, so no cudaMalloc)."""

        def __init__(self, dev, max_bytes):
            self.dev, self.max_bytes, self.copy = dev, max_bytes, torch.cuda.Stream(dev)
            self.slots, self.busy, self.pending = [None, None], {}, {}  # busy: slot -> layer (pending or bound); pending: layer -> (slot, event)
            self.on, self.stats = OFFLOAD_PREFETCH, None  # stats: the bench's H2D accounting

        def issue(self, h):
            s = next(i for i in (0, 1) if i not in self.busy)
            if self.slots[s] is None:
                self.slots[s] = torch.empty(self.max_bytes, dtype=torch.uint8, device=self.dev)
            self.copy.wait_stream(torch.cuda.current_stream(self.dev))  # the slot's previous layer has finished reading it
            timed = self.stats is not None
            with torch.cuda.stream(self.copy):
                t0 = torch.cuda.Event(enable_timing=True) if timed else None
                if timed:
                    t0.record()
                self.slots[s][: h.nbytes].copy_(h.region, non_blocking=True)  # one DMA from the registered pages
                ev = torch.cuda.Event(enable_timing=timed)
                ev.record()
            if timed:
                self.stats["events"].append((t0, ev))
                self.stats["bytes"] += h.nbytes
            self.busy[s], self.pending[h.L] = h.L, (s, ev)

        def acquire(self, h):
            cur = torch.cuda.current_stream(self.dev)
            for s, L in list(self.busy.items()):  # a prefetch that did not come next, or a layer left bound by an aborted forward
                if L != h.L:
                    if L in self.pending:
                        cur.wait_event(self.pending.pop(L)[1])
                    del self.busy[s]
            if h.L not in self.pending:
                self.issue(h)  # the forward's first offloaded layer: nothing to overlap with
            s, ev = self.pending.pop(h.L)
            cur.wait_event(ev)
            if self.stats is not None and "waits" in self.stats:  # the bench's layer breakdown: the compute stream's stall on the upload
                w = torch.cuda.Event(enable_timing=True)
                w.record(cur)
                self.stats["waits"][h.L] = w
            slot = self.slots[s]
            for mod, attr, o, n, dt, shape, _ in h.params:
                mod._parameters[attr] = nn.Parameter(slot[o : o + n].view(dt).view(shape), requires_grad=False)
            if h.next is not None and h.next.L not in self.pending:
                self.issue(h.next)

        def release(self, h):
            for mod, attr, *_, meta in h.params:
                mod._parameters[attr] = meta
            for s, L in list(self.busy.items()):
                if L == h.L:
                    del self.busy[s]
            if not self.busy:
                self.slots = [None, None]

    class PrefetchHook(ModelHook):
        """Stands in for accelerate's offload hook on one decoder layer. PF.on: the weights come from the Prefetcher and
        every tensor of the layer is on the GPU for its whole forward (as with preload_module_classes; the replaced MoE
        forward reads mlp.gate.weight directly); inputs and outputs move as accelerate's hook moves them. PF.on False:
        accelerate's hook itself (the bench switches modes in one process)."""

        def __init__(self, L, orig, region, params):
            self.L, self.orig, self.region, self.nbytes, self.params, self.next = L, orig, region, region.numel(), params, None
            self.tensor_bytes = sum(n for _, _, _, n, _, _, _ in params)

        def pre_forward(self, module, *args, **kwargs):
            o = self.orig
            if not PF.on:
                if PF.stats is None:
                    return o.pre_forward(module, *args, **kwargs)
                torch.cuda.synchronize()
                t0 = time.time()
                r = o.pre_forward(module, *args, **kwargs)  # synchronous per-tensor copies
                torch.cuda.synchronize()
                PF.stats["sync_s"] += time.time() - t0
                PF.stats["bytes"] += self.tensor_bytes
                return r
            PF.acquire(self)
            if o.io_same_device:
                o.input_device = find_device([args, kwargs])
            return send_to_device(args, o.execution_device), send_to_device(kwargs, o.execution_device, skip_keys=o.skip_keys)

        def post_forward(self, module, output):
            o = self.orig
            if not PF.on:
                return o.post_forward(module, output)
            PF.release(self)
            if o.io_same_device and o.input_device is not None:
                output = send_to_device(output, o.input_device, skip_keys=o.skip_keys)
            return output

    def install_prefetch():
        """Our hook on every offloaded decoder layer whose weights are all in one registered region with the dtypes and
        shapes of the module's (meta) parameters; any other layer keeps accelerate's hook."""
        mine, skipped = [], []
        for L in offl:
            layer, hk = model.model.layers[L], getattr(model.model.layers[L], "_hf_hook", None)
            if not (isinstance(hk, AlignDevicesHook) and hk.offload and isinstance(hk.weights_map, PrefixedDataset) and hk.weights_map.prefix.rstrip(".") in LAYOUT):
                skipped.append(L)
                continue
            pre = hk.weights_map.prefix
            region, items = LAYOUT[pre.rstrip(".")]
            params = []
            for name, p in layer.named_parameters():  # what accelerate's hook moves: parameters only (offload_buffers is False)
                src = hk.weights_map.dataset.state_dict.get(pre + name)
                if src is None or pre + name not in items or src.dtype != p.dtype or src.shape != p.shape or hk.offload_buffers:
                    params = None
                    break
                mod_name, _, attr = name.rpartition(".")
                params.append((layer.get_submodule(mod_name), attr, *items[pre + name], src.dtype, src.shape, p))
            if not params:
                skipped.append(L)
                continue
            mine.append(PrefetchHook(L, hk, region, params))
        for a, b in zip(mine, mine[1:]):
            a.next = b
        if not mine:
            return None, skipped
        dev = mine[0].orig.execution_device
        pf = Prefetcher(torch.device("cuda", dev) if isinstance(dev, int) else torch.device(dev), max(h.nbytes for h in mine))
        for h in mine:
            model.model.layers[h.L]._hf_hook = h  # accelerate's wrapped forward looks the hook up on every call
        return pf, skipped

    if LAYOUT and (OFFLOAD_PREFETCH or BENCH_FORWARDS):
        PF, _skipped = install_prefetch()
        OFFLOAD_INFO.update(prefetch_layers=0 if PF is None else len(offl) - len(_skipped), prefetch_skipped_layers=_skipped, slot_gb=None if PF is None else round(PF.max_bytes / 2**30, 2))
    OFFLOAD_INFO.update(prefetch=bool(PF is not None and PF.on), empty_cache_patched=True)
    print("OFFLOAD " + json.dumps(OFFLOAD_INFO), flush=True)
IN_DEV = model.model.embed_tokens.weight.device  # where input ids go (the first GPU under the device map)
blocks = [layer.mlp for layer in model.model.layers]
NL, D = len(blocks), TCFG.hidden_size
NE, K = blocks[0].gate.weight.shape[0], blocks[0].gate.top_k
NORM = bool(blocks[0].gate.norm_topk_prob)
MB = (blocks[0].experts.gate_up_proj[0].numel() + blocks[0].experts.down_proj[0].numel()) / 1e6  # one expert, in M params (MB at int8)
cfg = {"repo": REPO, "data": DATA, "lags": LAGS, "archs": ARCHS, "hidden": HIDDEN, "lr": LR, "train_tokens": TRAIN_WINDOWS * SEQ, "smoke": SMOKE}
print(json.dumps({"moe_layers": NL, "experts": NE, "k": K, "norm_topk_prob": NORM}), flush=True)
out = {**cfg, "gpu": torch.cuda.get_device_name(0) if N_GPU else "cpu", "n_gpu": N_GPU, "node": os.uname().nodename, "curve": [], "results": []}
if os.path.exists(OUT):  # a restarted run: keep the evaluations already done
    old = json.load(open(OUT))
    if all(old.get(k) == v for k, v in cfg.items()):
        out["curve"], out["results"] = old.get("curve", []), old.get("results", [])
        if "ref" in old:
            out["ref"] = old["ref"]  # the released model's losses: 15 minutes on a 30B release, not recomputed after a restart
        if QUANT:
            out["stages"] = old.get("stages", {})  # G4 stages already finished (run_g4 skips them)
        if G4P and "g4p" in old:
            out["g4p"] = old["g4p"]  # G4P: the reference and the configs (per domain) already finished
print(json.dumps({"load_s": round(time.time() - t00), **cfg, "resumed_results": len(out["results"])}), flush=True)


def windows(lines, n_max, skip=0):
    text, n_chars = [], 0
    for line in lines:
        text.append(line)
        n_chars += len(line)
        if n_chars > (n_max + skip) * SEQ * 6:
            break
    ids = tok("".join(text), return_tensors="pt", add_special_tokens=False).input_ids[0]
    n = min(n_max + skip, len(ids) // SEQ)
    return ids[: n * SEQ].reshape(n, SEQ)[skip:]


N_HELD = int(os.environ.get("N_HELD", "8" if SMOKE else "128"))
PARTS = 3 if DATA == "mixchat" else 2
DATA_SYNTH = bool(int(os.environ.get("DATA_SYNTH", "0")))  # random token windows instead of the datasets (tiny test models)
from huggingface_hub import get_token  # noqa: E402

HF_TOKEN = get_token()  # passed explicitly to every dataset load (HF 429 rate limits)
print(json.dumps({"hf_token_found": HF_TOKEN is not None}), flush=True)


def hf_retry(what, fn, tries=int(os.environ.get("HF_TRIES", "10"))):
    """fn() again after a failure (HF 429 rate limits, timeouts), 60-120 s apart, up to `tries`
    times. The streaming datasets are read inside fn, so a failure mid-stream restarts that dataset from its start (the
    windows are the same: windows() is deterministic in the stream order)."""
    import random

    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            wait = random.uniform(float(os.environ.get("HF_RETRY_MIN_S", "60")), float(os.environ.get("HF_RETRY_MAX_S", "120")))
            print(json.dumps({"hf_retry": what, "try": i + 1, "of": tries, "error": repr(e)[:300], "sleep_s": round(wait)}), flush=True)
            time.sleep(wait)


if DATA_SYNTH:
    _g = torch.Generator().manual_seed(0)
    _hi = min(5000, TCFG.vocab_size)
    EVALS = {k: torch.randint(0, _hi, (min(N_HELD, EVAL_WINDOWS), SEQ), generator=_g) for k in ("wiki", "web", "chat")[:PARTS]}
    TRAIN = [torch.randint(0, _hi, (TRAIN_WINDOWS, SEQ), generator=_g)]
else:
    ds = hf_retry("wikitext", lambda: load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", cache_dir=os.path.join(LOCAL, "ds"), token=HF_TOKEN))
    EVALS = {"wiki": windows(ds["test"]["text"], EVAL_WINDOWS)}
    TRAIN = [windows(ds["train"]["text"], TRAIN_WINDOWS // PARTS)]
    web = hf_retry("fineweb-edu", lambda: windows((d["text"] + "\n\n" for d in load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True, token=HF_TOKEN)), N_HELD + TRAIN_WINDOWS // PARTS))
    EVALS["web"] = web[:N_HELD]
    TRAIN.append(web[N_HELD:])
    if DATA == "mixchat":
        chat = hf_retry("ultrachat_200k", lambda: windows((tok.apply_chat_template(d["messages"], tokenize=False) for d in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, token=HF_TOKEN)), N_HELD + TRAIN_WINDOWS - 2 * (TRAIN_WINDOWS // PARTS)))
        EVALS["chat"] = chat[:N_HELD]
        TRAIN.append(chat[N_HELD:])
TRAIN = torch.cat(TRAIN)
TRAIN = TRAIN[torch.randperm(len(TRAIN), generator=torch.Generator().manual_seed(0))]
print(json.dumps({"eval_tokens": {k: int(v.numel()) for k, v in EVALS.items()}, "train_tokens": int(TRAIN.numel())}), flush=True)


class LagRouter(nn.Module):
    """Logits over one layer's experts from inputs known ahead of that layer."""

    def __init__(self, arch, lagged):
        super().__init__()
        n_in = (3 if lagged else 2) * D
        self.emb_norm = nn.RMSNorm(D)
        self.lin = nn.Linear(n_in, NE, bias=True)
        nn.init.normal_(self.lin.weight, std=n_in**-0.5)
        nn.init.zeros_(self.lin.bias)
        self.mlp = None
        if arch == "mlp":
            self.mlp = nn.Sequential(nn.Linear(n_in, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, NE))
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)

    def forward(self, emb, h_prev, h_lag):
        x = [self.emb_norm(emb.float()), h_prev.float()] + ([] if h_lag is None else [h_lag.float()])
        x = torch.cat(x, dim=-1)
        return self.lin(x) if self.mlp is None else self.lin(x) + self.mlp(x)


VARS = [(arch, k) for arch in ARCHS for k in LAGS]
if os.environ.get("SEED"):  # the smoke compares runs with and without OFFLOAD from the same router initialisation
    torch.manual_seed(int(os.environ["SEED"]))
NAME = {v: f"{v[0]}_k{v[1]}" for v in VARS}
ROUT = nn.ModuleDict({NAME[v]: nn.ModuleList([LagRouter(v[0], v[1] > 0 and L >= v[1]) for L in range(NL)]) for v in VARS}).to(IN_DEV)
out["router_params"] = {n: sum(p.numel() for p in m.parameters()) for n, m in ROUT.items()}
ctx = {"rule": "orig", "emb": None, "hs": [], "loss": None, "agree": None, "var": None, "m": K, "W": 0, "acc": None, "Wu": None, "cap": None,
       "pfx": None, "pos": None, "trace": None}  # G4P only: the prefix P of a pP cell, per-position sums, the smoke's walk trace


def on_embed(mod, i, o):
    ctx["emb"], ctx["hs"] = o, []


model.model.embed_tokens.register_forward_hook(on_embed)


def logits_of(v, L, hidden_states):
    B, T, d = hidden_states.shape
    hp = torch.cat([torch.zeros_like(hidden_states[:, :1]), hidden_states[:, :-1]], dim=1).reshape(-1, d)  # this layer at t-1
    lag = ctx["hs"][L - v[1]].reshape(-1, d) if v[1] > 0 and L >= v[1] else None  # the current token, k layers earlier
    r = ROUT[NAME[v]][L]
    rd = next(r.parameters()).device  # with device_map the layers live on several GPUs; the routers on the first
    return r(ctx["emb"].reshape(-1, d).to(rd), hp.to(rd), None if lag is None else lag.to(rd)).to(hidden_states.device)


def make_fwd(L, blk):
    def fwd(hidden_states):
        B, T, d = hidden_states.shape
        ctx["hs"].append(hidden_states)
        x = hidden_states.reshape(-1, d)
        router_logits = F.linear(x, blk.gate.weight)  # Qwen4ExpTextTopKRouter: softmax over these, top-k, renormalised
        probs = F.softmax(router_logits, dim=1, dtype=torch.float)
        w, sel = torch.topk(probs, K, dim=-1)
        if ctx["rule"] == "train":
            hit = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, sel, True)
            # The routers of different layers and variants share nothing, and their inputs carry no graph: back-propagate
            # each one here and let its graph go, instead of holding 16 layers x every variant until the end of the pass.
            with torch.enable_grad():
                for v in VARS:
                    z = logits_of(v, L, hidden_states.detach())
                    loss = F.kl_div(F.log_softmax(z, dim=-1), probs.detach(), reduction="batchmean") / NL
                    loss.backward()
                    ctx["loss"] += float(loss)
                    ctx["agree"][NAME[v]].append(float(hit.gather(1, z.topk(K, dim=-1).indices).float().mean()))
        elif ctx["rule"] == "probe":
            hit = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, sel, True)
            p = ctx["probe"]
            p["mixed"].append(tuple(hidden_states.shape))
            p["sel"].append(sel.detach().cpu())
            p["dev"].append(str(hidden_states.device))
            for v in VARS:
                z = logits_of(v, L, hidden_states)
                p["recall"].setdefault(NAME[v], []).append(float(hit.gather(1, z.topk(K, dim=-1).indices).float().mean()))
                if L in (0, v[1], NL - 1):
                    lag = ctx["hs"][L - v[1]] if v[1] > 0 and L >= v[1] else None
                    p["features"][f"{NAME[v]}_L{L}"] = {"emb": tuple(ctx["emb"].shape), "prev_mixed_at_L": tuple(hidden_states.shape), "mixed_at_L-k": None if lag is None else tuple(lag.shape), "router_in": 3 * D if lag is not None else 2 * D}
        elif ctx["rule"] == "route" and ctx.get("cap") is not None:
            m, W, cap = ctx["m"], ctx["W"], ctx["cap"]
            z = logits_of(ctx["var"], L, hidden_states)
            pred = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, z.topk(m, dim=-1).indices, True).view(B, T, NE)
            far = -(10**6)
            last_named = torch.full((B, NE), far, device=x.device)
            # The walk has no host sync: every row drops its `over` least recently named experts outside this token's set
            # with one batched top-m (after the previous token at most cap are held and at most m are named now, so
            # over <= m, and the candidates number held - m >= over because cap >= m). The per-row loop it replaces
            # synced the GPU several times per token: 1-2 h per config.
            assert cap >= m, "cap below the per-token name count"
            # PREFIX-EXACT (G4P cell pP, ctx["pfx"] = P; None: the plain rule, the code below then runs exactly as before).
            # Positions t < P: every expert is available, so the gate takes the released top-K (the unrouted forward), and
            # for the bookkeeping the set NAMED at t is the released top-K at t instead of the router's m (named experts
            # are kept while named again within W tokens and capped as usual: the least recently named outside the set
            # named at t are dropped, ties to the lowest id). So at P the held set is what the released routing used at
            # P-W..P-1, at most cap per layer; from P on the router names m experts and the plain rule applies unchanged.
            # Reads and held at t < P count this bookkeeping set (released top-K not held from the last W tokens).
            P = ctx.get("pfx")
            pos = ctx.get("pos")  # G4P: per-position sums over layers (coverage, reads, held), read by nll_tok
            mk = m if P is None else max(m, K)  # experts named per token: m from the router, K in the prefix
            if P is not None:
                assert cap >= K, "prefix rule: cap below top-k"
                rel = torch.zeros_like(pred).scatter_(2, sel.view(B, T, K), True)  # the released top-K at every position
            avail_all = torch.zeros_like(pred)
            reads, held, evicted = (torch.zeros((), device=x.device) for _ in range(3))
            rank = torch.arange(mk, device=x.device)[None, :]
            tie = torch.arange(NE, device=x.device)[None, :]  # the per-row loop left ties among equally old experts to topk;
            # with this explicit tie-break the two walks are bit-identical (flash_tmp/walk_test_tie.py, 4 random traces)
            if pos is not None:
                rd_bt, hd_bt = torch.zeros((B, T), device=x.device), torch.zeros((B, T), device=x.device)
            for t in range(T):
                nm = pred[:, t] if P is None or t >= P else rel[:, t]
                before = (t - last_named) <= W
                if pos is None:
                    reads += (nm & ~before).float().sum(-1).mean()
                else:
                    r_ = (nm & ~before).float().sum(-1)
                    rd_bt[:, t] = r_
                    reads += r_.mean()
                last_named = torch.where(nm, torch.full_like(last_named, t), last_named)
                av = (t - last_named) <= W
                over = (av.sum(-1) - cap).clamp_min(0)
                cand = torch.where(av & ~nm, last_named, torch.full_like(last_named, 10**6))
                idx = (cand * NE + tie).topk(mk, largest=False).indices  # least recently named first; ties: lowest expert id
                drop = rank < over[:, None]
                last_named.scatter_(1, idx, torch.where(drop, torch.full_like(idx, far), last_named.gather(1, idx)))
                av.scatter_(1, idx, av.gather(1, idx) & ~drop)
                evicted += over.sum()
                avail_all[:, t] = av
                if pos is None:
                    held += av.float().sum(-1).mean()
                else:
                    h_ = av.float().sum(-1)
                    hd_bt[:, t] = h_
                    held += h_.mean()
            reads, held, evicted = float(reads), float(held), float(evicted)
            tr = ctx.get("trace")  # the smoke: the walk's sets, checked against a per-row reference in flash_g4_test.py
            book = avail_all.clone() if tr is not None and L in tr["layers"] else None
            if P is not None and P > 0:
                avail_all[:, :P] = True  # the prefix: every expert available (the released routing)
            avail = avail_all.view(-1, NE)
            a = ctx["acc"]
            a["cov"].append(float((w * avail.gather(1, sel)).sum() / w.sum()))
            a["reads"].append(reads / T)
            a["held"].append(held / T)
            a.setdefault("evicted", []).append(evicted / T / B)
            if pos is not None:
                hit = avail.gather(1, sel)
                for k_, v_ in (("cov_num", (w * hit).sum(-1)), ("cov_den", w.sum(-1)), ("cov_cnt", hit.float().mean(-1)), ("reads", rd_bt), ("held", hd_bt)):
                    pos[k_] = pos.get(k_, 0) + v_.reshape(B, T).double().cpu()
                pos["layers"] = pos.get("layers", 0) + 1
            if book is not None:
                torch.save({"pred": pred.cpu(), "sel": sel.view(B, T, K).cpu(), "probs": probs.view(B, T, NE).cpu(), "book": book.cpu(), "avail": avail_all.cpu(),
                            "m": m, "W": W, "cap": cap, "P": P, "K": K, "reads_bt": rd_bt.cpu() if pos is not None else None, "held_bt": hd_bt.cpu() if pos is not None else None},
                           os.path.join(tr["dir"], f"{tr['key'].replace(':', '_')}__L{L}.pt"))
            w, sel = torch.topk(probs.masked_fill(~avail, 0.0), K, dim=-1)
        elif ctx["rule"] == "route" and ctx.get("Wu") is not None:
            # retention by USE: in memory at t if named within Wn tokens or used (picked by the released router) within Wu;
            # the used set depends on what was available, so this walks the sequence
            m, Wn, Wu = ctx["m"], ctx["W"], ctx["Wu"]
            z = logits_of(ctx["var"], L, hidden_states)
            pred = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, z.topk(m, dim=-1).indices, True).view(B, T, NE)
            far = -(10**6)
            last_named = torch.full((B, NE), far, device=x.device)
            last_used = torch.full((B, NE), far, device=x.device)
            pb, wb, selb = probs.view(B, T, NE), w.view(B, T, K), sel.view(B, T, K)
            avail_all, reads, held = torch.zeros_like(pred), 0.0, 0.0
            new_sel = torch.empty_like(selb)
            for t in range(T):
                before = ((t - last_named) <= Wn) | ((t - last_used) <= Wu)
                reads += float((pred[:, t] & ~before).float().sum(-1).mean())
                last_named = torch.where(pred[:, t], torch.full_like(last_named, t), last_named)
                av = pred[:, t] | before
                avail_all[:, t] = av
                held += float(av.float().sum(-1).mean())
                st_ = pb[:, t].masked_fill(~av, 0.0).topk(K, dim=-1).indices
                new_sel[:, t] = st_
                last_used = torch.where(torch.zeros_like(av).scatter_(1, st_, True), torch.full_like(last_used, t), last_used)
            avail = avail_all.view(-1, NE)
            a = ctx["acc"]
            a["cov"].append(float((w * avail.gather(1, sel)).sum() / w.sum()))
            a["reads"].append(reads / T)
            a["held"].append(held / T)
            w, sel = torch.topk(probs.masked_fill(~avail, 0.0), K, dim=-1)
        elif ctx["rule"] == "route":
            m, W = ctx["m"], ctx["W"]
            z = logits_of(ctx["var"], L, hidden_states)
            pred = torch.zeros_like(probs).scatter_(1, z.topk(m, dim=-1).indices, 1.0).view(B, T, NE)
            c = pred.cumsum(1)
            c_old = torch.cat([torch.zeros_like(c[:, : W + 1]), c[:, : -(W + 1)]], dim=1)  # named up to position t-W-1
            avail = ((c - c_old) > 0).view(-1, NE)  # named at t-W..t: in memory at t
            new = (pred > 0) & ~((c - pred - c_old) > 0)  # named now and not at t-W..t-1: a read
            a = ctx["acc"]
            a["cov"].append(float((w * avail.gather(1, sel)).sum() / w.sum()))
            a["reads"].append(float(new.float().sum(-1).mean()))
            a["held"].append(float(avail.float().sum(-1).mean()))
            w, sel = torch.topk(probs.masked_fill(~avail, 0.0), K, dim=-1)
        if NORM:
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
        w = w.to(x.dtype)
        final = blk.experts(x, sel, w)  # the fused experts (same kernel as the released forward)
        final = final + torch.sigmoid(blk.shared_expert_gate(x)) * blk.shared_expert(x)  # resident shared expert, sigmoid gate
        return final.reshape(B, T, d)  # Qwen4ExpTextSparseMoeBlock returns one tensor

    return fwd


ORIG_FWD = [blk.forward for blk in blocks]  # the released forwards (with any accelerate hook), for the probe's exactness check
for L, blk in enumerate(blocks):
    blk.forward = make_fwd(L, blk)


@torch.no_grad()
def nll(data):
    tot, n = 0.0, 0
    for i in range(0, len(data), BATCH):
        x = data[i : i + BATCH].to(IN_DEV)
        logits = model(input_ids=x, use_cache=False).logits
        tot += float(F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), x[:, 1:].reshape(-1), reduction="sum"))
        n += x[:, 1:].numel()
    return tot / n


G4P_POS_KEYS = ("cov_num", "cov_den", "cov_cnt", "reads", "held")


@torch.no_grad()
def nll_tok(data, pos=False, trace=None):
    """G4P: the per-token losses of data (n, SEQ) as float32 (n, SEQ-1), batches of BATCH as in nll(): column t is
    -log p(ids[t+1] | ids[0..t]) (input position t). pos=True: also the routed walk's
    per-position sums over the layers (make_fwd), arrays (n, SEQ): cov_num = sum of the released top-K weight in memory,
    cov_den = sum of the released top-K weight, cov_cnt = sum of the in-memory share of the top-K by count, reads = new
    reads, held = experts held. trace: the smoke's walk trace, first batch only."""
    toks, ps = [], {k: [] for k in G4P_POS_KEYS}
    for i in range(0, len(data), BATCH):
        x = data[i : i + BATCH].to(IN_DEV)
        ctx["pos"] = {} if pos else None
        ctx["trace"] = trace if trace is not None and i == 0 else None
        logits = model(input_ids=x, use_cache=False).logits
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), x[:, 1:].reshape(-1), reduction="none")
        toks.append(ce.view(x.shape[0], -1).cpu().numpy())
        del logits, ce
        if pos:
            p = ctx["pos"]
            assert p.get("layers") == NL, f"per-position sums from {p.get('layers')} of {NL} layers"
            for k in G4P_POS_KEYS:
                ps[k].append(p[k].numpy())
    ctx["pos"] = ctx["trace"] = None
    return np.concatenate(toks), ({k: np.concatenate(v) for k, v in ps.items()} if pos else None)


def save():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w"))
    os.replace(OUT + ".tmp", OUT)


def pt_name(v):
    return f"{HF_DIR}/{NAME[v]}.pt"


def push_routers(variants):
    """The trained routers -> CKPT_DIR, or (without CKPT_DIR) the Hugging Face repository HF_REPO."""
    assert not QUANT, "QUANT=1 never pushes routers"
    for v in variants:
        sd = {k: t.detach().cpu() for k, t in ROUT[NAME[v]].state_dict().items()}
        blob = {"arch": v[0], "lag": v[1], "hidden": HIDDEN, "repo": REPO, "cfg": cfg, "state": sd}
        if CKPT_DIR:
            os.makedirs(CKPT_DIR, exist_ok=True)
            torch.save(blob, os.path.join(CKPT_DIR, ROUTER_NAME + "_" + NAME[v] + ".pt"))
            print("written", os.path.join(CKPT_DIR, ROUTER_NAME + "_" + NAME[v] + ".pt"), flush=True)
            continue
        from huggingface_hub import HfApi

        path = os.path.join(LOCAL, NAME[v] + ".pt")
        torch.save(blob, path)
        try:
            HfApi().create_repo(HF_REPO, private=True, exist_ok=True)
            HfApi().upload_file(path_or_fileobj=path, path_in_repo=pt_name(v), repo_id=HF_REPO, commit_message=f"router sweep: {pt_name(v)}")
            print("pushed", pt_name(v), flush=True)
        except Exception as e:
            os.makedirs(FALLBACK_DIR, exist_ok=True)
            fallback = os.path.join(FALLBACK_DIR, ROUTER_NAME + "_" + NAME[v] + ".pt")
            shutil.copy(path, fallback)
            print("push failed:", type(e).__name__, "-> kept", fallback, flush=True)
        os.remove(path)


def ckpt_local():
    return os.path.join(CKPT_DIR, os.path.basename(STEM) + "_ckpt.pt") if CKPT_DIR else None


def push_ckpt(step):
    assert not QUANT, "QUANT=1 never writes checkpoints"
    blob ={"cfg": cfg, "step": step, "state": {k: t.detach().cpu() for k, t in ROUT.state_dict().items()}, "curve": out["curve"]}
    if CKPT_DIR:
        os.makedirs(CKPT_DIR, exist_ok=True)
        torch.save(blob, ckpt_local() + ".tmp")
        os.replace(ckpt_local() + ".tmp", ckpt_local())
        print("checkpoint written at step", step, ckpt_local(), flush=True)
        return
    from huggingface_hub import HfApi

    path = os.path.join(LOCAL, "ckpt.pt")
    torch.save(blob, path)
    try:
        HfApi().create_repo(HF_REPO, private=True, exist_ok=True)
        HfApi().upload_file(path_or_fileobj=path, path_in_repo=f"{HF_DIR}/ckpt.pt", repo_id=HF_REPO, commit_message=f"router checkpoint step {step}")
        print("checkpoint pushed at step", step, flush=True)
    except Exception as e:  # a failed checkpoint must not end the run
        print("checkpoint push failed:", type(e).__name__, str(e)[:200], flush=True)
    os.remove(path)


def pull_ckpt():
    try:
        if CKPT_DIR:
            blob = torch.load(ckpt_local(), map_location=DEV)
        else:
            from huggingface_hub import hf_hub_download

            blob = torch.load(hf_hub_download(HF_REPO, f"{HF_DIR}/ckpt.pt", cache_dir=os.path.join(LOCAL, "hub")), map_location=DEV)
    except Exception:
        return 0
    if blob.get("cfg") != cfg:
        return 0
    ROUT.load_state_dict(blob["state"])
    out["curve"] = blob.get("curve", [])
    print("resumed from the repository checkpoint at step", blob["step"], flush=True)
    return blob["step"]


def pull_routers(variants):
    """True if every router of this exact configuration is already in the repository (and is now loaded)."""
    from huggingface_hub import hf_hub_download

    PULL_ERR[0] = None
    try:
        for v in variants:
            local = os.path.join(CKPT_DIR, ROUTER_NAME + "_" + NAME[v] + ".pt") if CKPT_DIR else None
            blob = torch.load(local if local and os.path.exists(local) else hf_hub_download(HF_REPO, pt_name(v), cache_dir=os.path.join(LOCAL, "hub")), map_location=DEV)
            if blob.get("cfg") != cfg:
                return False
            ROUT[NAME[v]].load_state_dict(blob["state"])
            del blob
        return True
    except Exception as e:
        PULL_ERR[0] = e  # G4P retries transient failures (rate limits), not a missing file
        print("routers not in the repository:", type(e).__name__, flush=True)
        return False


PULL_ERR = [None]


def gpu_mem():
    return {f"cuda:{i}": {"alloc_gb": round(torch.cuda.memory_allocated(i) / 2**30, 1), "peak_gb": round(torch.cuda.max_memory_allocated(i) / 2**30, 1), "total_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)} for i in range(N_GPU)}


@torch.no_grad()
def run_probe():
    """32 tokens through the model: shapes, hook points, exactness of the replaced block, an untrained router's recall."""
    rec = {"gpu_mem_after_load": gpu_mem(), "host_rss_gb": host_rss_gb(), "ngram_table": {"device": str(model.model.layers[[l.ple is not None for l in model.model.layers].index(True)].ple.ple_embedding.ngram_embedding.weight.device), "shape": list(model.model.layers[[l.ple is not None for l in model.model.layers].index(True)].ple.ple_embedding.ngram_embedding.weight.shape)},
           "layer_device": [str(layer.mlp.gate.weight.device) for layer in model.model.layers]}  # "meta": offloaded (OFFLOAD=1)
    if OFFLOAD:
        rec["offload"] = OFFLOAD_INFO
    x = EVALS["wiki"][0, :32].unsqueeze(0).to(IN_DEV)
    # (a) the hook points: mlp_hyper_connection's first output must be exactly the block's input; the released gate's top-k
    hc_out, gate_sel, mixed_seen = [], [], []
    hooks = [layer.mlp.gate.register_forward_hook(lambda m, i, o: gate_sel.append(o[2].detach().cpu())) for layer in model.model.layers]  # released pass only
    for L, blk in enumerate(blocks):
        blk.forward = ORIG_FWD[L]
    ctx["rule"] = "orig"
    ref_logits = model(input_ids=x, use_cache=False).logits.float()
    for L, blk in enumerate(blocks):
        blk.forward = make_fwd(L, blk)
    ctx["rule"], ctx["probe"] = "probe", {"mixed": [], "sel": [], "dev": [], "recall": {}, "features": {}}
    for h in hooks:
        h.remove()
    hooks = [layer.mlp_hyper_connection.register_forward_hook(lambda m, i, o: hc_out.append(o[0].detach())) for layer in model.model.layers]
    hooks += [blk.register_forward_pre_hook(lambda m, a: mixed_seen.append(a[0].detach())) for blk in blocks]  # what the replaced block receives
    logits = model(input_ids=x, use_cache=False).logits.float()
    for h in hooks:
        h.remove()
    p = ctx["probe"]
    ctx["rule"] = "orig"
    rec["captured"] = {"embed_tokens_out": p["features"][f"{NAME[VARS[0]]}_L0"]["emb"], "mixed_per_layer": p["mixed"][0], "n_layers_captured": len(p["mixed"]), "features": p["features"],
                       "released_topk_per_layer": list(p["sel"][0].shape), "block_input_devices": sorted(set(p["dev"]))}
    rec["hook_identity"] = {"mlp_hyper_connection_out_eq_block_in": all(torch.equal(a, b) for a, b in zip(hc_out, mixed_seen)) and len(hc_out) == len(mixed_seen) == NL,
                            "released_gate_topk_eq_ours": all(torch.equal(a.sort(-1).values, b.sort(-1).values) for a, b in zip(gate_sel, p["sel"])) and len(gate_sel) == NL}
    rec["replaced_vs_released_logits_max_abs"] = float((logits - ref_logits).abs().max())
    rec["untrained_router_recall"] = {n: round(float(np.mean(r)), 4) for n, r in p["recall"].items()}
    rec["chance_recall"] = round(K / NE, 4)
    s = tok("The capital of France is", return_tensors="pt", add_special_tokens=False).input_ids.to(IN_DEV)
    top5 = model(input_ids=s, use_cache=False).logits[0, -1].float().topk(5).indices.tolist()
    rec["known_sentence_top5"] = [tok.decode([t]) for t in top5]
    rec["probe_s"] = round(time.time() - t00)
    rec["gpu_mem_after_probe"] = gpu_mem()
    print("PROBE " + json.dumps(rec), flush=True)
    out["probe"] = rec
    ok = rec["hook_identity"]["mlp_hyper_connection_out_eq_block_in"] and rec["hook_identity"]["released_gate_topk_eq_ours"] and rec["replaced_vs_released_logits_max_abs"] < 1e-2
    if N_GPU and int(os.environ.get("KNOWN_CHECK", "1")) and not any("Paris" in t for t in rec["known_sentence_top5"]):
        print("PROBE_FAIL known sentence: wrong forward on this node?", flush=True)
        sys.exit(3)
    if not ok:
        print("PROBE_FAIL hooks/exactness", flush=True)
        sys.exit(4)
    print("PROBE_OK", flush=True)


def run_bench(n):
    """BENCH_FORWARDS=n: on BATCH wiki windows, n eval forwards (logits, the released routing, as in the reference pass)
    and n training-style forwards (the decoder, every router's loss back-propagated as in a training step; no optimizer
    step, so no Adam state on the GPU) in each offload mode, synchronised and timed. H2D GB/s: prefetch, the copy
    stream's event time; prefetch=0, the hook's synchronous pre_forward (copies plus accelerate's per-tensor work).
    The first eval forward's logits (every 64th position) are compared across modes."""
    x = EVALS["wiki"][:BATCH].to(IN_DEV)
    modes = [("plain", None, None)]
    if OFFLOAD:
        modes = [("prefetch0_empty_cache", False, True), ("prefetch0", False, False)] + ([("prefetch1", True, False)] if PF is not None else [])
    modes.append((modes[-1][0] + "_indexer_bypass", modes[-1][1], modes[-1][2]))  # last: the exact indexer shortcut (bench only)
    res, first = {}, {}
    for name, pf_on, ec in modes:
        INDEXER_BYPASS[0] = name.endswith("_indexer_bypass")
        if OFFLOAD:
            EC["on"] = ec
        if PF is not None:
            PF.on = bool(pf_on)
            PF.stats = {"bytes": 0, "events": [], "sync_s": 0.0}
        if N_GPU:
            torch.cuda.reset_peak_memory_stats()
        ev_s, tr_s, ce = [], [], None
        ctx["rule"] = "orig"
        for i in range(n):
            if N_GPU:
                torch.cuda.synchronize()
            t = time.time()
            with torch.no_grad():
                logits = model(input_ids=x, use_cache=False).logits
            if N_GPU:
                torch.cuda.synchronize()
            ev_s.append(time.time() - t)
            if i == 0:
                first[name] = logits[:, ::64].float().cpu()
                ce = float(F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), x[:, 1:].reshape(-1)))
            del logits
        h2d_eval = None
        if PF is not None:
            if N_GPU:
                torch.cuda.synchronize()
            st = PF.stats
            copy_s = sum(a.elapsed_time(b) for a, b in st["events"]) / 1e3 if st["events"] else st["sync_s"]
            h2d_eval = {"gb": round(st["bytes"] / 2**30, 2), "s": round(copy_s, 2), "gb_per_s": round(st["bytes"] / 1e9 / max(copy_s, 1e-9), 2)}
            PF.stats = {"bytes": 0, "events": [], "sync_s": 0.0}
        for i in range(n):
            ctx["rule"], ctx["agree"], ctx["loss"] = "train", {nm: [] for nm in NAME.values()}, 0.0
            if N_GPU:
                torch.cuda.synchronize()
            t = time.time()
            with torch.no_grad():
                model.model(input_ids=x, use_cache=False)
            if N_GPU:
                torch.cuda.synchronize()
            tr_s.append(time.time() - t)
            ROUT.zero_grad(set_to_none=True)
        ctx["rule"] = "orig"
        h2d_train = None
        if PF is not None:
            st = PF.stats
            copy_s = sum(a.elapsed_time(b) for a, b in st["events"]) / 1e3 if st["events"] else st["sync_s"]
            h2d_train = {"gb": round(st["bytes"] / 2**30, 2), "s": round(copy_s, 2), "gb_per_s": round(st["bytes"] / 1e9 / max(copy_s, 1e-9), 2)}
            PF.stats = None
        tok_n = x.numel()
        res[name] = {"eval_s": [round(v, 2) for v in ev_s], "eval_s_per_forward": round(float(np.mean(ev_s[1:] or ev_s)), 2), "eval_tok_per_s": round(tok_n / float(np.mean(ev_s[1:] or ev_s)), 1),
                     "train_s": [round(v, 2) for v in tr_s], "train_s_per_forward": round(float(np.mean(tr_s[1:] or tr_s)), 2), "train_tok_per_s": round(tok_n / float(np.mean(tr_s[1:] or tr_s)), 1),
                     "h2d_eval": h2d_eval, "h2d_train": h2d_train, "ce": ce, "logits_max_abs_vs_" + modes[0][0]: float((first[name] - first[modes[0][0]]).abs().max()),
                     "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if N_GPU else None}
        print("BENCH_MODE " + json.dumps({"mode": name, **res[name]}), flush=True)
    INDEXER_BYPASS[0] = False
    if OFFLOAD:
        EC["on"] = False
    if PF is not None:
        PF.on = OFFLOAD_PREFETCH
    print("BENCH " + json.dumps({"batch": BATCH, "seq": SEQ, "n": n, "kernels": kernel_paths(), "s_mean_excludes_first": n > 1, "empty_cache_skipped": EC["skipped"], "gpu": torch.cuda.get_device_name(0) if N_GPU else "cpu",
                                 "node": os.uname().nodename, "modes": res}), flush=True)
    for name, pf_on, ec in modes[1:] if OFFLOAD else modes:  # where the time goes: prefetch=0, prefetch=1, and with the indexer shortcut
        try:
            INDEXER_BYPASS[0] = name.endswith("_indexer_bypass")
            if OFFLOAD:
                EC["on"] = ec
            if PF is not None:
                PF.on = bool(pf_on)
            for rule in ("orig", "train"):
                layer_breakdown(name, rule, x)
            profile_forward(name, x[: int(os.environ.get("BENCH_PROF_BATCH", "1"))])
        except Exception as e:  # noqa: BLE001  the timings above stand without the breakdown
            import traceback

            print("BENCH_PROF_ERROR", name, repr(e)[:300], traceback.format_exc()[-1500:], flush=True)
        finally:
            INDEXER_BYPASS[0], ctx["rule"] = False, "orig"
            if OFFLOAD:
                EC["on"] = False
            if PF is not None:
                PF.on, PF.stats = OFFLOAD_PREFETCH, None


# The QSA indexer (indexed_attention layers) loops in Python over every (window, query) pair: a torch.nonzero (a host sync)
# and ~20 small kernels each, 8192 iterations per layer at BATCH 8. When a query can see at most token_budget keys
# (SEQ 1024 <= 2048, no cache), every complete block fits in block_topk, so it selects every visible token and its mask
# IS the causal mask. The bench's *_indexer_bypass mode returns that mask directly, to time the loop and check (logits
# max abs vs the first mode) that the shortcut is exact: a benchmark (48 GB GPU, BATCH 8 x 1024) measured 9.3 s/forward
# with it against 44-48 s without, logits max abs 0.0. INDEXER_BYPASS=1 turns it on for a real run; it is re-checked
# against the loop on one full window right after the probe and switched off if the logits differ at all.
INDEXER_BYPASS_ENV = bool(int(os.environ.get("INDEXER_BYPASS", "0")))
INDEXER_BYPASS = [INDEXER_BYPASS_ENV]
if BENCH_FORWARDS or INDEXER_BYPASS_ENV:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer

    _indexer_forward = Qwen4ExpTextQSAIndexer.forward

    def _indexer_forward_bench(self, hidden_states, position_embeddings, attention_mask, past_key_values):
        if INDEXER_BYPASS[0] and past_key_values is None and attention_mask.shape[-1] <= self.block_topk * self.compress_ratio:
            return attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
        return _indexer_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values)

    Qwen4ExpTextQSAIndexer.forward = _indexer_forward_bench
    for _m in model.modules():  # an indexer under an accelerate hook (a resident layer) calls the forward it saved at dispatch
        if isinstance(_m, Qwen4ExpTextQSAIndexer) and hasattr(_m, "_old_forward"):
            _m._old_forward = _indexer_forward_bench.__get__(_m)


def layer_breakdown(mode, rule, x):
    """One forward of x under ctx rule `rule`, CUDA events (GPU timeline, so host stalls count) and host clocks at each
    decoder layer's boundaries: h2d = layer start -> its first submodule (accelerate's synchronous copies, or the wait
    on the prefetch), attn = the attention module (idx = its indexer, inside attn), mlp = the replaced MoE forward (with
    rule train it includes every router's forward, backward and the float() syncs), other = the rest (hyper connections,
    PLE, release). Printed per layer type and per layer, in ms."""
    marks, hooks = {}, []

    def mark(L, tag):
        def f(*a):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            marks[(L, tag)] = (ev, time.perf_counter())

        return f

    for L, layer in enumerate(model.model.layers):
        attn = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        hooks += [layer.register_forward_pre_hook(mark(L, "layer0")), layer.register_forward_hook(mark(L, "layer1")),
                  layer.attn_hyper_connection.register_forward_pre_hook(mark(L, "body0")),
                  attn.register_forward_pre_hook(mark(L, "attn0")), attn.register_forward_hook(mark(L, "attn1")),
                  layer.mlp.register_forward_pre_hook(mark(L, "mlp0")), layer.mlp.register_forward_hook(mark(L, "mlp1"))]
        if layer.ple is not None:
            hooks.append(layer.ple.register_forward_pre_hook(mark(L, "ple0")))
        if getattr(attn, "indexer", None) is not None:
            hooks += [attn.indexer.register_forward_pre_hook(mark(L, "idx0")), attn.indexer.register_forward_hook(mark(L, "idx1"))]
    if PF is not None:
        PF.stats = {"bytes": 0, "events": [], "sync_s": 0.0, "waits": {}}
    ctx["rule"], ctx["agree"], ctx["loss"] = rule, {nm: [] for nm in NAME.values()}, 0.0
    try:
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            if rule == "train":
                model.model(input_ids=x, use_cache=False)
            else:
                model(input_ids=x, use_cache=False)
        torch.cuda.synchronize()
        wall = time.time() - t0
    finally:
        for h in hooks:
            h.remove()
        ctx["rule"] = "orig"
        ROUT.zero_grad(set_to_none=True)
    segs, rows = ("h2d", "attn", "idx", "mlp", "other", "total"), []
    by_type = {}
    for L, layer in enumerate(model.model.layers):
        g = lambda a, b: marks[(L, a)][0].elapsed_time(marks[(L, b)][0]) if (L, a) in marks and (L, b) in marks else 0.0  # noqa: E731
        hst = lambda a, b: (marks[(L, b)][1] - marks[(L, a)][1]) * 1e3 if (L, a) in marks and (L, b) in marks else 0.0  # noqa: E731
        first = "ple0" if (L, "ple0") in marks else "body0"
        gpu = {"h2d": g("layer0", first), "attn": g("attn0", "attn1"), "idx": g("idx0", "idx1"), "mlp": g("mlp0", "mlp1"), "total": g("layer0", "layer1")}
        host = {"h2d": hst("layer0", first), "attn": hst("attn0", "attn1"), "idx": hst("idx0", "idx1"), "mlp": hst("mlp0", "mlp1"), "total": hst("layer0", "layer1")}
        for d in (gpu, host):
            d["other"] = d["total"] - d["h2d"] - d["attn"] - d["mlp"]
        rows.append([L, layer.layer_type[:6]] + [round(gpu[k], 1) for k in segs])
        t = by_type.setdefault(layer.layer_type, {"n": 0, **{"gpu_" + k: 0.0 for k in segs}, **{"host_" + k: 0.0 for k in segs}})
        t["n"] += 1
        for k in segs:
            t["gpu_" + k] += gpu[k] / 1e3
            t["host_" + k] += host[k] / 1e3
    by_type = {k: {a: round(b, 2) for a, b in v.items()} for k, v in by_type.items()}
    tot = {k: round(sum(v["gpu_" + k] for v in by_type.values()), 2) for k in segs}
    extra = {}
    if PF is not None and PF.on and PF.stats.get("waits"):
        # compute-stream stall on each upload: from the previous layer's end mark to the event recorded after the wait
        st = 0.0
        for L, w in PF.stats["waits"].items():
            if (L, "layer0") in marks:
                st += marks[(L, "layer0")][0].elapsed_time(w)
        extra["prefetch_wait_s"] = round(st / 1e3, 2)
    if PF is not None:
        PF.stats = None
    print("BENCH_LAYERS " + json.dumps({"mode": mode, "rule": rule, "batch": int(x.shape[0]), "wall_s": round(wall, 2), "sum_layers_gpu_s": tot, **extra, "by_type_s": by_type,
                                        "per_layer_gpu_ms": {"cols": ["L", "type"] + list(segs), "rows": rows}}), flush=True)


def profile_forward(mode, x):
    """torch.profiler over one training-style forward (decoder, every router's loss back-propagated) of x: the top 25
    ops by self CUDA time and the top 15 by self CPU time."""
    from torch.profiler import ProfilerActivity, profile

    ctx["rule"], ctx["agree"], ctx["loss"] = "train", {nm: [] for nm in NAME.values()}, 0.0
    torch.cuda.synchronize()
    t0 = time.time()
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False, with_stack=False) as prof:
            with torch.no_grad():
                model.model(input_ids=x, use_cache=False)
            torch.cuda.synchronize()
    finally:
        ctx["rule"] = "orig"
        ROUT.zero_grad(set_to_none=True)
    fwd_s = time.time() - t0
    t1 = time.time()
    ka = prof.key_averages()
    n_ev = sum(e.count for e in ka)
    try:
        cuda_tab = ka.table(sort_by="self_cuda_time_total", row_limit=25, max_name_column_width=70)
    except Exception:  # noqa: BLE001  newer torch names it device time
        cuda_tab = ka.table(sort_by="self_device_time_total", row_limit=25, max_name_column_width=70)
    cpu_tab = ka.table(sort_by="self_cpu_time_total", row_limit=15, max_name_column_width=70)
    print(f"BENCH_PROF mode={mode} batch={int(x.shape[0])} forward_s_under_profiler={fwd_s:.1f} op_calls={n_ev} table_s={time.time() - t1:.0f}\n"
          f"BENCH_PROF_CUDA mode={mode} (top 25 by self CUDA time)\n{cuda_tab}\nBENCH_PROF_CPU mode={mode} (top 15 by self CPU time)\n{cpu_tab}", flush=True)


def kernel_paths():
    """Which implementation each hub-kernel slot of the model resolved to (fla / causal_conv1d or the torch fallback)."""
    import inspect

    import transformers.models.qwen4_exp.modeling_qwen4_exp as qm

    r = {}
    for n in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update"):
        try:
            impl = inspect.getclosurevars(getattr(qm, n)).nonlocals.get("implementation")
            r[n] = f"{getattr(impl, '__module__', '?')}.{getattr(impl, '__name__', '?')}"
        except Exception as e:  # noqa: BLE001
            r[n] = repr(e)[:80]
    r["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
    r["experts_implementation"] = getattr(model.config, "_experts_implementation", None)
    return r


REF_PROMPT = "Explain, step by step, why the sky is blue and why sunsets are red."
REF_NAME = os.environ.get("REF_NAME", "ref_released.json")


@torch.no_grad()
def run_ref_gen(n_new=64):
    """Reference for an exact-mode check of another runner: the released text model (released block forwards, bf16, no MTP),
    greedy, the prompt as one user turn through the chat template; per generated position the token and the top-5
    (id, float32 logit). Uploaded to the repository root; skipped when it is already there."""
    assert not QUANT, "QUANT=1 never generates or pushes the exact-mode reference"
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        if int(os.environ.get("REF_PUSH", "1")) and api.file_exists(HF_REPO, REF_NAME):
            print("ref already in the repository:", REF_NAME, flush=True)
            return
    except Exception as e:
        print("ref existence check failed:", type(e).__name__, flush=True)
    text = tok.apply_chat_template([{"role": "user", "content": REF_PROMPT}], add_generation_prompt=True, tokenize=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(IN_DEV)
    for L, blk in enumerate(blocks):
        blk.forward = ORIG_FWD[L]
    t0 = time.time()
    try:
        g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=n_new, min_new_tokens=n_new, output_logits=True, return_dict_in_generate=True, use_cache=True)
        steps = []
        for i, lg in enumerate(g.logits):
            lg = lg[0].float()
            v, ix = lg.topk(5)
            steps.append({"token": int(g.sequences[0, ids.shape[1] + i]), "top5": [[int(a), float(b)] for a, b in zip(ix.tolist(), v.tolist())]})
        how = "generate(use_cache=True)"
    except Exception as e:  # fall back to full recomputation per step
        print("generate failed, recomputing per step:", type(e).__name__, str(e)[:300], flush=True)
        seq, steps = ids, []
        for i in range(n_new):
            lg = model(input_ids=seq, use_cache=False).logits[0, -1].float()
            v, ix = lg.topk(5)
            steps.append({"token": int(ix[0]), "top5": [[int(a), float(b)] for a, b in zip(ix.tolist(), v.tolist())]})
            seq = torch.cat([seq, ix[:1].view(1, 1).to(seq.device)], dim=1)
        how = "full recomputation per step (no cache)"
    for L, blk in enumerate(blocks):
        blk.forward = make_fwd(L, blk)
    ref = {"repo": REPO, "prompt": REF_PROMPT, "chat_template_text": text, "prompt_ids": ids[0].tolist(), "steps": steps,
           "how": f"transformers {__import__('transformers').__version__}, Qwen4ExpForCausalLM text config (no MTP, no vision), bf16, greedy, {how}, sdpa, experts {getattr(model.config, '_experts_implementation', None)}",
           "node": os.uname().nodename, "gpu": torch.cuda.get_device_name(0) if N_GPU else "cpu"}
    path = os.path.join(LOCAL, REF_NAME)
    json.dump(ref, open(path, "w"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    shutil.copy(path, STEM + "_" + REF_NAME)  # a small copy next to the result file
    print("REF " + json.dumps({"s": round(time.time() - t0), "prompt_tokens": len(ref["prompt_ids"]), "first8": [tok.decode([s_["token"]]) for s_ in steps[:8]], "first8_ids": [s_["token"] for s_ in steps[:8]], "text64": tok.decode([s_["token"] for s_ in steps])}), flush=True)
    if not int(os.environ.get("REF_PUSH", "1")):
        return
    try:
        api.create_repo(HF_REPO, private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=path, path_in_repo=REF_NAME, repo_id=HF_REPO, commit_message="exact-mode reference: released text model, greedy, 64 steps, top-5 logits")
        print("pushed", REF_NAME, flush=True)
    except Exception as e:
        print("ref push failed:", type(e).__name__, str(e)[:200], "-> kept", STEM + "_" + REF_NAME, flush=True)


run_probe()
if INDEXER_BYPASS_ENV and not BENCH_FORWARDS:
    _x = EVALS["wiki"][:1].to(IN_DEV)
    try:  # the shortcut must reproduce the indexer loop bit for bit on a full training window, else it stays off
        with torch.no_grad():
            ctx["rule"] = "orig"
            INDEXER_BYPASS[0] = False
            _a = model(input_ids=_x, use_cache=False).logits.float()
            INDEXER_BYPASS[0] = True
            _b = model(input_ids=_x, use_cache=False).logits.float()
        _d = float((_a - _b).abs().max())
        del _a, _b
    except Exception as e:  # noqa: BLE001
        _d = repr(e)[:300]
    INDEXER_BYPASS[0] = _d == 0.0
    print("INDEXER_BYPASS " + json.dumps({"tokens": int(_x.numel()), "logits_max_abs_on_vs_off": _d, "on": INDEXER_BYPASS[0]}), flush=True)
if BENCH_FORWARDS:
    run_bench(BENCH_FORWARDS)
    sys.exit(0)
if int(os.environ.get("REF_GEN", "0")):
    run_ref_gen()
if PROBE_ONLY:
    sys.exit(0)


# ---- G4 (QUANT=1): the loss gap of the store as shipped. Cumulative stages, each saved to OUT when it finishes:
#   bf16           nll with nothing changed (must reproduce the router run's released losses within 1e-3)
#   int4_experts   every routed expert's gate/up/down replaced in place by its int4 record's values
#                  (python/convert/qwen4_exp/convert.py q4)
#   int8_ngram     + the n-gram table rows replaced by their int8 rows (convert.py write_ngram)
#   int8_resident  + the in-memory Linear weights the engine keeps in 8 bits, fake-quantized (MLX affine, group 64)
#   routed         + the closed-loop evaluation of the trained routers at the single GRID cell (10:3:c24)
# The replaced tensors are the ones the forward reads: the GPU parameters of resident layers, the page-locked host copies
# in accelerate's weights map for offloaded layers (pin_offloaded's buffers, which the prefetcher uploads), and the
# n-gram table in host memory. A restarted run re-applies the finished weight stages (seconds) and skips their nll.
# Self-checks: layer 0 experts and a few n-gram rows are compared with the bytes of the shipped store (HTTP range reads
# from HF_REPO, or G4_STORE_DIR, a local copy); every weight stage must change a probe forward.
G4_STAGES = ("bf16", "int4_experts", "int8_ngram", "int8_resident", "routed")
G4_WEIGHT_STAGES = ("int4_experts", "int8_ngram", "int8_resident")
G4_REF_DEFAULT = {"wiki": 1.611195306311516, "web": 2.0893708766963357, "chat": 1.8283514431145185}  # the router run (48 GB GPU, BATCH 8)
# G4P: what G4 (results/flash_next/quantization_loss.json) measured on the same windows, batches and weights
G4P_REF_DEFAULT = {"wiki": 1.6250536077412403, "web": 2.0969582312500954, "chat": 1.7912301355326514}  # stages.int8_resident.loss
G4P_ROUTED_DEFAULT = {"wiki": 1.638539894061057, "web": 2.1085985543557744, "chat": 1.8199357138118204}  # stages.routed.loss (10:3:c24)
G4P_WHAT = (
    "Position-resolved G4 on the fully quantized model (int4 experts, int8 n-gram, int8 resident). Position t is the input "
    "position: loss[t] = -log p(ids[t+1] | ids[0..t]), t = 0..1022 (dumps carry 1024 entries, the last null). 'ge400' = "
    "positions t >= 400. Loss buckets: t in [64b, 64b+64), b = 0..15 (the last holds 63 positions); routing-statistic "
    "buckets the same over t = 0..1023. Routed configs walk every position of each 1024-token window from a cold start, "
    "except that a cell m:W:cNN:pP uses, at every t < P, all experts (the released top-10, the int8_resident forward) and "
    "counts the released top-10 as the set named at t for the keep-window bookkeeping (kept while named again within W "
    "tokens, at most NN per layer, least recently named outside the set named at t dropped first, ties to the lowest "
    "expert id); from t = P the lag-4 router names m experts and the plain rule applies. coverage_mass = released top-10 "
    "gate weight in memory / released top-10 weight, pooled over windows, layers and the positions in range; "
    "coverage_count = share of the released top-10 in memory, mean over layers; reads_per_layer = new expert reads per "
    "layer (in the prefix: released top-10 not held from the last W tokens); held_experts = experts held, summed over "
    "layers. 'coverage', 'reads_per_layer', 'held_experts' at the domain level are G4's definitions (means over batch x layer).")


def r5(a):
    return [round(float(x), 5) for x in a]


def g4p_buckets(n_pos):
    return [(b, min(b + G4P_BUCKET, n_pos)) for b in range(0, n_pos, G4P_BUCKET)]


def g4p_loss_stats(tok_):
    """the loss of a domain from its per-token losses (n, SEQ-1): all positions, positions >= G4P_SPLIT, 64-position
    buckets (means; bucket64_tokens are their weights: the token-weighted mean of the buckets is the all-position mean),
    the mean over windows per position, per window"""
    t = tok_.astype(np.float64)
    n, n_pos = t.shape
    bk = g4p_buckets(n_pos)
    return {"windows": n, "tokens": int(t.size), "loss": float(t.mean()), "loss_ge400": float(t[:, G4P_SPLIT:].mean()),
            "loss_bucket64": [float(t[:, a_:b_].mean()) for a_, b_ in bk], "bucket64_tokens": [n * (b_ - a_) for a_, b_ in bk],
            "loss_by_position": r5(t.mean(0)), "window_loss": r5(t.mean(1)), "window_loss_ge400": r5(t[:, G4P_SPLIT:].mean(1))}


def g4p_pos_stats(ps):
    """the routed walk's statistics from nll_tok's per-position sums over layers (arrays (n, SEQ)): all positions,
    positions >= G4P_SPLIT, 64-position buckets, the value per position (over windows), and per window (>= G4P_SPLIT)"""
    num, den, cnt, rd, hd = (ps[k] for k in G4P_POS_KEYS)
    n, n_pos = rd.shape
    bk = g4p_buckets(n_pos)
    sl = {"all": slice(0, n_pos), "ge400": slice(G4P_SPLIT, n_pos)}
    fns = {"coverage_mass": lambda s: float(num[:, s].sum() / den[:, s].sum()), "coverage_count": lambda s: float(cnt[:, s].mean() / NL),
           "reads_per_layer": lambda s: float(rd[:, s].mean() / NL), "held_experts": lambda s: float(hd[:, s].mean())}
    res = {k: {**{a_: f(s) for a_, s in sl.items()}, "bucket64": [f(slice(a_, b_)) for a_, b_ in bk]} for k, f in fns.items()}
    res["coverage_mass"]["by_position"] = r5(num.sum(0) / den.sum(0))
    res["coverage_count"]["by_position"] = r5(cnt.mean(0) / NL)
    res["reads_per_layer"]["by_position"] = r5(rd.mean(0) / NL)
    res["held_experts"]["by_position"] = r5(hd.mean(0))
    res["window_coverage_mass_ge400"] = r5(num[:, G4P_SPLIT:].sum(1) / den[:, G4P_SPLIT:].sum(1))
    res["window_reads_per_layer_ge400"] = r5(rd[:, G4P_SPLIT:].mean(1) / NL)
    return res


def run_g4():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import quantizers as Q

    QDEV = IN_DEV if N_GPU else torch.device("cpu")
    st = out.setdefault("stages", {})
    store_check = bool(int(os.environ.get("G4_STORE_CHECK", "0" if SMOKE else "1")))
    store_dir = os.environ.get("G4_STORE_DIR")  # a local copy of the store layout (--store-dir); default: HF_REPO
    expect = os.environ.get("G4_EXPECT_REF")
    expect = (json.loads(expect) if expect else None) if expect is not None else (None if SMOKE else G4_REF_DEFAULT)
    stop_after = os.environ.get("G4_STOP_AFTER")  # the smoke's restart test: exit after this stage is saved
    if G4P:
        pass  # any number of cells m,W,cNN[,pP] (checked where GRID is parsed)
    elif not SMOKE:
        assert len(GRID) == 1 and tuple(GRID[0]) == (10, 3, "c24"), f"G4 evaluates one setting only (GRID=10,3,c24), not {GRID}"
    else:
        assert len(GRID) == 1, "G4: one GRID cell"
    g4 = out.setdefault("g4", {})
    g4.update(store=HF_REPO if not store_dir else store_dir, routers=f"{HF_REPO}/{HF_DIR}", grid=[list(GRID[0])], batch=BATCH,
              expert_quantizer="convert.py:q4 (int4 affine min/max, group 64 on the input dim, fp16 scale/bias, torch round-half-even), dequantized code*scale+bias in float32, rounded to bf16",
              ngram_quantizer="convert.py:write_ngram (int8 per row, fp16 scale = max|row|/127), dequantized code*scale in float32, rounded to bf16",
              resident_quantizer=Q.MLX_QUANTIZER,
              not_emulated="the engine's fp16 activations and fp16 copies of the unquantized resident tensors (norms, conv1d, gates, block_inject_weight, in_proj_a/b, the input embedding); the routers run in float32 as in the router run")

    # every tensor the forward reads, by parameter name
    loaders = {}
    if OFFLOAD:
        from accelerate.utils import PrefixedDataset

        for m_ in model.modules():
            h_ = getattr(m_, "_hf_hook", None)
            for hk in getattr(h_, "hooks", [h_]):
                hk = getattr(hk, "orig", hk)  # our PrefetchHook wraps accelerate's
                wm = getattr(hk, "weights_map", None)
                if getattr(hk, "offload", False) and isinstance(wm, PrefixedDataset):
                    loaders[id(wm.dataset)] = wm.dataset
    sd_all = {}
    for ld in loaders.values():
        for k in ld.state_dict:
            sd_all[k] = ld.state_dict
    pinned_ptrs = [(b.untyped_storage().data_ptr(), b.untyped_storage().nbytes()) for b in PINNED]
    T, n_cloned = {}, 0
    for n, p in model.named_parameters():
        if p.device.type == "meta":
            sd = sd_all[n]  # offloaded: the weights map entry IS what the hook (or the prefetcher's region) uploads
            t = sd[n]
            ptr = t.untyped_storage().data_ptr()
            if not any(a <= ptr < a + nb for a, nb in pinned_ptrs):
                # not in a registered buffer (OFFLOAD_PIN=0 or a failed register): may be a read-only safetensors mmap
                # view; accelerate's hook reads the entry by name, so an anonymous copy in its place is what gets uploaded
                assert ".".join(n.split(".")[:3]) not in LAYOUT, n  # a prefetched layer uploads its registered region, never the entry
                sd[n] = t = t.clone()
                n_cloned += 1
            T[n] = t
        else:
            T[n] = p.data
    g4["tensors"] = {"total": len(T), "offloaded": sum(1 for n, p in model.named_parameters() if p.device.type == "meta"), "cloned_unpinned": n_cloned}

    exp_names = [n for n in T if n.endswith(".mlp.experts.gate_up_proj") or n.endswith(".mlp.experts.down_proj")]
    ng_names = [n for n in T if n.endswith(NGRAM)]
    mods = dict(model.named_modules())
    res_names = [nm + ".weight" for nm, mod in mods.items() if Q.resident_q_rule(nm, mod)]
    assert len(exp_names) == 2 * NL and len(ng_names) == 1 and all(n in T for n in res_names), (len(exp_names), ng_names)
    res_params = sum(T[n].numel() for n in res_names)
    g4["resident_set"] = {"count": len(res_names), "params": res_params, "mlx_qset": Q.MLX_QSET}
    if not SMOKE and (len(res_names), res_params) != (Q.MLX_QSET["count"], Q.MLX_QSET["params"]):
        print("G4_FAIL resident set differs from the engine's 8-bit set: " + json.dumps(g4["resident_set"]), flush=True)
        sys.exit(8)
    print("G4_SETS " + json.dumps({"experts": len(exp_names), "expert_params": sum(T[n].numel() for n in exp_names), "ngram": list(T[ng_names[0]].shape), **g4["resident_set"], "cloned_unpinned": n_cloned}), flush=True)

    def inplace(t, fn, chunk, dev):
        """t[i:i+chunk] <- bf16(fn(float32 t[i:i+chunk])) chunk by chunk, computed on dev; returns the fraction of
        elements of the first chunk that changed."""
        frac = None
        for i in range(0, t.shape[0], chunk):
            src = t[i : i + chunk]
            x = src.to(dev)
            y = fn(x).to(t.dtype)
            assert bool(torch.isfinite(y).all()), "non-finite dequantized value"
            if frac is None:
                frac = float((y != x).float().mean())
            src.copy_(y)
        if t.is_cuda:
            torch.cuda.synchronize()
        return frac

    def apply(stage):
        t0, fr = time.time(), []
        # experts and n-gram rows on the GPU (the CPU recomputes the rare groups with a subnormal fp16 scale or bias, see
        # flash_g4_quant.fq4_dev); the resident int8 on the CPU, the path checked bit for bit against mx.quantize
        if stage == "int4_experts":
            names, fn, chunk, dev = exp_names, Q.fq4_dev, 8, QDEV
        elif stage == "int8_ngram":
            names, fn, chunk, dev = ng_names, Q.fq8_rows_dev, 1 << 21, QDEV
        else:
            names, fn, chunk, dev = res_names, Q.fq_mlx, None, torch.device("cpu")
        for n in names:
            t = T[n]
            fr.append(inplace(t, fn, chunk or max(1, (1 << 26) // max(1, t[0].numel())), dev))
        r = {"tensors": len(names), "params": int(sum(T[n].numel() for n in names)), "first_chunk_changed_frac_min": round(min(fr), 4), "first_chunk_changed_frac_mean": round(float(np.mean(fr)), 4), "apply_s": round(time.time() - t0, 1)}
        print("G4_APPLY " + json.dumps({"stage": stage, **r}), flush=True)
        return r

    # the shipped store's bytes
    def read_bytes(path, start, end):
        if store_dir:
            with open(os.path.join(store_dir, path), "rb") as fh:
                fh.seek(start)
                return fh.read(end - start)
        return Q.hub_range(HF_REPO, path, start, end)

    def read_json(path):
        if store_dir:
            return json.load(open(os.path.join(store_dir, path)))
        from huggingface_hub import hf_hub_download

        return json.load(open(hf_retry(path, lambda: hf_hub_download(HF_REPO, path, cache_dir=os.path.join(LOCAL, "hub")))))

    smeta = ngmeta = None
    if store_check:
        smeta, ngmeta = read_json("store/meta.json"), read_json("ngram/meta.json")
        assert smeta["dtype"] == "int4" and smeta["group"] == Q.G and ngmeta["dtype"] == "int8", (smeta.get("dtype"), ngmeta.get("dtype"))
    L0 = 0
    gu0 = [n for n in exp_names if n.startswith(f"model.layers.{L0}.") and n.endswith("gate_up_proj")][0]
    dn0 = gu0.replace("gate_up_proj", "down_proj")
    I_ = T[gu0].shape[1] // 2
    check_experts = sorted({0, min(7, NE - 1), NE - 1})

    def expert_weights(e):
        gu = T[gu0][e].to("cpu", copy=True)
        return {"gate_proj": gu[:I_], "up_proj": gu[I_:], "down_proj": T[dn0][e].to("cpu", copy=True)}

    def ng_rows():
        R, rpp, sr = ngmeta["rows"], ngmeta["rows_per_part"], ngmeta.get("shard_rows", ngmeta["rows_per_part"])
        rng = np.random.default_rng(0)
        rows = {0, 1, sr - 1, min(sr, R - 1), min(rpp - 1, R - 1), R - 1, (ngmeta["parts"] - 1) * rpp} | {int(x) for x in rng.integers(0, R, 6)}
        return sorted(rows)

    def check_store(stage, pristine):
        """layer 0 experts (gate/up/down) or n-gram rows: the in-place weights (pristine=False) or the fake quantization
        of the untouched weights (pristine=True: codes, scales and biases must equal the store's) against the store."""
        res, ok = {}, True
        if stage == "int4_experts":
            REC = smeta["record_bytes"]
            for e in check_experts:
                recs = Q.decode_record(read_bytes(smeta["layer_file"].format(L=L0), e * REC, (e + 1) * REC), smeta)
                W_ = expert_weights(e)
                for kind, (deq, q, s16, b16) in recs.items():
                    w, r = W_[kind], {}
                    assert tuple(w.shape) == tuple(deq.shape), (kind, tuple(w.shape), tuple(deq.shape))
                    if pristine:
                        q2, s2, b2 = Q.q4_parts(w)
                        r = {"code_mismatch": int((q2 != q).sum()), "scale_mismatch": int((s2.view(torch.int16) != s16.view(torch.int16)).sum()), "bias_mismatch": int((b2.view(torch.int16) != b16.view(torch.int16)).sum())}
                        ok &= r["code_mismatch"] == r["scale_mismatch"] == r["bias_mismatch"] == 0
                        w = Q.dq4(q2, s2, b2).to(torch.bfloat16)
                    md, within, exact = Q.bf16_close(w, deq)
                    r.update(max_abs=md, within_bf16_rounding=within, exact_bf16_frac=exact, store_absmax=float(deq.abs().max()))
                    ok &= within
                    res[f"L{L0}_e{e}_{kind}"] = r
        else:
            rows, bpr, rpp, dim = ng_rows(), ngmeta["bytes_per_row"], ngmeta["rows_per_part"], ngmeta["dim"]
            buf = b"".join(read_bytes(ngmeta["files"][r // rpp], (r % rpp) * bpr, (r % rpp + 1) * bpr) for r in rows)
            deq, q, s16 = Q.decode_ngram_rows(buf, dim)
            w = T[ng_names[0]][torch.tensor(rows)].to("cpu")
            r = {"rows": rows}
            if pristine:
                q2, s2 = Q.q8_rows_parts(w)
                r.update(code_mismatch=int((q2 != q).sum()), scale_mismatch=int((s2.view(torch.int16) != s16.view(torch.int16)).sum()))
                ok &= r["code_mismatch"] == r["scale_mismatch"] == 0
                w = (q2 * s2.float()[:, None]).to(torch.bfloat16)
            md, within, exact = Q.bf16_close(w, deq)
            r.update(max_abs=md, within_bf16_rounding=within, exact_bf16_frac=exact, store_absmax=float(deq.abs().max()), nonzero_rows=int((deq.abs().amax(1) > 0).sum()))
            ok &= within
            res["ngram"] = r
        print(("G4_STORE_CHECK_OK " if ok else "G4_STORE_CHECK_FAIL ") + json.dumps({"stage": stage, "pristine": pristine, "max_abs": max(v["max_abs"] for v in res.values()), "res": res}), flush=True)
        if not ok:
            out.setdefault("g4", {})[f"store_check_fail_{stage}_{'pristine' if pristine else 'inplace'}"] = res
            save()
            print(f"G4_FAIL the {stage} stage would not measure the shipped store", flush=True)
            sys.exit(7)
        return res

    x_chk = EVALS["wiki"][:1, : min(256, SEQ)].to(IN_DEV)

    @torch.no_grad()
    def probe_logits():
        ctx["rule"] = "orig"
        return model(input_ids=x_chk, use_cache=False).logits.float()

    def routers_ok():
        ok = pull_routers(VARS)
        if not G4P:
            return ok
        # G4P: a rate limit or a timeout is retried (60-120 s apart); a missing file or a configuration mismatch is not
        fatal = ("RemoteEntryNotFoundError", "EntryNotFoundError", "RepositoryNotFoundError", "RevisionNotFoundError", "GatedRepoError", "FileNotFoundError")
        import random

        for i in range(int(os.environ.get("HF_TRIES", "10")) - 1):
            e = PULL_ERR[0]
            if ok or e is None or any(c.__name__ in fatal for c in type(e).__mro__):
                break
            wait = random.uniform(float(os.environ.get("HF_RETRY_MIN_S", "60")), float(os.environ.get("HF_RETRY_MAX_S", "120")))
            print(json.dumps({"hf_retry": "routers", "try": i + 1, "error": repr(e)[:300], "sleep_s": round(wait)}), flush=True)
            time.sleep(wait)
            ok = pull_routers(VARS)
        return ok

    if not routers_ok():  # before any evaluation: the routed stage needs them, and nothing is ever trained here
        print("G4_ABORT the routers are not in the repository (" + ", ".join(pt_name(v) for v in VARS) + "); QUANT=1 never trains", flush=True)
        sys.exit(5)
    print("G4 routers loaded: " + ", ".join(pt_name(v) for v in VARS), flush=True)

    def g4p():
        """G4P=1: the three weight stages applied (their losses are not evaluated; a resumed run applies them again, with
        the same forward-changed and store checks as G4), then the int8_resident reference and every GRID cell per token,
        each domain saved when it finishes. Hard stops: exit 11 if the reference misses G4's int8_resident losses by more
        than G4P_REF_TOL, exit 12 if the cell G4P_EXPECT_ROUTED_CELL misses G4's routed losses by more than G4P_ROUTED_TOL,
        exit 13 if OUT holds results for a different DUMP list."""
        import hashlib

        gp = out.setdefault("g4p", {})
        spec = [f"{d}:{i}" for d, i in DUMP]
        if gp.get("dump_spec") not in (None, spec):
            print("G4P_FAIL OUT holds results for another DUMP list: " + json.dumps({"saved": gp.get("dump_spec"), "now": spec}), flush=True)
            sys.exit(13)
        for d, i in DUMP:
            if d not in EVALS or not 0 <= i < len(EVALS[d]):
                raise SystemExit(f"DUMP window {d}:{i} is not in the eval sets ({ {k: len(v) for k, v in EVALS.items()} })")
        env_json = lambda k, dflt: (json.loads(os.environ[k]) if os.environ.get(k) else None) if k in os.environ else dflt  # noqa: E731
        exp_ref = env_json("G4P_EXPECT_REF", None if SMOKE else G4P_REF_DEFAULT)
        exp_rt = env_json("G4P_EXPECT_ROUTED", None if SMOKE else G4P_ROUTED_DEFAULT)
        exp_cell = os.environ.get("G4P_EXPECT_ROUTED_CELL", "10:3:c24")
        tol_ref, tol_rt = float(os.environ.get("G4P_REF_TOL", "1e-3")), float(os.environ.get("G4P_ROUTED_TOL", "2e-3"))
        gp.update(what=G4P_WHAT, split=G4P_SPLIT, bucket=G4P_BUCKET, dump_spec=spec, cells=[cell_key(c) for c in GRID], batch=BATCH,
                  expected={"int8_resident": exp_ref, "routed": exp_rt, "routed_cell": exp_cell, "tol_ref": tol_ref, "tol_routed": tol_rt, "source": "the G4 run (results/flash_next/quantization_loss.json)"})

        # window i here may be compared with sets.<domain>[i] of an evaluation-window file (G4P_EVALWIN), token by token
        ew_path = os.environ.get("G4P_EVALWIN", "")
        ours = {d: v.tolist() for d, v in EVALS.items()}
        ew = {"path": ew_path, "found": os.path.exists(ew_path), "sha256_ours": {d: hashlib.sha256(json.dumps(v).encode()).hexdigest() for d, v in ours.items()},
              "windows_ours": {d: len(v) for d, v in ours.items()}}
        dumps_match = {k: None for k in spec}
        if ew["found"]:
            f_ = json.load(open(ew_path))
            S = f_["sets"]
            ew.update(sha256_file=f_.get("sha256"), windows_file={d: len(S.get(d, [])) for d in ours}, all_windows_match={d: S.get(d) == v for d, v in ours.items()},
                      n_windows_match={d: sum(1 for i, w_ in enumerate(v) if i < len(S.get(d, [])) and S[d][i] == w_) for d, v in ours.items()})
            dumps_match = {f"{d}:{i}": bool(i < len(S.get(d, [])) and S[d][i] == ours[d][i]) for d, i in DUMP}
            del f_, S
        ew["dumps_match"] = dumps_match
        gp["evalwin"] = ew
        print("G4P_EVALWIN " + json.dumps({k: v for k, v in ew.items() if not k.startswith("sha")}), flush=True)
        dumps = gp.setdefault("dumps", {})
        for d, i in DUMP:
            e_ = dumps.setdefault(f"{d}:{i}", {})
            e_.update(domain=d, index=i, ids=ours[d][i], evalwin_match=dumps_match[f"{d}:{i}"])
            for k in ("loss", "coverage_mass", "coverage_count", "reads_per_layer", "held_experts"):
                e_.setdefault(k, {})
        del ours

        run = {"job": os.environ.get("JOB_ID"), "restart": int(os.environ.get("RESTART_COUNT", "0")), "node": os.uname().nodename, "gpu": out["gpu"], "apply": []}
        if store_check and "store_precheck" not in g4:  # the untouched weights quantize to exactly the shipped bytes
            g4["store_precheck"] = {s: check_store(s, pristine=True) for s in ("int4_experts", "int8_ngram")}
        prev = probe_logits()
        for s in G4_WEIGHT_STAGES:
            r_ = apply(s)
            cur = probe_logits()
            r_["probe_logits_max_abs_change"] = float((cur - prev).abs().max())
            if not r_["probe_logits_max_abs_change"] > 0:
                print(f"G4_FAIL stage {s}: the forward did not change (the replaced tensors are not the ones it reads)", flush=True)
                sys.exit(9)
            prev = cur
            if store_check and s in ("int4_experts", "int8_ngram"):
                r_["store_check_max_abs"] = max(v["max_abs"] for v in check_store(s, pristine=False).values())
            run["apply"].append({"stage": s, **r_})
        del prev, cur
        gp.setdefault("runs", []).append(run)
        save()

        tdir = os.environ.get("G4P_TRACE")  # the smoke: walk traces of layers 0 and NL-1, first batch of the first domain
        stop = os.environ.get("G4P_STOP_AFTER")  # "key/domain": the smoke's restart test, exit 0 after that save
        tokdir = STEM + "_tokloss"  # every window's per-token losses, float32 (n, SEQ-1) per config and domain
        os.makedirs(tokdir, exist_ok=True)
        v = VARS[0]
        for key, cell in [("int8_resident", None)] + [(cell_key(c), c) for c in GRID]:
            unit = gp.setdefault("ref", {}) if cell is None else gp.setdefault("configs", {}).setdefault(key, {})
            if unit.get("done"):
                continue
            if cell is not None:
                m, W, cap = cell[0], cell[1], int(cell[2][1:])
                P = int(cell[3][1:]) if len(cell) > 3 else None
                unit.update(cell=list(cell), var=NAME[v], arch=v[0], lag=v[1], m=m, W=W, cap=cap, prefix=P)
            doms = unit.setdefault("domains", {})
            for name, data in EVALS.items():
                if doms.get(name, {}).get("done"):
                    continue
                t0 = time.time()
                if cell is None:
                    ctx["rule"] = "orig"
                else:
                    ctx["rule"], ctx["var"], ctx["m"], ctx["W"], ctx["Wu"], ctx["cap"], ctx["pfx"] = "route", v, m, W, None, cap, P
                    ctx["acc"] = {"cov": [], "reads": [], "held": []}
                trace = {"dir": tdir, "key": key, "layers": {0, NL - 1}} if tdir and cell is not None and name == next(iter(EVALS)) else None
                tok_, ps = nll_tok(data, pos=cell is not None, trace=trace)
                ctx["rule"], ctx["pfx"] = "orig", None
                r = g4p_loss_stats(tok_)
                if cell is not None:
                    rr = gp["ref"]["domains"][name]
                    r.update(delta_vs_int8_resident=r["loss"] - rr["loss"], delta_ge400_vs_int8_resident=r["loss_ge400"] - rr["loss_ge400"],
                             delta_bucket64_vs_int8_resident=[x_ - y_ for x_, y_ in zip(r["loss_bucket64"], rr["loss_bucket64"])])
                    a = ctx["acc"]
                    per_layer = lambda key_: [float(np.mean(a[key_][L::NL])) for L in range(NL)]  # noqa: E731
                    rd = float(np.mean(a["reads"]))
                    r.update(coverage=float(np.mean(a["cov"])), reads_per_layer=rd, held_experts=float(np.sum(per_layer("held"))),
                             evicted_per_token=float(np.sum([np.mean(a["evicted"][L::NL]) for L in range(NL)])), coverage_by_layer=per_layer("cov"),
                             **({"mb_per_token_int4": rd * NL * smeta["record_bytes"] / 1e6} if smeta else {}))
                    r["pos"] = g4p_pos_stats(ps)
                for d, i in DUMP:
                    if d == name:
                        e_ = dumps[f"{d}:{i}"]
                        e_["loss"][key] = r5(tok_[i]) + [None]  # position SEQ-1 has no next token
                        if ps is not None:
                            e_["coverage_mass"][key] = r5(ps["cov_num"][i] / np.maximum(ps["cov_den"][i], 1e-30))
                            e_["coverage_count"][key] = r5(ps["cov_cnt"][i] / NL)
                            e_["reads_per_layer"][key] = r5(ps["reads"][i] / NL)
                            e_["held_experts"][key] = r5(ps["held"][i])
                npy = os.path.join(tokdir, f"{key.replace(':', '_')}__{name}.npy")
                with open(npy + ".tmp", "wb") as fh:
                    np.save(fh, tok_.astype(np.float32))
                os.replace(npy + ".tmp", npy)
                r.update(s=round(time.time() - t0), job=os.environ.get("JOB_ID"), node=os.uname().nodename, tokloss_npy=npy, done=True)
                doms[name] = r
                summary = {"key": key, "domain": name, **{k: round(r[k], 5) for k in ("loss", "loss_ge400", "delta_vs_int8_resident", "delta_ge400_vs_int8_resident", "coverage", "reads_per_layer") if k in r}, "s": r["s"]}
                bad = None
                if cell is None and exp_ref is not None and abs(r["loss"] - exp_ref[name]) > tol_ref:
                    bad, code = "int8_resident does not reproduce G4's losses", 11
                elif cell is not None and key == exp_cell and exp_rt is not None and abs(r["loss"] - exp_rt[name]) > tol_rt:
                    bad, code = f"{key} does not reproduce G4's routed losses", 12
                if bad:
                    r.update(done=False, mismatch=True, expected=(exp_ref if cell is None else exp_rt)[name])
                    save()
                    print(f"G4P_FAIL {bad}: " + json.dumps({**summary, "expected": r["expected"]}), flush=True)
                    sys.exit(code)
                save()
                print("G4P_DOMAIN " + json.dumps(summary), flush=True)
                if stop == f"{key}/{name}":
                    print("G4P_STOP_AFTER", stop, flush=True)
                    sys.exit(0)
            unit["done"] = all(doms.get(n, {}).get("done") for n in EVALS)
            save()
        gp["total_s_last_run"] = round(time.time() - t00)
        save()
        print("G4P_DONE " + json.dumps({"out": OUT, "ref": {n: round(gp["ref"]["domains"][n]["loss"], 5) for n in EVALS},
                                        "configs": {k: {n: [round(c_["domains"][n]["loss"], 5), round(c_["domains"][n]["loss_ge400"], 5)] for n in EVALS} for k, c_ in gp["configs"].items()}}), flush=True)

    if G4P:
        return g4p()

    todo = [s for s in G4_STAGES if not st.get(s, {}).get("done")]
    print("G4_RESUME " + json.dumps({"done": [s for s in G4_STAGES if s not in todo], "todo": todo}), flush=True)
    if not todo:
        print("G4_DONE (nothing left)", OUT, flush=True)
        return
    if store_check and "store_precheck" not in g4:  # the untouched weights quantize to exactly the shipped bytes
        g4["store_precheck"] = {s: check_store(s, pristine=True) for s in ("int4_experts", "int8_ngram")}
        save()
    first = G4_STAGES.index(todo[0])
    reapplied = []
    for s in G4_WEIGHT_STAGES:  # a resumed run: the weights of the finished stages, again
        if G4_STAGES.index(s) < first:
            a_ = apply(s)
            reapplied.append({"stage": s, **a_})
            if store_check and s in ("int4_experts", "int8_ngram"):
                check_store(s, pristine=False)
    if reapplied:
        g4.setdefault("reapplied", []).append({"restart": int(os.environ.get("RESTART_COUNT", "0")), "job": os.environ.get("JOB_ID"), "stages": reapplied})
    for s in todo:
        t0, rec = time.time(), {"stage": s, "node": os.uname().nodename, "job": os.environ.get("JOB_ID"), "gpu": out["gpu"]}
        if s in G4_WEIGHT_STAGES:
            before = probe_logits()
            rec["apply"] = apply(s)
            after = probe_logits()
            rec["probe_logits_max_abs_change"] = float((after - before).abs().max())
            del before, after
            if not rec["probe_logits_max_abs_change"] > 0:
                print(f"G4_FAIL stage {s}: the forward did not change (the replaced tensors are not the ones it reads)", flush=True)
                sys.exit(9)
            if store_check and s in ("int4_experts", "int8_ngram"):
                rec["store_check"] = check_store(s, pristine=False)
        ref = st.get("bf16", {}).get("loss")
        if s == "routed":
            ref_q = st["int8_resident"]["loss"]
            rec["results"] = []
            for v in VARS:
                cell = GRID[0]
                m, W = cell[0], cell[1]
                third = cell[2] if len(cell) > 2 else None
                cap = int(third[1:]) if isinstance(third, str) else None
                Wu = third if cap is None else None
                r = {"var": NAME[v], "arch": v[0], "lag": v[1], "m": m, "W": W, "Wu": Wu, "cap": cap}
                for name, data in EVALS.items():
                    ctx["rule"], ctx["var"], ctx["m"], ctx["W"], ctx["Wu"], ctx["cap"] = "route", v, m, W, Wu, cap
                    ctx["acc"] = {"cov": [], "reads": [], "held": []}
                    loss = nll(data)
                    a = ctx["acc"]
                    per_layer = lambda key: [float(np.mean(a[key][L::NL])) for L in range(NL)]  # noqa: E731
                    rd = float(np.mean(a["reads"]))
                    r[name] = {"loss": loss, "delta_vs_bf16": loss - ref[name], "delta_vs_int8_resident": loss - ref_q[name], "coverage": float(np.mean(a["cov"])), "reads_per_layer": rd,
                               "mb_per_token": rd * NL * MB, **({"mb_per_token_int4": rd * NL * smeta["record_bytes"] / 1e6} if smeta else {}),
                               "held_experts": float(np.sum(per_layer("held"))), "coverage_by_layer": per_layer("cov"),
                               **({"evicted_per_token": float(np.sum([np.mean(a["evicted"][L::NL]) for L in range(NL)]))} if a.get("evicted") else {})}
                ctx["rule"] = "orig"
                rec["results"].append(r)
            r0 = rec["results"][0]
            rec["loss"] = {n: r0[n]["loss"] for n in EVALS}
        else:
            ctx["rule"] = "orig"
            rec["loss"] = {k: nll(v) for k, v in EVALS.items()}
        rec["delta_vs_bf16"] = {k: rec["loss"][k] - (ref or rec["loss"])[k] for k in EVALS}
        if s == "bf16" and expect:
            rec["expected"] = expect
            rec["diff_vs_expected"] = {k: rec["loss"][k] - expect[k] for k in expect}
            if any(abs(d) > float(os.environ.get("G4_REF_TOL", "1e-3")) for d in rec["diff_vs_expected"].values()):
                rec["mismatch"] = True
                st[s] = rec
                save()
                print("G4_FAIL bf16 does not reproduce the released losses: " + json.dumps({"loss": rec["loss"], "expected": expect, "diff": rec["diff_vs_expected"]}), flush=True)
                sys.exit(6)
        rec["s"] = round(time.time() - t0)
        rec["done"] = True
        st[s] = rec
        save()
        print("G4_STAGE " + json.dumps({k: v for k, v in rec.items() if k != "results"} | ({"results": [{n: ({k: round(x, 4) for k, x in r_[n].items() if k != "coverage_by_layer"} if isinstance(r_[n], dict) else r_[n]) for n in r_} for r_ in rec.get("results", [])]} if s == "routed" else {})), flush=True)
        if stop_after == s:
            print("G4_STOP_AFTER", s, flush=True)
            sys.exit(0)
    out["g4"]["total_s_last_run"] = round(time.time() - t00)
    save()
    print("G4_DONE", OUT, flush=True)


if QUANT:
    run_g4()
    sys.exit(0)

assert not QUANT
ctx["rule"] = "orig"
if "ref" not in out:
    out["ref"] = {k: nll(v) for k, v in EVALS.items()}
    save()
print(json.dumps({"ref": out["ref"], "s": round(time.time() - t00)}), flush=True)

# ---- training (skipped when this configuration's routers are already in the repository)
steps = len(TRAIN) // BATCH
KEPT = VARS if not SMOKE else [v for v in VARS if v[0] == "linear"][:1]  # the smoke run pushes one small router to test the path
if not SMOKE and pull_routers(VARS):
    print("routers loaded from the repository; training skipped", flush=True)
else:
    opt = torch.optim.AdamW(ROUT.parameters(), lr=LR, weight_decay=0.0)
    start = pull_ckpt() if CKPT_EVERY else 0  # Adam moments restart after a resume
    t0 = time.time()
    for step in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = LR * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        x = TRAIN[step * BATCH : (step + 1) * BATCH].to(IN_DEV)
        ctx["rule"], ctx["agree"], ctx["loss"] = "train", {n: [] for n in NAME.values()}, 0.0
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.model(input_ids=x, use_cache=False)  # the decoder only (no logits: a 30B release's LM head output is 2.5 GB at this batch); every router's gradient is accumulated inside the block forwards
        loss = ctx["loss"]
        opt.step()
        if (step + 1) % max(1, steps // 20) == 0 or step + 1 == steps:
            rec = {"step": step + 1, "tokens": (step + 1) * BATCH * SEQ, "kl_sum": float(loss), f"top{K}_recall": {n: round(float(np.mean(a)), 4) for n, a in ctx["agree"].items()},
                   "tok_per_s": round((step + 1 - start) * BATCH * SEQ / (time.time() - t0))}
            out["curve"].append(rec)
            print(json.dumps(rec), flush=True)
            save()
        if step + 1 - start in (10, 50, 200):  # the rate early, before the first curve point
            print(json.dumps({"step": step + 1, f"top{K}_recall": {n: round(float(np.mean(a)), 4) for n, a in ctx["agree"].items()}, "tok_per_s": round((step + 1 - start) * BATCH * SEQ / (time.time() - t0)), "eta_h": round((steps - step - 1) * BATCH * SEQ / max(1, (step + 1 - start) * BATCH * SEQ / (time.time() - t0)) / 3600, 2)}), flush=True)
        if CKPT_EVERY and (step + 1) % CKPT_EVERY == 0 and step + 1 < steps:
            push_ckpt(step + 1)
    if OFFLOAD:  # one GPU holds everything: drop Adam's state and the gradients (~7 GB) before the evaluation's 248k-vocab logits
        del opt
        ROUT.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    push_routers(KEPT)
    if SMOKE:
        assert pull_routers(KEPT), "a router that was just pushed could not be read back"

# ---- closed-loop evaluation
done = {(r["var"], r["m"], r["W"], r.get("Wu"), r.get("cap")) for r in out["results"]}
for v in VARS:
    for cell in (GRID if v[0] == "mlp" else GRID[:1]):
        m, W = cell[0], cell[1]
        third = cell[2] if len(cell) > 2 else None
        cap = int(third[1:]) if isinstance(third, str) else None
        Wu = third if cap is None else None
        if (NAME[v], m, W, Wu, cap) in done:
            continue
        t0 = time.time()
        r = {"var": NAME[v], "arch": v[0], "lag": v[1], "m": m, "W": W, "Wu": Wu, "cap": cap}
        for name, data in EVALS.items():
            ctx["rule"], ctx["var"], ctx["m"], ctx["W"], ctx["Wu"], ctx["cap"] = "route", v, m, W, Wu, cap
            ctx["acc"] = {"cov": [], "reads": [], "held": []}
            loss = nll(data)
            a = ctx["acc"]
            # entries are appended layer by layer within each batch
            per_layer = lambda key: [float(np.mean(a[key][L::NL])) for L in range(NL)]  # noqa: E731
            r[name] = {"delta": loss - out["ref"][name], "coverage": float(np.mean(a["cov"])), "reads_per_layer": float(np.mean(a["reads"])),
                       "mb_per_token": float(np.mean(a["reads"])) * NL * MB, "held_experts": float(np.sum(per_layer("held"))), "coverage_by_layer": per_layer("cov"),
                       **({"evicted_per_token": float(np.sum([np.mean(a["evicted"][L::NL]) for L in range(NL)]))} if a.get("evicted") else {})}
        ctx["rule"] = "orig"
        r["s"] = round(time.time() - t0)
        out["results"].append(r)
        print(json.dumps({"var": r["var"], "m": m, "W": W, "Wu": Wu, "cap": cap, **{n: {k: round(x, 4) for k, x in r[n].items() if k != "coverage_by_layer"} for n in EVALS}, "s": r["s"]}), flush=True)
        save()
out["total_s"] = round(time.time() - t00)
save()
print("FLASH_ROUTER3_DONE", OUT, flush=True)
