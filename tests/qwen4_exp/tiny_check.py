"""dmeng on the tiny random Qwen3.8-Flash-Next (tests/qwen4_exp/make_tiny.py) or Qwen4-35B-A3B (tests/qwen4_moe/make_tiny.py,
run through tests/qwen4_moe/tiny_check.py) against an independent reference: transformers' own PyTorch model of the
release (Qwen4ExpForCausalLM; for Qwen4-35B-A3B Qwen4MoeForCausalLM where the installed transformers has it (5.26 and
later), else Qwen4ExpForCausalLM on the same config with its model_type strings set to qwen4_exp: transformers'
modular_qwen4_moe.py makes the Qwen4Moe classes subclasses of the Qwen4Exp ones without an override), float32, CPU, given
exactly the weights the engine computes with: the store's 4- or 8-bit expert records dequantised (code x scale + bias; FP8
records: e4m3 x the block's scale, fp32), the n-gram rows as stored (int8 code x fp16 scale; FP8 rows: bf16(e4m3 x the
table's scale), transformers' FP8Embedding), and every in-memory matrix the engine holds at 8 bits as its codes dequantised (read from the engine's own
derived resident file); every other weight as released (bf16 widened). Teacher-forced over random tokens with the n-gram
EOS inside (the hash's EOS rule), 40 tokens (the QSA budget of 16 crossed: the indexer's selection runs) and 300.

  TINY=<OUT of make_tiny.py> python tests/qwen4_exp/tiny_check.py      (python: numpy, torch, transformers)
  (DMENG_BIN, DMSERVE_BIN override the binaries, TINY_OUT the output folder)

  A. the exact reference path, dmeng --prec f32 (fp32 activations, fp32 K / V / indexer keys, scalar kernels) vs the
     reference: max |logit diff| <= 1e-4 x max |logit|, every argmax equal
  B. the speed path (I16 activations, the default; F16 and I8 too) vs the reference: argmax agreement and |diff| (info)
  C. exact mode is exact: the I16 logits identical, bit for bit, at every expert budget (all held; slots for a few
     steps, with evictions and re-reads), with 1 or 5 compute threads, with the trained routers naming (the manifest's
     default: Flash-Next's mlp_k4, lag 4, derived in place from routers_k4.npz; Qwen4-35B-A3B's linear_k2), with run-ahead, with the oracle replaying the routing at leads 1, 2, 4 and one
     token, with the frequency eviction instead of the keep-score, with a cross-token router (random weights in the engine
     file Xtok reads, the last layer naming the next token's first layers: the machinery is the core's, any family's),
     and in fast mode while every expert is held
  D. fast mode (approx:drop) runs at a budget that drops picks: argmax agreement with exact (info)
  E. the batched prefill: dmserve's prefill check (1,100 tokens: many sub-chunks, the sparse attention far past its
     budget, state captured mid-span) equal to single steps bit for bit (logits, fixed state, KV, greedy continuation),
     on the CPU and with the GPU's share of the projections and the experts; dmeng's generated ids equal with the
     batched and the token-by-token prompt
  F. the prefix cache's checkpoints (dmserve --check-ckpt) and a state saved and restored into a fresh one (dmeng
     --state-check), bit for bit / the same ids
  G. a model from the FP8 release (make_tiny.py EXPERT_FORMAT=fp8) only: the engine's dequantised expert weights
     (fp8b_check --dump: the decode kernel with one-hot inputs) equal numpy's dequantisation of the release's tensors bit for
     bit; the n-gram rows as the engine reads them (fp8b_check --ngram: fp8_rows_bf16, the code ng_row runs) equal
     transformers' FP8Embedding on the release's table and scale, bit for bit, every row
  H. the light copies (store_lite/, fast mode's mix rule) only: approx:mix with every missing pick read in full
     bit-identical to exact; at the check's 0.05 GB cache the counters add up (full + light + left out = top-k per layer) and the light
     copies are read and computed (as tests/qwen3_5_moe/tiny_check.py D)
  I. a folder with the 4-bit n-gram rows (ngram4/, convert.py NGRAM4=1) and a store of codes not from the min/max rule
     (store_c3/: make_tiny.py C3_FIXTURE=1, the min/max codes moved by one step at random, as a calibrated quantiser's
     differ) only, both the folder's own files (make_tiny.py TINY_VARIANTS_MAIN=1, so A-F above ran on them):
     I1 every 4-bit row as the engine reads it (fp8b_check --ngram4: aff4_row, the code ng_row runs) equal to numpy's
        code * scale + bias, bit for bit; I2 the rows equal numpy's own min/max quantisation of the release's bf16 table
        (scale, bias and codes); I3 the profile selections: a copy of the folder whose own files are the int8 rows and
        store/, declaring ngram4/ and store_c3/ as variants the mac profile selects: --profile mac gives logits identical
        to the folder's (A-F's), --profile none the int8 / min-max ones (different), and with the variants' files absent
        --profile mac falls back to the copy's own files (identical to --profile none); I4 check.py validates store_c3/
        structurally (--quantizer c3) and its min/max mode rejects it (by design), and passes store/ either way
  J. a manifest declaring resident.mixed_rule (Qwen4-35B-A3B) only: the mixed in-memory file resident_q4m, J1 made from
     resident.safetensors (ms_derive resident --mixed) and from the 8-bit and 4-bit files (ms_derive resident-mixed),
     byte for byte the same; J2 its matrices the rule names at 8 bits with resident_q8's bytes, every other one at 4 bits
     with resident_q4's, every other tensor resident_q8's, cfg resident_keep_8bit the rule's list; J3 dmeng --prec f32
     with it (--resident) against the reference given its matrices at their own precisions (40 and 300 tokens; the
     4-bit file the same way, 40 tokens): max |logit diff| <= 1e-4 x max |logit|, every argmax equal; J4 its logits differ
     from the 8-bit and the 4-bit files'
"""
import glob, json, os, subprocess, sys, tempfile

os.environ.setdefault("USE_HUB_KERNELS", "0")  # transformers from 5.26: its own torch code, never a downloaded kernel

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TINY = os.environ.get("TINY") or os.environ["FLASH_TINY"]
REL, MOD = os.path.join(TINY, "release"), os.path.join(TINY, "model")
BIN = os.environ.get("DMENG_BIN", os.path.join(REPO, "build", "dmeng"))
SRV = os.environ.get("DMSERVE_BIN", os.path.join(REPO, "build", "dmserve"))
OUT = os.environ.get("TINY_OUT", os.path.join(REPO, "build", "tests", "qwen4_exp"))
os.makedirs(OUT, exist_ok=True)
TMP = tempfile.mkdtemp()
FAMILY = json.load(open(os.path.join(MOD, "config.json")))["model_type"]
cfg = json.load(open(os.path.join(MOD, "config.json")))["text_config"]
MAN = json.load(open(os.path.join(MOD, "moved-store.json")))
RID = next(r["id"] for r in MAN["routers"] if r["default"])  # the default router set: its engine file names experts below
V, NL, NE, K = cfg["vocab_size"], cfg["num_hidden_layers"], cfg["num_experts"], cfg["num_experts_per_tok"]
lines, fails, res = [], [], {}


def say(s):
    print(s, flush=True)
    lines.append(s)


def dmeng(ids, *flags, name="run", n_out=None):
    ip, lp = os.path.join(TMP, name + ".ids"), os.path.join(TMP, name + ".f32")
    open(ip, "w").write(",".join(map(str, ids)))
    cmd = [BIN, "--model", MOD, "--profile", "none", "--teacher", ip, "--dump-logits", lp, "--threads", "4", "--readers", "2", "--mem", "plain",
           "--res-mem", "plain", "--cache-gb", "0.05", *flags]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"dmeng failed: {' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return np.fromfile(lp, dtype=np.float32).reshape(len(ids), V), json.loads(r.stdout.strip().splitlines()[-1])


def compare(name, got, want, tol, rel=False):
    d = np.abs(got - want)
    lim = tol * (float(np.abs(want).max()) if rel else 1.0) if tol is not None else None
    agree = int((got.argmax(1) == want.argmax(1)).sum())
    ok = lim is None or (float(d.max()) <= lim and agree == len(got))
    res[name] = {"max_abs_diff": float(d.max()), "argmax_agree": agree, "positions": len(got), "limit": lim, "pass": ok}
    tag = "PASS" if ok and lim is not None else ("INFO" if lim is None else "FAIL")
    say(f"{tag}  {name:86s} max|diff| {d.max():.2e} (limit {'-' if lim is None else f'{lim:.1e}'})  argmax {agree}/{len(got)}  max|logit| {np.abs(want).max():.2f}")
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------------------------------------------- the reference
rng = np.random.default_rng(1)
EOS = cfg["eos_token_id"] if not isinstance(cfg["eos_token_id"], list) else cfg["eos_token_id"][0]
ids40 = [int(t) for t in rng.integers(10, V, 40)]
ids40[13] = ids40[27] = EOS
ids300 = [int(t) for t in rng.integers(10, V, 300)]
for p in (5, 6, 100, 201):
    ids300[p] = EOS
base40, info = dmeng(ids40, name="base40")  # (also derives the engine's resident file on first use)
resf = sorted(glob.glob(os.path.join(MOD, ".dmeng", "resident_q8.dmres1.*.bin")))[-1]


def dmres(path):
    with open(path, "rb") as f:
        first = f.readline().decode().split()
        hdr = int(first[1])
        head = f.read(hdr - f.tell()).decode().splitlines()
        tab = {}
        for line in head:
            p = line.split()
            if p and p[0] == "t":
                tab[p[1]] = (p[2], int(p[3]), int(p[4]), [int(x) for x in p[6:6 + int(p[5])]])
        return hdr, tab


def deq(codes, s, b, bits):
    R = codes.shape[0]
    if bits == 4:
        c = np.empty((R, codes.shape[1] * 2), dtype=np.uint8)
        c[:, 0::2], c[:, 1::2] = codes & 15, codes >> 4
    else:
        c = codes
    C = c.shape[1]
    w = c.reshape(R, C // 64, 64).astype(np.float32) * s.astype(np.float32)[:, :, None] + b.astype(np.float32)[:, :, None]
    return w.reshape(R, C)


META = json.load(open(os.path.join(MOD, "store", "meta.json")))
FP8 = META.get("format") == "fp8_b128"  # a model from the FP8 release (records and n-gram rows as released)
NGM = json.load(open(os.path.join(MOD, "ngram", "meta.json")))
NG_FP8 = NGM.get("precision") == "fp8_e4m3_rows"
NGX = MAN["extras"]["ngram"]  # the rows the engine reads (the manifest's table: ngram/, or ngram4/ in a variants folder)
NG_FILES = [NGX["files"].format(P=q) for q in range(NGX["parts"])]
NG_AFF4 = NGX.get("precision") == "aff4_row_ngram"
LAYER_FILE = MAN["experts"]["layer_file"]  # the records the engine reads (store/, or store_c3/ in a variants folder)


def aff4_rows(rows):
    """4-bit n-gram rows [n, 4 + dim / 2] (uint8) -> fp32 [n, dim]: code * scale + bias (fp16 scale and bias per row)"""
    s4, b4 = rows[:, 0:2].copy().view(np.float16).astype(np.float32), rows[:, 2:4].copy().view(np.float16).astype(np.float32)
    c = np.empty((rows.shape[0], (rows.shape[1] - 4) * 2), dtype=np.uint8)
    c[:, 0::2], c[:, 1::2] = rows[:, 4:] & 15, rows[:, 4:] >> 4
    return c.astype(np.float32) * s4 + b4
SW, SDT = (4, np.float32) if META.get("scale_dtype") == "float32" else (2, np.uint16)
E4M3 = np.zeros(256, dtype=np.float32)  # E4M3 (e4m3fn) by its definition: sign, 4 exponent bits (bias 7), 3 mantissa bits
for _b in range(256):
    _x = (_b & 7) / 8.0 * 2.0 ** -6 if (_b >> 3) & 15 == 0 else (1 + (_b & 7) / 8.0) * 2.0 ** (((_b >> 3) & 15) - 7)
    E4M3[_b] = np.nan if (_b & 0x7F) == 0x7F else (-_x if _b >> 7 else _x)


def deq_fp8(codes, sb):
    """E4M3 codes [r, c] (uint8) x block scales [r/128, c/128] (bf16 bits as uint16, or float32) -> fp32 (transformers'
    fine-grained FP8: weight x weight_scale_inv)"""
    sc = sb if sb.dtype == np.float32 else (sb.astype(np.uint32) << 16).view(np.float32)
    return E4M3[codes] * np.repeat(np.repeat(sc, 128, 0), 128, 1)


def fp8_embedding(rows, scale):
    """the FP8 n-gram rows [n, dim] (uint8) as transformers' FP8Embedding computes them: rows.to(bf16) * weight_scale (bf16),
    widened to fp32"""
    from transformers.integrations.finegrained_fp8 import FP8Embedding

    e = FP8Embedding(rows.shape[0], rows.shape[1])
    e.weight = torch.nn.Parameter(torch.from_numpy(rows.copy()).view(torch.float8_e4m3fn), requires_grad=False)
    e.weight_scale = torch.nn.Parameter(torch.tensor([scale], dtype=torch.bfloat16), requires_grad=False)
    with torch.no_grad():
        out = e(torch.arange(rows.shape[0]))
    assert out.dtype == torch.bfloat16, out.dtype
    return out.float().numpy()


hdr, tab = dmres(resf)
raw = np.fromfile(resf, dtype=np.uint8)


def tensor(n):
    dt, off, nb, shp = tab[n]
    a = raw[hdr + off: hdr + off + nb]
    return a.view({"u8": np.uint8, "f16": np.float16, "f32": np.float32, "bf16": np.uint16, "i64": np.int64}[dt]).reshape(shp)


def hf_name(n):
    if n == "head":
        return "lm_head.weight"
    if n.startswith("fhc_"):
        return "model.hyper_connection_mixer." + {"fhc_d": "input_mix_weight_down", "fhc_u": "input_mix_weight_up"}[n] + ".weight"
    L, k = n.split(".", 1)
    lin = cfg["layer_types"][int(L)] == "linear_attention"
    m = {"ahc_d": "attn_hyper_connection.input_mix_weight_down", "ahc_u": "attn_hyper_connection.input_mix_weight_up",
         "ahc_i": "attn_hyper_connection.block_inject_weight", "mhc_d": "mlp_hyper_connection.input_mix_weight_down",
         "mhc_u": "mlp_hyper_connection.input_mix_weight_up", "mhc_i": "mlp_hyper_connection.block_inject_weight",
         "qkv": "linear_attn.in_proj_qkv", "z": "linear_attn.in_proj_z", "a": "linear_attn.in_proj_a", "b": "linear_attn.in_proj_b",
         "o": "linear_attn.out_proj" if lin else "self_attn.o_proj", "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
         "ix": "self_attn.indexer.index_qk_proj", "sg": "mlp.shared_expert.gate_proj", "su": "mlp.shared_expert.up_proj",
         "sd": "mlp.shared_expert.down_proj", "shgate": "mlp.shared_expert_gate", "router": "mlp.gate", "pk": "ple.key_proj", "pv": "ple.value_proj"}[k]
    return f"model.layers.{L}.{m}.weight"


TIES = [0]


REF_NAME = "Qwen4ExpForCausalLM"


def ref_model():
    """transformers' class of the release and its modeling module; the folder to load (the release, or for Qwen4-35B-A3B
    on a transformers without Qwen4Moe a copy of its config with the qwen4_exp model_type strings, the shards linked)"""
    global REF_NAME
    if FAMILY == "qwen4_moe":
        try:
            from transformers import Qwen4MoeForCausalLM
            from transformers.models.qwen4_moe import modeling_qwen4_moe as Q
            REF_NAME = "Qwen4MoeForCausalLM"
            return Qwen4MoeForCausalLM, Q, "Qwen4Moe", REL
        except ImportError:
            alias = os.path.join(TMP, "release_as_qwen4_exp")
            if not os.path.exists(alias):
                os.makedirs(alias)
                for f in os.listdir(REL):
                    if f != "config.json":
                        os.symlink(os.path.join(REL, f), os.path.join(alias, f))
                c = json.load(open(os.path.join(REL, "config.json")))
                c["model_type"], c["text_config"]["model_type"] = "qwen4_exp", "qwen4_exp_text"
                c["vision_config"]["model_type"] = "qwen4_exp"
                json.dump(c, open(os.path.join(alias, "config.json"), "w"))
            REF_NAME = "Qwen4ExpForCausalLM (this transformers has no Qwen4MoeForCausalLM; the release's config as qwen4_exp)"
    from transformers import Qwen4ExpForCausalLM
    from transformers.models.qwen4_exp import modeling_qwen4_exp as Q
    return Qwen4ExpForCausalLM, Q, "Qwen4Exp", REL if FAMILY == "qwen4_exp" else os.path.join(TMP, "release_as_qwen4_exp")


def stable_indexer():
    """The indexer's block choice with equal scores broken toward the earlier block, the engine's rule (blocks whose heads
    all score below zero tie at 0 after the relu; the release leaves the order of equal scores unspecified, and torch's
    topk takes the later one): torch.topk inside the indexer only, as a stable descending sort. Ties at the cut counted."""
    _, Q, pre, _ = ref_model()
    cls = getattr(Q, pre + "TextQSAIndexer")
    fwd = cls.forward
    if getattr(fwd, "_stable", False):
        return

    def forward(self, *a, **kw):
        orig = torch.Tensor.topk

        def topk(x, k, dim=-1, *aa, **kk):
            v, i = torch.sort(-x, dim=dim, stable=True)
            if k < x.shape[dim] and bool((-v.narrow(dim, k - 1, 1) == -v.narrow(dim, k, 1)).any()):
                TIES[0] += 1
            return torch.return_types.topk((-v.narrow(dim, 0, k), i.narrow(dim, 0, k)))

        torch.Tensor.topk = topk
        try:
            return fwd(self, *a, **kw)
        finally:
            torch.Tensor.topk = orig

    forward._stable = True
    cls.forward = forward


def reference(q8, res_path=None):
    """q8: every in-memory matrix as the engine's 8-bit codes (its derived resident file), else as released (bf16);
    res_path: every affine matrix of that in-memory file instead, at its own precision (NAME.q 8 bits, NAME.q4 4 bits)"""
    import warnings

    warnings.filterwarnings("ignore")
    cls, _, _, src = ref_model()
    stable_indexer()

    m, li = cls.from_pretrained(src, dtype=torch.float32, output_loading_info=True)
    assert not any(v for v in li.values()), li
    sd = m.state_dict()
    meta = json.load(open(os.path.join(MOD, "store", "meta.json")))
    REC, (I, H), BITS = meta["record_bytes"], meta["shapes"]["gate_proj"], meta.get("bits", 4)
    with torch.no_grad():
        for L in range(NL):  # the store's expert records
            recs = np.fromfile(os.path.join(MOD, LAYER_FILE.format(L=L)), dtype=np.uint8).reshape(NE, REC)
            mats = {}
            for kind in ("gate_proj", "up_proj", "down_proj"):
                r, c = meta["shapes"][kind]
                if FP8:  # e4m3 x the block's scale (fp32)
                    o, so = meta["offsets"][kind], meta["scale_offsets"][kind]
                    mats[kind] = np.stack([deq_fp8(recs[e, o: o + r * c].reshape(r, c), recs[e, so: so + (r // 128) * (c // 128) * SW].view(SDT).reshape(r // 128, c // 128))
                                           for e in range(NE)])
                    continue
                o, so, bo = meta["offsets"][kind], meta["scale_offsets"][kind], meta["bias_offsets"][kind]
                cb = r * c * BITS // 8
                mats[kind] = np.stack([deq(recs[e, o: o + cb].reshape(r, cb // r), recs[e, so: so + r * c // 32].view(np.float16).reshape(r, c // 64),
                                           recs[e, bo: bo + r * c // 32].view(np.float16).reshape(r, c // 64), BITS) for e in range(NE)])
            sd[f"model.layers.{L}.mlp.experts.gate_up_proj"].copy_(torch.from_numpy(np.concatenate([mats["gate_proj"], mats["up_proj"]], axis=1)))
            sd[f"model.layers.{L}.mlp.experts.down_proj"].copy_(torch.from_numpy(mats["down_proj"]))
        ngm = json.load(open(os.path.join(MOD, "ngram", "meta.json")))  # the n-gram rows as stored
        rows = np.concatenate([np.fromfile(os.path.join(MOD, f), dtype=np.uint8).reshape(-1, NGX["bytes_per_row"]) for f in NG_FILES])
        if NG_AFF4:  # code * scale + bias
            table = aff4_rows(rows)
        elif NG_FP8:  # bf16(e4m3 x the table's bf16 scale): transformers' FP8Embedding in the release's dtype
            table = fp8_embedding(rows, ngm["scale"])
        else:
            table = rows[:, 2:].view(np.int8).astype(np.float32) * rows[:, :2].copy().view(np.float16).astype(np.float32)
        key = [k for k in sd if k.endswith("ngram_embedding.weight")][0]
        sd[key].copy_(torch.from_numpy(table))
        n8 = 0
        if q8 and res_path is None:  # the engine's 8-bit matrices, dequantised
            for n in tab:
                if n.endswith(".q"):
                    base = n[:-2]
                    sd[hf_name(base)].copy_(torch.from_numpy(deq(tensor(n), tensor(base + ".s"), tensor(base + ".b"), 8)))
                    n8 += 1
        elif res_path is not None:  # another in-memory file's matrices (8- and 4-bit), dequantised
            rh, rt = dmres(res_path)
            rr = np.fromfile(res_path, dtype=np.uint8)

            def rtensor(n):
                dt, off, nb, shp = rt[n]
                return rr[rh + off: rh + off + nb].view({"u8": np.uint8, "f16": np.float16}[dt]).reshape(shp)
            for n in rt:
                for sfx, bits in ((".q", 8), (".q4", 4)):
                    if n.endswith(sfx):
                        base = n[: -len(sfx)]
                        sd[hf_name(base)].copy_(torch.from_numpy(deq(rtensor(n), rtensor(base + ".s"), rtensor(base + ".b"), bits)))
                        n8 += 1
    m.eval()
    return m, n8


def ref_logits(m, ids):
    with torch.no_grad():
        return m(torch.tensor([ids]), use_cache=False).logits[0].float().numpy()


say("== A. the exact reference path vs transformers' model with the engine's weights")
m8, n8 = reference(True)
say(f"      reference: transformers {REF_NAME}, float32; {n8} matrices at the engine's 8-bit codes, experts and n-gram rows from the store")
r40, r300 = ref_logits(m8, ids40), ref_logits(m8, ids300)
HAS_MTP = os.path.exists(os.path.join(MOD, "mtp.safetensors")) and any(d.get("id") == "mtp_q8" for d in MAN.get("derived", []))
DEPTHS = 3


def mtp_reference(m, ids, drafts):
    """The MTP layer as sglang's qwen4_exp_mtp.py (Qwen4ExpForCausalLMMTP, main, 2026-12) computes it, from transformers'
    own modules: at position p, x_s = fc_embedding(norm_e(embed(ids[p + 1]))) + fc_hidden(norm_h(h_p)_s), norm_h one
    RMSNorm over every stream's values (GemmaRMSNorm(hc * hidden)), h_p the main model's streams before its final mixer;
    one QSA decoder layer with hyper-connections and its MoE (the main layers' class, layer type full attention, no PLE),
    the MTP's final mixer, the model's output head. A chain feeds the layer's own output streams with the drafted token
    at the next position. Weights: the release's mtp.* (bf16), every matrix the engine holds at 8 or 4 bits replaced by
    its codes dequantised (the engine's draft-head file), the model's head as the engine's 8-bit codes (m has them).
    Returns logits [positions][DEPTHS][V] for the positions p < len(ids) - 1 (depth k chained on drafts[p][k - 1])."""
    import copy
    from safetensors.torch import load_file
    _, Q, pre, _ = ref_model()
    rel = load_file(os.path.join(MOD, "mtp.safetensors"))
    tcfg = copy.deepcopy(m.config)
    full = next(t for t in tcfg.layer_types if t != "linear_attention")
    tcfg.num_hidden_layers, tcfg.layer_types, tcfg.ple_layer_ids = 1, [full], []
    mt = getattr(Q, pre + "TextModel")(tcfg).float().eval()
    mt.config.hc_count = 1  # (forward repeats its input to the streams: these inputs are the streams already)
    H, N = cfg["hidden_size"], cfg["hidden_size"] * cfg["hc_count"]
    RMS = getattr(Q, pre + "TextRMSNorm")
    ne, nh = RMS(H, eps=cfg["rms_norm_eps"]), RMS(N, eps=cfg["rms_norm_eps"])
    fce, fch = torch.nn.Linear(H, H, bias=False), torch.nn.Linear(H, H, bias=False)
    sd = mt.state_dict()
    with torch.no_grad():
        for k, v in rel.items():
            if k.startswith("mtp.layers.0.") or k.startswith("mtp.hyper_connection_mixer."):
                sd[k[4:]].copy_(v.float())
        ne.weight.copy_(rel["mtp.pre_fc_norm_embedding.weight"].float())
        nh.weight.copy_(rel["mtp.pre_fc_norm_hidden.weight"].float())
        fce.weight.copy_(rel["mtp.fc_embedding.weight"].float())
        fch.weight.copy_(rel["mtp.fc_hidden.weight"].float())
        mf = sorted(glob.glob(os.path.join(MOD, ".dmeng", "mtp_q8.dmres1.*.bin")))[-1]
        mh, mtab = dmres(mf)
        mraw = np.fromfile(mf, dtype=np.uint8)

        def mtensor(n):
            dt, off, nb, shp = mtab[n]
            return mraw[mh + off: mh + off + nb].view({"u8": np.uint8, "f16": np.float16, "f32": np.float32, "bf16": np.uint16}[dt]).reshape(shp)

        names = {"m.fce": fce.weight, "m.fch": fch.weight, "m.q": "layers.0.self_attn.q_proj.weight", "m.k": "layers.0.self_attn.k_proj.weight",
                 "m.v": "layers.0.self_attn.v_proj.weight", "m.o": "layers.0.self_attn.o_proj.weight", "m.ix": "layers.0.self_attn.indexer.index_qk_proj.weight",
                 "m.sg": "layers.0.mlp.shared_expert.gate_proj.weight", "m.su": "layers.0.mlp.shared_expert.up_proj.weight",
                 "m.sd": "layers.0.mlp.shared_expert.down_proj.weight", "m.shgate": "layers.0.mlp.shared_expert_gate.weight"}
        for a2, b2 in (("ahc", "layers.0.attn_hyper_connection"), ("mhc", "layers.0.mlp_hyper_connection"), ("fhc", "hyper_connection_mixer")):
            names.update({f"m.{a2}_d": f"{b2}.input_mix_weight_down.weight", f"m.{a2}_u": f"{b2}.input_mix_weight_up.weight", f"m.{a2}_i": f"{b2}.block_inject_weight.weight"})
        nq = 0
        for n, tgt in names.items():
            for sfx, bits in ((".q", 8), (".q4", 4)):
                if n + sfx in mtab:
                    w = torch.from_numpy(deq(mtensor(n + sfx), mtensor(n + ".s"), mtensor(n + ".b"), bits))
                    (tgt if isinstance(tgt, torch.Tensor) else sd[tgt]).copy_(w)
                    nq += 1
        I = cfg["moe_intermediate_size"]
        gu, dn = sd["layers.0.mlp.experts.gate_up_proj"], sd["layers.0.mlp.experts.down_proj"]
        for e in range(gu.shape[0]):
            g = [torch.from_numpy(deq(mtensor(f"m.e.{e}.{x}.q4"), mtensor(f"m.e.{e}.{x}.s"), mtensor(f"m.e.{e}.{x}.b"), 4)) for x in "gud"]
            gu[e, :I].copy_(g[0])
            gu[e, I:].copy_(g[1])
            dn[e].copy_(g[2])
            nq += 3
        cap = {}
        hk = m.model.hyper_connection_mixer.register_forward_pre_hook(lambda mod, args: cap.__setitem__("h", args[0].detach().clone()))
        m(torch.tensor([ids]), use_cache=False)
        hk.remove()
        h = cap["h"][0]  # [T, N] the main model's streams before its final mixer
        emb = m.model.embed_tokens.weight

        def run(xs):  # xs [T, N] -> (layer output streams [T, N], logits [T, V])
            got = {}
            hk2 = mt.hyper_connection_mixer.register_forward_pre_hook(lambda mod, args: got.__setitem__("o", args[0].detach().clone()))
            out = mt(inputs_embeds=xs[None], use_cache=False).last_hidden_state[0]
            hk2.remove()
            return got["o"][0], m.lm_head(out)

        def fuse(tok, hh):
            fe = fce(ne(emb[tok]))
            return (fe[None] + fch(nh(hh).view(cfg["hc_count"], H))).reshape(N)

        T = len(ids) - 1
        xs = torch.stack([fuse(ids[p + 1], h[p]) for p in range(T)])
        o1, l1 = run(xs)
        out = np.zeros((T, DEPTHS, l1.shape[-1]), dtype=np.float32)
        out[:, 0] = l1.numpy()
        for p in range(T):
            chain, o_prev = [x for x in xs[: p + 1]], o1[p]
            for k in range(1, DEPTHS):
                chain.append(fuse(int(drafts[p][k - 1]), o_prev))
                ok, lk = run(torch.stack(chain))
                out[p, k] = lk[-1].numpy()
                o_prev = ok[-1]
    return out, nq


if HAS_MTP:  # the draft head (Qwen4's MTP layer) against the reference, on the main model's streams of the 40 ids
    dd = os.path.join(TMP, "draft.bin")
    _, _ = dmeng(ids40, "--prec", "f32", "--draft-dump", dd, "--draft-dump-depths", str(DEPTHS), name="fdd")
    rec_sz = 4 + 4 * DEPTHS + 4 * DEPTHS * V
    raw_d = np.fromfile(dd, dtype=np.uint8).reshape(-1, rec_sz)
    eng_drafts = raw_d[:, 4: 4 + 4 * DEPTHS].copy().view(np.int32)
    eng_lg = raw_d[:, 4 + 4 * DEPTHS:].copy().view(np.float32).reshape(-1, DEPTHS, V)
    ref_mtp, nq_mtp = mtp_reference(m8, ids40, eng_drafts)
    say(f"      the draft head's reference: sglang's qwen4_exp_mtp.py on transformers' modules, {nq_mtp} matrices at the engine's 8- or 4-bit codes")
    for k in range(DEPTHS):
        compare(f"A2 draft head (MTP) depth {k + 1}, f32 path, {len(eng_lg)} positions (chained on the engine's drafts)", eng_lg[:, k], ref_mtp[:, k], 1e-4, rel=True)

    def every5(*extra):
        f = os.path.join(TMP, "draft5.bin")
        dmeng(ids40, "--prec", "f32", "--draft-dump", f, "--draft-dump-depths", str(DEPTHS), "--draft-dump-every", "5", *extra, name="fd5")
        r = np.fromfile(f, dtype=np.uint8).reshape(-1, rec_sz)
        return r[:, :4].copy().view(np.int32)[:, 0], r[:, 4 + 4 * DEPTHS:].copy().view(np.float32).reshape(-1, DEPTHS, V)
    p5, l5 = every5()
    compare(f"A2 draft head depth 1 every 5th position (the others fed as committed positions: K, V and indexer key only), {len(p5)} positions",
            l5[:, 0], ref_mtp[p5, 0], 1e-4, rel=True)
    p5f, l5f = every5("--model-opt", "mtp_kv_only=0")
    compare("A2 draft head every 5th position: committed positions fed through the whole layer = K, V and indexer key only (every depth, bits)",
            l5f.reshape(-1, V), l5.reshape(-1, V), 0.0)
del m8
say(f"      the indexer's block choice had a tie at its cut {TIES[0]} times (broken toward the earlier block on both sides)")
f40, _ = dmeng(ids40, "--prec", "f32", name="f40")
compare("A f32 reference path, 40 tokens", f40, r40, 1e-4, rel=True)
f300, _ = dmeng(ids300, "--prec", "f32", name="f300")
compare("A f32 reference path, 300 tokens (the indexer's top 4 of up to 75 blocks)", f300, r300, 1e-4, rel=True)
say("== B. the speed path vs the reference (info)")
compare("B i16 (default), 40 tokens", base40, r40, None)
i300, _ = dmeng(ids300, name="i300")
compare("B i16, 300 tokens", i300, r300, None)
for p in ("f16", "i8"):
    g, _ = dmeng(ids40, "--prec", p, name="b" + p)
    compare(f"B {p}, 40 tokens", g, r40, None)
m32, _ = reference(False)
compare("B (info) the 8-bit resident's own cost: reference with 8-bit vs bf16 matrices, 40 tokens", r40, ref_logits(m32, ids40), None)
del m32

say("== C. exact mode: identical logits whatever the cache, routers, run-ahead, threads and timing")
rec = os.path.join(TMP, "rec.bin")
base, _ = dmeng(ids300, "--record", rec, name="c0")
router = sorted(glob.glob(os.path.join(MOD, ".dmeng", f"router.{RID}.q8.*.bin")))
if not router:  # the engine derives it on first use with the profile; here explicitly
    subprocess.run([os.path.join(os.path.dirname(BIN), "ms_derive"), "router", MOD, RID], check=True, capture_output=True)
    router = sorted(glob.glob(os.path.join(MOD, ".dmeng", f"router.{RID}.q8.*.bin")))
REC0 = json.load(open(os.path.join(MOD, "store", "meta.json")))["record_bytes"]
# 34 slots for 8 layers x 10 (8) picks: evictions and re-reads every token (Flash-Next's tiny: 0.004 GB); 104 for a token
FEW_GB, TOK_GB = ("0.004", "0.012") if FAMILY == "qwen4_exp" else (f"{34 * REC0 / 1e9:.6f}", f"{104 * REC0 / 1e9:.6f}")
FEW = ["--cache-gb", FEW_GB]
for nm, fl in (("few slots", FEW), ("few slots, 5 threads", FEW + ["--threads", "5"]), ("1 thread", ["--threads", "1"]),
               (f"few slots, routers {RID} (lag {next(r['lag'] for r in MAN['routers'] if r['default'])}) naming 10", FEW + ["--routers", router[0], "--m", "10"]),
               ("few slots, routers, confidence rule", FEW + ["--routers", router[0], "--rt-tau", "0.5", "--rt-cand", "16"]),
               ("few slots, run-ahead 10", FEW + ["--run-ahead", "10"]),
               ("few slots, routers + run-ahead", FEW + ["--routers", router[0], "--m", "10", "--run-ahead", "10"]),
               ("few slots, frequency eviction", FEW + ["--evict", "freq"]),
               ("fast mode with every missing pick read on the spot (read rule 0)", FEW + ["--mode", "approx:drop:w=0"])):
    g, info = dmeng(ids300, *fl, name="c1")
    compare(f"C {nm} (reads {info.get('reads', '?')})", g, base, 0.0)
for lead in ("1", "2", "4", "token"):  # a whole token of names (80 pins) needs more slots than FEW
    g, _ = dmeng(ids300, *(FEW if lead != "token" else ["--cache-gb", TOK_GB]), "--prefetch", "oracle", "--oracle", rec, "--lead", lead, name="c2")
    compare(f"C {'few' if lead != 'token' else '104'} slots, oracle replay at lead {lead}", g, base, 0.0)
def write_xtok(path, src, targets, hid=64, seed=9):
    """a random cross-token router file as Xtok::load reads it (DMENGRES1, kind ink_xtok; python/derive/inkling2_loop_xtok.py
    writes the trained ones): per target a, a.pre [NE + hid, 2H] (8-bit affine g64), a.b_pre, a.m2 [NE, hid], a.m2_b"""
    rg = np.random.default_rng(seed)
    H = cfg["hidden_size"]
    tab, blob = [], bytearray()

    def add(name, arr, dt):
        b = np.ascontiguousarray(arr).tobytes()
        tab.append((name, dt, len(blob), len(b), arr.shape))
        blob.extend(b)
        blob.extend(b"\0" * (-len(blob) % 16384))

    def q8(name, w):
        R, C = w.shape
        g = w.reshape(R, C // 64, 64)
        lo, hi = g.min(-1), g.max(-1)
        sc, bi = ((hi - lo) / 255).astype(np.float16), lo.astype(np.float16)
        q = np.clip(np.round((g - bi.astype(np.float32)[..., None]) / np.where(sc > 0, sc, 1).astype(np.float32)[..., None]), 0, 255).astype(np.uint8)
        add(name + ".q", q.reshape(R, C), "u8")
        add(name + ".s", sc, "f16")
        add(name + ".b", bi, "f16")

    for a in targets:
        q8(f"{a}.pre", (rg.standard_normal((NE + hid, 2 * H)) / np.sqrt(2 * H)).astype(np.float32))
        add(f"{a}.b_pre", (0.1 * rg.standard_normal(NE + hid)).astype(np.float32), "f32")
        q8(f"{a}.m2", (rg.standard_normal((NE, hid)) / np.sqrt(hid)).astype(np.float32))
        add(f"{a}.m2_b", (0.1 * rg.standard_normal(NE)).astype(np.float32), "f32")
    cfgl = [("kind", "ink_xtok"), ("source_app", src), ("targets", ",".join(map(str, targets))), ("apps", NL), ("hidden", H),
            ("experts", NE), ("hidden_mlp", hid), ("bits", 8)]
    lines = [f"cfg {k} {v}" for k, v in cfgl] + [f"t {n} {d} {o} {nb} {len(sh)} {' '.join(map(str, sh))}" for n, d, o, nb, sh in tab] + ["end"]
    RES = 1 << 20
    head = f"DMENGRES1 {RES}\n".encode() + ("\n".join(lines) + "\n").encode()
    with open(path, "wb") as f:
        f.write(head + b"\0" * (RES - len(head)) + bytes(blob))


xt = os.path.join(TMP, "xtok.dmr")
write_xtok(xt, NL - 1, [0, 1, 2])
g, info = dmeng(ids300, *FEW, "--xtok", xt, "--xtok-tau", "0.1", name="cx")
xs = info.get("routers") or {}  # the hook's statistics (Xtok::stats_json)
compare(f"C few slots, a cross-token router naming layers 0-2 of the next token from layer {NL - 1} (reads {info.get('reads', '?')}, "
        f"{xs.get('named_per_token', 0):.1f} names per token)", g, base, 0.0)
if not (xs.get("source_step") == NL - 1 and xs.get("named_per_token", 0) > 0):
    fails.append("C cross-token router named nothing")
    say(f"FAIL  C the cross-token router did not run: {json.dumps(xs)[:300]}")

say("== D. fast mode at a budget that drops picks (info)")
g, info = dmeng(ids300, *FEW, "--mode", "fast", name="d1")
compare(f"D fast mode, few slots (released weight left out per token {info['approx']['weight_left_out_per_token_mean']:.3f})", g, base, None)
g, info = dmeng(ids300, *FEW, "--mode", "fast", "--routers", router[0], "--m", "10", "--run-ahead", "10", name="d2")
compare(f"D fast mode, few slots, routers + run-ahead (left out per token {info['approx']['weight_left_out_per_token_mean']:.3f})", g, base, None)

say("== E. the batched prefill equals single steps, bit for bit")
ip = os.path.join(TMP, "ids1100.txt")
rng2 = np.random.default_rng(11)
long_ids = [int(t) for t in rng2.integers(10, V, 1100)]
for p in range(0, 1100, 97):
    long_ids[p] = EOS
open(ip, "w").write(",".join(map(str, long_ids)))
for nm, extra in (("CPU", []), ("CPU, sub-chunks of 64", ["--chunk", "64"]), ("GPU share 0.4 / 0.4", ["--gpu-frac", "0.4", "--gpu-experts", "0.4"]),
                  ("few slots, union in batches", ["--cache-gb", FEW_GB])):
    cmd = [SRV, "--model", MOD, "--profile", "none", "--cache-gb", "0.05", "--mem", "plain", "--ctx", "2048", "--chunk", "256", "--span", "8192",
           "--check", ip, "--gen", "16", "--threads", "4", "--readers", "2", *extra]
    # DMENG_QSA_PAR_MIN: the single steps score the indexer's blocks on the pool from 16 blocks (the prefill scores them
    # serially per position): the same bits either way
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "DMENG_QSA_PAR_MIN": "16"})
    try:
        js = json.loads(r.stdout.strip().splitlines()[-1])
        ok = js["logit_bits_differ"] == 0 and js["fixed_state_bytes_differ"] == 0 and js["kv_bytes_differ"] == 0 and js["greedy_identical"]
    except Exception:
        js, ok = {"error": (r.stdout + r.stderr)[-1500:]}, False
    say(f"{'PASS' if ok else 'FAIL'}  E dmserve --check, 1,100 tokens, {nm}: " + json.dumps({k: js.get(k) for k in ("logit_bits_differ", "fixed_state_bytes_differ", "kv_bytes_differ", "greedy_identical", "error") if k in js}))
    if not ok:
        fails.append("E " + nm)
gen = {}
for nm, extra in (("batched", ["--prefill-chunk", "64"]), ("token by token", ["--prefill-chunk", "1"])):
    op = os.path.join(TMP, f"gen_{nm[:3]}.ids")
    r = subprocess.run([BIN, "--model", MOD, "--profile", "none", "--prompt-file", ip, "--n", "32", "--out-ids", op, "--threads", "4", "--readers", "2",
                        "--mem", "plain", "--res-mem", "plain", "--cache-gb", "0.05", "--ctx", "2048", *extra], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-2000:])
    gen[nm] = open(op).read().strip()
ok = gen["batched"] == gen["token by token"]
say(f"{'PASS' if ok else 'FAIL'}  E dmeng: 32 generated ids after a 1,100-token prompt, batched prefill == token by token")
if not ok:
    fails.append("E dmeng ids")

say("== F. the prefix cache and the saved state")
ck = os.path.join(TMP, "ck.txt")
rng3 = np.random.default_rng(5)
open(ck, "w").write(",".join(str(int(t)) for t in rng3.integers(1, V, 1200)))
r = subprocess.run([SRV, "--model", MOD, "--profile", "none", "--cache-gb", "0.05", "--mem", "plain", "--ctx", "2048", "--chunk", "128", "--span", "8192",
                    "--ckpt-every", "256", "--ckpt-gb", "0", "--check-ckpt", ck, "--gen", "8", "--threads", "4", "--readers", "2"], capture_output=True, text=True)
try:
    js = json.loads(r.stdout.strip().splitlines()[-1])
    ok = bool(js["passed"])
    rows = ", ".join(f"{k} {js[k]['source']} reused {js[k]['reused']}" for k in ("long", "identical", "diverging"))
except Exception:
    ok, rows = False, (r.stdout + r.stderr)[-800:]
say(f"{'PASS' if ok else 'FAIL'}  F dmserve --check-ckpt (a long request, the same again, one diverging at 60%; each equal to a cold computation bit for bit): {rows}")
if not ok:
    fails.append("F check-ckpt")
for pc in ("1", "64"):
    r = subprocess.run([BIN, "--model", MOD, "--profile", "none", "--prompt-file", ip, "--n", "24", "--state-check", "--prefill-chunk", pc, "--threads", "4",
                        "--readers", "2", "--mem", "plain", "--res-mem", "plain", "--cache-gb", "0.05", "--ctx", "2048"], capture_output=True, text=True)
    sc = json.loads(r.stdout.strip().splitlines()[-1]).get("state_check", {}) if r.returncode == 0 else {}
    ok = sc.get("same_ids") is True
    say(f"{'PASS' if ok else 'FAIL'}  F dmeng --state-check after a 1,100-token prompt ({'batched' if pc != '1' else 'token by token'}): the fixed and positional "
        f"state saved, restored into a fresh state (the pooled index keys rebuilt from the raw keys), the same {24} ids ({sc})")
    if not ok:
        fails.append("F state-check " + pc)

if FP8:
    say("== G. FP8 records and n-gram rows: the engine's dequantisation vs the release's tensors (bit for bit)")
    from safetensors import safe_open

    RF8 = os.path.join(TINY, "release_fp8")
    chk = os.path.join(os.path.dirname(BIN), "fp8b_check")
    rel = {}
    for f in sorted(glob.glob(os.path.join(RF8, "*.safetensors"))):
        h = safe_open(f, framework="pt")
        rel.update({k: h for k in h.keys()})
    nbad, ntot = 0, 0
    for L, e in ((0, 0), (0, 7), (NL // 2, NE // 2), (NL - 1, NE - 1)):
        for kind in ("gate_proj", "up_proj", "down_proj"):
            key = f"model.language_model.layers.{L}.mlp.experts.{e}.{kind}"
            codes = rel[key + ".weight"].get_tensor(key + ".weight").view(torch.uint8).numpy()
            st = rel[key + ".weight_scale_inv"].get_tensor(key + ".weight_scale_inv")
            sb = st.float().numpy() if st.dtype == torch.float32 else st.view(torch.int16).numpy().view(np.uint16)
            r, c = META["shapes"][kind]
            out = os.path.join(TMP, "deq.f32")
            rr = subprocess.run([chk, "--dump", os.path.join(MOD, "store", f"layer_{L:02d}.bin"), str(META["record_bytes"]), str(e),
                                 str(META["offsets"][kind]), str(META["scale_offsets"][kind]), str(r), str(c), out,
                                 "f32" if META["scale_dtype"] == "float32" else "bf16"], capture_output=True, text=True)
            if rr.returncode:
                say("FAIL  G fp8b_check --dump: " + (rr.stdout + rr.stderr)[-300:])
                fails.append("G dump")
                break
            got, want = np.fromfile(out, dtype=np.float32).reshape(r, c), deq_fp8(codes, sb)
            nbad += int(((got.view(np.uint32) != want.view(np.uint32)) & ~((got == 0) & (want == 0))).sum())
            ntot += got.size
    ok = nbad == 0 and ntot > 0
    res["G fp8 dequantised expert weights"] = {"differ": nbad, "elements": ntot, "pass": ok}
    say(f"{'PASS' if ok else 'FAIL'}  G fp8 expert weights, 12 matrices of 4 records, the engine's decode kernel vs numpy on the release's tensors: {nbad} of {ntot} differ")
    if not ok:
        fails.append("G fp8 expert weights")
    if NG_FP8:  # every stored row, as the engine reads it, against FP8Embedding on the release's own table and scale
        sk = [k for k in rel if k.endswith("ngram_embedding.weight_scale")]
        shards = sorted((k for k in rel if ".ngram_embedding.shard_" in k), key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]))
        table = torch.cat([rel[k].get_tensor(k) for k in shards]).view(torch.uint8).numpy()
        scale_t = rel[sk[0]].get_tensor(sk[0])
        want = fp8_embedding(table, float(scale_t.float().item()))
        got = []
        for f in NGM["files"]:
            out = os.path.join(TMP, "ng.f32")
            rr = subprocess.run([chk, "--ngram", os.path.join(MOD, f), str(NGM["dim"]), repr(NGM["scale"]), out], capture_output=True, text=True)
            if rr.returncode:
                say("FAIL  G fp8b_check --ngram: " + (rr.stdout + rr.stderr)[-300:])
                fails.append("G ngram dump")
                break
            got.append(np.fromfile(out, dtype=np.float32).reshape(-1, NGM["dim"]))
        got = np.concatenate(got) if got else np.zeros((0, NGM["dim"]), np.float32)
        same_scale = int(scale_t.view(torch.int16).item()) & 0xFFFF == NGM["scale_bf16_bits"]
        nb = int((got.view(np.uint32) != want.view(np.uint32)).sum()) if got.shape == want.shape else -1
        ok = nb == 0 and same_scale and got.size > 0
        res["G fp8 n-gram rows"] = {"differ": nb, "rows": int(got.shape[0]), "scale_bits_equal": same_scale, "pass": ok}
        say(f"{'PASS' if ok else 'FAIL'}  G fp8 n-gram rows, all {got.shape[0]} as the engine reads them vs FP8Embedding on the release's table: "
            f"{nb} of {got.size} values differ; scale bits equal {same_scale}")
        if not ok:
            fails.append("G fp8 n-gram rows")

if os.path.exists(os.path.join(MOD, "store_lite", "meta.json")):
    say("== H. fast mode's mix rule (light copies: store_lite/, python/convert/qwen3_5_moe/lite.py)")
    ex300, _ = dmeng(ids300, name="mix_exact")
    g, _ = dmeng(ids300, "--mode", f"approx:mix:k8={K}", name="mix_allfull")
    ok = bool((g.view(np.uint32) == ex300.view(np.uint32)).all())
    res["H1 mix, every pick in full == exact"] = {"pass": ok}
    say(f"{'PASS' if ok else 'FAIL'}  H1 approx:mix:k8={K} (every missing pick read in full): logits bit-identical to exact over 300 positions")
    if not ok:
        fails.append("H1")
    rref = os.path.join(TMP, "exact.nll")
    subprocess.run([BIN, "--model", MOD, "--profile", "none", "--teacher", os.path.join(TMP, "mix_exact.ids"), "--threads", "4", "--readers", "2",
                    "--mem", "plain", "--res-mem", "plain", "--cache-gb", "0.05", "--nll-out", rref], capture_output=True, text=True, check=True)
    for name, flags in (("mix", ["--mode", "approx:mix"]), ("mix w=0.05 w8=0.15 k8=2", ["--mode", "approx:mix:w=0.05:w8=0.15:k8=2"]),
                        ("mix + router names", ["--mode", "approx:mix", "--routers", router[0], "--m", str(K)])):
        g, gj = dmeng(ids300, *flags, "--ref-nll", rref, name="mix_" + name.replace(" ", "_").replace("=", ""))
        mx = gj["approx"].get("mix", {})
        tot = mx.get("picks_full_per_token", 0) + mx.get("picks_lite_per_token", 0) + mx.get("picks_left_out_per_token", 0)
        ok = bool(mx) and abs(tot - K * NL) < 1e-3 * K * NL and mx["picks_lite_per_token"] > 0 and mx["mb_lite_per_token"] > 0 and mx["on"]
        if name == "mix + router names":
            ok = ok and mx["lite_names_issued_per_token"] > 0
        res[f"H2 {name}"] = {"pass": ok, "top1_agree": gj.get("top1_agree"), "nll_delta": gj.get("nll_delta"), "mix": mx}
        say(f"{'PASS' if ok else 'FAIL'}  H2 {name:24s} per token: picks full {mx.get('picks_full_per_token', 0):.2f} light {mx.get('picks_lite_per_token', 0):.2f} "
            f"left out {mx.get('picks_left_out_per_token', 0):.2f} (sum {tot:.2f} = {K} x {NL}); MB light {mx.get('mb_lite_per_token', 0):.3f}; "
            f"light names {mx.get('lite_names_issued_per_token', 0):.2f}; top-1 agreement with exact {gj.get('top1_agree', float('nan')):.3f}, "
            f"NLL delta {gj.get('nll_delta', float('nan')):+.4f}")
        if not ok:
            fails.append("H2 " + name)

if NG_AFF4 or os.path.exists(os.path.join(MOD, "store_c3", "meta.json")):
    say("== I. the 4-bit n-gram rows (ngram4/) and a store of codes not from the min/max rule (store_c3/)")
    from safetensors import safe_open

    chk = os.path.join(os.path.dirname(BIN), "fp8b_check")
    N4 = json.load(open(os.path.join(MOD, "ngram4", "meta.json")))
    want4 = np.concatenate([np.fromfile(os.path.join(MOD, f), dtype=np.uint8).reshape(-1, N4["bytes_per_row"]) for f in N4["files"]])
    got, err1 = [], None
    for f in N4["files"]:  # I1: the engine's reading of every row
        out = os.path.join(TMP, "ng4.f32")
        rr = subprocess.run([chk, "--ngram4", os.path.join(MOD, f), str(N4["dim"]), out], capture_output=True, text=True)
        if rr.returncode:
            err1 = (rr.stdout + rr.stderr)[-300:]
            break
        got.append(np.fromfile(out, dtype=np.float32).reshape(-1, N4["dim"]))
    ref4 = aff4_rows(want4)
    got = np.concatenate(got) if got and not err1 else np.zeros((0, N4["dim"]), np.float32)
    nb = int((got.view(np.uint32) != ref4.view(np.uint32)).sum()) if got.shape == ref4.shape else -1
    ok = nb == 0 and got.size > 0
    res["I1 4-bit n-gram rows, engine vs numpy"] = {"differ": nb, "rows": int(got.shape[0]), "pass": ok}
    say(f"{'PASS' if ok else 'FAIL'}  I1 4-bit n-gram rows, all {got.shape[0]} as the engine reads them (aff4_row) vs numpy's code * scale + bias: "
        f"{nb} of {got.size} values differ{'; ' + err1 if err1 else ''}")
    if not ok:
        fails.append("I1")
    relh = {}  # I2: numpy's own quantisation of the release's bf16 table
    for f in sorted(glob.glob(os.path.join(REL, "*.safetensors"))):
        h = safe_open(f, framework="pt")
        relh.update({k: h for k in h.keys()})
    shards = sorted((k for k in relh if ".ngram_embedding.shard_" in k), key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]))
    x = torch.cat([relh[k].get_tensor(k) for k in shards]).float().numpy()
    lo, hi = x.min(1), x.max(1)
    s16, b16 = ((hi - lo) / np.float32(15)).astype(np.float16), lo.astype(np.float16)
    sf, bf = s16.astype(np.float32), b16.astype(np.float32)
    q = np.clip(np.round((x - bf[:, None]) / np.where(sf > 0, sf, 1)[:, None]), 0, 15)
    q = np.where((sf > 0)[:, None], q, 0).astype(np.uint8)
    mine = np.empty_like(want4)
    mine[:, 0:2], mine[:, 2:4] = s16.view(np.uint8).reshape(-1, 2), b16.view(np.uint8).reshape(-1, 2)
    mine[:, 4:] = q[:, 0::2] | (q[:, 1::2] << 4)
    nb2 = int((mine != want4).sum()) if mine.shape == want4.shape else -1
    rel4 = float(np.sqrt(((ref4 - x) ** 2).sum() / (x ** 2).sum()))
    ok = nb2 == 0
    res["I2 4-bit rows vs numpy's quantisation of the release"] = {"bytes_differ": nb2, "rel_rms_vs_bf16": rel4, "pass": ok}
    say(f"{'PASS' if ok else 'FAIL'}  I2 the 4-bit rows vs numpy's min/max quantisation of the release's bf16 table ({x.shape[0]} rows): {nb2} bytes differ; "
        f"rel RMS against bf16 {rel4 * 100:.2f}%")
    if not ok:
        fails.append("I2")

    # I3: the profile selections, on a copy whose own files are the int8 rows and store/ (the derived files made anew there)
    def folder_copy(name, with_variants):
        F = os.path.join(TMP, name)
        os.makedirs(F)
        for e in os.listdir(MOD):
            if e in ("moved-store.json", ".dmeng") or (not with_variants and e in ("ngram4", "store_c3")):
                continue
            os.symlink(os.path.abspath(os.path.join(MOD, e)), os.path.join(F, e))
        m2 = json.loads(json.dumps(MAN))
        for k in ("variants", "quantizer"):
            m2["experts"].pop(k, None)
        m2["experts"].update({"layer_file": "store/layer_{L:02d}.bin", "quantizer": "minmax", "variants": {
            "c3": {"layer_file": "store_c3/layer_{L:02d}.bin", "format": m2["experts"]["layer_format"], "quantizer": "c3", "meta": "store_c3/meta.json"}}})
        v4 = {k: NGX[k] for k in ("files", "precision", "bytes_per_row", "parts", "rows", "rows_per_part", "dim")}
        m2["extras"]["ngram"].update({"files": "ngram/part_{P:02d}.bin", "precision": "int8_row_ngram", "bytes_per_row": NGM["bytes_per_row"], "variants": {"aff4": v4}})
        m2["profiles"]["mac"]["ngram"] = "aff4"
        m2["profiles"]["mac"].setdefault("experts", {})["variant"] = "c3"
        for p in MAN["parts"]:  # the copy's variant files: parts like the others (the copy without them: parts absent from the folder)
            if p["path"].startswith(("ngram4/", "store_c3/")):
                p2 = next(q for q in m2["parts"] if q["path"] == p["path"])
                p2["optional"] = True
        for d in m2["derived"]:
            d["sha256"] = None  # (the copy's in-memory file has the int8 table's cfg lines: derived again, unchecked)
        json.dump(m2, open(os.path.join(F, "moved-store.json"), "w"), indent=1)
        return F

    def run_logits(model, profile, name, extra=()):
        ip, lp = os.path.join(TMP, name + ".ids"), os.path.join(TMP, name + ".f32")
        open(ip, "w").write(",".join(map(str, ids40)))
        r = subprocess.run([BIN, "--model", model, "--profile", profile, "--teacher", ip, "--dump-logits", lp, "--threads", "4", "--readers", "2",
                            "--mem", "plain", "--res-mem", "plain", "--cache-gb", "0.05", "--mode", "exact", *extra], capture_output=True, text=True)
        if r.returncode:
            return None, (r.stdout + r.stderr)[-600:]
        return np.fromfile(lp, dtype=np.float32).reshape(len(ids40), V), r.stderr

    CP, CN = folder_copy("variants_copy", True), folder_copy("variants_absent", False)
    own, _ = run_logits(MOD, "none", "i3_own")
    sel, e_sel = run_logits(CP, "mac", "i3_mac")
    nosel, e_no = run_logits(CP, "none", "i3_none")
    fb, e_fb = run_logits(CN, "mac", "i3_fallback")
    same = lambda u, w: u is not None and w is not None and bool((u.view(np.uint32) == w.view(np.uint32)).all())
    ok_sel = same(sel, own) and "experts from store_c3/" in (e_sel or "") and "n-gram rows from ngram4/" in (e_sel or "")
    ok_diff = nosel is not None and own is not None and not same(nosel, own)
    ok_fb = same(fb, nosel) and "absent" in (e_fb or "")
    for name, ok, why in (("I3 --profile mac selecting ngram4/ and store_c3/ == the folder's own (logits bit for bit)", ok_sel, e_sel),
                          ("I3 --profile none on the copy (int8 rows, min/max store) differs from them", ok_diff, e_no),
                          ("I3 the variants' files absent: --profile mac falls back to the copy's own files (== --profile none)", ok_fb, e_fb)):
        res[name] = {"pass": ok}
        say(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f": {(why or '')[-400:]}"))
        if not ok:
            fails.append(name.split(" ")[0] + " " + name.split(" ")[1])
    cp = os.path.join(REPO, "python", "convert", "qwen4_exp", "check.py")  # I4: the store checks

    def check_py(*args):
        r = subprocess.run([sys.executable, cp, "--out", MOD, "--release", REL, *args], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    rc_c3, o_c3 = check_py("--store", "store_c3", "--expert", "3", "--layer", str(NL - 1), "--all-layers")
    rc_mm, o_mm = check_py("--store", "store_c3", "--quantizer", "minmax", "--expert", "3", "--layer", str(NL - 1))
    rc_s, o_s = check_py("--store", "store", "--expert", "3", "--layer", str(NL - 1))
    rc_ss, o_ss = check_py("--store", "store", "--quantizer", "c3", "--expert", "3", "--layer", str(NL - 1))
    for name, ok, out in (("I4 check.py store_c3/, its meta.json's quantizer (c3): the structural check passes", rc_c3 == 0, o_c3),
                          ("I4 check.py store_c3/ --quantizer minmax: rejected (codes differ from min/max, by design)", rc_mm == 1 and "differs from the independent quantisation" in o_mm, o_mm),
                          ("I4 check.py store/ (min/max, codes re-derived) passes", rc_s == 0, o_s),
                          ("I4 check.py store/ --quantizer c3 (structural) passes", rc_ss == 0, o_ss)):
        res[name] = {"pass": ok}
        say(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else ": " + out[-600:]))
        if not ok:
            fails.append(name[:2] + " " + name.split(" ")[2])
    for line in o_c3.splitlines():
        if "rel RMS err vs bf16" in line:
            say("      " + line.strip())

MIX = (MAN.get("resident") or {}).get("mixed_rule")
if MIX:  # J. the mixed in-memory file (resident_q4m), where the manifest declares its rule
    say("== J. the mixed in-memory file (resident_q4m): resident.mixed_rule's matrices at 8 bits, the rest at 4")
    KEEP = MIX["keep_8bit"]
    MSD = os.path.join(os.path.dirname(BIN), "ms_derive")
    h12 = os.path.basename(resf).split(".")[2]
    q4f, qa, qb = (os.path.join(TMP, f"{x}.dmres1.{h12}.bin") for x in ("resident_q4", "resident_q4m", "mixed_from_files"))
    runs = [subprocess.run(c, capture_output=True, text=True) for c in ([MSD, "resident", MOD, "--mixed", "--out", qa],
                                                                       [MSD, "resident", MOD, "--bits", "4", "--out", q4f],
                                                                       [MSD, "resident-mixed", MOD, "--q8", resf, "--q4", q4f, "--out", qb])]
    made = all(r.returncode == 0 for r in runs)
    ok = made and open(qa, "rb").read() == open(qb, "rb").read()
    name = "J1 ms_derive resident --mixed (from resident.safetensors) == ms_derive resident-mixed (from the 8-bit and 4-bit files), byte for byte"
    res[name] = {"pass": ok}
    say(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else ": " + "".join(r.stdout[-300:] + r.stderr[-300:] for r in runs)))
    if not ok:
        fails.append("J1")
    if made:
        def keep8(n):
            return any(n == e or n.endswith("." + e) for e in KEEP)
        files = {}
        for k, f in (("mix", qa), ("q8", resf), ("q4", q4f)):
            hh, tt = dmres(f)
            files[k] = (hh, tt, np.fromfile(f, dtype=np.uint8))
        with open(qa, "rb") as f:
            head = f.read(1 << 20).split(b"\0")[0].decode().splitlines()
        cfgm = dict(l.split(" ", 2)[1:] for l in head if l.startswith("cfg "))

        def tb(k, n):
            hh, tt, rr = files[k]
            dt, off, nb, shp = tt[n]
            return rr[hh + off: hh + off + nb]
        nk = n4 = 0
        bad = []
        for n in files["mix"][1]:
            base, _, sfx = n.rpartition(".")
            if sfx == "q":
                nk += 1
                if not keep8(base):
                    bad.append(f"{base} at 8 bits, not named by the rule")
            elif sfx == "q4":
                n4 += 1
                if keep8(base):
                    bad.append(f"{base} at 4 bits, named by the rule")
            src = "q8" if (base + ".q") in files["mix"][1] and sfx in ("q", "s", "b") else "q4" if (base + ".q4") in files["mix"][1] and sfx in ("q4", "s", "b") else "q8"
            if n not in files[src][1] or not np.array_equal(tb("mix", n), tb(src, n)):
                bad.append(f"{n} differs from the {src} file's")
        ok = not bad and cfgm.get("resident_keep_8bit") == ",".join(KEEP) and cfgm.get("resident_bits") == "4" and nk > 0 and n4 > 0
        name = f"J2 the mixed file: {nk} matrices at 8 bits (the rule's, bytes as resident_q8's), {n4} at 4 (as resident_q4's), every other tensor as resident_q8's, cfg resident_keep_8bit"
        res[name] = {"pass": ok}
        say(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else ": " + "; ".join(bad[:5]) + f" cfg {cfgm.get('resident_keep_8bit')}"))
        if not ok:
            fails.append("J2")
        mm, nmix = reference(True, qa)
        say(f"      reference: transformers {REF_NAME}, float32; {nmix} matrices at the mixed file's codes (8- and 4-bit)")
        g40, _ = dmeng(ids40, "--prec", "f32", "--resident", qa, name="j40")
        compare("J3 f32 reference path with the mixed in-memory file vs the reference with its precisions, 40 tokens", g40, ref_logits(mm, ids40), 1e-4, rel=True)
        g300, _ = dmeng(ids300, "--prec", "f32", "--resident", qa, name="j300")
        compare("J3 f32 reference path with the mixed in-memory file, 300 tokens", g300, ref_logits(mm, ids300), 1e-4, rel=True)
        del mm
        m4, _ = reference(True, q4f)
        g4, _ = dmeng(ids40, "--prec", "f32", "--resident", q4f, name="j4")
        compare("J3 f32 reference path with the 4-bit in-memory file (resident_q4) vs the reference with its codes, 40 tokens", g4, ref_logits(m4, ids40), 1e-4, rel=True)
        del m4
        ok = not np.array_equal(g40, f40) and not np.array_equal(g40, g4)
        name = "J4 the mixed file's logits differ from the 8-bit file's and from the 4-bit file's (the precisions are the file's)"
        res[name] = {"pass": ok}
        say(f"{'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            fails.append("J4")
        for f in (q4f, qa, qb):
            if os.path.exists(f):
                os.remove(f)

say("TINY CHECK FAILED: " + ", ".join(fails) if fails else "TINY CHECK PASSED")
open(os.path.join(OUT, "tiny_check.txt"), "w").write("\n".join(lines) + "\n")
json.dump(res, open(os.path.join(OUT, "tiny_check.json"), "w"), indent=1)
sys.exit(1 if fails else 0)
