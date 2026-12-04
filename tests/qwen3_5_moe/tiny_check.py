"""dmeng on the tiny random Qwen3.6-35B-A3B (tests/qwen3_5_moe/make_tiny.py) against an independent reference:
transformers' own PyTorch model of the release (Qwen3_5MoeForCausalLM, float32, CPU), given exactly the weights the engine
computes with: the store's 4-bit (or 8-bit, EXPERT_BITS=8) expert records dequantised (code x scale + bias) and every in-memory matrix the engine
holds at 8 bits as its codes dequantised (read from the engine's own derived resident file); every other weight as
released (bf16 widened). Teacher-forced over random tokens, 40 and 300.

  TINY=<OUT of make_tiny.py> python tests/qwen3_5_moe/tiny_check.py      (python: numpy, torch, transformers)
  (DMENG_BIN overrides the binary, TINY_OUT the output folder)

  A. the exact reference path, dmeng --prec f32 (fp32 activations, fp32 K / V, scalar kernels) vs the reference:
     max |logit diff| <= 1e-4 x max |logit|, every argmax equal
  B. the speed path (I16 activations, the default; F16 and I8 too) vs the reference: argmax agreement and |diff| (info);
     I16 also as a bound that a misread weight cannot meet (max |logit diff| <= 5% of max |logit|, argmax agreement >= 95%:
     the measured I16 differences are 0.5-0.8% and every argmax with 4-bit and 8-bit experts)
  D. the light copies (store_lite/, fast mode's mix rule) only: approx:mix with every missing pick read in full bit-identical
     to exact; at a small cache the counters (picks computed full / light / left out sum to K per step, light copies read)
     and the teacher-forced quality against exact (top-1 agreement, NLL delta: information), with and without router names
  C. FP8 records (make_tiny.py FP8=1, format fp8_b128) only: the engine's dequantised expert weights (fp8b_check --dump:
     the decode kernel with one-hot inputs) against numpy's dequantisation of the release's own tensors (w = e4m3 x bf16
     scale per 128 x 128 block, fp32), bit for bit, for every matrix of several (layer, expert) records
The reference reads FP8 experts as e4m3 x scale (fp32) and the release's other FP8 matrices dequantised and rounded to
bf16, as the converter writes them into resident.safetensors.
"""
import json, os, subprocess, sys, tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TINY = os.environ.get("TINY") or os.environ["Q36_TINY"]
REL, MOD = os.path.join(TINY, "release"), os.path.join(TINY, "model")
BIN = os.environ.get("DMENG_BIN", os.path.join(REPO, "build", "dmeng"))
OUT = os.environ.get("TINY_OUT", os.path.join(REPO, "build", "tests", "qwen3_5_moe"))
os.makedirs(OUT, exist_ok=True)
TMP = tempfile.mkdtemp()
cfg_full = json.load(open(os.path.join(MOD, "config.json")))
cfg = cfg_full["text_config"]
V, NL, NE = cfg["vocab_size"], cfg["num_hidden_layers"], cfg["num_experts"]
lines, fails, res = [], [], {}


def say(s):
    print(s, flush=True)
    lines.append(s)


def dmeng(ids, *flags, name="run"):
    ip, lp = os.path.join(TMP, name + ".ids"), os.path.join(TMP, name + ".f32")
    open(ip, "w").write(",".join(map(str, ids)))
    cmd = [BIN, "--model", MOD, "--profile", "none", "--teacher", ip, "--dump-logits", lp, "--threads", "4", "--readers", "2", "--mem", "plain",
           "--res-mem", "plain", "--cache-gb", "0.05", *flags]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        return None, (r.stdout + r.stderr).strip()
    return np.fromfile(lp, dtype=np.float32).reshape(len(ids), V), json.loads(r.stdout.strip().splitlines()[-1])


def compare(name, got, want, tol, rel=False, agree_min=1.0):
    d = np.abs(got - want)
    lim = tol * (float(np.abs(want).max()) if rel else 1.0) if tol is not None else None
    agree = int((got.argmax(1) == want.argmax(1)).sum())
    ok = lim is None or (float(d.max()) <= lim and agree >= agree_min * len(got))
    res[name] = {"max_abs_diff": float(d.max()), "argmax_agree": agree, "positions": len(got), "limit": lim, "pass": ok}
    tag = "PASS" if ok and lim is not None else ("INFO" if lim is None else "FAIL")
    say(f"{tag}  {name:70s} max|diff| {d.max():.2e} (limit {'-' if lim is None else f'{lim:.1e}'})  argmax {agree}/{len(got)}  max|logit| {np.abs(want).max():.2f}")
    if not ok:
        fails.append(name)


rng = np.random.default_rng(1)
ids40 = [int(t) for t in rng.integers(0, V, 40)]
ids300 = [int(t) for t in rng.integers(0, V, 300)]
base40, info = dmeng(ids40, name="base40")
if base40 is None:
    raise SystemExit(f"dmeng failed: {info}")
resf = sorted(f for f in os.listdir(os.path.join(MOD, ".dmeng")) if f.startswith("resident_q8.") and f.endswith(".bin"))[-1]
resf = os.path.join(MOD, ".dmeng", resf)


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


hdr, tab = dmres(resf)
raw = np.fromfile(resf, dtype=np.uint8)


def tensor(n):
    dt, off, nb, shp = tab[n]
    a = raw[hdr + off: hdr + off + nb]
    return a.view({"u8": np.uint8, "f16": np.float16, "f32": np.float32, "bf16": np.uint16}[dt]).reshape(shp)


def hf_name(n):
    if n == "head":
        return "lm_head.weight"
    L, k = n.split(".", 1)
    lin = cfg["layer_types"][int(L)] == "linear_attention"
    m = {"qkv": "linear_attn.in_proj_qkv", "z": "linear_attn.in_proj_z", "o": "linear_attn.out_proj" if lin else "self_attn.o_proj",
         "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "sg": "mlp.shared_expert.gate_proj",
         "su": "mlp.shared_expert.up_proj", "sd": "mlp.shared_expert.down_proj"}[k]
    return f"model.layers.{L}.{m}.weight"


E4M3 = np.zeros(256, dtype=np.float32)  # e4m3fn by its definition (sign, exponent bias 7, 3 mantissa bits; 0x7f NaN)
for _b in range(256):
    _x = (_b & 7) / 8.0 * 2.0 ** -6 if (_b >> 3) & 15 == 0 else (1 + (_b & 7) / 8.0) * 2.0 ** (((_b >> 3) & 15) - 7)
    E4M3[_b] = np.nan if (_b & 0x7F) == 0x7F else (-_x if _b >> 7 else _x)


def deq_fp8(codes, sb):
    """E4M3 codes [r, c] (uint8) x block scales [r/128, c/128] (bf16 bits as uint16, or float32) -> fp32 (transformers'
    fine-grained FP8: weight x weight_scale_inv)"""
    sc = sb if sb.dtype == np.float32 else (sb.astype(np.uint32) << 16).view(np.float32)
    return E4M3[codes] * np.repeat(np.repeat(sc, 128, 0), 128, 1)


def scales_np(t):
    return t.numpy() if t.dtype == torch.float32 else t.view(torch.int16).numpy().view(np.uint16)


def reference(q8):
    import warnings

    warnings.filterwarnings("ignore")
    from safetensors.torch import load_file
    from transformers import Qwen3_5MoeForCausalLM
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    m = Qwen3_5MoeForCausalLM(Qwen3_5MoeTextConfig(**cfg)).float()
    sd = m.state_dict()
    rel = {}
    for f in sorted(os.listdir(REL)):
        if f.endswith(".safetensors"):
            rel.update(load_file(os.path.join(REL, f)))
    meta = json.load(open(os.path.join(MOD, "store", "meta.json")))
    fp8 = meta.get("format") == "fp8_b128"
    with torch.no_grad():
        n = 0
        for k, v in rel.items():  # the release's weights (bf16 widened); the language model's names without the prefix
            kk = k.replace("model.language_model.", "model.")
            if kk in sd:
                if v.dtype == torch.float8_e4m3fn:  # the FP8 release's other matrices, as the converter dequantises them
                    v = torch.from_numpy(deq_fp8(v.view(torch.uint8).numpy(), scales_np(rel[k + "_scale_inv"]))).to(torch.bfloat16)
                sd[kk].copy_(v.float())
                n += 1
        assert n == len(sd) - (2 * NL if fp8 else 0), (n, len(sd))  # (FP8: the experts are per-expert tensors, filled below)
        REC, EB = meta["record_bytes"], meta.get("bits", 4)
        for L in range(NL):  # the store's expert records
            recs = np.fromfile(os.path.join(MOD, "store", f"layer_{L:02d}.bin"), dtype=np.uint8).reshape(NE, REC)
            mats = {}
            for kind in ("gate_proj", "up_proj", "down_proj"):
                r, c = meta["shapes"][kind]
                if fp8:
                    o, so = meta["offsets"][kind], meta["scale_offsets"][kind]
                    sw, sdt = (4, np.float32) if meta["scale_dtype"] == "float32" else (2, np.uint16)
                    mats[kind] = np.stack([deq_fp8(recs[e, o: o + r * c].reshape(r, c), recs[e, so: so + (r // 128) * (c // 128) * sw].view(sdt)
                                                   .reshape(r // 128, c // 128)) for e in range(NE)])
                    continue
                o, so, bo = meta["offsets"][kind], meta["scale_offsets"][kind], meta["bias_offsets"][kind]
                cb = r * c * EB // 8  # code bytes: two per byte (4-bit), one (8-bit)
                mats[kind] = np.stack([deq(recs[e, o: o + cb].reshape(r, cb // r), recs[e, so: so + r * c // 32].view(np.float16).reshape(r, c // 64),
                                           recs[e, bo: bo + r * c // 32].view(np.float16).reshape(r, c // 64), EB) for e in range(NE)])
            sd[f"model.layers.{L}.mlp.experts.gate_up_proj"].copy_(torch.from_numpy(np.concatenate([mats["gate_proj"], mats["up_proj"]], axis=1)))
            sd[f"model.layers.{L}.mlp.experts.down_proj"].copy_(torch.from_numpy(mats["down_proj"]))
        n8 = 0
        if q8:  # the engine's 8-bit matrices, dequantised
            for t in tab:
                if t.endswith(".q"):
                    base = t[:-2]
                    sd[hf_name(base)].copy_(torch.from_numpy(deq(tensor(t), tensor(base + ".s"), tensor(base + ".b"), 8)))
                    n8 += 1
    m.eval()
    return m, n8


def ref_logits(m, ids):
    with torch.no_grad():
        return m(torch.tensor([ids]), use_cache=False).logits[0].float().numpy()


say("== A. the exact reference path vs transformers' model with the engine's weights")
m8, n8 = reference(True)
META = json.load(open(os.path.join(MOD, "store", "meta.json")))
say(f"      reference: transformers Qwen3_5MoeForCausalLM, float32; {n8} matrices at the engine's 8-bit codes, "
    f"{'FP8 (fp8_b128)' if META.get('format') == 'fp8_b128' else str(META.get('bits', 4)) + '-bit'} experts from the store")
r40, r300 = ref_logits(m8, ids40), ref_logits(m8, ids300)
del m8
f40, info = dmeng(ids40, "--prec", "f32", name="f40")
if f40 is None and "no fp32 reference path" in info:
    say("NOT SUPPORTED the exact fp32 reference path (dmeng --prec f32): " + info.splitlines()[-1])
elif f40 is None:
    say("FAIL  A dmeng --prec f32: " + info[-300:])
    fails.append("A f32")
else:
    compare("A f32 reference path, 40 tokens", f40, r40, 1e-4, rel=True)
    f300, _ = dmeng(ids300, "--prec", "f32", name="f300")
    compare("A f32 reference path, 300 tokens", f300, r300, 1e-4, rel=True)
say("== B. the speed path vs the reference (I16 within a bound, the rest information)")
compare("B i16 (default), 40 tokens", base40, r40, 0.05, rel=True, agree_min=0.95)
i300, _ = dmeng(ids300, name="i300")
compare("B i16, 300 tokens", i300, r300, 0.05, rel=True, agree_min=0.95)
for p in ("f16", "i8"):
    g, _ = dmeng(ids40, "--prec", p, name="b" + p)
    compare(f"B {p}, 40 tokens", g, r40, None)
m32, _ = reference(False)
compare("B (info) the 8-bit resident's own cost: reference with 8-bit vs bf16 matrices, 40 tokens", r40, ref_logits(m32, ids40), None)
del m32

if META.get("format") == "fp8_b128":
    say("== C. FP8 records: the engine's dequantised weights vs numpy's dequantisation of the release's tensors (bit for bit)")
    from safetensors import safe_open
    chk = os.path.join(os.path.dirname(BIN), "fp8b_check")
    nbad, ntot = 0, 0
    for L, e in ((0, 0), (0, 7), (NL // 2, NE // 2), (NL - 1, NE - 1)):
        for kind in ("gate_proj", "up_proj", "down_proj"):
            key = f"model.language_model.layers.{L}.mlp.experts.{e}.{kind}"
            for f in sorted(os.listdir(REL)):
                if not f.endswith(".safetensors"):
                    continue
                with safe_open(os.path.join(REL, f), framework="pt") as h:
                    if key + ".weight" in h.keys():
                        codes = h.get_tensor(key + ".weight").view(torch.uint8).numpy()
                        sb = scales_np(h.get_tensor(key + ".weight_scale_inv"))
            r, c = META["shapes"][kind]
            out = os.path.join(TMP, "deq.f32")
            rr = subprocess.run([chk, "--dump", os.path.join(MOD, "store", f"layer_{L:02d}.bin"), str(META["record_bytes"]), str(e),
                                 str(META["offsets"][kind]), str(META["scale_offsets"][kind]), str(r), str(c), out,
                                 "f32" if META["scale_dtype"] == "float32" else "bf16"], capture_output=True, text=True)
            if rr.returncode:
                say("FAIL  C fp8b_check --dump: " + (rr.stdout + rr.stderr)[-300:])
                fails.append("C dump")
                break
            got = np.fromfile(out, dtype=np.float32).reshape(r, c)
            want = deq_fp8(codes, sb)
            nbad += int((got.view(np.uint32) != want.view(np.uint32)).sum() - ((got == 0) & (want == 0) & (got.view(np.uint32) != want.view(np.uint32))).sum())
            ntot += got.size
    res["C fp8 dequantised weights"] = {"differ": nbad, "elements": ntot, "pass": nbad == 0 and ntot > 0}
    say(f"{'PASS' if nbad == 0 and ntot > 0 else 'FAIL'}  C fp8 dequantised weights, 12 matrices of 4 records: {nbad} of {ntot} differ")
    if nbad or not ntot:
        fails.append("C fp8 dequantised weights")

if os.path.exists(os.path.join(MOD, "store_lite", "meta.json")):
    say("== D. fast mode's mix rule (light copies: store_lite/, python/convert/qwen3_5_moe/lite.py)")
    K = cfg["num_experts_per_tok"]
    ex300, ej = dmeng(ids300, name="mix_exact")
    # D1: every pick read in full (k8 = K): the mix path's arithmetic is the exact path's, bit for bit
    g, gj = dmeng(ids300, "--mode", f"approx:mix:k8={K}", name="mix_allfull")
    ok = g is not None and bool((g.view(np.uint32) == ex300.view(np.uint32)).all())
    res["D1 mix, every pick in full == exact"] = {"pass": ok}
    say(f"{'PASS' if ok else 'FAIL'}  D1 approx:mix:k8={K} (every missing pick read in full): logits bit-identical to exact over 300 positions")
    if not ok:
        fails.append("D1")
    # D2: the counters at a small cache: full + light + left out = K per step; light copies read and computed
    rref = os.path.join(TMP, "exact.nll")
    subprocess.run([BIN, "--model", MOD, "--profile", "none", "--teacher", os.path.join(TMP, "mix_exact.ids"), "--threads", "4", "--readers", "2",
                    "--mem", "plain", "--res-mem", "plain", "--cache-gb", "0.05", "--nll-out", rref], capture_output=True, text=True)
    routers = sorted(f for f in os.listdir(os.path.join(MOD, ".dmeng")) if f.startswith("router.") and f.endswith(".bin"))
    for name, flags in (("drop", ["--mode", "approx:drop:w=0.15"]), ("mix", ["--mode", "approx:mix"]),
                        ("mix w=0.05 w8=0.15 k8=2", ["--mode", "approx:mix:w=0.05:w8=0.15:k8=2"]),
                        ("mix + router names", ["--mode", "approx:mix", "--routers", os.path.join(MOD, ".dmeng", routers[0]), "--m", str(K)] if routers else None)):
        if flags is None:
            continue
        g, gj = dmeng(ids300, *flags, "--ref-nll", rref, name="mix_" + name.replace(" ", "_").replace("=", ""))
        if g is None:
            say(f"FAIL  D2 {name}: {gj[-300:]}")
            fails.append("D2 " + name)
            continue
        a = gj["approx"]
        mx = a.get("mix", {})
        steps = gj["decode_steps"]
        tot = (mx.get("picks_full_per_token", 0) + mx.get("picks_lite_per_token", 0) + mx.get("picks_left_out_per_token", 0)) if mx else None
        ok = name == "drop" or (abs(tot - K * NL) < 1e-3 * K * NL and mx["picks_lite_per_token"] > 0 and mx["mb_lite_per_token"] > 0 and mx["on"])
        if name == "mix + router names":
            ok = ok and mx["lite_names_issued_per_token"] > 0
        res[f"D2 {name}"] = {"pass": ok, "top1_agree": gj.get("top1_agree"), "nll_delta": gj.get("nll_delta"), "mix": mx}
        q = f"top-1 agreement with exact {gj.get('top1_agree', float('nan')):.3f}, NLL delta {gj.get('nll_delta', float('nan')):+.4f}"
        if mx:
            say(f"{'PASS' if ok else 'FAIL'}  D2 {name:24s} per token: picks full {mx['picks_full_per_token']:.2f} light {mx['picks_lite_per_token']:.2f} "
                f"left out {mx['picks_left_out_per_token']:.2f} (sum {tot:.2f} = {K} x {NL}, the JSON's 6 digits); MB full {mx['mb_full_per_token']:.3f} light "
                f"{mx['mb_lite_per_token']:.3f}; light names {mx['lite_names_issued_per_token']:.2f}; {q}")
        else:
            say(f"INFO  D2 {name:24s} per token: left out {a['replaced_per_token']:.2f}, MB {gj['mb_issued_per_token']:.3f}; {q}")
        if not ok:
            fails.append("D2 " + name)

say("TINY CHECK FAILED: " + ", ".join(fails) if fails else "TINY CHECK PASSED")
open(os.path.join(OUT, "tiny_check.txt"), "w").write("\n".join(lines) + "\n")
json.dump(res, open(os.path.join(OUT, "tiny_check.json"), "w"), indent=1)
sys.exit(1 if fails else 0)
