"""The quantizers of the stores and of the engine's in-memory weights, in PyTorch, and the store readers (pure functions,
no side effects at import). Used by router_qwen4_exp.py QUANT=1 (the loss of Qwen3.8-Flash-Next as the store ships it)
and by the calibrated 4-bit exporters (q4c_*.py: the plain MLX 4-bit candidate, round half away from zero).

Every quantizer returns the DEQUANTIZED values in float32 (the caller rounds them to the model's bf16), so a stage of
the QUANT=1 run replaces a weight in place by what the shipped store or the engine computes from it:

  fq4(w)        int4 expert records: exactly python/convert/qwen4_exp/convert.py q4 (affine min/max, group 64 along the
                last (input) dim, fp16 scale = (max - min) / 15 and fp16 bias = min, code = clamp(round((w - bias) /
                scale), 0, 15), torch round-half-even, scale 0 -> 1 for the division), dequantized as code * scale + bias.
  fq8_rows(w)   int8 n-gram rows: exactly convert.py write_ngram (fp16 scale = max|row| / 127, code =
                clamp(round(w / scale), -127, 127)), dequantized as code * scale.
  fq_mlx(w)     the 8-bit in-memory weights (mx.quantize(group_size=64, bits=8) on the fp16-cast weight, i.e. MLX's
                affine quantizer, as python/derive/ uses it; see MLX_QUANTIZER for what was matched against MLX).

The *_parts functions return the codes, scales and biases as well (for the byte-level self-check against the store).
The record and row decoders read the store layout of store/meta.json and ngram/meta.json.
"""
import time

import numpy as np
import torch

G = 64
REC_ORDER = ("gate_proj", "up_proj", "down_proj")


# ---- int4 expert records (convert.py:q4, unpacked)
def q4_parts(w):
    """w [..., c] (any float dtype) -> (codes float32 [..., c//G, G], scale16 [..., c//G], bias16 [..., c//G]).
    The arithmetic of convert.py:q4 line for line (it is called there on bf16 weights cast to float32)."""
    c = w.shape[-1]
    wg = w.to(torch.float32).reshape(*w.shape[:-1], c // G, G)
    lo, hi = wg.amin(dim=-1), wg.amax(dim=-1)
    scale16, bias16 = ((hi - lo) / 15.0).to(torch.float16), lo.to(torch.float16)
    s, b = scale16.float(), bias16.float()
    s_safe = torch.where(s > 0, s, torch.ones_like(s))  # constant group: every code 0, w = bias
    q = ((wg - b[..., None]) / s_safe[..., None]).round().clamp_(0, 15)
    return q, scale16, bias16


def dq4(q, scale16, bias16):
    """codes [..., n, G], fp16 scales/biases [..., n] -> float32 [..., n*G]: w = code * scale + bias."""
    w = q.to(torch.float32) * scale16.float()[..., None] + bias16.float()[..., None]
    return w.reshape(*w.shape[:-2], -1)


def fq4(w):
    return dq4(*q4_parts(w))


FP16_MIN_NORMAL = 2.0**-14


def fq4_dev(w):
    """fq4 on w's device, bit-identical to the CPU (where convert.py ran): on CUDA the float32 -> fp16 rounding of a
    SUBNORMAL scale or bias differed from the CPU's in the preflight (groups with a range below ~1e-3); every group whose
    scale or bias falls below the fp16 normal range is recomputed on the CPU. Real expert groups almost never do."""
    out = fq4(w)
    if w.device.type == "cpu":
        return out
    c = w.shape[-1]
    wg = w.to(torch.float32).reshape(-1, G)
    lo, hi = wg.amin(-1), wg.amax(-1)
    s = (hi - lo) / 15.0
    risky = ((s < FP16_MIN_NORMAL) & (s > 0)) | ((lo.abs() < FP16_MIN_NORMAL) & (lo != 0))
    if bool(risky.any()):
        o = out.reshape(-1, G)
        o[risky] = fq4(wg[risky].cpu()).to(o.device)
        out = o.reshape(*w.shape[:-1], c)
    return out


# ---- int8 n-gram rows (convert.py:write_ngram)
def q8_rows_parts(w):
    """w [rows, dim] -> (codes float32 [rows, dim] in -127..127, scale16 [rows])."""
    w = w.to(torch.float32)
    s16 = (w.abs().amax(dim=1) / 127.0).to(torch.float16)
    s = s16.float()
    s_safe = torch.where(s > 0, s, torch.ones_like(s))
    q = (w / s_safe[:, None]).round().clamp_(-127, 127)
    return q, s16


def fq8_rows(w):
    q, s16 = q8_rows_parts(w)
    return q * s16.float()[:, None]


def fq8_rows_dev(w):
    """fq8_rows on w's device; rows whose fp16 scale would be subnormal are recomputed on the CPU (see fq4_dev)."""
    out = fq8_rows(w)
    if w.device.type == "cpu":
        return out
    s = w.to(torch.float32).abs().amax(dim=1) / 127.0
    risky = (s < FP16_MIN_NORMAL) & (s > 0)
    if bool(risky.any()):
        out[risky] = fq8_rows(w[risky].cpu()).to(out.device)
    return out


# ---- the engine's 8-bit in-memory weights (MLX affine, 8 bit, group 64)
# What the emulation reproduces (the Metal kernel affine_quantize of MLX, used by nn.quantize on the GPU): float32 math
# on the fp16 weight; per group w_min, w_max (the kernel starts its max at 0, so w_max = max(0, max w)); scale = max((w_max - w_min) / 255, 1e-7); side = |w_min| > |w_max|;
# scale = side ? scale : -scale; edge = side ? w_min : w_max; q0 = round(edge / scale); scale = q0 != 0 ? edge / q0 :
# scale; bias = q0 != 0 ? edge : 0; code = min(round((w - bias) / scale), 255) with the float32 scale and bias, round
# half away from zero (Metal's round); stored scale and bias = fp16(scale), fp16(bias); the matmul uses
# code * scale16 + bias16. Checked bit for bit against mx.quantize on random tensors.
MLX_QUANTIZER = "MLX affine_quantize emulation (Metal kernel arithmetic, float32 on the fp16-cast weight, w_max starts at 0, round half away from zero, codes from the float32 scale/bias, fp16 scale/bias stored); codes/scales/biases bit-identical to mx.quantize on the GPU (mlx 0.32.4) on 8 random test families; dequantized in float32 then rounded to the model's bf16"


def round_half_away(x):
    r = torch.round(x)  # half to even
    t = torch.trunc(x)
    tie = (x - t).abs() == 0.5
    return torch.where(tie, t + torch.sign(x), r)


def mlx_q_parts(w, bits=8, w_max_init_zero=True):
    """w [..., c] -> (codes float32 [..., c//G, G], scale16 [..., c//G], bias16 [..., c//G]); the weight is cast to fp16
    first, as the MLX converters do (v.astype(float16) before quantising)."""
    c = w.shape[-1]
    wg = w.to(torch.float16).to(torch.float32).reshape(*w.shape[:-1], c // G, G)
    n_bins = float((1 << bits) - 1)
    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    if w_max_init_zero:
        w_max = w_max.clamp_min(0.0)
    scale = torch.clamp((w_max - w_min) / n_bins, min=1e-7)
    side = w_min.abs() > w_max.abs()
    scale = torch.where(side, scale, -scale)
    edge = torch.where(side, w_min, w_max)
    q0 = round_half_away(edge / scale)
    at_zero = q0 == 0
    scale = torch.where(at_zero, scale, edge / torch.where(at_zero, torch.ones_like(q0), q0))
    bias = torch.where(at_zero, torch.zeros_like(edge), edge)
    q = torch.clamp(round_half_away((wg - bias) / scale), max=n_bins)
    return q, scale.squeeze(-1).to(torch.float16), bias.squeeze(-1).to(torch.float16)


def fq_mlx(w, bits=8):
    return dq4(*mlx_q_parts(w, bits))  # code * scale16 + bias16 (dq4 is generic in the code range)


def resident_q_rule(name, mod):
    """the 8-bit in-memory rule on the transformers module tree: nn.Linear with >= 64 outputs, inputs % 64 == 0, not mlp.gate
    (the transformers router is not an nn.Linear anyway); the routed experts are not nn.Linear."""
    w = getattr(mod, "weight", None)
    return isinstance(mod, torch.nn.Linear) and w is not None and w.shape[0] >= 64 and w.shape[1] % 64 == 0 and not name.endswith("mlp.gate")


# counted on the MLX port of the release config: what the 8-bit in-memory rule
# quantizes. 509 Linear weights, 4,233,625,600 params (lm_head, every hyper-connection input_mix_weight_down/up incl.
# the final mixer, shared experts, attention q/k/v/o, GDN in_proj_qkv/in_proj_z/out_proj, the indexer index_qk_proj,
# PLE key_proj/value_proj); kept fp16: block_inject_weight, shared_expert_gate, mlp.gate, GDN in_proj_a/b, norms, conv1d,
# the input embedding (read from disk per token).
MLX_QSET = {"count": 509, "params": 4233625600}


# ---- the store's bytes
def decode_record(buf, meta):
    """One expert record (bytes) -> {kind: (dequant float32 [rows, cols], codes, scale16, bias16)} per store/meta.json."""
    out = {}
    for kind in REC_ORDER:
        r, c = meta["shapes"][kind]
        o, so, bo = meta["offsets"][kind], meta["scale_offsets"][kind], meta["bias_offsets"][kind]
        words = np.frombuffer(buf, dtype="<u4", count=r * c // 8, offset=o).reshape(r, c // 8)
        q = np.stack([(words >> np.uint32(4 * i)) & np.uint32(15) for i in range(8)], axis=-1).reshape(r, c // G, G)
        s16 = np.frombuffer(buf, dtype="<f2", count=r * (c // G), offset=so).reshape(r, c // G)
        b16 = np.frombuffer(buf, dtype="<f2", count=r * (c // G), offset=bo).reshape(r, c // G)
        q, s16, b16 = torch.from_numpy(q.astype(np.float32)), torch.from_numpy(s16.copy()), torch.from_numpy(b16.copy())
        out[kind] = (dq4(q, s16, b16), q, s16, b16)
    return out


def decode_ngram_rows(buf, dim):
    """n rows of fp16 scale | int8 codes [dim] -> (dequant float32 [n, dim], codes, scale16)."""
    rec = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 2 + dim)
    s16 = torch.from_numpy(rec[:, :2].copy().view("<f2").reshape(-1))
    q = torch.from_numpy(rec[:, 2:].copy().view(np.int8).astype(np.float32))
    return q * s16.float()[:, None], q, s16


def hub_range(repo, path, start, end, tries=5):
    """bytes [start, end) of a hub file by HTTP range requests (HfFileSystem.cat_file; token from HF_TOKEN_PATH)."""
    from huggingface_hub import HfFileSystem

    for i in range(tries):
        try:
            b = HfFileSystem().cat_file(f"{repo}/{path}", start=start, end=end)
            assert len(b) == end - start, (path, start, end, len(b))
            return b
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(10 * (i + 1))


def bf16_close(a, ref):
    """max |a - ref| and whether every element of a (bf16-rounded) is within bf16 rounding of the float32 ref
    (|a - ref| <= 2^-8 |ref|, plus the smallest subnormal step)."""
    a, ref = a.float(), ref.float()
    d = (a - ref).abs()
    ok = bool((d <= ref.abs() * 2.0**-8 + 1e-30).all())
    exact = float((a == ref.to(torch.bfloat16).float()).float().mean())
    return float(d.max()), ok, exact
