"""A tiny random DeepSeek-V4.1-Flash (family deepseek_v41) for the engine's checks: a synthetic release in the release's
layout (inference/config.json, one safetensors shard with the release's dtypes: bf16 projections, FP8 E4M3 projections
with block scales, MXFP4 experts as E2M1 bytes + UE8M0 scales, FP8 Engram rows), converted by the repository's converter
(python/convert/deepseek_v41/convert.py) into a model folder with its moved-store.json.

  python3 tests/deepseek_v41/make_tiny.py OUT [--resident-bits 16|8] [--seed S]      (python: numpy)

OUT/release   the synthetic release (+ engram_hash.npz, the Engram hash constants the release computes from its tokenizer)
OUT/model     the converted folder (dmeng --model OUT/model)

The model: hidden 128, 4 layers, 16 routed experts top-4 (intermediate 64) + an unconditional shared expert,
sqrt(softplus) router with selection bias and route scale 1.5, clamped SwiGLU (limit 10; some experts scaled so the
clamp is reached), 4-stream single-pass mHC (Sinkhorn 20), CSA2 attention (window 8, compress ratios [1, 2, 2, 0], KV
sources [0, 1], index sources [0, 1, 2], hierarchical candidate blocks from layer 1, YaRN on the compressed layers),
Engram at layers [1, 3] (3-grams, 2 heads, 64-wide FP8 rows; layer 1 one weight scale, layer 3 UE8M0 scales per 32).
"""
import argparse, json, os, struct, sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "python", "convert", "deepseek_v41"))
import convert as C  # noqa: E402

H, NL, NE, K, I, V = 128, 4, 16, 4, 64, 512
D, NH, QR, OG, OR, RD = 64, 4, 64, 2, 32, 32
IH, ID = 2, 32
NG, ENH, ED = 3, 2, 64
ENGRAM = [1, 3]
PRIMES = {1: [61, 67, 71, 73], 3: [79, 83, 89, 97]}

ARGS = {
    "dim": H, "n_layers": NL, "vocab_size": V, "n_routed_experts": NE, "n_activated_experts": K, "n_shared_experts": 1,
    "moe_inter_dim": I, "score_func": "sqrtsoftplus", "route_scale": 1.5, "swiglu_limit": 10.0,
    "n_heads": NH, "head_dim": D, "q_lora_rank": QR, "o_groups": OG, "o_lora_rank": OR, "rope_head_dim": RD,
    "window_size": 8, "compress_ratios": [1, 2, 2, 0], "kv_source_layers": [0, 1], "index_source_layers": [0, 1, 2],
    "index_n_heads": IH, "index_head_dim": ID, "index_topk": 3, "candidate_source_layer": 1,
    "candidate_topk_blocks": 2, "candidate_block_size": 2, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
    "norm_eps": 1e-6, "rope_theta": 10000.0, "compress_rope_theta": 160000.0, "original_seq_len": 4096,
    "rope_factor": 16.0, "beta_fast": 32, "beta_slow": 1, "engram_layer_ids": ENGRAM, "engram_max_ngram_size": NG,
    "engram_n_heads": ENH, "engram_head_dim": ED, "engram_pad_id": 0, "engram_weight_scale": 0.25,
    "max_seq_len": 4096,
}


def st_write(path, tensors):
    C.write_safetensors(path, tensors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--resident-bits", type=int, choices=(8, 16), default=int(os.environ.get("RESIDENT_BITS", "16")))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "1")))
    o = ap.parse_args()
    rng = np.random.default_rng(o.seed)
    rel, mod = os.path.join(o.out, "release"), os.path.join(o.out, "model")
    os.makedirs(os.path.join(rel, "inference"), exist_ok=True)
    os.makedirs(mod, exist_ok=True)
    T = {}

    def bf16(name, shape, std, mean=0.0):
        T[name] = ("BF16", C.f32_to_bf16(rng.normal(mean, std, shape).astype(np.float32)))

    def f32(name, shape, std, mean=0.0):
        T[name] = ("F32", rng.normal(mean, std, shape).astype(np.float32))

    def fp8(name, shape, std, block=128):
        """FP8 E4M3 codes with f32 block scales (the release's projections): codes of w / scale, scale per block"""
        w = rng.normal(0, std, shape).astype(np.float32)
        R_, C_ = shape
        sr, sc = -(-R_ // block), -(-C_ // block)
        s = (rng.uniform(0.5, 2.0, (sr, sc)) * std / 2).astype(np.float32)
        full = np.repeat(np.repeat(s, block, 0), block, 1)[:R_, :C_]
        T[name] = ("F8_E4M3", C.f32_to_e4m3(w / full))
        T[name[: -len(".weight")] + ".scale"] = ("F32", s)

    def mx(name, rows, cols, std):
        codes, scales = C.mxfp4_quantise(rng.normal(0, std, (rows, cols)).astype(np.float32))
        T[name + ".weight"] = ("U8", codes)
        T[name + ".scale"] = ("F8_E8M0", scales)

    bf16("embed.weight", (V, H), 1.0)
    bf16("head.weight", (V, H), 0.25)
    bf16("norm.weight", (H,), 0.1, 1.0)
    for L in range(NL):
        p = f"layers.{L}."
        for j in ("attn", "ffn"):
            f32(p + f"hc_{j}_fn", (24, 4 * H), 0.02)
            f32(p + f"hc_{j}_base", (24,), 0.5)
            T[p + f"hc_{j}_scale"] = ("F32", rng.uniform(0.5, 1.5, 3).astype(np.float32))
            bf16(p + f"{j}_norm.weight", (H,), 0.1, 1.0)
        bf16(p + "attn.wq_a.weight", (QR, H), H ** -0.5)
        fp8(p + "attn.wq_b.weight", (NH * D, QR), QR ** -0.5)
        bf16(p + "attn.wkv.weight", (D, H), H ** -0.5)
        fp8(p + "attn.wo_a.weight", (OG * OR, NH * D // OG), (NH * D // OG) ** -0.5, block=32)
        bf16(p + "attn.wo_b.weight", (H, OG * OR), 0.5 * (OG * OR) ** -0.5)
        bf16(p + "attn.q_norm.weight", (QR,), 0.1, 1.0)
        bf16(p + "attn.kv_norm.weight", (D,), 0.1, 1.0)
        f32(p + "attn.attn_sink", (NH,), 1.0)
        if L in ARGS["kv_source_layers"]:
            bf16(p + "attn.compressor.wkv.weight", (D, H), H ** -0.5)
            bf16(p + "attn.compressor.norm.weight", (D,), 0.1, 1.0)
            if ARGS["compress_ratios"][L] > 1:
                bf16(p + "attn.compressor.wgate.weight", (D, H), 2 * H ** -0.5)
        if L in ARGS["index_source_layers"]:
            bf16(p + "attn.indexer.wq_b.weight", (IH * ID, QR), QR ** -0.5)
            bf16(p + "attn.indexer.weights_proj.weight", (IH, H), H ** -0.5)
            if L in ARGS["kv_source_layers"]:
                bf16(p + "attn.indexer.wk.weight", (ID, D), D ** -0.5)
                bf16(p + "attn.indexer.k_norm.weight", (ID,), 0.1, 1.0)
        bf16(p + "ffn.gate.weight", (NE, H), H ** -0.5)
        f32(p + "ffn.gate.bias", (NE,), 0.1)
        fp8(p + "ffn.shared_experts.w1.weight", (I, H), H ** -0.5)
        fp8(p + "ffn.shared_experts.w3.weight", (I, H), H ** -0.5)
        fp8(p + "ffn.shared_experts.w2.weight", (H, I), 0.5 * I ** -0.5)
        for e in range(NE):
            big = 12.0 if e % 5 == 0 else 1.0  # these experts reach the clamp (gate > 10, |up| > 10)
            b = p + f"ffn.experts.{e}."
            mx(b + "w1", I, H, big * H ** -0.5)
            mx(b + "w3", I, H, big * H ** -0.5)
            mx(b + "w2", H, I, 0.5 * I ** -0.5 / big)
        if L in ENGRAM:
            e = p + "engram."
            rows = sum(PRIMES[L])
            bf16(e + "wkv.weight", (5 * H, (NG - 1) * ENH * ED), ((NG - 1) * ENH * ED) ** -0.5)
            T[e + "q_weight"] = ("F32", rng.normal(1.0, 0.1, 4 * H).astype(np.float32))
            T[e + "k_weight"] = ("F32", rng.normal(1.0, 0.1, 4 * H).astype(np.float32))
            T[e + "embed.weight"] = ("F8_E4M3", C.f32_to_e4m3(rng.normal(0, 1.0, (rows, ED)).astype(np.float32)))
            if L == 3:  # UE8M0 scales per 32 codes, given as f32 powers of two (converted to exponent bytes)
                T[e + "embed.scale"] = ("F32", np.ldexp(1.0, rng.integers(-3, 1, (rows, ED // 32))).astype(np.float32))
    st_write(os.path.join(rel, "model.safetensors"), T)
    json.dump(ARGS, open(os.path.join(rel, "inference", "config.json"), "w"), indent=1)
    json.dump({"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"], "hidden_size": H,
               "num_hidden_layers": NL, "vocab_size": V, "n_routed_experts": NE, "num_experts_per_tok": K,
               "eos_token_id": 1, "bos_token_id": 0, "pad_token_id": 0}, open(os.path.join(rel, "config.json"), "w"), indent=1)
    # the Engram hash constants (the release's NgramHashState computes them from its tokenizer)
    hz = {"token_map": (np.arange(V) * 7 + 3) % 401}
    for L in ENGRAM:
        hz[f"{L}.multipliers"] = rng.integers(1, 1 << 62, NG, dtype=np.int64) | 1
        hz[f"{L}.primes"] = np.array(PRIMES[L], np.int64)
        hz[f"{L}.offsets"] = np.concatenate([[0], np.cumsum(PRIMES[L])[:-1]]).astype(np.int64)
    np.savez(os.path.join(rel, "engram_hash.npz"), **hz)
    C.convert(rel, mod, bits=o.resident_bits, engram_hash=os.path.join(rel, "engram_hash.npz"), log=lambda s: None)
    print(f"{o.out}: tiny deepseek_v41 (release/ and model/, resident {o.resident_bits}-bit)")


if __name__ == "__main__":
    main()
