"""The tiny random Qwen4-35B-A3B (qwen4_moe) of the engine's checks, built the way its weight repo is: a synthetic release
(tests/qwen4_exp/tiny_release.py with TINY_FAMILY=qwen4_moe: the release's tensor names, layouts, config fields and file
layout, tokenizer-compat/ included), the converter (python/convert/qwen4_exp/convert.py: 4-bit expert records, or 8-bit
with EXPERT_BITS=8; int8 n-gram rows in part files; resident.safetensors), random router sets as the weight repo
publishes them (routers/linear_k2.safetensors and routers/mlp_k2_h512.safetensors: the router container, f16 matrices,
f32 vectors, the entry's facts as metadata), and the manifest (tests/tiny_manifest.py, from python/convert/qwen4_moe/
moved-store.json).

  python tests/qwen4_moe/make_tiny.py OUT      (python: torch, safetensors, tokenizers, numpy, huggingface_hub)
  EXPERT_BITS=8: 8-bit affine records
  EXPERT_FORMAT=fp8: the model converted from its synthetic FP8 release (OUT/release_fp8, as Qwen/Qwen4-35B-A3B-FP8 ships
  it: experts per expert in E4M3 with fp32 block scales, FP8_SCALE=bf16 for bf16 ones; the n-gram table in E4M3 with one
  bf16 scale): fp8_b128 expert records and FP8 n-gram rows, both as released, plus the 4-bit light copies of fast mode's
  mix rule (python/convert/qwen4_moe/lite.py, store_lite/; LITE=0 leaves them out)
  NGRAM4=1: the converter also writes the 4-bit n-gram rows (ngram4/, aff4_row_ngram)
  C3_FIXTURE=1: store_c3/, a store whose codes are not the min/max rule's (a test fixture for the engine's and check.py's
  handling of such stores, not a quantiser: store/'s codes, 3% of them moved by one step at random, clamped to 0..15, the
  scales and biases unchanged; store_c3/meta.json as the evaluation job writes it, quantizer "C3")
  TINY_VARIANTS_MAIN=1: ngram4/ and store_c3/ are the folder's own files (_tiny_main.json, read by tests/tiny_manifest.py),
  so every check reads them; otherwise they are declared as variants

Sizes: Qwen4-35B-A3B's head layout at hidden 256 (the batched kernels' 256-input blocks run): 16 query heads x 256 and
2 KV heads, partial RoPE 64; Gated DeltaNet 16 key heads x 128, 32 value heads x 128, conv 4; the indexer's 4 heads x 128;
4 streams with the real low rank 256; 8 layers (LLLQ twice); 64 experts top 8 (the real top-k), expert and shared
intermediate 256; the PLE at layer index 1 with the real 8 heads per n-gram size (16 heads x 16) over primes above 1000
padded to 512 (the real divisor), in 4 shards and parts of 1,000 rows; vocab 512; QSA budget 16 (a 40-token prompt
crosses it). OUT/release is the synthetic release, OUT/model the weight repo the engine runs.
"""
import json, os, shutil, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.abspath(sys.argv[1])
REL, MOD, ST = os.path.join(OUT, "release"), os.path.join(OUT, "model"), os.path.join(OUT, "convert_state")
SIZES = {"TINY_FAMILY": "qwen4_moe", "TINY_H": "256", "TINY_LOW": "256", "TINY_NE": "64", "TINY_TOPK": "8", "TINY_I": "256", "TINY_SH": "256",
         "TINY_NKH": "16", "TINY_NVH": "32", "TINY_DK": "128", "TINY_DV": "128", "TINY_NH": "16", "TINY_NKV": "2", "TINY_HD": "256",
         "TINY_IXH": "4", "TINY_IXD": "128", "TINY_HPN": "8", "TINY_DIV": "512"}
env = {**os.environ, **SIZES}


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        sys.exit(f"{' '.join(cmd)} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


if os.path.exists(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT)
FP8 = os.environ.get("EXPERT_FORMAT") == "fp8"  # the model from its synthetic FP8 release (written beside the bf16 one)
if FP8:
    env["TINY_FP8_OUT"] = os.path.join(OUT, "release_fp8")
info = run([sys.executable, os.path.join(REPO, "tests", "qwen4_exp", "tiny_release.py"), REL], env=env)
ng = json.loads(info.strip().splitlines()[-1])
out = run([sys.executable, os.path.join(REPO, "python/convert/qwen4_exp/convert.py")],
          env={**env, "REPO": env["TINY_FP8_OUT"] if FP8 else REL, "OUT": MOD, "STATE_DIR": ST, "NG_SHARD_ROWS": str(ng["NG_SHARD_ROWS"]), "NG_DIM": str(ng["NG_DIM"]),
               "NG_PART_ROWS": "1000", "THREADS": "2"})
for f in ("_marker", "model.safetensors.index.json"):
    if os.path.exists(os.path.join(MOD, f)):
        os.remove(os.path.join(MOD, f))
for f in ("tokenizer.json", "chat_template.jinja"):  # the converter's copies of tokenizer-compat/ at the top
    assert os.path.exists(os.path.join(MOD, f)), f"the converter did not copy tokenizer-compat/{f} to the top"

# the response format of the tiny template (ChatML, JSON tool calls), in tokenizer_config.json as the release ships its own
for tc_path in (os.path.join(MOD, "tokenizer_config.json"), os.path.join(MOD, "tokenizer-compat", "tokenizer_config.json")):
    tcfg = json.load(open(tc_path))
    tcfg["response_template"] = {
        "defaults": {"role": "assistant"}, "start_anchor": "<|im_start|>assistant\n",
        "fields": {"tool_calls": {"open": "<tool_call>", "close": "</tool_call>", "repeats": True, "content": "json",
                                  "transform": {"type": "function", "function": {"name": "{content.name}", "arguments": "{content.arguments}"}}},
                   "content": {"close": ["<|im_end|>", "<|endoftext|>"], "content": "text", "repeats": True, "join": ""}}}
    json.dump(tcfg, open(tc_path, "w"), indent=1)

# random router sets in the published container (per target L, x = [rmsnorm(emb) * emb_norm, h_prev(, h_lag)]): the
# default linear_k2 and its MLP fallback mlp_k2_h512 (hidden 64 here)
cfg = json.load(open(os.path.join(MOD, "config.json")))["text_config"]
H, NL, NE = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_experts"]


def save_st(tensors, path, metadata):
    """a safetensors file with its header in a fixed order (the same bytes every run: its sha256 names the engine's file)"""
    hdr, off, data = {"__metadata__": metadata}, 0, []
    for k, v in tensors.items():
        b = np.ascontiguousarray(v).tobytes()
        hdr[k] = {"dtype": {"float32": "F32", "float16": "F16"}[str(v.dtype)], "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        data.append(b)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(len(h).to_bytes(8, "little") + h + b"".join(data))


os.makedirs(os.path.join(MOD, "routers"), exist_ok=True)
rng = np.random.default_rng(int(os.environ.get("SEED", 0)) + 1)
LAG = 2
for rid, RH in (("linear_k2", 0), ("mlp_k2_h512", 64)):
    blob = {}
    for L in range(NL):
        W = (3 if L >= LAG else 2) * H
        blob[f"{L}.emb_norm.weight"] = (1 + 0.1 * rng.standard_normal(H)).astype(np.float32)
        blob[f"{L}.lin.weight"] = (rng.standard_normal((NE, W)) / np.sqrt(W)).astype(np.float16)
        blob[f"{L}.lin.bias"] = (0.1 * rng.standard_normal(NE)).astype(np.float32)
        if RH:
            blob[f"{L}.mlp.0.weight"] = (rng.standard_normal((RH, W)) / np.sqrt(W)).astype(np.float16)
            blob[f"{L}.mlp.0.bias"] = (0.1 * rng.standard_normal(RH)).astype(np.float32)
            blob[f"{L}.mlp.2.weight"] = (rng.standard_normal((NE, RH)) / np.sqrt(RH)).astype(np.float16)
            blob[f"{L}.mlp.2.bias"] = (0.1 * rng.standard_normal(NE)).astype(np.float32)
    save_st(blob, os.path.join(MOD, "routers", f"{rid}.safetensors"),
            {"family": "qwen4_moe", "lag": str(LAG), "targets": str(NL), "hidden": str(RH), "run": "tiny", "variant": rid, "source": "synthetic"})
if os.environ.get("C3_FIXTURE") == "1":  # store_c3/: codes not from the min/max rule (moved by one step at random)
    sm = json.load(open(os.path.join(MOD, "store", "meta.json")))
    assert sm.get("bits") == 4 and sm.get("format") == "aff4", "C3_FIXTURE: a 4-bit affine store"
    os.makedirs(os.path.join(MOD, "store_c3"))
    frng = np.random.default_rng(int(os.environ.get("SEED", 0)) + 3)
    for L in range(NL):
        recs = np.fromfile(os.path.join(MOD, "store", f"layer_{L:02d}.bin"), dtype=np.uint8).reshape(NE, sm["record_bytes"])
        for kind, (r, c) in sm["shapes"].items():
            o = sm["offsets"][kind]
            b = recs[:, o: o + r * c // 2]
            q = np.stack([b & 15, b >> 4], axis=-1).astype(np.int16)
            move = (frng.random(q.shape) < 0.03) * frng.choice(np.array([-1, 1], dtype=np.int16), q.shape)
            q = np.clip(q + move, 0, 15).astype(np.uint8)
            recs[:, o: o + r * c // 2] = q[..., 0] | (q[..., 1] << 4)
        recs.tofile(os.path.join(MOD, "store_c3", f"layer_{L:02d}.bin"))
    json.dump(dict(sm, layer_file="store_c3/layer_{L:02d}.bin", quantizer="C3",
                   quantizer_rule="test fixture (tests/qwen4_moe/make_tiny.py C3_FIXTURE=1): store/'s min/max codes, 3% of them moved by one "
                                  "step at random (clamped to 0..15), the same scales and biases; w = code * scale + bias (the same decode as store/)"),
              open(os.path.join(MOD, "store_c3", "meta.json"), "w"), indent=1)
if os.environ.get("TINY_VARIANTS_MAIN") == "1":  # the variants as the folder's own files (tests/tiny_manifest.py)
    json.dump({k: v for k, v in (("ngram", "aff4" if os.path.exists(os.path.join(MOD, "ngram4", "meta.json")) else None),
                                 ("experts", "c3" if os.path.exists(os.path.join(MOD, "store_c3", "meta.json")) else None)) if v},
              open(os.path.join(MOD, "_tiny_main.json"), "w"))
if FP8 and os.environ.get("LITE", "1") == "1" and os.path.exists(os.path.join(REPO, "python/convert/qwen4_moe/lite.py")):  # the light copies (mix rule), from the FP8 records
    run([sys.executable, os.path.join(REPO, "python/convert/qwen4_moe/lite.py"), "--model", MOD])
run([sys.executable, os.path.join(REPO, "tests/tiny_manifest.py"), MOD])
print(f"{MOD}: tiny Qwen4-35B-A3B ({H} hidden, {NL} layers, {NE} experts top {cfg['num_experts_per_tok']}, n-gram {ng}, "
      f"{json.load(open(os.path.join(MOD, 'store', 'meta.json'))).get('format')} experts)")
