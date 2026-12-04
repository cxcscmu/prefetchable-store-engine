"""A tiny random Qwen4-35B-A3B release: the real config with tiny sizes, saved in the release's checkpoint layout
(Qwen4MoeForConditionalGeneration: model.language_model.*, model.visual.*), plus the release's tokenizer files.

  python tests/qwen4_moe/make_tiny_hf.py SRC OUT     # SRC: the release's config and tokenizer files (no weights needed)

Built with transformers' own Qwen4MoeForConditionalGeneration (5.26 and later), for the router trainer's CPU check
(train/README.md). The engine's tiny model is tests/qwen4_moe/make_tiny.py (a synthetic release run through the converter)."""
import json, os, shutil, sys

import torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

src, out = sys.argv[1], sys.argv[2]
cfg = AutoConfig.from_pretrained(src)
t = cfg.text_config
t.num_hidden_layers = 8
t.layer_types = t.layer_types[:8]
t.hidden_size = 64
t.num_experts, t.num_experts_per_tok = 32, 4
t.moe_intermediate_size = t.shared_expert_intermediate_size = 32
t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 32
t.linear_num_key_heads, t.linear_num_value_heads, t.linear_key_head_dim, t.linear_value_head_dim = 2, 4, 16, 16
t.hc_lowrank = 16
t.indexer_n_heads, t.indexer_head_dim = 2, 16
t.indexer_budget = 16  # below SEQ, so the indexer's selection matters in the smoke
t.ple_embed_dim = 64
t.ngram_vocab_size_base = 1000
t.split_ngram_parts = 4
t.rope_parameters["mrope_section"] = [2, 1, 1]
v = cfg.vision_config
v.depth, v.hidden_size, v.num_heads, v.intermediate_size, v.out_hidden_size = 1, 32, 2, 64, 64
torch.manual_seed(1)
m = Qwen4MoeForConditionalGeneration(cfg).to(torch.bfloat16)
with torch.no_grad():
    for n, p in m.named_parameters():
        p.normal_(0, 0.05)
os.makedirs(out, exist_ok=True)
# the release's own layout (not save_pretrained's reverse conversion): fused experts (mlp.experts.gate_up_proj /
# down_proj), the n-gram table in split_ngram_parts row shards, model.language_model.* / model.visual.* / lm_head, two files
from safetensors.torch import save_file

m.config.save_pretrained(out)
sd = {}
for k, t_ in m.state_dict().items():
    if k.endswith("ngram_embedding.weight"):
        for i, part in enumerate(t_.chunk(t.split_ngram_parts, dim=0)):
            sd[k.replace("ngram_embedding.weight", f"ngram_embedding.shard_{i}.weight")] = part.contiguous()
    else:
        sd[k] = t_.contiguous()
assert any(k.endswith("mlp.experts.gate_up_proj") for k in sd) and any(k.startswith("model.language_model.") for k in sd), list(sd)[:5]
keys = sorted(sd)
files = {"model-00001-of-00002.safetensors": keys[: len(keys) // 2], "model-00002-of-00002.safetensors": keys[len(keys) // 2 :]}
wmap = {}
for fn, ks in files.items():
    save_file({k: sd[k] for k in ks}, os.path.join(out, fn), metadata={"format": "pt"})
    wmap.update({k: fn for k in ks})
json.dump({"metadata": {"total_size": sum(v.numel() * v.element_size() for v in sd.values())}, "weight_map": wmap}, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
for f in ("tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py", "tokenizer_config.json", "generation_config.json"):
    shutil.copy(os.path.join(src, f), out)
shutil.copytree(os.path.join(src, "tokenizer-compat"), os.path.join(out, "tokenizer-compat"), dirs_exist_ok=True)
print(json.dumps({"out": out, "params": sum(p.numel() for p in m.parameters()), "files": sorted(os.listdir(out))}))
