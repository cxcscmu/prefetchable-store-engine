// What each family does with every field of a release's config.json, in one table per family (config_rules), and the
// check Manifest::engine_cfg runs at open (config_check). A field is one of:
//   read     the family's configuration is built from it (Manifest::engine_cfg), or engine_cfg checks it against the
//            manifest; validated there
//   fixed    it changes what the model computes, but the family's code implements one value: the release must have
//            that value (absent: the reference implementation's default, which is that value), else the folder is refused
//   free     it does not change what the engine computes: token ids, dtype hints, generation and training settings, the
//            vision tower and the MTP head the converters leave out
// A field in no table is unknown: the open goes on with a warning on stderr naming it (a newer release may add fields
// that matter; compare them with the family's code before trusting the output).
//
// Paths are dotted ("text_config.rope_parameters.rope_type"); "X.*" covers everything under X. Lists are leaves.
// Fixed values are JSON text, compared by value (1e-06 == 1e-6).
#include <cmath>
#include <cstdio>
#include <mutex>
#include <set>

#include "manifest.h"

namespace ms {

// ---------------------------------------------------------------------------------------------- fields every family allows
// (prefix "text_config." is added for the text-config forms)
static const char* const COMMON_FREE[] = {"architectures", "transformers_version", "dtype", "torch_dtype", "_name_or_path", "use_cache",
                                          "bos_token_id", "pad_token_id", "initializer_range"};

// ---------------------------------------------------------------------------------------------- qwen3_5_moe (Qwen3.6-35B-A3B)
// Math as mlx-vlm's qwen3_5_moe (src/models/qwen3_5_moe/qwen3_5_moe.cpp): Gated DeltaNet and gated full attention,
// zero-centred RMSNorms, SwiGLU experts and shared expert, softmax router with top-k (renormalised by norm_topk_prob),
// partial RoPE without scaling, a separate output head.
static const std::vector<ConfigRule> QWEN35 = {
    {"model_type", 'f', "\"qwen3_5_moe\"", "the family string"},
    {"text_config.model_type", 'f', "\"qwen3_5_moe_text\"", "the text model of the family"},
    {"text_config.hidden_size", 'r', "", "checked against the manifest's model.hidden"},
    {"text_config.vocab_size", 'r', "", "checked against the manifest's model.vocab"},
    {"text_config.num_experts", 'r', "", "checked against the manifest's experts_per_layer"},
    {"text_config.num_experts_per_tok", 'r', "", "checked against the manifest's top_k"},
    {"text_config.num_hidden_layers", 'r', "", "checked against the manifest's physical_layers"},
    {"text_config.layer_types", 'r', "", "checked against the manifest's model.layer_types (linear_attention L, full_attention F)"},
    {"text_config.full_attention_interval", 'r', "", "checked against the manifest's model.layer_types"},
    {"text_config.moe_intermediate_size", 'r', "", "cfg moe_inter"},
    {"text_config.shared_expert_intermediate_size", 'r', "", "cfg shared_inter"},
    {"text_config.norm_topk_prob", 'r', "", "cfg norm_topk"},
    {"text_config.linear_num_key_heads", 'r', "", "cfg lin_nk"},
    {"text_config.linear_num_value_heads", 'r', "", "cfg lin_nv"},
    {"text_config.linear_key_head_dim", 'r', "", "cfg lin_dk"},
    {"text_config.linear_value_head_dim", 'r', "", "cfg lin_dv"},
    {"text_config.linear_conv_kernel_dim", 'r', "", "cfg conv_k"},
    {"text_config.num_attention_heads", 'r', "", "cfg n_heads"},
    {"text_config.num_key_value_heads", 'r', "", "cfg n_kv"},
    {"text_config.head_dim", 'r', "", "cfg head_dim"},
    {"text_config.partial_rotary_factor", 'r', "", "cfg rot_dim (must equal rope_parameters.partial_rotary_factor when both are given)"},
    {"text_config.rope_parameters.partial_rotary_factor", 'r', "", "cfg rot_dim"},
    {"text_config.rope_parameters.rope_theta", 'r', "", "cfg rope_theta"},
    {"text_config.rope_theta", 'r', "", "cfg rope_theta (must equal rope_parameters.rope_theta when both are given)"},
    {"text_config.rms_norm_eps", 'r', "", "cfg eps"},
    {"tie_word_embeddings", 'f', "false", "the output head is its own matrix (lm_head.weight)"},
    {"text_config.tie_word_embeddings", 'f', "false", "the output head is its own matrix (lm_head.weight)"},
    {"text_config.hidden_act", 'f', "\"silu\"", "SwiGLU in the experts and the shared expert"},
    {"text_config.attention_bias", 'f', "false", "no biases in the attention projections"},
    {"text_config.attn_output_gate", 'f', "true", "gated full attention (q_proj gives the query and its sigmoid gate)"},
    {"text_config.rope_parameters.rope_type", 'f', "\"default\"", "RoPE without scaling"},
    {"text_config.rope_parameters.type", 'f', "\"default\"", "RoPE without scaling"},
    {"text_config.rope_scaling", 'f', "null", "RoPE without scaling"},
    {"text_config.mamba_ssm_dtype", 'f', "\"float32\"", "the Gated DeltaNet recurrent state is kept in fp32"},
    {"text_config.use_sliding_window", 'f', "false", "full attention over every position"},
    {"text_config.sliding_window", 'f', "null", "full attention over every position"},
    {"text_config.decoder_sparse_step", 'f', "1", "every layer has the MoE block"},
    {"text_config.mlp_only_layers", 'f', "[]", "every layer has the MoE block"},
    {"text_config.rope_parameters.mrope_section", 'a', "", "text positions: the three sections rotate by the same position (plain RoPE)"},
    {"text_config.rope_parameters.mrope_interleaved", 'a', "", "text positions: the three sections rotate by the same position (plain RoPE)"},
    {"text_config.eos_token_id", 'a', "", "a token id (generation)"},
    {"text_config.attention_dropout", 'a', "", "training only"},
    {"text_config.router_aux_loss_coef", 'a', "", "training only"},
    {"text_config.output_router_logits", 'a', "", "training only"},
    {"text_config.max_position_embeddings", 'a', "", "a length limit, not part of the arithmetic (no RoPE scaling)"},
    {"text_config.mtp_num_hidden_layers", 'a', "", "the MTP head, left out by the converter"},
    {"text_config.mtp_use_dedicated_embeddings", 'a', "", "the MTP head, left out by the converter"},
    {"eos_token_id", 'a', "", "a token id (generation)"},
    {"image_token_id", 'a', "", "the vision tower, left out (text only)"},
    {"video_token_id", 'a', "", "the vision tower, left out (text only)"},
    {"vision_start_token_id", 'a', "", "the vision tower, left out (text only)"},
    {"vision_end_token_id", 'a', "", "the vision tower, left out (text only)"},
    {"vision_config.*", 'a', "", "the vision tower, left out (text only)"},
    // the FP8 release (Qwen3.6-35B-A3B-FP8): the converter copies the experts' E4M3 bytes and block scales into fp8_block
    // records (the manifest's record format says how they are read) and dequantises the other FP8 matrices to bf16
    {"quantization_config.quant_method", 'a', "", "the manifest's record format says how the expert bytes are read"},
    {"quantization_config.fmt", 'f', "\"e4m3\"", "the fp8_block records' codes are E4M3"},
    {"quantization_config.weight_block_size", 'f', "[128, 128]", "one scale per 128 x 128 block (fp8_block, group 128)"},
    {"quantization_config.activation_scheme", 'a', "", "the engine quantises activations its own way (--prec)"},
    {"quantization_config.modules_to_not_convert", 'a', "", "the vision tower's modules, left out (text only)"},
};

// ---------------------------------------------------------------------------------------------- qwen4_exp (Qwen3.8-Flash-Next)
// src/models/qwen4_exp: the 35B's Gated DeltaNet (sigmoid or silu output gate by output_gate_type), QSA attention (gated,
// partial RoPE without scaling, an indexer), four hyper-connection streams, one PLE layer with the n-gram rows, the same
// MoE block.
static const std::vector<ConfigRule> QWEN4 = {
    {"model_type", 'f', "\"qwen4_exp\"", "the family string"},
    {"text_config.model_type", 'f', "\"qwen4_exp_text\"", "the text model of the family"},
    {"text_config.hidden_size", 'r', "", "checked against the manifest's model.hidden"},
    {"text_config.vocab_size", 'r', "", "checked against the manifest's model.vocab"},
    {"text_config.num_experts", 'r', "", "checked against the manifest's experts_per_layer"},
    {"text_config.num_experts_per_tok", 'r', "", "checked against the manifest's top_k"},
    {"text_config.num_hidden_layers", 'r', "", "checked against the manifest's physical_layers"},
    {"text_config.layer_types", 'r', "", "checked against the manifest's model.layer_types (linear_attention L, full_attention Q)"},
    {"text_config.full_attention_interval", 'r', "", "checked against the manifest's model.layer_types"},
    {"text_config.hc_count", 'r', "", "cfg hc"},
    {"text_config.hc_lowrank", 'r', "", "cfg hc_low"},
    {"text_config.moe_intermediate_size", 'r', "", "cfg moe_inter"},
    {"text_config.shared_expert_intermediate_size", 'r', "", "cfg shared_inter"},
    {"text_config.norm_topk_prob", 'r', "", "cfg norm_topk"},
    {"text_config.linear_num_key_heads", 'r', "", "cfg lin_nk"},
    {"text_config.linear_num_value_heads", 'r', "", "cfg lin_nv"},
    {"text_config.linear_key_head_dim", 'r', "", "cfg lin_dk"},
    {"text_config.linear_value_head_dim", 'r', "", "cfg lin_dv"},
    {"text_config.linear_conv_kernel_dim", 'r', "", "cfg conv_k"},
    {"text_config.output_gate_type", 'r', "", "cfg gate (\"sigmoid\" or \"silu\", anything else refused; absent: hidden_act, as in transformers)"},
    {"text_config.num_attention_heads", 'r', "", "cfg n_heads"},
    {"text_config.num_key_value_heads", 'r', "", "cfg n_kv"},
    {"text_config.head_dim", 'r', "", "cfg head_dim"},
    {"text_config.partial_rotary_factor", 'r', "", "cfg rot_dim (must equal rope_parameters.partial_rotary_factor when both are given)"},
    {"text_config.rope_parameters.partial_rotary_factor", 'r', "", "cfg rot_dim"},
    {"text_config.rope_parameters.rope_theta", 'r', "", "cfg rope_theta"},
    {"text_config.rope_theta", 'r', "", "cfg rope_theta (must equal rope_parameters.rope_theta when both are given)"},
    {"text_config.indexer_n_heads", 'r', "", "cfg ix_heads"},
    {"text_config.indexer_kv_heads", 'r', "", "cfg ix_kv"},
    {"text_config.indexer_head_dim", 'r', "", "cfg ix_dim"},
    {"text_config.indexer_budget", 'r', "", "cfg ix_budget"},
    {"text_config.indexer_compress_ratio", 'r', "", "cfg ix_ratio"},
    {"text_config.ple_layer_ids", 'r', "", "cfg ple_layer (one layer)"},
    {"text_config.ple_embed_dim", 'r', "", "cfg ple_dim"},
    {"text_config.ple_conv_kernel_size", 'r', "", "cfg ple_conv_k"},
    {"text_config.ngram_size", 'r', "", "cfg ng_size"},
    {"text_config.heads_per_ngram", 'r', "", "cfg ng_hpn"},
    {"text_config.ngram_vocab_size_base", 'r', "", "cfg ng_base"},
    {"text_config.make_ngram_vocab_size_divisible_by", 'r', "", "cfg ng_div"},
    {"text_config.seed", 'r', "", "cfg ng_seed (the n-gram hash multipliers)"},
    {"text_config.eos_token_id", 'r', "", "cfg eos"},
    {"text_config.rms_norm_eps", 'r', "", "cfg eps"},
    {"tie_word_embeddings", 'f', "false", "the output head is its own matrix (lm_head.weight)"},
    {"text_config.tie_word_embeddings", 'f', "false", "the output head is its own matrix (lm_head.weight)"},
    {"text_config.hidden_act", 'f', "\"silu\"", "SwiGLU in the experts and the shared expert"},
    {"text_config.attention_bias", 'f', "false", "no biases in the attention projections"},
    {"text_config.attn_output_gate", 'f', "true", "QSA attention has a sigmoid output gate"},
    {"text_config.rope_parameters.rope_type", 'f', "\"default\"", "RoPE without scaling"},
    {"text_config.rope_parameters.type", 'f', "\"default\"", "RoPE without scaling"},
    {"text_config.rope_scaling", 'f', "null", "RoPE without scaling"},
    {"text_config.mamba_ssm_dtype", 'f', "\"float32\"", "the Gated DeltaNet recurrent state is kept in fp32"},
    {"text_config.use_sliding_window", 'f', "false", "no sliding window (the indexer selects blocks)"},
    {"text_config.sliding_window", 'f', "null", "no sliding window (the indexer selects blocks)"},
    {"text_config.decoder_sparse_step", 'f', "1", "every layer has the MoE block"},
    {"text_config.mlp_only_layers", 'f', "[]", "every layer has the MoE block"},
    {"text_config.rope_parameters.mrope_section", 'a', "", "text positions: the three sections rotate by the same position (plain RoPE)"},
    {"text_config.rope_parameters.mrope_interleaved", 'a', "", "text positions: the three sections rotate by the same position (plain RoPE)"},
    {"text_config.split_ngram_parts", 'a', "", "how the release splits the n-gram table into tensors (the converter joins them)"},
    {"text_config.attention_dropout", 'a', "", "training only"},
    {"text_config.router_aux_loss_coef", 'a', "", "training only"},
    {"text_config.output_router_logits", 'a', "", "training only"},
    {"text_config.max_position_embeddings", 'a', "", "a length limit, not part of the arithmetic (no RoPE scaling)"},
    {"text_config.mtp_num_hidden_layers", 'a', "", "the MTP head, left out by the converter"},
    {"text_config.mtp_use_dedicated_embeddings", 'a', "", "the MTP head, left out by the converter"},
    {"text_config.mtp.*", 'a', "", "the MTP head, left out by the converter"},
    {"language_model_only", 'a', "", "whether the release has the vision tower; the converter leaves it out either way"},
    // the FP8 release (Qwen4-35B-A3B-FP8): the converter copies the experts' E4M3 bytes and block scales into fp8_block
    // records and the n-gram table's E4M3 rows with its one scale (the manifest's record format and extras.ngram say how
    // they are read); every other tensor of that release is bf16, as in the bf16 release
    {"quantization_config.quant_method", 'a', "", "the manifest's record format and n-gram precision say how the bytes are read"},
    {"quantization_config.fmt", 'f', "\"e4m3\"", "the fp8_block records' and the n-gram rows' codes are E4M3"},
    {"quantization_config.weight_block_size", 'f', "[128, 128]", "one scale per 128 x 128 block (fp8_block, group 128)"},
    {"quantization_config.weight_per_tensor", 'f', "false", "block scales for the experts (fp8_block)"},
    {"quantization_config.act_per_tensor", 'a', "", "the engine quantises activations its own way (--prec)"},
    {"quantization_config.activation_scheme", 'a', "", "the engine quantises activations its own way (--prec)"},
    {"quantization_config.modules_to_convert", 'a', "", "the n-gram table in FP8 with one scale (extras.ngram precision fp8_e4m3_rows)"},
    {"quantization_config.modules_to_not_convert", 'a', "", "the modules kept bf16, read as the bf16 release's"},
    {"eos_token_id", 'a', "", "a token id (generation)"},
    {"image_token_id", 'a', "", "the vision tower, left out (text only)"},
    {"video_token_id", 'a', "", "the vision tower, left out (text only)"},
    {"vision_start_token_id", 'a', "", "the vision tower, left out (text only)"},
    {"vision_end_token_id", 'a', "", "the vision tower, left out (text only)"},
    {"vision_config.*", 'a', "", "the vision tower, left out (text only)"},
};

// ---------------------------------------------------------------------------------------------- inkling2_loop (Inkling 2 Mini)
// Math as mlx-lm PR 2086 (src/models/inkling2_loop/inkling2_loop.cpp): no attention biases, the value norm without a
// weight, normalised depth-attention values, no shared expert, a sigmoid router with a gate bias, a fixed three-pass
// loop; the draft head (ink_draft.h) is the released DSpark block drafter with its sizes in the code.
static const std::vector<ConfigRule> INKLING = {
    {"model_type", 'f', "\"inkling2_loop\"", "the family string"},
    {"text_config.model_type", 'f', "\"inkling2_loop_text\"", "the text model of the family"},
    {"eos_token_id", 'r', "", "cfg eos"},
    {"text_config.hidden_size", 'r', "", "checked against the manifest's model.hidden"},
    {"text_config.vocab_size", 'r', "", "checked against the manifest's model.vocab"},
    {"text_config.unpadded_vocab_size", 'r', "", "checked against the manifest's model.vocab_unpadded"},
    {"text_config.n_routed_experts", 'r', "", "checked against the manifest's experts_per_layer"},
    {"text_config.num_experts_per_tok", 'r', "", "checked against the manifest's top_k"},
    {"text_config.num_hidden_layers", 'r', "", "checked against the manifest's physical_layers"},
    {"text_config.local_layer_ids", 'r', "", "checked against the manifest's model.layer_types (G: not listed)"},
    {"text_config.route_scale", 'r', "", "checked against the manifest's experts.route_scale"},
    {"text_config.mlp_gate_softcap", 'r', "", "cfg gate_cap (checked against the manifest's experts.activation_caps)"},
    {"text_config.mlp_up_softcap", 'r', "", "cfg up_cap (checked against the manifest's experts.activation_caps)"},
    {"text_config.intermediate_size", 'r', "", "cfg inter"},
    {"text_config.num_attention_heads", 'r', "", "cfg heads"},
    {"text_config.num_key_value_heads", 'r', "", "cfg kv_heads"},
    {"text_config.head_dim", 'r', "", "cfg head_dim"},
    {"text_config.swa_num_attention_heads", 'r', "", "must equal num_attention_heads (one head layout for both attentions)"},
    {"text_config.swa_num_key_value_heads", 'r', "", "must equal num_key_value_heads (one head layout for both attentions)"},
    {"text_config.swa_head_dim", 'r', "", "must equal head_dim (one head layout for both attentions)"},
    {"text_config.d_rel", 'r', "", "cfg d_rel"},
    {"text_config.rel_extent", 'r', "", "cfg rel_extent"},
    {"text_config.sliding_window_size", 'r', "", "cfg window"},
    {"text_config.loop_config.gate_rank", 'r', "", "cfg gate_rank"},
    {"text_config.loop_config.core_start", 'r', "", "cfg core_start"},
    {"text_config.loop_config.core_end", 'r', "", "cfg core_end"},
    {"text_config.loop_config.num_passes", 'r', "", "cfg passes"},
    {"text_config.n_layers_per_attn_res_block", 'r', "", "cfg block"},
    {"text_config.final_logit_softcapping", 'r', "", "cfg softcap"},
    {"text_config.rms_norm_eps", 'r', "", "cfg eps"},
    {"text_config.qk_l2_clip_threshold", 'r', "", "cfg qk_clip"},
    {"text_config.rel_l2_clip_threshold", 'r', "", "cfg rel_clip"},
    {"text_config.log_scaling_n_floor", 'r', "", "cfg log_floor"},
    {"text_config.log_scaling_alpha", 'r', "", "cfg log_alpha"},
    {"text_config.sconv_kernel_size", 'r', "", "cfg sconv"},
    {"text_config.q_bias", 'f', "false", "no query bias"},
    {"text_config.o_bias", 'f', "false", "no output-projection bias"},
    {"text_config.use_value_norm_no_gamma", 'f', "true", "the values' RMSNorm has no weight"},
    {"text_config.attn_res_normalize_values", 'f', "true", "depth attention normalises its sources"},
    {"text_config.n_shared_experts", 'f', "0", "no shared expert"},
    {"text_config.use_gate_bias", 'f', "true", "the router adds its gate bias before the top-k"},
    {"text_config.loop_config.is_varloop", 'f', "false", "a fixed number of passes over the core layers"},
    {"quantization_config.quant_method", 'f', "\"modelopt\"", "the released NVFP4 / MXFP8 expert bytes are copied as they are"},
    {"quantization_config.quant_algo", 'f', "\"NVFP4\"", "the released NVFP4 / MXFP8 expert bytes are copied as they are"},
    {"mtp_config.hidden_size", 'r', "", "the draft head: must equal text_config.hidden_size"},
    {"mtp_config.num_hidden_layers", 'f', "3", "the draft head's layers (ink_draft.h)"},
    {"mtp_config.num_attention_heads", 'f', "24", "the draft head's query heads (ink_draft.h)"},
    {"mtp_config.num_key_value_heads", 'f', "8", "the draft head's key-value heads (ink_draft.h)"},
    {"mtp_config.head_dim", 'f', "128", "the draft head's head size (ink_draft.h)"},
    {"mtp_config.intermediate_size", 'f', "9216", "the draft head's SwiGLU width (ink_draft.h)"},
    {"mtp_config.rms_norm_eps", 'f', "1e-06", "the draft head's norms (ink_draft.h)"},
    {"mtp_config.rope_theta", 'f', "1000000.0", "the draft head's RoPE (ink_draft.h)"},
    {"mtp_config.local_layer_ids", 'f', "[0, 2]", "the draft head's sliding layers (ink_draft.cpp)"},
    {"mtp_config.sliding_window_size", 'f', "1024", "the draft head's window (ink_draft.h)"},
    {"mtp_config.block_size", 'f', "8", "the draft head's block of slots (ink_draft.h)"},
    {"mtp_config.markov_rank", 'f', "256", "the draft head's Markov RNN (ink_draft.h)"},
    {"mtp_config.markov_head_type", 'f', "\"rnn_hidden\"", "the draft head's Markov RNN (ink_draft.cpp)"},
    {"mtp_config.target_layer_ids", 'f', "[5, 23, 41, 48]", "the draft head's features: applications 5, 23, 41 and the final norm"},
    {"mtp_config.q_bias", 'f', "false", "the draft head: no query bias"},
    {"mtp_config.o_bias", 'f', "false", "the draft head: no output-projection bias"},
    {"mtp_config.max_position_embeddings", 'a', "", "a length limit"},
    {"mtp_config.torch_dtype", 'a', "", "a dtype hint"},
    {"text_config.model_max_length", 'a', "", "a length limit"},
    {"image_token_id", 'a', "", "the vision tower, left out (text only)"},
    {"vision_config.*", 'a', "", "the vision tower, left out (text only)"},
};

// ---------------------------------------------------------------------------------------------- qwen4_moe (Qwen4-35B-A3B)
// transformers' Qwen4Moe classes are the Qwen4Exp classes unchanged (modular_qwen4_moe.py subclasses them without an
// override; the text config only sets other defaults, which config.json gives explicitly or engine_cfg reads): the same
// table, the family's own model_type strings
static std::vector<ConfigRule> qwen4_moe_rules() {
  std::vector<ConfigRule> r = QWEN4;
  for (auto& x : r) {
    if (x.path == "model_type") x.want = "\"qwen4_moe\"";
    if (x.path == "text_config.model_type") x.want = "\"qwen4_moe_text\"";
  }
  return r;
}
static const std::vector<ConfigRule> QWEN4MOE = qwen4_moe_rules();

const std::vector<ConfigRule>& config_rules(const std::string& family) {
  static const std::vector<ConfigRule> none;
  if (family == "qwen3_5_moe") return QWEN35;
  if (family == "qwen4_exp") return QWEN4;
  if (family == "qwen4_moe") return QWEN4MOE;
  if (family == "inkling2_loop") return INKLING;
  return none;
}

// ---------------------------------------------------------------------------------------------- the check
std::string json_text(const Json& v) {
  switch (v.kind) {
    case Json::NUL: return "null";
    case Json::BOOL: return v.b ? "true" : "false";
    case Json::NUM: return v.text;
    case Json::STR: return "\"" + v.text + "\"";
    case Json::ARR: {
      std::string s = "[";
      for (size_t i = 0; i < v.arr.size(); i++) s += (i ? ", " : "") + json_text(v.arr[i]);
      return s + "]";
    }
    case Json::OBJ: {
      std::string s = "{";
      for (size_t i = 0; i < v.obj.size(); i++) s += (i ? ", \"" : "\"") + v.obj[i].first + "\": " + json_text(v.obj[i].second);
      return s + "}";
    }
  }
  return "";
}

static bool same(const Json& a, const Json& b) {
  if (a.kind != b.kind) return false;
  switch (a.kind) {
    case Json::NUL: return true;
    case Json::BOOL: return a.b == b.b;
    case Json::NUM: return a.num == b.num;
    case Json::STR: return a.text == b.text;
    case Json::ARR:
      if (a.arr.size() != b.arr.size()) return false;
      for (size_t i = 0; i < a.arr.size(); i++)
        if (!same(a.arr[i], b.arr[i])) return false;
      return true;
    case Json::OBJ:
      if (a.obj.size() != b.obj.size()) return false;
      for (auto& kv : a.obj) {
        const Json* o = b.get(kv.first);
        if (!o || !same(kv.second, *o)) return false;
      }
      return true;
  }
  return false;
}

namespace {
struct Walk {
  const std::string& family;
  const std::vector<ConfigRule>& rules;
  std::set<std::string> free_common;
  std::vector<std::string>& unknown;
  std::string err;
  const ConfigRule* rule(const std::string& p) const {
    for (auto& r : rules)
      if (r.path == p) return &r;
    return nullptr;
  }
  bool covered(const std::string& p) const {  // under an "X.*" rule
    for (auto& r : rules)
      if (r.path.size() > 2 && r.path.compare(r.path.size() - 2, 2, ".*") == 0 && p.compare(0, r.path.size() - 1, r.path, 0, r.path.size() - 1) == 0)
        return true;
    return false;
  }
  void node(const std::string& p, const Json& v) {
    if (!err.empty()) return;
    if (const ConfigRule* r = rule(p)) {
      if (r->use != 'f') return;
      Json want;
      std::string perr;
      if (!json_parse(r->want, want, perr)) {
        err = "config rules of " + family + ": " + r->path + ": bad value " + r->want;
        return;
      }
      if (!same(v, want))
        err = "config.json: " + p + " is " + json_text(v) + ", but " + family + " computes " + r->want + " (" + r->why +
              "); a release with another value needs the family's code changed";
      return;
    }
    if (covered(p) || free_common.count(p)) return;
    if (v.kind == Json::OBJ) {
      for (auto& kv : v.obj) node(p + "." + kv.first, kv.second);
      return;
    }
    unknown.push_back(p);
  }
};
}  // namespace

bool config_check(const std::string& family, const Json& config, std::vector<std::string>& unknown, std::string& err) {
  unknown.clear();
  const auto& rules = config_rules(family);
  if (rules.empty() || config.kind != Json::OBJ) return true;  // no table, or no config.json beside the manifest
  Walk w{family, rules, {}, unknown, ""};
  for (const char* k : COMMON_FREE) {
    w.free_common.insert(k);
    w.free_common.insert(std::string("text_config.") + k);
  }
  for (auto& kv : config.obj) w.node(kv.first, kv.second);
  if (!w.err.empty()) {
    err = w.err;
    return false;
  }
  return true;
}

void config_warn_unknown(const std::string& dir, const std::vector<std::string>& unknown) {
  if (unknown.empty()) return;
  static std::mutex mu;
  static std::set<std::string> said;  // once per folder and list in a process (a front end may open a folder many times)
  std::string list;
  for (auto& u : unknown) list += (list.empty() ? "" : ", ") + u;
  std::lock_guard<std::mutex> lk(mu);
  if (!said.insert(dir + "|" + list).second) return;
  fprintf(stderr, "dmeng: warning: %s/config.json: fields this family does not know, not checked: %s\n", dir.c_str(), list.c_str());
}

}  // namespace ms
