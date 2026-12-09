#include "derive.h"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <algorithm>
#include <cstring>
#include <set>
#include <vector>

#include "files.h"

namespace ms {

namespace {

struct Ctx {
  const SafeTensors& st;
  DmWriter& w;
  DeriveStats& s;
  std::string& err;
  // a mixed file (resident_q4m): the matrix-name suffixes kept at 8 bits, how many matrices each entry matched, and the
  // release keys of the kept matrices (their entries in a calibrated export are left unused)
  const std::vector<std::string>* keep = nullptr;
  std::vector<int> keep_hits = {};
  std::set<std::string> kept_bases = {};
};

bool fail(Ctx& c, const std::string& m) {
  if (c.err.empty()) c.err = m;
  return false;
}

const StTensor* need(Ctx& c, const std::string& key) {
  const StTensor* t = c.st.find(key);
  if (!t) fail(c, c.st.path + ": missing tensor " + key);
  return t;
}

Src src_of(const StTensor& t) { return t.dtype == "BF16" ? Src::BF16 : t.dtype == "F16" ? Src::F16 : Src::F32; }

bool read_f32(Ctx& c, const StTensor& t, std::vector<float>& out) {
  int64_t n = t.numel();
  out.resize(n);
  if (t.dtype == "F32") return c.st.read(t, out.data(), c.err);
  if (t.dtype != "BF16" && t.dtype != "F16") return fail(c, t.name + ": unsupported dtype " + t.dtype);
  std::vector<uint16_t> raw(n);
  if (!c.st.read(t, raw.data(), c.err)) return false;
  for (int64_t i = 0; i < n; i++) out[i] = t.dtype == "BF16" ? bf16_bits_to_f32(raw[i]) : f16_bits_to_f32(raw[i]);
  return true;
}

// f32 tensor (widened exactly from bf16 / f16), optionally + 1 (zero-centred norms), optionally reshaped
bool put_f32(Ctx& c, const std::string& name, const std::string& key, bool plus1 = false, std::vector<int64_t> shape = {}) {
  const StTensor* t = need(c, key);
  if (!t) return false;
  std::vector<float> v;
  if (!read_f32(c, *t, v)) return false;
  if (plus1)
    for (auto& x : v) x = x + 1.0f;
  if (shape.empty()) shape = t->shape;
  c.s.tensors++;
  return c.w.add(name, "f32", v.data(), v.size() * 4, shape) || fail(c, "write failed: " + name);
}

// bf16 tensor: the release's bytes (or round-to-nearest-even from f32, as mx astype does)
bool put_bf16(Ctx& c, const std::string& name, const std::string& key) {
  const StTensor* t = need(c, key);
  if (!t) return false;
  std::vector<uint16_t> v(t->numel());
  if (t->dtype == "BF16") {
    if (!c.st.read(*t, v.data(), c.err)) return false;
  } else {
    std::vector<float> f;
    if (!read_f32(c, *t, f)) return false;
    for (size_t i = 0; i < f.size(); i++) v[i] = f32_to_bf16_bits(f[i]);
  }
  c.s.tensors++;
  return c.w.add(name, "bf16", v.data(), v.size() * 2, t->shape) || fail(c, "write failed: " + name);
}

// an 8-bit (or 4-bit) affine matrix NAME.q / .s / .b from a 2-D tensor, read and quantised in row blocks
bool put_q(Ctx& c, const std::string& name, const std::string& key, Rule rule, int bits = 8, const char* qsuffix = ".q") {
  const StTensor* t = need(c, key);
  if (!t) return false;
  if (t->shape.size() != 2 || t->shape[1] % 64) return fail(c, key + ": not a [R, C % 64 == 0] matrix");
  const int64_t R = t->shape[0], C = t->shape[1], NG = C / 64, es = t->dtype == "F32" ? 4 : 2;
  const int64_t cb = bits == 8 ? C : C / 2;
  std::vector<uint16_t> S(R * NG), B(R * NG);
  int64_t block = std::max<int64_t>(1, (32ll << 20) / (C * es));
  std::vector<uint8_t> src(block * C * es), codes(block * cb);
  if (!c.w.begin(name + qsuffix, "u8", R * cb, {R, cb})) return fail(c, "write failed: " + name);
  for (int64_t r0 = 0; r0 < R; r0 += block) {
    int64_t n = std::min(block, R - r0);
    uint64_t off = c.st.data_offset(*t) + (uint64_t)(r0 * C * es);
    uint64_t want = n * C * es, got = 0;
    while (got < want) {
      ssize_t k = pread(c.st.fd, src.data() + got, want - got, off + got);
      if (k <= 0) return fail(c, "short read of " + key);
      got += k;
    }
    quantize_rows(src.data(), src_of(*t), (int)n, (int)C, bits, rule, codes.data(), S.data() + r0 * NG, B.data() + r0 * NG, 0,
                  (int)n, &c.s.q);
    if (!c.w.append(codes.data(), n * cb)) return fail(c, "write failed: " + name);
  }
  if (!c.w.finish() || !c.w.add(name + ".s", "f16", S.data(), S.size() * 2, {R, NG}) ||
      !c.w.add(name + ".b", "f16", B.data(), B.size() * 2, {R, NG}))
    return fail(c, "write failed: " + name);
  c.s.matrices++;
  c.s.tensors += 3;
  return true;
}

// the same for an in-memory f16 matrix [R, C] (router blocks)
bool put_q_mem(DmWriter& w, DeriveStats& s, const std::string& name, const uint16_t* f16, int64_t R, int64_t C, int bits,
               const char* qsuffix, std::string& err) {
  const int64_t NG = C / 64, cb = bits == 8 ? C : C / 2;
  std::vector<uint8_t> codes(R * cb);
  std::vector<uint16_t> S(R * NG), B(R * NG);
  quantize_rows(f16, Src::F16, (int)R, (int)C, bits, Rule::F16, codes.data(), S.data(), B.data(), 0, (int)R, &s.q);
  if (!w.add(name + qsuffix, "u8", codes.data(), codes.size(), {R, cb}) || !w.add(name + ".s", "f16", S.data(), S.size() * 2, {R, NG}) ||
      !w.add(name + ".b", "f16", B.data(), B.size() * 2, {R, NG})) {
    err = "write failed: " + name;
    return false;
  }
  s.matrices++;
  s.tensors += 3;
  return true;
}

// a calibrated 4-bit matrix NAME.q4 / .s / .b copied as stored from a calibrated export (see derive.h); key = the release's
// tensor, whose shape [R, C] the export's codes [R, C/2], scales and biases [R, C/64] and BASE.shape must match
bool put_q4_cal(Ctx& c, const SafeTensors& cal, std::set<std::string>& used, const std::string& name, const std::string& key) {
  const StTensor* t = need(c, key);
  if (!t) return false;
  if (t->shape.size() != 2 || t->shape[1] % 64) return fail(c, key + ": not a [R, C % 64 == 0] matrix");
  const int64_t R = t->shape[0], C = t->shape[1], NG = C / 64;
  if (key.size() < 8 || key.compare(key.size() - 7, 7, ".weight")) return fail(c, key + ": not a .weight key");
  const std::string base = key.substr(0, key.size() - 7);
  const StTensor *q = cal.find(base + ".codes"), *s = cal.find(base + ".scales"), *b = cal.find(base + ".biases"),
                 *sh = cal.find(base + ".shape");
  if (!q || !s || !b || !sh) return fail(c, cal.path + ": missing calibrated tensors for " + base);
  auto is = [](const StTensor* x, const char* dt, std::vector<int64_t> shp) { return x->dtype == dt && x->shape == shp; };
  if (!is(q, "U8", {R, C / 2}) || !is(s, "F16", {R, NG}) || !is(b, "F16", {R, NG}) || !is(sh, "I64", {2}))
    return fail(c, cal.path + ": " + base + ": dtype or shape does not match the release's [" + std::to_string(R) + ", " +
                       std::to_string(C) + "]");
  int64_t rc[2];
  if (!cal.read(*sh, rc, c.err)) return false;
  if (rc[0] != R || rc[1] != C) return fail(c, cal.path + ": " + base + ".shape differs from the release");
  std::vector<uint8_t> codes(R * C / 2);
  std::vector<uint16_t> S(R * NG), B(R * NG);
  if (!cal.read(*q, codes.data(), c.err) || !cal.read(*s, S.data(), c.err) || !cal.read(*b, B.data(), c.err)) return false;
  if (!c.w.add(name + ".q4", "u8", codes.data(), codes.size(), {R, C / 2}) || !c.w.add(name + ".s", "f16", S.data(), S.size() * 2, {R, NG}) ||
      !c.w.add(name + ".b", "f16", B.data(), B.size() * 2, {R, NG}))
    return fail(c, "write failed: " + name);
  if (!used.insert(base).second) return fail(c, base + ": used twice");
  c.s.matrices++;
  c.s.tensors += 3;
  c.s.calibrated++;
  return true;
}

// one affine matrix of an in-memory file: at 8 bits (NAME.q) where a mixed file's rule keeps it, else at `bits` (NAME.q4
// at 4), from a calibrated export's codes when one is given (4 bits only)
bool put_mat(Ctx& c, const std::string& name, const std::string& key, Rule rule, int bits, const SafeTensors* cal, std::set<std::string>* used) {
  if (c.keep) {
    bool kept = false;
    for (size_t i = 0; i < c.keep->size(); i++) {
      const std::string& e = (*c.keep)[i];
      if (name == e || (name.size() > e.size() && name.compare(name.size() - e.size() - 1, std::string::npos, "." + e) == 0)) {
        c.keep_hits[i]++;
        kept = true;
      }
    }
    if (kept) {
      if (key.size() > 7 && key.compare(key.size() - 7, 7, ".weight") == 0) c.kept_bases.insert(key.substr(0, key.size() - 7));
      return put_q(c, name, key, rule, 8, ".q");
    }
  }
  return cal ? put_q4_cal(c, *cal, *used, name, key) : put_q(c, name, key, rule, bits, bits == 4 ? ".q4" : ".q");
}

bool resident_qwen3_5_moe(Ctx& c, const Manifest& m, Rule F, int bits, const SafeTensors* cal = nullptr,
                          std::set<std::string>* used = nullptr) {
  const std::string P = "model.language_model.";
  // every affine matrix of the 8-bit recipe at `bits` (the call sites below pass bits and the suffix through this);
  // with a calibrated export, its codes / scales / biases instead of today's quantiser; a mixed file's kept ones at 8
  auto put_q = [&](Ctx& cc, const std::string& name, const std::string& key, Rule rule) { return put_mat(cc, name, key, rule, bits, cal, used); };
  for (int L = 0; L < m.physical_layers; L++) {
    std::string p = P + "layers." + std::to_string(L) + ".", s = std::to_string(L) + ".";
    if (!put_f32(c, s + "ln_in", p + "input_layernorm.weight", true) || !put_f32(c, s + "ln_post", p + "post_attention_layernorm.weight", true))
      return false;
    if (m.layer_types[L] == 'L') {
      std::string a = p + "linear_attn.";
      const StTensor* cw = need(c, a + "conv1d.weight");
      if (!cw) return false;
      if (!put_q(c, s + "qkv", a + "in_proj_qkv.weight", F) || !put_q(c, s + "z", a + "in_proj_z.weight", F) ||
          !put_bf16(c, s + "a", a + "in_proj_a.weight") || !put_bf16(c, s + "b", a + "in_proj_b.weight") ||
          !put_f32(c, s + "conv", a + "conv1d.weight", false, {cw->shape[0], cw->shape[2]}) || !put_f32(c, s + "A_log", a + "A_log") ||
          !put_f32(c, s + "dt_bias", a + "dt_bias") || !put_f32(c, s + "gnorm", a + "norm.weight") ||
          !put_q(c, s + "o", a + "out_proj.weight", F))
        return false;
    } else {
      std::string a = p + "self_attn.";
      if (!put_q(c, s + "q", a + "q_proj.weight", F) || !put_q(c, s + "k", a + "k_proj.weight", F) ||
          !put_q(c, s + "v", a + "v_proj.weight", F) || !put_q(c, s + "o", a + "o_proj.weight", F) ||
          !put_f32(c, s + "qn", a + "q_norm.weight", true) || !put_f32(c, s + "kn", a + "k_norm.weight", true))
        return false;
    }
    std::string mm = p + "mlp.";
    if (!put_bf16(c, s + "router", mm + "gate.weight") || !put_q(c, s + "sg", mm + "shared_expert.gate_proj.weight", F) ||
        !put_q(c, s + "su", mm + "shared_expert.up_proj.weight", F) || !put_q(c, s + "sd", mm + "shared_expert.down_proj.weight", F) ||
        !put_bf16(c, s + "shgate", mm + "shared_expert_gate.weight"))
      return false;
  }
  return put_f32(c, "norm", P + "norm.weight", true) && put_q(c, "head", "lm_head.weight", F);
}

bool resident_inkling2_loop(Ctx& c, const Manifest& m, Rule B, int bits = 8, const SafeTensors* cal = nullptr,
                            std::set<std::string>* used = nullptr) {
  const std::string P = "model.llm.";
  // bits 4 (memory-limited phones, profile phone-small): the same matrices (head and the six attention projections) as
  // plain affine 4-bit g64 (NAME.q4 / .s / .b); everything the 8-bit file keeps exact stays as it is; with a calibrated
  // export (the trainer's ink_q4c_export.py), its codes / scales / biases instead of today's quantiser; a mixed file's
  // kept ones at 8 bits
  auto put_q = [&](Ctx& cc, const std::string& name, const std::string& key, Rule rule) { return put_mat(cc, name, key, rule, bits, cal, used); };
  const Json& tc = m.config["text_config"];
  const int CS = (int)tc["loop_config"]["core_start"].i(), CE = (int)tc["loop_config"]["core_end"].i();
  const int H = (int)m.hidden, SC = (int)tc["sconv_kernel_size"].i();
  if (!put_f32(c, "embed_norm", P + "embed_norm.weight") || !put_f32(c, "final_q", P + "attn_res.output_query") ||
      !put_f32(c, "norm", P + "norm.weight"))
    return false;
  {  // message queries: the checkpoint's [query, mlp] and [key, value] rows per looped layer -> [q, k, v, mlp] (checkpoint.py)
    const StTensor *q = need(c, P + "middle_cycle_cross_pass_queries"), *kv = need(c, P + "middle_cycle_cross_pass_kv_queries");
    if (!q || !kv) return false;
    std::vector<float> a, b;
    if (!read_f32(c, *q, a) || !read_f32(c, *kv, b)) return false;
    int64_t D = q->shape[1], NLp = q->shape[0] / 2;
    std::vector<float> o(NLp * 4 * D);
    for (int64_t i = 0; i < NLp; i++) {
      memcpy(&o[(i * 4 + 0) * D], &a[(2 * i) * D], D * 4);
      memcpy(&o[(i * 4 + 1) * D], &b[(2 * i) * D], D * 4);
      memcpy(&o[(i * 4 + 2) * D], &b[(2 * i + 1) * D], D * 4);
      memcpy(&o[(i * 4 + 3) * D], &a[(2 * i + 1) * D], D * 4);
    }
    c.s.tensors++;
    if (!c.w.add("msgq", "f32", o.data(), o.size() * 4, {NLp, 4, D})) return fail(c, "write failed: msgq");
  }
  if (!put_q(c, "head", P + "unembed.weight", B)) return false;
  const char* proj[6][2] = {{"q", "wq_du"}, {"k", "wk_dv"}, {"v", "wv_dv"}, {"r", "wr_du"}, {"o", "wo_ud"}, {"g", "gate_attn"}};
  for (int L = 0; L < m.physical_layers; L++) {
    std::string p = P + "layers." + std::to_string(L) + ".", s = std::to_string(L) + ".";
    bool g = m.layer_types[L] == 'G';
    if (L > 0 && !put_f32(c, s + "aq", P + "attn_res.attn_queries." + std::to_string(L - 1))) return false;
    if (!put_f32(c, s + "mq", P + "attn_res.mlp_queries." + std::to_string(L))) return false;
    if (g) {
      for (const char* x : {"q", "k", "v"})
        if (!put_f32(c, s + "ln" + x, p + x + "_input_norm.weight")) return false;
    } else if (!put_f32(c, s + "ln_in", p + "attn_norm.weight")) {
      return false;
    }
    for (auto& pr : proj)
      if (!put_q(c, s + pr[0], p + "attn." + pr[1] + ".weight", B)) return false;
    if (!put_f32(c, s + "sink", p + "attn.attn_sink_proj.weight") || !put_f32(c, s + "qclip", p + "attn.q_l2_clip.scale") ||
        !put_f32(c, s + "rclip", p + "attn.rel_l2_clip.scale") || !put_f32(c, s + "rel", p + "attn.rel_logits_proj.proj"))
      return false;
    for (const char* x : {"k", "v"}) {
      std::string sc = p + "attn." + x + "_sconv.";
      if (g) {
        if (!put_f32(c, s + x + "stat", sc + "static_w") || !put_f32(c, s + x + "wp", sc + "weight_proj")) return false;
      } else {
        const StTensor* t = need(c, sc + "weight");  // [C, 1, K] in the release; MLX swaps to [C, K, 1]: same bytes
        if (!t || !put_f32(c, s + x + "conv", sc + "weight", false, {t->numel() / SC, SC})) return false;
      }
    }
    const StTensor *ac = need(c, p + "attn_sconv.weight"), *mc = need(c, p + "mlp_sconv.weight");
    if (!ac || !mc || !put_f32(c, s + "aconv", p + "attn_sconv.weight", false, {H, ac->numel() / H}) ||
        !put_f32(c, s + "mconv", p + "mlp_sconv.weight", false, {H, mc->numel() / H}) ||
        !put_f32(c, s + "mlnorm", p + "mlp_norm.weight") || !put_bf16(c, s + "router", p + "mlp.gate.weight") ||
        !put_f32(c, s + "rbias", p + "mlp.gate.bias"))
      return false;
    if (L >= CS && L < CE) {
      const char* mg[4][2] = {{"q", "attn"}, {"k", "k"}, {"v", "v"}, {"m", "mlp"}};
      for (auto& x : mg) {
        std::string q = p + "controllers." + x[1] + ".", n = s + "mg" + x[0];
        if (!put_bf16(c, n + ".down", q + "down_weight") || !put_bf16(c, n + ".forget", q + "forget_weight") ||
            !put_bf16(c, n + ".gain", q + "gain_weight"))
          return false;
      }
    }
  }
  return true;
}

// Qwen3.8-Flash-Next (qwen4_exp). The 8-bit rule (the manifest's resident.q8_rule, the one the model was first published
// with): every linear with >= 64 outputs and inputs % 64 == 0, except the released router (mlp.gate),
// quantised from its f16 cast with f16 scales (Rule F16); every other linear kept as released (bf16): the router, the
// shared expert's scalar gate [1, H], the hyper-connections' injection weights [4, 4H], the Gated DeltaNet's a and b
// [NVH, H]. Zero-centred norms (hc_norm, q_norm, k_norm, the indexer's q / k layernorms, the PLE's three norms) + 1 in
// f32; the Gated DeltaNet's norm, conv weights, A_log, dt_bias widened to f32 as released. The embedding is not copied
// (one bf16 row per token is read from resident.safetensors); the n-gram table is the store's ngram/ parts. The release's
// three hashing-constant tensors are copied (int64) so the engine can check its own construction against them.
// Qwen4-35B-A3B (qwen4_moe) is the same architecture: the same recipe. bits 4 (memory-limited phones, profile
// phone-small): the same matrices as plain affine 4-bit g64 (NAME.q4 / .s / .b), everything the 8-bit file keeps as
// released kept the same; with a calibrated export, its codes / scales / biases instead of today's quantiser.
bool resident_qwen4_exp(Ctx& c, const Manifest& m, Rule F, int bits = 8, const SafeTensors* cal = nullptr,
                        std::set<std::string>* used = nullptr) {
  const std::string P = "model.language_model.";
  const Json& tc = m.config.get("text_config") ? m.config["text_config"] : m.config;
  auto lin = [&](const std::string& name, const std::string& key) {  // the 8-bit rule, from the tensor's shape
    const StTensor* t = need(c, key);
    if (!t) return false;
    if (t->shape.size() != 2) return fail(c, key + ": not a matrix");
    const bool q8 = t->shape[0] >= 64 && t->shape[1] % 64 == 0;
    if (!q8) return put_bf16(c, name, key);
    return put_mat(c, name, key, F, bits, cal, used);
  };
  auto hc = [&](const std::string& name, const std::string& pre, bool combine) {
    return put_f32(c, name + "_n", pre + ".hc_norm.weight", true) && lin(name + "_d", pre + ".input_mix_weight_down.weight") &&
           lin(name + "_u", pre + ".input_mix_weight_up.weight") && (!combine || lin(name + "_i", pre + ".block_inject_weight.weight"));
  };
  auto put_i64 = [&](const std::string& name, const std::string& key) {
    const StTensor* t = need(c, key);
    if (!t) return false;
    if (t->dtype != "I64") return fail(c, key + ": expected int64");
    std::vector<int64_t> v(t->numel());
    if (!c.st.read(*t, v.data(), c.err)) return false;
    c.s.tensors++;
    return c.w.add(name, "i64", v.data(), v.size() * 8, t->shape) || fail(c, "write failed: " + name);
  };
  int ple = -1;
  for (auto& x : tc["ple_layer_ids"].arr) ple = (int)x.i() - 1;  // the layer whose index + 1 is listed
  for (int L = 0; L < m.physical_layers; L++) {
    const std::string p = P + "layers." + std::to_string(L) + ".", s = std::to_string(L) + ".";
    if (!hc(s + "ahc", p + "attn_hyper_connection", true) || !hc(s + "mhc", p + "mlp_hyper_connection", true)) return false;
    if (m.layer_types[L] == 'L') {
      const std::string a = p + "linear_attn.";
      const StTensor* cw = need(c, a + "conv1d.weight");
      if (!cw) return false;
      if (!lin(s + "qkv", a + "in_proj_qkv.weight") || !lin(s + "z", a + "in_proj_z.weight") || !lin(s + "a", a + "in_proj_a.weight") ||
          !lin(s + "b", a + "in_proj_b.weight") || !put_f32(c, s + "conv", a + "conv1d.weight", false, {cw->shape[0], cw->shape[2]}) ||
          !put_f32(c, s + "A_log", a + "A_log") || !put_f32(c, s + "dt_bias", a + "dt_bias") || !put_f32(c, s + "gnorm", a + "norm.weight") ||
          !lin(s + "o", a + "out_proj.weight"))
        return false;
    } else {
      const std::string a = p + "self_attn.";
      if (!lin(s + "q", a + "q_proj.weight") || !lin(s + "k", a + "k_proj.weight") || !lin(s + "v", a + "v_proj.weight") ||
          !lin(s + "o", a + "o_proj.weight") || !put_f32(c, s + "qn", a + "q_norm.weight", true) ||
          !put_f32(c, s + "kn", a + "k_norm.weight", true) || !lin(s + "ix", a + "indexer.index_qk_proj.weight") ||
          !put_f32(c, s + "ixqn", a + "indexer.q_layernorm.weight", true) || !put_f32(c, s + "ixkn", a + "indexer.k_layernorm.weight", true))
        return false;
    }
    const std::string mm = p + "mlp.";
    if (!put_bf16(c, s + "router", mm + "gate.weight") || !lin(s + "sg", mm + "shared_expert.gate_proj.weight") ||
        !lin(s + "su", mm + "shared_expert.up_proj.weight") || !lin(s + "sd", mm + "shared_expert.down_proj.weight") ||
        !lin(s + "shgate", mm + "shared_expert_gate.weight"))
      return false;
    if (L == ple) {
      const std::string q = p + "ple.";
      const StTensor* pc = need(c, q + "conv1d.weight");
      if (!pc) return false;
      if (!lin(s + "pk", q + "key_proj.weight") || !lin(s + "pv", q + "value_proj.weight") || !put_f32(c, s + "pnk", q + "norm_key.weight", true) ||
          !put_f32(c, s + "pnq", q + "norm_query.weight", true) || !put_f32(c, s + "pnc", q + "norm_conv.weight", true) ||
          !put_f32(c, s + "pconv", q + "conv1d.weight", false, {pc->shape[0], pc->shape[2]}) ||
          !put_i64(s + "ng_mult", q + "ple_embedding.layer_multipliers") || !put_i64(s + "ng_sizes", q + "ple_embedding.ngram_heads_vocab_sizes") ||
          !put_i64(s + "ng_offs", q + "ple_embedding.ngram_heads_offsets"))
        return false;
    }
  }
  return hc("fhc", P + "hyper_connection_mixer", false) && lin("head", "lm_head.weight");
}

// rows [r0, r0 + R) of a tensor viewed as [rows, C] (a fused 3-D expert tensor: one expert's matrix), as NAME.q4 / .q
bool put_q_rows(Ctx& c, const std::string& name, const StTensor& t, int64_t r0, int64_t R, int64_t C, Rule rule, int bits) {
  const int64_t es = t.dtype == "F32" ? 4 : 2, NG = C / 64, cb = bits == 8 ? C : C / 2;
  std::vector<uint8_t> src(R * C * es), codes(R * cb);
  std::vector<uint16_t> S(R * NG), B(R * NG);
  const uint64_t off = c.st.data_offset(t) + (uint64_t)(r0 * C * es);
  for (uint64_t got = 0, want = R * C * es; got < want;) {
    const ssize_t k = pread(c.st.fd, src.data() + got, want - got, off + got);
    if (k <= 0) return fail(c, "short read of " + t.name);
    got += k;
  }
  quantize_rows(src.data(), src_of(t), (int)R, (int)C, bits, rule, codes.data(), S.data(), B.data(), 0, (int)R, &c.s.q);
  if (!c.w.add(name + (bits == 8 ? ".q" : ".q4"), "u8", codes.data(), codes.size(), {R, cb}) || !c.w.add(name + ".s", "f16", S.data(), S.size() * 2, {R, NG}) ||
      !c.w.add(name + ".b", "f16", B.data(), B.size() * 2, {R, NG}))
    return fail(c, "write failed: " + name);
  c.s.matrices++;
  c.s.tensors += 3;
  return true;
}

}  // namespace

// Qwen4's MTP layer (mtp.safetensors, the converter's copy of the release's mtp.* tensors) as the engine's draft head file
// (DMENGRES1, cfg kind qwen4_mtp): the dense matrices by the resident's 8-bit rule (q8_rule; >= 64 outputs and inputs a
// multiple of 64, the router and the narrow ones kept as released, bf16), the zero-centred norms + 1 in f32, and the
// layer's routed experts held in memory as 4-bit affine g64 (the store's rule: MLX affine from the bf16 values, scale
// (max - min) / 15, bias min, both f16), per expert E: e.E.g, e.E.u [I, H], e.E.d [H, I]. Names as the main layers' with
// the prefix "m." (m.ahc_*, m.mhc_*, m.q, m.k, m.v, m.o, m.qn, m.kn, m.ix, m.ixqn, m.ixkn, m.router, m.sg, m.su, m.sd,
// m.shgate), the input fusion m.fce, m.fch [H, H], m.nemb [H], m.nhid [HC H], the final mixer m.fhc_*.
bool derive_mtp(const Manifest& m, const std::string& out_path, DeriveStats& st, std::string& err) {
  auto t0 = std::chrono::steady_clock::now();
  SafeTensors src;
  if (!src.open(m.dir + "/mtp.safetensors", err)) return false;
  const Json& qr = m.raw["resident"]["q8_rule"];
  const Rule F = qr["input_cast"].str_or("f16") == "bf16" ? Rule::BF16 : Rule::F16;
  const Json& tc = m.config.get("text_config") ? m.config["text_config"] : m.config;
  DmWriter w;
  if (!w.open(out_path, err)) return false;
  w.cfg("kind", "qwen4_mtp");
  w.cfg("layers", std::to_string(tc["mtp_num_hidden_layers"].i(1)));
  Ctx c{src, w, st, err};
  auto lin = [&](const std::string& name, const std::string& key) {
    const StTensor* t = need(c, key);
    if (!t) return false;
    if (t->shape.size() != 2) return fail(c, key + ": not a matrix");
    return t->shape[0] >= 64 && t->shape[1] % 64 == 0 ? put_q(c, name, key, F) : put_bf16(c, name, key);
  };
  auto hc = [&](const std::string& name, const std::string& pre, bool combine) {
    return put_f32(c, name + "_n", pre + ".hc_norm.weight", true) && lin(name + "_d", pre + ".input_mix_weight_down.weight") &&
           lin(name + "_u", pre + ".input_mix_weight_up.weight") && (!combine || lin(name + "_i", pre + ".block_inject_weight.weight"));
  };
  const std::string p = "mtp.layers.0.", a = p + "self_attn.", mm = p + "mlp.";
  bool ok = lin("m.fce", "mtp.fc_embedding.weight") && lin("m.fch", "mtp.fc_hidden.weight") &&
            put_f32(c, "m.nemb", "mtp.pre_fc_norm_embedding.weight", true) && put_f32(c, "m.nhid", "mtp.pre_fc_norm_hidden.weight", true) &&
            hc("m.ahc", p + "attn_hyper_connection", true) && hc("m.mhc", p + "mlp_hyper_connection", true) &&
            hc("m.fhc", "mtp.hyper_connection_mixer", false) && lin("m.q", a + "q_proj.weight") && lin("m.k", a + "k_proj.weight") &&
            lin("m.v", a + "v_proj.weight") && lin("m.o", a + "o_proj.weight") && put_f32(c, "m.qn", a + "q_norm.weight", true) &&
            put_f32(c, "m.kn", a + "k_norm.weight", true) && lin("m.ix", a + "indexer.index_qk_proj.weight") &&
            put_f32(c, "m.ixqn", a + "indexer.q_layernorm.weight", true) && put_f32(c, "m.ixkn", a + "indexer.k_layernorm.weight", true) &&
            put_bf16(c, "m.router", mm + "gate.weight") && lin("m.sg", mm + "shared_expert.gate_proj.weight") &&
            lin("m.su", mm + "shared_expert.up_proj.weight") && lin("m.sd", mm + "shared_expert.down_proj.weight") &&
            lin("m.shgate", mm + "shared_expert_gate.weight");
  if (ok) {
    const StTensor *gu = need(c, mm + "experts.gate_up_proj"), *dn = need(c, mm + "experts.down_proj");
    if (!gu || !dn) return false;
    if (gu->shape.size() != 3 || dn->shape.size() != 3 || gu->shape[0] != dn->shape[0] || gu->shape[1] != 2 * dn->shape[2] ||
        gu->shape[2] != dn->shape[1] || gu->shape[2] % 64 || dn->shape[2] % 64)
      return fail(c, "mtp experts: unexpected shapes");
    const int64_t NE = gu->shape[0], I = dn->shape[2], H = dn->shape[1];
    w.cfg("experts", std::to_string(NE));
    w.cfg("inter", std::to_string(I));
    for (int64_t e = 0; ok && e < NE; e++) {
      const std::string n = "m.e." + std::to_string(e) + ".";
      ok = put_q_rows(c, n + "g", *gu, e * 2 * I, I, H, Rule::BF16, 4) && put_q_rows(c, n + "u", *gu, e * 2 * I + I, I, H, Rule::BF16, 4) &&
           put_q_rows(c, n + "d", *dn, e * H, H, I, Rule::BF16, 4);
    }
  }
  if (!ok || !w.close(err)) return false;
  st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

bool mixed_rule(const Manifest& m, std::vector<std::string>& keep, std::string& err) {
  keep.clear();
  const Json& k = m.raw["resident"]["mixed_rule"]["keep_8bit"];
  if (k.kind == Json::ARR)
    for (auto& x : k.arr)
      if (x.kind == Json::STR && !x.s().empty()) keep.push_back(x.s());
  if (keep.empty() || (k.kind == Json::ARR && keep.size() != k.arr.size())) {
    err = "moved-store.json: no resident.mixed_rule.keep_8bit (a list of matrix-name suffixes kept at 8 bits) for the mixed in-memory file";
    return false;
  }
  return true;
}

bool keep_8bit(const std::vector<std::string>& keep, const std::string& name) {
  for (auto& e : keep)
    if (name == e || (name.size() > e.size() && name.compare(name.size() - e.size() - 1, std::string::npos, "." + e) == 0)) return true;
  return false;
}

static std::string joined(const std::vector<std::string>& v) {
  std::string o;
  for (auto& x : v) o += (o.empty() ? "" : ",") + x;
  return o;
}

bool derive_resident(const Manifest& m, const std::string& out_path, DeriveStats& st, std::string& err, int bits,
                     const std::string& calibrated, bool mixed) {
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::string> keep;
  if (mixed && (bits != 4 || !mixed_rule(m, keep, err))) {
    if (bits != 4) err = "a mixed in-memory file is a 4-bit file with some matrices kept at 8 bits (bits 4)";
    return false;
  }
  SafeTensors src;
  if (!src.open(m.dir + "/" + m.raw["resident"]["file"].str_or("resident.safetensors"), err)) return false;
  SafeTensors cal;
  std::set<std::string> used;
  if (!calibrated.empty()) {
    if (bits != 4 || (m.family != "qwen3_5_moe" && m.family != "inkling2_loop" && m.family != "qwen4_exp" && m.family != "qwen4_moe")) {
      err = "a calibrated resident is defined for qwen3_5_moe, inkling2_loop, qwen4_exp and qwen4_moe at 4 bits only";
      return false;
    }
    if (!cal.open(calibrated, err)) return false;
  }
  // how the 8-bit (and 4-bit) matrices are made: the manifest's declared resident.q8_rule (MLX's affine quantiser, groups
  // of 64, from the release's weights cast to f16 or bf16 first); which matrices: the family's recipe below
  const Json& qr = m.raw["resident"]["q8_rule"];
  const std::string cast = qr["input_cast"].str_or("");
  if (qr.kind != Json::OBJ || qr["quantiser"].str_or("") != "mlx_affine" || qr["bits"].i(0) != 8 || qr["group"].i(0) != 64 ||
      (cast != "f16" && cast != "bf16")) {
    err = "moved-store.json: resident.q8_rule must declare quantiser mlx_affine, bits 8, group 64, input_cast f16 | bf16 (the engine's rule)";
    return false;
  }
  const Rule rule = cast == "bf16" ? Rule::BF16 : Rule::F16;
  Cfg cfg;
  if (!m.engine_cfg(cfg, err)) return false;
  DmWriter w;
  if (!w.open(out_path, err)) return false;
  for (auto& kv : cfg) w.cfg(kv.first, kv.second);
  Ctx c{src, w, st, err};
  if (mixed) {
    c.keep = &keep;
    c.keep_hits.assign(keep.size(), 0);
  }
  bool ok;
  if (m.family == "qwen3_5_moe" || m.family == "inkling2_loop" || m.family == "qwen4_exp" || m.family == "qwen4_moe") {
    if (bits == 4) w.cfg("resident_bits", "4");
    if (mixed) w.cfg("resident_keep_8bit", joined(keep));
    if (m.family == "qwen3_5_moe") {
      ok = resident_qwen3_5_moe(c, m, rule, bits, calibrated.empty() ? nullptr : &cal, &used);
    } else if (m.family == "qwen4_exp" || m.family == "qwen4_moe") {
      ok = resident_qwen4_exp(c, m, rule, bits, calibrated.empty() ? nullptr : &cal, &used);
    } else {
      ok = resident_inkling2_loop(c, m, rule, bits, calibrated.empty() ? nullptr : &cal, &used);
      w.cfg("fp16_inexact", std::to_string(st.q.f16_inexact));
    }
    for (size_t i = 0; ok && i < keep.size(); i++)
      if (!c.keep_hits[i]) {
        err = "resident.mixed_rule.keep_8bit: '" + keep[i] + "' names no matrix of the in-memory file";
        ok = false;
      }
    if (ok && !calibrated.empty()) {  // every matrix of the export used (a mixed file's kept ones aside), nothing else in it
      int extra = 0;
      size_t n_used = 0;
      for (auto& t : cal.tensors) {
        size_t dot = t.name.rfind('.');
        std::string base = t.name.substr(0, dot), sfx = dot == std::string::npos ? "" : t.name.substr(dot);
        const bool part = sfx == ".codes" || sfx == ".scales" || sfx == ".biases" || sfx == ".shape";
        if (part && used.count(base)) n_used++;
        else if (!part || !c.kept_bases.count(base)) extra++;
      }
      if (extra || n_used != used.size() * 4) {
        err = calibrated + ": " + std::to_string(extra) + " tensors not used (" + std::to_string(used.size()) + " matrices used of " +
              std::to_string(cal.tensors.size()) + " tensors)";
        ok = false;
      }
    }
  } else {
    err = "no resident recipe for family " + m.family;
    return false;
  }
  if (!ok) return false;
  if (m.family == "inkling2_loop" && st.q.f16_inexact) {
    err = std::to_string(st.q.f16_inexact) + " scale/bias values not exact in fp16";
    return false;
  }
  if (!w.close(err)) return false;
  st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

bool derive_resident_mixed(const Manifest& m, const std::string& q8_path, const std::string& q4_path, const std::string& out_path,
                           DeriveStats& st, std::string& err) {
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::string> keep;
  if (!mixed_rule(m, keep, err)) return false;
  DmFile A, B;  // A: the 8-bit file, B: the 4-bit one
  if (!A.open(q8_path, err) || !B.open(q4_path, err)) return false;
  auto cfg_of = [](const DmFile& f, const char* k) { const std::string* v = f.get(k); return v ? *v : std::string(); };
  if (cfg_of(B, "resident_bits") != "4" || !cfg_of(A, "resident_bits").empty() || A.get("resident_keep_8bit") || B.get("resident_keep_8bit")) {
    err = "expected an 8-bit in-memory file (" + q8_path + ") and a 4-bit one with cfg resident_bits 4 (" + q4_path + "), neither mixed";
    return false;
  }
  // the same model: the cfg lines equal but for resident_bits, in the same order
  std::vector<std::pair<std::string, std::string>> cb;
  for (auto& kv : B.cfg)
    if (kv.first != "resident_bits") cb.push_back(kv);
  if (cb != A.cfg) {
    err = q8_path + " and " + q4_path + ": their cfg lines differ (not the same model, or not made by the same engine)";
    return false;
  }
  DmWriter w;
  if (!w.open(out_path, err)) return false;
  for (auto& kv : B.cfg) {  // as derive_resident writes them: the 4-bit file's, the rule after resident_bits
    w.cfg(kv.first, kv.second);
    if (kv.first == "resident_bits") w.cfg("resident_keep_8bit", joined(keep));
  }
  const int fa = ::open(q8_path.c_str(), O_RDONLY), fb = ::open(q4_path.c_str(), O_RDONLY);
  std::vector<uint8_t> buf(64 << 20), cmp;
  auto copy = [&](int fd, const DmFile& f, const DmTensor& t) {  // one tensor, streamed
    if (!w.begin(t.name, t.dtype.c_str(), t.nbytes, t.shape)) return false;
    for (uint64_t o = 0; o < t.nbytes;) {
      const uint64_t n = std::min<uint64_t>(buf.size(), t.nbytes - o);
      for (uint64_t got = 0; got < n;) {
        const ssize_t k = pread(fd, buf.data() + got, n - got, (off_t)(f.hdr + t.off + o + got));
        if (k <= 0) return false;
        got += (uint64_t)k;
      }
      if (!w.append(buf.data(), n)) return false;
      o += n;
    }
    return w.finish();
  };
  bool ok = fa >= 0 && fb >= 0;
  if (!ok) err = "cannot open the source files";
  std::vector<int> hits(keep.size(), 0);
  size_t n_a = 0;  // tensors of A accounted for
  for (size_t i = 0; ok && i < B.tensors.size(); i++) {
    const DmTensor& t = B.tensors[i];
    const size_t dot = t.name.rfind('.');
    const std::string base = dot == std::string::npos ? t.name : t.name.substr(0, dot), sfx = dot == std::string::npos ? "" : t.name.substr(dot);
    const bool mat = B.find(base + ".q4") && (sfx == ".q4" || sfx == ".s" || sfx == ".b");
    const DmTensor* a = A.find(mat && sfx == ".q4" ? base + ".q" : t.name);
    if (!a) {
      err = q8_path + ": no tensor " + (mat && sfx == ".q4" ? base + ".q" : t.name) + " (the 4-bit file's " + t.name + ")";
      ok = false;
      break;
    }
    n_a++;
    if (mat && sfx == ".q4" && (a->shape.size() != 2 || t.shape.size() != 2 || a->shape[0] != t.shape[0] || a->shape[1] != 2 * t.shape[1])) {
      err = base + ": the 8-bit and 4-bit matrices' shapes differ";
      ok = false;
      break;
    }
    bool kept = false;
    if (mat)
      for (size_t k = 0; k < keep.size(); k++)
        if (keep_8bit({keep[k]}, base)) hits[k] += sfx == ".q4", kept = true;
    if (kept) {  // the 8-bit matrix's codes, scales and biases
      ok = copy(fa, A, *a);
      if (sfx == ".q4") st.matrices++;
    } else {
      if (!mat) {  // every other tensor: the same bytes in both files
        std::vector<uint8_t> x;
        if (a->dtype != t.dtype || a->shape != t.shape || !A.read(*a, x, err) || !B.read(t, cmp, err) || x != cmp) {
          if (err.empty()) err = t.name + ": differs between " + q8_path + " and " + q4_path + " (not the same model)";
          ok = false;
          break;
        }
      }
      ok = copy(fb, B, t);
      if (mat && sfx == ".q4") st.matrices++;
    }
    st.tensors++;
    if (!ok && err.empty()) err = "write failed: " + t.name;
  }
  if (fa >= 0) ::close(fa);
  if (fb >= 0) ::close(fb);
  if (ok && n_a != A.tensors.size()) {
    err = q8_path + ": " + std::to_string(A.tensors.size() - n_a) + " tensors the 4-bit file does not have (not the same model)";
    ok = false;
  }
  for (size_t k = 0; ok && k < keep.size(); k++)
    if (!hits[k]) {
      err = "resident.mixed_rule.keep_8bit: '" + keep[k] + "' names no matrix of the in-memory file";
      ok = false;
    }
  if (!ok || !w.close(err)) return false;
  st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

bool derive_router(const std::string& path, const std::string& out_path, int bits, bool split, DeriveStats& st, std::string& err) {
  auto t0 = std::chrono::steady_clock::now();
  // the source: the router container (routers/<id>.safetensors: f16 matrices, f32 vectors, the manifest entry as
  // metadata), or the trainer's npz as the weight repos publish it (routers_k4.npz: f32, keys L.emb_norm.weight,
  // L.lin.weight, ... and __lag__; matrices cast to f16 before quantising, as the Python converters' mx.quantize of
  // w.astype(float16) does), read in place
  const bool npz = path.size() > 4 && path.compare(path.size() - 4, 4, ".npz") == 0;
  SafeTensors z;
  Npz zn;
  std::string fam;
  int lag = 0, targets = 0, hid = 0;
  if (npz) {
    if (!zn.open(path, err)) return false;
    const StTensor* lt = zn.find("__lag__");
    int64_t lv = 0;
    if (!lt || lt->dtype != "I64" || lt->numel() != 1 || !zn.read(*lt, &lv, err)) {
      if (err.empty()) err = path + ": no int64 __lag__ (not a router npz)";
      return false;
    }
    lag = (int)lv;
    for (auto& t : zn.tensors) {
      const size_t dot = t.name.find('.');
      if (t.name.compare(0, 2, "__") != 0 && dot != std::string::npos) targets = std::max(targets, atoi(t.name.substr(0, dot).c_str()) + 1);
    }
    if (const StTensor* m0 = zn.find("0.mlp.0.weight")) hid = (int)m0->shape[0];
    if (const StTensor* fe = zn.find("__feats__")) {
      (void)fe;
      err = path + ": a __feats__ key (a feature set other than the full one) is not read";
      return false;
    }
    fam = "npz";
  } else {
    if (!z.open(path, err)) return false;
    fam = z.meta("family");
    lag = atoi(z.meta("lag").c_str()), targets = atoi(z.meta("targets").c_str()), hid = atoi(z.meta("hidden").c_str());
  }
  if (fam.empty() || targets <= 0) {
    err = path + ": no router metadata";
    return false;
  }
  if (split && fam != "qwen3_5_moe") {
    err = "split router files exist for qwen3_5_moe only";
    return false;
  }
  auto T = [&](const std::string& k) { return npz ? zn.find(k) : z.find(k); };
  const StTensor* en0 = T("0.emb_norm.weight");
  const StTensor* lb0 = T("0.lin.bias");
  if (!en0 || !lb0) {
    err = path + ": not a router file";
    return false;
  }
  const int64_t H = en0->shape[0], NE = lb0->shape[0];
  DmWriter w;
  if (!w.open(out_path, err)) return false;
  const bool ink = fam == "inkling2_loop";
  const char* qs = ink && bits == 4 ? ".q4" : ".q";
  if (!ink) {
    w.cfg("lag", std::to_string(lag));
    w.cfg("feats", "full");
    w.cfg("layers", std::to_string(targets));
    w.cfg("hidden", std::to_string(H));
    w.cfg("hidden_mlp", std::to_string(hid));
    if (bits == 4) w.cfg("bits", "4");
    if (split) w.cfg("split_pre", "1");
  }
  std::string widths;
  auto rd16 = [&](const StTensor* t, std::vector<uint16_t>& v) {
    if (!t) return false;
    v.resize(t->numel());
    if (t->dtype == "F16") return npz ? zn.read(*t, v.data(), err) : z.read(*t, v.data(), err);
    if (!npz || t->dtype != "F32") return false;
    std::vector<float> f(t->numel());  // the npz's f32 matrix, cast to f16 (round to nearest even)
    if (!zn.read(*t, f.data(), err)) return false;
    for (size_t i = 0; i < f.size(); i++) v[i] = f32_to_f16_bits(f[i]);
    return true;
  };
  auto rd32 = [&](const StTensor* t, std::vector<float>& v) {
    if (!t || t->dtype != "F32") return false;
    v.resize(t->numel());
    return npz ? zn.read(*t, v.data(), err) : z.read(*t, v.data(), err);
  };
  for (int L = 0; L < targets; L++) {
    std::string p = std::to_string(L) + ".";
    std::vector<uint16_t> lw, m0, m2;
    std::vector<float> en, lb, m0b, m2b;
    const StTensor* lwt = T(p + "lin.weight");
    if (!rd16(lwt, lw) || !rd32(T(p + "emb_norm.weight"), en) || !rd32(T(p + "lin.bias"), lb) ||
        (hid && (!rd16(T(p + "mlp.0.weight"), m0) || !rd32(T(p + "mlp.0.bias"), m0b) || !rd16(T(p + "mlp.2.weight"), m2) ||
                 !rd32(T(p + "mlp.2.bias"), m2b)))) {
      if (err.empty()) err = path + ": target " + std::to_string(L) + " has missing or mistyped tensors";
      return false;
    }
    const int64_t W = lwt->shape[1], R = NE + (hid ? hid : 0);
    if (W != 2 * H && W != 3 * H) {
      err = path + ": unexpected input width at target " + std::to_string(L);
      return false;
    }
    widths += (L ? "," : "") + std::to_string(W);
    // stack = rows [lin; mlp.0], then column blocks
    auto block = [&](int64_t c0, int64_t c1, std::vector<uint16_t>& out) {
      out.resize(R * (c1 - c0));
      for (int64_t r = 0; r < R; r++) {
        const uint16_t* row = r < NE ? &lw[r * W] : &m0[(r - NE) * W];
        memcpy(&out[r * (c1 - c0)], row + c0, (c1 - c0) * 2);
      }
    };
    if (!w.add(p + "emb_norm", "f32", en.data(), en.size() * 4, {H})) return false;
    std::vector<uint16_t> blk;
    if (split) {
      block(0, H, blk);
      if (!put_q_mem(w, st, p + "pre_e", blk.data(), R, H, bits, qs, err)) return false;
      block(H, 2 * H, blk);
      if (!put_q_mem(w, st, p + "pre_p", blk.data(), R, H, bits, qs, err)) return false;
    } else {
      block(0, 2 * H, blk);
      if (!put_q_mem(w, st, p + "pre", blk.data(), R, 2 * H, bits, qs, err)) return false;
    }
    if (W == 3 * H) {
      block(2 * H, 3 * H, blk);
      if (!put_q_mem(w, st, p + "lagm", blk.data(), R, H, bits, qs, err)) return false;
    }
    std::vector<float> bp(lb);
    bp.insert(bp.end(), m0b.begin(), m0b.end());
    if (!w.add(p + "b_pre", "f32", bp.data(), bp.size() * 4, {(int64_t)bp.size()})) return false;
    if (hid) {
      if (!put_q_mem(w, st, p + "m2", m2.data(), NE, hid, bits, qs, err)) return false;
      if (!w.add(p + "m2_b", "f32", m2b.data(), m2b.size() * 4, {NE})) return false;
    }
    st.tensors += 2 + (hid ? 1 : 0);
  }
  if (!ink) {
    w.cfg("widths", widths);
  } else {
    w.cfg("kind", "ink_router");
    w.cfg("run", z.meta("run"));
    w.cfg("variant", z.meta("variant"));
    w.cfg("lag", std::to_string(lag));
    w.cfg("apps", std::to_string(targets));
    w.cfg("hidden", std::to_string(H));
    w.cfg("experts", std::to_string(NE));
    w.cfg("hidden_mlp", std::to_string(hid));
    w.cfg("bits", std::to_string(bits));
    w.cfg("emb", "embed_norm_output");
    w.cfg("rms_eps", "1.1920929e-07");
    w.cfg("source", z.meta("source"));
  }
  if (!w.close(err)) return false;
  st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

}  // namespace ms
