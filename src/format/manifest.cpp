#include "manifest.h"

#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <vector>

#include "files.h"

namespace ms {

const MatrixLayout* RecordFormat::matrix(const std::string& n) const {
  for (auto& m : matrices)
    if (m.name == n) return &m;
  return nullptr;
}

static std::string join(const std::string& a, const std::string& b) {
  if (!b.empty() && b[0] == '/') return b;  // an absolute path (e.g. a standalone embedding file) stays as it is
  return a.empty() || a.back() == '/' ? a + b : a + "/" + b;
}

bool Manifest::load(const std::string& model_dir, std::string& err) {
  dir = model_dir;
  if (!json_load(join(dir, "moved-store.json"), raw, err)) return false;
  if (raw["format"].s() != "moved-store") {
    err = "moved-store.json: format is not \"moved-store\"";
    return false;
  }
  format_version = raw["format_version"].s();
  if (atoi(format_version.c_str()) != 1) {
    err = "moved-store.json: format_version " + format_version + " (this reader knows major version 1)";
    return false;
  }
  family = raw["family"].s();
  name = raw["name"].s();
  for (auto& p : raw["parts"].arr) {
    Part q;
    q.path = p["path"].s();
    q.sha256 = p["sha256"].str_or("");
    q.role = p["role"].s();
    q.precision = p["precision"].str_or("");
    q.bytes = p["bytes"].kind == Json::NUM ? p["bytes"].i() : -1;
    q.optional = p["optional"].kind == Json::BOOL && p["optional"].b;
    parts.push_back(q);
  }
  const Json& md = raw["model"];
  hidden = md["hidden"].i();
  vocab = md["vocab"].i();
  vocab_unpadded = md["vocab_unpadded"].i(vocab);
  physical_layers = md["physical_layers"].i();
  steps = md["steps"].i(physical_layers);
  for (auto& x : md["step_layer"].arr) step_layer.push_back((int)x.i());
  for (auto& x : md["step_pass"].arr) step_pass.push_back((int)x.i());
  layer_types = md["layer_types"].s();
  emb_file = md["embedding"]["file"].s();
  emb_tensor = md["embedding"]["tensor"].s();
  emb_dtype = md["embedding"]["dtype"].s();
  const Json& ex = raw["experts"];
  layer_file = ex["layer_file"].s();
  lite_format = ex["lite"]["format"].str_or("");
  lite_layer_file = ex["lite"]["layer_file"].str_or("");
  quantizer = ex["quantizer"].str_or("minmax");
  experts = ex["experts_per_layer"].i();
  top_k = ex["top_k"].i();
  page = ex["page"].i();
  router_rule = ex["router"].s();
  activation = ex["activation"].s();
  route_scale = ex["route_scale"].f(1.0);
  if (ex["layer_format"].kind == Json::STR) {
    layer_format.assign(physical_layers, ex["layer_format"].s());
  } else {
    for (auto& x : ex["layer_format"].arr) layer_format.push_back(x.s());
  }
  for (auto& kv : ex["formats"].obj) {
    RecordFormat f;
    f.id = kv.first;
    const Json& j = kv.second;
    f.kind = j["kind"].s();
    f.bits = (int)j["bits"].i();
    f.group = (int)j["group"].i();
    f.scale_dtype = j["scale_dtype"].str_or("");
    f.record_bytes = j["record_bytes"].i();
    f.record_bytes_used = j["record_bytes_used"].i(f.record_bytes);
    f.align = j["align"].i();
    for (auto& m : j["matrices"].arr) {
      MatrixLayout L;
      L.name = m["name"].s();
      L.rows = m["shape"][0].i();
      L.cols = m["shape"][1].i();
      L.codes = m["codes"].i(-1);
      L.scales = m["scales"].i(-1);
      L.biases = m["biases"].i(-1);
      L.interleave = m["interleave"].str_or("");
      f.matrices.push_back(L);
    }
    f.trailer = j["trailer"].kind == Json::OBJ ? j["trailer"]["offset"].i(-1) : -1;
    formats.push_back(f);
  }
  for (auto& r : raw["routers"].arr) {
    RouterEntry e;
    e.id = r["id"].s();
    e.path = r["path"].s();
    e.form = r["form"].s();
    e.index = r["index"].s();
    e.lag = (int)r["lag"].i();
    e.hidden = (int)r["hidden"].i();
    e.targets = (int)r["targets"].i();
    e.is_default = r["default"].kind == Json::BOOL && r["default"].b;
    routers.push_back(e);
  }
  for (auto& d : raw["derived"].arr) {
    Derived x;
    x.id = d["id"].s();
    x.engine_format = d["engine_format"].s();
    x.sha256 = d["sha256"].str_or("");
    x.bytes = d["bytes"].kind == Json::NUM ? d["bytes"].i() : -1;
    x.path = d["path"].str_or("");
    for (auto& f : d["from"].arr) x.from.push_back(f.s());
    derived.push_back(x);
  }
  // config.json is a part like any other; a manifest kept apart from its weights (Flash-Next on the Mac) has none beside it
  std::string cerr;
  if (!json_load(join(dir, "config.json"), config, cerr)) {
    if (part("config.json") && access(join(dir, "config.json").c_str(), F_OK) == 0) {
      err = cerr;
      return false;
    }
    config = Json();
  }
  return true;
}

const Part* Manifest::part(const std::string& p) const {
  for (auto& q : parts)
    if (q.path == p) return &q;
  return nullptr;
}
const RecordFormat* Manifest::format(const std::string& id) const {
  for (auto& f : formats)
    if (f.id == id) return &f;
  return nullptr;
}
const RouterEntry* Manifest::router(const std::string& id) const {
  for (auto& r : routers)
    if (id.empty() ? r.is_default : r.id == id) return &r;
  return nullptr;
}
const Derived* Manifest::derived_of(const std::string& id) const {
  for (auto& d : derived)
    if (d.id == id) return &d;
  return nullptr;
}

std::string Manifest::layer_file_printf() const {
  std::string s = layer_file;
  size_t p = s.find("{L:02d}");
  if (p != std::string::npos) s.replace(p, 7, "%02d");
  return s;
}
std::string Manifest::layer_path(int L) const {
  char b[512];
  snprintf(b, sizeof b, layer_file_printf().c_str(), L);
  return join(dir, b);
}

std::string Manifest::cache_dir() const {
  if (!cache_override.empty()) return cache_override;
  std::string d = join(dir, ".dmeng");
  struct stat st;
  if ((stat(d.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && access(d.c_str(), W_OK) == 0) ||
      (stat(d.c_str(), &st) != 0 && access(dir.c_str(), W_OK) == 0))
    return d;
  std::string err, h = sha256_file(join(dir, "moved-store.json"), err, false);
  const char* x = getenv("XDG_CACHE_HOME");
  std::string base = x && *x ? std::string(x) : std::string(getenv("HOME") ? getenv("HOME") : ".") + "/.cache";
  return base + "/dmeng/" + name + "-" + h.substr(0, 12);
}

std::string Manifest::derived_path(const Derived& d) const {
  const Part* src = d.from.empty() ? nullptr : part(d.from[0]);
  std::string h = src && src->sha256.size() >= 12 ? src->sha256.substr(0, 12) : "unknown";
  return join(cache_dir(), d.id + "." + d.engine_format + "." + h + ".bin");
}

std::string Manifest::shipped_path(const Derived& d) const {
  struct stat st;
  if (!d.path.empty() && stat(join(dir, d.path).c_str(), &st) == 0) return join(dir, d.path);
  const std::string full = derived_path(d);
  const std::string p = join(join(dir, "derived"), full.substr(full.find_last_of('/') + 1));
  return stat(p.c_str(), &st) == 0 ? p : "";
}

// ---------------------------------------------------------------------------------------------- engine cfg
static bool emb_offset(const Manifest& m, int64_t& off, std::string& err) {
  SafeTensors st;
  if (!st.open(join(m.dir, m.emb_file), err)) return false;
  const StTensor* t = st.find(m.emb_tensor);
  if (!t) {
    err = m.emb_file + ": no tensor " + m.emb_tensor;
    return false;
  }
  off = (int64_t)st.data_offset(*t);
  return true;
}

static std::string I(int64_t v) { return std::to_string(v); }

// A declared alternative's files (a printf pattern with one %02d, n files) in the folder: how many are there; `first`
// names the first one missing, `one` the first file
static int files_present(const std::string& dir, const std::string& pattern, int n, std::string& first_missing, std::string& one) {
  int k = 0;
  for (int i = 0; i < n; i++) {
    char b[512];
    snprintf(b, sizeof b, pattern.c_str(), i);
    if (i == 0) one = b;
    struct stat st;
    if (stat(join(dir, b).c_str(), &st) == 0) k++;
    else if (first_missing.empty()) first_missing = b;
  }
  return k;
}
static std::string printf_pattern(std::string s, const char* key) {  // "x/part_{P:02d}.bin" -> "x/part_%02d.bin"
  const size_t q = s.find(key);
  if (q != std::string::npos) s.replace(q, 7, "%02d");
  return s;
}
static Json* member(Json& j, const std::string& k) {
  for (auto& kv : j.obj)
    if (kv.first == k) return &kv.second;
  return nullptr;
}

bool Manifest::apply_profile_experts(const std::string& profile, std::string& err) {
  if (profile.empty()) return true;
  const Json& ex = raw["profiles"][profile]["experts"];
  if (ex.is_null()) return true;
  if (const std::string vid = ex["variant"].str_or(""); !vid.empty()) {  // another layer folder for every layer
    const Json* v = raw["experts"]["variants"].get(vid);
    const std::string lf = v ? (*v)["layer_file"].str_or("") : "";
    const std::string fid = v ? (*v)["format"].str_or(layer_format.empty() ? "" : layer_format[0]) : "";
    if (!v || lf.empty() || !format(fid)) {
      err = "profiles." + profile + ".experts.variant: " + vid + " is not an experts.variants entry with a layer_file and a known format";
      return false;
    }
    std::string miss, one;
    const int k = files_present(dir, printf_pattern(lf, "{L:02d}"), (int)physical_layers, miss, one);
    if (k == 0) {
      fprintf(stderr, "dmeng: profile %s: experts variant %s absent (%s): the folder's own records (%s)\n", profile.c_str(), vid.c_str(),
              one.c_str(), layer_file.c_str());
    } else if (k < physical_layers) {
      err = "profiles." + profile + ".experts.variant " + vid + ": " + std::to_string(k) + " of " + std::to_string(physical_layers) +
            " layer files present (" + miss + " missing)";
      return false;
    } else {
      layer_file = lf;
      layer_format.assign(physical_layers, fid);
      quantizer = (*v)["quantizer"].str_or(quantizer);
      experts_variant = vid;
      fprintf(stderr, "dmeng: profile %s: experts from %s (variant %s, format %s, quantizer %s)\n", profile.c_str(), lf.c_str(), vid.c_str(),
              fid.c_str(), quantizer.c_str());
    }
  }
  if (!ex["layer_format"].is_null()) {
    if ((int64_t)ex["layer_format"].size() != physical_layers) {
      err = "profiles." + profile + ".experts.layer_format: one id per physical layer";
      return false;
    }
    layer_format.clear();
    for (auto& x : ex["layer_format"].arr) {
      if (!format(x.s())) {
        err = "profiles." + profile + ".experts.layer_format: unknown record format " + x.s();
        return false;
      }
      layer_format.push_back(x.s());
    }
  }
  if (!ex["layer_files"].is_null()) {
    layer_paths.clear();
    for (int L = 0; L < physical_layers; L++) {
      char b[512];
      snprintf(b, sizeof b, layer_file_printf().c_str(), L);
      layer_paths.push_back(b);
    }
    for (auto& kv : ex["layer_files"].obj) {
      const int L = atoi(kv.first.c_str());
      if (L < 0 || L >= physical_layers) {
        err = "profiles." + profile + ".experts.layer_files: no layer " + kv.first;
        return false;
      }
      layer_paths[L] = kv.second.s();
    }
  }
  return true;
}

bool Manifest::apply_profile_ngram(const std::string& profile, std::string& err) {
  if (profile.empty()) return true;
  const std::string vid = raw["profiles"][profile]["ngram"].str_or("");
  if (vid.empty()) return true;
  Json* ex = member(raw, "extras");
  Json* ng = ex ? member(*ex, "ngram") : nullptr;
  Json* vs = ng ? member(*ng, "variants") : nullptr;
  const Json* v = vs ? vs->get(vid) : nullptr;
  if (!v || (*v)["files"].kind != Json::STR) {
    err = "profiles." + profile + ".ngram: " + vid + " is not an extras.ngram.variants entry with files";
    return false;
  }
  const int parts_n = (int)((*v)["parts"].is_null() ? (*ng)["parts"] : (*v)["parts"]).i();
  std::string miss, one;
  const int k = files_present(dir, printf_pattern((*v)["files"].s(), "{P:02d}"), parts_n, miss, one);
  if (k == 0) {
    fprintf(stderr, "dmeng: profile %s: n-gram variant %s absent (%s): the folder's own rows (%s)\n", profile.c_str(), vid.c_str(), one.c_str(),
            (*ng)["files"].str_or("").c_str());
    return true;
  }
  if (k < parts_n) {
    err = "profiles." + profile + ".ngram " + vid + ": " + std::to_string(k) + " of " + std::to_string(parts_n) + " parts present (" + miss + " missing)";
    return false;
  }
  const Json var = *v;  // (a copy: the merge below may move the variants member)
  for (auto& kv : var.obj) {
    if (Json* t = member(*ng, kv.first)) *t = kv.second;
    else ng->obj.push_back(kv);
  }
  ngram_variant = vid;
  fprintf(stderr, "dmeng: profile %s: n-gram rows from %s (variant %s, %s)\n", profile.c_str(), var["files"].s().c_str(), vid.c_str(),
          (*ng)["precision"].str_or("").c_str());
  return true;
}

// The Qwen families' layer kinds: config.json's layer_types (linear_attention / full_attention), else its
// full_attention_interval (every interval-th layer full, as transformers derives layer_types from it), against the
// manifest's model.layer_types (L, and `full` for full attention). Neither given: the manifest's alone.
static bool qwen_layer_kinds(const Json& tc, const std::string& types, char full, std::string& err) {
  if (const Json* lt = tc.get("layer_types")) {
    std::string got;
    for (size_t i = 0; i < lt->arr.size(); i++) {
      const std::string& k = lt->arr[i].s();
      if (k != "linear_attention" && k != "full_attention") {
        err = "config.json: text_config.layer_types[" + std::to_string(i) + "] is \"" + k + "\" (the family has linear_attention and full_attention)";
        return false;
      }
      got += k == "linear_attention" ? 'L' : full;
    }
    if (got != types) {
      err = "config.json: text_config.layer_types gives " + got + ", the manifest's model.layer_types is " + types;
      return false;
    }
  }
  if (const Json* fi = tc.get("full_attention_interval")) {
    const long long n = fi->i();
    std::string got;
    for (size_t i = 0; i < types.size() && n > 0; i++) got += (i + 1) % n ? 'L' : full;
    if (n <= 0 || got != types) {
      err = "config.json: text_config.full_attention_interval is " + json_text(*fi) + " (layers " + got + "), the manifest's model.layer_types is " + types;
      return false;
    }
  }
  return true;
}

// a field given in two places must agree (the family reads one of them)
static bool agree(const Json& a, const char* an, const Json& b, const char* bn, std::string& err) {
  if (a.is_null() || b.is_null() || a.f() == b.f()) return true;
  err = std::string("config.json: ") + an + " is " + json_text(a) + ", but " + bn + " is " + json_text(b);
  return false;
}

// RoPE's theta (rope_parameters, else the older text_config.rope_theta, else the family's default) and its partial
// factor (rope_parameters, else text_config), each checked against the other place when both give it
static bool qwen_rope(const Json& tc, std::string& theta, double& prf, std::string& err) {
  const Json& rp = tc["rope_parameters"];
  if (!agree(rp["rope_theta"], "text_config.rope_parameters.rope_theta", tc["rope_theta"], "text_config.rope_theta", err) ||
      !agree(rp["partial_rotary_factor"], "text_config.rope_parameters.partial_rotary_factor", tc["partial_rotary_factor"],
             "text_config.partial_rotary_factor", err))
    return false;
  theta = rp.get("rope_theta") ? py_str(rp["rope_theta"]) : tc.get("rope_theta") ? py_str(tc["rope_theta"]) : "10000000";
  prf = rp.get("partial_rotary_factor") ? rp["partial_rotary_factor"].f() : tc["partial_rotary_factor"].f(0.25);
  return true;
}

// light copies (fast mode's mix rule, experts.lite): affine 4-bit group 64 records in their own files, as cfg lines
// lite_rec_bytes, lite_layer_file and the matrices' offsets (none without experts.lite: the cfg lines are as before)
bool Manifest::lite_cfg(Cfg& out, std::string& err) const {
  if (lite_format.empty()) return true;
  const RecordFormat* lf = format(lite_format);
  if (!lf || lf->kind != "affine" || lf->bits != 4 || lf->group != 64 || lite_layer_file.empty()) {
    err = "experts.lite: an affine 4-bit group-64 format and a layer_file expected (" + lite_format + ")";
    return false;
  }
  std::string lp = lite_layer_file;
  const size_t q = lp.find("{L:02d}");
  if (q != std::string::npos) lp.replace(q, 7, "%02d");
  out.push_back({"lite_rec_bytes", I(lf->record_bytes)});
  out.push_back({"lite_layer_file", lp});
  const char* kinds[3] = {"gate_proj", "up_proj", "down_proj"};
  const char* mats[3] = {"gate", "up", "down"};
  for (int i = 0; i < 3; i++) {
    const MatrixLayout* L = lf->matrix(mats[i]);
    if (!L) {
      err = std::string("experts.lite: record format has no matrix ") + mats[i];
      return false;
    }
    out.push_back({std::string("lite_off_") + kinds[i], I(L->codes)});
    out.push_back({std::string("lite_soff_") + kinds[i], I(L->scales)});
    out.push_back({std::string("lite_boff_") + kinds[i], I(L->biases)});
  }
  return true;
}

bool Manifest::engine_cfg(Cfg& out, std::string& err) const {
  out.clear();
  int64_t eoff;
  if (!emb_offset(*this, eoff, err)) return false;
  auto need = [&](const Json& j, const char* k) -> const Json& {
    const Json* p = j.get(k);
    if (!p && err.empty()) err = std::string("config.json: missing ") + k;
    static const Json z;
    return p ? *p : z;
  };
  // every field of config.json against the family's table (config_check.cpp): a fixed one with another value is refused
  std::vector<std::string> unknown;
  if (!config_check(family, config, unknown, err)) return false;
  config_warn_unknown(dir, unknown);
  if (family == "qwen3_5_moe") {
    const Json& tc = config.get("text_config") ? config["text_config"] : config;
    if ((int64_t)need(tc, "hidden_size").i() != hidden || need(tc, "vocab_size").i() != vocab ||
        need(tc, "num_experts").i() != experts || need(tc, "num_experts_per_tok").i() != top_k ||
        need(tc, "num_hidden_layers").i() != physical_layers) {
      if (err.empty()) err = "manifest model / experts disagree with config.json";
      return false;
    }
    // one record format for every layer: affine, 4- or 8-bit codes, groups of 64 (ExpertFormat: Fmt::AFF4 / AFF8), or
    // the FP8 release's E4M3 codes with a bf16 scale per 128 x 128 block (fp8_block, Fmt::FP8B)
    const RecordFormat* f = format(layer_format.at(0));
    const bool fp8 = f && f->kind == "fp8_block" && f->bits == 8 && f->group == 128 &&
                     (f->scale_dtype.empty() || f->scale_dtype == "bfloat16" || f->scale_dtype == "float32");
    if (!f || (!fp8 && (f->kind != "affine" || (f->bits != 4 && f->bits != 8) || f->group != 64))) {
      err = "qwen3_5_moe expects one affine record format of 4 or 8 bits, groups of 64, or fp8_block 8-bit, blocks of 128 (bfloat16 or float32 scales)" +
            (f ? " (" + f->id + ": " + f->kind + " " + I(f->bits) + "-bit, group " + I(f->group) + ")" : std::string());
      return false;
    }
    for (auto& id : layer_format)
      if (id != layer_format.at(0)) {
        err = "qwen3_5_moe expects one record format for every layer (layer_format names " + layer_format.at(0) + " and " + id + ")";
        return false;
      }
    if (!qwen_layer_kinds(tc, layer_types, 'F', err)) return false;
    int64_t hd = need(tc, "head_dim").i();
    double prf;
    std::string theta;
    if (!qwen_rope(tc, theta, prf, err)) return false;
    out = {{"hidden", I(hidden)},
           {"layers", I(physical_layers)},
           {"layer_types", layer_types},
           {"experts", I(experts)},
           {"topk", I(top_k)},
           {"moe_inter", py_str(need(tc, "moe_intermediate_size"))},
           {"shared_inter", py_str(need(tc, "shared_expert_intermediate_size"))},
           {"norm_topk", I(tc.get("norm_topk_prob") ? (int64_t)tc["norm_topk_prob"].i() : 1)},
           {"lin_nk", py_str(need(tc, "linear_num_key_heads"))},
           {"lin_nv", py_str(need(tc, "linear_num_value_heads"))},
           {"lin_dk", py_str(need(tc, "linear_key_head_dim"))},
           {"lin_dv", py_str(need(tc, "linear_value_head_dim"))},
           {"conv_k", py_str(need(tc, "linear_conv_kernel_dim"))},
           {"n_heads", py_str(need(tc, "num_attention_heads"))},
           {"n_kv", py_str(need(tc, "num_key_value_heads"))},
           {"head_dim", I(hd)},
           {"rot_dim", I((int64_t)(hd * prf))},
           {"rope_theta", theta},
           {"eps", py_str(need(tc, "rms_norm_eps"))},
           {"vocab", I(vocab)},
           {"emb_file", emb_file},
           {"emb_off", I(eoff)},
           {"rec_bytes", I(f->record_bytes)},
           {"store_layer_file", layer_file_printf()}};
    const char* kinds[3] = {"gate_proj", "up_proj", "down_proj"};
    const char* mats[3] = {"gate", "up", "down"};
    for (int i = 0; i < 3; i++) {
      const MatrixLayout* L = f->matrix(mats[i]);
      if (!L) {
        err = std::string("record format has no matrix ") + mats[i];
        return false;
      }
      out.push_back({std::string("off_") + kinds[i], I(L->codes)});
      out.push_back({std::string("soff_") + kinds[i], I(L->scales)});
      out.push_back({std::string("boff_") + kinds[i], I(L->biases)});
    }
    if (!lite_cfg(out, err)) return false;  // light copies (fast mode's mix rule)
    if (fp8) out.push_back({"rec_kind", f->scale_dtype == "float32" ? "fp8_b128_f32" : "fp8_b128"});  // absent: affine (so an affine folder's cfg lines are as before)
    else if (f->bits == 8) out.push_back({"rec_bits", "8"});  // absent: 4 (so a 4-bit folder's cfg lines are as before)
    return err.empty();
  }
  if (family == "inkling2_loop") {
    const Json& tc = config["text_config"];
    const Json& loop = tc["loop_config"];
    if (need(tc, "hidden_size").i() != hidden || need(tc, "vocab_size").i() != vocab ||
        need(tc, "n_routed_experts").i() != experts || need(tc, "num_experts_per_tok").i() != top_k ||
        need(tc, "num_hidden_layers").i() != physical_layers) {
      if (err.empty()) err = "manifest model / experts disagree with config.json";
      return false;
    }
    const Json& caps = raw["experts"]["activation_caps"];
    std::string kind, fmt;
    for (char c : layer_types) kind += c == 'G' ? 'G' : 'L';
    for (auto& id : layer_format) {
      const RecordFormat* f = format(id);
      if (!f) {
        err = "unknown record format " + id;
        return false;
      }
      const bool nv = f->kind == "nvfp4" && f->bits == 4 && f->group == 16, mx = f->kind == "mxfp8" && f->bits == 8 && f->group == 32;
      if (!nv && !mx) {
        err = "inkling2_loop expects NVFP4 (group 16) or MXFP8 (group 32) records, " + id + " is " + f->kind + " " + I(f->bits) + "-bit, group " + I(f->group);
        return false;
      }
      fmt += nv ? 'N' : 'M';
    }
    // fields read in two places, or fixed relative to another field (the table in config_check.cpp)
    if (const Json* ll = tc.get("local_layer_ids")) {
      std::string got(layer_types.size(), 'G');
      for (auto& x : ll->arr)
        if (x.i() >= 0 && x.i() < (long long)got.size()) got[x.i()] = 'L';
      if (got != kind) {
        err = "config.json: text_config.local_layer_ids gives layers " + got + " (L sliding, G global), the manifest's model.layer_types " + kind;
        return false;
      }
    }
    if (tc.get("unpadded_vocab_size") && tc["unpadded_vocab_size"].i() != vocab_unpadded) {
      err = "config.json: text_config.unpadded_vocab_size is " + json_text(tc["unpadded_vocab_size"]) + ", the manifest's model.vocab_unpadded " + I(vocab_unpadded);
      return false;
    }
    if (!agree(tc["route_scale"], "text_config.route_scale", raw["experts"]["route_scale"], "the manifest's experts.route_scale", err) ||
        !agree(tc["mlp_gate_softcap"], "text_config.mlp_gate_softcap", caps["gate"], "the manifest's experts.activation_caps.gate", err) ||
        !agree(tc["mlp_up_softcap"], "text_config.mlp_up_softcap", caps["up"], "the manifest's experts.activation_caps.up", err) ||
        !agree(tc["swa_num_attention_heads"], "text_config.swa_num_attention_heads", tc["num_attention_heads"], "text_config.num_attention_heads", err) ||
        !agree(tc["swa_num_key_value_heads"], "text_config.swa_num_key_value_heads", tc["num_key_value_heads"], "text_config.num_key_value_heads", err) ||
        !agree(tc["swa_head_dim"], "text_config.swa_head_dim", tc["head_dim"], "text_config.head_dim", err) ||
        !agree(config["mtp_config"]["hidden_size"], "mtp_config.hidden_size", tc["hidden_size"], "text_config.hidden_size", err))
      return false;
    out = {{"model", family},
           {"bits", "8"},
           {"source", "resident_q8.safetensors_(mlx_run.py_--resident-bits_8_cache)"},
           {"hidden", I(hidden)},
           {"layers", I(physical_layers)},
           {"experts", I(experts)},
           {"topk", I(top_k)},
           {"inter", py_str(need(tc, "intermediate_size"))},
           {"heads", py_str(need(tc, "num_attention_heads"))},
           {"kv_heads", py_str(need(tc, "num_key_value_heads"))},
           {"head_dim", py_str(need(tc, "head_dim"))},
           {"d_rel", py_str(need(tc, "d_rel"))},
           {"rel_extent", py_str(need(tc, "rel_extent"))},
           {"window", py_str(need(tc, "sliding_window_size"))},
           {"gate_rank", py_str(need(loop, "gate_rank"))},
           {"core_start", py_str(need(loop, "core_start"))},
           {"core_end", py_str(need(loop, "core_end"))},
           {"passes", py_str(need(loop, "num_passes"))},
           {"block", py_str(need(tc, "n_layers_per_attn_res_block"))},
           {"vocab", I(vocab)},
           {"unpadded_vocab", I(vocab_unpadded)},
           {"softcap", py_str(need(tc, "final_logit_softcapping"))},
           {"gate_cap", caps.get("gate") ? py_str(caps["gate"]) : py_str(need(tc, "mlp_gate_softcap"))},
           {"up_cap", caps.get("up") ? py_str(caps["up"]) : py_str(need(tc, "mlp_up_softcap"))},
           {"route_scale", py_str(raw["experts"]["route_scale"])},
           {"eps", py_str(need(tc, "rms_norm_eps"))},
           {"qk_clip", py_str(need(tc, "qk_l2_clip_threshold"))},
           {"rel_clip", py_str(need(tc, "rel_l2_clip_threshold"))},
           {"log_floor", py_str(need(tc, "log_scaling_n_floor"))},
           {"log_alpha", py_str(need(tc, "log_scaling_alpha"))},
           {"sconv", py_str(need(tc, "sconv_kernel_size"))},
           {"layer_kind", kind},
           {"layer_format", fmt},
           {"emb_file", emb_file},
           {"emb_off", I(eoff)},
           {"layer_file", layer_file_printf()},
           {"eos", config.get("eos_token_id") ? py_str(config["eos_token_id"]) : "-1"}};
    if (!layer_paths.empty()) {  // a profile's own record files (apply_profile_experts): ';'-joined, one per layer
      std::string lp;
      for (auto& p : layer_paths) lp += (lp.empty() ? "" : ";") + p;
      out.push_back({"layer_paths", lp});
    }
    for (auto& f : formats) {
      std::string tag = f.kind == "nvfp4" ? "nv" : "mx";
      const MatrixLayout *gu = f.matrix("gate_up"), *dn = f.matrix("down");
      if (!gu || !dn) {
        err = "record format " + f.id + " lacks gate_up / down";
        return false;
      }
      out.push_back({tag + "_rec", I(f.record_bytes)});
      out.push_back({tag + "_gu_c", I(gu->codes)});
      out.push_back({tag + "_gu_s", I(gu->scales)});
      out.push_back({tag + "_dn_c", I(dn->codes)});
      out.push_back({tag + "_dn_s", I(dn->scales)});
      if (f.trailer >= 0) out.push_back({tag + "_trailer", I(f.trailer)});
    }
    return err.empty();
  }
  if (family == "qwen4_exp" || family == "qwen4_moe") {  // Qwen3.8-Flash-Next / Qwen4-35B-A3B (one code): config.json's
    // text_config, store/meta.json's record, extras.ngram
    const Json& tc = config.get("text_config") ? config["text_config"] : config;
    if (need(tc, "hidden_size").i() != hidden || need(tc, "vocab_size").i() != vocab || need(tc, "num_experts").i() != experts ||
        need(tc, "num_experts_per_tok").i() != top_k || need(tc, "num_hidden_layers").i() != physical_layers) {
      if (err.empty()) err = "manifest model / experts disagree with config.json";
      return false;
    }
    // one record format for every layer: affine, 4- or 8-bit codes, groups of 64 (ExpertFormat: Fmt::AFF4 / AFF8), or the
    // FP8 release's E4M3 codes with a scale per 128 x 128 block (fp8_block, Fmt::FP8B)
    const RecordFormat* f = format(layer_format.at(0));
    const bool fp8 = f && f->kind == "fp8_block" && f->bits == 8 && f->group == 128 &&
                     (f->scale_dtype.empty() || f->scale_dtype == "bfloat16" || f->scale_dtype == "float32");
    if (!f || (!fp8 && (f->kind != "affine" || (f->bits != 4 && f->bits != 8) || f->group != 64))) {
      err = family + " expects one affine record format of 4 or 8 bits, groups of 64, or fp8_block 8-bit, blocks of 128" +
            (f ? " (" + f->id + ": " + f->kind + " " + I(f->bits) + "-bit, group " + I(f->group) + ")" : std::string());
      return false;
    }
    for (auto& id : layer_format)
      if (id != layer_format.at(0)) {
        err = family + " expects one record format for every layer (layer_format names " + layer_format.at(0) + " and " + id + ")";
        return false;
      }
    const Json& rp = tc["rope_parameters"];
    const std::string rt = rp.get("rope_type") ? rp["rope_type"].s() : rp.get("type") ? rp["type"].s() : "default";
    if (rt != "default") {
      err = family + ": rope type " + rt + " (default only)";
      return false;
    }
    int ple = -1, nple = 0;
    for (auto& x : tc["ple_layer_ids"].arr) ple = (int)x.i() - 1, nple++;
    if (nple != 1) {
      err = family + ": one PLE layer expected (the n-gram store holds one table), config lists " + I(nple);
      return false;
    }
    const Json& ng = raw["extras"]["ngram"];
    if (ng.is_null()) {
      err = family + ": the manifest has no extras.ngram (the n-gram rows are part of the model)";
      return false;
    }
    const Json& eos = tc["eos_token_id"];
    const int64_t hd = need(tc, "head_dim").i();
    double prf;
    std::string theta;
    if (!qwen_rope(tc, theta, prf, err) || !qwen_layer_kinds(tc, layer_types, 'Q', err)) return false;
    std::string ngf = ng["files"].s();
    const size_t q = ngf.find("{P:02d}");
    if (q != std::string::npos) ngf.replace(q, 7, "%02d");
    // the Gated DeltaNet's output gate: output_gate_type, absent or null meaning hidden_act (transformers' Qwen4Exp)
    const std::string gate = tc["output_gate_type"].kind == Json::STR ? tc["output_gate_type"].s() : tc["hidden_act"].str_or("silu");
    if (gate != "sigmoid" && gate != "silu") {  // FCfg::from: sigmoid, else the 35B's silu gate
      err = "config.json: text_config.output_gate_type is " + json_text(tc["output_gate_type"]) + ", " + family + " computes \"sigmoid\" or \"silu\"";
      return false;
    }
    out = {{"model", family},
           {"hidden", I(hidden)},
           {"hc", I(tc["hc_count"].i(4))},
           {"hc_low", I(tc["hc_lowrank"].i(320))},
           {"layers", I(physical_layers)},
           {"layer_types", layer_types},
           {"experts", I(experts)},
           {"topk", I(top_k)},
           {"moe_inter", py_str(need(tc, "moe_intermediate_size"))},
           {"shared_inter", py_str(need(tc, "shared_expert_intermediate_size"))},
           {"norm_topk", I(tc.get("norm_topk_prob") ? (int64_t)tc["norm_topk_prob"].i() : 1)},
           {"lin_nk", py_str(need(tc, "linear_num_key_heads"))},
           {"lin_nv", py_str(need(tc, "linear_num_value_heads"))},
           {"lin_dk", py_str(need(tc, "linear_key_head_dim"))},
           {"lin_dv", py_str(need(tc, "linear_value_head_dim"))},
           {"conv_k", py_str(need(tc, "linear_conv_kernel_dim"))},
           {"gate", gate},
           {"n_heads", py_str(need(tc, "num_attention_heads"))},
           {"n_kv", py_str(need(tc, "num_key_value_heads"))},
           {"head_dim", I(hd)},
           {"rot_dim", I((int64_t)(hd * prf))},
           {"rope_theta", theta},
           {"ix_heads", I(tc["indexer_n_heads"].i(4))},
           {"ix_kv", I(tc["indexer_kv_heads"].i(1))},
           {"ix_dim", I(tc["indexer_head_dim"].i(128))},
           {"ix_budget", I(tc["indexer_budget"].i(2048))},
           {"ix_ratio", I(tc["indexer_compress_ratio"].i(4))},
           {"ple_layer", I(ple)},
           {"ple_dim", I(tc["ple_embed_dim"].i(hidden))},
           {"ple_conv_k", I(tc["ple_conv_kernel_size"].i(4))},
           {"ng_size", I(tc["ngram_size"].i(3))},
           {"ng_hpn", I(tc["heads_per_ngram"].i(8))},
           {"ng_base", I(tc["ngram_vocab_size_base"].i(20000000))},
           {"ng_div", I(tc["make_ngram_vocab_size_divisible_by"].i(128))},
           {"ng_seed", I(tc["seed"].i(1234))},
           {"eos", eos.kind == Json::ARR ? py_str(eos[0]) : py_str(need(tc, "eos_token_id"))},
           {"ng_files", ngf},
           {"ng_parts", I(ng["parts"].i())},
           {"ng_rows", I(ng["rows"].i())},
           {"ng_rows_per_part", I(ng["rows_per_part"].i())},
           {"ng_dim", I(ng["dim"].i())},
           {"ng_bpr", I(ng["bytes_per_row"].i())},
           {"eps", py_str(need(tc, "rms_norm_eps"))},
           {"vocab", I(vocab)},
           {"emb_file", emb_file},
           {"emb_off", I(eoff)},
           {"rec_bytes", I(f->record_bytes)},
           {"store_layer_file", layer_file_printf()}};
    const char* kinds[3] = {"gate_proj", "up_proj", "down_proj"};
    const char* mats[3] = {"gate", "up", "down"};
    for (int i = 0; i < 3; i++) {
      const MatrixLayout* L = f->matrix(mats[i]);
      if (!L) {
        err = std::string("record format has no matrix ") + mats[i];
        return false;
      }
      out.push_back({std::string("off_") + kinds[i], I(L->codes)});
      out.push_back({std::string("soff_") + kinds[i], I(L->scales)});
      out.push_back({std::string("boff_") + kinds[i], I(L->biases)});
    }
    if (!lite_cfg(out, err)) return false;  // light copies (fast mode's mix rule)
    if (fp8) out.push_back({"rec_kind", f->scale_dtype == "float32" ? "fp8_b128_f32" : "fp8_b128"});  // absent: affine
    else if (f->bits == 8) out.push_back({"rec_bits", "8"});  // absent: 4 (so a 4-bit folder's cfg lines are as before)
    // the n-gram rows of the FP8 release, as released: E4M3 codes with one scale for the whole table (extras.ngram
    // precision fp8_e4m3_rows, scale); absent: int8 rows with their own fp16 scale (every earlier store)
    // aff4_row_ngram: 4-bit rows, an fp16 scale and an fp16 bias per row (absent: as before, no cfg line)
    const std::string ngp = ng["precision"].str_or("");
    if (ngp == "fp8_e4m3_rows") {
      if (ng["bytes_per_row"].i() != ng["dim"].i() || ng["scale"].kind != Json::NUM) {
        err = family + ": extras.ngram fp8_e4m3_rows needs bytes_per_row = dim and a scale";
        return false;
      }
      out.push_back({"ng_kind", "fp8_e4m3"});
      out.push_back({"ng_scale", ng["scale"].text});
    } else if (ngp == "aff4_row_ngram") {
      if (ng["dim"].i() % 2 || ng["bytes_per_row"].i() != 4 + ng["dim"].i() / 2) {
        err = family + ": extras.ngram aff4_row_ngram needs an even dim and bytes_per_row = 4 + dim / 2";
        return false;
      }
      out.push_back({"ng_kind", "aff4"});
    } else if (!ngp.empty() && ngp != "int8_row_ngram") {
      err = family + ": extras.ngram precision " + ngp + " (int8_row_ngram, fp8_e4m3_rows or aff4_row_ngram)";
      return false;
    }
    return err.empty();
  }
  if (family == "deepseek_v41") {  // DeepSeek-V4.1-Flash: the architecture's cfg lines are in the shipped resident file
    // (python/convert/deepseek_v41/convert.py writes them from config.json); the manifest supplies the files, the expert
    // record, and the shape values that must agree with that file (src/models/deepseek_v41/deepseek_v41.cpp reads both)
    std::string fid;
    for (auto& id : layer_format) {
      if (!fid.empty() && id != fid) {
        err = family + " expects one record format for every layer (layer_format names " + fid + " and " + id + ")";
        return false;
      }
      fid = id;
    }
    const RecordFormat* f = format(fid);
    if (!f || f->kind != "mxfp4" || f->bits != 4 || f->group != 32) {
      err = family + " expects one native MXFP4 record format (E2M1 codes, UE8M0 scales per 32)" +
            (f ? " (" + f->id + ": " + f->kind + " " + I(f->bits) + "-bit, group " + I(f->group) + ")" : std::string());
      return false;
    }
    if (router_rule != "sqrtsoftplus_bias_topk_scaled" || activation != "clamped_swiglu") {
      err = family + ": experts.router must be sqrtsoftplus_bias_topk_scaled and experts.activation clamped_swiglu";
      return false;
    }
    if (config.kind == Json::OBJ) {  // config.json beside the manifest: the shape must agree
      const Json& tc = config.get("text_config") ? config["text_config"] : config;
      auto pick = [&](const char* a, const char* b) -> const Json& { return tc.get(a) ? tc[a] : need(tc, b); };
      if (pick("dim", "hidden_size").i() != hidden || pick("vocab_size", "vocab_size").i() != vocab ||
          pick("n_routed_experts", "n_routed_experts").i() != experts || pick("n_activated_experts", "num_experts_per_tok").i() != top_k ||
          pick("n_layers", "num_hidden_layers").i() != physical_layers) {
        if (err.empty()) err = "manifest model / experts disagree with config.json";
        return false;
      }
    }
    out = {{"model", family},
           {"hidden", I(hidden)},
           {"layers", I(physical_layers)},
           {"experts", I(experts)},
           {"topk", I(top_k)},
           {"vocab", I(vocab)},
           {"record_bytes", I(f->record_bytes)},
           {"emb_file", emb_file},
           {"emb_off", I(eoff)},
           {"layer_file", layer_file_printf()}};
    if (!layer_paths.empty()) {
      std::string lp;
      for (auto& p : layer_paths) lp += (lp.empty() ? "" : ";") + p;
      out.push_back({"layer_paths", lp});
    }
    return err.empty();
  }
  err = "engine_cfg: no engine reads family " + family + " yet";
  return false;
}

const std::vector<std::pair<std::string, char>>& cfg_keys(const std::string& family) {
  static const std::vector<std::pair<std::string, char>> q36 = {
      {"hidden", 'i'}, {"layers", 'i'}, {"experts", 'i'}, {"topk", 'i'}, {"moe_inter", 'i'}, {"shared_inter", 'i'},
      {"norm_topk", 'i'}, {"lin_nk", 'i'}, {"lin_nv", 'i'}, {"lin_dk", 'i'}, {"lin_dv", 'i'}, {"conv_k", 'i'},
      {"n_heads", 'i'}, {"n_kv", 'i'}, {"head_dim", 'i'}, {"rot_dim", 'i'}, {"vocab", 'i'}, {"eps", 'f'},
      {"rope_theta", 'd'}, {"layer_types", 's'}, {"rec_bytes", 'i'}, {"off_gate_proj", 'i'}, {"soff_gate_proj", 'i'},
      {"boff_gate_proj", 'i'}, {"off_up_proj", 'i'}, {"soff_up_proj", 'i'}, {"boff_up_proj", 'i'},
      {"off_down_proj", 'i'}, {"soff_down_proj", 'i'}, {"boff_down_proj", 'i'}, {"emb_off", 'i'}, {"emb_file", 's'},
      {"store_layer_file", 's'}, {"rec_bits", 'I'}, {"rec_kind", 'S'}, {"lite_rec_bytes", 'I'}, {"lite_layer_file", 'S'},
      {"lite_off_gate_proj", 'I'}, {"lite_soff_gate_proj", 'I'}, {"lite_boff_gate_proj", 'I'}, {"lite_off_up_proj", 'I'},
      {"lite_soff_up_proj", 'I'}, {"lite_boff_up_proj", 'I'}, {"lite_off_down_proj", 'I'}, {"lite_soff_down_proj", 'I'},
      {"lite_boff_down_proj", 'I'}};
  static const std::vector<std::pair<std::string, char>> ink = {
      {"hidden", 'i'}, {"layers", 'i'}, {"experts", 'i'}, {"topk", 'i'}, {"inter", 'i'}, {"heads", 'i'},
      {"kv_heads", 'i'}, {"head_dim", 'i'}, {"d_rel", 'i'}, {"rel_extent", 'i'}, {"window", 'i'}, {"gate_rank", 'i'},
      {"core_start", 'i'}, {"core_end", 'i'}, {"passes", 'i'}, {"block", 'i'}, {"vocab", 'i'}, {"unpadded_vocab", 'i'},
      {"sconv", 'i'}, {"eos", 'i'}, {"softcap", 'f'}, {"gate_cap", 'f'}, {"up_cap", 'f'}, {"route_scale", 'f'},
      {"eps", 'f'}, {"qk_clip", 'f'}, {"rel_clip", 'f'}, {"log_floor", 'f'}, {"log_alpha", 'f'}, {"layer_kind", 's'},
      {"layer_format", 's'}, {"nv_rec", 'i'}, {"nv_gu_c", 'i'}, {"nv_gu_s", 'i'}, {"nv_dn_c", 'i'}, {"nv_dn_s", 'i'},
      {"mx_rec", 'i'}, {"mx_gu_c", 'i'}, {"mx_gu_s", 'i'}, {"mx_dn_c", 'i'}, {"mx_dn_s", 'i'}, {"nv_trailer", 'i'},
      {"emb_off", 'i'}, {"emb_file", 's'}, {"layer_file", 's'}};
  static const std::vector<std::pair<std::string, char>> flash = {
      {"hidden", 'i'}, {"hc", 'i'}, {"hc_low", 'i'}, {"layers", 'i'}, {"experts", 'i'}, {"topk", 'i'}, {"moe_inter", 'i'},
      {"shared_inter", 'i'}, {"norm_topk", 'i'}, {"lin_nk", 'i'}, {"lin_nv", 'i'}, {"lin_dk", 'i'}, {"lin_dv", 'i'},
      {"conv_k", 'i'}, {"n_heads", 'i'}, {"n_kv", 'i'}, {"head_dim", 'i'}, {"rot_dim", 'i'}, {"ix_heads", 'i'}, {"ix_kv", 'i'},
      {"ix_dim", 'i'}, {"ix_budget", 'i'}, {"ix_ratio", 'i'}, {"ple_layer", 'i'}, {"ple_dim", 'i'}, {"ple_conv_k", 'i'},
      {"ng_size", 'i'}, {"ng_hpn", 'i'}, {"ng_base", 'i'}, {"ng_div", 'i'}, {"ng_seed", 'i'}, {"eos", 'i'}, {"ng_parts", 'i'},
      {"ng_rows", 'i'}, {"ng_rows_per_part", 'i'}, {"ng_dim", 'i'}, {"ng_bpr", 'i'}, {"vocab", 'i'}, {"eps", 'f'},
      {"rope_theta", 'd'}, {"layer_types", 's'}, {"gate", 's'}, {"ng_files", 's'}, {"rec_bytes", 'i'}, {"off_gate_proj", 'i'},
      {"soff_gate_proj", 'i'}, {"boff_gate_proj", 'i'}, {"off_up_proj", 'i'}, {"soff_up_proj", 'i'}, {"boff_up_proj", 'i'},
      {"off_down_proj", 'i'}, {"soff_down_proj", 'i'}, {"boff_down_proj", 'i'}, {"emb_off", 'i'}, {"emb_file", 's'},
      {"store_layer_file", 's'}, {"rec_bits", 'I'}, {"rec_kind", 'S'}, {"lite_rec_bytes", 'I'}, {"lite_layer_file", 'S'},
      {"lite_off_gate_proj", 'I'}, {"lite_soff_gate_proj", 'I'}, {"lite_boff_gate_proj", 'I'}, {"lite_off_up_proj", 'I'},
      {"lite_soff_up_proj", 'I'}, {"lite_boff_up_proj", 'I'}, {"lite_off_down_proj", 'I'}, {"lite_soff_down_proj", 'I'},
      {"lite_boff_down_proj", 'I'}, {"ng_kind", 'S'}, {"ng_scale", 'S'}};
  // deepseek_v41: the lines engine_cfg gives (the rest are the shipped resident file's own)
  static const std::vector<std::pair<std::string, char>> dsv41 = {
      {"hidden", 'i'}, {"layers", 'i'}, {"experts", 'i'}, {"topk", 'i'}, {"vocab", 'i'}, {"record_bytes", 'i'},
      {"emb_file", 's'}, {"emb_off", 'i'}, {"layer_file", 's'}};
  static const std::vector<std::pair<std::string, char>> none;
  if (family == "qwen3_5_moe") return q36;
  if (family == "inkling2_loop") return ink;
  if (family == "qwen4_exp" || family == "qwen4_moe") return flash;
  if (family == "deepseek_v41") return dsv41;
  return none;
}

bool manifest_validate(const Manifest& m, std::vector<std::string>& problems) {
  if ((int64_t)m.layer_format.size() != m.physical_layers) problems.push_back("layer_format has the wrong length");
  if ((int64_t)m.layer_types.size() != m.physical_layers) problems.push_back("layer_types has the wrong length");
  if (!m.step_layer.empty() && (int64_t)m.step_layer.size() != m.steps) problems.push_back("step_layer has the wrong length");
  for (auto& f : m.formats) {
    if (m.page && f.record_bytes % m.page) problems.push_back(f.id + ": record_bytes is not a whole number of pages");
    for (auto& L : f.matrices) {
      int64_t n = L.rows * L.cols;
      int64_t code_bytes = f.kind == "nvfp4" || (f.kind == "affine" && f.bits == 4) ? n / 2 : n;
      int64_t scale_bytes = (n / f.group) * (f.kind == "affine" ? 2 : 1);
      if (f.kind == "fp8_block")  // one bf16 (or fp32) scale per block
        scale_bytes = f.group > 0 ? (L.rows / f.group) * (L.cols / f.group) * (f.scale_dtype == "float32" ? 4 : 2) : 0;
      if (L.codes < 0 || L.codes + code_bytes > f.record_bytes_used) problems.push_back(f.id + "." + L.name + ": codes outside the record");
      if (L.scales < 0 || L.scales + scale_bytes > f.record_bytes_used) problems.push_back(f.id + "." + L.name + ": scales outside the record");
      if (L.biases >= 0 && L.biases + scale_bytes > f.record_bytes_used) problems.push_back(f.id + "." + L.name + ": biases outside the record");
    }
    if (f.trailer >= 0 && f.trailer + 16 > f.record_bytes_used) problems.push_back(f.id + ": trailer outside the record");
  }
  for (auto& id : m.layer_format)
    if (!m.format(id)) problems.push_back("layer_format names unknown format " + id);
  int ndef = 0;
  for (auto& r : m.routers) {
    ndef += r.is_default;
    if (!m.part(r.path)) problems.push_back("router " + r.id + ": " + r.path + " is not a part");
    if (r.targets != m.steps) problems.push_back("router " + r.id + ": targets != steps");
  }
  if (!m.routers.empty() && ndef != 1) problems.push_back("routers: exactly one default expected");
  for (auto& d : m.derived)
    for (auto& f : d.from)
      if (!m.part(f)) problems.push_back("derived " + d.id + ": source " + f + " is not a part");
  for (int L = 0; L < m.physical_layers; L++) {
    char b[512];
    snprintf(b, sizeof b, m.layer_file_printf().c_str(), L);
    const Part* p = m.part(b);
    const RecordFormat* f = L < (int)m.layer_format.size() ? m.format(m.layer_format[L]) : nullptr;
    if (!p) problems.push_back(std::string(b) + " is not a part");
    else if (f && p->bytes >= 0 && p->bytes != f->record_bytes * m.experts) problems.push_back(std::string(b) + ": bytes != experts x record_bytes");
  }
  // declared alternatives: experts.variants (layer folders of a known format, every layer file a part of the right size),
  // extras.ngram.variants (every part file a part of rows x bytes_per_row), and the profiles' selections name them
  for (auto& kv : m.raw["experts"]["variants"].obj) {
    const Json& v = kv.second;
    const std::string fid = v["format"].str_or(m.layer_format.empty() ? "" : m.layer_format[0]);
    const RecordFormat* f = m.format(fid);
    if (!f) problems.push_back("experts.variants." + kv.first + ": unknown format " + fid);
    if (v["layer_file"].kind != Json::STR) {
      problems.push_back("experts.variants." + kv.first + ": no layer_file");
      continue;
    }
    const std::string lp = printf_pattern(v["layer_file"].s(), "{L:02d}");
    for (int L = 0; L < m.physical_layers; L++) {
      char b[512];
      snprintf(b, sizeof b, lp.c_str(), L);
      const Part* p = m.part(b);
      if (!p) problems.push_back(std::string(b) + " (experts.variants." + kv.first + ") is not a part");
      else if (f && p->bytes >= 0 && p->bytes != f->record_bytes * m.experts) problems.push_back(std::string(b) + ": bytes != experts x record_bytes");
    }
  }
  const Json& ng = m.raw["extras"]["ngram"];
  for (auto& kv : ng["variants"].obj) {
    const Json& v = kv.second;
    auto key = [&](const char* k) -> const Json& { return v[k].is_null() ? ng[k] : v[k]; };
    const std::string prec = key("precision").str_or("");
    if (prec != "int8_row_ngram" && prec != "fp8_e4m3_rows" && prec != "aff4_row_ngram")
      problems.push_back("extras.ngram.variants." + kv.first + ": precision " + prec);
    if (v["files"].kind != Json::STR) {
      problems.push_back("extras.ngram.variants." + kv.first + ": no files");
      continue;
    }
    const std::string fp = printf_pattern(v["files"].s(), "{P:02d}");
    const int64_t np = key("parts").i(), rpp = key("rows_per_part").i(), rows = key("rows").i(), bpr = key("bytes_per_row").i();
    for (int64_t P = 0; P < np; P++) {
      char b[512];
      snprintf(b, sizeof b, fp.c_str(), (int)P);
      const Part* p = m.part(b);
      const int64_t nr = P + 1 < np ? rpp : rows - (np - 1) * rpp;
      if (!p) problems.push_back(std::string(b) + " (extras.ngram.variants." + kv.first + ") is not a part");
      else if (p->bytes >= 0 && p->bytes != nr * bpr) problems.push_back(std::string(b) + ": bytes != rows x bytes_per_row");
    }
  }
  for (auto& kv : m.raw["profiles"].obj) {
    const std::string ev = kv.second["experts"]["variant"].str_or(""), nv = kv.second["ngram"].str_or("");
    if (!ev.empty() && !m.raw["experts"]["variants"].get(ev)) problems.push_back("profiles." + kv.first + ".experts.variant names no experts.variants entry " + ev);
    if (!nv.empty() && !ng["variants"].get(nv)) problems.push_back("profiles." + kv.first + ".ngram names no extras.ngram.variants entry " + nv);
  }
  if (!m.lite_format.empty()) {  // the light copies' files (experts.lite)
    const RecordFormat* f = m.format(m.lite_format);
    if (!f) problems.push_back("experts.lite names unknown format " + m.lite_format);
    std::string lp = m.lite_layer_file;
    const size_t q = lp.find("{L:02d}");
    if (q != std::string::npos) lp.replace(q, 7, "%02d");
    for (int L = 0; L < m.physical_layers && f; L++) {
      char b[512];
      snprintf(b, sizeof b, lp.c_str(), L);
      const Part* p = m.part(b);
      if (!p) problems.push_back(std::string(b) + " (experts.lite) is not a part");
      else if (p->bytes >= 0 && p->bytes != f->record_bytes * m.experts) problems.push_back(std::string(b) + ": bytes != experts x record_bytes");
    }
  }
  return problems.empty();
}

bool Manifest::check_derived(const Derived& d, const std::string& path, std::string& err) const {
  struct stat st;
  if (stat(path.c_str(), &st) != 0) {
    err = path + ": missing";
    return false;
  }
  if (d.bytes >= 0 && (int64_t)st.st_size != d.bytes) {
    err = path + ": " + std::to_string((long long)st.st_size) + " bytes, the manifest's " + d.id + " lists " + std::to_string((long long)d.bytes);
    return false;
  }
  if (d.sha256.empty()) return true;
#ifdef __APPLE__
  const long long mt = (long long)st.st_mtimespec.tv_sec * 1000000000LL + st.st_mtimespec.tv_nsec;
#else  // (Linux and the other POSIX systems: the format-only build)
  const long long mt = (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
#endif
  const std::string base = path.substr(path.rfind('/') + 1);
  // where the record of a check is kept: the cache folder's checked/, else (a folder the process may not write into,
  // e.g. one copied onto a phone by cable) $HOME/Library/Caches/dmeng/checked/
  std::vector<std::string> stamps = {cache_dir() + "/checked"};
  if (const char* home = getenv("HOME")) stamps.push_back(std::string(home) + "/Library/Caches/dmeng/checked");
  char want[256];
  snprintf(want, sizeof want, "%lld %lld %s", (long long)st.st_size, mt, d.sha256.c_str());
  // checked before in this process: not hashed again
  static std::mutex memo_mu;
  static std::set<std::string> memo;
  const std::string memo_key = path + "|" + want;
  {
    std::lock_guard<std::mutex> lk(memo_mu);
    if (memo.count(memo_key)) return true;
  }
  for (auto& sd : stamps)
    if (FILE* f = fopen((sd + "/" + base + ".sha256").c_str(), "r")) {  // checked before, and the file has not changed since
      char got[256] = {0};
      const bool same = fgets(got, sizeof got, f) && std::string(got).rfind(want, 0) == 0;
      fclose(f);
      if (same) return true;
    }
  std::string e2;
  const std::string h = sha256_file(path, e2, false);
  if (h != d.sha256) {
    err = path + ": sha256 " + (h.empty() ? e2 : h) + " is not the manifest's " + d.id + " (" + d.sha256 + "): derive it again or fetch it again";
    return false;
  }
  {
    std::lock_guard<std::mutex> lk(memo_mu);
    memo.insert(memo_key);
  }
  std::string why;
  for (size_t i = 0; i < stamps.size(); i++) {
    if (i == 0) mkdir(cache_dir().c_str(), 0755);
    else {  // $HOME/Library/Caches exists in an app's container; dmeng/ under it may not
      mkdir((stamps[i].substr(0, stamps[i].rfind('/'))).c_str(), 0755);
    }
    mkdir(stamps[i].c_str(), 0755);
    const std::string stamp = stamps[i] + "/" + base + ".sha256";
    FILE* f = fopen(stamp.c_str(), "w");
    if (!f) {
      why += stamp + ": " + strerror(errno) + "; ";
      continue;
    }
    bool ok = fprintf(f, "%s\n", want) > 0;
    ok = fclose(f) == 0 && ok;
    if (ok) return true;
    unlink(stamp.c_str());  // no half-written record left behind
    why += stamp + ": write failed; ";
  }
  fprintf(stderr, "dmeng: %s checked (sha256), but no record of it could be written (%s): hashed again at the next launch\n", base.c_str(), why.c_str());
  return true;
}

}  // namespace ms
