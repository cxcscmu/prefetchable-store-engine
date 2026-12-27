// The fast prompt path's half-precision GPU products (src/core/gpu_half.h) against an fp64 reference of the same
// dequantised weights, on random data (no model), and their throughput. Not bit-exact by design: the check is the
// error relative to the outputs' size (fp16 inputs and weights, fp32 accumulation: about 1e-3), and the MoE block's
// combination order.
//   gpu_half_check [reps]        everything
//   gpu_half_check --routing     the routing rule only: single step = batched step = GPU
//   gpu_half_check --probe       the CPU / GPU bandwidth probe only
// Without a usable GPU nothing is checked: exit code 1, or 0 with --allow-no-gpu (any mode)
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../../src/core/gpu_half.h"
#include "dmeng/routing_policy.h"
#include "../../src/models/common/gated_attn.h"
#include "../../src/models/common/gdn.h"
#include "../../src/models/deepseek_v41/deepseek_v41.h"

using namespace dm;
using hc = std::chrono::steady_clock;

static uint8_t* region(size_t n) {
  void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  return p == MAP_FAILED ? nullptr : (uint8_t*)p;
}

struct Mat {
  Weight w;
  size_t bytes = 0;
};

static size_t make_kind(uint8_t* p, Weight::Kind kind, int R, int K, std::mt19937& rng, Weight& w) {
  std::uniform_int_distribution<int> code(0, 255);
  std::normal_distribution<float> nd(0.f, 1.f);
  w = Weight();
  w.kind = kind;
  w.rows = R;
  w.cols = K;
  if (kind == Weight::NVFP4 || kind == Weight::NVFP4_MSB2) {
    const size_t cb = (size_t)R * (K / 2), sb = (size_t)R * (K / 16);
    for (size_t i = 0; i < cb; i++) p[i] = (uint8_t)code(rng);
    for (size_t i = 0; i < sb; i++) p[cb + i] = (uint8_t)(0x28 + (code(rng) & 0x1F));  // positive finite E4M3 scales
    w.c = p;
    w.s = p + cb;
    w.gmul = 0.03f;
    return (cb + sb + 255) & ~size_t(255);
  }
  if (kind == Weight::MXFP4 || kind == Weight::MXFP4_MSB2) {
    const size_t cb = (size_t)R * (K / 2), sb = (size_t)R * (K / 32);
    for (size_t i = 0; i < cb; i++) p[i] = (uint8_t)code(rng);
    for (size_t i = 0; i < sb; i++) p[cb + i] = (uint8_t)(122 + (code(rng) & 7));  // UE8M0 ~ 2^-5..2^2
    w.c = p;
    w.s = p + cb;
    return (cb + sb + 255) & ~size_t(255);
  }
  if (kind == Weight::MXFP8) {
    const size_t cb = (size_t)R * K, sb = (size_t)R * (K / 32);
    for (size_t i = 0; i < cb; i++) {
      p[i] = (uint8_t)code(rng);
      if ((p[i] & 0x7F) == 0x7F) p[i] ^= 1;  // (not a number in E4M3)
    }
    for (size_t i = 0; i < sb; i++) p[cb + i] = (uint8_t)(114 + (code(rng) & 3));  // UE8M0 2^-13..2^-10, a release's range
    w.c = p;
    w.s = p + cb;
    return (cb + sb + 255) & ~size_t(255);
  }
  const int bits = (kind == Weight::AFF8) ? 8 : 4;
  const size_t cb = (size_t)R * (bits == 8 ? K : K / 2), sb = (size_t)R * (K / 64) * 2;
  for (size_t i = 0; i < cb; i++) p[i] = (uint8_t)code(rng);
  _Float16* s = (_Float16*)(p + cb);
  _Float16* b = (_Float16*)(p + cb + sb);
  const float q = bits == 8 ? 255.f : 15.f;
  for (size_t i = 0; i < (size_t)R * (K / 64); i++) {
    const float sc = 0.04f / q * (1.f + 0.3f * std::fabs(nd(rng)));
    s[i] = (_Float16)sc;
    b[i] = (_Float16)(-0.5f * q * sc + 0.002f * nd(rng));
  }
  w.c = p;
  w.s = s;
  w.b = b;
  return (cb + 2 * sb + 255) & ~size_t(255);
}

static size_t make(uint8_t* p, int bits, int R, int K, std::mt19937& rng, Weight& w) {
  return make_kind(p, bits == 8 ? Weight::AFF8 : Weight::AFF4, R, K, rng, w);
}

static double wv(const Weight& w, int r, int k) {
  static constexpr double E2M1[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6};
  static constexpr double E2M1_M2[16] = {1, 1, 1, 1, 4, 4, 4, 4, -1, -1, -1, -1, -4, -4, -4, -4};
  if (w.kind == Weight::NVFP4 || w.kind == Weight::NVFP4_MSB2) {
    const uint8_t by = w.c[(size_t)r * (w.cols / 2) + k / 2];
    const int nib = (k & 1) ? by >> 4 : by & 15;
    const uint8_t cb = ((const uint8_t*)w.s)[(size_t)r * (w.cols / 16) + k / 16];
    const int exp = (cb >> 3) & 15, man = cb & 7;
    const double sgn = (cb & 0x80) ? -1.0 : 1.0;
    const double sc = exp ? sgn * std::ldexp(1.0 + man / 8.0, exp - 7) : sgn * std::ldexp(man / 8.0, -6);
    const double v = (w.kind == Weight::NVFP4_MSB2) ? E2M1_M2[nib] : E2M1[nib];
    return v * sc * (double)w.gmul;
  }
  if (w.kind == Weight::MXFP4 || w.kind == Weight::MXFP4_MSB2) {
    const uint8_t by = w.c[(size_t)r * (w.cols / 2) + k / 2];
    const int nib = (k & 1) ? by >> 4 : by & 15;
    const uint8_t e = ((const uint8_t*)w.s)[(size_t)r * (w.cols / 32) + k / 32];
    const double sc = e < 255 ? std::ldexp(1.0, (int)e - 127) : 0.0;
    const double v = (w.kind == Weight::MXFP4_MSB2) ? E2M1_M2[nib] : E2M1[nib];
    return v * sc;
  }
  if (w.kind == Weight::MXFP8) {
    const uint8_t cb = w.c[(size_t)r * w.cols + k], e = ((const uint8_t*)w.s)[(size_t)r * (w.cols / 32) + k / 32];
    const int exp = (cb >> 3) & 15, man = cb & 7;
    return (cb & 0x80 ? -1.0 : 1.0) * (exp ? std::ldexp(1.0 + man / 8.0, exp - 7) : std::ldexp(man / 8.0, -6)) * std::ldexp(1.0, (int)e - 127);
  }
  const int NG = w.cols / 64;
  const double s = (double)((const _Float16*)w.s)[(size_t)r * NG + k / 64], b = (double)((const _Float16*)w.b)[(size_t)r * NG + k / 64];
  double c;
  if (w.kind == Weight::AFF8) c = w.c[(size_t)r * w.cols + k];
  else {
    const uint8_t by = w.c[(size_t)r * (w.cols / 2) + k / 2];
    const int nib = (k & 1) ? by >> 4 : by & 15;
    c = (w.kind == Weight::AFF4_MSB2) ? ((nib & 12) + 1.5) : (double)nib;
  }
  return c * s + b;
}

// the larger error; not a number: infinite (std::max would drop it)
static double worst(double a, double b) { return std::isfinite(b) ? std::max(a, b) : INFINITY; }

// ---- a whole DeepSeek-V4.1 model, tiny and random (as tests/deepseek_v41/make_tiny.py makes it), written to a folder of its own and run
// by the engine: the pass on the GPU (Flash::gpu_pass) against the exact fp32 path, position by position
namespace tinyds {
constexpr int H = 128, NL = 4, NE = 16, K = 4, I = 64, V = 512, D = 64, NH = 4, QR = 64, OG = 2, OR = 32, RD = 32, IH = 2, ID = 32, NG = 3, ENH = 2, ED = 64;

struct Writer {  // a DMENGRES1 file
  std::string head;
  std::vector<uint8_t> data;
  std::mt19937 rng{7};
  std::vector<float> rnd(size_t n, double a, double mean = 0) {
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<float> v(n);
    for (float& x : v) x = (float)(mean + a * d(rng));
    return v;
  }
  void add(const std::string& name, const char* type, const void* p, size_t nb, const std::vector<int>& shape) {
    data.resize((data.size() + 255) & ~size_t(255));
    head += "t " + name + " " + type + " " + std::to_string(data.size()) + " " + std::to_string(nb) + " " + std::to_string(shape.size());
    for (int d : shape) head += " " + std::to_string(d);
    head += "\n";
    data.insert(data.end(), (const uint8_t*)p, (const uint8_t*)p + nb);
  }
  void f32(const std::string& name, const std::vector<float>& v) { add(name, "f32", v.data(), v.size() * 4, {(int)v.size()}); }
  void i64(const std::string& name, const std::vector<int64_t>& v) { add(name, "i64", v.data(), v.size() * 8, {(int)v.size()}); }
  void mat(const std::string& name, int R, int C, double a, bool q8) {
    const auto v = rnd((size_t)R * C, a);
    if (!q8 || R < 32) {
      std::vector<uint16_t> b(v.size());
      for (size_t i = 0; i < v.size(); i++) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        b[i] = (uint16_t)((u + 0x8000u) >> 16);
      }
      return add(name, "bf16", b.data(), b.size() * 2, {R, C});
    }
    std::vector<uint8_t> c(v.size());
    std::vector<_Float16> s(v.size() / 64), b(v.size() / 64);
    for (size_t g = 0; g < s.size(); g++) {
      const auto mm = std::minmax_element(v.begin() + g * 64, v.begin() + (g + 1) * 64);
      s[g] = (_Float16)((*mm.second - *mm.first) / 255.f), b[g] = (_Float16)*mm.first;
      for (size_t i = g * 64; i < (g + 1) * 64; i++) c[i] = (uint8_t)std::clamp(std::lround((v[i] - (float)b[g]) / (float)s[g]), 0L, 255L);
    }
    add(name + ".q", "u8", c.data(), c.size(), {R, C});
    add(name + ".s", "f16", s.data(), s.size() * 2, {R, C / 64});
    add(name + ".b", "f16", b.data(), b.size() * 2, {R, C / 64});
  }
  bool write(const std::string& path) {
    const size_t hdr = (head.size() + 64 + 16383) & ~size_t(16383);
    std::string h = "DMENGRES1 " + std::to_string(hdr) + "\n" + head + "end\n";
    h.resize(hdr, '\n');
    FILE* f = fopen(path.c_str(), "wb");
    const bool ok = f && fwrite(h.data(), 1, hdr, f) == hdr && fwrite(data.data(), 1, data.size(), f) == data.size();
    if (f) fclose(f);
    return ok;
  }
};

static void mxfp4(const float* v, int R, int C, uint8_t* c, uint8_t* s, int step) {  // row r of codes and scales at r * step
  static const float mag[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int r = 0; r < R; r++)
    for (int g = 0; g < C / 32; g++) {
      const float* x = v + (size_t)r * C + g * 32;
      float mx = 1e-20f;
      for (int i = 0; i < 32; i++) mx = std::max(mx, std::fabs(x[i]));
      const int e = (int)std::ceil(std::log2(mx / 6.f));
      s[(size_t)r * step * (C / 32) + g] = (uint8_t)(e + 127);
      for (int i = 0; i < 32; i++) {
        const float a = std::ldexp(std::fabs(x[i]), -e);
        int b = 0;
        for (int j = 1; j < 8; j++) if (std::fabs(a - mag[j]) < std::fabs(a - mag[b])) b = j;
        c[(size_t)r * step * (C / 2) + (g * 32 + i) / 2] |= (uint8_t)((b | (x[i] < 0 ? 8 : 0)) << (i & 1 ? 4 : 0));
      }
    }
}

static bool write_file(const std::string& path, const void* p, size_t n) {
  FILE* f = fopen(path.c_str(), "wb");
  const bool ok = f && fwrite(p, 1, n, f) == n;
  if (f) fclose(f);
  return ok;
}

static bool make(const std::string& dir, bool q8, std::vector<std::string>& files) {
  Writer w;
  auto cfg = [&](const std::string& k, const std::string& v) { w.head += "cfg " + k + " " + v + "\n"; };
  const std::map<std::string, int> ints = {
      {"hidden", H}, {"layers", NL}, {"vocab", V}, {"experts", NE}, {"topk", K}, {"inter", I}, {"head_dim", D}, {"n_heads", NH}, {"q_lora_rank", QR}, {"o_groups", OG},
      {"o_lora_rank", OR}, {"rope_head_dim", RD}, {"window_size", 8}, {"index_n_heads", IH}, {"index_head_dim", ID}, {"index_topk", 3}, {"candidate_source_layer", 1},
      {"candidate_topk_blocks", 2}, {"candidate_block_size", 2}, {"engram_max_ngram_size", NG}, {"engram_n_heads", ENH}, {"engram_head_dim", ED}, {"engram_pad_id", 0},
      {"hc_mult", 4}, {"hc_sinkhorn_iters", 20}, {"eos", 1}, {"original_seq_len", 4096}, {"emb_off", 0}, {"record_bytes", 16384}};
  for (auto& k : ints) cfg(k.first, std::to_string(k.second));
  const std::map<std::string, std::string> strs = {
      {"model", "deepseek_v41"}, {"norm_eps", "1e-6"}, {"hc_eps", "1e-6"}, {"route_scale", "1.5"}, {"swiglu_limit", "10"}, {"compress_ratios", "1,2,2,0"}, {"kv_source_layers", "0,1"},
      {"index_source_layers", "0,1,2"}, {"engram_layers", "1,3"}, {"rope_theta", "10000"}, {"compress_rope_theta", "160000"}, {"rope_factor", "16"}, {"beta_fast", "32"},
      {"beta_slow", "1"}, {"emb_file", "emb.bin"}, {"layer_file", "layer_%02d.bin"}};
  for (auto& k : strs) cfg(k.first, k.second);
  bool ok = true;
  auto file = [&](const std::string& name, const void* p, size_t n) { ok = write_file(dir + "/" + name, p, n) && ok, files.push_back(dir + "/" + name); };
  {
    const auto e = w.rnd((size_t)V * H, 1);
    std::vector<uint16_t> b(e.size());
    for (size_t i = 0; i < e.size(); i++) b[i] = (uint16_t)(*(const uint32_t*)&e[i] >> 16);
    file("emb.bin", b.data(), b.size() * 2);
  }
  auto is = [](std::initializer_list<int> s, int l) { return std::count(s.begin(), s.end(), l) > 0; };
  auto sd = [](int n) { return 1 / std::sqrt((double)n); };
  w.mat("head.weight", V, H, .25, q8), w.f32("norm.weight", w.rnd(H, .1, 1));
  std::vector<int64_t> tm(V);
  for (int i = 0; i < V; i++) tm[i] = (i * 7 + 3) % 401;
  w.i64("engram.token_map", tm);
  for (int l = 0; l < NL; l++) {
    const std::string p = "layers." + std::to_string(l) + ".", a = p + "attn.", f = p + "ffn.";
    for (const char* j : {"attn", "ffn"}) {
      const std::string h = p + "hc_" + j;
      const auto fn = w.rnd((size_t)24 * 4 * H, .02);
      w.add(h + "_fn", "f32", fn.data(), fn.size() * 4, {24, 4 * H});
      w.f32(h + "_base", w.rnd(24, .5)), w.f32(h + "_scale", w.rnd(3, .2, 1)), w.f32(p + j + "_norm.weight", w.rnd(H, .1, 1));
    }
    w.mat(a + "wq_a.weight", QR, H, sd(H), q8), w.mat(a + "wq_b.weight", NH * D, QR, sd(QR), q8), w.mat(a + "wkv.weight", D, H, sd(H), q8);
    w.mat(a + "wo_a.weight", OG * OR, NH * D / OG, sd(NH * D / OG), q8), w.mat(a + "wo_b.weight", H, OG * OR, .5 * sd(OG * OR), q8);
    w.f32(a + "q_norm.weight", w.rnd(QR, .1, 1)), w.f32(a + "kv_norm.weight", w.rnd(D, .1, 1)), w.f32(a + "attn_sink", w.rnd(NH, 1));
    if (is({0, 1}, l)) {
      w.mat(a + "compressor.wkv.weight", D, H, sd(H), q8), w.f32(a + "compressor.norm.weight", w.rnd(D, .1, 1));
      if (l) w.mat(a + "compressor.wgate.weight", D, H, 2 * sd(H), q8);
      w.mat(a + "indexer.wk.weight", ID, D, sd(D), q8), w.f32(a + "indexer.k_norm.weight", w.rnd(ID, .1, 1));
    }
    if (is({0, 1, 2}, l)) w.mat(a + "indexer.wq_b.weight", IH * ID, QR, sd(QR), q8), w.mat(a + "indexer.weights_proj.weight", IH, H, sd(H), q8);
    w.mat(f + "gate.weight", NE, H, sd(H), q8), w.f32(f + "gate.bias", w.rnd(NE, .1));
    w.mat(f + "shared_experts.w1.weight", I, H, sd(H), q8), w.mat(f + "shared_experts.w3.weight", I, H, sd(H), q8), w.mat(f + "shared_experts.w2.weight", H, I, .5 * sd(I), q8);
    if (is({1, 3}, l)) {
      const std::string e = p + "engram.";
      const std::vector<int64_t> pr = l == 1 ? std::vector<int64_t>{61, 67, 71, 73} : std::vector<int64_t>{79, 83, 89, 97};
      std::vector<int64_t> of, mu;
      int64_t rows = 0;
      for (int64_t x : pr) of.push_back(rows), rows += x;
      for (int i = 0; i < NG; i++) mu.push_back((int64_t)((((uint64_t)w.rng() << 30) ^ w.rng()) | 1));
      w.mat(e + "wkv.weight", 5 * H, (NG - 1) * ENH * ED, sd((NG - 1) * ENH * ED), q8), w.f32(e + "q_weight", w.rnd(4 * H, .1, 1)), w.f32(e + "k_weight", w.rnd(4 * H, .1, 1));
      w.i64(e + "multipliers", mu), w.i64(e + "primes", pr), w.i64(e + "offsets", of);
      cfg(e + "rows", std::to_string(rows)), cfg(e + "weight_scale", "0.25"), cfg(e + "file", "engram" + std::to_string(l) + ".bin");
      std::vector<uint8_t> t((size_t)rows * ED), s((size_t)rows * ED / 32);
      for (auto& x : t) x = (uint8_t)((w.rng() & 0x80) | (0x28 + w.rng() % 0x18));
      for (auto& x : s) x = (uint8_t)(124 + w.rng() % 4);
      file("engram" + std::to_string(l) + ".bin", t.data(), t.size());
      if (l == 3) cfg(e + "scales_file", "scales3.bin"), file("scales3.bin", s.data(), s.size());
    }
    const size_t n = (size_t)H * I, rec = 16384;
    std::vector<uint8_t> R(rec * NE, 0);
    for (int e = 0; e < NE; e++) {
      const double big = e % 5 ? 1 : 12;  // (some reach the clamps)
      uint8_t* r = R.data() + e * rec;
      mxfp4(w.rnd(n, big * sd(H)).data(), I, H, r, r + n, 2);
      mxfp4(w.rnd(n, big * sd(H)).data(), I, H, r + H / 2, r + n + H / 32, 2);
      mxfp4(w.rnd(n, .5 * sd(I) / big).data(), H, I, r + n + n / 16, r + n + n / 16 + n / 2, 1);
    }
    char nm[32];
    snprintf(nm, sizeof nm, "layer_%02d.bin", l);
    file(nm, R.data(), R.size());
  }
  files.push_back(dir + "/resident.bin");
  return w.write(files.back()) && ok;
}

struct Engine {
  std::unique_ptr<Model> M;  // (the members' order: the state goes first, the model last)
  Core C;
  std::unique_ptr<State> S;
  std::string err;
  deepseek_v41::Flash& F() { return static_cast<deepseek_v41::Flash&>(*M); }
  bool open(const std::string& dir, bool ref, int gpu, int slots) {
    M = make_model("deepseek_v41", err);
    LoadOpts lo;
    lo.dir = dir, lo.resident = dir + "/resident.bin", lo.res_mem = Mem::PLAIN;
    if (!M || !M->load(lo, err)) return false;
    CoreOpts co;
    co.threads = 4, co.readers = 2, co.ref = ref, co.mem = Mem::PLAIN, co.cache_gb = slots * 16384 / 1e9;
    if (!C.init(M->info(), co, dir, err) || !M->bind(C, err) || !M->set_option("gpu_decode", gpu ? "1" : "0", err)) return false;
    M->set_dflash_taps({0, 2, -1});
    S = M->new_state(256, err);
    return S != nullptr;
  }
};
}  // namespace tinyds

static int ds_model_check() {
  using namespace tinyds;
  const int T = 72, NT = 3;
  int fail = 0;
  std::mt19937 rng(5);
  auto rel = [](const std::vector<float>& a, const std::vector<float>& b, size_t w) {  // the worst position's error over its rms
    double r = a.size() == b.size() && !a.empty() ? 0 : INFINITY;
    for (size_t i = 0; r < INFINITY && i < a.size(); i += w) {
      double e = 0, s = 0;
      for (size_t j = i; j < i + w; j++) e += ((double)a[j] - b[j]) * ((double)a[j] - b[j]), s += (double)a[j] * a[j];
      r = worst(r, std::sqrt(e / s));
    }
    return r;
  };
  for (bool q8 : {false, true}) {
    const char* td = getenv("TMPDIR");
    std::string dir = std::string(td && *td ? td : "/tmp") + "/gpu_half_check_XXXXXX";
    if (!mkdtemp(&dir[0])) return printf("{\"ds_model\":\"no folder\",\"ok\":false}\n"), 1;
    std::vector<std::string> files;
    const bool made = make(dir, q8, files);
    struct Out {
      std::vector<float> lg, tap;
      long cbs = 0, passes = 0, most = 0;  // command buffers
      bool ok = false;
    };
    std::vector<int32_t> seq[2];  // the tokens (without, with the compensator)
    // comp: fast mode with a compensator (nothing left out: every miss read)
    auto open = [&](Engine& e, bool ref, int gpu, int slots, bool comp) {
      if (!made || !e.open(dir, ref, gpu, slots)) return fprintf(stderr, "ds_model: %s\n", e.err.c_str()), false;
      if (!comp) return true;
      auto& c = e.C.comp;
      std::mt19937 r(3);
      std::normal_distribution<float> nd(0.f, .06f);
      c.nl = NL, c.d = H, c.inter = 32, c.w.resize((size_t)NL * 3 * 32 * H), c.loaded = true;
      for (size_t i = 0; i < c.w.size(); i++) c.w.data()[i] = (_Float16)nd(r);
      e.C.ns.on = true, e.C.ns.read_w = 0, e.C.ns.read_mass = 0;
      return true;
    };
    // random tokens at which no layer of the reference is about to pick another expert, group, candidate block or token: half precision moves
    // the scores by a few 1e-3, and another pick at a near tie is a different output, not an error
    struct Margin : Hook {
      deepseek_v41::Flash* f = nullptr;
      const deepseek_v41::Sequence* s = nullptr;
      double least = INFINITY;  // of the gaps between the last score picked and the next, over what that gap should be
      // scale: the scores' size but for the queries' weights, which may be near 0 (their error is not); side: the least of the products
      // clamped at 0 behind the scores, as a cosine (equal scores are those clamped to 0 for every query)
      void gap(std::vector<float> v, int k, double scale, double side) {
        std::sort(v.rbegin(), v.rend());
        if ((int)v.size() <= k) return;
        const bool tie = v[k - 1] == v[k];
        least = std::min(least, tie ? side / 5e-3 : (v[k - 1] - v[k]) / (1e-2 * scale));
        for (float x : v)
          if (tie && x != v[k]) least = std::min(least, std::fabs(x - v[k]) / (1e-2 * scale));  // (none about to join it)
      }
      void before_moe(Core&, int l, const float* x) override {
        const Weight& w = f->layers[l].router;  // (bf16: fewer than 32 rows)
        std::vector<double> z_(NE);
        for (int r = 0; r < NE; r++) {
          double z = 0;
          for (int j = 0; j < H; j++) {
            const uint32_t u = (uint32_t)((const uint16_t*)w.w)[(size_t)r * H + j] << 16;
            float v;
            std::memcpy(&v, &u, 4);
            z += (double)v * x[j];
          }
          z_[r] = std::sqrt(std::log1p(std::exp(z))) + f->layers[l].bias[r];
        }
        std::sort(z_.rbegin(), z_.rend());
        least = std::min(least, (z_[K - 1] - z_[K]) / 4e-3);
        const auto& L = f->layers[l];
        if (!L.ratio || L.index_source != l) return;
        const int n = (s->pos + 1) / L.ratio, bs = f->block_size, nb = (n + bs - 1) / bs;  // (the state holds this layer's scores still)
        double side = INFINITY, scale = 0;
        for (int t = 0; t < n; t++) {
          double sum = 0;
          for (int a = 0; a < IH; a++) {
            const float *q = f->iqv.data() + a * ID, *k = (const float*)s->cache.data + (size_t)((t + 1) * L.ratio - 1) * f->stride + f->layers[L.source].o_ik;
            double d = 0, qq = 0, kk = 0;
            for (int j = 0; j < ID; j++) d += (double)q[j] * k[j], qq += (double)q[j] * q[j], kk += (double)k[j] * k[j];
            side = std::min(side, std::fabs(d) / std::sqrt(qq * kk)), sum += std::fabs(d);
          }
          scale = std::max(scale, sum / std::sqrt((double)ID * IH));
        }
        if (l == f->candidate && nb > 1) gap({s->bscore.get(), s->bscore.get() + nb - 1}, f->blocks - 1, scale, side);  // (the last block is always one)
        std::vector<float> v;
        for (int t = 0; t < n; t++)
          if (l <= f->candidate || s->cand[t / bs]) v.push_back(s->iscore[t]);
        gap(v, f->topk, scale, side);
      }
    };
    for (int comp = 0; comp < 2; comp++) {
      Engine e;
      Margin h;
      if (!open(e, true, 0, NL * NE, comp)) break;
      h.f = &e.F(), h.s = static_cast<deepseek_v41::Sequence*>(e.S.get()), e.C.hook = &h;
      std::vector<uint8_t> before(e.M->fixed_bytes(*e.S));
      for (int p = 0, tries = 0; p < T && tries < 100 * T; tries++) {
        const int32_t t = (int32_t)(rng() % V);
        e.M->save_fixed(*e.S, before.data());
        h.least = INFINITY;
        e.M->step(*e.S, t, Want::LAST);
        std::vector<float> lg = e.M->logits();  // (nor another first token)
        double ss = 0;
        for (float x : lg) ss += (double)x * x;
        std::partial_sort(lg.begin(), lg.begin() + 2, lg.end(), std::greater<float>());
        h.least = std::min(h.least, (lg[0] - lg[1]) / (2e-2 * std::sqrt(ss / V)));
        if (h.least > 1) seq[comp].push_back(t), p++;
        else e.M->load_fixed(*e.S, before.data(), p);
      }
      e.C.hook = nullptr;
    }
    auto run = [&](bool ref, int gpu, int slots, bool verify, bool comp, bool head) {
      Out o;
      Engine e;
      const std::vector<int32_t>& ids = seq[comp];
      if ((int)ids.size() != T || !open(e, ref, gpu, slots, comp)) return o;
      if (head && !(e.M->set_option("fast_head", "1", e.err))) return fprintf(stderr, "ds_model: %s\n", e.err.c_str()), o;
      GpuHalf* g = nullptr;
      auto took = [&](auto&& f) {  // the command buffers of a pass; on the GPU it is never the CPU path's
        const long a = g ? g->dec_cbs : 0;
        f();
        g = e.F().gpu.half();
        const long n = g ? g->dec_cbs - a : 0;
        o.cbs += n, o.passes++, o.most = std::max(o.most, n);
        return !gpu || (e.F().gc_.ok && n >= 1 && n <= 2 * NL + 1);
      };
      const Want want = head ? Want::GREEDY : Want::LAST;
      auto keep = [&](int i) {
        const float *l = i < 0 ? e.M->logits().data() : e.M->logits_at(i), *t = e.M->dflash_tap(i);
        if (!head) o.lg.insert(o.lg.end(), l, l + V);
        o.tap.insert(o.tap.end(), t, t + (size_t)NT * H);
      };
      o.ok = true;
      for (int p = 0, w = 2; p < T;) {
        const int n = std::min(w, T - p);
        if (!verify) {
          o.ok = took([&] { e.M->step(*e.S, ids[p], want); }) && o.ok;
          if (head) o.lg.push_back((float)e.M->greedy());
          keep(-1), p++;
          continue;
        }
        std::vector<int32_t> d(ids.begin() + p, ids.begin() + p + n);
        const int bad = w % 3 == 0 && n > 2 ? 2 : 0;  // the last drafts wrong: rolled back
        for (int j = 0; j < bad; j++) d[n - 1 - j] = (d[n - 1 - j] + 11) % V;
        o.ok = took([&] { o.ok = e.M->verify(*e.S, d.data(), n, want) && o.ok; }) && o.ok;
        for (int i = 0; i < n - bad; i++) {
          if (head) o.lg.push_back((float)e.F().ver.best[i]);
          keep(i);
        }
        e.M->commit(*e.S, n - bad);
        p += n - bad, w = w == 8 ? 1 : w + 1;
      }
      o.ok = o.ok && e.S->pos == T && e.C.tok_clock == T;
      return o;
    };
    auto line = [&](const char* what, const Out& r, const Out& o, double tol, bool ids_only = false) {
      const double el = ids_only ? (r.lg == o.lg ? 0 : INFINITY) : rel(r.lg, o.lg, V), et = rel(r.tap, o.tap, H);
      const bool ok = r.ok && o.ok && el < tol && et < tol;
      fail += !ok;
      printf("{\"ds_model\":\"%s\",\"resident\":%d,\"ran\":%s,\"err_logits\":%.2e,\"err_taps\":%.2e,\"cbs_per_pass\":%.2f,\"cbs_most\":%ld,\"ok\":%s}\n", what, q8 ? 8 : 16,
             o.ok ? "true" : "false", el, et, (double)o.cbs / std::max(1L, o.passes), o.most, ok ? "true" : "false");
    };
    const int all = NL * NE;
    const double tol = 1e-2;
    const Out r = run(true, 0, all, false, false, false), rc = run(true, 0, all, false, true, false);
    line("cpu step", r, run(false, 0, all, false, false, false), tol);
    line("gpu step", r, run(false, 1, all, false, false, false), tol);
    line("gpu verify", r, run(false, 1, all, true, false, false), tol);
    line("gpu step, few slots", r, run(false, 1, 24, false, false, false), tol);
    line("gpu verify, few slots", r, run(false, 1, 24, true, false, false), tol);
    line("gpu step, compensator", rc, run(false, 1, all, false, true, false), tol);
    line("gpu verify, compensator, few slots", rc, run(false, 1, 24, true, true, false), tol);
    const Out plain = [&] { std::swap(seq[0], seq[1]); Out x = run(true, 0, all, false, false, false); std::swap(seq[0], seq[1]); return x; }();  // rc's tokens without it
    if (rel(plain.lg, rc.lg, V) < 5 * tol) fail++, printf("{\"ds_model\":\"the compensator adds too little to be seen\",\"ok\":false}\n");
    if (q8) {  // the screened head's argmax
      Out b = r;
      b.lg.clear();
      for (int i = 0; i < T; i++) b.lg.push_back((float)(std::max_element(r.lg.begin() + (size_t)i * V, r.lg.begin() + (size_t)(i + 1) * V) - (r.lg.begin() + (size_t)i * V)));
      line("gpu step, screened head", b, run(false, 1, all, false, false, true), tol, true);
      line("gpu verify, screened head", b, run(false, 1, all, true, false, true), tol, true);
    }
    for (int split = 0; split <= (q8 ? 1 : 0); split++) {  // Model::head_argmax_n with gpu_decode=0: on the GPU, as head_argmax
      Engine e;
      const int n = 7;
      bool ok = (int)seq[0].size() == T && open(e, false, 0, all, false) && (!split || e.M->set_option("fast_head", "1", e.err));
      std::vector<float> hn;
      int32_t id[n];
      float cf[n];
      double err = 0;
      for (int i = 0; ok && i < n; i++) {
        e.M->step(*e.S, seq[0][i], Want::LAST);
        hn.insert(hn.end(), e.M->final_hidden(-1), e.M->final_hidden(-1) + H);
      }
      ok = ok && e.M->head_argmax_n(hn.data(), n, id, cf) == n;
      ok = ok && !e.F().gpu.half() && e.F().gpu.hh && e.F().gpu.hh->dec_cbs == 1 && e.F().gpu.hh->wrapped_bytes() < ((size_t)1 << 20);
      for (int i = 0; ok && i < n; i++) {
        float c = 0;
        ok = e.M->head_argmax(hn.data() + (size_t)i * H, &c) == id[i];
        err = worst(err, std::fabs(c - cf[i]));
      }
      ok = ok && err < 2e-3;
      fail += !ok;
      printf("{\"ds_model\":\"head_argmax_n%s\",\"resident\":%d,\"conf_err\":%.2e,\"ok\":%s}\n", split ? ", screened head" : "", q8 ? 8 : 16, err, ok ? "true" : "false");
    }
    for (auto& f : files) unlink(f.c_str());
    rmdir(dir.c_str());
  }
  return fail;
}

// GpuHalf::head_argmax_n: the ids and confidences of n positions against the CPU's scan of every logit (Flash::head_argmax,
// Inkling::head_argmax), on a head that nothing wrapped before; each layout a model's head can have, VO < the head's rows, a tie
// (the first row wins), logits far beyond the softcap. big: a real vocabulary, the CPU's kernels as the reference, both timed
static int head_argmax_check() {
  int fail = 0;
  std::mt19937 rng(77);
  std::normal_distribution<float> nd(0.f, 1.f);
  Pool pool(8);
  struct Case {
    const char* nm;
    Weight::Kind kind;
    int R, VO, K;
    bool big;
  } cases[] = {{"AFF8", Weight::AFF8, 4096, 4001, 512, false},   {"AFF8S", Weight::AFF8S, 4070, 4070, 512, false}, {"AFF4", Weight::AFF4, 4096, 4001, 512, false},
               {"BF16", Weight::BF16, 4096, 4001, 512, false},   {"F32", Weight::F32, 2048, 2047, 512, false},     {"MXFP8", Weight::MXFP8, 4096, 4001, 512, false},
               {"AFF8", Weight::AFF8, 262144, 262007, 1024, true}, {"AFF8S", Weight::AFF8S, 262144, 262007, 1024, true},
               {"AFF8", Weight::AFF8, 262144, 32768, 1024, true},  {"AFF8S", Weight::AFF8S, 262144, 32768, 1024, true}};
  for (const Case& c : cases) {
    const size_t nb = (size_t)c.R * c.K * 4 + ((size_t)1 << 20);
    uint8_t* reg = region(nb);
    if (!reg) return printf("{\"head_argmax\":\"no memory\",\"ok\":false}\n"), 1;
    uint8_t* p = reg + 256;  // (not at a page's start)
    Weight w;
    const bool split = c.kind == Weight::AFF8S, dense = c.kind == Weight::BF16 || c.kind == Weight::F32;
    if (dense) {
      w.kind = c.kind, w.rows = c.R, w.cols = c.K, w.w = p;
      for (size_t i = 0; i < (size_t)c.R * c.K; i++) {
        const float v = 0.02f * nd(rng);
        if (c.kind == Weight::F32) ((float*)p)[i] = v;
        else ((uint16_t*)p)[i] = (uint16_t)(*(const uint32_t*)&v >> 16);
      }
    } else {
      const int R1 = c.big ? 4096 : c.R;  // (big: these rows again and again, each group's codes then moved by its own amount)
      make_kind(p, split ? Weight::AFF8 : c.kind, R1, c.K, rng, w);
      if (c.big) {
        const size_t cb = (size_t)c.R * c.K, sb = (size_t)c.R * (c.K / 64) * 2, c1 = (size_t)R1 * c.K, s1 = (size_t)R1 * (c.K / 64) * 2;
        const std::vector<uint8_t> t(p, p + c1 + 2 * s1);
        parallel_for(pool, c.R / R1, [&](int j) {
          for (size_t i = 0; i < c1; i++) p[j * c1 + i] = (uint8_t)(t[i] ^ ((i / 64 + j) * 0x9E3779B97F4A7C15ull >> 56));
          std::memcpy(p + cb + j * s1, t.data() + c1, s1), std::memcpy(p + cb + sb + j * s1, t.data() + c1 + s1, s1);
        });
        w.rows = c.R, w.s = p + cb, w.b = p + cb + sb;
      }
    }
    auto val = [&](int r, int k) -> double {
      if (c.kind == Weight::F32) return ((const float*)w.w)[(size_t)r * c.K + k];
      if (c.kind != Weight::BF16) return wv(w, r, k);
      const uint32_t u = (uint32_t)((const uint16_t*)w.w)[(size_t)r * c.K + k] << 16;
      return *(const float*)&u;
    };
    // the last position's best row again further down: a tie
    const int N = 8, tie0 = 1201, tie1 = c.VO - 3;
    auto twin = [&](const void* b, size_t row) { std::memcpy((uint8_t*)b + tie1 * row, (const uint8_t*)b + tie0 * row, row); };
    if (dense) twin(w.w, (size_t)c.K * (c.kind == Weight::F32 ? 4 : 2));
    else if (c.kind == Weight::MXFP8) twin(w.c, c.K), twin(w.s, c.K / 32);
    else twin(w.c, c.kind == Weight::AFF4 ? c.K / 2 : c.K), twin(w.s, c.K / 64 * 2), twin(w.b, c.K / 64 * 2);
    // hidden states along a row of the head (its logit t), and noise: confidences from near 1 / VO to near 1, logits to 90
    std::vector<float> x((size_t)N * c.K);
    for (int i = 0; i < N; i++) {
      const int r = i == N - 1 ? tie0 : (int)(rng() % c.VO);
      const float t[N] = {4, 7, 9, 11, 14, 28, 90, 10};
      double ss = 0;
      for (int k = 0; k < c.K; k++) ss += val(r, k) * val(r, k);
      for (int k = 0; k < c.K; k++) x[(size_t)i * c.K + k] = (float)(val(r, k) * t[i] / ss + 1.0 / std::sqrt(ss) * nd(rng));
    }
    std::vector<std::vector<float>> lg(N, std::vector<float>(c.R));
    double cpu_ms = 0;
    std::string err;
    if (split && !aff8s_split(w, pool, err)) return printf("{\"head_argmax\":\"%s\",\"ok\":false}\n", err.c_str()), 1;
    if (c.big) {
      std::vector<XBuf> xb(N);
      std::vector<const XQ*> xq(N);
      std::vector<const float*> xf(N);
      std::vector<float*> lo(N);
      for (int i = 0; i < N; i++) xb[i].init(c.K, Prec::I16), xb[i].prep(x.data() + (size_t)i * c.K, c.K), xq[i] = &xb[i].q, xf[i] = x.data() + (size_t)i * c.K, lo[i] = lg[i].data();
      JobN j = {&w, N, xq.data(), xf.data(), lo.data(), nullptr};
      const auto t0 = hc::now();
      run_rows_n(pool, &j, 1, 64, false);
      cpu_ms = std::chrono::duration<double, std::milli>(hc::now() - t0).count();
    } else {
      std::vector<uint8_t> buf;
      const Weight keep = w;
      if (split) w = aff8s_view(w, 0, c.R, buf);
      for (int i = 0; i < N; i++)
        for (int r = 0; r < c.VO; r++) {
          double s = 0;
          for (int k = 0; k < c.K; k++) s += val(r, k) * x[(size_t)i * c.K + k];
          lg[i][r] = (float)s;
        }
      w = keep;
    }
    auto gp = std::make_unique<GpuHalf>();
    GpuHalf& g = *gp;
    if (!g.init()) return printf("{\"head_argmax\":\"no gpu\",\"ok\":false}\n"), 1;
    for (float cap : {0.f, 30.f}) {
      int want[N];
      double conf[N], worst_conf = 0, lo_conf = 1, hi_conf = 0;
      const auto t0 = hc::now();
      for (int i = 0; i < N; i++) {
        int id = 0;
        for (int r = 1; r < c.VO; r++)
          if (lg[i][r] > lg[i][id]) id = r;
        auto sc = [&](float v) { return cap > 0 ? softcap(v, cap) : v; };
        double z = 0;
        for (int r = 0; r < c.VO; r++) z += std::exp((double)(sc(lg[i][r]) - sc(lg[i][id])));
        want[i] = id, conf[i] = 1 / z;
        lo_conf = std::min(lo_conf, conf[i]), hi_conf = std::max(hi_conf, conf[i]);
      }
      const double scan_ms = std::chrono::duration<double, std::milli>(hc::now() - t0).count();
      bool ran = true, ids = want[N - 1] == tie0, quiet = true;
      double ms = 1e30;
      for (int n = 1; n <= N; n++) {
        int32_t id[N + 1], id2[N];
        float cf[N + 1];
        for (int i = 0; i <= N; i++) id[i] = -7, cf[i] = -7.f;
        const float* h = x.data() + (size_t)(N - n) * c.K;  // (the tie is in every pass)
        ran = g.head_argmax_n(w, c.VO, cap, h, n, id, cf) && ran;
        if (n == N - 1) {
          for (int rep = 0; rep < 5; rep++) {
            const auto t2 = hc::now();
            ran = g.head_argmax_n(w, c.VO, cap, h, n, id, cf) && ran;
            ms = std::min(ms, std::chrono::duration<double, std::milli>(hc::now() - t2).count());
          }
        }
        ran = g.head_argmax_n(w, c.VO, cap, h, n, id2, nullptr) && ran;
        for (int i = 0; i < n; i++) {
          ids = ids && id[i] == want[N - n + i] && id2[i] == id[i];
          worst_conf = worst(worst_conf, std::fabs(cf[i] - conf[N - n + i]));
        }
        quiet = quiet && id[n] == -7 && cf[n] == -7.f;  // (nothing past the n-th)
      }
      int32_t none[9] = {-7};
      std::vector<float> x9((size_t)9 * c.K, 0.f);
      const bool refused = !g.head_argmax_n(w, c.VO, cap, x9.data(), 9, none, nullptr) && !g.head_argmax_n(w, c.R + 1, cap, x.data(), 1, none, nullptr) && none[0] == -7;
      const bool ok = ran && ids && quiet && refused && worst_conf < 2e-3;
      fail += !ok;
      printf("{\"head_argmax\":\"%s\",\"rows\":%d,\"K\":%d,\"softcap\":%.0f,\"ran\":%s,\"ids_equal\":%s,\"conf_err\":%.2e,\"conf\":[%.1e,%.3f],\"refused\":%s,\"ms_n7\":%.3f", c.nm, c.VO,
             c.K, cap, ran ? "true" : "false", ids ? "true" : "false", worst_conf, lo_conf, hi_conf, refused && quiet ? "true" : "false", ms);
      if (c.big) printf(",\"cpu_ms_n8\":[%.3f,%.3f]", cpu_ms, scan_ms);  // (the products, the serial scans)
      printf(",\"ok\":%s}\n", ok ? "true" : "false");
    }
    gp.reset();  // (its buffers before their memory)
    munmap(reg, nb);
  }
  return fail;
}

// ---- the DFlash drafter: dflash_push_ctx into the context ring and dflash_forward over it, a tiny random net in fp64 beside them
static int dflash_kernels_check() {
  constexpr int L = 2, NT = 3, H = 256, NH = 4, HD = H / NH, I = 512, CAP = 16, U = 320;
  int fail = 0;
  for (Weight::Kind kind : {Weight::AFF8, Weight::F16}) {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t nb = (size_t)16 << 20;
    uint8_t* reg = region(nb);
    auto gp = std::make_unique<GpuHalf>();
    GpuHalf& g = *gp;
    if (!reg || !g.init() || !g.wrap(reg, nb)) return printf("{\"dflash\":\"no gpu\",\"ok\":false}\n"), 1;
    size_t off = 0;
    using Vec = std::vector<double>;
    struct M {
      Weight w;
      Vec v;  // its values
      Vec mul(const Vec& x) const {
        Vec y(w.rows, 0.0);
        for (int r = 0; r < w.rows; r++)
          for (int k = 0; k < w.cols; k++) y[r] += v[(size_t)r * w.cols + k] * x[k];
        return y;
      }
    };
    auto mat = [&](int R, int K) {
      M m;
      if (kind == Weight::F16) {
        m.w.kind = kind, m.w.rows = R, m.w.cols = K, m.w.w = reg + off;
        for (size_t i = 0; i < (size_t)R * K; i++) ((_Float16*)(reg + off))[i] = (_Float16)(nd(rng) / std::sqrt((float)K));
        off += ((size_t)R * K * 2 + 255) & ~size_t(255);
      } else {
        off += make_kind(reg + off, kind, R, K, rng, m.w);
        for (int i = 0; i < R * (K / 64); i++) ((_Float16*)m.w.s)[i] *= 4, ((_Float16*)m.w.b)[i] *= 4;  // (so the layers weigh in the sum)
      }
      for (int r = 0; r < R; r++)
        for (int k = 0; k < K; k++) m.v.push_back(kind == Weight::F16 ? (double)((const _Float16*)m.w.w)[(size_t)r * K + k] : wv(m.w, r, k));
      return m;
    };
    auto vec = [&](int n) {
      std::vector<float> v(n);
      for (float& x : v) x = 1.f + 0.3f * nd(rng);
      return v;
    };
    auto norm = [&](const Vec& x, const std::vector<float>& w) {
      double ss = 0;
      for (double a : x) ss += a * a;
      Vec y(x);
      for (size_t i = 0; i < y.size(); i++) y[i] *= w[i] / std::sqrt(ss / (double)x.size() + 1e-6);
      return y;
    };
    struct Lay {
      std::vector<float> n1, n2;
      M q, k, v, o, g, u, d;
    } lay[L];
    const M tp = mat(H, NT * H);
    std::vector<GpuHalf::DFlashLayerW> gl;
    for (Lay& y : lay) {
      y.n1 = vec(H), y.n2 = vec(H);
      y.q = mat(H, H), y.k = mat(H, H), y.v = mat(H, H), y.o = mat(H, H), y.g = mat(I, H), y.u = mat(I, H), y.d = mat(H, I);
      gl.push_back({y.n1.data(), y.n2.data(), &y.q.w, &y.k.w, &y.v.w, &y.o.w, &y.g.w, &y.u.w, &y.d.w});
    }
    const M un = mat(U, H);
    const std::vector<float> nf = vec(H);
    auto rel = [](const Vec& a, const float* b) {
      double d = 0, s = 0;
      for (size_t i = 0; i < a.size(); i++) d += (a[i] - b[i]) * (a[i] - b[i]), s += a[i] * a[i];
      return std::sqrt(d / s);
    };

    // 40 positions, one of them far past fp16's range and one tiny; pushed 1 .. 8 at once, the ring wrapping
    constexpr int P = 40;
    std::vector<std::vector<float>> tap(P);
    std::vector<const float*> tpp;
    std::vector<std::array<std::array<Vec, 2>, L>> kv(P);
    for (int p = 0; p < P; p++) {
      for (int i = 0; i < NT * H; i++) tap[p].push_back(nd(rng) * (p == P - 4 ? 3e5f : p == P - 6 ? 3e-3f : 8.f));
      tpp.push_back(tap[p].data());
      const Vec c = tp.mul(Vec(tap[p].begin(), tap[p].end()));
      for (int l = 0; l < L; l++) {
        const Vec n = norm(c, lay[l].n1);
        kv[p][l] = {lay[l].k.mul(n), lay[l].v.mul(n)};
      }
    }
    const size_t row = (size_t)H * 4;
    bool ran = g.dflash_ctx_row(0, false, 0) == nullptr && !g.dflash_push_ctx(0, 1, tpp.data(), tp.w, gl.data());  // (no ring yet)
    ran = ran && g.dflash_ctx_init(L, NT, H, CAP);
    auto put = [&](int p, int n) { return g.dflash_push_ctx(p % CAP, n, tpp.data() + p, tp.w, gl.data()); };
    double err = 0;
    bool others = true;
    std::vector<float> before((size_t)L * 2 * CAP * H);
    auto ring = [&] { return ran ? g.dflash_ctx_row(0, false, 0) : before.data(); };
    for (int p = 0, n = 1; p < P; n = n % 8 + 1) {
      const int m = std::min({n, P - p, CAP - p % CAP});
      std::memcpy(before.data(), ring(), before.size() * 4);
      ran = ran && put(p, m);
      for (int l = 0; l < L; l++)
        for (int v = 0; v < 2; v++)
          for (int s = 0; s < CAP; s++) {
            const float* r = g.dflash_ctx_row(l, v != 0, s);
            const int at = s - p % CAP;
            if (!ran) continue;
            if (at >= 0 && at < m) err = worst(err, rel(kv[p + at][l][v], r));
            else others = others && !std::memcmp(r, before.data() + (r - ring()), row);  // (the other slots as they were)
          }
      p += m;
    }
    std::memcpy(before.data(), ring(), before.size() * 4);
    for (int p = P - CAP; p < P; p++) ran = ran && put(p, 1);
    const bool same = ran && !std::memcmp(before.data(), ring(), before.size() * 4);  // one at a time: the same bits
    const bool refused = !g.dflash_push_ctx(0, 9, tpp.data(), tp.w, gl.data()) && !g.dflash_push_ctx(CAP - 1, 2, tpp.data(), tp.w, gl.data()) &&
                         !g.dflash_ctx_row(L, false, 0) && !g.dflash_ctx_row(0, false, CAP) && !std::memcmp(before.data(), ring(), before.size() * 4);
    bool ok = ran && same && others && refused && err < 3e-3;
    fail += !ok;
    printf("{\"dflash_push_ctx\":\"%s\",\"ran\":%s,\"err_rel\":%.2e,\"n8_n1_identical\":%s,\"other_slots_kept\":%s,\"refused\":%s,\"ok\":%s}\n",
           kind == Weight::F16 ? "F16" : "AFF8", ran ? "true" : "false", err, same ? "true" : "false", others ? "true" : "false", refused ? "true" : "false", ok ? "true" : "false");

    // W positions after the last S: the ring from the pushes, or rows written into it (a context computed on the CPU)
    struct F {
      int W, S, pos;
      bool wrote;
    } cases[] = {{1, 5, 5, false}, {2, 16, 40, false}, {3, 0, 0, false}, {5, 11, 40, false}, {8, 16, 40, false}, {8, 7, 23, true}, {12, 16, 40, false}};
    for (const F& f : cases) {
      if (f.pos != P && ran)
        for (int p = std::max(0, f.pos - CAP); p < f.pos; p++) {
          if (!f.wrote) ran = ran && put(p, 1);
          else
            for (int l = 0; l < L; l++)
              for (int v = 0; v < 2; v++)
                for (int i = 0; i < H; i++) g.dflash_ctx_row(l, v != 0, p % CAP)[i] = (float)kv[p][l][v][i];
        }
      std::vector<float> x((size_t)f.W * H), nx(x.size(), NAN), ul((size_t)f.W * U, NAN);
      for (float& v : x) v = nd(rng);
      const bool r = ran && g.dflash_forward(L, f.W, f.S, H, NH, I, x.data(), gl.data(), f.pos, nf.data(), &un.w, U, nx.data(), ul.data());
      std::vector<Vec> h(f.W);
      for (int w = 0; w < f.W; w++) h[w].assign(x.begin() + w * H, x.begin() + (w + 1) * H);
      auto rope = [&](Vec& a, int pos) {
        for (int n = 0; n < NH; n++)
          for (int i = 0; i < HD / 2; i++) {
            const double t = pos * std::pow(10000.0, -2.0 * i / HD), c = std::cos(t), s = std::sin(t);
            double &u = a[n * HD + i], &v = a[n * HD + i + HD / 2];
            const double u0 = u;
            u = u0 * c - v * s, v = v * c + u0 * s;
          }
      };
      for (int l = 0; l < L; l++) {
        const Lay& y = lay[l];
        std::vector<Vec> q, k, v;
        for (int j = 0; j < f.S; j++) k.push_back(kv[f.pos - f.S + j][l][0]), v.push_back(kv[f.pos - f.S + j][l][1]), rope(k.back(), j);
        for (int w = 0; w < f.W; w++) {
          const Vec n = norm(h[w], y.n1);
          q.push_back(y.q.mul(n)), k.push_back(y.k.mul(n)), v.push_back(y.v.mul(n));
          rope(q.back(), f.S + w), rope(k.back(), f.S + w);
        }
        for (int w = 0; w < f.W; w++) {
          Vec a(H, 0.0);
          for (int n = 0; n < NH; n++) {
            Vec s;
            double mx = -INFINITY, z = 0;
            for (const Vec& kj : k) {
              double d = 0;
              for (int i = 0; i < HD; i++) d += q[w][n * HD + i] * kj[n * HD + i];
              s.push_back(d / std::sqrt((double)HD)), mx = std::max(mx, s.back());
            }
            for (double& e : s) z += e = std::exp(e - mx);
            for (size_t j = 0; j < s.size(); j++)
              for (int i = 0; i < HD; i++) a[n * HD + i] += s[j] / z * v[j][n * HD + i];
          }
          const Vec o = y.o.mul(a);
          for (int i = 0; i < H; i++) h[w][i] += o[i];
          const Vec n = norm(h[w], y.n2), gt = y.g.mul(n), up = y.u.mul(n);
          Vec m(I);
          for (int i = 0; i < I; i++) m[i] = gt[i] / (1 + std::exp(-gt[i])) * up[i];
          const Vec d = y.d.mul(m);
          for (int i = 0; i < H; i++) h[w][i] += d[i];
        }
      }
      double ex = 0, eu = 0;
      for (int w = 0; w < f.W; w++) {
        const Vec n = norm(h[w], nf);
        ex = worst(ex, rel(n, nx.data() + w * H)), eu = worst(eu, rel(un.mul(n), ul.data() + w * U));
      }
      ok = r && ex < 1e-2 && eu < 1e-2;
      fail += !ok;
      printf("{\"dflash_forward\":\"%s\",\"W\":%d,\"ctx\":%d,\"pos\":%d,\"ctx_from\":\"%s\",\"ran\":%s,\"err_rel\":%.2e,\"union_err\":%.2e,\"ok\":%s}\n",
             kind == Weight::F16 ? "F16" : "AFF8", f.W, f.S, f.pos, f.wrote ? "cpu" : "push", r ? "true" : "false", ex, eu, ok ? "true" : "false");
      if (f.pos != P) for (int p = P - CAP; p < P; p++) ran = ran && put(p, 1);
    }
    gp.reset();  // (its buffers before their memory)
    munmap(reg, nb);
  }
  return fail;
}

// ---- one routing rule, three implementations: the single step (Core::moe_step), the batched one (Core::moe_chunk's, through
// moe_chunk_gpu_prepare) and the GPU's (route_pick_k), on the same router scores and the same experts in memory: the released
// picks, which of them are computed, and their weights. The GPU stops where the CPU would read a record: then that is compared.
static int routing_check(GpuHalf& g) {
  constexpr int NL = 10, NE = 48, K = 6, H = 512, I = 256, NMAX = 8;  // (NL no multiple of 4: the two depth tables differ at layer 7)
  int fail = 0;
  {  // resolve_layer against the published presets' tables, written out
    Approx a;
    bool ok = a.preset("drop:w=0.12:mass=0.13:beta=0.15:depth=1:dynk=0.60:k1=5:prog=2:gate=0.9:bdrop=1");
    const float sc[NL] = {.70f, .70f, .85f, .85f, .85f, 1.35f, 1.35f, 1.f, 1.f, 1.f};
    const double ds[NL] = {.5, .5, .5, 1, 1, 1.5, 1.5, 1.5, 1, 1};
    for (int l = 0; l < NL; l++) {
      const RoutingPolicy p = resolve_layer(l, NL, a, K), f = resolve_layer(l, NL, a, K, true);
      ok = ok && p.approx_on && p.sticky_on && p.sticky_unbiasw && p.bdrop && p.bL == (float)(0.15 * sc[l]) && p.tau_L == std::min(.995, .60 / ds[l]) &&
           p.k_base == 5 && p.prog_fine == 2 && p.gate_keep == 2 && p.read_w == .12 && p.read_mass == .13 && p.gate_thr == .9 && !f.sticky_on && f.bL == 0;
      a.sticky_depth = 0;
      const RoutingPolicy u = resolve_layer(l, NL, a, K);
      ok = ok && u.bL == .15f && u.tau_L == .60;
      a.sticky_depth = 1;
    }
    a.on = false;
    const RoutingPolicy e = resolve_layer(3, NL, a, K);
    ok = ok && !e.approx_on && !e.sticky_on && !e.bdrop && e.k_base == K && e.prog_fine == 0 && e.tau_L == 0;
    // an easy position (the first pick over gate): its missing tail (ranks from gate_keep) is never read, even where it weighs
    // more than the light miss that has to be (a router bias can order them so); not easy: the heaviest is
    a.on = true, a.read_w = .5, a.read_mass = .15, a.gate_thr = .4;
    const float w[4] = {.45f, .20f, .30f, .05f};
    const bool miss[4] = {false, true, true, true};
    bool m1[4] = {}, m2[4] = {};
    resolve_layer(0, NL, a, 4).must_read(w, 1.f, 4, miss, nullptr, m1);
    a.gate_thr = .5, a.read_mass = .30;
    resolve_layer(0, NL, a, 4).must_read(w, 1.f, 4, miss, nullptr, m2);
    ok = ok && !m1[0] && m1[1] && !m1[2] && !m1[3] && !m2[0] && !m2[1] && m2[2] && !m2[3];
    fail += !ok;
    printf("{\"routing_policy\":\"depth tables, gate\",\"ok\":%s}\n", ok ? "true" : "false");
  }
  ExpertFormat F;
  std::string err;
  const char* td = getenv("TMPDIR");
  std::string dir = std::string(td && *td ? td : "/tmp") + "/gpu_half_check_XXXXXX";
  if (!parse_expert_format("mxfp4_g32", H, I, F, err) || !mkdtemp(&dir[0])) return printf("{\"routing\":\"no store\",\"ok\":false}\n"), fail + 1;
  std::vector<std::string> files;
  bool made = true;
  for (int l = 0; l < NL; l++) {  // (records of zeros: only the routing is looked at)
    char nm[32];
    snprintf(nm, sizeof nm, "/layer_%02d.bin", l);
    files.push_back(dir + nm);
    FILE* f = fopen(files.back().c_str(), "wb");
    made = f && made && !ftruncate(fileno(f), (off_t)(NE * F.rec));
    if (f) fclose(f);
  }
  uint8_t* slab = region(NE * F.rec);
  made = made && slab && g.wrap(slab, NE * F.rec);
  ModelInfo info;
  info.hidden = H, info.layers = info.steps = NL, info.experts = NE, info.top_k = K, info.has_ref_path = true;
  for (int l = 0; l < NL; l++) info.step_layer.push_back(l), info.step_pass.push_back(-1), info.layer_fmt.push_back(0);
  info.formats = {F}, info.layer_file = "layer_%02d.bin";
  CoreOpts co;
  co.threads = 2, co.readers = 2, co.ref = true, co.mem = Mem::PLAIN, co.cache_gb = NL * NE * F.rec * 1.05 / 1e9, co.evict = "freq", co.layer_caps = "none";
  const char* specs[] = {
      "lossless",
      "approx:drop:w=0.12:beta=0.15:depth=1:unbiasw=1:dynk=0.85",  // the published presets'
      "approx:drop:w=0.15:beta=0.05:depth=1:unbiasw=1:dynk=0.80",
      "approx:drop:w=0.12:mass=0.13:late=-1:beta=0.15:depth=1:unbiasw=1:dynk=0.80",
      "approx:drop:w=0.30:mass=0.40:beta=0.60:depth=1:unbiasw=1:dynk=0.70",
      "approx:drop:w=0.30:beta=0.60:depth=1:unbiasw=0:dynk=0.70",
      "approx:drop:w=0.30:beta=0.30:depth=1:dynk=0.80:bdrop=1",
      "approx:drop:w=0.40:beta=0.30:depth=1:k1=4",
      "approx:drop:w=0.25:mass=0.10:beta=0.30:depth=1:dynk=0.95:prog=3:gate=0.20:bdrop=1",
      "approx:drop:w=0.50:mass=0.05:beta=0.30:depth=1:prog=3:gate=0.15",  // easy positions, their light misses over the mass
  };
  std::mt19937 rng(23);
  std::normal_distribution<float> nd(0.f, 1.f);
  const char* rules[] = {"softmax", "sigmoid", "sqrtsoftplus"};
  for (int rule = 0; made && rule < 3; rule++) {
    int all = 0, all_stops = 0, all_left = 0;
    for (const char* spec : specs) {
      int cases = 0, stops = 0, left = 0, moved = 0, bad_ids = 0, bad_kept = 0, bad_w = 0, bad_stop = 0, bad_one = 0;
      double werr = 0;
      bool ran = true;
      for (int n : {1, 1, 1, 2, 4, NMAX}) {
        // the router's scores of every layer and which experts are in memory, more of them where the scores are high
        std::vector<float> lg((size_t)NL * n * (NE + 1), 0.f), bias(NE);
        std::vector<uint8_t> held(NL * NE);
        for (float& b : bias) b = rule ? 0.1f * nd(rng) : 0.f;
        for (int l = 0; l < NL; l++) {
          std::vector<float> base(NE);
          for (float& b : base) b = 1.5f * nd(rng);
          for (int i = 0; i < n; i++)
            for (int e = 0; e < NE; e++) lg[((size_t)l * n + i) * (NE + 1) + e] = base[e] + 0.6f * nd(rng);
          for (int e = 0; e < NE; e++) held[l * NE + e] = rng() % 100 < (base[e] > 1.f ? 85u : 50u);
        }
        MoeView v;
        v.rule = (MoeView::Rule)rule, v.router_bias = rule ? bias.data() : nullptr, v.route_scale = rule == 1 ? 8.f : rule == 2 ? 1.5f : 1.f;
        auto open = [&](Core& c) {
          if (!c.init(info, co, dir, err) || !c.ns.mode(spec)) return false;
          c.token_start(0, 0, nullptr);
          for (int l = 0; l < NL; l++)
            for (int e = 0; e < NE; e++)
              if (held[l * NE + e]) {
                const int s = c.cache.name(l, e, l, 0);
                if (s < 0) return false;
                c.cache.wait(l, s), c.cache.unpin_pf(l, s, e);
              }
          return true;
        };
        Core cb, c1;
        if (!open(cb) || (n == 1 && !open(c1))) { ran = false; break; }
        std::vector<int16_t> log;
        cb.pick_log = &log;
        std::vector<float> x((size_t)n * H, 0.f), y(H);
        std::vector<const float*> xp(n);
        for (int i = 0; i < n; i++) x[(size_t)i * H] = 1.f, xp[i] = x.data() + (size_t)i * H;
        for (int l = 0; l < NL && ran; l++) {
          const float* lgl = lg.data() + (size_t)l * n * (NE + 1);
          // ---- the GPU, before anything is read
          std::vector<int32_t> tab(NE);
          for (int e = 0; e < NE; e++) {
            const int s = cb.cache.slot_of(l, e);
            tab[e] = s >= 0 && cb.cache.ready(l, s) ? e : -1;
            ran = ran && (tab[e] >= 0) == (held[l * NE + e] != 0);
          }
          const size_t sb = GpuHalf::dec_route_scratch(n, H, NE, K, I, 0, 0);
          ran = ran && g.dec_begin_pass(sb + ((size_t)4 << 20));
          if (!ran) break;
          const size_t ol = g.dec_alloc((size_t)n * (NE + 1) * 4), ox = g.dec_alloc((size_t)n * H * 2), oy = g.dec_alloc((size_t)n * H * 4),
                       op = g.dec_alloc((size_t)n * K * 12), os = g.dec_alloc(sb);
          std::memcpy(g.dec_ptr(ol), lgl, (size_t)n * (NE + 1) * 4);
          std::memset(g.dec_ptr(ox), 0, (size_t)n * H * 2);
          GpuHalf::DecRouteCfg q{};
          q.layer = l, q.W = n, q.H = H, q.NE = NE, q.K = K, q.I = I, q.renorm = true;
          q.sigmoid = rule > 0, q.sqrtsoftplus = rule == 2, q.route_scale = v.route_scale, q.router_bias = v.router_bias;
          resolve_layer(l, NL, cb.ns, K).to_gpu(q, true);  // (as the models do)
          q.exp_fmt = 24, q.exp_fmt_coarse = 22, q.exp_gmul = 1.f, q.fused_gu = F.fused;
          q.slab_base = slab, q.slab_bytes = NE * F.rec, q.rec_bytes = F.rec;
          q.gu_c = F.gu_c, q.gu_s = F.gu_s, q.dn_c = F.dn_c, q.dn_s = F.dn_s;
          q.slot_tab = tab.data(), q.rlog_f_off = ol, q.x_h_off = ox, q.y_f_off = oy, q.picked_out_off = op, q.scratch_off = os, q.scratch_end = os + sb;
          ran = g.dec_cb_open() && g.dec_route_moe(q);
          ran = g.dec_cb_commit_wait() && ran;
          const bool stop = g.dec_abort_flag() != 0;
          const int32_t* gk = (const int32_t*)g.dec_ptr(op);  // computed (-1: left out), then the weights, then the released picks
          const float* gw = (const float*)(gk + n * K);
          const int32_t* gp = gk + 2 * n * K;
          // ---- the batched step
          std::vector<Core::MoeGpuExp> ex;
          std::vector<float> pw, shw;
          bool hb = false;
          const uint64_t r0 = cb.miss_step[l];
          if (!cb.moe_chunk_gpu_prepare(l, n, lgl, xp.data(), v, ex, pw, shw, nullptr, hb)) { ran = false; break; }
          cb.moe_chunk_gpu_finish(l, n, v);
          const bool reads = cb.miss_step[l] != r0;
          std::vector<uint8_t> kept((size_t)n * K, 0);
          for (const auto& E : ex)
            for (int r : E.row) kept[r] = 1;
          auto pick = [&](int i, int j) { return (int)log[((size_t)i * NL + l) * K + j]; };
          cases++, stops += stop, bad_stop += stop != reads;
          for (int i = 0; i < n; i++) {
            const float* li = lgl + (size_t)i * (NE + 1);
            for (int j = 0; j + 1 < K; j++)
              if (!rule) moved += li[pick(i, j)] < li[pick(i, j + 1)];  // (the bias at work: not in the scores' order)
          }
          if (!stop && !reads)
            for (int r = 0; r < n * K; r++) {
              const int e = pick(r / K, r % K);
              left += !kept[r];
              bad_ids += gp[r] != e;
              bad_kept += gk[r] != (kept[r] ? e : -1);
              const bool last = r >= (n - 1) * K;  // (a left-out pick's weight: known for the last position)
              if (kept[r] || last) werr = worst(werr, std::fabs((double)gw[r] - (kept[r] ? pw[r] : cb.pw[(size_t)l * K + r % K])) / v.route_scale);
            }
          if (n > 1) continue;
          // ---- the single step: its own router product gives the same scores (x = the first unit vector, fp32)
          std::vector<float> rw((size_t)NE * H, 0.f);
          for (int e = 0; e < NE; e++) rw[(size_t)e * H] = lgl[e];
          Weight R;
          R.kind = Weight::F32, R.rows = NE, R.cols = H, R.w = rw.data();
          v.router = &R;
          const uint64_t r1 = c1.miss_step[l];
          const double full = c1.ns.n_full;
          c1.moe_step(l, x.data(), y.data(), v);
          const int nk = c1.ns.on ? (int)(c1.ns.n_full - full) : K;
          int at = 0;
          bool same = (c1.miss_step[l] != r1) == reads;
          for (int j = 0; j < K; j++) {
            same = same && c1.picks[l * K + j] == pick(0, j) && c1.pw[l * K + j] == cb.pw[l * K + j];
            if (kept[j]) same = same && at < nk && c1.used[l * K + at] == pick(0, j) && c1.uw[l * K + at] == pw[j], at++;
          }
          bad_one += !(same && at == nk);
        }
        if (!ran) break;
      }
      bad_w = !(werr < 2e-6);
      const bool ok = ran && !bad_ids && !bad_kept && !bad_w && !bad_stop && !bad_one && stops < cases;
      all += cases, all_stops += stops, all_left += left;
      fail += !ok;
      printf("{\"routing\":\"%s\",\"rule\":\"%s\",\"ran\":%s,\"passes\":%d,\"stopped\":%d,\"left_out\":%d,\"reordered\":%d,\"bad\":{\"picks\":%d,\"kept\":%d,\"stop\":%d,"
             "\"single_vs_batched\":%d},\"weight_err\":%.1e,\"ok\":%s}\n",
             spec, rules[rule], ran ? "true" : "false", cases, stops, left, moved, bad_ids, bad_kept, bad_stop, bad_one, werr, ok ? "true" : "false");
    }
    // the cases say something: many passes that stop, many that do not, picks left out
    const bool ok = all_stops > all / 10 && all_stops < all * 9 / 10 && all_left > 100;
    fail += !ok;
    printf("{\"routing\":\"coverage\",\"rule\":\"%s\",\"passes\":%d,\"stopped\":%d,\"left_out\":%d,\"ok\":%s}\n", rules[rule], all, all_stops, all_left, ok ? "true" : "false");
  }
  if (!made) printf("{\"routing\":\"no store\",\"ok\":false}\n"), fail++;
  for (const std::string& f : files) unlink(f.c_str());
  rmdir(dir.c_str());
  return fail;
}

static bool allow_no_gpu = false;  // --allow-no-gpu
static int no_gpu(const std::string& why) {
  printf("{\"gpu\":false,\"ok\":%s}\n", allow_no_gpu ? "true" : "false");
  fprintf(stderr, "gpu_half_check: nothing was checked, no usable GPU (%s)%s\n", why.c_str(), allow_no_gpu ? "" : "; --allow-no-gpu accepts that");
  return allow_no_gpu ? 0 : 1;
}

// GpuHalf::device_is_high_bw: measured once per process, the choice the measurement's
static int bw_probe_check() {
  const GpuHalf::BwProbe& p = GpuHalf::bw_probe();
  const bool a = GpuHalf::device_is_high_bw(), b = GpuHalf::device_is_high_bw();
  const bool ok = p.ran && p.gpu_gb_s > 0 && p.cpu_gb_s > 0 && &p == &GpuHalf::bw_probe() && a == b && a == p.gpu_wins;
  printf("{\"bw_probe\":\"%s\",\"gpu_gb_s\":%.1f,\"cpu_gb_s\":%.1f,\"probe_ms\":%.2f,\"device_ms\":%.2f,\"gpu_wins\":%s,\"gpu_decode_auto\":%s,\"ok\":%s}\n",
         p.name.c_str(), p.gpu_gb_s, p.cpu_gb_s, p.ms, p.device_ms, p.gpu_wins ? "true" : "false", a ? "true" : "false", ok ? "true" : "false");
  return !ok;
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; i++)
    if (!std::strcmp(argv[i], "--allow-no-gpu")) {
      allow_no_gpu = true;
      std::move(argv + i + 1, argv + argc, argv + i);
      argc--, i--;
    }
  if (argc > 1 && (std::strcmp(argv[1], "--bench-chain") == 0 || std::strcmp(argv[1], "--bench-bw") == 0)) {
    GpuHalf g;
    if (!g.init()) return no_gpu(g.init_error);
    Pool pool(8);
    std::mt19937 rng(42);
    const size_t REG = (size_t)1024 << 20;
    uint8_t* reg = region(REG);
    if (!reg || !g.wrap(reg, REG)) return printf("wrap failed\n"), 1;
    // 10 distinct Qwen4-35B-sized layers (> 500 MB, far exceeding SLC), cycled 4x = 40 layers in 1 CB
    constexpr int NL_U = 10, NL_RUN = 40;
    struct LayerW { Weight qkv, z, o, g[8], u[8], d[8]; };
    for (const auto& [fname, kind] : std::vector<std::pair<const char*, Weight::Kind>>{{"AFF4", Weight::AFF4}, {"AFF8", Weight::AFF8}, {"NVFP4", Weight::NVFP4}, {"MXFP4", Weight::MXFP4}}) {
      std::vector<LayerW> lw(NL_U);
      size_t off = 0, per_layer_bytes = 0;
      for (int l = 0; l < NL_U; l++) {
        size_t s0 = off;
        off += make_kind(reg + off, kind, 6144, 2048, rng, lw[l].qkv);
        off += make_kind(reg + off, kind, 4096, 2048, rng, lw[l].z);
        off += make_kind(reg + off, kind, 2048, 4096, rng, lw[l].o);
        for (int k = 0; k < 8; k++) {
          off += make_kind(reg + off, kind, 512, 2048, rng, lw[l].g[k]);
          off += make_kind(reg + off, kind, 512, 2048, rng, lw[l].u[k]);
          off += make_kind(reg + off, kind, 2048, 512, rng, lw[l].d[k]);
        }
        if (l == 0) per_layer_bytes = off - s0;
      }
      const double total_gb = (double)NL_RUN * (double)per_layer_bytes / 1e9;
      std::vector<float> x2048(8 * 2048, 0.1f), x4096(8 * 4096, 0.1f), x512(8 * 512, 0.1f);
      double w1_ms = 0;
      for (int n : {1, 2, 4, 8}) {
        const float *p2048[8], *p4096[8], *p512[8];
        for (int i = 0; i < n; i++) {
          p2048[i] = x2048.data() + i * 2048;
          p4096[i] = x4096.data() + i * 4096;
          p512[i] = x512.data() + i * 512;
        }
        double best_ms = 1e30, best_gpu_ms = 1e30;
        for (int rep = 0; rep < 6; rep++) {
          g.begin();
          int in2 = g.input(p2048, n, 2048), in4 = g.input(p4096, n, 4096), in5 = g.input(p512, n, 512);
          for (int l = 0; l < NL_RUN; l++) {
            const auto& L = lw[l % NL_U];
            g.add(L.qkv, L.qkv.rows, in2, n);
            g.add(L.z, L.z.rows, in2, n);
            g.add(L.o, L.o.rows, in4, n);
            for (int k = 0; k < 8; k++) {
              g.add(L.g[k], L.g[k].rows, in2, n);
              g.add(L.u[k], L.u[k].rows, in2, n);
              g.add(L.d[k], L.d[k].rows, in5, n);
            }
          }
          const double g0 = g.ms_gpu;
          auto t0 = hc::now();
          if (!g.run(pool)) return printf("chain run failed\n"), 1;
          best_ms = std::min(best_ms, std::chrono::duration<double, std::milli>(hc::now() - t0).count());
          best_gpu_ms = std::min(best_gpu_ms, g.ms_gpu - g0);
        }
        if (n == 1) w1_ms = best_ms;
        printf("{\"fmt\":\"%s\",\"n\":%d,\"layers\":%d,\"gb\":%.3f,\"ms\":%.2f,\"gpu_ms\":%.2f,\"ratio\":%.2f,\"gb_s\":%.2f,\"gpu_gb_s\":%.2f}\n",
               fname, n, NL_RUN, total_gb, best_ms, best_gpu_ms, best_ms / w1_ms, total_gb * 1000.0 / best_ms, total_gb * 1000.0 / best_gpu_ms);
      }
    }
    return 0;
  }
  if (argc > 1 && !std::strcmp(argv[1], "--probe")) {
    GpuHalf g;
    return g.init() ? bw_probe_check() : no_gpu(g.init_error);
  }
  if (argc > 1 && !std::strcmp(argv[1], "--routing")) {
    GpuHalf g;
    return g.init() ? routing_check(g) != 0 : no_gpu(g.init_error);
  }
  const int reps = argc > 1 ? atoi(argv[1]) : 5;
  const int probe_fail = bw_probe_check();  // (first: as a process that decodes meets it)
  GpuHalf g;
  if (!g.init()) return no_gpu(g.init_error);
  Pool pool(8);
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 1.f);
  const size_t REG = (size_t)1600 << 20;
  uint8_t* reg = region(REG);
  if (!reg || !g.wrap(reg, REG)) return printf("wrap failed\n"), 1;
  size_t off = 0;
  int fail = probe_fail;
  // ---- gemm sets: (kind, R, K, n)
  struct Case {
    Weight::Kind kind;
    int R, K, n;
  } cases[] = {
      {Weight::AFF8, 2048, 2048, 1}, {Weight::AFF8, 2048, 2048, 2}, {Weight::AFF8, 2048, 2048, 4}, {Weight::AFF8, 2048, 2048, 8},
      {Weight::AFF4, 2048, 2048, 1}, {Weight::AFF4, 2048, 2048, 4}, {Weight::AFF4, 512, 640, 2},
      {Weight::AFF4_MSB2, 2048, 2048, 1}, {Weight::AFF4_MSB2, 2048, 2048, 4},
      {Weight::NVFP4, 2048, 2048, 1}, {Weight::NVFP4, 2048, 2048, 2}, {Weight::NVFP4, 2048, 2048, 4}, {Weight::NVFP4, 2048, 2048, 8}, {Weight::NVFP4, 512, 640, 1},
      {Weight::NVFP4_MSB2, 2048, 2048, 1}, {Weight::NVFP4_MSB2, 2048, 2048, 4},
      {Weight::MXFP4, 2048, 2048, 1}, {Weight::MXFP4, 2048, 2048, 4}, {Weight::MXFP4, 2048, 2048, 8},
      {Weight::MXFP4_MSB2, 2048, 2048, 1}, {Weight::MXFP4_MSB2, 2048, 2048, 4},
      {Weight::NVFP4, 2048, 2048, 256}, {Weight::NVFP4_MSB2, 2048, 2048, 256},
      {Weight::MXFP4, 2048, 2048, 256}, {Weight::MXFP4_MSB2, 2048, 2048, 256},
      {Weight::AFF8, 10240, 2560, 256}, {Weight::AFF8, 2560, 6144, 256}, {Weight::AFF8, 320, 10240, 256}, {Weight::AFF8, 10240, 320, 256},
      {Weight::AFF4, 640, 2560, 37}, {Weight::AFF8, 1024, 2560, 9}, {Weight::AFF8, 2560, 640, 300}};
  for (const Case& c : cases) {
    Weight w;
    off += make_kind(reg + off, c.kind, c.R, c.K, rng, w);
    std::vector<float> x((size_t)c.n * c.K);
    for (float& v : x) v = nd(rng);
    std::vector<const float*> xr(c.n);
    for (int i = 0; i < c.n; i++) xr[i] = x.data() + (size_t)i * c.K;
    g.begin();
    const int t = g.add(w, c.R, g.input(xr.data(), c.n, c.K), c.n);
    if (t < 0 || !g.run(pool)) return printf("gemm not run\n"), 1;
    const int ld = c.R;
    std::vector<float> yv((size_t)c.n * c.R);
    for (int q = 0; q < c.n; q++) g.row(t, q, yv.data() + (size_t)q * c.R);
    const float* y = yv.data();
    double emax = 0, rms = 0;
    int checked = 0;
    for (int q = 0; q < c.n; q += std::max(1, c.n / 7))
      for (int r = 0; r < c.R; r += std::max(1, c.R / 97)) {
        double ref = 0;
        for (int k = 0; k < c.K; k++) ref += wv(w, r, k) * (double)(_Float16)x[(size_t)q * c.K + k];
        emax = std::max(emax, std::fabs(ref - y[(size_t)q * ld + r]));
        rms += ref * ref;
        checked++;
      }
    rms = std::sqrt(rms / checked);
    // throughput: the same set again
    double gms = 1e30, ms = 1e30;  // the fastest of reps (a shared machine)
    for (int i = 0; i < reps; i++) {
      const double g0 = g.ms_gpu;
      auto t0 = hc::now();
      g.begin();
      g.add(w, c.R, g.input(xr.data(), c.n, c.K), c.n);
      g.run(pool);
      ms = std::min(ms, std::chrono::duration<double, std::milli>(hc::now() - t0).count());
      gms = std::min(gms, g.ms_gpu - g0);
    }
    const bool ok = emax / rms < 3e-3;
    fail += !ok;
    printf("{\"gemm\":[%d,%d,%d,%d],\"err_rel\":%.2e,\"ok\":%s,\"ms\":%.3f,\"tflops\":%.2f,\"gpu_ms\":%.3f,\"tflops_gpu\":%.2f}\n", (int)c.kind, c.R, c.K, c.n,
           emax / rms, ok ? "true" : "false", ms, 2.0 * c.R * c.K * c.n / ms / 1e9, gms, 2.0 * c.R * c.K * c.n / gms / 1e9);
  }
  // ---- a MoE block: P positions, NE experts (4-bit), K picks each, the shared expert (8-bit)
  {
    const int P = 2048, H = 2560, I = 640, NE = 256, K = 10;
    std::vector<Weight> gw(NE), uw(NE), dw(NE);
    for (int e = 0; e < NE; e++) {
      off += make(reg + off, 4, I, H, rng, gw[e]);
      off += make(reg + off, 4, I, H, rng, uw[e]);
      off += make(reg + off, 4, H, I, rng, dw[e]);
    }
    Weight sg, su, sd;
    off += make(reg + off, 8, I, H, rng, sg);
    off += make(reg + off, 8, I, H, rng, su);
    off += make(reg + off, 8, H, I, rng, sd);
    if (off > REG) return printf("region too small\n"), 1;
    std::vector<float> x((size_t)P * H), wts((size_t)P * K), shw(P), y((size_t)P * H);
    for (float& v : x) v = nd(rng);
    std::vector<int> pk((size_t)P * K);
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    std::vector<GpuHalf::Exp> ex(NE);
    for (int e = 0; e < NE; e++) ex[e].gate = &gw[e], ex[e].up = &uw[e], ex[e].down = &dw[e];
    for (int i = 0; i < P; i++) {
      std::vector<int> all(NE);
      for (int e = 0; e < NE; e++) all[e] = e;
      for (int j = 0; j < K; j++) {  // skewed picks
        int a = j + (int)(std::pow(u01(rng), 2.0f) * (NE - j));
        std::swap(all[j], all[a]);
        pk[(size_t)i * K + j] = all[j];
        wts[(size_t)i * K + j] = 0.1f * u01(rng);
        ex[all[j]].pos.push_back(i);
        ex[all[j]].row.push_back(i * K + j);
      }
      shw[i] = u01(rng);
    }
    std::vector<const float*> xr(P);
    std::vector<float*> yr(P);
    for (int i = 0; i < P; i++) xr[i] = x.data() + (size_t)i * H, yr[i] = y.data() + (size_t)i * H;
    if (!g.moe(pool, xr.data(), P, H, K, I, ex, wts.data(), &sg, &su, &sd, I, shw.data(), yr.data())) return printf("moe not run\n"), 1;
    // reference for a few positions
    double emax = 0, rms = 0;
    int checked = 0;
    auto mlp = [&](const Weight& G, const Weight& U, const Weight& D, const float* xi, std::vector<double>& out) {
      std::vector<double> act(I);
      for (int r = 0; r < I; r++) {
        double a = 0, b = 0;
        for (int k = 0; k < H; k++) a += wv(G, r, k) * (double)(_Float16)xi[k], b += wv(U, r, k) * (double)(_Float16)xi[k];
        act[r] = (double)(_Float16)(a / (1 + std::exp(-a)) * b);
      }
      out.assign(H, 0);
      for (int r = 0; r < H; r += 37) {
        double s = 0;
        for (int k = 0; k < I; k++) s += wv(D, r, k) * act[k];
        out[r] = s;
      }
    };
    for (int i = 0; i < P; i += 401) {
      std::vector<double> ref(H, 0), o;
      for (int j = 0; j < K; j++) {
        const int e = pk[(size_t)i * K + j];
        mlp(gw[e], uw[e], dw[e], xr[i], o);
        for (int r = 0; r < H; r += 37) ref[r] += wts[(size_t)i * K + j] * o[r];
      }
      mlp(sg, su, sd, xr[i], o);
      for (int r = 0; r < H; r += 37) {
        ref[r] += shw[i] * o[r];
        emax = std::max(emax, std::fabs(ref[r] - y[(size_t)i * H + r]));
        rms += ref[r] * ref[r];
        checked++;
      }
    }
    rms = std::sqrt(rms / checked);
    // the same block again: identical bits (fixed combination order)
    std::vector<float> y1 = y;
    double ms = 1e30, gms = 1e30;
    for (int r = 0; r < reps; r++) {
      const double g0 = g.ms_gpu;
      auto t0 = hc::now();
      g.moe(pool, xr.data(), P, H, K, I, ex, wts.data(), &sg, &su, &sd, I, shw.data(), yr.data());
      ms = std::min(ms, std::chrono::duration<double, std::milli>(hc::now() - t0).count());
      gms = std::min(gms, g.ms_gpu - g0);
    }
    const bool same = std::memcmp(y1.data(), y.data(), y.size() * 4) == 0, ok = emax / rms < 5e-3 && same;
    fail += !ok;
    const double fl = 2.0 * P * (K + 1) * 3.0 * I * H;
    printf("{\"moe\":[%d,%d,%d,%d,%d],\"err_rel\":%.2e,\"repeat_identical\":%s,\"ok\":%s,\"ms\":%.2f,\"tflops\":%.2f,\"gpu_ms\":%.1f,\"tflops_gpu\":%.2f}\n", P, NE, K,
           H, I, emax / rms, same ? "true" : "false", ok ? "true" : "false", ms, fl / ms / 1e9, gms, fl / gms / 1e9);
  }
  // ---- fused gate_up + SOFTCAP_SWIGLU (NVFP4) & CLAMPED_SWIGLU (MXFP4), P=64 and P=2
  auto run_fused_moe = [&](Weight::Kind kind, int P, int act, float gcap, float ucap, const char* tag) {
    const int H = 2048, I = 512, NE = 16, K = 6;
    std::vector<Weight> guw(NE), dw(NE);
    for (int e = 0; e < NE; e++) {
      off += make_kind(reg + off, kind, 2 * I, H, rng, guw[e]);
      off += make_kind(reg + off, kind, H, I, rng, dw[e]);
    }
    Weight sgu, sd;
    off += make_kind(reg + off, kind, 2 * I, H, rng, sgu);
    off += make_kind(reg + off, kind, H, I, rng, sd);
    std::vector<float> x((size_t)P * H), y((size_t)P * H), wts((size_t)P * K), shw(P);
    std::vector<const float*> xr(P);
    std::vector<float*> yr(P);
    std::vector<int> pk((size_t)P * K);
    std::uniform_int_distribution<int> pe(0, NE - 1);
    for (int i = 0; i < P; i++) {
      xr[i] = x.data() + (size_t)i * H, yr[i] = y.data() + (size_t)i * H;
      for (int k = 0; k < H; k++) x[(size_t)i * H + k] = 0.25f * nd(rng);
      shw[i] = 0.5f + 0.1f * nd(rng);
      for (int j = 0; j < K; j++) {
        int e = pe(rng);
        while (std::find(pk.begin() + (size_t)i * K, pk.begin() + (size_t)i * K + j, e) != pk.begin() + (size_t)i * K + j) e = pe(rng);
        pk[(size_t)i * K + j] = e;
        wts[(size_t)i * K + j] = 0.25f;
      }
    }
    std::vector<GpuHalf::Exp> ex(NE);
    for (int e = 0; e < NE; e++) ex[e].gate = &guw[e], ex[e].up = nullptr, ex[e].down = &dw[e];
    for (int i = 0; i < P; i++)
      for (int j = 0; j < K; j++) {
        const int e = pk[(size_t)i * K + j];
        ex[e].pos.push_back(i);
        ex[e].row.push_back(i * K + j);
      }
    std::vector<const GpuHalf::Exp*> ep;
    for (auto& e : ex) if (!e.pos.empty()) ep.push_back(&e);
    const bool ok_gpu = g.moe_begin(pool, xr.data(), P, H, K, I, &sgu, nullptr, &sd, I, act, gcap, ucap) &&
                        g.moe_wave(pool, ep.data(), (int)ep.size()) &&
                        g.moe_end(pool, wts.data(), shw.data(), yr.data());
    double emax = 0, rms = 0;
    int checked = 0;
    auto mlp = [&](const Weight& GU, const Weight& D, const float* xi, std::vector<double>& out) {
      std::vector<double> actv(I);
      for (int r = 0; r < I; r++) {
        double a = 0, b = 0;
        for (int k = 0; k < H; k++) {
          const double xk = (double)(_Float16)xi[k];
          a += wv(GU, 2 * r, k) * xk;
          b += wv(GU, 2 * r + 1, k) * xk;
        }
        double v = 0;
        if (act == 1) v = (gcap * std::tanh(a / gcap)) * (1.0 / (1.0 + std::exp(-a))) * (ucap * std::tanh(b / ucap));
        else if (act == 2) {
          double gg = std::min(a, (double)gcap), uu = std::max(-(double)ucap, std::min(b, (double)ucap));
          v = (gg / (1.0 + std::exp(-gg))) * uu;
        } else v = (a / (1.0 + std::exp(-a))) * b;
        actv[r] = (double)(_Float16)v;
      }
      out.assign(H, 0);
      for (int r = 0; r < H; r += 61) {
        double s = 0;
        for (int k = 0; k < I; k++) s += wv(D, r, k) * actv[k];
        out[r] = s;
      }
    };
    for (int i = 0; i < P; i += std::max(1, P / 4)) {
      std::vector<double> ref(H, 0), o;
      for (int j = 0; j < K; j++) {
        const int e = pk[(size_t)i * K + j];
        mlp(guw[e], dw[e], xr[i], o);
        for (int r = 0; r < H; r += 61) ref[r] += wts[(size_t)i * K + j] * o[r];
      }
      mlp(sgu, sd, xr[i], o);
      for (int r = 0; r < H; r += 61) {
        ref[r] += shw[i] * o[r];
        emax = std::max(emax, std::fabs(ref[r] - y[(size_t)i * H + r]));
        rms += ref[r] * ref[r];
        checked++;
      }
    }
    rms = std::sqrt(rms / checked);
    const bool ok = ok_gpu && (emax / rms < 5e-3);
    fail += !ok;
    printf("{\"moe_fused\":\"%s\",\"P\":%d,\"act\":%d,\"err_rel\":%.2e,\"ok\":%s}\n", tag, P, act, emax / rms, ok ? "true" : "false");
  };
  run_fused_moe(Weight::NVFP4, 64, 1, 7.f, 7.f, "nvfp4_softcap");
  run_fused_moe(Weight::NVFP4, 2, 1, 7.f, 7.f, "nvfp4_softcap");
  run_fused_moe(Weight::MXFP4, 64, 2, 10.f, 10.f, "mxfp4_clamped");
  run_fused_moe(Weight::MXFP4, 2, 2, 10.f, 10.f, "mxfp4_clamped");
  // ---- attention over listed keys: 64 positions, 2 key heads x 12 query heads, D 256, dense and selected lists
  {
    const int ctx = 4096, D = 256, NKV = 2, NQ = 24, n = 64;
    const size_t kvb = (size_t)NKV * ctx * D * 2;
    _Float16* Kc = (_Float16*)region(kvb);
    _Float16* Vc = (_Float16*)region(kvb);
    for (size_t i = 0; i < kvb / 2; i++) Kc[i] = (_Float16)nd(rng), Vc[i] = (_Float16)nd(rng);
    std::vector<std::vector<int>> sel(n);
    std::vector<const std::vector<int>*> sp(n);
    std::vector<float> q((size_t)n * NQ * D), o((size_t)n * NQ * D);
    std::vector<const float*> qp(n);
    std::vector<float*> op(n);
    std::uniform_int_distribution<int> pick(0, 3000);
    for (int i = 0; i < n; i++) {
      const int pos = 2000 + i * 13;
      if (i % 2 == 0)
        for (int j = 0; j <= pos; j++) sel[i].push_back(j);  // dense
      else {
        for (int j = 0; j < 777; j++) sel[i].push_back(pick(rng));
        std::sort(sel[i].begin(), sel[i].end());
      }
      sp[i] = &sel[i];
      for (int k = 0; k < NQ * D; k++) q[(size_t)i * NQ * D + k] = 0.5f * nd(rng);
      qp[i] = q.data() + (size_t)i * NQ * D, op[i] = o.data() + (size_t)i * NQ * D;
    }
    const bool ran = g.attn(pool, Kc, Vc, ctx, D, NQ, NKV, n, qp.data(), sp.data(), op.data());
    double emax = 0, rms = 0;
    int checked = 0;
    for (int i = 0; ran && i < n; i += 7)
      for (int h = 0; h < NQ; h += 5) {
        const int kv = h / (NQ / NKV);
        std::vector<double> sc(sel[i].size());
        double mx = -1e300, z = 0;
        for (size_t t = 0; t < sel[i].size(); t++) {
          double a = 0;
          for (int d = 0; d < D; d++) a += (double)(_Float16)q[((size_t)i * NQ + h) * D + d] * (double)Kc[((size_t)kv * ctx + sel[i][t]) * D + d];
          sc[t] = a / std::sqrt((double)D);
          mx = std::max(mx, sc[t]);
        }
        for (auto& v : sc) z += (v = std::exp(v - mx));
        for (int d = 0; d < D; d += 17) {
          double a = 0;
          for (size_t t = 0; t < sel[i].size(); t++) a += sc[t] / z * (double)Vc[((size_t)kv * ctx + sel[i][t]) * D + d];
          emax = std::max(emax, std::fabs(a - o[((size_t)i * NQ + h) * D + d]));
          rms += a * a;
          checked++;
        }
      }
    rms = std::sqrt(rms / std::max(1, checked));
    double ms = 1e30;
    for (int r = 0; r < reps; r++) {
      auto t0 = hc::now();
      g.attn(pool, Kc, Vc, ctx, D, NQ, NKV, n, qp.data(), sp.data(), op.data());
      ms = std::min(ms, std::chrono::duration<double, std::milli>(hc::now() - t0).count());
    }
    const bool ok = ran && emax / rms < 2e-2;
    fail += !ok;
    printf("{\"attn\":[%d,%d,%d,%d],\"ran\":%s,\"err_rel\":%.2e,\"ok\":%s,\"ms\":%.2f}\n", n, NQ, NKV, D, ran ? "true" : "false", emax / rms, ok ? "true" : "false", ms);
  }
  // ---- the Gated DeltaNet's heads over 96 positions against gdn::head_io (Flash-Next's sizes)
  {
    gdn::Dims d;
    d.NKH = 16, d.NVH = 48, d.DK = 128, d.DV = 128, d.CK = 4, d.eps = 1e-6f, d.sigmoid_gate = true;
    const int n = 96, C = d.C(), ZD = d.NVH * d.DV, ldp = C + ZD + 2 * d.NVH;
    std::vector<float> A(d.NVH), dt(d.NVH), gn(d.DV), cv((size_t)n * C), pj((size_t)n * ldp), S0((size_t)d.NVH * d.DV * d.DK);
    for (auto& v : A) v = -1.f + 0.3f * nd(rng);
    for (auto& v : dt) v = 0.5f * nd(rng);
    for (auto& v : gn) v = 1.f + 0.1f * nd(rng);
    for (auto& v : cv) v = nd(rng);
    for (auto& v : pj) v = nd(rng);
    for (auto& v : S0) v = 0.05f * nd(rng);
    gdn::Weights W;
    W.A_log = A.data(), W.dt_bias = dt.data(), W.gnorm = gn.data();
    std::vector<float> Sc = S0, Sg = S0, oc((size_t)n * ZD), og((size_t)n * ZD);
    for (int t = 0; t < n; t++)
      for (int h = 0; h < d.NVH; h++) {
        const float* pr = pj.data() + (size_t)t * ldp;
        gdn::head(d, W, Sc.data() + (size_t)h * d.DV * d.DK, cv.data() + (size_t)t * C, pr + C + h * d.DV, pr[C + ZD + h], pr[C + ZD + d.NVH + h], h,
                  oc.data() + (size_t)t * ZD + h * d.DV);
      }
    double ms = 1e30;
    bool ran = false;
    for (int r = 0; r < std::max(1, reps); r++) {
      Sg = S0;
      auto t0 = hc::now();
      ran = g.gdn(pool, n, d.NKH, d.NVH, d.DK, d.DV, Sg.data(), cv.data(), C, pj.data(), ldp, C, C + ZD, C + ZD + d.NVH, og.data(), ZD, A.data(), dt.data(),
                  gn.data(), true, d.eps);
      ms = std::min(ms, std::chrono::duration<double, std::milli>(hc::now() - t0).count());
    }
    double eo = 0, ro = 0, es = 0, rs = 0;
    for (size_t i = 0; i < oc.size(); i++) eo = std::max(eo, (double)std::fabs(oc[i] - og[i])), ro += (double)oc[i] * oc[i];
    for (size_t i = 0; i < Sc.size(); i++) es = std::max(es, (double)std::fabs(Sc[i] - Sg[i])), rs += (double)Sc[i] * Sc[i];
    ro = std::sqrt(ro / oc.size()), rs = std::sqrt(rs / Sc.size());
    const bool ok = ran && eo / ro < 1e-3 && es / rs < 1e-3;
    fail += !ok;
    printf("{\"gdn\":[%d,%d,%d],\"ran\":%s,\"out_err_rel\":%.2e,\"state_err_rel\":%.2e,\"ok\":%s,\"ms\":%.2f}\n", n, d.NVH, d.DK, ran ? "true" : "false",
           eo / ro, es / rs, ok ? "true" : "false", ms);
  }
  // ---- the decode encoder's fused hyper-connection pieces: the products' post steps against the plain products, the add and
  // the norm in one kernel, and the up product and the mix in one, against the two on their own (the same bits), in a serial and
  // a concurrent encoder
  for (int n : {1, 2, 3, 8})
  for (bool conc : {false, true}) {
    const int HC = 4, H = 1024, N = HC * H, LOW = 320;
    Weight dn, inj, up[2];
    off += make(reg + off, 8, LOW, N, rng, dn);
    off += make(reg + off, 8, HC, N, rng, inj);
    for (int b = 0; b < 2; b++) off += make(reg + off, b ? 4 : 8, N, LOW, rng, up[b]);
    std::vector<float> nw(N), hy0((size_t)n * N), blk((size_t)n * H), bias((size_t)n * H), ij((size_t)n * HC);
    for (auto& v : nw) v = 1.f + 0.1f * nd(rng);
    for (auto* a : {&hy0, &blk, &bias, &ij})
      for (auto& v : *a) v = nd(rng);
    g.dec_const_reset();
    const size_t nwc = g.dec_const(nw.data(), nw.size() * 4);
    bool ran = g.dec_begin_pass((size_t)64 << 20);
    auto put = [&](const std::vector<float>& v) {
      const size_t o = g.dec_alloc(v.size() * 4);
      std::memcpy(g.dec_ptr(o), v.data(), v.size() * 4);
      return o;
    };
    const size_t xh = g.dec_alloc((size_t)n * N * 2), y1 = g.dec_alloc((size_t)n * LOW * 4), y2 = g.dec_alloc((size_t)n * HC * 4),
                 lo = g.dec_alloc((size_t)n * LOW * 2), ig = g.dec_alloc((size_t)n * HC * 4);
    for (size_t i = 0; i < (size_t)n * N; i++) ((_Float16*)g.dec_ptr(xh))[i] = (_Float16)nd(rng);
    const size_t ob = put(blk), obi = put(bias), oi = put(ij);
    size_t hy[2][2], nf[2][2], nh[2][2];
    for (int b = 0; b < 2; b++)
      for (int f = 0; f < 2; f++) hy[b][f] = put(hy0), nf[b][f] = g.dec_alloc((size_t)n * N * 4), nh[b][f] = g.dec_alloc((size_t)n * N * 2);
    const size_t uf = g.dec_alloc((size_t)n * N * 4);
    size_t mh[2][2], mf[2][2];
    for (int b = 0; b < 2; b++)
      for (int f = 0; f < 2; f++) mh[b][f] = g.dec_alloc((size_t)n * H * 2), mf[b][f] = g.dec_alloc((size_t)n * H * 4);
    for (int b = 0; b < 2; b++) std::memset(g.dec_ptr(mf[b][1]), 0, (size_t)n * H * 4);
    ran = ran && g.dec_cb_open(conc);
    ran = ran && g.dec_mat(dn, LOW, n, xh, y1, LOW) && g.dec_mat(inj, HC, n, xh, y2, HC);
    ran = ran && g.dec_mat(dn, LOW, n, xh, lo, LOW, true, GpuHalf::POST_HC_LO, (float)HC) &&
          g.dec_mat(inj, HC, n, xh, ig, HC, true, GpuHalf::POST_HC_INJ, (float)HC);
    for (int b = 0; ran && b < 2; b++)
      for (int f = 0; f < 2; f++) {
        g.dec_hc_add(n, HC, H, hy[b][f], ob, H, oi, b ? obi : ~(size_t)0);
        if (!f) ran = ran && g.dec_mat(inj, HC, n, xh, y2, HC);  // (anything between them: the add on its own)
        g.dec_barrier();
        g.dec_hc_norm(n, HC, H, 1e-6f, hy[b][f], nwc, nf[b][f], nh[b][f]);
      }
    for (int b = 0; ran && b < 2; b++) {
      g.dec_barrier();
      ran = g.dec_mat(up[b], N, n, lo, uf, N);
      g.dec_barrier();
      g.dec_hc_mix(n, HC, H, nf[b][1], uf, N, mh[b][0], mf[b][0]);
      g.dec_hc_up_mix(up[b], n, HC, H, lo, nf[b][1], uf, mh[b][1], mf[b][1]);
    }
    ran = g.dec_cb_commit_wait() && ran;
    bool mixed = true;
    for (int b = 0; b < 2; b++) {
      const float* m = (const float*)g.dec_ptr(mf[b][1]);
      mixed = mixed && !std::memcmp(g.dec_ptr(mh[b][0]), g.dec_ptr(mh[b][1]), (size_t)n * H * 2) && !std::memcmp(g.dec_ptr(mf[b][0]), m, (size_t)n * H * 4) &&
              std::any_of(m, m + (size_t)n * H, [](float v) { return v != 0.f; });
    }
    double el = 0, ei = 0;
    for (int i = 0; i < n * LOW; i++) {
      const double v = (double)((float*)g.dec_ptr(y1))[i] / HC, r = v / (1 + std::exp(-v));
      el = worst(el, std::fabs(r - (double)((_Float16*)g.dec_ptr(lo))[i]) / (std::fabs(r) + 0.05));
    }
    for (int i = 0; i < n * HC; i++) ei = worst(ei, std::fabs(2 / (1 + std::exp(-(double)((float*)g.dec_ptr(y2))[i] / HC)) - (double)((float*)g.dec_ptr(ig))[i]));
    bool same = true, moved = std::memcmp(g.dec_ptr(hy[0][1]), hy0.data(), hy0.size() * 4) != 0;
    for (int b = 0; b < 2; b++)
      same = same && !std::memcmp(g.dec_ptr(hy[b][0]), g.dec_ptr(hy[b][1]), (size_t)n * N * 4) &&
             !std::memcmp(g.dec_ptr(nf[b][0]), g.dec_ptr(nf[b][1]), (size_t)n * N * 4) && !std::memcmp(g.dec_ptr(nh[b][0]), g.dec_ptr(nh[b][1]), (size_t)n * N * 2);
    double en = 0;  // the fused norm against fp64
    for (int s = 0; s < n * HC; s++) {
      double ss = 0;
      std::vector<double> v(H);
      for (int i = 0; i < H; i++) {
        v[i] = (double)hy0[(size_t)s * H + i] + (double)ij[s] * ((double)blk[(size_t)(s / HC) * H + i] + (double)bias[(size_t)(s / HC) * H + i]);
        ss += v[i] * v[i];
      }
      for (int i = 0; i < H; i++)
        en = worst(en, std::fabs(v[i] / std::sqrt(ss / H + 1e-6) * nw[(size_t)(s % HC) * H + i] - (double)((float*)g.dec_ptr(nf[1][1]))[(size_t)s * H + i]));
    }
    const bool ok = ran && same && mixed && moved && el < 1e-3 && ei < 1e-5 && en < 1e-4;
    fail += !ok;
    printf("{\"dec_hc\":%d,\"concurrent\":%s,\"ran\":%s,\"add_norm_identical\":%s,\"up_mix_identical\":%s,\"norm_err\":%.2e,\"lo_err\":%.2e,\"inj_err\":%.2e,\"ok\":%s}\n", n, conc ? "true" : "false", ran ? "true" : "false",
           same ? "true" : "false", mixed ? "true" : "false", en, el, ei, ok ? "true" : "false");
  }
  // ---- QSA attention in the decode encoder against the CPU path's arithmetic (Flash::qsa_kv, pool_key, qsa_select, qsa_head),
  // over the budget and within it, and a pass of n positions against n passes of one (the same bits)
  struct QCase {
    int HD, NQ, NKV, ROT, IXH, IXD, budget, ratio, ctx, pos;
  } qcases[] = {{256, 24, 2, 64, 4, 128, 2048, 16, 8192, 6010},  // 128 of 375 blocks
                {256, 24, 2, 64, 4, 128, 2048, 16, 8192, 2043},  // the budget is passed inside the pass
                {128, 6, 3, 64, 2, 64, 512, 8, 2048, 300},      // every key
                {64, 8, 2, 32, 1, 32, 400, 4, 1024, 480},        // most blocks taken, half the scores 0: ties to the earlier
                {32, 20, 1, 32, 2, 1024, 64, 4, 600, 590},      // up to the context's end
                {64, 8, 2, 32, 2, 32, 16, 4, 256, 0}};           // from the first position
  for (const QCase& q : qcases) {
    const int nmax = 8, qd = q.NQ * q.HD;
    const size_t ldp = (size_t)2 * qd + (size_t)2 * q.NKV * q.HD + (size_t)(q.IXH + 1) * q.IXD + 12;
    const float eps = 1e-6f;
    const size_t kvb = (size_t)q.NKV * q.ctx * q.HD * 2, ixb = (size_t)q.ctx * q.IXD * 2, ipb = (size_t)(q.ctx / q.ratio + 1) * q.IXD * 4;
    struct St {
      _Float16 *K, *V, *ixk;
      float* ixp;
    } st[3];  // the CPU's, the pass of n, the passes of one
    for (St& s : st) s.K = (_Float16*)region(kvb), s.V = (_Float16*)region(kvb), s.ixk = (_Float16*)region(ixb), s.ixp = (float*)region(ipb);
    std::vector<float> inv(q.ROT / 2), qn(q.HD), kn(q.HD), iqn(q.IXD), ikn(q.IXD), pj(nmax * ldp);
    for (int i = 0; i < q.ROT / 2; i++) inv[i] = 1.f / std::pow(1e6f, (float)(2 * i) / q.ROT);
    for (auto* a : {&qn, &kn, &iqn, &ikn})
      for (auto& v : *a) v = 1.f + 0.2f * nd(rng);
    for (auto& v : pj) v = 1.5f * nd(rng);
    auto rope = [&](float* v, int pos) {
      const int half = q.ROT / 2;
      for (int i = 0; i < half; i++) {
        const float ang = (float)pos * inv[i], cs = std::cos(ang), sn = std::sin(ang), a = v[i], b = v[i + half];
        v[i] = a * cs - b * sn, v[i + half] = b * cs + a * sn;
      }
    };
    auto norm = [&](const float* x, const float* w, int D, float* o) {
      double s = 0;
      for (int i = 0; i < D; i++) s += (double)x[i] * x[i];
      const float r = (float)(1.0 / std::sqrt(s / D + eps));
      for (int i = 0; i < D; i++) o[i] = x[i] * r * w[i];
    };
    auto pool_key = [&](St& s, int b) {
      std::vector<float> m(q.IXD);
      for (int i = 0; i < q.IXD; i++) {
        float a = 0;
        for (int r = 0; r < q.ratio; r++) a += (float)s.ixk[(size_t)(b * q.ratio + r) * q.IXD + i];
        m[i] = a / (float)q.ratio;
      }
      norm(m.data(), ikn.data(), q.IXD, s.ixp + (size_t)b * q.IXD);
      rope(s.ixp + (size_t)b * q.IXD, b * q.ratio);
    };
    St& C = st[0];  // the context before the pass
    for (size_t i = 0; i < (size_t)q.pos; i++) {
      for (int j = 0; j < q.NKV; j++)
        for (int d = 0; d < q.HD; d++) C.K[((size_t)j * q.ctx + i) * q.HD + d] = (_Float16)nd(rng), C.V[((size_t)j * q.ctx + i) * q.HD + d] = (_Float16)nd(rng);
      for (int d = 0; d < q.IXD; d++) C.ixk[i * q.IXD + d] = (_Float16)nd(rng);
    }
    for (int b = 0; b < q.pos / q.ratio; b++) pool_key(C, b);
    for (int k = 1; k < 3; k++)
      std::memcpy(st[k].K, C.K, kvb), std::memcpy(st[k].V, C.V, kvb), std::memcpy(st[k].ixk, C.ixk, ixb), std::memcpy(st[k].ixp, C.ixp, ipb);
    std::vector<float> ref((size_t)nmax * qd), sc;
    int nsel = 0;
    for (int i = 0; i < nmax; i++) {
      const int pos = q.pos + i, vis = pos + 1;
      const float *p = pj.data() + i * ldp, *kp = p + 2 * qd, *vp = kp + q.NKV * q.HD, *ip = vp + q.NKV * q.HD;
      std::vector<float> iq((size_t)q.IXH * q.IXD), t(q.HD);
      for (int h = 0; h < q.IXH; h++) norm(ip + h * q.IXD, iqn.data(), q.IXD, &iq[h * q.IXD]), rope(&iq[h * q.IXD], pos);
      for (int d = 0; d < q.IXD; d++) C.ixk[(size_t)pos * q.IXD + d] = (_Float16)ip[q.IXH * q.IXD + d];
      for (int j = 0; j < q.NKV; j++) {
        norm(kp + j * q.HD, kn.data(), q.HD, t.data()), rope(t.data(), pos);
        for (int d = 0; d < q.HD; d++) C.K[((size_t)j * q.ctx + pos) * q.HD + d] = (_Float16)t[d], C.V[((size_t)j * q.ctx + pos) * q.HD + d] = (_Float16)vp[j * q.HD + d];
      }
      if (vis % q.ratio == 0) pool_key(C, pos / q.ratio);
      std::vector<int> sel;
      if (vis <= q.budget) {
        for (int k = 0; k < vis; k++) sel.push_back(k);
      } else {
        const int nb = vis / q.ratio, kb = std::min(q.budget / q.ratio, nb);
        std::vector<std::pair<float, int>> o(nb);
        for (int b = 0; b < nb; b++) {
          float s = 0;
          for (int h = 0; h < q.IXH; h++) {
            float a = 0;
            for (int d = 0; d < q.IXD; d++) a += iq[h * q.IXD + d] * C.ixp[(size_t)b * q.IXD + d];
            s += std::max(a, 0.f);
          }
          o[b] = {-s, b};
        }
        std::sort(o.begin(), o.end());
        std::sort(o.begin(), o.begin() + kb, [](auto& a, auto& b) { return a.second < b.second; });
        for (int b = 0; b < kb; b++)
          for (int r = 0; r < q.ratio; r++) sel.push_back(o[b].second * q.ratio + r);
        for (int k = nb * q.ratio; k < vis; k++) sel.push_back(k);
      }
      nsel = (int)sel.size();
      for (int h = 0; h < q.NQ; h++) {
        std::vector<_Float16> q16(q.HD);
        norm(p + (size_t)2 * h * q.HD, qn.data(), q.HD, t.data()), rope(t.data(), pos);
        for (int d = 0; d < q.HD; d++) q16[d] = (_Float16)t[d];
        const size_t kv = (size_t)(h / (q.NQ / q.NKV)) * q.ctx * q.HD;
        gated_attn::head_f16(q16.data(), C.K + kv, C.V + kv, q.HD, nsel, [&](int k) { return sel[k]; }, p + (size_t)(2 * h + 1) * q.HD,
                             ref.data() + (size_t)i * qd + (size_t)h * q.HD, sc);
      }
    }
    g.dec_const_reset();
    g.dec_state_reset();
    GpuHalf::DecQsaCfg qc;
    qc.NQ = q.NQ, qc.NKV = q.NKV, qc.HD = q.HD, qc.ROT = q.ROT, qc.IXH = q.IXH, qc.IXD = q.IXD, qc.budget = q.budget, qc.ratio = q.ratio, qc.ctx = q.ctx;
    qc.ldp = (uint32_t)ldp, qc.eps = eps;
    qc.qn_coff = g.dec_const(qn.data(), qn.size() * 4), qc.kn_coff = g.dec_const(kn.data(), kn.size() * 4);
    qc.ixqn_coff = g.dec_const(iqn.data(), iqn.size() * 4), qc.ixkn_coff = g.dec_const(ikn.data(), ikn.size() * 4);
    double gpu_ms = 0;
    auto pass = [&](St& s, int i0, int n, _Float16* out, int layers = 1) -> bool {
      qc.n = n, qc.pos = q.pos + i0, qc.K = s.K, qc.V = s.V, qc.ixk = s.ixk, qc.ixp = s.ixp;
      const size_t half = q.ROT / 2, rows = n + qc.blocks();
      if (!g.dec_begin_pass(n * ldp * 4 + rows * q.ROT * 4 + (size_t)n * qd * 2 + qc.scratch_bytes() + 65536)) return false;
      qc.pj_off = g.dec_alloc(n * ldp * 4), qc.rope_off = g.dec_alloc(rows * q.ROT * 4), qc.brope_off = qc.rope_off + (size_t)n * q.ROT * 4;
      qc.out_h_off = g.dec_alloc((size_t)n * qd * 2), qc.scratch_off = g.dec_alloc(qc.scratch_bytes()), qc.scratch_end = qc.scratch_off + qc.scratch_bytes();
      std::memcpy(g.dec_ptr(qc.pj_off), pj.data() + i0 * ldp, n * ldp * 4);
      float* t = (float*)g.dec_ptr(qc.rope_off);
      for (size_t r = 0; r < rows; r++, t += 2 * half) {
        const int p = r < (size_t)n ? qc.pos + (int)r : (qc.pos / q.ratio + (int)r - n) * q.ratio;
        for (size_t i = 0; i < half; i++) t[i] = std::cos((float)p * inv[i]), t[half + i] = std::sin((float)p * inv[i]);
      }
      const double g0 = g.dec_gpu_ms;
      bool ran = g.dec_cb_open();
      for (int l = 0; l < layers; l++) ran = ran && g.dec_qsa(qc);
      if (!g.dec_cb_commit_wait() || !ran) return false;
      gpu_ms = (g.dec_gpu_ms - g0) / layers;
      std::memcpy(out, g.dec_ptr(qc.out_h_off), (size_t)n * qd * 2);
      return true;
    };
    std::vector<_Float16> o8((size_t)nmax * qd), o1((size_t)nmax * qd), o3((size_t)3 * qd);
    bool ran = pass(st[1], 0, nmax, o8.data());
    double ms8 = 1e30, ms1 = 1e30;
    for (int i = 0; ran && i < nmax; i++) ran = pass(st[2], i, 1, o1.data() + (size_t)i * qd);
    auto same_st = [&]() {
      return !std::memcmp(st[1].K, st[2].K, kvb) && !std::memcmp(st[1].V, st[2].V, kvb) && !std::memcmp(st[1].ixk, st[2].ixk, ixb) && !std::memcmp(st[1].ixp, st[2].ixp, ipb);
    };
    bool same = ran && !std::memcmp(o8.data(), o1.data(), o8.size() * 2) && same_st();
    for (int r = 0; ran && r < reps; r++) {  // a pass again over its own cache rows; timed per layer, ten in a command buffer
      ran = pass(st[2], 0, 1, o1.data(), 10), ms1 = std::min(ms1, gpu_ms);
      ran = ran && pass(st[1], 0, nmax, o8.data(), 10), ms8 = std::min(ms8, gpu_ms);
    }
    ran = ran && pass(st[1], 0, 3, o3.data());
    same = same && !std::memcmp(o8.data(), o1.data(), o8.size() * 2) && !std::memcmp(o3.data(), o1.data(), o3.size() * 2) && same_st();
    double emax = 0, rms = 0, ek = 0;
    for (size_t i = 0; i < ref.size(); i++) emax = worst(emax, std::fabs((double)ref[i] - (double)o8[i])), rms += (double)ref[i] * ref[i];
    rms = std::sqrt(rms / ref.size());
    for (size_t i = 0; i < kvb / 2; i++) ek = worst(worst(ek, std::fabs((double)C.K[i] - (double)st[1].K[i])), std::fabs((double)C.V[i] - (double)st[1].V[i]));
    for (size_t i = 0; i < ixb / 2; i++) ek = worst(ek, std::fabs((double)C.ixk[i] - (double)st[1].ixk[i]));
    for (size_t i = 0; i < ipb / 4; i++) ek = worst(ek, std::fabs((double)C.ixp[i] - (double)st[1].ixp[i]));
    const bool ok = ran && same && emax / rms < 5e-3 && ek < 5e-3;
    fail += !ok;
    printf("{\"dec_qsa\":[%d,%d,%d,%d],\"keys\":%d,\"ran\":%s,\"err_rel\":%.2e,\"cache_err\":%.2e,\"n8_n3_n1_identical\":%s,\"ok\":%s,\"gpu_ms_n1\":%.3f,\"gpu_ms_n8\":%.3f}\n",
           q.HD, q.NQ, q.NKV, q.pos, nsel, ran ? "true" : "false", emax / rms, ek, same ? "true" : "false", ok ? "true" : "false", ms1, ms8);
    g.dec_state_reset();
    for (St& s : st) munmap(s.K, kvb), munmap(s.V, kvb), munmap(s.ixk, ixb), munmap(s.ixp, ipb);
  }
  // ---- the routing on the GPU: the coarse tier of a 2-plane store (ranks from prog_fine on), left-out picks, the released
  // picks and weights, and the stop at an expert that is not held as it is needed
  for (Weight::Kind kind : {Weight::AFF4, Weight::NVFP4, Weight::MXFP4})
    for (int n : {1, 2, 8}) {
      const int H = 512, I = 256, NE = 48, K = 6, PF = 2;
      off = (off + 16383) & ~size_t(16383);
      uint8_t* slab = reg + off;
      std::vector<std::array<Weight, 3>> ex(NE);
      size_t rec = 0;
      for (int e = 0; e < NE; e++) {
        size_t o = (size_t)e * rec;
        o += make_kind(slab + o, kind, I, H, rng, ex[e][0]);
        o += make_kind(slab + o, kind, I, H, rng, ex[e][1]);
        o += make_kind(slab + o, kind, H, I, rng, ex[e][2]);
        rec = o - (size_t)e * rec;
      }
      off += (size_t)NE * rec;
      Weight sg, su, sd;
      off += make(reg + off, 8, I, H, rng, sg);
      off += make(reg + off, 8, I, H, rng, su);
      off += make(reg + off, 8, H, I, rng, sd);
      std::vector<float> lg((size_t)n * (NE + 1)), x((size_t)n * H);
      for (auto& v : lg) v = 2.f * nd(rng);
      if (n > 1)  // shared picks: jobs of several positions, and experts whose rank differs between them
        for (int i = 1; i < n; i++)
          for (int e = 0; e < NE; e++) lg[(size_t)i * (NE + 1) + e] = lg[e] + 0.7f * nd(rng);
      for (auto& v : x) v = (kind == Weight::MXFP4 ? 0.05f : 1.f) * nd(rng);  // (its scales are large: gate x up must fit a half)
      std::vector<int> pk((size_t)n * K), rank(NE, K);  // best rank over the pass
      std::vector<double> pw((size_t)n * K);
      for (int i = 0; i < n; i++) {
        const float* l = lg.data() + (size_t)i * (NE + 1);
        std::vector<int> o(NE);
        for (int e = 0; e < NE; e++) o[e] = e;
        std::sort(o.begin(), o.end(), [&](int a, int b) { return l[a] > l[b]; });
        double t = 0;
        for (int j = 0; j < K; j++) t += std::exp((double)l[o[j]]);
        for (int j = 0; j < K; j++) pk[i * K + j] = o[j], pw[i * K + j] = std::exp((double)l[o[j]]) / t, rank[o[j]] = std::min(rank[o[j]], j);
      }
      int top = pk[0], low = -1;  // an expert that needs both planes, one that does not
      for (int e = 0; e < NE; e++)
        if (rank[e] >= PF && rank[e] < K) low = e;
      // full: every record whole. coarse: Plane 0 only where that is enough. drop: `low` not held, left out by fast mode's rule.
      // top_coarse, exact_coarse, missing: the pass must stop
      const char* names[] = {"exact", "full", "coarse", "drop", "top_coarse", "exact_coarse", "missing"};
      for (int t = 0; t < 7; t++) {
        const int pf = t == 0 || t == 5 || t == 6 ? 0 : PF;
        std::vector<int32_t> tab(NE);
        for (int e = 0; e < NE; e++) tab[e] = e | (t == 2 && rank[e] >= PF ? GpuHalf::SLOT_COARSE : 0);
        if (t == 3) tab[low] = -1;
        if (t == 4 || t == 5) tab[top] |= GpuHalf::SLOT_COARSE;
        if (t == 6) tab[top] = -1;
        const size_t sb = GpuHalf::dec_route_scratch(n, H, NE, K, I, I, 0);
        bool ran = g.dec_begin_pass(sb + ((size_t)4 << 20));
        const size_t ol = g.dec_alloc(lg.size() * 4), ox = g.dec_alloc(x.size() * 2), oy = g.dec_alloc(x.size() * 4), op = g.dec_alloc((size_t)n * K * 12),
                     os = g.dec_alloc(sb);
        std::memcpy(g.dec_ptr(ol), lg.data(), lg.size() * 4);
        for (size_t i = 0; i < x.size(); i++) ((_Float16*)g.dec_ptr(ox))[i] = (_Float16)x[i];
        GpuHalf::DecRouteCfg c{};
        c.layer = 6, c.W = n, c.H = H, c.NE = NE, c.K = K, c.I = I, c.SI = I, c.k_base = K, c.renorm = true, c.sh_scalar_gate = true;
        c.approx_on = pf > 0, c.read_w = 1.f, c.read_mass = 1e9f, c.gate_keep = 1, c.prog_fine = pf;
        c.exp_fmt = kind == Weight::AFF4 ? 4 : kind == Weight::NVFP4 ? 14 : 24, c.exp_fmt_coarse = kind == Weight::AFF4 ? 2 : kind == Weight::NVFP4 ? 12 : 22;
        c.exp_gmul = ex[0][0].gmul, c.slab_base = slab, c.slab_bytes = (size_t)NE * rec, c.rec_bytes = rec;
        auto at = [&](const void* p) { return p ? (size_t)((const uint8_t*)p - slab) : (size_t)0; };
        c.gu_c = at(ex[0][0].c), c.gu_s = at(ex[0][0].s), c.gu_b = at(ex[0][0].b), c.up_c = at(ex[0][1].c), c.up_s = at(ex[0][1].s), c.up_b = at(ex[0][1].b);
        c.dn_c = at(ex[0][2].c), c.dn_s = at(ex[0][2].s), c.dn_b = at(ex[0][2].b);
        c.slot_tab = tab.data(), c.rlog_f_off = ol, c.x_h_off = ox, c.y_f_off = oy, c.picked_out_off = op, c.scratch_off = os, c.scratch_end = os + sb;
        c.sg = &sg, c.su = &su, c.sd = &sd;
        ran = ran && g.dec_cb_open() && g.dec_route_moe(c);
        ran = g.dec_cb_commit_wait() && ran;
        const uint32_t ab = g.dec_abort_flag();
        bool ok = ran && ab == (t >= 4 ? 7u : 0u);
        double err = 0;
        if (ok && t < 4) {
          const int32_t* p = (const int32_t*)g.dec_ptr(op);
          const float* rw = (const float*)(p + n * K);
          for (int r = 0; r < n * K; r++)
            ok = ok && p[2 * n * K + r] == pk[r] && p[r] == (tab[pk[r]] < 0 ? -1 : pk[r]) && std::fabs(rw[r] - pw[r]) < 1e-5;
          double emax = 0, rms = 0;
          int cnt = 0;
          auto mlp = [&](const Weight& G, const Weight& U, const Weight& D, const float* xi, double w, std::vector<double>& out) {
            std::vector<double> act(I);
            for (int r = 0; r < I; r++) {
              double a = 0, b = 0;
              for (int k = 0; k < H; k++) a += wv(G, r, k) * (double)(_Float16)xi[k], b += wv(U, r, k) * (double)(_Float16)xi[k];
              act[r] = a / (1 + std::exp(-a)) * b;
            }
            for (int r = 0; r < H; r += 13)
              for (int k = 0; k < I; k++) out[r] += w * wv(D, r, k) * act[k];
          };
          for (int i = 0; i < n; i++) {
            std::vector<double> o(H, 0);
            const float* xi = x.data() + (size_t)i * H;
            for (int j = 0; j < K; j++) {
              const int e = pk[i * K + j];
              if (tab[e] < 0) continue;
              std::array<Weight, 3> w = ex[e];
              if (pf && rank[e] >= pf)
                for (Weight& m : w) m.kind = Weight::msb2_of(m.kind);
              mlp(w[0], w[1], w[2], xi, pw[i * K + j], o);
            }
            mlp(sg, su, sd, xi, 1 / (1 + std::exp(-(double)lg[(size_t)i * (NE + 1) + NE])), o);
            for (int r = 0; r < H; r += 13)
              emax = worst(emax, std::fabs(o[r] - ((const float*)g.dec_ptr(oy))[(size_t)i * H + r])), rms += o[r] * o[r], cnt++;
          }
          err = emax / std::sqrt(rms / cnt);
          ok = ok && err < 1e-2;
        }
        fail += !ok;
        printf("{\"dec_route\":\"%s\",\"kind\":%d,\"n\":%d,\"ran\":%s,\"stop\":%u,\"err_rel\":%.2e,\"ok\":%s}\n", names[t], (int)kind, n, ran ? "true" : "false", ab, err,
               ok ? "true" : "false");
      }
    }
  // ---- Inkling's block (dec_ink_*): against fp64 references of its CPU path (inkling2_loop.cpp), eight positions in one pass
  // and one at a time: the same bits
  {
    struct Err {  // the largest error relative to the outputs' rms
      double e = 0, s = 0;
      size_t n = 0;
      void add(double ref, double got) { e = worst(e, std::fabs(ref - got)), s += ref * ref, n++; }
      double rel() const { return e / std::max(std::sqrt(s / std::max<size_t>(n, 1)), 1e-12); }
    };
    auto put = [&](const std::vector<float>& v) {
      const size_t o = g.dec_alloc(v.size() * 4);
      std::memcpy(g.dec_ptr(o), v.data(), v.size() * 4);
      return o;
    };
    auto rnd = [&](size_t n, float a, float mean = 0.f) {
      std::vector<float> v(n);
      for (float& x : v) x = mean + a * nd(rng);
      return v;
    };
    auto get = [&](size_t o, size_t n) { return std::vector<float>((const float*)g.dec_ptr(o), (const float*)g.dec_ptr(o) + n); };
    const size_t NONE = GpuHalf::DEC_NONE;
    if (!g.dec_ink_ready()) printf("{\"dec_ink\":\"kernels unavailable\",\"ok\":false}\n"), fail++;

    // MXFP8 products (the hmv kernels): every position count's kernel, a tail (K % 512), an odd row count, y in half
    for (auto [R, K] : {std::pair<int, int>{2048, 2048}, {514, 640}, {2304, 1152}})
      for (int n : {1, 2, 3, 8}) {
        Weight w;
        off += make_kind(reg + off, Weight::MXFP8, R, K, rng, w);
        const auto x = rnd((size_t)n * K, 1.f);
        bool ran = !g.holds(w) && g.dec_supports(w) && g.dec_begin_pass((size_t)16 << 20);
        const size_t ox = g.dec_alloc((size_t)n * K * 2), oy = g.dec_alloc((size_t)n * R * 4), oh = g.dec_alloc((size_t)n * R * 2);
        for (size_t i = 0; i < x.size(); i++) ((_Float16*)g.dec_ptr(ox))[i] = (_Float16)x[i];
        ran = ran && g.dec_cb_open() && g.dec_mat(w, R, n, ox, oy, (uint32_t)R) && g.dec_mat(w, R, n, ox, oh, (uint32_t)R, true, GpuHalf::POST_HALF);
        ran = g.dec_cb_commit_wait() && ran;
        Err e;
        bool half = true;
        for (int q = 0; q < n; q++)
          for (int r = 0; r < R; r += (r + 7 < R ? 7 : 1)) {
            double ref = 0;
            for (int k = 0; k < K; k++) ref += wv(w, r, k) * (double)(_Float16)x[(size_t)q * K + k];
            const float y = ((const float*)g.dec_ptr(oy))[(size_t)q * R + r];
            e.add(ref, y);
            half = half && std::fabs((float)((const _Float16*)g.dec_ptr(oh))[(size_t)q * R + r] - y) <= 1e-3f * std::fabs(y) + 1e-6f;
          }
        const bool ok = ran && half && e.rel() < 3e-3;
        fail += !ok;
        printf("{\"dec_mxfp8\":[%d,%d,%d],\"err_rel\":%.2e,\"half\":%s,\"ok\":%s}\n", R, K, n, e.rel(), half ? "true" : "false", ok ? "true" : "false");
      }

    auto rms = [](const float* x, const float* w, int H, double eps, std::vector<double>& o) {
      double t = 0;
      for (int k = 0; k < H; k++) t += (double)x[k] * x[k];
      const double r = 1.0 / std::sqrt(t / H + eps);
      o.resize(H);
      for (int k = 0; k < H; k++) o[k] = x[k] * r * (w ? w[k] : 1.f);
    };
    for (int H : {2304, 128, 200}) {  // (200: not a multiple of a threadgroup's 128)
      const int n = 8, m = 3, ns = 5, NB = 7, Q = 4, SC = 4;
      const float eps = 1e-6f;
      const auto x = rnd((size_t)n * m * H, 1.7f), nw = rnd((size_t)m * H, 0.2f, 1.f), src = rnd((size_t)n * NB * H, 1.f), dq = rnd((size_t)Q * H, 0.4f);
      const auto msg = rnd((size_t)n * m * H, 1.f), f = rnd((size_t)m * n * H, 1.5f), gn = rnd((size_t)m * n * H, 30.f);  // (gains far past tanh's range)
      const auto cw = rnd((size_t)H * SC, 0.5f), st0 = rnd((size_t)(SC - 1) * H, 1.f), cx = rnd((size_t)n * H, 1.f), add = rnd((size_t)n * H, 1.f);
      g.dec_const_reset();
      const size_t cnw = g.dec_const(nw.data(), nw.size() * 4), cdq = g.dec_const(dq.data(), dq.size() * 4), ccw = g.dec_const(cw.data(), cw.size() * 4);
      struct Out {
        std::vector<float> nf, nh, d, gt, c, st;
      };
      // positions [i0, i0 + k) in one pass, their convolution behind st
      auto pass = [&](int i0, int k, const std::vector<float>& st, Out& o) {
        auto cut = [&](const std::vector<float>& v, size_t row) { return std::vector<float>(v.begin() + i0 * row, v.begin() + (i0 + k) * row); };
        auto cut_m = [&](const std::vector<float>& v) {  // [m][n][H]
          std::vector<float> r;
          for (int j = 0; j < m; j++) r.insert(r.end(), v.begin() + (size_t)(j * n + i0) * H, v.begin() + (size_t)(j * n + i0 + k) * H);
          return r;
        };
        if (!g.dec_begin_pass((size_t)16 << 20)) return false;
        const size_t ox = put(cut(x, (size_t)m * H)), os = put(cut(src, (size_t)NB * H)), om = put(cut(msg, (size_t)m * H)), of = put(cut_m(f)), og = put(cut_m(gn));
        const size_t oc = put(cut(cx, H)), oa = put(cut(add, H)), osi = put(st), oso = put(std::vector<float>(st.size(), 0.f));
        const size_t ynf = g.dec_alloc((size_t)k * m * H * 4), ynh = g.dec_alloc((size_t)k * m * H * 2), yd = g.dec_alloc((size_t)k * Q * H * 4);
        const size_t yg = g.dec_alloc((size_t)k * m * H * 4), yc = g.dec_alloc((size_t)k * H * 4);
        if (!g.dec_cb_open()) return false;
        GpuHalf::DecNormCfg c;
        c.n = k, c.m = m, c.H = H, c.eps = eps, c.x_off = ox, c.w_coff = cnw, c.ldw = (uint32_t)H, c.y_f_off = ynf, c.y_h_off = ynh;
        c.ldx_i = (uint32_t)(m * H), c.ldx_j = (uint32_t)H, c.ldy_i = (uint32_t)H, c.ldy_j = (uint32_t)(k * H);  // (out [m][n][H])
        g.dec_ink_norm(c);
        bool ran = g.dec_ink_depth_attn(k, Q, H, ns, os + (size_t)H * 4, (uint32_t)(NB * H), cdq, yd);  // (sources 1 .. ns)
        g.dec_ink_gate(k, m, H, ox, (uint32_t)(m * H), (uint32_t)H, om, (uint32_t)(m * H), (uint32_t)H, of, og, yg);
        g.dec_ink_sconv(k, H, SC, oc, ccw, osi, oso, oa, yc);
        ran = g.dec_cb_commit_wait() && ran;
        o.nf = get(ynf, (size_t)k * m * H), o.d = get(yd, (size_t)k * Q * H), o.gt = get(yg, (size_t)k * m * H), o.c = get(yc, (size_t)k * H), o.st = get(oso, st.size());
        o.nh.resize(o.nf.size());
        for (size_t i = 0; i < o.nh.size(); i++) o.nh[i] = (float)((const _Float16*)g.dec_ptr(ynh))[i];
        return ran;
      };
      Out a, b;
      bool ran = pass(0, n, st0, a), same = ran;
      std::vector<float> st = st0;
      for (int i = 0; ran && i < n; i++) {
        ran = pass(i, 1, st, b);
        st = b.st;
        for (int j = 0; j < m; j++) same = same && !std::memcmp(&a.nf[(size_t)(j * n + i) * H], &b.nf[(size_t)j * H], (size_t)H * 4) &&
                                           !std::memcmp(&a.nh[(size_t)(j * n + i) * H], &b.nh[(size_t)j * H], (size_t)H * 4);
        same = same && !std::memcmp(&a.d[(size_t)i * Q * H], b.d.data(), (size_t)Q * H * 4) && !std::memcmp(&a.gt[(size_t)i * m * H], b.gt.data(), (size_t)m * H * 4) &&
               !std::memcmp(&a.c[(size_t)i * H], b.c.data(), (size_t)H * 4);
      }
      same = same && !std::memcmp(st.data(), a.st.data(), st.size() * 4);
      Err en, eh, ed, eg, ec, es;
      std::vector<double> o;
      for (int i = 0; ran && i < n; i++) {
        for (int j = 0; j < m; j++) {
          rms(&x[(size_t)(i * m + j) * H], &nw[(size_t)j * H], H, eps, o);
          for (int k = 0; k < H; k++) {
            en.add(o[k], a.nf[(size_t)(j * n + i) * H + k]), eh.add(o[k], a.nh[(size_t)(j * n + i) * H + k]);
            const size_t at = (size_t)(i * m + j) * H + k, fa = (size_t)(j * n + i) * H + k;
            eg.add((1 - std::tanh((double)f[fa])) * x[at] + std::tanh((double)gn[fa]) * msg[at], a.gt[at]);
          }
        }
        for (int q = 0; q < Q; q++) {
          double w[16], mx = -1e300, z = 0;
          for (int t = 0; t < ns; t++) {
            w[t] = 0;
            for (int k = 0; k < H; k++) w[t] += (double)src[((size_t)i * NB + 1 + t) * H + k] * dq[(size_t)q * H + k];
            mx = std::max(mx, w[t] /= std::sqrt((double)H));
          }
          for (int t = 0; t < ns; t++) z += (w[t] = std::exp(w[t] - mx));
          for (int k = 0; k < H; k++) {
            double y = 0;
            for (int t = 0; t < ns; t++) y += w[t] / z * src[((size_t)i * NB + 1 + t) * H + k];
            ed.add(y, a.d[((size_t)i * Q + q) * H + k]);
          }
        }
        for (int k = 0; k < H; k++) {
          double y = cx[(size_t)i * H + k];
          for (int t = 0; t < SC; t++) {
            const int p = i - (SC - 1) + t;
            y += (double)cw[(size_t)k * SC + t] * (p >= 0 ? cx[(size_t)p * H + k] : st0[(size_t)(SC - 1 + p) * H + k]);
          }
          ec.add(y / std::sqrt(SC + 1.0) + add[(size_t)i * H + k], a.c[(size_t)i * H + k]);
        }
      }
      for (int r = 0; r < SC - 1; r++)
        for (int k = 0; k < H; k++) es.add(cx[(size_t)(n - (SC - 1) + r) * H + k], a.st[(size_t)r * H + k]);
      const bool ok = ran && same && en.rel() < 1e-5 && eh.rel() < 3e-3 && ed.rel() < 1e-5 && eg.rel() < 1e-5 && ec.rel() < 1e-5 && es.rel() == 0;
      fail += !ok;
      printf("{\"dec_ink_block\":%d,\"ran\":%s,\"norm\":%.1e,\"norm_half\":%.1e,\"depth_attn\":%.1e,\"gate\":%.1e,\"sconv\":%.1e,\"n8_n1_identical\":%s,\"ok\":%s}\n", H,
             ran ? "true" : "false", en.rel(), eh.rel(), ed.rel(), eg.rel(), ec.rel(), same ? "true" : "false", ok ? "true" : "false");
    }

    // the attention: sliding (the first tokens, the window filling, the ring wrapped) and global with the dynamic convolution,
    // the length scaling and more than one part; the last two the tiny model's sizes
    struct IA {
      int NH, NKV, HD, DREL, REXT, win, cap, pos;
    } ias[] = {{24, 8, 128, 16, 1024, 1024, 1031, 0},   {24, 8, 128, 16, 1024, 1024, 1031, 1020}, {24, 8, 128, 16, 1024, 1024, 1031, 4120},
               {24, 8, 128, 16, 1024, 0, 512, 250},     {24, 8, 128, 16, 1024, 0, 8192, 1500},    {4, 2, 32, 8, 16, 16, 23, 37},
               {4, 2, 32, 8, 16, 0, 64, 20}};
    for (const IA& t : ias) {
      const int n = 8, SC = 4, QD = t.NH * t.HD, KVD = t.NKV * t.HD, RD = t.NH * t.DREL, rep = t.NH / t.NKV;
      const bool dyn = t.win == 0;
      const float eps = 1e-6f, qkc = 6.f, relc = 2.f;
      const size_t kvb = ((size_t)KVD * t.cap * 2 + 16383) & ~size_t(16383);
      _Float16 *K[2], *V[2];
      for (int a = 0; a < 2; a++) K[a] = (_Float16*)region(kvb), V[a] = (_Float16*)region(kvb);
      const int t00 = t.win ? std::max(0, t.pos - t.win + 1) : 0;
      for (int p = t00; p < t.pos; p++)
        for (int j = 0; j < t.NKV; j++)
          for (int d = 0; d < t.HD; d++) {
            const size_t at = ((size_t)j * t.cap + (t.win ? p % t.cap : p)) * t.HD + d;
            K[0][at] = K[1][at] = (_Float16)(0.5f * nd(rng)), V[0][at] = V[1][at] = (_Float16)nd(rng);
          }
      std::vector<double> RK((size_t)KVD * t.cap), RV(RK.size());  // the reference's caches
      for (size_t i = 0; i < RK.size(); i++) RK[i] = K[0][i], RV[i] = V[0][i];
      const auto q = rnd((size_t)n * QD, 1.f), gt = rnd((size_t)n * QD, 1.f), k = rnd((size_t)n * KVD, 1.f), v = rnd((size_t)n * KVD, 1.f), r = rnd((size_t)n * RD, 1.f);
      const auto sink = rnd((size_t)n * t.NH, 1.f), dk = rnd((size_t)n * t.NKV * SC, 0.3f), dv = rnd((size_t)n * t.NKV * SC, 0.3f);
      const auto kw = rnd((size_t)KVD * SC, 0.4f), vw = rnd((size_t)KVD * SC, 0.4f), qcl = rnd(QD, 0.2f, 1.f), rcl = rnd(RD, 0.2f, 1.f), rel = rnd((size_t)t.DREL * t.REXT, 0.8f);
      const auto ks0 = rnd((size_t)(SC - 1) * KVD, 1.f), vs0 = rnd((size_t)(SC - 1) * KVD, 1.f);
      float tau[8];
      for (int i = 0; i < n; i++) tau[i] = dyn ? 1.f + 0.1f * std::log(std::max((t.pos + i + 1.f) / 16.f, 1.f)) : 1.f;
      g.dec_const_reset();
      g.dec_state_reset();
      GpuHalf::DecInkAttnCfg c;
      c.NH = t.NH, c.NKV = t.NKV, c.HD = t.HD, c.DREL = t.DREL, c.REXT = t.REXT, c.SC = SC, c.win = t.win, c.cap = t.cap, c.eps = eps, c.qkclip = qkc, c.relclip = relc;
      c.kw_coff = g.dec_const(kw.data(), kw.size() * 4), c.vw_coff = g.dec_const(vw.data(), vw.size() * 4), c.qclip_coff = g.dec_const(qcl.data(), qcl.size() * 4);
      c.rclip_coff = g.dec_const(rcl.data(), rcl.size() * 4), c.rel_coff = g.dec_const(rel.data(), rel.size() * 4);
      double gms = 0;
      auto pass = [&](int a, int i0, int m, std::vector<float>& ks, std::vector<float>& vs, _Float16* out, int layers = 1) {
        auto cut = [&](const std::vector<float>& x) { const size_t w = x.size() / n; return put(std::vector<float>(x.begin() + i0 * w, x.begin() + (i0 + m) * w)); };
        c.n = m, c.pos = t.pos + i0, c.K = K[a], c.V = V[a];
        for (int i = 0; i < m; i++) c.tau[i] = tau[i0 + i];
        if (!g.dec_begin_pass(((size_t)8 << 20) + c.scratch_bytes())) return false;
        c.q_off = cut(q), c.k_off = cut(k), c.v_off = cut(v), c.r_off = cut(r), c.g_off = cut(gt), c.sink_off = cut(sink);
        c.dk_off = dyn ? cut(dk) : NONE, c.dv_off = dyn ? cut(dv) : NONE;
        c.kst_in = put(ks), c.vst_in = put(vs), c.kst_out = put(ks), c.vst_out = put(vs);
        c.out_h_off = g.dec_alloc((size_t)m * QD * 2), c.scratch_off = g.dec_alloc(c.scratch_bytes()), c.scratch_end = c.scratch_off + c.scratch_bytes();
        const double g0 = g.dec_gpu_ms;
        bool ran = g.dec_cb_open();
        for (int l = 0; l < layers; l++) ran = ran && g.dec_ink_attn(c);
        ran = g.dec_cb_commit_wait() && ran;
        gms = (g.dec_gpu_ms - g0) / layers;
        ks = get(c.kst_out, ks.size()), vs = get(c.vst_out, vs.size());
        std::memcpy(out, g.dec_ptr(c.out_h_off), (size_t)m * QD * 2);
        return ran;
      };
      std::vector<_Float16> o8((size_t)n * QD), o1((size_t)n * QD);
      std::vector<float> ks8 = ks0, vs8 = vs0, ks1 = ks0, vs1 = vs0;
      bool ran = pass(0, 0, n, ks8, vs8, o8.data());
      for (int i = 0; ran && i < n; i++) ran = pass(1, i, 1, ks1, vs1, o1.data() + (size_t)i * QD);
      const bool same = ran && !std::memcmp(o8.data(), o1.data(), o8.size() * 2) && ks8 == ks1 && vs8 == vs1 && !std::memcmp(K[0], K[1], kvb) && !std::memcmp(V[0], V[1], kvb);
      double ms1 = 1e30, ms8 = 1e30;  // timed per layer, ten in a command buffer, over the last position's / the pass's own cache rows
      for (int q = 0; ran && q < reps; q++) {
        std::vector<_Float16> o((size_t)n * QD);
        std::vector<float> a = ks0, b = vs0;
        ran = pass(1, n - 1, 1, a, b, o.data(), 10), ms1 = std::min(ms1, gms);
        a = ks0, b = vs0;
        ran = ran && pass(1, 0, n, a, b, o.data(), 10), ms8 = std::min(ms8, gms);
      }
      // the reference, position by position
      Err eo, ek;
      for (int i = 0; ran && i < n; i++) {
        const int pos = t.pos + i, t0 = t.win ? std::max(0, pos - t.win + 1) : 0;
        auto slot = [&](int p) { return (size_t)(t.win ? p % t.cap : p); };
        for (int j = 0; j < t.NKV; j++) {
          std::vector<double> y[2];
          for (int b = 0; b < 2; b++) {
            const auto &x = b ? v : k, &s0 = b ? vs0 : ks0, &w = b ? vw : kw, &dd = b ? dv : dk;
            double ss = 0;
            y[b].resize(t.HD);
            for (int d = 0; d < t.HD; d++) {
              const int ch = j * t.HD + d;
              double a = x[(size_t)i * KVD + ch];
              for (int lag = 0; lag < SC; lag++) {
                const double h = i - lag >= 0 ? x[(size_t)(i - lag) * KVD + ch] : s0[(size_t)(SC - 1 + i - lag) * KVD + ch];
                a += (dyn ? (double)w[(size_t)lag * KVD + ch] + dd[((size_t)i * t.NKV + j) * SC + lag] : (double)w[(size_t)ch * SC + SC - 1 - lag]) * h;
              }
              y[b][d] = a / std::sqrt(dyn ? 2.0 * SC + 1 : SC + 1.0);
              ss += y[b][d] * y[b][d];
            }
            const double f = b ? 1 / std::sqrt(ss / t.HD + eps) : std::min(qkc / (std::sqrt(ss) + 1e-6), 1.0);
            for (int d = 0; d < t.HD; d++) {
              const size_t at = ((size_t)j * t.cap + slot(pos)) * t.HD + d;
              (b ? RV : RK)[at] = y[b][d] * f;
              ek.add(y[b][d] * f, (double)(b ? V : K)[0][at]);
            }
          }
        }
        for (int h = 0; h < t.NH; h++) {
          auto clip = [&](const float* x, const float* s, int D, double thr) {
            std::vector<double> y(D);
            double ss = 0;
            for (int d = 0; d < D; d++) y[d] = (double)x[d] * s[d], ss += y[d] * y[d];
            for (double& a : y) a *= std::min(thr / (std::sqrt(ss) + 1e-6), 1.0) * tau[i];
            return y;
          };
          const auto qh = clip(&q[(size_t)i * QD + h * t.HD], &qcl[h * t.HD], t.HD, qkc), rh = clip(&r[(size_t)i * RD + h * t.DREL], &rcl[h * t.DREL], t.DREL, relc);
          std::vector<double> sc;
          double mx = sink[(size_t)i * t.NH + h], z = 0;
          for (int p = t0; p <= pos; p++) {
            double s = 0;
            for (int d = 0; d < t.HD; d++) s += qh[d] * RK[((size_t)(h / rep) * t.cap + slot(p)) * t.HD + d];
            s /= std::sqrt((double)t.HD);
            if (pos - p < t.REXT)
              for (int d = 0; d < t.DREL; d++) s += rh[d] * rel[(size_t)d * t.REXT + pos - p];
            sc.push_back(s), mx = std::max(mx, s);
          }
          z = std::exp(sink[(size_t)i * t.NH + h] - mx);
          for (double& s : sc) z += (s = std::exp(s - mx));
          for (int d = 0; d < t.HD; d++) {
            double y = 0;
            for (int p = t0; p <= pos; p++) y += sc[p - t0] / z * RV[((size_t)(h / rep) * t.cap + slot(p)) * t.HD + d];
            const size_t at = (size_t)i * QD + h * t.HD + d;
            eo.add(y / (1 + std::exp(-(double)gt[at])), (double)o8[at]);
          }
        }
      }
      const bool ok = ran && same && eo.rel() < 5e-3 && ek.rel() < 3e-3;
      fail += !ok;
      printf("{\"dec_ink_attn\":[%d,%d,%d],\"win\":%d,\"pos\":%d,\"ran\":%s,\"err_rel\":%.2e,\"cache_err\":%.2e,\"n8_n1_identical\":%s,\"ok\":%s,\"gpu_ms_n1\":%.3f,\"gpu_ms_n8\":%.3f}\n",
             t.HD, t.NH, t.NKV, t.win, t.pos, ran ? "true" : "false", eo.rel(), ek.rel(), same ? "true" : "false", ok ? "true" : "false", ms1, ms8);
      g.dec_state_reset();
      for (int a = 0; a < 2; a++) munmap(K[a], kvb), munmap(V[a], kvb);
    }

    // its routing: top K by sigmoid + bias, weights x 8, fused gate / up with the softcaps; NVFP4 records with multipliers of
    // their own and MXFP8 records. A missing expert stops the pass: nothing encoded behind it writes
    // MXFP4 records with DeepSeek-V4.1's rules: scores sqrt(softplus), gate and up clamped
    for (Weight::Kind kind : {Weight::NVFP4, Weight::MXFP8, Weight::MXFP4})
      for (int n : {1, 2, 8}) {
        const bool ds = kind == Weight::MXFP4;
        const int H = 512, I = 256, NE = 48, K = 8;
        const float cap_g = ds ? 10.f : 4.f, cap_u = ds ? 10.f : 25.f, rs = ds ? 1.5f : 8.f;
        off = (off + 16383) & ~size_t(16383);
        uint8_t* slab = reg + off;
        std::vector<std::array<Weight, 2>> ex(NE);
        size_t rec = 0, tr = 0;
        for (int e = 0; e < NE; e++) {
          size_t o = (size_t)e * rec;
          o += make_kind(slab + o, kind, 2 * I, H, rng, ex[e][0]);
          o += make_kind(slab + o, kind, H, I, rng, ex[e][1]);
          tr = o - (size_t)e * rec;
          if (kind == Weight::NVFP4) {
            const float a[4] = {30.f + e, 90.f - e, 1000.f, 2000.f};
            std::memcpy(slab + o, a, 16);
            ex[e][0].gmul = a[0] / a[2], ex[e][1].gmul = a[1] / a[3];
            o += 256;
          }
          rec = o - (size_t)e * rec;
        }
        off += (size_t)NE * rec;
        if (off > REG) return printf("region too small\n"), 1;
        auto lg = rnd((size_t)n * (NE + 1), 2.f), x = rnd((size_t)n * H, 1.f);
        const auto rb = rnd(NE, 0.1f);
        for (int i = 1; i < n; i++)
          for (int e = 0; e < NE; e++) lg[(size_t)i * (NE + 1) + e] = lg[e] + 0.7f * nd(rng);
        std::vector<int> pk((size_t)n * K);
        std::vector<double> pw((size_t)n * K);
        for (int i = 0; i < n; i++) {
          std::vector<double> sc(NE);
          std::vector<int> o(NE);
          for (int e = 0; e < NE; e++) sc[e] = ds ? std::sqrt(std::log1p(std::exp((double)lg[(size_t)i * (NE + 1) + e]))) : 1 / (1 + std::exp(-(double)lg[(size_t)i * (NE + 1) + e])), o[e] = e;
          std::sort(o.begin(), o.end(), [&](int a, int b) { return sc[a] + rb[a] > sc[b] + rb[b]; });
          double s = 0;
          for (int j = 0; j < K; j++) s += sc[o[j]];
          for (int j = 0; j < K; j++) pk[(size_t)i * K + j] = o[j], pw[(size_t)i * K + j] = sc[o[j]] / s * rs;
        }
        const char* names[] = {"exact", "drop", "missing"};
        for (int t = 0; t < 3; t++) {
          std::vector<int32_t> tab(NE);
          for (int e = 0; e < NE; e++) tab[e] = e;
          const int gone = pk[K - 1];
          if (t) tab[gone] = -1;
          const size_t sb = GpuHalf::dec_route_scratch(n, H, NE, K, I, 0, 0);
          bool ran = g.dec_begin_pass(sb + ((size_t)4 << 20));
          const size_t ol = put(lg), ox = g.dec_alloc(x.size() * 2), oy = g.dec_alloc(x.size() * 4), op = g.dec_alloc((size_t)n * K * 12), os = g.dec_alloc(sb);
          const size_t after = put(std::vector<float>((size_t)n * H, 7.f)), ax = put(x);
          for (size_t i = 0; i < x.size(); i++) ((_Float16*)g.dec_ptr(ox))[i] = (_Float16)x[i];
          GpuHalf::DecRouteCfg c{};
          c.layer = 6, c.W = n, c.H = H, c.NE = NE, c.K = K, c.I = I, c.act = ds ? 2 : 1, c.gcap = cap_g, c.ucap = cap_u, c.k_base = K, c.renorm = true;
          c.approx_on = t == 1, c.read_w = 1.f, c.read_mass = 1e9f, c.gate_keep = 1, c.fused_gu = true;
          c.exp_fmt = kind == Weight::NVFP4 ? 14 : ds ? 24 : 28, c.exp_gmul = 1.f, c.slab_base = slab, c.slab_bytes = (size_t)NE * rec, c.rec_bytes = rec;
          c.gu_c = (size_t)(ex[0][0].c - slab), c.gu_s = (size_t)((const uint8_t*)ex[0][0].s - slab), c.dn_c = (size_t)(ex[0][1].c - slab), c.dn_s = (size_t)((const uint8_t*)ex[0][1].s - slab);
          c.slot_tab = tab.data(), c.rlog_f_off = ol, c.x_h_off = ox, c.y_f_off = oy, c.picked_out_off = op, c.scratch_off = os, c.scratch_end = os + sb;
          c.sigmoid = true, c.sqrtsoftplus = ds, c.route_scale = rs, c.router_bias = rb.data(), c.trailer = kind == Weight::NVFP4 ? (long)tr : -1;
          ran = ran && g.dec_cb_open() && g.dec_route_moe(c);
          GpuHalf::DecNormCfg nc;
          nc.n = n, nc.H = H, nc.ldx_i = nc.ldy_i = (uint32_t)H, nc.x_off = ax, nc.y_f_off = after;
          g.dec_ink_norm(nc);
          ran = g.dec_cb_commit_wait() && ran;
          const uint32_t ab = g.dec_abort_flag();
          bool wrote = false, ok = ran && ab == (t == 2 ? 7u : 0u);
          for (float a : get(after, (size_t)n * H)) wrote = wrote || a != 7.f;
          ok = ok && wrote == (t != 2);
          Err e;
          if (ok && t < 2) {
            const int32_t* p = (const int32_t*)g.dec_ptr(op);
            const float* rw = (const float*)(p + n * K);
            for (int q = 0; q < n * K; q++) ok = ok && p[2 * n * K + q] == pk[q] && p[q] == (tab[pk[q]] < 0 ? -1 : pk[q]) && std::fabs(rw[q] - pw[q]) < 1e-5;
            for (int i = 0; i < n; i++) {
              std::vector<double> o(H, 0);
              for (int j = 0; j < K; j++) {
                const int ei = pk[(size_t)i * K + j];
                if (tab[ei] < 0) continue;
                std::vector<double> act(I);
                for (int m = 0; m < I; m++) {
                  double a = 0, u = 0;
                  for (int k = 0; k < H; k++) a += wv(ex[ei][0], 2 * m, k) * (double)(_Float16)x[(size_t)i * H + k], u += wv(ex[ei][0], 2 * m + 1, k) * (double)(_Float16)x[(size_t)i * H + k];
                  act[m] = ds ? std::min(a, (double)cap_g) / (1 + std::exp(-std::min(a, (double)cap_g))) * std::clamp(u, -(double)cap_u, (double)cap_u)
                              : cap_g * std::tanh(a / cap_g) / (1 + std::exp(-a)) * cap_u * std::tanh(u / cap_u);
                }
                for (int m = 0; m < H; m += 13)
                  for (int k = 0; k < I; k++) o[m] += pw[(size_t)i * K + j] * wv(ex[ei][1], m, k) * act[k];
              }
              for (int m = 0; m < H; m += 13) e.add(o[m], ((const float*)g.dec_ptr(oy))[(size_t)i * H + m]);
            }
            ok = ok && e.rel() < 1e-2;
          }
          fail += !ok;
          printf("{\"dec_route_sigmoid\":\"%s\",\"kind\":%d,\"n\":%d,\"ran\":%s,\"stop\":%u,\"err_rel\":%.2e,\"ok\":%s}\n", names[t], (int)kind, n, ran ? "true" : "false", ab,
                 e.rel(), ok ? "true" : "false");
        }
      }

    // DeepSeek-V4.1's layer (dec_ds_*) against its CPU path's arithmetic in fp64 (Flash::hc_finish, hc_pre, hc_post, engram_gate,
    // attn_core), the caches' fp16 storage included; one pass over n positions = n passes over one, bit for bit
    // (but for dec_mat's products, which a pass of one computes with another kernel)
    if (!g.dec_ds_ready()) printf("{\"dec_ds\":\"kernels unavailable\",\"ok\":false}\n"), fail++;
    auto sigd = [](double x) { return 1 / (1 + std::exp(-x)); };
    for (int H : {128, 200, 5120})
      for (int mode : {1, 2, 3}) {  // post, pre, both
        const int n = 8;
        const float eps = 1e-6f, he = 1e-6f;
        const auto h0 = rnd((size_t)n * 4 * H, 1.f), blk = rnd((size_t)n * H, 1.f), z = rnd((size_t)n * 24, 1.f), base = rnd(24, 0.5f), sc = rnd(3, 0.2f, 1.f), w = rnd(H, 0.1f, 1.f);
        std::vector<float> p0((size_t)n * 4);
        for (float& a : p0) a = .25f + .1f * nd(rng);
        std::vector<float> out[2][3];  // [n8, n1][streams, next pre, x]
        std::vector<_Float16> nh[2], xh[2];
        bool ran = true;
        for (int one = 0; one < 2; one++) {
          const int m = one ? 1 : n;
          for (int i0 = 0; i0 < n && ran; i0 += m) {
            auto cut = [&](const std::vector<float>& x) { const size_t k = x.size() / n; return put(std::vector<float>(x.begin() + i0 * k, x.begin() + (i0 + m) * k)); };
            DsMixCfg c;
            c.n = m, c.H = H, c.post = mode & 1, c.pre = mode & 2, c.eps = eps, c.hc_eps = he, c.scale = sc.data(), c.base = base.data();
            g.dec_const_reset();
            ran = g.dec_begin_pass(((size_t)8 << 20) + c.scratch_bytes());
            c.w_coff = g.dec_const(w.data(), w.size() * 4);
            c.h_off = cut(h0), c.blk_off = cut(blk), c.z_off = cut(z), c.pre_off = cut(p0);
            c.nh_off = g.dec_alloc((size_t)m * 4 * H * 2), c.x_f_off = g.dec_alloc((size_t)m * H * 4), c.x_h_off = g.dec_alloc((size_t)m * H * 2), c.scratch_off = g.dec_alloc(c.scratch_bytes());
            ran = ran && g.dec_cb_open();
            if (ran) g.dec_ds_mix(c), ran = g.dec_cb_commit_wait();
            auto app = [&](std::vector<float>& d, size_t o, size_t k) { const auto a = get(o, k); d.insert(d.end(), a.begin(), a.end()); };
            app(out[one][0], c.h_off, (size_t)m * 4 * H), app(out[one][1], c.pre_off, (size_t)m * 4);
            if (!c.pre) continue;
            app(out[one][2], c.x_f_off, (size_t)m * H);
            const _Float16 *a = (const _Float16*)g.dec_ptr(c.nh_off), *b = (const _Float16*)g.dec_ptr(c.x_h_off);
            nh[one].insert(nh[one].end(), a, a + (size_t)m * 4 * H), xh[one].insert(xh[one].end(), b, b + (size_t)m * H);
          }
        }
        const bool same = ran && out[0][0] == out[1][0] && out[0][1] == out[1][1] && out[0][2] == out[1][2] && nh[0] == nh[1] && xh[0] == xh[1];
        Err eh, ep, ex, en;
        for (int i = 0; ran && i < n; i++) {
          std::vector<double> h(h0.begin() + (size_t)i * 4 * H, h0.begin() + (size_t)(i + 1) * 4 * H);
          double pre[4];
          for (int a = 0; a < 4; a++) pre[a] = p0[i * 4 + a];
          if (mode & 1) {
            const float* zz = &z[(size_t)i * 24];
            double post[4], cm[4][4];
            for (int a = 0; a < 4; a++) {
              pre[a] = sigd((double)zz[a] * sc[0] + base[a]) + he, post[a] = 2 * sigd((double)zz[4 + a] * sc[1] + base[4 + a]);
              double s = 0;
              for (int b = 0; b < 4; b++) s += cm[a][b] = std::exp((double)zz[8 + 4 * a + b] * sc[2] + base[8 + 4 * a + b]);
              for (int b = 0; b < 4; b++) cm[a][b] = cm[a][b] / s + he;
            }
            for (int it = 0; it < 20; it++) {
              for (int a = 0; it && a < 4; a++) {
                double s = he;
                for (int b = 0; b < 4; b++) s += cm[a][b];
                for (int b = 0; b < 4; b++) cm[a][b] /= s;
              }
              for (int b = 0; b < 4; b++) {
                double s = he;
                for (int a = 0; a < 4; a++) s += cm[a][b];
                for (int a = 0; a < 4; a++) cm[a][b] /= s;
              }
            }
            const std::vector<double> o = h;
            for (int b = 0; b < 4; b++)
              for (int k = 0; k < H; k++) {
                double v = post[b] * blk[(size_t)i * H + k];
                for (int a = 0; a < 4; a++) v += cm[a][b] * o[(size_t)a * H + k];
                h[(size_t)b * H + k] = v;
              }
            for (int a = 0; a < 4; a++) ep.add(pre[a], out[0][1][i * 4 + a]);
          }
          double sh = 0, sx = 0;
          std::vector<double> x(H, 0);
          for (int k = 0; k < 4 * H; k++) eh.add(h[k], out[0][0][(size_t)i * 4 * H + k]), sh += h[k] * h[k], x[k % H] += pre[k / H] * h[k];
          for (double a : x) sx += a * a;
          for (int k = 0; (mode & 2) && k < 4 * H; k++) en.add(h[k] / std::sqrt(sh / (4 * H) + eps), (double)nh[0][(size_t)i * 4 * H + k]);
          for (int k = 0; (mode & 2) && k < H; k++) {
            const double y = x[k] / std::sqrt(sx / H + eps) * w[k];
            ex.add(y, out[0][2][(size_t)i * H + k]), en.add(y, (double)xh[0][(size_t)i * H + k]);
          }
        }
        const bool ok = ran && same && eh.rel() < 1e-4 && ep.rel() < 1e-4 && ex.rel() < 1e-4 && en.rel() < 5e-3;
        fail += !ok;
        printf("{\"dec_ds_mix\":%d,\"mode\":%d,\"ran\":%s,\"err_streams\":%.2e,\"err_pre\":%.2e,\"err_x\":%.2e,\"err_half\":%.2e,\"n8_n1_identical\":%s,\"ok\":%s}\n", H, mode,
               ran ? "true" : "false", eh.rel(), ep.rel(), ex.rel(), en.rel(), same ? "true" : "false", ok ? "true" : "false");
      }
    for (int H : {128, 5120}) {
      const int n = 8;
      const auto h = rnd((size_t)n * 4 * H, 1.f), kv = rnd((size_t)n * 5 * H, 1.f), w = rnd((size_t)4 * H, 0.1f, 1.f);
      std::vector<float> o[2];
      bool ran = true;
      for (int one = 0; one < 2; one++)
        for (int i0 = 0, m = one ? 1 : n; i0 < n && ran; i0 += m) {
          g.dec_const_reset();
          ran = g.dec_begin_pass((size_t)8 << 20);
          const size_t ow = g.dec_const(w.data(), w.size() * 4), oh = put({h.begin() + (size_t)i0 * 4 * H, h.begin() + (size_t)(i0 + m) * 4 * H}),
                       ok_ = put({kv.begin() + (size_t)i0 * 5 * H, kv.begin() + (size_t)(i0 + m) * 5 * H});
          ran = ran && g.dec_cb_open();
          if (ran) g.dec_ds_engram(m, H, 1e-6f, oh, ok_, ow), ran = g.dec_cb_commit_wait();
          const auto a = get(oh, (size_t)m * 4 * H);
          o[one].insert(o[one].end(), a.begin(), a.end());
        }
      Err e;
      for (int i = 0; ran && i < n; i++)
        for (int a = 0; a < 4; a++) {
          const float *q = &h[((size_t)i * 4 + a) * H], *k = &kv[(size_t)i * 5 * H + (size_t)a * H], *v = &kv[(size_t)i * 5 * H + (size_t)4 * H];
          double s = 0, t = 0, d = 0;
          for (int j = 0; j < H; j++) s += (double)q[j] * q[j], t += (double)k[j] * k[j], d += (double)q[j] * w[(size_t)a * H + j] * k[j];
          d /= std::sqrt(s / H + 1e-6) * std::sqrt(t / H + 1e-6) * std::sqrt((double)H);
          const double f = sigd(std::copysign(std::sqrt(std::max(std::fabs(d), 1e-6)), d));
          for (int j = 0; j < H; j++) e.add(q[j] + f * v[j], o[0][((size_t)i * 4 + a) * H + j]);
        }
      const bool same = ran && o[0] == o[1], ok = same && e.rel() < 1e-4;
      fail += !ok;
      printf("{\"dec_ds_engram\":%d,\"ran\":%s,\"err_rel\":%.2e,\"n8_n1_identical\":%s,\"ok\":%s}\n", H, ran ? "true" : "false", e.rel(), same ? "true" : "false", ok ? "true" : "false");
    }
    // the attention: five layers over one cache, in one command buffer: a KV source of ratio 1 with every group to choose from, one
    // of ratio R that chooses the candidate blocks, an index layer within them, one reading its choice, one with the window alone
    struct DA {
      int NH, D, RD, OG, IH, ID, window, R, topk, blocks, block, pos;
    } das[] = {{4, 64, 32, 2, 2, 32, 8, 2, 3, 2, 2, 0},       {4, 64, 32, 2, 2, 32, 8, 2, 3, 2, 2, 37},      {6, 128, 64, 2, 4, 64, 128, 4, 40, 9, 8, 1021},
               {40, 128, 64, 8, 4, 64, 128, 4, 300, 90, 8, 4090}, {16, 512, 64, 8, 8, 128, 128, 4, 200, 40, 16, 2046}};
    for (const DA& t : das) {
      const int n = 8, NL = 5, half = t.RD / 2, ctx = t.pos + n + 3;
      const float eps = 1e-6f;
      const int ratio[NL] = {1, t.R, t.R, t.R, 0}, cm[NL] = {0, 1, 2, 0, 0}, from[NL] = {0, 1, 1, 1, 0};
      const bool src[NL] = {true, true, false, false, false}, idx[NL] = {true, true, true, false, false};
      size_t okv[NL], ockv = 0, ogt = 0, oc[2], oik[2], stride = 0;
      for (int l = 0; l < NL; l++) {
        okv[l] = stride, stride += t.D;
        if (l == 1) ockv = stride, ogt = stride + t.D, stride += 2 * t.D;
        if (src[l]) oc[l] = stride, oik[l] = stride + t.D, stride += t.D + t.ID;
      }
      const size_t cb = (stride * ctx * 2 + 16383) & ~size_t(16383);
      _Float16* C[3];  // the pass over 8, the passes over 1, the reference's
      for (auto& c : C) c = (_Float16*)region(cb);
      for (size_t i = 0; i < stride * t.pos; i++) C[0][i] = C[1][i] = C[2][i] = (_Float16)nd(rng);
      Weight ik[2];
      for (auto& w : ik) off += make_kind(reg + off, Weight::AFF8, t.ID, t.D, rng, w);
      if (off > REG) return printf("region too small\n"), 1;
      std::vector<float> q[NL], kv[NL], ck[2], gt, iq[NL], iw[NL], kn[NL], sink[NL], cn[2], ikn[2];
      for (int l = 0; l < NL; l++) {
        q[l] = rnd((size_t)n * t.NH * t.D, 1.f), kv[l] = rnd((size_t)n * t.D, 1.f), kn[l] = rnd(t.D, 0.1f, 1.f), sink[l] = rnd(t.NH, 1.f);
        if (idx[l]) iq[l] = rnd((size_t)n * t.IH * t.ID, 1.f), iw[l] = rnd((size_t)n * t.IH, 1.f);
        if (src[l]) ck[l] = rnd((size_t)n * t.D, 1.f), cn[l] = rnd(t.D, 0.1f, 1.f), ikn[l] = rnd(t.ID, 0.1f, 1.f);
      }
      gt = rnd((size_t)n * t.D, 2.f);
      auto rope = [&](int p, int fi, float* o) {
        for (int j = 0; j < half; j++) {
          const float a = p * std::pow(fi ? 1.6e5f : 1e4f, -2.f * j / t.RD);
          o[j] = std::cos(a), o[half + j] = std::sin(a);
        }
      };
      std::vector<_Float16> o8[NL], o1[NL];
      std::vector<uint32_t> s8[2], s1[2];  // [the choice of layer 0, of layer 2]
      auto pass = [&](int a, int i0, int m) {
        g.dec_const_reset(), g.dec_state_reset();
        auto cut = [&](const std::vector<float>& x) { const size_t w = x.size() / n; return x.empty() ? (size_t)0 : put(std::vector<float>(x.begin() + i0 * w, x.begin() + (i0 + m) * w)); };
        const uint32_t cl = (uint32_t)((t.pos + n) / t.block + 1);
        if (!g.dec_begin_pass((size_t)96 << 20, 64, 4096)) return false;
        size_t r[2], sel[2], ns[2], cd = g.dec_alloc((size_t)m * cl * 4), out[NL];
        std::memset(g.dec_ptr(cd), 0, (size_t)m * cl * 4);
        for (int f = 0; f < 2; f++) {
          r[f] = g.dec_alloc((size_t)m * 2 * half * 4), sel[f] = g.dec_alloc((size_t)m * t.topk * 4), ns[f] = g.dec_alloc((size_t)m * 4);
          for (int i = 0; i < m; i++) rope(t.pos + i0 + i, f, (float*)g.dec_ptr(r[f]) + (size_t)i * 2 * half);
        }
        DsAttnCfg c[NL];
        for (int l = 0; l < NL; l++) {
          DsAttnCfg& e = c[l];
          e.n = m, e.NH = t.NH, e.D = t.D, e.RD = t.RD, e.OG = t.OG, e.window = t.window, e.ratio = ratio[l], e.pos = t.pos + i0, e.ctx = ctx, e.src = src[l], e.idx = idx[l];
          e.IH = t.IH, e.ID = t.ID, e.topk = t.topk, e.cmode = cm[l], e.blocks = t.blocks, e.block = t.block, e.eps = eps, e.C = C[a], e.stride = stride, e.o_kv = okv[l];
          if (l == 1) e.o_ckv = ockv, e.o_gate = ogt;
          if (ratio[l]) e.o_c = oc[from[l]], e.o_ik = oik[from[l]];
          e.q_off = cut(q[l]), e.kv_off = cut(kv[l]), e.iq_off = cut(iq[l]), e.iw_off = cut(iw[l]), e.rope_off = r[ratio[l] ? 1 : 0];
          if (src[l]) e.ckv_off = cut(ck[l]), e.gate_off = cut(gt), e.ik = &ik[l], e.cn_coff = g.dec_const(cn[l].data(), cn[l].size() * 4), e.ikn_coff = g.dec_const(ikn[l].data(), ikn[l].size() * 4);
          e.kn_coff = g.dec_const(kn[l].data(), kn[l].size() * 4), e.sink_coff = g.dec_const(sink[l].data(), sink[l].size() * 4);
          e.sel_off = sel[l ? 1 : 0], e.nsel_off = ns[l ? 1 : 0], e.cand_off = cd, e.cand_ld = cl;
          if (src[l]) {
            e.grope_off = g.dec_alloc((size_t)(e.closes() + 1) * 2 * half * 4);
            for (int b = 0; b < e.closes(); b++) rope((e.pos / e.ratio + b) * e.ratio, 1, (float*)g.dec_ptr(e.grope_off) + (size_t)b * 2 * half);
          }
          e.out_h_off = out[l] = g.dec_alloc((size_t)m * t.NH * t.D * 2), e.scratch_off = g.dec_alloc(e.scratch_bytes()), e.scratch_end = e.scratch_off + e.scratch_bytes();
        }
        bool ran = g.dec_cb_open();
        for (auto& e : c) ran = ran && g.dec_ds_attn(e);
        ran = g.dec_cb_commit_wait() && ran;
        const int G = t.NH / t.OG;
        for (int l = 0; l < NL; l++) {  // (from the groups' order to [position][head])
          const _Float16* o = (const _Float16*)g.dec_ptr(out[l]);
          for (int i = 0; i < m; i++)
            for (int h = 0; h < t.NH; h++) {
              const _Float16* v = o + (((size_t)(h / G) * m + i) * G + h % G) * t.D;
              (a ? o1 : o8)[l].insert((a ? o1 : o8)[l].end(), v, v + t.D);
            }
        }
        for (int f = 0; f < 2; f++)
          for (int i = 0; i < m; i++) {
            auto& s = (a ? s1 : s8)[f];
            const uint32_t k = ((const uint32_t*)g.dec_ptr(ns[f]))[i], *v = (const uint32_t*)g.dec_ptr(sel[f]) + (size_t)i * t.topk;
            s.push_back(k), s.insert(s.end(), v, v + std::min<uint32_t>(k, t.topk));
          }
        return ran;
      };
      bool ran = pass(0, 0, n);
      for (int i = 0; ran && i < n; i++) ran = pass(1, i, 1);
      bool same = ran && s8[0] == s1[0] && s8[1] == s1[1];
      for (size_t i = 0; i < stride * (t.pos + n); i++) {  // (the index keys aside: dec_mat's kernel depends on how many groups a pass completes)
        const size_t o = i % stride;
        if ((o >= oik[0] && o < oik[0] + t.ID) || (o >= oik[1] && o < oik[1] + t.ID)) continue;
        same = same && !std::memcmp(C[0] + i, C[1] + i, 2);
      }
      for (int l = 0; l < NL; l++) same = same && o8[l] == o1[l];
      Err eo, ec;
      std::vector<uint32_t> sr[2];
      auto rot = [&](std::vector<double>& x, size_t at, int w, const float* r, double sg) {
        for (int j = 0; j < half; j++) {
          double &a = x[at + w - t.RD + 2 * j], &b = x[at + w - t.RD + 2 * j + 1];
          const double u = a, v = b, c = r[j], s = sg * r[half + j];
          a = u * c - v * s, b = u * s + v * c;
        }
      };
      auto norm = [&](std::vector<double>& x, const std::vector<float>& w) {
        double s = 0;
        for (double a : x) s += a * a;
        for (size_t j = 0; j < x.size(); j++) x[j] *= w[j] / std::sqrt(s / x.size() + eps);
      };
      std::vector<std::vector<int>> chosen(n), blocks_(n);
      for (int l = 0; ran && l < NL; l++)
        for (int i = 0; i < n; i++) {
          const int p = t.pos + i, R = ratio[l];
          auto cut = [&](const std::vector<float>& x) { const size_t w = x.size() / n; return std::vector<double>(x.begin() + i * w, x.begin() + (i + 1) * w); };
          auto slot = [&](int pp, size_t o) { return C[2] + (size_t)pp * stride + o; };
          auto store = [&](size_t o, const std::vector<double>& v) { for (size_t j = 0; j < v.size(); j++) slot(p, o)[j] = (_Float16)v[j]; };
          std::vector<float> r(2 * half + 1), gr(2 * half + 1);
          rope(p, R ? 1 : 0, r.data());
          auto Q = cut(q[l]), k = cut(kv[l]);
          for (int h = 0; h < t.NH; h++) rot(Q, (size_t)h * t.D, t.D, r.data(), 1);
          norm(k, kn[l]), rot(k, 0, t.D, r.data(), 1), store(okv[l], k);
          if (src[l]) {
            auto c = cut(ck[l]);
            if (R > 1) store(ockv, c), store(ogt, cut(gt));
            std::vector<double> key(t.ID, 0);
            if ((p + 1) % R) std::fill(c.begin(), c.end(), 0.);
            else {
              for (int j = 0; R > 1 && j < t.D; j++) {
                double s = 0, v = 0;
                for (int tt = p + 1 - R; tt <= p; tt++) {
                  const double e = std::exp((double)slot(tt, ogt)[j]);
                  s += e, v += e * (double)slot(tt, ockv)[j];
                }
                c[j] = v / s;
              }
              norm(c, cn[l]);
              for (int a = 0; a < t.ID; a++)
                for (int j = 0; j < t.D; j++) key[a] += wv(ik[l], a, j) * c[j];
              norm(key, ikn[l]);
              rope(p + 1 - R, 1, gr.data());
              rot(key, 0, t.ID, gr.data(), 1), rot(c, 0, t.D, gr.data(), 1);
            }
            store(oc[l], c), store(oik[l], key);
          }
          if (idx[l]) {
            const int N = (p + 1) / R;
            auto z = cut(iq[l]);
            const auto w = cut(iw[l]);
            for (int a = 0; a < t.IH; a++) rot(z, (size_t)a * t.ID, t.ID, r.data(), 1);
            std::vector<double> s(N, 0);
            for (int e = 0; e < N; e++)
              for (int a = 0; a < t.IH; a++) {
                double d = 0;
                for (int j = 0; j < t.ID; j++) d += z[(size_t)a * t.ID + j] * (double)slot((e + 1) * R - 1, oik[from[l]])[j];
                s[e] += std::max(d, 0.) * w[a];
              }
            auto top = [](const std::vector<double>& s, std::vector<int> o, int k) {
              std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return s[a] > s[b]; });
              o.resize(std::min<size_t>(k, o.size()));
              std::sort(o.begin(), o.end());
              return o;
            };
            if (cm[l] == 1) {
              std::vector<double> b((N + t.block - 1) / t.block, -INFINITY);
              std::vector<int> all;
              for (int e = 0; e < N; e++) b[e / t.block] = std::max(b[e / t.block], s[e]);
              if (N) b.back() = INFINITY;
              for (size_t e = 0; e < b.size(); e++) all.push_back((int)e);
              blocks_[i] = top(b, all, t.blocks);
            }
            std::vector<int> all;
            for (int e = 0; e < N; e++)
              if (cm[l] != 2 || std::count(blocks_[i].begin(), blocks_[i].end(), e / t.block)) all.push_back(e);
            chosen[i] = top(s, all, t.topk);
            if (l != 1) {
              auto& v = sr[l ? 1 : 0];
              v.push_back((uint32_t)chosen[i].size()), v.insert(v.end(), chosen[i].begin(), chosen[i].end());
            }
          }
          std::vector<const _Float16*> keys;
          for (int e = std::max(0, p - t.window + 1); e <= p; e++) keys.push_back(slot(e, okv[l]));
          if (R) for (int e : chosen[i]) keys.push_back(slot((e + 1) * R - 1, oc[from[l]]));
          for (int h = 0; h < t.NH; h++) {
            std::vector<double> s, o(t.D, 0);
            double mx = sink[l][h];
            for (auto* kk : keys) {
              double d = 0;
              for (int j = 0; j < t.D; j++) d += Q[(size_t)h * t.D + j] * (double)kk[j];
              s.push_back(d / std::sqrt((double)t.D)), mx = std::max(mx, s.back());
            }
            double z = std::exp(sink[l][h] - mx);
            for (double& a : s) z += a = std::exp(a - mx);
            for (size_t e = 0; e < keys.size(); e++)
              for (int j = 0; j < t.D; j++) o[j] += s[e] / z * (double)keys[e][j];
            rot(o, 0, t.D, r.data(), -1);
            for (int j = 0; j < t.D; j++) eo.add(o[j], (double)o8[l][((size_t)i * t.NH + h) * t.D + j]);
          }
        }
      for (size_t i = 0; ran && i < stride * (t.pos + n); i++) ec.add((double)C[2][i], (double)C[0][i]);
      const bool pick = sr[0] == s8[0] && sr[1] == s8[1], ok = ran && same && pick && eo.rel() < 1e-2 && ec.rel() < 1e-2;
      fail += !ok;
      printf("{\"dec_ds_attn\":[%d,%d],\"pos\":%d,\"ran\":%s,\"err_rel\":%.2e,\"cache_err\":%.2e,\"choice_equal\":%s,\"n8_n1_identical\":%s,\"ok\":%s}\n", t.D, t.NH, t.pos,
             ran ? "true" : "false", eo.rel(), ec.rel(), pick ? "true" : "false", same ? "true" : "false", ok ? "true" : "false");
      g.dec_state_reset();
      for (auto* c : C) munmap(c, cb);
    }
  }
  const auto th = hc::now();
  fail += routing_check(g);
  fail += head_argmax_check();
  fprintf(stderr, "head_argmax_check: %.1f s\n", std::chrono::duration<double>(hc::now() - th).count());
  fail += dflash_kernels_check();
  fail += ds_model_check();
  printf("{\"pass\":%s}\n", fail ? "false" : "true");
  return fail ? 1 : 0;
}
