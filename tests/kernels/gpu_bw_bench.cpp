// Sustained weight bandwidth of the single-command-buffer decode kernels (GpuHalf::dec_mat / dec_moe, src/core/gpu_half.h)
// on random data, no model. One command buffer runs a decode-like chain whose distinct weight bytes exceed the
// system-level cache, for every quantised format at W = 1, 2, 4, 8 positions:
//   mat        8 layers of qkv 6144x2048 + z 4096x2048 | o 2048x4096 | ffn 4096x2048 ("|": a barrier), KMODE 0
//   moe        4 MoE blocks of K = 8 experts (gate, up 1536x2048 and down 2048x1536 as three records), KMODE 1 and 2
//   moe_fused  the same with gate and up interleaved by row in one record
// All W positions of a MoE block pick the same 8 experts: the weight bytes do not grow with W, so ratio_w1 is the cost
// of a position beyond the first (1.0: free), not the cost of a real pass, whose positions pick other experts too.
//
//   gpu_bw_bench [--reps N] [--fmt NAME] [--mode mat|moe|moe_fused] [--w N]     one JSON line per measurement
//   gpu_bw_bench --check                                                        the kernels against an fp64 reference
//
// gb_s = weight bytes / the median gpu_ms (GPUStartTime .. GPUEndTime); gb_s_best uses the fastest pass. gpu_half_check
// covers the prefill path; --check here covers what only decode reaches: every width 1..8, partial row tiles, inputs that
// are not a multiple of 512, the dense formats, both record layouts of gate and up, and the abort flag.
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../../src/core/gpu_half.h"

using namespace dm;

struct BenchFmt {
  const char* name;
  Weight::Kind kind;
};
static const BenchFmt QUANT[] = {{"AFF4", Weight::AFF4},           {"AFF8", Weight::AFF8},
                            {"NVFP4", Weight::NVFP4},         {"MXFP4", Weight::MXFP4},
                            {"AFF4_MSB2", Weight::AFF4_MSB2}, {"NVFP4_MSB2", Weight::NVFP4_MSB2},
                            {"MXFP4_MSB2", Weight::MXFP4_MSB2}};
static const BenchFmt DENSE[] = {{"BF16", Weight::BF16}, {"F16", Weight::F16}, {"F32", Weight::F32}};

static bool is_dense(Weight::Kind k) { return k == Weight::BF16 || k == Weight::F16 || k == Weight::F32; }
static bool is_aff(Weight::Kind k) { return k == Weight::AFF4 || k == Weight::AFF8 || k == Weight::AFF4_MSB2; }
static bool is_nv(Weight::Kind k) { return k == Weight::NVFP4 || k == Weight::NVFP4_MSB2; }

// A page-aligned region wrapped once; matrices are laid out from its start for each format.
struct Arena {
  uint8_t* base = nullptr;
  size_t cap = 0, off = 0;
  uint64_t s = 0x9E3779B97F4A7C15ull;
  std::mt19937 rng{7};
  bool init(size_t n) {
    void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (p == MAP_FAILED) return false;
    base = (uint8_t*)p, cap = n;
    return true;
  }
  uint8_t* take(size_t n) {
    if (off + n > cap) {
      fprintf(stderr, "arena too small: %zu + %zu > %zu\n", off, n, cap);
      exit(1);
    }
    uint8_t* p = base + off;
    off = (off + n + 255) & ~size_t(255);
    return p;
  }
  void fill(uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
      s ^= s << 13, s ^= s >> 7, s ^= s << 17;
      std::memcpy(p + i, &s, std::min<size_t>(8, n - i));
    }
  }
  Weight make(Weight::Kind kind, int R, int K) {
    std::normal_distribution<float> nd(0.f, 1.f);
    Weight w;
    w.kind = kind, w.rows = R, w.cols = K;
    const size_t n = (size_t)R * K;
    if (is_dense(kind)) {
      uint8_t* p = take(n * (kind == Weight::F32 ? 4 : 2));
      for (size_t i = 0; i < n; i++) {
        const float v = 0.03f * nd(rng);
        if (kind == Weight::F32) ((float*)p)[i] = v;
        else if (kind == Weight::F16) ((_Float16*)p)[i] = (_Float16)v;
        else {
          uint32_t u;
          std::memcpy(&u, &v, 4);
          ((uint16_t*)p)[i] = (uint16_t)(u >> 16);
        }
      }
      w.w = p;
      return w;
    }
    const size_t cb = kind == Weight::AFF8 ? n : n / 2;
    uint8_t* c = take(cb);
    fill(c, cb);
    w.c = c;
    if (is_aff(kind)) {
      const size_t ng = n / 64;
      _Float16 *sc = (_Float16*)take(ng * 2), *bi = (_Float16*)take(ng * 2);
      const float q = kind == Weight::AFF8 ? 255.f : 15.f;
      for (size_t i = 0; i < ng; i++) {
        const float v = 0.1f / q * (1.f + 0.3f * (float)(rng() & 255) / 255.f);
        sc[i] = (_Float16)v;
        bi[i] = (_Float16)(-0.5f * q * v);
      }
      w.s = sc, w.b = bi;
      return w;
    }
    const size_t ng = n / (is_nv(kind) ? 16 : 32);
    uint8_t* sc = take(ng);
    for (size_t i = 0; i < ng; i++) sc[i] = is_nv(kind) ? (uint8_t)(0x28 + (rng() & 0x1F)) : (uint8_t)(119 + (rng() & 3));
    w.s = sc;
    if (is_nv(kind)) w.gmul = 0.03f;
    return w;
  }
};

static size_t weight_bytes(const Weight& w) {  // what one pass over the matrix reads
  const size_t n = (size_t)w.rows * w.cols;
  if (is_dense(w.kind)) return n * (w.kind == Weight::F32 ? 4 : 2);
  if (is_aff(w.kind)) return (w.kind == Weight::AFF8 ? n : n / 2) + n / 64 * 4;
  return n / 2 + n / (is_nv(w.kind) ? 16 : 32);
}

static size_t al256(size_t n) { return (n + 255) & ~size_t(255); }

// ------------------------------------------------------------------------------------------------- the benchmark
constexpr int H = 2048, INTER = 1536, PICKS = 8, MAT_LAYERS = 8, MOE_LAYERS = 4;

struct Chain {
  std::string mode;
  std::vector<Weight> mats;  // mat: 4 per layer
  std::vector<GpuHalf::Exp> ex;
  size_t bytes = 0;
};

static void build_chain(Arena& a, Weight::Kind kind, const std::string& mode, Chain& c) {
  a.off = 0;
  c = Chain();
  c.mode = mode;
  if (mode == "mat") {
    c.mats.reserve(4 * MAT_LAYERS);
    for (int l = 0; l < MAT_LAYERS; l++) {
      c.mats.push_back(a.make(kind, 6144, 2048));
      c.mats.push_back(a.make(kind, 4096, 2048));
      c.mats.push_back(a.make(kind, 2048, 4096));
      c.mats.push_back(a.make(kind, 4096, 2048));
    }
  } else {
    const bool fused = mode == "moe_fused";
    const int n = MOE_LAYERS * PICKS;
    c.mats.reserve((size_t)n * 3);
    c.ex.resize(n);
    for (int e = 0; e < n; e++) {
      const size_t i = c.mats.size();
      if (fused) c.mats.push_back(a.make(kind, 2 * INTER, H));
      else c.mats.push_back(a.make(kind, INTER, H)), c.mats.push_back(a.make(kind, INTER, H));
      c.mats.push_back(a.make(kind, H, INTER));
      c.ex[e].gate = &c.mats[i];
      c.ex[e].up = fused ? nullptr : &c.mats[i + 1];
      c.ex[e].down = &c.mats.back();
    }
  }
  for (const Weight& w : c.mats) c.bytes += weight_bytes(w);
}

// one command buffer over the chain at W positions; its GPU and wall time
static bool pass(GpuHalf& g, Chain& c, int W, double& gpu_ms, double& wall_ms) {
  const size_t scratch = (size_t)4 << 20;
  if (!g.dec_begin_pass((size_t)MOE_LAYERS * scratch + ((size_t)8 << 20))) return false;
  const size_t x = g.dec_alloc((size_t)W * 4096 * 2), y = g.dec_alloc((size_t)W * 16384 * 4);
  _Float16* xp = (_Float16*)g.dec_ptr(x);
  for (int i = 0; i < W * 4096; i++) xp[i] = (_Float16)(0.01f * (float)((i * 37) % 101 - 50));
  if (!g.dec_cb_open()) return false;
  if (c.mode == "mat") {
    for (int l = 0; l < MAT_LAYERS; l++) {
      const Weight* m = &c.mats[(size_t)l * 4];
      const uint32_t ld = (uint32_t)(m[0].rows + m[1].rows);
      if (!g.dec_mat(m[0], m[0].rows, W, x, y, ld) || !g.dec_mat(m[1], m[1].rows, W, x, y + (size_t)m[0].rows * 4, ld)) return false;
      g.dec_barrier();
      if (!g.dec_mat(m[2], m[2].rows, W, x, y, (uint32_t)m[2].rows)) return false;
      g.dec_barrier();
      if (!g.dec_mat(m[3], m[3].rows, W, x, y, (uint32_t)m[3].rows)) return false;
      g.dec_barrier();
    }
  } else {
    const std::vector<float> wts((size_t)W * PICKS, 1.f / PICKS);
    for (int l = 0; l < MOE_LAYERS; l++) {
      const GpuHalf::Exp* ep[PICKS];
      for (int k = 0; k < PICKS; k++) {
        GpuHalf::Exp& e = c.ex[(size_t)l * PICKS + k];
        e.pos.resize(W), e.row.resize(W);
        for (int i = 0; i < W; i++) e.pos[i] = i, e.row[i] = i * PICKS + k;
        ep[k] = &e;
      }
      const size_t so = g.dec_alloc(scratch);
      if (!g.dec_moe(W, H, PICKS, INTER, 0, 0, 0.f, 0.f, x, ep, PICKS, nullptr, nullptr, nullptr, wts.data(), nullptr, y, so, so + scratch)) return false;
    }
  }
  g.dec_reset_prof();
  if (!g.dec_cb_commit_wait()) return false;
  gpu_ms = g.dec_gpu_ms, wall_ms = g.dec_wall_ms;
  return true;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static int bench(GpuHalf& g, Arena& a, int reps, const std::string& only_fmt, const std::string& only_mode, int only_w) {
  for (const std::string mode : {"mat", "moe", "moe_fused"}) {
    if (!only_mode.empty() && only_mode != mode) continue;
    for (const BenchFmt& f : QUANT) {
      if (!only_fmt.empty() && only_fmt != f.name) continue;
      Chain c;
      build_chain(a, f.kind, mode, c);
      const int WS[4] = {1, 2, 4, 8};
      std::vector<double> gpu[4], wall[4];
      double gm = 0, wm = 0;
      for (int i = 0; i < 4; i++)  // pipelines built, pages resident, the GPU's clock up
        for (int r = 0; r < 3; r++)
          if (!pass(g, c, WS[i], gm, wm)) return fprintf(stderr, "%s %s W=%d: not run\n", mode.c_str(), f.name, WS[i]), 1;
      for (int r = 0; r < reps; r++)  // the widths interleaved: a slow moment of the machine reaches all of them
        for (int i = 0; i < 4; i++) {
          if (!pass(g, c, WS[i], gm, wm)) return fprintf(stderr, "%s %s W=%d: failed\n", mode.c_str(), f.name, WS[i]), 1;
          gpu[i].push_back(gm), wall[i].push_back(wm);
        }
      const double g1 = median(gpu[0]);
      for (int i = 0; i < 4; i++) {
        if (only_w && WS[i] != only_w) continue;
        const double med = median(gpu[i]), best = *std::min_element(gpu[i].begin(), gpu[i].end());
        printf("{\"mode\":\"%s\",\"fmt\":\"%s\",\"W\":%d,\"total_weight_bytes\":%zu,\"wall_ms\":%.3f,\"gpu_ms\":%.3f,\"gb_s\":%.1f,\"gb_s_best\":%.1f,\"ratio_w1\":%.2f}\n",
               mode.c_str(), f.name, WS[i], c.bytes, median(wall[i]), med, (double)c.bytes / (med * 1e-3) / 1e9, (double)c.bytes / (best * 1e-3) / 1e9, med / g1);
        fflush(stdout);
      }
    }
  }
  return 0;
}

// ------------------------------------------------------------------------------------------------- the check
static double wv(const Weight& w, int r, int k) {
  static constexpr double E2M1[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6};
  static constexpr double E2M1_M2[16] = {1, 1, 1, 1, 4, 4, 4, 4, -1, -1, -1, -1, -4, -4, -4, -4};
  const size_t i = (size_t)r * w.cols + k;
  if (w.kind == Weight::F32) return ((const float*)w.w)[i];
  if (w.kind == Weight::F16) return (double)((const _Float16*)w.w)[i];
  if (w.kind == Weight::BF16) {
    const uint32_t u = (uint32_t)((const uint16_t*)w.w)[i] << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  }
  const int nib = w.kind == Weight::AFF8 ? 0 : (k & 1) ? w.c[i / 2] >> 4 : w.c[i / 2] & 15;
  if (is_aff(w.kind)) {
    const double c = w.kind == Weight::AFF8 ? w.c[i] : w.kind == Weight::AFF4_MSB2 ? (nib & 12) + 1.5 : nib;
    return c * (double)((const _Float16*)w.s)[i / 64] + (double)((const _Float16*)w.b)[i / 64];
  }
  if (is_nv(w.kind)) {
    const uint8_t cb = ((const uint8_t*)w.s)[i / 16];
    const int ex = (cb >> 3) & 15, man = cb & 7;
    const double sc = (cb & 0x80 ? -1.0 : 1.0) * (ex ? std::ldexp(1.0 + man / 8.0, ex - 7) : std::ldexp(man / 8.0, -6));
    return (w.kind == Weight::NVFP4 ? E2M1 : E2M1_M2)[nib] * sc * (double)w.gmul;
  }
  return (w.kind == Weight::MXFP4 ? E2M1 : E2M1_M2)[nib] * std::ldexp(1.0, (int)((const uint8_t*)w.s)[i / 32] - 127);
}

static double ref_dot(const Weight& w, int r, const _Float16* x) {
  double s = 0;
  for (int k = 0; k < w.cols; k++) s += wv(w, r, k) * (double)x[k];
  return s;
}

static int check(GpuHalf& g, Arena& a) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::mt19937 rng(3);
  int fail = 0, cases = 0;
  auto verdict = [&](const char* what, const char* fmt, double worst, double tol, bool clean) {
    const bool ok = worst < tol && clean;
    fail += !ok;
    printf("{\"check\":\"%s\",\"fmt\":\"%s\",\"worst_err_rel\":%.2e,\"writes_in_bounds\":%s,\"ok\":%s}\n", what, fmt, worst, clean ? "true" : "false", ok ? "true" : "false");
  };
  std::vector<BenchFmt> all(std::begin(QUANT), std::end(QUANT));
  all.insert(all.end(), std::begin(DENSE), std::end(DENSE));
  constexpr float MARK = 12345.f;
  // dec_mat: outputs at a leading dimension wider than R, the gap checked untouched
  for (const BenchFmt& f : all) {
    std::vector<std::pair<int, int>> shapes = {{1, 64}, {3, 128}, {67, 640}, {261, 1088}, {300, 2048}, {512, 4096}, {1031, 512}};
    if (is_dense(f.kind)) shapes.insert(shapes.end(), {{5, 8}, {48, 200}, {24, 1000}, {9, 520}});
    double worst = 0;
    bool clean = true;
    for (auto [R, K] : shapes)
      for (int n = 1; n <= 8; n++) {
        a.off = 0;
        const Weight w = a.make(f.kind, R, K);
        const int ld = R + 7;
        if (!g.dec_begin_pass((size_t)16 << 20)) return 1;
        const size_t x = g.dec_alloc((size_t)n * K * 2), y = g.dec_alloc((size_t)(n + 1) * ld * 4);
        _Float16* xp = (_Float16*)g.dec_ptr(x);
        float* yp = (float*)g.dec_ptr(y);
        for (int i = 0; i < n * K; i++) xp[i] = (_Float16)nd(rng);
        std::fill(yp, yp + (size_t)(n + 1) * ld, MARK);
        if (!g.dec_cb_open() || !g.dec_mat(w, R, n, x, y, (uint32_t)ld) || !g.dec_cb_commit_wait()) return fprintf(stderr, "%s: not run\n", f.name), 1;
        double e = 0, wn = 0;  // relative to the size a random sum of these weights has
        for (int r = 0; r < R; r += std::max(1, R / 61)) {
          for (int k = 0; k < K; k++) { const double v = wv(w, r, k); wn = std::max(wn, v * v); }
          for (int q = 0; q < n; q++) e = std::max(e, std::fabs(ref_dot(w, r, xp + (size_t)q * K) - yp[(size_t)q * ld + r]));
        }
        worst = std::max(worst, e / std::sqrt(wn * K / 3));
        for (int q = 0; q <= n; q++)
          for (int r = q < n ? R : 0; r < ld; r++) clean = clean && yp[(size_t)q * ld + r] == MARK;
        cases++;
      }
    verdict("dec_mat", f.name, worst, 2e-3, clean);
  }
  // dec_moe: experts with 1..W users, both gate / up layouts, the three activations
  for (const BenchFmt& f : all) {
    double worst = 0;
    for (const bool fused : {false, true})
      for (const int W : {1, 2, 3, 5, 8}) {
        const int h = 640, K = 4, act = W % 3;
        const int Ic = is_dense(f.kind) ? 264 : 320;  // both the gate rows and the down input length
        const float gc = 5.f, uc = 4.f;
        a.off = 0;
        std::vector<Weight> m;
        m.reserve(3 * K);
        std::vector<GpuHalf::Exp> ex(K);
        const GpuHalf::Exp* ep[4];
        for (int e = 0; e < K; e++) {
          const size_t i = m.size();
          if (fused) m.push_back(a.make(f.kind, 2 * Ic, h));
          else m.push_back(a.make(f.kind, Ic, h)), m.push_back(a.make(f.kind, Ic, h));
          m.push_back(a.make(f.kind, h, Ic));
          ex[e].gate = &m[i], ex[e].up = fused ? nullptr : &m[i + 1], ex[e].down = &m.back();
          for (int p = 0; p < W; p++)
            if (e == 0 || (p + e) % (e + 1) == 0) ex[e].pos.push_back(p), ex[e].row.push_back(p * K + e);
          ep[e] = &ex[e];
        }
        std::vector<float> wts((size_t)W * K, 0.f);
        for (int e = 0; e < K; e++)
          for (int r : ex[e].row) wts[r] = 0.2f + 0.1f * (float)e;
        if (!g.dec_begin_pass((size_t)24 << 20)) return 1;
        const size_t x = g.dec_alloc((size_t)W * h * 2), y = g.dec_alloc((size_t)W * h * 4), so = g.dec_alloc((size_t)8 << 20);
        _Float16* xp = (_Float16*)g.dec_ptr(x);
        for (int i = 0; i < W * h; i++) xp[i] = (_Float16)nd(rng);
        if (!g.dec_cb_open() ||
            !g.dec_moe(W, h, K, Ic, 0, act, gc, uc, x, ep, K, nullptr, nullptr, nullptr, wts.data(), nullptr, y, so, so + ((size_t)8 << 20)) ||
            !g.dec_cb_commit_wait())
          return fprintf(stderr, "%s moe: not run\n", f.name), 1;
        const float* yp = (const float*)g.dec_ptr(y);
        std::vector<double> ref((size_t)W * h, 0);
        for (int e = 0; e < K; e++)
          for (size_t u = 0; u < ex[e].pos.size(); u++) {
            const int p = ex[e].pos[u];
            std::vector<_Float16> av(Ic);
            for (int r = 0; r < Ic; r++) {
              const double ga = ref_dot(*ex[e].gate, fused ? 2 * r : r, xp + (size_t)p * h);
              const double ub = ref_dot(fused ? *ex[e].gate : *ex[e].up, fused ? 2 * r + 1 : r, xp + (size_t)p * h);
              double v;
              if (act == 1) v = gc * std::tanh(ga / gc) / (1 + std::exp(-ga)) * uc * std::tanh(ub / uc);
              else if (act == 2) {
                const double gg = std::min(ga, (double)gc);
                v = gg / (1 + std::exp(-gg)) * std::max(-(double)uc, std::min(ub, (double)uc));
              } else v = ga / (1 + std::exp(-ga)) * ub;
              av[r] = (_Float16)v;
            }
            for (int r = 0; r < h; r += 7) ref[(size_t)p * h + r] += wts[ex[e].row[u]] * ref_dot(*ex[e].down, r, av.data());
          }
        double e = 0, ss = 0;
        int cnt = 0;
        for (int p = 0; p < W; p++)
          for (int r = 0; r < h; r += 7) {
            const double v = ref[(size_t)p * h + r];
            e = std::max(e, std::fabs(v - yp[(size_t)p * h + r])), ss += v * v, cnt++;
          }
        worst = std::max(worst, e / std::sqrt(ss / cnt));
        cases++;
      }
    verdict("dec_moe", f.name, worst, 5e-3, true);
  }
  // a pass whose abort flag is up writes nothing
  for (const BenchFmt& f : all) {
    bool clean = true;
    for (int n : {1, 2, 4, 8}) {
      a.off = 0;
      const Weight w = a.make(f.kind, 300, 512);
      if (!g.dec_begin_pass((size_t)8 << 20)) return 1;
      const size_t x = g.dec_alloc((size_t)n * 512 * 2), y = g.dec_alloc((size_t)n * 300 * 4);
      float* yp = (float*)g.dec_ptr(y);
      std::fill(yp, yp + (size_t)n * 300, MARK);
      if (!g.dec_cb_open() || !g.dec_mat(w, 300, n, x, y, 300)) return 1;
      *(uint32_t*)g.dec_ptr(0) = 1u;
      if (!g.dec_cb_commit_wait()) return 1;
      for (int i = 0; i < n * 300; i++) clean = clean && yp[i] == MARK;
      cases++;
    }
    verdict("abort_flag", f.name, 0, 1, clean);
  }
  printf("{\"cases\":%d,\"pass\":%s}\n", cases, fail ? "false" : "true");
  return fail ? 1 : 0;
}

int main(int argc, char** argv) {
  int reps = 21, only_w = 0;
  bool do_check = false;
  std::string only_fmt, only_mode;
  for (int i = 1; i < argc; i++) {
    const std::string s = argv[i];
    if (s == "--check") do_check = true;
    else if (s == "--reps" && i + 1 < argc) reps = std::max(1, atoi(argv[++i]));
    else if (s == "--w" && i + 1 < argc) only_w = atoi(argv[++i]);
    else if (s == "--fmt" && i + 1 < argc) only_fmt = argv[++i];
    else if (s == "--mode" && i + 1 < argc) only_mode = argv[++i];
    else return fprintf(stderr, "usage: gpu_bw_bench [--reps N] [--fmt NAME] [--mode mat|moe|moe_fused] [--w 1|2|4|8] | --check\n"), 2;
  }
  GpuHalf g;
  if (!g.init() || !g.dec_ready()) return printf("{\"gpu\":false}\n"), 0;
  Arena a;
  if (!a.init((size_t)480 << 20) || !g.wrap(a.base, a.cap)) return fprintf(stderr, "region not wrapped\n"), 1;
  return do_check ? check(g, a) : bench(g, a, reps, only_fmt, only_mode, only_w);
}
