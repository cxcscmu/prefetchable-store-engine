// Native MXFP4 decoding, dispatch and shared MoE extensions; no model files required.
#include "dmeng/core.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <unistd.h>

using namespace dm;
static void check(bool ok, const char* what) {
  if (!ok) { fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
static float decode(unsigned c) {
  const float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  return (c & 8) ? -mag[c & 7] : mag[c & 7];
}
static void kernels() {
  std::mt19937 rng(123);
  for (int K : {64, 192, 320, 2048}) {
    constexpr int R = 5;
    std::vector<uint8_t> c(R * K / 2), s(R * K / 32);
    for (auto& v : c) v = rng();
    for (auto& v : s) v = 120 + rng() % 15;
    std::vector<float> x(K), y(R), ref(R);
    Weight w; w.kind = Weight::MXFP4; w.rows = R; w.cols = K; w.c = c.data(); w.s = s.data();
    check(w.quantised() && w.bytes() == c.size() + s.size(), "weight metadata");
    for (Prec p : {Prec::I16, Prec::I8, Prec::F16}) {
      XBuf q; q.init(K, p);
      for (auto& v : x) v = ((int)(rng() % 2001) - 1000) / 333.f;
      q.prep(x.data(), K);
      mv(w, 1, R, &q.q, x.data(), y.data());
      // Independent scalar oracle uses the actual prepared activations, isolating kernel error.
      for (int r = 1; r < R; r++) {
        double sum = 0, norm = 0;
        for (int j = 0; j < K; j++) {
          float a = p == Prec::F16 ? (float)q.q.fn[j] :
              (p == Prec::I8 ? q.q.hn[j] : 256 * q.q.hn[j] + q.q.ln[j]) * q.q.d[j / 64];
          float v = decode((c[r * K / 2 + j / 2] >> (4 * (j & 1))) & 15) * std::ldexp(1.f, s[r * K / 32 + j / 32] - 127);
          sum += (double)v * a; norm += std::fabs((double)v * a);
        }
        check(std::fabs(y[r - 1] - sum) <= 2e-6 * norm + 1e-6, "prepared-input oracle / row offsets");
      }
      mv(w, 1, R, nullptr, x.data(), ref.data(), true);
      for (int r = 1; r < R; r++) {
        double sum = 0, norm = 0;
        for (int j = 0; j < K; j++) {
          double v = decode((c[r * K / 2 + j / 2] >> (4 * (j & 1))) & 15) * std::ldexp(1.f, s[r * K / 32 + j / 32] - 127) * (double)x[j];
          sum += v; norm += std::fabs(v);
        }
        check(std::fabs(ref[r - 1] - sum) < 3e-6 * norm + 1e-6, "fp32 reference oracle");
      }
    }
  }
  // Every nibble, at both positions, with every UE8M0 scale (including 0 and 255).
  for (Prec p : {Prec::I16, Prec::I8, Prec::F16}) {
    XBuf q; q.init(64, p);
    uint8_t c[32] = {}, s[2] = {};
    float x[64] = {}, y;
    for (int e = 0; e < 256; e++) for (int code = 0; code < 16; code++) for (int j : {0, 1, 32, 63}) {
      std::fill(c, c + 32, 0); std::fill(x, x + 64, 0.f);
      c[j / 2] = code << (4 * (j & 1)); s[0] = s[1] = e;
      // Small exactly representable input avoids overflow even at scale 254.
      x[j] = .125f; q.prep(x, 64);
      mv_mxfp4(c, s, 64, 0, 1, q.q, &y);
      float want = e == 255 ? 0.f : std::ldexp(decode(code) * .125f, e - 127);
      check(y == want || std::fabs(y - want) <= std::fabs(want) * 2e-6f, "all codes/scales and nibble order");
    }
  }
  puts("MXFP4: I16/I8/F16, scalar reference, row ranges, all codes and scales PASS");
}

static void activation() {
  Pool pool(2);
  std::vector<float> gate(64 * 64, 0.f), up(64 * 64, 0.f), dn(64 * 64, 0.f), fused(128 * 64, 0.f);
  std::vector<float> x(64, 1.f), act(64), out(64);
  for (int j = 0; j < 64; j++) {
    gate[j * 64 + j] = (j % 9) - 4.f;
    up[j * 64 + j] = (j % 7) - 3.f;
    dn[j * 64 + j] = 1;
    fused[2 * j * 64 + j] = gate[j * 64 + j];
    fused[(2 * j + 1) * 64 + j] = up[j * 64 + j];
  }
  auto weight = [](const float* data, int rows) {
    Weight w; w.kind = Weight::F32; w.rows = rows; w.cols = 64; w.w = data; return w;
  };
  XBuf buf; buf.init(64, Prec::I16);
  ExpertStep step; step.pool = &pool; step.IA = step.H = 64; step.ref = true;
  step.clamped_act = true; step.gcap = 2; step.ucap = 1;
  step.xf = x.data(); step.actf = act.data(); step.eout = out.data(); step.act = &buf;
  for (bool is_fused : {false, true}) for (unsigned arms : {0u, (unsigned)STEP_RERUN}) {
    ExpertJob job; job.inter = 64; job.gu = weight(is_fused ? fused.data() : gate.data(), is_fused ? 128 : 64);
    if (!is_fused) job.up = weight(up.data(), 64);
    job.dn = weight(dn.data(), 64); step.arms = arms;
    expert_step(step, &job, 1);
    for (int j = 0; j < 64; j++) {
      float expected = silu(std::min((j % 9) - 4.f, 2.f)) * std::clamp((j % 7) - 3.f, -1.f, 1.f);
      check(std::fabs(out[j] - expected) < 1e-6f, "clamped activation fused/separate and rerun paths");
    }
  }
  puts("Activation: fused/separate, rerun paths, upper gate cap and signed up clamp PASS");
}
static void moe() {
  ExpertFormat f, alias;
  std::string err;
  check(parse_expert_format("mxfp4_g32", 64, 64, f, err), "format parser");
  check(parse_expert_format("mxfp4", 64, 64, alias, err) && alias.rec == f.rec, "format alias");
  check(!parse_expert_format("mxfp4", 63, 64, alias, err), "invalid dimensions");
  std::vector<uint8_t> record(f.rec, 0);
  Weight gu, up, dn; StoreView{record.data(), &f}.mats(gu, up, dn);
  check(gu.kind == Weight::MXFP4 && up.kind == Weight::NONE && dn.kind == Weight::MXFP4 &&
        gu.c == record.data() && gu.s == record.data() + 4096 && dn.c == record.data() + 4352 &&
        dn.s == record.data() + 6400 && f.rec == 6528, "record layout");
  char path[] = "/tmp/dmeng-mxfp4-XXXXXX";
  check(mkdtemp(path), "temporary store");
  { std::ofstream file(std::string(path) + "/layer_00.bin", std::ios::binary);
    for (int e = 0; e < 10; e++) file.write((const char*)record.data(), record.size()); }
  ModelInfo info; info.hidden = 64; info.layers = info.steps = 1; info.experts = 10; info.top_k = 4;
  info.step_layer = {0}; info.step_pass = {-1}; info.formats = {f}; info.layer_fmt = {0};
  info.layer_file = "layer_%02d.bin"; info.shared_inter = 64;
  CoreOpts opts; opts.mem = Mem::PLAIN; opts.cache_gb = .001; opts.evict = "freq";
  opts.layer_caps = "none";
  std::vector<float> id(64 * 64, 0.f), router(10 * 64, 0.f), x(64, 4.f), y(64);
  for (int j = 0; j < 64; j++) id[j * 64 + j] = 1;
  Weight identity; identity.kind = Weight::F32; identity.rows = identity.cols = 64; identity.w = id.data();
  Weight rw; rw.kind = Weight::F32; rw.rows = 10; rw.cols = 64; rw.w = router.data();
  for (auto rule : {MoeView::SOFTMAX_TOPK_RENORM, MoeView::SIGMOID_BIAS_TOPK_SCALED, MoeView::SQRTSOFTPLUS_BIAS_TOPK_SCALED}) {
    Core core; check(core.init(info, opts, path, err), err.c_str());
    MoeView v; v.rule = rule; v.router = &rw; v.shared = true;
    v.sh_gate = v.sh_up = v.sh_down = &identity;
    v.act = MoeView::CLAMPED_SWIGLU; v.gate_cap = 2; v.up_cap = 1;
    v.route_scale = rule == MoeView::SIGMOID_BIAS_TOPK_SCALED ? 8.f : rule == MoeView::SQRTSOFTPLUS_BIAS_TOPK_SCALED ? 1.5f : 1.f;
    for (int e = 0; e < 10; e++) {
      float p = e >= 5 ? .0001f : e == 4 ? .05f : (4 - e) / 10.f;
      router[e * 64] = (rule == MoeView::SOFTMAX_TOPK_RENORM ? std::log(p) :
        rule == MoeView::SIGMOID_BIAS_TOPK_SCALED ? std::log(p / (1 - p)) : std::log(std::expm1(p * p))) / 4;
    }
    core.ns.on = true; core.ns.dynk_thr = .69; core.ns.read_w = 0;
    core.token_start(0, 0, nullptr); core.moe_step(0, x.data(), y.data(), v);
    check(core.ns.n_full == 2, "dynk relative mass keeps two experts");
    float sum = 0; for (float w : core.pw) sum += w;
    check(std::fabs(sum - v.route_scale) < 1e-6f, "routed weight sum");
    for (float a : y) check(std::fabs(a - silu(2.f)) < 1e-5f, "unconditional shared clamped activation");
    if (rule == MoeView::SOFTMAX_TOPK_RENORM) {
      v.renorm = false;
      auto before = core.ns.n_full;
      core.moe_step(0, x.data(), y.data(), v);
      check(core.ns.n_full - before == 2, "dynk uses actual unrenormalised top-K mass");
      v.renorm = true;
      core.moe_step(0, x.data(), y.data(), v);
    }
    core.ns.on = false;
    const float* xs[] = {x.data(), x.data()}; std::vector<float> y2(64); float* ys[] = {y.data(), y2.data()};
    int32_t picks[8]; float weights[8];
    core.moe_chunk(0, 2, xs, ys, v, picks, weights);
    for (int i = 0; i < 8; i++) check(picks[i] == i % 4 && std::fabs(weights[i] - core.pw[i % 4]) < 1e-6f, "chunk routing parity");
    for (float a : y2) check(std::fabs(a - silu(2.f)) < 1e-5f, "chunk shared clamped activation");
    if (rule == MoeView::SQRTSOFTPLUS_BIAS_TOPK_SCALED) {
      float bias[10] = {0, 0, 0, 0, .5f};
      v.router_bias = bias; core.ns.on = true; core.ns.dynk_thr = 0;
      core.ns.sticky_beta = .3; core.ns.sticky_unbiasw = 0;
      core.moe_step(0, x.data(), y.data(), v);
      const int expected[] = {0, 1, 4, 2};
      const float score[] = {.4f, .3f, .05f, .2f};
      for (int j = 0; j < 4; j++) {
        check(core.picks[j] == expected[j], "sqrtsoftplus biased sticky selection");
        check(std::fabs(core.pw[j] - score[j] / .95f * 1.5f) < 1e-6f, "sticky never changes sqrtsoftplus weights");
      }
    }
  }
  std::filesystem::remove_all(path);
  puts("MoE: relative mass at sums 1/8/1.5, chunk routing, clamped SwiGLU, unconditional shared expert PASS");
  puts("Store: MXFP4 aliases, record offsets and views PASS");
}
int main() { kernels(); activation(); moe(); puts("mxfp4_check: PASS"); }
