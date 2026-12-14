// Native MXFP4 decoding, dispatch and shared MoE extensions; no model files required.
// MXFP4_MSB2 (the 2-plane store's coarse tier): the kernel against MXFP4 on e2m1_msb2 codes (bit for bit, every
// precision), a scalar oracle, every nibble and scale; a record's Plane 0 prefix against the full record; and the store
// end to end (DMENG_2PLANE_DIR with a .tpmap plane map: coarse reads, Plane 1 completed on demand, the same outputs as
// the plain store).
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
// ---------------------------------------------------------------------------------------------- MXFP4_MSB2
static uint8_t coarse_byte(uint8_t b) { return (uint8_t)(e2m1_msb2(b & 15) | (e2m1_msb2(b >> 4) << 4)); }
// a record's 2-plane form (tools/repack_2plane): segments {offset, bytes, codes?} tiling it; Plane 0 = each segment in
// order (codes: tp_split_codes' Plane 0, raw as is), then the code regions' Plane 1 halves
struct TpSeg { size_t off, n; bool codes; };
static std::vector<uint8_t> to_2plane(const std::vector<uint8_t>& rec, const std::vector<TpSeg>& seg, size_t& p0) {
  std::vector<uint8_t> out(rec.size()), lo(rec.size());
  size_t a = 0, b = 0;
  for (const TpSeg& g : seg) {
    if (g.codes) {
      tp_split_codes(rec.data() + g.off, g.n, out.data() + a, lo.data() + b);
      a += g.n / 2, b += g.n / 2;
    } else {
      std::memcpy(out.data() + a, rec.data() + g.off, g.n);
      a += g.n;
    }
  }
  std::memcpy(out.data() + a, lo.data(), b);
  p0 = a;
  return out;
}
// Plane 0 at the front of a buffer -> the coarse record in place (the store's Readers do the same)
static void expand_inplace(uint8_t* buf, const std::vector<TpSeg>& seg) {
  std::vector<size_t> p0off(seg.size());
  size_t a = 0;
  for (size_t i = 0; i < seg.size(); i++) p0off[i] = a, a += seg[i].codes ? seg[i].n / 2 : seg[i].n;
  for (size_t i = seg.size(); i-- > 0;) {
    if (seg[i].codes) tp_expand_p0(buf + p0off[i], seg[i].n, buf + seg[i].off);
    else std::memmove(buf + seg[i].off, buf + p0off[i], seg[i].n);
  }
}
static std::vector<TpSeg> mx_segments(const ExpertFormat& f) {  // gate_up codes | scales | down codes | scales
  const size_t n = (size_t)f.H * f.I;
  return {{f.gu_c, n, true}, {f.gu_s, f.dn_c - f.gu_s, false}, {f.dn_c, n / 2, true}, {f.dn_s, f.rec - f.dn_s, false}};
}

static void msb2_kernels() {
  std::mt19937 rng(321);
  Weight k;
  k.kind = Weight::MXFP4_MSB2;
  k.rows = 2;
  k.cols = 64;
  check(k.quantised() && k.msb2() && k.bytes() == 2 * 32 + 2 * 2, "MXFP4_MSB2 metadata");
  check(Weight::msb2_of(Weight::MXFP4) == Weight::MXFP4_MSB2 && Weight::full_of(Weight::MXFP4_MSB2) == Weight::MXFP4 &&
        Weight::msb2_of(Weight::AFF4) == Weight::AFF4_MSB2, "MSB2 kind mapping");
  double e2 = 0, r2 = 0;
  for (int K : {64, 192, 320, 2048}) {
    constexpr int R = 5;
    std::vector<uint8_t> c(R * K / 2), cc(c.size()), lo(c.size()), p0(c.size() / 2), p1(c.size() / 2), s(R * K / 32);
    for (auto& v : c) v = rng();
    for (auto& v : s) v = 120 + rng() % 15;
    for (size_t i = 0; i < c.size(); i++) cc[i] = coarse_byte(c[i]);
    tp_split_codes(c.data(), c.size(), p0.data(), p1.data());
    tp_expand_p0(p0.data(), c.size(), lo.data());  // the codes as Plane 0 alone leaves them
    std::vector<float> x(K), y(R), yc(R), yl(R), yf(R);
    Weight w; w.kind = Weight::MXFP4_MSB2; w.rows = R; w.cols = K; w.c = c.data(); w.s = s.data();
    Weight wl = w; wl.c = lo.data();
    for (Prec p : {Prec::I16, Prec::I8, Prec::F16}) {
      XBuf q; q.init(K, p);
      for (auto& v : x) v = ((int)(rng() % 2001) - 1000) / 333.f;
      q.prep(x.data(), K);
      mv(w, 1, R, &q.q, nullptr, y.data());
      mv_mxfp4(cc.data(), s.data(), K, 1, R, q.q, yc.data());
      mv(wl, 1, R, &q.q, nullptr, yl.data());
      check(std::memcmp(y.data(), yc.data(), 4 * (R - 1)) == 0, "MXFP4_MSB2 = MXFP4 on e2m1_msb2 codes, bit for bit");
      check(std::memcmp(y.data(), yl.data(), 4 * (R - 1)) == 0, "MXFP4_MSB2 on Plane 0's codes = on the full codes");
      for (int r = 1; r < R; r++) {  // the prepared-input oracle on the coarse values
        double sum = 0, norm = 0, full = 0;
        for (int j = 0; j < K; j++) {
          float a = p == Prec::F16 ? (float)q.q.fn[j] :
              (p == Prec::I8 ? q.q.hn[j] : 256 * q.q.hn[j] + q.q.ln[j]) * q.q.d[j / 64];
          const unsigned code = (c[r * K / 2 + j / 2] >> (4 * (j & 1))) & 15;
          const float sc = std::ldexp(1.f, s[r * K / 32 + j / 32] - 127);
          float v = decode(e2m1_msb2((uint8_t)code)) * sc;
          sum += (double)v * a; norm += std::fabs((double)v * a);
          full += (double)decode(code) * sc * x[j];
        }
        check(std::fabs(y[r - 1] - sum) <= 2e-6 * norm + 1e-6, "MXFP4_MSB2 prepared-input oracle");
        if (p == Prec::I16) e2 += (y[r - 1] - full) * (y[r - 1] - full), r2 += full * full;
      }
    }
  }
  const double ec = std::sqrt(e2 / r2);
  printf("{\"mxfp4_msb2_rel_rms_err_coarse_vs_full\":%.4f}\n", ec);
  // uniform nibbles: the midpoint tier's expected relative rms error is sqrt(1.3125 / 8.5625) = 0.39 (measured 0.21 here:
  // few rows, the sums dominated by the largest UE8M0 scales); the bounds only say the tier coarsens and stays sane
  check(ec > 0.1 && ec < 0.6, "MXFP4_MSB2 coarse-tier error in its expected range");
  for (Prec p : {Prec::I16, Prec::I8, Prec::F16}) {  // every nibble, both positions, every scale
    XBuf q; q.init(64, p);
    uint8_t c[32] = {}, s[2] = {};
    float x[64] = {}, y;
    for (int e = 0; e < 256; e++) for (int code = 0; code < 16; code++) for (int j : {0, 1, 32, 63}) {
      std::fill(c, c + 32, 0); std::fill(x, x + 64, 0.f);
      c[j / 2] = code << (4 * (j & 1)); s[0] = s[1] = e;
      x[j] = .125f; q.prep(x, 64);
      mv_mxfp4_msb2(c, s, 64, 0, 1, q.q, &y);
      // (the other nibbles are code 0: coarse 1.0 each, with x 0 there)
      float want = e == 255 ? 0.f : std::ldexp(decode(e2m1_msb2((uint8_t)code)) * .125f, e - 127);
      check(y == want || std::fabs(y - want) <= std::fabs(want) * 2e-6f, "MXFP4_MSB2 all codes/scales");
    }
  }
  // a record: the Plane 0 prefix expanded in place = the record with every code's low two bits 0 and every scale exact;
  // its MSB2 matrices give the full record's MSB2 outputs; both planes give the record back
  ExpertFormat f;
  std::string err;
  check(parse_expert_format("mxfp4_g32", 128, 64, f, err), "format parser");
  std::vector<uint8_t> rec(f.rec);
  for (auto& v : rec) v = rng();
  for (size_t i = f.gu_s; i < f.dn_c; i++) rec[i] = 120 + rng() % 15;
  for (size_t i = f.dn_s; i < f.rec; i++) rec[i] = 120 + rng() % 15;
  const auto seg = mx_segments(f);
  size_t p0 = 0;
  std::vector<uint8_t> tp = to_2plane(rec, seg, p0), coarse(f.rec, 0xEE), back(f.rec);
  check(p0 == f.rec - (size_t)f.H * f.I * 3 / 4, "Plane 0: half the codes plus every scale");
  std::memcpy(coarse.data(), tp.data(), p0);
  expand_inplace(coarse.data(), seg);
  for (const TpSeg& g : seg)
    for (size_t i = g.off; i < g.off + g.n; i++)
      check(coarse[i] == (g.codes ? (uint8_t)(rec[i] & 0xCC) : rec[i]), "coarse record from the Plane 0 prefix");
  back = coarse;
  for (size_t i = 0, b = 0; i < seg.size(); i++)
    if (seg[i].codes) tp_merge_p1(tp.data() + p0 + b, seg[i].n, back.data() + seg[i].off), b += seg[i].n / 2;
  check(back == rec, "Plane 1 completes the record bit for bit");
  Weight g0, u0, d0, g1, u1, d1;
  StoreView{rec.data(), &f}.mats(g0, u0, d0);
  StoreView{coarse.data(), &f}.mats(g1, u1, d1);
  for (Weight* m : {&g0, &d0, &g1, &d1}) m->kind = Weight::msb2_of(m->kind);
  XBuf qg, qd; qg.init(f.H, Prec::I16); qd.init(f.I, Prec::I16);
  std::vector<float> xg(f.H), xd(f.I), ya(2 * f.I), yb(2 * f.I), za(f.H), zb(f.H);
  for (auto& v : xg) v = ((int)(rng() % 2001) - 1000) / 333.f;
  for (auto& v : xd) v = ((int)(rng() % 2001) - 1000) / 333.f;
  qg.prep(xg.data(), f.H); qd.prep(xd.data(), f.I);
  mv(g0, 0, 2 * f.I, &qg.q, nullptr, ya.data()); mv(g1, 0, 2 * f.I, &qg.q, nullptr, yb.data());
  mv(d0, 0, f.H, &qd.q, nullptr, za.data()); mv(d1, 0, f.H, &qd.q, nullptr, zb.data());
  check(ya == yb && za == zb, "MSB2 matrices of the Plane 0 prefix = of the full record");
  puts("MXFP4_MSB2: = MXFP4 on e2m1_msb2 codes (I16/I8/F16), oracle, all codes/scales, Plane 0 prefix record PASS");
}

// the store end to end: a layer in DMENG_2PLANE_DIR with its .tpmap; picks of rank >= prog_fine read as Plane 0 alone and
// computed as MXFP4_MSB2, the others completed with Plane 1; then every pick full (prog_fine 0: Plane 1 read on demand).
// Each step's outputs bit for bit the plain store's with the same settings.
static void two_plane_store() {
  ExpertFormat f;
  std::string err;
  check(parse_expert_format("mxfp4_g32", 64, 64, f, err), "format parser");
  const auto seg = mx_segments(f);
  std::mt19937 rng(77);
  char base[] = "/tmp/dmeng-mxfp4-2p-XXXXXX";
  check(mkdtemp(base), "temporary store");
  const std::string plain = std::string(base) + "/plain", twop = std::string(base) + "/twop";
  std::filesystem::create_directories(plain);
  std::filesystem::create_directories(twop);
  {
    std::ofstream a(plain + "/layer_00.bin", std::ios::binary), b(twop + "/layer_00.bin", std::ios::binary);
    for (int e = 0; e < 10; e++) {
      std::vector<uint8_t> rec(f.rec);
      for (auto& v : rec) v = rng();
      for (size_t i = f.gu_s; i < f.dn_c; i++) rec[i] = 122 + rng() % 6;
      for (size_t i = f.dn_s; i < f.rec; i++) rec[i] = 122 + rng() % 6;
      size_t p0 = 0;
      const auto tp = to_2plane(rec, seg, p0);
      a.write((const char*)rec.data(), rec.size());
      b.write((const char*)tp.data(), tp.size());
    }
    std::ofstream m(twop + "/layer_00.bin.tpmap");
    m << "DMTP1 " << f.rec << "\n";
    for (const TpSeg& g : seg) m << (g.codes ? "C " : "R ") << g.n << "\n";
  }
  ModelInfo info; info.hidden = 64; info.layers = info.steps = 1; info.experts = 10; info.top_k = 4;
  info.step_layer = {0}; info.step_pass = {-1}; info.formats = {f}; info.layer_fmt = {0};
  info.layer_file = "layer_%02d.bin"; info.shared_inter = 64;
  CoreOpts opts; opts.mem = Mem::PLAIN; opts.cache_gb = .001; opts.evict = "freq"; opts.layer_caps = "none";
  std::vector<float> id(64 * 64, 0.f), router(10 * 64, 0.f), x(64);
  for (int j = 0; j < 64; j++) id[j * 64 + j] = 1, x[j] = ((int)(rng() % 2001) - 1000) / 500.f;
  Weight identity; identity.kind = Weight::F32; identity.rows = identity.cols = 64; identity.w = id.data();
  Weight rw; rw.kind = Weight::F32; rw.rows = 10; rw.cols = 64; rw.w = router.data();
  for (int e = 0; e < 10; e++) router[e * 64] = (e < 4 ? 4 - e : -4) / 4.f;  // picks 0, 1, 2, 3 (with x[0] > 0)
  x[0] = 4.f;
  auto run = [&](bool two, std::vector<float>& y1, std::vector<float>& y2, int& coarse_after_1, int& coarse_after_2) {
    if (two) setenv("DMENG_2PLANE_DIR", twop.c_str(), 1);
    else unsetenv("DMENG_2PLANE_DIR");
    Core core;
    check(core.init(info, opts, plain, err), err.c_str());
    check(core.cache.two_plane == two, "2-plane detection from the .tpmap plane map");
    MoeView v; v.rule = MoeView::SOFTMAX_TOPK_RENORM; v.router = &rw; v.shared = true;
    v.sh_gate = v.sh_up = v.sh_down = &identity; v.act = MoeView::CLAMPED_SWIGLU; v.gate_cap = 2; v.up_cap = 1;
    core.ns.on = true; core.ns.dynk_thr = 0; core.ns.read_w = 0; core.ns.prog_fine = 2;
    auto coarse = [&]() {
      int n = 0;
      if (two)
        for (uint8_t t : core.cache.tp_tier[0]) n += t == 1;
      return n;
    };
    y1.assign(64, 0.f); y2.assign(64, 0.f);
    core.token_start(0, 0, nullptr); core.moe_step(0, x.data(), y1.data(), v);
    coarse_after_1 = coarse();
    core.ns.prog_fine = 0;
    core.token_start(1, 0, nullptr); core.moe_step(0, x.data(), y2.data(), v);
    coarse_after_2 = coarse();
    check(core.picks[0] == 0 && core.picks[1] == 1 && core.picks[2] == 2 && core.picks[3] == 3, "the picks");
  };
  std::vector<float> a1, a2, b1, b2;
  int c1 = 0, c2 = 0, d1 = 0, d2 = 0;
  run(false, a1, a2, c1, c2);
  run(true, b1, b2, d1, d2);
  unsetenv("DMENG_2PLANE_DIR");
  printf("{\"two_plane_store\":{\"coarse_slots_after_prog2\":%d,\"coarse_slots_after_full\":%d}}\n", d1, d2);
  check(d1 == 2, "ranks 2 and 3 read as Plane 0 alone");
  check(d2 == 0, "every held record completed by Plane 1 once used in full");
  check(a1 == b1, "coarse tier (prog_fine 2): 2-plane store = plain store, bit for bit");
  check(a2 == b2, "full (Plane 1 merged on demand): 2-plane store = plain store, bit for bit");
  bool moved = false;
  for (int j = 0; j < 64; j++) moved |= a1[j] != a2[j];
  check(moved, "the coarse tier changes the outputs (the experts are not zero)");
  std::filesystem::remove_all(base);
  puts("Store: MXFP4 2-plane (sidecar plane map), coarse reads, on-demand Plane 1, = plain store PASS");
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
int main() { kernels(); msb2_kernels(); activation(); moe(); two_plane_store(); puts("mxfp4_check: PASS"); }
