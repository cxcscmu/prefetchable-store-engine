// Step 3B: Single-Copy Prefix-Compatible 2-Plane Progressive Expert Verification & NEON Benchmark
// Reads real AFF4 expert records from local/q4/hub/store/layer_00.bin (read-only), splits codes into
// Plane 0 (2-bit MSB) + Plane 1 (2-bit LSB) with 0.0% disk bloat, verifies bit-exact reconstruction,
// verifies ARM NEON mv_aff2_p0 against scalar fp32 reference, and benchmarks 40-layer-equivalent RAM
// compute speed (mv_aff4 vs mv_aff2_p0 vs mixed 2-fine+6-coarse) and Plane0+Plane1->AFF4 promotion.
// First, on a small synthetic store (no model needed): the confidence gate of the 2-plane store's speculative reads and
// its byte counters (gate_check). `bench_prog_2plane --gate-only` stops after it.
#include <dirent.h>
#include <arm_neon.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "dmeng/kernels.h"
#include "dmeng/pool.h"
#include "dmeng/store.h"
#include "dmeng/weights.h"

using namespace dm;

// Split AFF4 codes [n_bytes] (32 bytes = 64 weights per group) into:
//   p0 [n_bytes / 2]: 16 bytes per group; byte i holds q_hi for weights (2i, 2i+1, 32+2i, 32+2i+1)
//                     matching XQ's (h0, h1, h2, h3) 16-byte lanes directly!
//   p1 [n_bytes / 2]: 16 bytes per group; exact matching 2-bit LSBs (0.00% disk bloat).
static void split_aff4_2plane(const uint8_t* src, size_t n_bytes, uint8_t* p0, uint8_t* p1) {
  const size_t ng = n_bytes / 32;
  for (size_t g = 0; g < ng; g++) {
    const uint8_t* sg = src + g * 32;
    uint8_t* d0 = p0 + g * 16;
    uint8_t* d1 = p1 + g * 16;
    for (int i = 0; i < 16; i++) {
      const uint8_t a = sg[i], b = sg[16 + i];
      const uint8_t q0 = a & 15, q1 = a >> 4, q2 = b & 15, q3 = b >> 4;
      d0[i] = (uint8_t)((q0 >> 2) | ((q1 >> 2) << 2) | ((q2 >> 2) << 4) | ((q3 >> 2) << 6));
      d1[i] = (uint8_t)((q0 & 3) | ((q1 & 3) << 2) | ((q2 & 3) << 4) | ((q3 & 3) << 6));
    }
  }
}

static void reconstruct_aff4_from_2plane(const uint8_t* p0, const uint8_t* p1, size_t n2, uint8_t* dst) {
  const size_t ng = n2 / 16;
  const uint8x16_t m0 = vdupq_n_u8(0x03), m1 = vdupq_n_u8(0x0C), m2 = vdupq_n_u8(0x30), m3 = vdupq_n_u8(0xC0);
  for (size_t g = 0; g < ng; g++) {
    uint8x16_t v0 = vld1q_u8(p0 + g * 16);
    uint8x16_t v1 = vld1q_u8(p1 + g * 16);
    uint8x16_t q0 = vorrq_u8(vshlq_n_u8(vandq_u8(v0, m0), 2), vandq_u8(v1, m0));
    uint8x16_t q1 = vorrq_u8(vshlq_n_u8(vandq_u8(v0, m1), 4), vshlq_n_u8(vandq_u8(v1, m1), 2));
    uint8x16_t q2 = vorrq_u8(vshrq_n_u8(vandq_u8(v0, m2), 2), vshrq_n_u8(vandq_u8(v1, m2), 4));
    uint8x16_t q3 = vorrq_u8(vandq_u8(v0, m3), vshrq_n_u8(vandq_u8(v1, m3), 2));
    vst1q_u8(dst + g * 32, vorrq_u8(q0, q1));
    vst1q_u8(dst + g * 32 + 16, vorrq_u8(q2, q3));
  }
}

// Scalar reference for Plane 0 (matching XQ's 64-weight group layout)
static void mv_aff2_p0_ref(const uint8_t* p0, const _Float16* s, const _Float16* b, int K, int r0, int r1,
                           const float* x, float* y) {
  const int NG = K / 64, KP = K / 4;
  for (int r = r0; r < r1; r++) {
    const uint8_t* rp = p0 + (size_t)r * KP;
    const _Float16* rs = s + (size_t)r * NG;
    const _Float16* rb = b + (size_t)r * NG;
    float acc = 0.f;
    for (int g = 0; g < NG; g++) {
      float sum_cx = 0.f, sum_x = 0.f;
      const uint8_t* gp = rp + g * 16;
      const float* gx = x + g * 64;
      for (int i = 0; i < 16; i++) {
        const uint8_t byte = gp[i];
        const float q0 = (float)((byte & 3) * 4) + 1.5f;
        const float q1 = (float)(((byte >> 2) & 3) * 4) + 1.5f;
        const float q2 = (float)(((byte >> 4) & 3) * 4) + 1.5f;
        const float q3 = (float)(((byte >> 6) & 3) * 4) + 1.5f;
        // Note XQ packs even weights in [0..15], odd in [16..31], second half even in [32..47], odd in [48..63]
        // Wait: in mv_aff4_i16_pairs, xq_block_i16 already permutes x into XQ's (h0,h1,h2,h3) order, so in natural
        // x order byte i corresponds to weights (2i, 2i+1, 32+2i, 32+2i+1)!
        const float x0 = gx[2 * i], x1 = gx[2 * i + 1], x2 = gx[32 + 2 * i], x3 = gx[32 + 2 * i + 1];
        sum_cx += q0 * x0 + q1 * x1 + q2 * x2 + q3 * x3;
        sum_x += x0 + x1 + x2 + x3;
      }
      acc += sum_cx * (float)rs[g] + sum_x * (float)rb[g];
    }
    y[r - r0] = acc;
  }
}

static inline float32x4_t f16x4_to_f32_local(const _Float16* p) {
  float16x4_t h = vld1_f16((const __fp16*)p);
  return vcvt_f32_f16(h);
}

// Integer ARM NEON SDOT (vdotq_s32) Plane-0 kernel matching mv_aff4_i16_pairs structure (half the weight loads!).
static void mv_aff2_p0_sdot(const uint8_t* p0, const _Float16* scales, const _Float16* biases, int K, int r0, int r1,
                            const XQ& x, float* y) {
  const int NG = K / 64, kp = K / 4;
  const uint8x16_t m03 = vdupq_n_u8(0x03);
  const float32x4_t v4 = vdupq_n_f32(4.0f), v15 = vdupq_n_f32(1.5f);
  for (int r = r0; r + 1 < r1; r += 2) {
    const uint8_t* c0 = p0 + (size_t)r * kp;
    const uint8_t* c1 = c0 + kp;
    const _Float16 *s0 = scales + (size_t)r * NG, *s1 = s0 + NG;
    const _Float16 *b0 = biases + (size_t)r * NG, *b1 = b0 + NG;
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0;
    for (int g = 0; g < NG; g += 4) {
      int32x4_t t0[4], t1[4];
      for (int q = 0; q < 4; q++) {
        const int8_t* xh = x.hp + 64 * (g + q);
        const int8_t* xl = x.lp + 64 * (g + q);
        const int8x16_t h0 = vld1q_s8(xh), h1 = vld1q_s8(xh + 16), h2 = vld1q_s8(xh + 32), h3 = vld1q_s8(xh + 48);
        const int8x16_t l0 = vld1q_s8(xl), l1 = vld1q_s8(xl + 16), l2 = vld1q_s8(xl + 32), l3 = vld1q_s8(xl + 48);
        for (int rr = 0; rr < 2; rr++) {
          const uint8x16_t raw = vld1q_u8((rr ? c1 : c0) + 16 * (g + q));
          const int8x16_t n0 = vreinterpretq_s8_u8(vandq_u8(raw, m03));
          const int8x16_t n1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m03));
          const int8x16_t n2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m03));
          const int8x16_t n3 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 6));
          int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
          a = vdotq_s32(a, n0, h0);
          b = vdotq_s32(b, n0, l0);
          a = vdotq_s32(a, n1, h1);
          b = vdotq_s32(b, n1, l1);
          a = vdotq_s32(a, n2, h2);
          b = vdotq_s32(b, n2, l2);
          a = vdotq_s32(a, n3, h3);
          b = vdotq_s32(b, n3, l3);
          (rr ? t1 : t0)[q] = vaddq_s32(vshlq_n_s32(a, 8), b);
        }
      }
      const float32x4_t xd = vld1q_f32(x.d + g), xg = vld1q_f32(x.gsum + g);
      const float32x4_t sv0 = f16x4_to_f32_local(s0 + g), bv0 = f16x4_to_f32_local(b0 + g);
      const float32x4_t sv1 = f16x4_to_f32_local(s1 + g), bv1 = f16x4_to_f32_local(b1 + g);
      const float32x4_t d0 = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(t0[0], t0[1]), vpaddq_s32(t0[2], t0[3])));
      acc0 = vfmaq_f32(acc0, d0, vmulq_f32(vmulq_f32(sv0, v4), xd));
      acc0 = vfmaq_f32(acc0, vfmaq_f32(bv0, sv0, v15), xg);
      const float32x4_t d1 = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(t1[0], t1[1]), vpaddq_s32(t1[2], t1[3])));
      acc1 = vfmaq_f32(acc1, d1, vmulq_f32(vmulq_f32(sv1, v4), xd));
      acc1 = vfmaq_f32(acc1, vfmaq_f32(bv1, sv1, v15), xg);
    }
    y[r - r0] = vaddvq_f32(acc0);
    y[r + 1 - r0] = vaddvq_f32(acc1);
  }
}

struct P0Exp {
  const uint8_t *gu_p0, *up_p0, *dn_p0;
  const _Float16 *gu_s, *gu_b, *up_s, *up_b, *dn_s, *dn_b;
  int H, I;
};

// The store's speculative reads: which names read Plane 0 alone, what completes them, and that the counters are the bytes
// the readers read. Records: the legacy AFF4 layout, 3 matrices of 2048 code bytes + 256 bytes of scales and biases.
static bool gate_check() {
  constexpr size_t MC = 2048, MS = 256, REC = 3 * (MC + MS), P1 = 3 * MC / 2, P0 = REC - P1;
  constexpr int NE = 32, K = 4;
  int bad = 0, n = 0;
  auto check = [&](bool ok, const char* what) {
    n++;
    if (!ok) bad++, fprintf(stderr, "gate_check: FAIL %s\n", what);
  };
  char base[] = "/tmp/dmeng-2plane-gate-XXXXXX";
  if (!mkdtemp(base)) return false;
  const std::string plain = std::string(base) + "/plain", twop = std::string(base) + "/twop";
  std::filesystem::create_directories(plain);
  std::filesystem::create_directories(twop);
  std::mt19937 rng(7);
  std::vector<uint8_t> recs(NE * REC), planes(NE * REC);
  for (auto& v : recs) v = (uint8_t)rng();
  for (int e = 0; e < NE; e++) {
    const uint8_t* r = recs.data() + e * REC;
    uint8_t *p0 = planes.data() + e * REC, *p1 = p0 + P0;
    for (int k = 0; k < 3; k++, r += MC + MS, p0 += MC / 2 + MS, p1 += MC / 2) {
      tp_split_codes(r, MC, p0, p1);
      std::memcpy(p0 + MC / 2, r + MC, MS);
    }
  }
  for (const auto& [dir, data] : {std::pair<const std::string&, const std::vector<uint8_t>&>{plain, recs}, {twop, planes}}) {
    FILE* f = fopen((dir + "/layer_00.bin").c_str(), "wb");
    check(f && fwrite(data.data(), 1, data.size(), f) == data.size(), "store written");
    if (f) fclose(f);
  }
  setenv("DMENG_2PLANE_DIR", twop.c_str(), 1);
  const char *ALL = "DMENG_2PLANE_COARSEN_PF", *THR = "DMENG_2PLANE_COARSEN_PF_THR";
  auto open = [&](const char* all, const char* thr) {
    all ? setenv(ALL, all, 1) : unsetenv(ALL);
    thr ? setenv(THR, thr, 1) : unsetenv(THR);
    auto c = std::make_unique<Cache>();
    std::string err;
    if (!c->init(1, NE, K, {0}, {0}, {REC}, {1.0}, plain, "layer_%02d.bin", (double)(NE * REC), 2, 1, Mem::PLAIN, false, err)) {
      fprintf(stderr, "gate_check: %s\n", err.c_str());
      c.reset();
    } else if (!c->two_plane) {
      fprintf(stderr, "gate_check: the 2-plane layer was not taken\n");
      c.reset();
    }
    return c;
  };
  // a name of expert e, landed: true if only Plane 0 was read
  auto coarse = [&](Cache& c, int e, int rank, float conf) {
    int s;
    {
      Cache::PfHint h(c, rank, conf);
      s = c.name(0, e, 0, 0);
    }
    if (s < 0) return check(false, "name admitted"), false;
    c.wait(0, s);
    c.unpin_pf(0, s, e);
    return c.tp_tier[0][s] == 1;
  };
  auto same = [&](Cache& c, int e) { return !std::memcmp(c.rec(0, c.slot_of(0, e)), recs.data() + e * REC, REC); };
  auto p0_only = [&](Cache& c, int e) {  // the exact record with the low two bits of every code 0
    const uint8_t *a = c.rec(0, c.slot_of(0, e)), *r = recs.data() + e * REC;
    for (size_t i = 0; i < REC; i++)
      if (a[i] != (i % (MC + MS) < MC ? (uint8_t)(r[i] & 0xCC) : r[i])) return false;
    return true;
  };
  // the default: gated by rank and confidence
  if (auto c = open(nullptr, nullptr)) {
    bool on = false;
    int prog = 0;
    c->fast_on = &on, c->fast_prog = &prog;
    check(!coarse(*c, 0, 0, -1.f), "rank 0 whole");
    check(coarse(*c, 1, 1, -1.f), "exact mode: rank 1 coarse");
    check(coarse(*c, 2, 0, 0.3f), "rank 0, low confidence: coarse");
    check(!coarse(*c, 3, 0, 0.9f), "rank 0, high confidence: whole");
    check(!coarse(*c, 4, -1, -1.f), "a name without rank or confidence: whole");
    prog = 3;
    check(coarse(*c, 5, 1, -1.f), "prog_fine ignored with fast mode off");
    on = true;
    check(!coarse(*c, 6, 2, -1.f), "fast mode, prog 3: rank 2 whole");
    check(coarse(*c, 7, 3, -1.f), "fast mode, prog 3: rank 3 coarse");
    check(same(*c, 0) && same(*c, 3) && p0_only(*c, 1) && p0_only(*c, 7), "record bytes by tier");
    // an urgent read is whole unless the step asks for the coarse tier
    int s = c->victim(0, 0);
    c->issue(0, s, 8, true);
    c->wait(0, s);
    check(c->tp_tier[0][s] == 2 && same(*c, 8), "urgent: whole");
    c->tp_collect();
    check(c->st.coarse_bytes == 4 * P0 && c->st.full_bytes == 5 * REC && c->st.refinement_bytes == 0, "bytes before a promotion");
    // the promotion: at a full-precision run only, once
    c->ensure_full(0, c->slot_of(0, 1));
    c->ensure_full(0, c->slot_of(0, 1));
    c->ensure_full(0, c->slot_of(0, 0));
    check(same(*c, 1), "promoted record = the exact one");
    check(c->st.refinement_bytes == P1 && c->st.n_refined == 1, "one Plane 1 read");
    check(c->rd.bytes.load() == c->st.coarse_bytes + c->st.full_bytes + c->st.refinement_bytes, "counters = the bytes read");
    // leaving the slab: Plane 1 was wasted for a whole read never run in full (3), not for 0, 1 (run) or 2 (never had it)
    for (int e : {0, 1, 2}) c->evict(0, c->slot_of(0, e));
    check(c->st.unnecessary_refinement_bytes == 0, "no waste for what ran, or was coarse");
    c->ran_full(0, c->slot_of(0, 4));
    for (int e : {3, 4}) c->evict(0, c->slot_of(0, e));
    check(c->st.unnecessary_refinement_bytes == P1, "a whole name never run: its Plane 1 wasted");
    printf("{\"two_plane\":%s}\n", c->tp_json().c_str());
  } else bad++;
  // a cancelled coarse name gives back what it queued, and no byte is counted as read
  if (auto c = open(nullptr, nullptr)) {
    c->rd.max_spec = 0;  // (speculative reads stay queued)
    int s;
    {
      Cache::PfHint h(*c, 5);
      s = c->name(0, 9, 0, 0);
    }
    check(s >= 0 && c->st.bytes_pf == P0, "queued coarse bytes");
    check(s >= 0 && c->drop_name(0, s, 9) && c->st.bytes_pf == 0, "cancelled: given back exactly");
    {
      Cache::PfHint h(*c, 5);
      s = c->name(0, 10, 0, 0);
    }
    check(s >= 0 && c->cancel_stale(0) == 1 && c->st.bytes_pf == 0, "cancelled as stale: given back exactly");
    c->tp_collect();
    check(c->st.coarse_bytes == 0 && c->st.full_bytes == 0 && c->st.unnecessary_refinement_bytes == 0, "cancelled: nothing read");
  } else bad++;
  // the overrides
  if (auto c = open("1", nullptr)) check(coarse(*c, 0, 0, 0.9f) && coarse(*c, 1, -1, -1.f), "COARSEN_PF=1: every name coarse");
  else bad++;
  if (auto c = open("0", nullptr)) check(!coarse(*c, 0, 7, 0.1f), "COARSEN_PF=0: every name whole");
  else bad++;
  if (auto c = open("1", "0.2")) check(!coarse(*c, 0, 7, 0.3f) && coarse(*c, 1, 0, 0.1f) && coarse(*c, 2, -1, -1.f), "THR=0.2: the threshold alone");
  else bad++;
  if (auto c = open(nullptr, "0")) check(!coarse(*c, 0, 7, 0.1f), "THR=0: every name whole");
  else bad++;
  for (const char* k : {"DMENG_2PLANE_DIR", ALL, THR}) unsetenv(k);
  std::error_code ec;
  std::filesystem::remove_all(base, ec);
  printf("gate_check: %s (%d/%d checks)\n", bad ? "FAIL" : "PASS", n - std::min(n, bad), n);
  return bad == 0;
}

int main(int argc, char** argv) {
  if (!gate_check()) return 1;
  if (argc > 1 && !std::strcmp(argv[1], "--gate-only")) return 0;
  const std::string hub = argc > 1 ? argv[1] : "local/q4/hub";
  const int threads = argc > 2 ? atoi(argv[2]) : 8;
  const int rounds = argc > 3 ? atoi(argv[3]) : 6;

  std::string res_path = hub + "/resident.res";
  if (DIR* dir = opendir((hub + "/derived").c_str())) {
    while (struct dirent* ent = readdir(dir)) {
      std::string fn(ent->d_name);
      if (fn.rfind("resident_q8.dmres1.", 0) == 0) {
        res_path = hub + "/derived/" + fn;
        break;
      }
    }
    closedir(dir);
  }
  std::map<std::string, std::string> cfg;
  std::string err;
  if (!ResFile::read_cfg(res_path, cfg, err)) {
    fprintf(stderr, "read_cfg failed: %s\n", err.c_str());
    return 1;
  }
  const int H = std::stoi(cfg["hidden"]);
  const int I = std::stoi(cfg["moe_inter"]);
  const size_t rec_bytes = (size_t)std::stoll(cfg["rec_bytes"]);
  const size_t off_gc = (size_t)std::stoll(cfg["off_gate_proj"]);
  const size_t off_gs = (size_t)std::stoll(cfg["soff_gate_proj"]);
  const size_t off_gb = (size_t)std::stoll(cfg["boff_gate_proj"]);
  const size_t off_uc = (size_t)std::stoll(cfg["off_up_proj"]);
  const size_t off_us = (size_t)std::stoll(cfg["soff_up_proj"]);
  const size_t off_ub = (size_t)std::stoll(cfg["boff_up_proj"]);
  const size_t off_dc = (size_t)std::stoll(cfg["off_down_proj"]);
  const size_t off_ds = (size_t)std::stoll(cfg["soff_down_proj"]);
  const size_t off_db = (size_t)std::stoll(cfg["boff_down_proj"]);

  FILE* fp = fopen((hub + "/store/layer_00.bin").c_str(), "rb");
  if (!fp) {
    fprintf(stderr, "cannot open %s/store/layer_00.bin\n", hub.c_str());
    return 1;
  }
  constexpr int N_REAL = 16;
  std::vector<uint8_t> raw_real((size_t)N_REAL * rec_bytes);
  if (fread(raw_real.data(), rec_bytes, N_REAL, fp) != N_REAL) {
    fprintf(stderr, "fread failed\n");
    fclose(fp);
    return 1;
  }
  fclose(fp);

  const size_t gu_cb = (size_t)I * H / 2, dn_cb = (size_t)H * I / 2;
  const size_t gu_sb = (size_t)I * (H / 64) * 2, dn_sb = (size_t)H * (I / 64) * 2;
  const size_t p0_exp_bytes = (gu_cb / 2 + 2 * gu_sb) * 2 + (dn_cb / 2 + 2 * dn_sb);
  const size_t p1_exp_bytes = gu_cb + dn_cb / 2;

  // Verify 0-bloat split & bit-exact reconstruction on all N_REAL experts
  std::vector<uint8_t> p0_chk(gu_cb), p1_chk(gu_cb), rec_chk(gu_cb);
  long mismatch_bytes = 0;
  for (int e = 0; e < N_REAL; e++) {
    const uint8_t* rec = raw_real.data() + (size_t)e * rec_bytes;
    for (auto [off, cb] : std::vector<std::pair<size_t, size_t>>{{off_gc, gu_cb}, {off_uc, gu_cb}, {off_dc, dn_cb}}) {
      split_aff4_2plane(rec + off, cb, p0_chk.data(), p1_chk.data());
      reconstruct_aff4_from_2plane(p0_chk.data(), p1_chk.data(), cb / 2, rec_chk.data());
      for (size_t i = 0; i < cb; i++) mismatch_bytes += (rec_chk[i] != rec[off + i]);
    }
  }

  // Verify NEON mv_aff2_p0 against scalar reference
  std::mt19937 rng(42);
  std::vector<float> x_h(H), x_i(I), y_ref(H), y_neon(H);
  for (float& v : x_h) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
  for (float& v : x_i) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
  XBuf xb_h, xb_i;
  xb_h.init(H, Prec::I16);
  xb_h.prep(x_h.data(), H);
  xb_i.init(I, Prec::I16);
  xb_i.prep(x_i.data(), I);
  const uint8_t* rec0 = raw_real.data();
  split_aff4_2plane(rec0 + off_gc, gu_cb, p0_chk.data(), p1_chk.data());
  mv_aff2_p0_ref(p0_chk.data(), (const _Float16*)(rec0 + off_gs), (const _Float16*)(rec0 + off_gb), H, 0, I, x_h.data(),
                 y_ref.data());
  mv_aff2_p0_sdot(p0_chk.data(), (const _Float16*)(rec0 + off_gs), (const _Float16*)(rec0 + off_gb), H, 0, I, xb_h.q,
                  y_neon.data());
  double max_err = 0.0;
  for (int r = 0; r < I; r++) max_err = std::max(max_err, (double)std::fabs(y_ref[r] - y_neon[r]));

  // Replicate to 160 experts (~283 MB AFF4, ~159 MB Plane 0) to exceed SLC and stream from DRAM
  constexpr int N_POOL = 160;
  std::vector<uint8_t> aff4_pool((size_t)N_POOL * rec_bytes);
  std::vector<uint8_t> p0_pool((size_t)N_POOL * p0_exp_bytes);
  std::vector<uint8_t> p1_pool((size_t)N_POOL * p1_exp_bytes);
  std::vector<Weight> w_gu(N_POOL), w_up(N_POOL), w_dn(N_POOL);
  std::vector<P0Exp> p0_exps(N_POOL);

  for (int e = 0; e < N_POOL; e++) {
    const uint8_t* src = raw_real.data() + (size_t)(e % N_REAL) * rec_bytes;
    uint8_t* dst = aff4_pool.data() + (size_t)e * rec_bytes;
    std::memcpy(dst, src, rec_bytes);

    auto init_w = [&](Weight& w, int R, int K, size_t oc, size_t os, size_t ob) {
      w.kind = Weight::AFF4;
      w.rows = R;
      w.cols = K;
      w.c = dst + oc;
      w.s = dst + os;
      w.b = dst + ob;
    };
    init_w(w_gu[e], I, H, off_gc, off_gs, off_gb);
    init_w(w_up[e], I, H, off_uc, off_us, off_ub);
    init_w(w_dn[e], H, I, off_dc, off_ds, off_db);

    uint8_t* p0 = p0_pool.data() + (size_t)e * p0_exp_bytes;
    uint8_t* p1 = p1_pool.data() + (size_t)e * p1_exp_bytes;
    P0Exp& pe = p0_exps[e];
    pe.H = H;
    pe.I = I;
    pe.gu_p0 = p0;
    split_aff4_2plane(src + off_gc, gu_cb, p0, p1);
    p0 += gu_cb / 2;
    p1 += gu_cb / 2;
    std::memcpy(p0, src + off_gs, gu_sb);
    pe.gu_s = (const _Float16*)p0;
    p0 += gu_sb;
    std::memcpy(p0, src + off_gb, gu_sb);
    pe.gu_b = (const _Float16*)p0;
    p0 += gu_sb;

    pe.up_p0 = p0;
    split_aff4_2plane(src + off_uc, gu_cb, p0, p1);
    p0 += gu_cb / 2;
    p1 += gu_cb / 2;
    std::memcpy(p0, src + off_us, gu_sb);
    pe.up_s = (const _Float16*)p0;
    p0 += gu_sb;
    std::memcpy(p0, src + off_ub, gu_sb);
    pe.up_b = (const _Float16*)p0;
    p0 += gu_sb;

    pe.dn_p0 = p0;
    split_aff4_2plane(src + off_dc, dn_cb, p0, p1);
    p0 += dn_cb / 2;
    p1 += dn_cb / 2;
    std::memcpy(p0, src + off_ds, dn_sb);
    pe.dn_s = (const _Float16*)p0;
    p0 += dn_sb;
    std::memcpy(p0, src + off_db, dn_sb);
    pe.dn_b = (const _Float16*)p0;
  }

  Pool pool(threads);
  std::vector<float> out_buf(64 * H);

  // Benchmark 40-layer x 8-expert equivalent (= 320 experts = 2 passes over 160-expert pool)
  auto run_aff4_320 = [&]() {
    std::vector<double> ts;
    for (int r = 0; r < rounds + 1; r++) {
      auto t0 = clk::now();
      for (int pass = 0; pass < 2; pass++) {
        for (int e = 0; e < N_POOL; e += 8) {
          std::vector<Job> jb;
          for (int j = 0; j < 8; j++) {
            jb.push_back({&w_gu[e + j], &xb_h.q, x_h.data(), out_buf.data() + j * I});
            jb.push_back({&w_up[e + j], &xb_h.q, x_h.data(), out_buf.data() + (8 + j) * I});
            jb.push_back({&w_dn[e + j], &xb_i.q, x_i.data(), out_buf.data() + (16 + j) * H});
          }
          run_rows(pool, jb.data(), (int)jb.size(), 32);
        }
      }
      double ms = ms_since(t0);
      if (r > 0) ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
  };

  auto run_p0_320 = [&](int n_fine, int n_coarse) {
    std::vector<double> ts;
    for (int r = 0; r < rounds + 1; r++) {
      auto t0 = clk::now();
      for (int pass = 0; pass < 2; pass++) {
        for (int e = 0; e < N_POOL; e += 8) {
          if (n_fine > 0) {
            std::vector<Job> jb;
            for (int j = 0; j < n_fine; j++) {
              jb.push_back({&w_gu[e + j], &xb_h.q, x_h.data(), out_buf.data() + j * I});
              jb.push_back({&w_up[e + j], &xb_h.q, x_h.data(), out_buf.data() + (8 + j) * I});
              jb.push_back({&w_dn[e + j], &xb_i.q, x_i.data(), out_buf.data() + (16 + j) * H});
            }
            run_rows(pool, jb.data(), (int)jb.size(), 32);
          }
          if (n_coarse > 0) {
            parallel_for(pool, n_coarse, [&](int j) {
              const P0Exp& pe = p0_exps[e + n_fine + j];
              mv_aff2_p0_sdot(pe.gu_p0, pe.gu_s, pe.gu_b, H, 0, I, xb_h.q, out_buf.data() + j * I);
              mv_aff2_p0_sdot(pe.up_p0, pe.up_s, pe.up_b, H, 0, I, xb_h.q, out_buf.data() + (8 + j) * I);
              mv_aff2_p0_sdot(pe.dn_p0, pe.dn_s, pe.dn_b, I, 0, H, xb_i.q, out_buf.data() + (16 + j) * H);
            });
          }
        }
      }
      double ms = ms_since(t0);
      if (r > 0) ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
  };

  // Benchmark reconstruction throughput (Plane 0 + Plane 1 -> AFF4)
  std::vector<uint8_t> dst_rec(gu_cb);
  std::vector<double> t_rec;
  for (int r = 0; r < rounds + 1; r++) {
    auto t0 = clk::now();
    for (int e = 0; e < N_POOL; e++) {
      const uint8_t* p0 = p0_pool.data() + (size_t)e * p0_exp_bytes;
      const uint8_t* p1 = p1_pool.data() + (size_t)e * p1_exp_bytes;
      reconstruct_aff4_from_2plane(p0, p1, gu_cb / 2, dst_rec.data());
    }
    double ms = ms_since(t0);
    if (r > 0) t_rec.push_back(ms);
  }
  std::sort(t_rec.begin(), t_rec.end());
  const double rec_ms_160 = t_rec[t_rec.size() / 2];
  const double rec_gb_s = ((double)N_POOL * gu_cb / 1e9) / (rec_ms_160 / 1e3);

  const double ms_aff4 = run_aff4_320();
  const double ms_p0_all = run_p0_320(0, 8);
  const double ms_mix_2f6c = run_p0_320(2, 6);
  const double aff4_mb_320 = 320.0 * (double)(gu_cb * 2 + dn_cb + (gu_sb * 4 + dn_sb * 2)) / 1e6;
  const double p0_mb_320 = 320.0 * (double)p0_exp_bytes / 1e6;

  printf("{\"H\":%d,\"I\":%d,\"rec_bytes\":%zu,\"p0_exp_bytes\":%zu,\"p1_exp_bytes\":%zu,\"bloat_pct\":%.4f,"
         "\"bit_exact_mismatch_bytes\":%ld,\"neon_max_abs_err\":%.8f,"
         "\"aff4_320_mb\":%.2f,\"aff4_320_ms\":%.2f,\"aff4_gb_s\":%.1f,"
         "\"p0_320_mb\":%.2f,\"p0_320_ms\":%.2f,\"p0_gb_s\":%.1f,"
         "\"mix_2f6c_320_ms\":%.2f,\"reconstruct_160_ms\":%.2f,\"reconstruct_gb_s\":%.1f}\n",
         H, I, rec_bytes, p0_exp_bytes, p1_exp_bytes,
         100.0 * ((double)(p0_exp_bytes + p1_exp_bytes) - (double)(gu_cb * 2 + dn_cb + gu_sb * 4 + dn_sb * 2)) /
             (double)(gu_cb * 2 + dn_cb + gu_sb * 4 + dn_sb * 2),
         mismatch_bytes, max_err, aff4_mb_320, ms_aff4, aff4_mb_320 / ms_aff4, p0_mb_320, ms_p0_all,
         p0_mb_320 / ms_p0_all, ms_mix_2f6c, rec_ms_160, rec_gb_s);
  return 0;
}
