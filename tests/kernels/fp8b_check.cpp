// The FP8 block kernels (FP8B: E4M3 codes, one bf16 or fp32 scale per 128 x 128 block; Qwen's FP8 releases) against
// their definition. No model.
//
//   fp8b_check
//     random matrices (every E4M3 code but NaN, random scales over a wide range, bf16 and fp32), K in {128, 256, 512, 2048}:
//     (a) the dequantised weights through the decode kernel: mv_fp8b with a one-hot input gives, for every element,
//         exactly float(e4m3) x float(scale) in fp32 (this file's own E4M3 table, one rounding) -- the value torch's
//         `weight.float() * scale.float()` gives; also through mv() on a Weight::FP8B view
//     (b) the multi-vector kernel (mv_fp8b_multi, 1..8 inputs, and mv_multi) bit for bit equal to mv_fp8b per input
//     (c) mv_fp8b on random inputs against the fp32 reference kernel kref_fp8b (fp16 inputs: relative error bound)
//   fp8b_check --dump LAYER_FILE RECORD_BYTES EXPERT CODES_OFF SCALES_OFF ROWS COLS OUT.f32 [f32]
//     one matrix of a record, dequantised through mv_fp8b with one-hot inputs, written [ROWS, COLS] fp32 (the tiny
//     model's check compares it with numpy's dequantisation of the release's tensors, bit for bit)
//   fp8b_check --ngram PART_FILE DIM SCALE OUT.f32
//     every row of an FP8 n-gram part file (one scale for the table: Qwen4's FP8 release) as the engine reads it
//     (fp8_rows_bf16), [rows, DIM] fp32 (the tiny check compares it with transformers' FP8Embedding, bit for bit)
//   fp8b_check --ngram4 PART_FILE DIM OUT.f32
//     every row of a 4-bit n-gram part file (aff4_row_ngram: fp16 scale | fp16 bias | DIM / 2 code bytes) as the engine
//     reads it (aff4_row), [rows, DIM] fp32 (the tiny check compares it with numpy's code * scale + bias, bit for bit)
//   (no arguments, also) (d) aff4_row on random rows (random codes, fp16 scales and biases over a wide range, zero scales)
//     against its definition: fl(fl(code x scale) + bias), the product rounded before the sum, computed exactly in double
// Exit 0 only when every check passes.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "dmeng/kernels.h"
#include "dmeng/kernels_batch.h"
#include "dmeng/weights.h"

using namespace dm;

static float e4m3_def(uint8_t b) {  // sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 subnormal
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  const double v = e == 0 ? (m / 8.0) * std::ldexp(1.0, -6) : (1 + m / 8.0) * std::ldexp(1.0, e - 7);
  return (float)(s ? -v : v);
}
static float bf16_def(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// the matrix's dequantised weights through mv_fp8b, one column at a time (a one-hot input)
static void dequant_kernel(const uint8_t* codes, const void* sc, bool f32, int R, int K, std::vector<float>& out, bool via_mv) {
  out.assign((size_t)R * K, 0.f);
  XBuf xb;
  xb.init(K, Prec::I16);
  std::vector<float> x(K, 0.f), y(R);
  Weight w;
  w.kind = Weight::FP8B;
  w.rows = R;
  w.cols = K;
  w.c = codes;
  w.s = sc;
  w.s32 = f32;
  for (int k = 0; k < K; k++) {
    x[k] = 1.f;
    xb.prep(x.data(), K);
    if (via_mv) mv(w, 0, R, &xb.q, x.data(), y.data());
    else mv_fp8b(codes, sc, f32, K, 0, R, xb.q, y.data());
    for (int r = 0; r < R; r++) out[(size_t)r * K + k] = y[r];
    x[k] = 0.f;
  }
}

static int dump(int argc, char** argv) {
  if (argc != 10 && argc != 11) {
    fprintf(stderr, "fp8b_check --dump LAYER_FILE RECORD_BYTES EXPERT CODES_OFF SCALES_OFF ROWS COLS OUT.f32 [f32]\n");
    return 2;
  }
  const long rec = atol(argv[3]), e = atol(argv[4]), co = atol(argv[5]), so = atol(argv[6]);
  const int R = atoi(argv[7]), K = atoi(argv[8]);
  FILE* f = fopen(argv[2], "rb");
  if (!f) return fprintf(stderr, "cannot open %s\n", argv[2]), 1;
  std::vector<uint8_t> r(rec);
  if (fseek(f, e * rec, SEEK_SET) || fread(r.data(), 1, rec, f) != (size_t)rec) return fprintf(stderr, "short read\n"), 1;
  fclose(f);
  std::vector<float> w;
  dequant_kernel(r.data() + co, r.data() + so, argc == 11 && !strcmp(argv[10], "f32"), R, K, w, true);
  FILE* o = fopen(argv[9], "wb");
  if (!o || fwrite(w.data(), 4, w.size(), o) != w.size()) return fprintf(stderr, "cannot write %s\n", argv[9]), 1;
  fclose(o);
  return 0;
}

// fp8b_check --ngram PART_FILE DIM SCALE OUT.f32: every row of an FP8 n-gram part file as the engine reads it
// (fp8_rows_bf16: bf16(e4m3 x scale)), row-major fp32
static int ngram(int argc, char** argv) {
  if (argc != 6) {
    fprintf(stderr, "fp8b_check --ngram PART_FILE DIM SCALE OUT.f32\n");
    return 2;
  }
  const int D = atoi(argv[3]);
  const float scale = strtof(argv[4], nullptr);
  FILE* f = fopen(argv[2], "rb");
  if (!f || D <= 0) return fprintf(stderr, "cannot open %s\n", argv[2]), 1;
  std::vector<uint8_t> c;
  uint8_t buf[1 << 16];
  for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) c.insert(c.end(), buf, buf + n);
  fclose(f);
  if (c.size() % D) return fprintf(stderr, "%s: %zu bytes is not whole rows of %d\n", argv[2], c.size(), D), 1;
  std::vector<float> w(c.size());
  for (size_t r = 0; r < c.size() / D; r++) fp8_rows_bf16(c.data() + r * D, D, scale, w.data() + r * D);
  FILE* o = fopen(argv[5], "wb");
  if (!o || fwrite(w.data(), 4, w.size(), o) != w.size()) return fprintf(stderr, "cannot write %s\n", argv[5]), 1;
  fclose(o);
  return 0;
}

// fp8b_check --ngram4 PART_FILE DIM OUT.f32: every row of a 4-bit n-gram part file as the engine reads it (aff4_row)
static int ngram4(int argc, char** argv) {
  if (argc != 5) {
    fprintf(stderr, "fp8b_check --ngram4 PART_FILE DIM OUT.f32\n");
    return 2;
  }
  const int D = atoi(argv[3]), B = 4 + D / 2;
  FILE* f = fopen(argv[2], "rb");
  if (!f || D <= 0 || D % 2) return fprintf(stderr, "cannot open %s (or DIM %d not even)\n", argv[2], D), 1;
  std::vector<uint8_t> c;
  uint8_t buf[1 << 16];
  for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) c.insert(c.end(), buf, buf + n);
  fclose(f);
  if (c.size() % B) return fprintf(stderr, "%s: %zu bytes is not whole rows of %d\n", argv[2], c.size(), B), 1;
  const size_t rows = c.size() / B;
  std::vector<float> w(rows * D);
  for (size_t r = 0; r < rows; r++) aff4_row(c.data() + r * B, D, w.data() + r * D);
  FILE* o = fopen(argv[4], "wb");
  if (!o || fwrite(w.data(), 4, w.size(), o) != w.size()) return fprintf(stderr, "cannot write %s\n", argv[4]), 1;
  fclose(o);
  return 0;
}

// (d) aff4_row against fl(fl(code x scale) + bias): the product of a 4-bit code and a float is exact in double, so is the
// sum of two floats within 28 binary orders of each other (a farther one leaves the larger unchanged either way)
static int aff4_self(std::mt19937& rng) {
  long bad = 0, n = 0;
  std::vector<uint8_t> rec(4 + 64);
  std::vector<float> got(128);
  for (int t = 0; t < 20000; t++) {
    auto h = [&](int lo, int hi) {  // a random finite fp16 with exponent field in [lo, hi] (0: subnormal / zero)
      const uint16_t e = (uint16_t)(lo + rng() % (hi - lo + 1)), m = (uint16_t)(rng() & 0x3ff), sg = (uint16_t)(rng() & 1);
      return (uint16_t)(sg << 15 | e << 10 | m);
    };
    uint16_t sb = t % 50 == 0 ? 0 : (uint16_t)(h(0, 24) & 0x7fff), bb = h(0, 26);  // scale >= 0 (zero in 2%), bias any sign
    std::memcpy(rec.data(), &sb, 2);
    std::memcpy(rec.data() + 2, &bb, 2);
    for (int j = 0; j < 64; j++) rec[4 + j] = (uint8_t)(rng() & 0xff);
    aff4_row(rec.data(), 128, got.data());
    _Float16 sh, bh;
    std::memcpy(&sh, &sb, 2);
    std::memcpy(&bh, &bb, 2);
    const float s = (float)sh, b = (float)bh;
    for (int i = 0; i < 128; i++) {
      const int code = i % 2 ? rec[4 + i / 2] >> 4 : rec[4 + i / 2] & 15;
      const float p = (float)((double)code * (double)s);
      const float want = (float)((double)p + (double)b);
      uint32_t a, w;
      std::memcpy(&a, &got[i], 4);
      std::memcpy(&w, &want, 4);
      bad += a != w && !(got[i] == 0 && want == 0);
      n++;
    }
  }
  printf("%s  (d) aff4_row (4-bit n-gram rows) vs fl(fl(code x scale) + bias): %ld of %ld values differ\n", bad ? "FAIL" : "PASS", bad, n);
  return bad != 0;
}

int main(int argc, char** argv) {
  if (argc > 1 && !strcmp(argv[1], "--dump")) return dump(argc, argv);
  if (argc > 1 && !strcmp(argv[1], "--ngram")) return ngram(argc, argv);
  if (argc > 1 && !strcmp(argv[1], "--ngram4")) return ngram4(argc, argv);
  std::mt19937 rng(7);
  int fails = 0;
  for (int f32 = 0; f32 < 2; f32++)
  for (int K : {128, 256, 512, 2048}) {
    const int R = K == 2048 ? 256 : 384;  // rows a multiple of 128
    const int NB = K / 128;
    std::vector<uint8_t> codes((size_t)R * K);
    std::vector<uint16_t> sc((size_t)(R / 128) * NB);
    std::vector<float> scf((size_t)(R / 128) * NB);
    for (auto& c : codes) {
      uint8_t b;
      do b = (uint8_t)(rng() & 255);
      while ((b & 0x7F) == 0x7F);  // no NaN
      c = b;
    }
    for (auto& s : sc) {  // positive bf16 scales from 2^-30 to 2^0
      const float v = std::ldexp(1.f + (rng() % 1000) / 1000.f, -(int)(rng() % 30));
      s = (uint16_t)(bits(v) >> 16);
    }
    for (auto& s : scf) s = std::ldexp(1.f + (rng() % 100000) / 100000.f, -(int)(rng() % 30));  // fp32: all mantissa bits
    const void* S = f32 ? (const void*)scf.data() : (const void*)sc.data();
    auto scale_at = [&](size_t i) { return f32 ? scf[i] : bf16_def(sc[i]); };
    const char* tag = f32 ? "fp32 scales" : "bf16 scales";
    // (a) dequantised weights
    for (int via = 0; via < 2; via++) {
      std::vector<float> w;
      dequant_kernel(codes.data(), S, f32, R, K, w, via);
      long bad = 0;
      for (int r = 0; r < R; r++)
        for (int k = 0; k < K; k++) {
          const float want = e4m3_def(codes[(size_t)r * K + k]) * scale_at((size_t)(r / 128) * NB + k / 128);
          bad += bits(w[(size_t)r * K + k]) != bits(want) && !(want == 0 && w[(size_t)r * K + k] == 0);
        }
      printf("%s  %s K %4d R %d (a) dequantised weights through %s: %ld of %d differ from e4m3 x scale (fp32)\n", bad ? "FAIL" : "PASS", tag,
             K, R, via ? "mv()" : "mv_fp8b", bad, R * K);
      fails += bad != 0;
    }
    // (b) multi-vector == one-vector, (c) against the fp32 reference
    std::normal_distribution<float> nd(0.f, 1.f);
    const int N = 8;
    std::vector<XBuf> xb(N);
    std::vector<std::vector<float>> xs(N, std::vector<float>(K)), y1(N, std::vector<float>(R)), ym(N, std::vector<float>(R)),
        yr(N, std::vector<float>(R));
    for (int i = 0; i < N; i++) {
      for (auto& v : xs[i]) v = nd(rng) * (rng() % 50 == 0 ? 20.f : 1.f);
      xb[i].init(K, Prec::I16);
      xb[i].prep(xs[i].data(), K);
      mv_fp8b(codes.data(), S, f32, K, 0, R, xb[i].q, y1[i].data());
      std::vector<float> xh(K);  // the reference on the fp16-rounded input the kernel sees
      for (int k = 0; k < K; k++) xh[k] = (float)(_Float16)xs[i][k];
      kref_fp8b(codes.data(), S, f32, K, 0, R, xh.data(), yr[i].data());
    }
    long bad = 0;
    for (int n = 1; n <= N; n++) {
      const XQ* xq[8];
      float* ys[8];
      for (int i = 0; i < n; i++) xq[i] = &xb[i].q, ys[i] = ym[i].data();
      mv_fp8b_multi(codes.data(), S, f32, K, 0, R, xq, n, ys);
      for (int i = 0; i < n; i++)
        for (int r = 0; r < R; r++) bad += bits(ym[i][r]) != bits(y1[i][r]);
      Weight w;
      w.kind = Weight::FP8B;
      w.rows = R;
      w.cols = K;
      w.c = codes.data();
      w.s = S;
      w.s32 = f32;
      mv_multi(w, 0, R, xq, nullptr, n, ys, false);
      for (int i = 0; i < n; i++)
        for (int r = 0; r < R; r++) bad += bits(ym[i][r]) != bits(y1[i][r]);
    }
    printf("%s  %s K %4d (b) mv_fp8b_multi / mv_multi (1..8 inputs) vs mv_fp8b: %ld outputs differ\n", bad ? "FAIL" : "PASS", tag, K, bad);
    fails += bad != 0;
    double worst = 0;
    for (int i = 0; i < N; i++) {
      double mx = 0, d = 0;
      for (int r = 0; r < R; r++) mx = std::max(mx, (double)std::fabs(yr[i][r])), d = std::max(d, (double)std::fabs(yr[i][r] - y1[i][r]));
      worst = std::max(worst, d / std::max(1e-30, mx));
    }
    printf("%s  %s K %4d (c) mv_fp8b vs kref_fp8b (fp32): max |diff| / max |y| %.2e (bound 1e-5)\n", worst <= 1e-5 ? "PASS" : "FAIL", tag, K, worst);
    fails += worst > 1e-5;
  }
  fails += aff4_self(rng);
  printf("fp8b_check: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
