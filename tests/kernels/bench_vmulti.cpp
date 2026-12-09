// The products of a verify pass over n = 1..8 positions on Qwen4-35B-A3B's shapes, per kernel, in one process: the
// multi-vector kernels (run_rows_n without a packed batch: mv_aff8_multi, mv for 4-bit), the packed i8mm gemm
// (run_rows_n with a packed batch: gemm_aff8_i16 / gemm_aff4_i16) and, for reference, n one-vector passes (run_rows n
// times). ms per call and GB/s of weights over many copies of the matrices (every call reads from memory, not cache),
// against one input. Random codes, scales and biases: the kernels' time does not depend on the values. No model process.
//
// usage: bench_vmulti [threads (8)] [copies' bytes per case, MB (300)] [rounds (8)] [widths (1,2,3,4,6,8)]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "dmeng/kernels_batch.h"
#include "dmeng/pool.h"
#include "dmeng/weights.h"

using namespace dm;

struct Mat {
  int rows, cols;
};
struct Case {
  const char* name;
  std::vector<Mat> mats;
  int bits, chunk, per_token;
};

int main(int argc, char** argv) {
  const int threads = argc > 1 ? atoi(argv[1]) : 8;
  const double mb_case = argc > 2 ? atof(argv[2]) : 300;
  const int rounds = argc > 3 ? atoi(argv[3]) : 8;
  std::vector<int> widths = {1, 2, 3, 4, 6, 8};
  if (argc > 4) {
    widths.clear();
    std::stringstream ss(argv[4]);
    std::string t;
    while (std::getline(ss, t, ',')) widths.push_back(atoi(t.c_str()));
  }
  // H 2048, 4 streams (8192), low rank 256; DeltaNet 16 key / 32 value heads of 128; QSA 16 q heads of 256 (gated: 2x), 2 KV
  // heads, indexer 4 + 1 heads of 128; experts 512 x 2048 (4-bit)
  const std::vector<Case> cases = {
      {"DeltaNet in-projection (qkv, z, b, a)", {{8192, 2048}, {4096, 2048}, {32, 2048}, {32, 2048}}, 8, 32, 30},
      {"out-projection (DeltaNet / QSA)", {{2048, 4096}}, 8, 32, 40},
      {"QSA in-projection (q, k, v, indexer)", {{8192, 2048}, {512, 2048}, {512, 2048}, {640, 2048}}, 8, 32, 10},
      {"hyper-connection down", {{256, 8192}}, 8, 16, 81},
      {"hyper-connection up", {{8192, 256}}, 8, 32, 81},
      {"expert gate + up (4-bit)", {{512, 2048}, {512, 2048}}, 4, 64, 320},
      {"expert down (4-bit)", {{2048, 512}}, 4, 32, 320},
  };
  Pool pool(threads);
  std::mt19937 rng(1);
  printf("{\"threads\":%d,\"cases\":[\n", threads);
  for (size_t ci = 0; ci < cases.size(); ci++) {
    const Case& C = cases[ci];
    size_t bytes1 = 0;
    for (auto& m : C.mats) bytes1 += (size_t)m.rows * m.cols * (C.bits / 8.0 + 4.0 / 64);
    const int copies = std::max(1, (int)(mb_case * 1e6 / bytes1));
    const int K = C.mats[0].cols;
    std::vector<std::vector<uint8_t>> mem;
    std::vector<std::vector<Weight>> W(copies);
    for (int c = 0; c < copies; c++)
      for (auto& m : C.mats) {
        const size_t n = (size_t)m.rows * m.cols, g = n / 64, nb = n * C.bits / 8;
        mem.emplace_back(nb + 4 * g);
        auto& b = mem.back();
        for (size_t i = 0; i < nb; i++) b[i] = (uint8_t)rng();
        uint16_t* sb = (uint16_t*)(b.data() + nb);
        for (size_t i = 0; i < 2 * g; i++) sb[i] = 0x2000 + (rng() & 0x3ff);
        Weight w;
        w.kind = C.bits == 4 ? Weight::AFF4 : Weight::AFF8;
        w.rows = m.rows;
        w.cols = m.cols;
        w.c = b.data();
        w.s = sb;
        w.b = sb + g;
        W[c].push_back(w);
      }
    size_t rows_all = 0;
    for (auto& m : C.mats) rows_all += m.rows;
    std::vector<std::vector<float>> x(8, std::vector<float>(K));
    for (auto& v : x)
      for (auto& e : v) e = std::uniform_real_distribution<float>(-1, 1)(rng);
    std::vector<XBuf> xb(8);
    for (int i = 0; i < 8; i++) {
      xb[i].init(K, Prec::I16);
      xb[i].prep(x[i].data(), K);
    }
    XQB qb;
    std::vector<float> y(rows_all * 8);
    printf("{\"stage\":\"%s\",\"bits\":%d,\"per_token\":%d,\"copies\":%d,\"by_n\":[", C.name, C.bits, C.per_token, copies);
    double base = 0;
    for (size_t wi = 0; wi < widths.size(); wi++) {
      const int n = widths[wi];
      qb.reserve(K, n);
      for (int i = 0; i < n; i++) xqb_set_from(qb, i, xb[i].q);
      xqb_pad(qb);
      const XQ* xq[8];
      const float* xf[8];
      for (int i = 0; i < n; i++) xq[i] = &xb[i].q, xf[i] = x[i].data();
      double ms_m[3] = {0, 0, 0};
      for (int meth = 0; meth < 3; meth++) {
        std::vector<double> t;
        for (int r = 0; r < rounds + 1; r++)
          for (int c = 0; c < copies; c++) {
            auto t0 = std::chrono::steady_clock::now();
            if (meth < 2) {
              std::vector<JobN> jb;
              std::vector<std::vector<float*>> outs(W[c].size(), std::vector<float*>(n));
              size_t o = 0;
              for (size_t k = 0; k < W[c].size(); k++) {
                for (int i = 0; i < n; i++) outs[k][i] = y.data() + (size_t)i * rows_all + o;
                jb.push_back({&W[c][k], n, xq, xf, outs[k].data(), meth == 1 ? &qb : nullptr});
                o += W[c][k].rows;
              }
              run_rows_n(pool, jb.data(), (int)jb.size(), C.chunk);
            } else {
              for (int i = 0; i < n; i++) {
                std::vector<Job> jb;
                size_t o = 0;
                for (auto& w : W[c]) {
                  jb.push_back({&w, xq[i], xf[i], y.data() + (size_t)i * rows_all + o});
                  o += w.rows;
                }
                run_rows(pool, jb.data(), (int)jb.size(), C.chunk);
              }
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (r > 0) t.push_back(ms);
          }
        std::sort(t.begin(), t.end());
        ms_m[meth] = t[t.size() / 2];
      }
      if (n == 1) base = ms_m[0];
      const double mb = bytes1 / 1e6;
      printf("%s{\"n\":%d,\"multi_ms\":%.4f,\"packed_ms\":%.4f,\"n_single_ms\":%.4f,\"multi_gb_s\":%.1f,\"packed_gb_s\":%.1f,\"multi_ratio\":%.3f,\"packed_ratio\":%.3f}",
             wi ? "," : "", n, ms_m[0], ms_m[1], ms_m[2], mb / ms_m[0], mb / ms_m[1], base > 0 ? ms_m[0] / base : 0, base > 0 ? ms_m[1] / base : 0);
      fprintf(stderr, "%-40s n=%d  multi %.4f ms (%.1f GB/s, x%.2f)  packed %.4f ms (x%.2f)  n singles %.4f ms (x%.2f)\n", C.name, n, ms_m[0],
              mb / ms_m[0], base > 0 ? ms_m[0] / base : 0, ms_m[1], base > 0 ? ms_m[1] / base : 0, ms_m[2], base > 0 ? ms_m[2] / base : 0);
      fflush(stdout);
    }
    printf("]}%s\n", ci + 1 < cases.size() ? "," : "");
  }
  printf("]}\n");
  return 0;
}
