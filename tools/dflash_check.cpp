// Minimal C++ parity/smoke check for DFlashSource (DMDF1 binary loader + forward pass).
#include "dmeng/dflash.h"
#include "dmeng/pool.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <model.dmdf1.bin>\n", argv[0]);
    return 2;
  }
  dm::Pool pool(4);
  dm::DFlashSource df;
  std::string err;
  // Tiny test uses H=64; general callers can pass H in argv[2]
  const int H = argc > 2 ? atoi(argv[2]) : 64;
  if (!df.load(argv[1], H, &pool, err)) {
    fprintf(stderr, "LOAD FAIL: %s\n", err.c_str());
    return 1;
  }
  std::vector<float> tap(df.n_tap * H, 0.05f);
  df.push_ctx(tap.data());
  df.push_ctx(tap.data());
  df.embed = [&](int32_t tok, float* out) {
    for (int i = 0; i < H; i++) out[i] = 0.01f * (float)((tok + i) % 13);
    return true;
  };
  df.head = [&](const float* h, float* conf) {
    float s = 0.f;
    for (int i = 0; i < H; i++) {
      if (!std::isfinite(h[i])) return -1;
      s += std::fabs(h[i]);
    }
    if (conf) *conf = 0.9f;
    return (int)(s * 10.f) % 100;
  };
  int prefetched = 0;
  df.prefetch = [&](int, const int32_t*, int k) { prefetched += k; };
  std::vector<int32_t> out(df.block_len - 1, -1);
  std::vector<float> conf(df.block_len - 1, 0.f);
  int got = df.run(7, df.block_len, out.data(), conf.data());
  if (got != df.block_len - 1) {
    fprintf(stderr, "RUN FAIL: got=%d expected=%d\n", got, df.block_len - 1);
    return 1;
  }
  double min_ms = 1e9;
  for (int it = 0; it < 5; it++) {
    auto t0 = std::chrono::steady_clock::now();
    df.run(7 + it, df.block_len, out.data(), conf.data());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (ms < min_ms) min_ms = ms;
  }
  if ((df.flags & 1u) && prefetched == 0) {
    fprintf(stderr, "UNION PREFETCH FAIL: flags=1 but prefetch callback not invoked\n");
    return 1;
  }
  for (int i = 0; i < got; i++) {
    if (out[i] < 0) {
      fprintf(stderr, "NON-FINITE HIDDEN STATE at pos %d\n", i);
      return 1;
    }
  }
  printf("DFLASH_CPP_PASS layers=%d H=%d block=%d bytes=%zu tok0=%d min_ms=%.2f\n",
         df.n_layers, df.H, df.block_len, df.weight_bytes(), out[0], min_ms);
  return 0;
}
