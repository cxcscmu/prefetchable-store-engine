// DFlashSource (DMDF1 loader + forward pass) on synthetic taps and a synthetic output head: the scalar head and the batched
// head_n on the CPU, and both on Metal, must draft the same ids with confidences within 1e-3. DMENG_DFLASH_CPU=1: CPU only.
//   dflash_check FILE.dmdf1.bin [H]
#include "dmeng/dflash.h"
#include "dmeng/pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
constexpr float CONF_TOL_SAME = 1e-4f;
constexpr float CONF_TOL_CROSS = 5e-3f;
constexpr int ANCHORS = 6, VOCAB = 256;

struct Result {
  std::vector<int32_t> ids, picks;  // over every anchor: the drafts, the experts named for prefetch
  std::vector<float> conf;
  double min_ms = 1e9;
  bool ok = true, gpu = true;  // every run complete; every run on Metal
};

// Metal's activations are fp16 and the CPU's I16, so their hidden states differ by rounding; the two heads of one backend see
// the same bits. The prefetch picks (a top-k over near-ties) are counted, not held to anything.
// ids equal and confidences within CONF_TOL
bool same(const char* what, const Result& a, const Result& b, float tol) {
  size_t ids = 0, picks = 0;
  float dc = 0;
  for (size_t i = 0; i < a.ids.size(); i++) {
    ids += a.ids[i] != b.ids[i];
    dc = std::max(dc, std::fabs(a.conf[i] - b.conf[i]));
  }
  for (size_t i = 0; i < std::min(a.picks.size(), b.picks.size()); i++) picks += a.picks[i] != b.picks[i];
  const bool ok = ids == 0 && dc <= tol && a.picks.size() == b.picks.size();
  printf("%-28s ids_differ=%zu/%zu max_conf_diff=%.2e prefetch_picks_differ=%zu/%zu %s\n", what, ids, a.ids.size(), dc, picks, a.picks.size(),
         ok ? "ok" : "FAIL");
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s FILE.dmdf1.bin [H]\n", argv[0]);
    return 2;
  }
  dm::Pool pool(4);
  dm::DFlashSource df;
  std::string err;
  const int H = argc > 2 ? atoi(argv[2]) : 64;  // (the tiny test file's)
  if (!df.load(argv[1], H, &pool, err)) {
    fprintf(stderr, "LOAD FAIL: %s\n", err.c_str());
    return 1;
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> nd;
  std::vector<float> tap((size_t)df.n_tap * H, 0.05f), out_w((size_t)VOCAB * H);
  df.push_ctx(tap.data());
  df.push_ctx(tap.data());
  for (float& v : out_w) v = nd(rng) / std::sqrt((float)H);
  df.embed = [&](int32_t t, float* o) {
    for (int i = 0; i < H; i++) o[i] = 0.01f * (float)((t + i) % 13);
    return true;
  };
  auto head = [&](const float* h, float* conf) {  // argmax and its probability over a random output matrix; -1: not finite
    float lg[VOCAB];
    int id = 0;
    for (int r = 0; r < VOCAB; r++) {
      double s = 0;
      for (int i = 0; i < H; i++) s += (double)out_w[(size_t)r * H + i] * h[i];
      if (!std::isfinite(s)) return -1;
      lg[r] = (float)s;
      if (lg[r] > lg[id]) id = r;
    }
    double z = 0;
    for (float v : lg) z += std::exp((double)(v - lg[id]));
    if (conf) *conf = (float)(1.0 / z);
    return id;
  };
  auto head_n = [&](const float* hs, int n, int32_t* ids, float* conf) {
    for (int i = 0; i < n; i++)
      if ((ids[i] = head(hs + (size_t)i * H, conf ? conf + i : nullptr)) < 0) return i;
    return n;
  };
  const int n = df.block_len - 1;
  auto run = [&](bool cpu, bool batched) {
    Result r;
    df.cpu_only = cpu;
    df.head = head;
    df.head_n = nullptr;
    if (batched) df.head_n = head_n;
    df.prefetch = [&](int, const int32_t* e, int k) { r.picks.insert(r.picks.end(), e, e + k); };
    r.ids.assign((size_t)ANCHORS * n, -1);
    r.conf.assign((size_t)ANCHORS * n, 0.f);
    for (int t = 0; t < ANCHORS; t++) {
      const auto t0 = std::chrono::steady_clock::now();
      r.ok &= df.run(7 + t, df.block_len, r.ids.data() + (size_t)t * n, r.conf.data() + (size_t)t * n) == n;
      r.min_ms = std::min(r.min_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      r.gpu &= df.on_gpu;
    }
    if (!r.ok) fprintf(stderr, "RUN FAIL: %s %s: short run or a non-finite hidden state\n", cpu ? "cpu" : "metal", batched ? "head_n" : "head");
    if ((df.flags & 1u) && r.picks.empty()) {
      fprintf(stderr, "UNION PREFETCH FAIL: flags=1 but nothing named\n");
      r.ok = false;
    }
    return r;
  };

  const bool cpu_only = df.cpu_only;  // DMENG_DFLASH_CPU
  const Result ref = run(true, false), cpu_n = run(true, true);
  bool ok = ref.ok && cpu_n.ok && same("cpu head_n vs cpu head", ref, cpu_n, CONF_TOL_SAME);
  double metal_ms = -1;
  if (!cpu_only) {
    const Result gpu = run(false, false), gpu_n = run(false, true);
    if (!gpu.gpu || !gpu_n.gpu) {  // (run() falls back to the CPU: never a pass that compared the CPU with itself)
      fprintf(stderr, "METAL FAIL: a run fell back to the CPU (DMENG_DFLASH_CPU=1 checks the CPU alone)\n");
      ok = false;
    }
    ok &= gpu.ok && gpu_n.ok;
    ok &= same("metal head vs cpu head", ref, gpu, CONF_TOL_CROSS);
    ok &= same("metal head_n vs metal head", gpu, gpu_n, CONF_TOL_SAME);
    metal_ms = std::min(gpu.min_ms, gpu_n.min_ms);
  }
  printf("ids[0]");
  for (int i = 0; i < n; i++) printf(" %d:%.4f", ref.ids[i], ref.conf[i]);
  printf("\n%s backends=%s layers=%d H=%d block=%d bytes=%zu tok0=%d cpu_min_ms=%.2f metal_min_ms=%.2f\n", ok ? "DFLASH_CPP_PASS" : "DFLASH_CPP_FAIL",
         cpu_only ? "cpu" : "cpu+metal", df.n_layers, df.H, df.block_len, df.weight_bytes(), ref.ids[0], std::min(ref.min_ms, cpu_n.min_ms), metal_ms);
  return ok ? 0 : 1;
}
