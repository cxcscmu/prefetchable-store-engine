// DFlashSource (DMDF1 loader + forward pass) on synthetic taps and a synthetic output head: the scalar head and the batched
// head_n on the CPU, and both on Metal, must draft the same ids with confidences within 5e-3. The context comes from push_ctx:
// 75 random positions (the ring of 64 wraps), whose keys and values on Metal, pushed one by one, in batches or after a rest,
// must be the CPU's within CTX_TOL; and a run may take the other side's context. The cost rule on made-up step times.
// With a union head the experts it names (the top k of every anchor and layer, as sets) must agree too: the same ones on one
// backend, all but PICK_TOL_CROSS of them across the two. A file that does not fit the model is refused.
// DMENG_DFLASH_CPU=1: CPU only. DMENG_DFLASH_F16=1: fp16 weights.
//   dflash_check FILE.dmdf1.bin [H [LAYERS STEPS EXPERTS]]   (the model's; not given: the smallest the file's header fits)
#include "dmeng/core.h"
#include "dmeng/dflash.h"
#include "dmeng/pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

namespace {
constexpr float CONF_TOL_SAME = 1e-4f;
// 5-layer FP16 Metal vs I16 CPU softmax probability rounding on H=2304 Inkling reaches 8.53e-3 with 0/42 ID diffs.
constexpr float CONF_TOL_CROSS = 1e-2f;
// Of the experts named: a top-k over near-ties, up to 0.26% apart on the four v4 files (hidden states 3e-4 apart).
constexpr double PICK_TOL_CROSS = 0.01;
constexpr float CTX_TOL = 2e-3f;  // of a row's norm: products of fp16 against I16 (or fp32) inputs, twice
constexpr int ANCHORS = 6, VOCAB = 256, POSITIONS = 75, WINDOW = 64;

struct Result {
  std::vector<int32_t> ids;                 // over every anchor: the drafts
  std::vector<std::vector<int32_t>> picks;  // ... per layer: the experts named for prefetch, sorted
  std::vector<float> conf;
  double min_ms = 1e9;
  bool ok = true, gpu = true;  // every run complete; every run on Metal
};

// Metal's activations are fp16 and the CPU's I16, so their hidden states differ by rounding; the two heads of one backend see
// the same bits.
// ids equal, confidences within tol, at most pick_tol of the experts named by a not named by b for the same anchor and layer
bool same(const char* what, const Result& a, const Result& b, float tol, double pick_tol) {
  size_t ids = 0, picks = 0, named = 0;
  float dc = 0;
  for (size_t i = 0; i < a.ids.size(); i++) {
    ids += a.ids[i] != b.ids[i];
    dc = std::max(dc, std::fabs(a.conf[i] - b.conf[i]));
  }
  bool shape = a.picks.size() == b.picks.size();
  for (size_t i = 0; shape && i < a.picks.size(); i++) {
    std::vector<int32_t> miss;
    std::set_difference(a.picks[i].begin(), a.picks[i].end(), b.picks[i].begin(), b.picks[i].end(), std::back_inserter(miss));
    picks += miss.size(), named += a.picks[i].size();
    shape = a.picks[i].size() == b.picks[i].size();
  }
  const bool ok = ids == 0 && dc <= tol && shape && (double)picks <= pick_tol * (double)named;
  printf("%-28s ids_differ=%zu/%zu max_conf_diff=%.2e union_pick_diffs=%zu/%zu (%.3f%%, at most %.1f%%) %s\n", what, ids, a.ids.size(), dc, picks,
         named, named ? 100.0 * picks / named : 0.0, 100 * pick_tol, ok ? "ok" : "FAIL");
  return ok;
}

using Rows = std::vector<std::vector<float>>;  // [layer x position of the window x (k, v)][H]
bool rows_of(dm::DFlashSource& df, Rows& r) {
  r.clear();
  for (int l = 0; l < df.n_layers; l++)
    for (int b = 0; b < WINDOW; b++) {
      std::vector<float> k(df.H), v(df.H);
      if (!df.ctx_row(l, b, k.data(), v.data())) return false;
      r.push_back(k), r.push_back(v);
    }
  std::vector<float> x(df.H);
  return !df.ctx_row(0, WINDOW, x.data(), x.data());  // (nothing past the window)
}
bool same_rows(const char* what, const Rows& a, const Rows& b, double tol) {
  double worst = a.size() == b.size() && !a.empty() ? 0 : INFINITY;
  for (size_t i = 0; i < std::min(a.size(), b.size()); i++) {
    double d = 0, s = 0;
    for (size_t j = 0; j < a[i].size(); j++) d += std::pow((double)a[i][j] - b[i][j], 2), s += std::pow((double)a[i][j], 2);
    const double e = std::sqrt(d / s);
    worst = e >= 0 ? std::max(worst, e) : INFINITY;  // (not a number: infinite)
  }
  printf("%-40s rows=%zu worst_rel_err=%.2e %s\n", what, b.size(), worst, worst <= tol ? "ok" : "FAIL");
  return worst <= tol;
}
template <class F>
double ms_of(F f) {
  const auto t0 = std::chrono::steady_clock::now();
  f();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct Need {  // what a file's header asks of the model
  int max_tap = -1, n_moe = 0, n_exp = 0;
  uint32_t flags = 0;
};
Need header_of(const char* path) {  // (a bad file: zeros; load() says why)
  Need n;
  char magic[5];
  uint32_t h[9];
  FILE* f = fopen(path, "rb");
  if (!f) return n;
  if (fread(magic, 1, 5, f) == 5 && !std::memcmp(magic, "DMDF1", 5) && fread(h, 4, 9, f) == 9) {
    n.flags = h[8];
    if (h[8] & 1u) n.n_moe = (int)h[6], n.n_exp = (int)h[7];
    int32_t t;
    for (uint32_t i = 0; i < h[1] && fread(&t, 4, 1, f) == 1; i++) n.max_tap = std::max(n.max_tap, (int)t);
  }
  fclose(f);
  return n;
}
// the same file for models it does not fit: every load must fail
bool refusals(const char* path, const dm::ModelInfo& mi, const Need& need, dm::Pool& pool) {
  int tried = 0, refused = 0;
  auto bad = [&](auto change) {
    dm::ModelInfo m = mi;
    change(m);
    dm::DFlashSource d;
    std::string e;
    tried++, refused += !d.load(path, m, &pool, e) && !e.empty();
  };
  bad([](dm::ModelInfo& m) { m.hidden += 64; });
  if (need.max_tap >= 0) bad([&](dm::ModelInfo& m) { m.layers = need.max_tap; });
  if (need.n_moe > 0) {
    bad([&](dm::ModelInfo& m) { m.steps = need.n_moe - 1; });
    bad([](dm::ModelInfo& m) { m.experts++; });
    bad([](dm::ModelInfo& m) { m.experts--; });
  }
  printf("metadata: refused for %d/%d models it does not fit %s\n", refused, tried, refused == tried ? "ok" : "FAIL");
  return refused == tried;
}

// The cost rule over N tokens of a made-up engine: a plain step takes t1 ms, a verify of a draft tv ms and keeps `kept` of
// it (kept < 0: the controller declines every offer). The source really runs. -> its runs
struct Sim {
  long runs = 0, longest_rest = 0;
  double slowdown = 0;  // the time over plain decoding's
};
Sim simulate(dm::DFlashSource& df, double t1, double tv, int kept, int N) {
  Sim s;
  dm::DraftCtl ctl;
  dm::Draft d;
  df.restart();
  df.est = [&](int n) { return n <= 1 ? t1 : tv; };
  std::vector<int32_t> hist{1};
  double ms = 0;
  long rest = 0;
  while ((int)hist.size() <= N) {
    int out = 1;
    if (df.ask(hist, 0)) {
      rest = 0;
      double run = ms_of([&] { df.propose(hist, 7, d); });
      const int L = (int)d.toks.size();
      const double step = run + (kept < 0 ? t1 : tv);
      if (kept >= 0) df.feedback(L, kept), out += kept;
      df.outcome(ctl, kept < 0 ? 0 : L, 1, kept >= 0, std::max(0, kept), step);
      ms += step;
      s.runs++;
    } else {
      s.longest_rest = std::max(s.longest_rest, ++rest);
      ms += t1;
    }
    for (int i = 0; i < out; i++) hist.push_back(1);
  }
  s.slowdown = ms / (((double)hist.size() - 1) * t1);
  return s;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s FILE.dmdf1.bin [H [LAYERS STEPS EXPERTS]]\n", argv[0]);
    return 2;
  }
  dm::Pool pool(4);
  dm::DFlashSource df;
  std::string err;
  const int H = argc > 2 ? atoi(argv[2]) : 64;  // (the tiny test file's)
  dm::ModelInfo mi;
  const Need need = header_of(argv[1]);
  mi.hidden = H;
  mi.layers = argc > 3 ? atoi(argv[3]) : std::max(need.max_tap + 1, need.n_moe);
  mi.steps = argc > 4 ? atoi(argv[4]) : need.n_moe;
  mi.experts = argc > 5 ? atoi(argv[5]) : need.n_exp;
  if (need.flags & dm::DFlashSource::FLAG_SHORTLIST) mi.vocab = std::max(mi.vocab, 300000);
  if (!df.load(argv[1], mi, &pool, err)) {
    fprintf(stderr, "LOAD FAIL: %s\n", err.c_str());
    return 1;
  }
  const bool meta = refusals(argv[1], mi, need, pool);
  if ((df.flags & dm::DFlashSource::FLAG_SHORTLIST) && df.shortlist_ids.empty()) {
    fprintf(stderr, "LOAD FAIL: FLAG_SHORTLIST set but shortlist_ids empty\n");
    return 1;
  }
  df.shortlist_ids.clear();  // synthetic head below uses VOCAB=256
  std::mt19937 rng(7);
  std::normal_distribution<float> nd;
  const bool cpu_only = df.cpu_only;  // DMENG_DFLASH_CPU
  std::vector<float> tap((size_t)POSITIONS * df.n_tap * H), out_w((size_t)VOCAB * H);
  std::vector<const float*> taps;
  for (float& v : tap) v = nd(rng);
  for (int i = 0; i < POSITIONS; i++) taps.push_back(tap.data() + (size_t)i * df.n_tap * H);
  for (int k = 0; k < df.n_tap * H; k++) tap[(size_t)(POSITIONS - 3) * df.n_tap * H + k] *= 1e5f;  // (past fp16's range)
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
    df.prefetch = [&](int, const int32_t* e, int k) {
      r.picks.emplace_back(e, e + k);
      std::sort(r.picks.back().begin(), r.picks.back().end());
    };
    r.ids.assign((size_t)ANCHORS * n, -1);
    r.conf.assign((size_t)ANCHORS * n, 0.f);
    for (int t = 0; t < ANCHORS; t++) {
      const auto t0 = std::chrono::steady_clock::now();
      r.ok &= df.run(7 + t, df.block_len, r.ids.data() + (size_t)t * n, r.conf.data() + (size_t)t * n) == n;
      r.min_ms = std::min(r.min_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      r.gpu &= df.on_gpu;
    }
    if (!r.ok) fprintf(stderr, "RUN FAIL: %s %s: short run or a non-finite hidden state\n", cpu ? "cpu" : "metal", batched ? "head_n" : "head");
    if (r.picks.size() != ((df.flags & 1u) ? (size_t)ANCHORS * df.n_moe : 0)) {
      fprintf(stderr, "UNION PREFETCH FAIL: %zu batches of picks, want one per anchor and layer of the union head\n", r.picks.size());
      r.ok = false;
    }
    return r;
  };

  // ---- the context
  bool ok = meta;
  double push_cpu = 0, push_metal = 0, push_metal8 = 0;
  auto push_each = [&] { for (const float* t : taps) df.push_ctx(t); };
  Rows rc, rm;
  df.cpu_only = true;
  push_cpu = ms_of(push_each) / POSITIONS;
  ok &= df.ctx_on_gpu() == 0 && rows_of(df, rc);
  if (!cpu_only) {
    df.cpu_only = false;
    df.push_ctx(taps[0]);  // (the kernels are built)
    df.reset_ctx();
    push_metal = ms_of(push_each) / POSITIONS;
    if (df.ctx_on_gpu() != WINDOW) fprintf(stderr, "METAL FAIL: push_ctx fell back to the CPU\n"), ok = false;
    ok &= rows_of(df, rm) && same_rows("metal push_ctx vs cpu push_ctx", rc, rm, CTX_TOL);
    df.reset_ctx();
    df.push_ctx(taps.data(), 3);
    df.push_ctx(nullptr, 0);
    push_metal8 = ms_of([&] { for (int i = 3; i < POSITIONS; i += 8) df.push_ctx(taps.data() + i, 8); }) / (POSITIONS - 3);
    Rows rb;
    ok &= df.ctx_on_gpu() == WINDOW && rows_of(df, rb) && same_rows("metal push_ctx, 8 at once vs cpu", rc, rb, CTX_TOL);
    df.reset_ctx();
    df.push_ctx(taps.data(), POSITIONS);
    ok &= df.ctx_on_gpu() == WINDOW && rows_of(df, rb) && same_rows("metal push_ctx, all at once vs cpu", rc, rb, CTX_TOL);
  }
  // the nets' context: positions alike but for a fifth of their size. (Over a window of noise the net is ill-conditioned: taps
  // moved by 1e-4 of their size move the CPU's own confidences by up to 5e-2, so it could tell nothing about a backend.)
  std::vector<float> tap_net(tap.size());
  std::vector<const float*> taps_net;
  for (float& v : tap_net) v = 0.05f * (1 + 0.2f * nd(rng));
  for (int i = 0; i < POSITIONS; i++) taps_net.push_back(tap_net.data() + (size_t)i * df.n_tap * H);
  auto context = [&](bool cpu) {
    df.reset_ctx();
    df.cpu_only = cpu;
    for (const float* t : taps_net) df.push_ctx(t);
  };
  context(true);
  const Result ref = run(true, false), cpu_n = run(true, true);
  ok = ok && ref.ok && cpu_n.ok && same("cpu head_n vs cpu head", ref, cpu_n, CONF_TOL_SAME, 0);
  double metal_ms = -1;
  if (!cpu_only) {
    const Result up = run(false, true);  // Metal's net on the CPU's context, sent to the ring
    ok &= up.ok && up.gpu && df.ctx_on_gpu() == WINDOW && same("metal net, cpu ctx vs cpu", ref, up, CONF_TOL_CROSS, PICK_TOL_CROSS);
    context(false);
    const Result gpu = run(false, false), gpu_n = run(false, true);
    if (!gpu.gpu || !gpu_n.gpu) {  // (run() falls back to the CPU: never a pass that compared the CPU with itself)
      fprintf(stderr, "METAL FAIL: a run fell back to the CPU (DMENG_DFLASH_CPU=1 checks the CPU alone)\n");
      ok = false;
    }
    ok &= gpu.ok && gpu_n.ok;
    ok &= same("metal head vs cpu head", ref, gpu, CONF_TOL_CROSS, PICK_TOL_CROSS);
    ok &= same("metal head_n vs metal head", gpu, gpu_n, CONF_TOL_SAME, 0);
    metal_ms = std::min(gpu.min_ms, gpu_n.min_ms);
    const Result down = run(true, true);  // and the other way
    ok &= down.ok && !down.gpu && same("cpu net, metal ctx vs cpu", ref, down, CONF_TOL_CROSS, PICK_TOL_CROSS);
  }
  // ---- the cost rule
  df.cpu_only = cpu_only;
  df.prefetch = nullptr;
  df.head_n = [&](const float*, int m, int32_t* ids, float* conf) {
    for (int i = 0; i < m; i++) ids[i] = 1, conf[i] = 0.9f;
    return m;
  };
  dm::Draft d;
  for (int i = 0; i < 3; i++) df.propose({1}, 7, d);
  const double rms = df.run_ms();
  constexpr int N = 1200;
  const Sim bad = simulate(df, rms, 3 * rms, -1, N);    // declined every time, each run as dear as a plain step
  const double g_bad = df.expected_gain();
  const Sim lose = simulate(df, 4 * rms, 9 * rms, 0, N);  // verified, nothing kept
  const Sim win = simulate(df, 20 * rms, 30 * rms, 4, N);  // 5 tokens for 1.6 steps
  const double g_win = df.expected_gain();
  const bool earlier = !df.ask({1}, g_win * 1.01) && df.ask({1}, g_win * 0.5);
  df.adaptive = false;
  const Sim fixed = simulate(df, rms, 3 * rms, -1, 100);
  df.adaptive = true;
  df.restart();
  df.est = [](int) { return -1.0; };
  const bool cold = !df.ask({1}, 0);  // no plain step measured yet
  const bool rule = bad.runs <= 40 && bad.longest_rest >= 256 && bad.slowdown < 1.06 && lose.runs <= 40 && lose.slowdown < 1.10 && win.longest_rest == 0 &&
                    win.slowdown < 0.6 && earlier && fixed.runs == 100 && cold;
  printf("cost rule over %d tokens: declined runs=%ld time=%.3fx, rejected runs=%ld time=%.3fx, kept runs=%ld time=%.3fx, not adaptive runs=%ld/100, "
         "expected gain %.2f / %.2f, earlier offer first=%d, cold=%d %s\n", N, bad.runs, bad.slowdown, lose.runs, lose.slowdown, win.runs, win.slowdown,
         fixed.runs, g_bad, g_win, earlier, cold, rule ? "ok" : "FAIL");
  ok &= rule;
  // a rest keeps the taps and projects them before the next run: the same window
  df.est = [&](int n) { return n <= 1 ? 1e-3 : 1.0; };  // (every run loses)
  dm::DraftCtl ctl;
  std::vector<int32_t> hist{1};
  while (!df.resting()) df.ask(hist, 0), df.propose(hist, 7, d), df.outcome(ctl, 0, 1, false, 0, 1), hist.push_back(1);
  df.reset_ctx();
  const double push_rest = ms_of(push_each) / POSITIONS;
  const bool kept = df.ctx_on_gpu() == 0;
  Rows rr;
  ok &= kept && rows_of(df, rr) && df.ctx_on_gpu() == (cpu_only ? 0 : WINDOW) && same_rows("push_ctx while resting vs cpu", rc, rr, cpu_only ? 0 : CTX_TOL);
  printf("push_ctx ms per token: cpu %.3f, metal %.3f, metal by 8 %.3f, resting %.4f; metal/cpu run (net only, %d positions of context) %.2f ms\n", push_cpu,
         push_metal, push_metal8, push_rest, WINDOW, rms);
  printf("ids[0]");
  for (int i = 0; i < n; i++) printf(" %d:%.4f", ref.ids[i], ref.conf[i]);
  printf("\n%s backends=%s layers=%d H=%d block=%d bytes=%zu tok0=%d cpu_min_ms=%.2f metal_min_ms=%.2f\n", ok ? "DFLASH_CPP_PASS" : "DFLASH_CPP_FAIL",
         cpu_only ? "cpu" : "cpu+metal", df.n_layers, df.H, df.block_len, df.weight_bytes(), ref.ids[0], std::min(ref.min_ms, cpu_n.min_ms), metal_ms);
  return ok ? 0 : 1;
}
