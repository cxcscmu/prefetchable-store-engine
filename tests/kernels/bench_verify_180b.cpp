// Step 2A: Whole-pass & per-layer Metal GPU verify benchmark on Qwen3.8-Flash-Next (180B) shapes
// for W in {1, 2, 4, 8, 10}, comparing GpuHalf (MLX-standard FP16/FP32), GpuGemm (exact int32 gm),
// and CPU run_rows_n (8 threads, packed i8mm).
//
// Allocates a 1/4-scale physical slice (12 layers: 9 DeltaNet + 3 QSA + 1/4 lm_head = 1.13 GB AFF8,
// plus 12 * 45 = 540 AFF4 experts = 1.49 GB; ~2.63 GB total in one page-aligned region) and runs
// 4 passes (= exact 48-layer 180B weight traversal: 4.54 GB dense + 48 * U(W) experts) per step.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../../src/core/gpu_gemm.h"
#include "../../src/core/gpu_half.h"
#include "dmeng/kernels_batch.h"
#include "dmeng/pool.h"
#include "dmeng/weights.h"

using namespace dm;

struct Arena {
  uint8_t* base = nullptr;
  size_t bytes = 0, off = 0;
  std::mt19937 rng{17};

  bool init(size_t n) {
    std::string err;
    base = alloc_region(n, Mem::PLAIN, &err);
    bytes = n;
    if (!base) {
      fprintf(stderr, "alloc_region failed (%zu MB): %s\n", n >> 20, err.c_str());
      return false;
    }
    for (size_t i = 0; i < n; i += 4) {
      uint32_t v = rng();
      std::memcpy(base + i, &v, std::min<size_t>(4, n - i));
    }
    return true;
  }
  ~Arena() {
    if (base) free_region(base, bytes);
  }

  Weight make_mat(int bits, int R, int K) {
    const size_t NG = (size_t)K / 64;
    const size_t cb = (size_t)R * (bits == 8 ? (size_t)K : (size_t)K / 2);
    const size_t sb = (size_t)R * NG * 2;
    const size_t need = ((cb + 255) & ~size_t(255)) + ((sb + 255) & ~size_t(255)) * 2;
    if (off + need + 1024 > bytes) {
      fprintf(stderr, "Arena exhausted at off=%zu need=%zu bytes=%zu\n", off, need, bytes);
      abort();
    }
    uint8_t* c = base + off;
    off += (cb + 255) & ~size_t(255);
    _Float16* s = (_Float16*)(base + off);
    off += (sb + 255) & ~size_t(255);
    _Float16* b = (_Float16*)(base + off);
    off += (sb + 255) & ~size_t(255);
    const float sc = bits == 8 ? 0.0015f : 0.02f;
    for (size_t i = 0; i < (size_t)R * NG; i++) {
      s[i] = (_Float16)sc;
      b[i] = (_Float16)(-0.5f * sc * (bits == 8 ? 128.f : 8.f));
    }
    Weight w;
    w.kind = bits == 8 ? Weight::AFF8 : Weight::AFF4;
    w.rows = R;
    w.cols = K;
    w.c = c;
    w.s = (const uint16_t*)s;
    w.b = (const uint16_t*)b;
    return w;
  }
};

struct LayerW {
  bool is_qsa = false;
  std::vector<Weight> in_mats;
  Weight out_mat;
  Weight hc_down1, hc_up1, hc_down2, hc_up2;
  Weight sh_gate, sh_up, sh_down;
  Weight router;
  std::vector<Weight> exp_gate, exp_up, exp_down;
};

static size_t mat_bytes(const Weight& w) {
  const size_t n = (size_t)w.rows * w.cols;
  const size_t cb = w.kind == Weight::AFF8 ? n : n / 2;
  const size_t sb = (n / 64) * 4;
  return cb + sb;
}

static void build_exp_assign(int W, int K, int u_cnt, std::vector<std::vector<int>>& pos_out,
                             std::vector<std::vector<int>>& row_out) {
  pos_out.assign(u_cnt, {});
  row_out.assign(u_cnt, {});
  const int total_picks = W * K;
  for (int idx = 0; idx < total_picks; idx++) {
    int e = idx % u_cnt;
    int t = idx / K;
    int pick = idx % K;
    pos_out[e].push_back(t);
    row_out[e].push_back(t * K + pick);
  }
}

static double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  const int threads = argc > 1 ? atoi(argv[1]) : 8;
  const int rounds = argc > 2 ? atoi(argv[2]) : 5;
  const int cpu_rounds = argc > 3 ? atoi(argv[3]) : 3;

  constexpr int H = 2560;
  constexpr int I = 640;
  constexpr int SI = 640;
  constexpr int K_TOP = 10;
  constexpr int NE_MAX = 45;
  constexpr int NL_SLICE = 12;  // 9 DeltaNet + 3 QSA -> x4 passes = 48 layers
  constexpr int PASSES = 4;

  // Allocate ~2.80 GB page-aligned region
  Arena A;
  const size_t ARENA_BYTES = (size_t)2900 << 20;
  if (!A.init(ARENA_BYTES)) return 1;

  std::vector<LayerW> slice(NL_SLICE);
  size_t slice_dense_bytes = 0;
  size_t expert_bytes_each = 0;

  for (int l = 0; l < NL_SLICE; l++) {
    LayerW& L = slice[l];
    L.is_qsa = (l % 4 == 3);
    if (!L.is_qsa) {
      L.in_mats.push_back(A.make_mat(8, 10240, H));
      L.in_mats.push_back(A.make_mat(8, 6144, H));
      L.in_mats.push_back(A.make_mat(8, 64, H));
      L.in_mats.push_back(A.make_mat(8, 64, H));
    } else {
      L.in_mats.push_back(A.make_mat(8, 12288, H));
      L.in_mats.push_back(A.make_mat(8, 512, H));
      L.in_mats.push_back(A.make_mat(8, 512, H));
      L.in_mats.push_back(A.make_mat(8, 640, H));
    }
    L.out_mat = A.make_mat(8, H, 6144);
    L.hc_down1 = A.make_mat(8, 320, 10240);
    L.hc_up1 = A.make_mat(8, 10240, 320);
    L.hc_down2 = A.make_mat(8, 320, 10240);
    L.hc_up2 = A.make_mat(8, 10240, 320);
    L.sh_gate = A.make_mat(8, SI, H);
    L.sh_up = A.make_mat(8, SI, H);
    L.sh_down = A.make_mat(8, H, SI);
    L.router = A.make_mat(8, 512, H);

    for (auto& m : L.in_mats) slice_dense_bytes += mat_bytes(m);
    slice_dense_bytes += mat_bytes(L.out_mat) + mat_bytes(L.hc_down1) + mat_bytes(L.hc_up1) +
                         mat_bytes(L.hc_down2) + mat_bytes(L.hc_up2) + mat_bytes(L.sh_gate) +
                         mat_bytes(L.sh_up) + mat_bytes(L.sh_down) + mat_bytes(L.router);

    L.exp_gate.resize(NE_MAX);
    L.exp_up.resize(NE_MAX);
    L.exp_down.resize(NE_MAX);
    for (int e = 0; e < NE_MAX; e++) {
      L.exp_gate[e] = A.make_mat(4, I, H);
      L.exp_up[e] = A.make_mat(4, I, H);
      L.exp_down[e] = A.make_mat(4, H, I);
      if (l == 0 && e == 0) {
        expert_bytes_each = mat_bytes(L.exp_gate[e]) + mat_bytes(L.exp_up[e]) + mat_bytes(L.exp_down[e]);
      }
    }
  }
  Weight lm_head_quarter = A.make_mat(8, 62080, H);
  slice_dense_bytes += mat_bytes(lm_head_quarter);
  const double dense_gb_48 = (double)(slice_dense_bytes * PASSES) / 1e9;

  GpuHalf ghalf;
  GpuGemm ggemm;
  const bool has_half = ghalf.init() && ghalf.wrap(A.base, A.bytes);
  const bool has_gemm = ggemm.init() && ggemm.wrap(A.base, A.bytes);
  if (has_half) ghalf.touch();
  if (has_gemm) {
    ggemm.set_kernel(1);
    ggemm.touch();
  }

  Pool pool(threads);

  // Input buffers for max W = 10
  constexpr int W_MAX = 10;
  std::vector<std::vector<float>> buf_2560(W_MAX, std::vector<float>(H, 0.1f));
  std::vector<std::vector<float>> buf_6144(W_MAX, std::vector<float>(6144, 0.1f));
  std::vector<std::vector<float>> buf_10240(W_MAX, std::vector<float>(10240, 0.1f));
  std::vector<std::vector<float>> buf_320(W_MAX, std::vector<float>(320, 0.1f));
  std::vector<std::vector<float>> buf_640(W_MAX, std::vector<float>(SI, 0.1f));
  std::vector<float*> ptr_2560(W_MAX), ptr_6144(W_MAX), ptr_10240(W_MAX), ptr_320(W_MAX), ptr_640(W_MAX);
  std::vector<std::vector<float>> out_h(W_MAX, std::vector<float>(H, 0.0f));
  std::vector<float*> ptr_out_h(W_MAX);
  for (int i = 0; i < W_MAX; i++) {
    ptr_2560[i] = buf_2560[i].data();
    ptr_6144[i] = buf_6144[i].data();
    ptr_10240[i] = buf_10240[i].data();
    ptr_320[i] = buf_320[i].data();
    ptr_640[i] = buf_640[i].data();
    ptr_out_h[i] = out_h[i].data();
  }
  std::vector<float> moe_w(W_MAX * K_TOP, 0.1f);
  std::vector<float> sh_w(W_MAX, 0.5f);

  std::vector<XBuf> xb_2560(W_MAX), xb_6144(W_MAX), xb_10240(W_MAX), xb_320(W_MAX), xb_640(W_MAX);
  XQB qb_2560, qb_6144, qb_10240, qb_320, qb_640;
  for (int i = 0; i < W_MAX; i++) {
    xb_2560[i].init(H, Prec::I16);
    xb_2560[i].prep(buf_2560[i].data(), H);
    xb_6144[i].init(6144, Prec::I16);
    xb_6144[i].prep(buf_6144[i].data(), 6144);
    xb_10240[i].init(10240, Prec::I16);
    xb_10240[i].prep(buf_10240[i].data(), 10240);
    xb_320[i].init(320, Prec::I16);
    xb_320[i].prep(buf_320[i].data(), 320);
    xb_640[i].init(SI, Prec::I16);
    xb_640[i].prep(buf_640[i].data(), SI);
  }
  std::vector<float> cpu_out(65536 * W_MAX);

  struct WCase {
    int W, u_cnt;
  };
  const std::vector<WCase> wcases = {{1, 10}, {2, 16}, {4, 25}, {8, 39}, {10, 45}};

  printf("{\"dense_gb_48\":%.4f,\"expert_mb_each\":%.4f,\"has_half\":%s,\"has_gemm\":%s,\"threads\":%d,\"cases\":[\n",
         dense_gb_48, (double)expert_bytes_each / 1e6, has_half ? "true" : "false", has_gemm ? "true" : "false", threads);
  fflush(stdout);

  for (size_t wi = 0; wi < wcases.size(); wi++) {
    const int W = wcases[wi].W;
    const int u_cnt = wcases[wi].u_cnt;
    const double exp_gb_48 = (double)(NL_SLICE * PASSES) * (double)u_cnt * (double)expert_bytes_each / 1e9;
    const double tot_gb_48 = dense_gb_48 + exp_gb_48;

    std::vector<std::vector<int>> pos_v, row_v;
    build_exp_assign(W, K_TOP, u_cnt, pos_v, row_v);

    // Prepare XQBs for width W
    qb_2560.reserve(H, W);
    qb_6144.reserve(6144, W);
    qb_10240.reserve(10240, W);
    qb_320.reserve(320, W);
    qb_640.reserve(SI, W);
    for (int i = 0; i < W; i++) {
      xqb_set_from(qb_2560, i, xb_2560[i].q);
      xqb_set_from(qb_6144, i, xb_6144[i].q);
      xqb_set_from(qb_10240, i, xb_10240[i].q);
      xqb_set_from(qb_320, i, xb_320[i].q);
      xqb_set_from(qb_640, i, xb_640[i].q);
    }
    xqb_pad(qb_2560);
    xqb_pad(qb_6144);
    xqb_pad(qb_10240);
    xqb_pad(qb_320);
    xqb_pad(qb_640);

    // 1. GpuHalf Whole-Pass Batched (4 dense sets + 48 GpuHalf::moe calls)
    double half_dense_ms = 0, half_total_ms = 0;
    if (has_half) {
      std::vector<double> td, tt;
      for (int r = 0; r < rounds + 1; r++) {
        double ms_d = 0, ms_m = 0;
        for (int p = 0; p < PASSES; p++) {
          auto t0 = clk::now();
          ghalf.begin();
          int i2560 = ghalf.input(ptr_2560.data(), W, H);
          int i6144 = ghalf.input(ptr_6144.data(), W, 6144);
          int i10240 = ghalf.input(ptr_10240.data(), W, 10240);
          int i320 = ghalf.input(ptr_320.data(), W, 320);
          for (int l = 0; l < NL_SLICE; l++) {
            const LayerW& L = slice[l];
            for (const auto& m : L.in_mats) ghalf.add(m, m.rows, i2560, W);
            ghalf.add(L.out_mat, L.out_mat.rows, i6144, W);
            ghalf.add(L.hc_down1, L.hc_down1.rows, i10240, W);
            ghalf.add(L.hc_up1, L.hc_up1.rows, i320, W);
            ghalf.add(L.hc_down2, L.hc_down2.rows, i10240, W);
            ghalf.add(L.hc_up2, L.hc_up2.rows, i320, W);
            ghalf.add(L.router, L.router.rows, i2560, W);
          }
          ghalf.add(lm_head_quarter, lm_head_quarter.rows, i2560, W);
          if (!ghalf.run(pool)) {
            fprintf(stderr, "ghalf dense run failed\n");
            return 1;
          }
          ms_d += ms_since(t0);

          auto t1 = clk::now();
          for (int l = 0; l < NL_SLICE; l++) {
            const LayerW& L = slice[l];
            std::vector<GpuHalf::Exp> ex(u_cnt);
            for (int e = 0; e < u_cnt; e++) {
              ex[e].gate = &L.exp_gate[e];
              ex[e].up = &L.exp_up[e];
              ex[e].down = &L.exp_down[e];
              ex[e].pos = pos_v[e];
              ex[e].row = row_v[e];
            }
            if (!ghalf.moe(pool, ptr_2560.data(), W, H, K_TOP, I, ex, moe_w.data(), &L.sh_gate, &L.sh_up,
                           &L.sh_down, SI, sh_w.data(), ptr_out_h.data())) {
              fprintf(stderr, "ghalf moe failed\n");
              return 1;
            }
          }
          ms_m += ms_since(t1);
        }
        if (r > 0) {
          td.push_back(ms_d);
          tt.push_back(ms_d + ms_m);
        }
      }
      half_dense_ms = median_of(td);
      half_total_ms = median_of(tt);
    }

    // 2. GpuHalf Per-Layer Cadence (realistic causal sync: 3 submits per layer * 48 + 1 lm_head = 145 submits)
    double half_layer_ms = 0;
    if (has_half) {
      std::vector<double> tl;
      for (int r = 0; r < rounds + 1; r++) {
        auto t0 = clk::now();
        for (int p = 0; p < PASSES; p++) {
          for (int l = 0; l < NL_SLICE; l++) {
            const LayerW& L = slice[l];
            // Submit 1: attn_in + hc1
            ghalf.begin();
            int i2560 = ghalf.input(ptr_2560.data(), W, H);
            int i10240 = ghalf.input(ptr_10240.data(), W, 10240);
            for (const auto& m : L.in_mats) ghalf.add(m, m.rows, i2560, W);
            ghalf.add(L.hc_down1, L.hc_down1.rows, i10240, W);
            ghalf.run(pool);
            // Submit 2: attn_out + hc1_up + hc2 + router
            ghalf.begin();
            int i6144 = ghalf.input(ptr_6144.data(), W, 6144);
            int i320 = ghalf.input(ptr_320.data(), W, 320);
            int i2560b = ghalf.input(ptr_2560.data(), W, H);
            int i10240b = ghalf.input(ptr_10240.data(), W, 10240);
            ghalf.add(L.out_mat, L.out_mat.rows, i6144, W);
            ghalf.add(L.hc_up1, L.hc_up1.rows, i320, W);
            ghalf.add(L.hc_down2, L.hc_down2.rows, i10240b, W);
            ghalf.add(L.hc_up2, L.hc_up2.rows, i320, W);
            ghalf.add(L.router, L.router.rows, i2560b, W);
            ghalf.run(pool);
            // Submit 3: MoE (routed + shared)
            std::vector<GpuHalf::Exp> ex(u_cnt);
            for (int e = 0; e < u_cnt; e++) {
              ex[e].gate = &L.exp_gate[e];
              ex[e].up = &L.exp_up[e];
              ex[e].down = &L.exp_down[e];
              ex[e].pos = pos_v[e];
              ex[e].row = row_v[e];
            }
            ghalf.moe(pool, ptr_2560.data(), W, H, K_TOP, I, ex, moe_w.data(), &L.sh_gate, &L.sh_up,
                      &L.sh_down, SI, sh_w.data(), ptr_out_h.data());
          }
          ghalf.begin();
          int i2560c = ghalf.input(ptr_2560.data(), W, H);
          ghalf.add(lm_head_quarter, lm_head_quarter.rows, i2560c, W);
          ghalf.run(pool);
        }
        double ms = ms_since(t0);
        if (r > 0) tl.push_back(ms);
      }
      half_layer_ms = median_of(tl);
    }

    // 3. GpuGemm (Exact bit-for-bit int32 gm kernel) - 4 Batched Sets
    double gemm_dense_ms = 0, gemm_total_ms = 0;
    if (has_gemm) {
      std::vector<double> td, tt;
      for (int r = 0; r < rounds + 1; r++) {
        double ms_d = 0, ms_e = 0;
        for (int p = 0; p < PASSES; p++) {
          auto t0 = clk::now();
          ggemm.begin();
          int s2560 = ggemm.stage(qb_2560);
          int s6144 = ggemm.stage(qb_6144);
          int s10240 = ggemm.stage(qb_10240);
          int s320 = ggemm.stage(qb_320);
          int s640 = ggemm.stage(qb_640);
          for (int l = 0; l < NL_SLICE; l++) {
            const LayerW& L = slice[l];
            for (const auto& m : L.in_mats)
              ggemm.add(8, m.c, (const _Float16*)m.s, (const _Float16*)m.b, m.cols, m.rows, W, s2560);
            ggemm.add(8, L.out_mat.c, (const _Float16*)L.out_mat.s, (const _Float16*)L.out_mat.b, 6144, H, W, s6144);
            ggemm.add(8, L.hc_down1.c, (const _Float16*)L.hc_down1.s, (const _Float16*)L.hc_down1.b, 10240, 320, W, s10240);
            ggemm.add(8, L.hc_up1.c, (const _Float16*)L.hc_up1.s, (const _Float16*)L.hc_up1.b, 320, 10240, W, s320);
            ggemm.add(8, L.hc_down2.c, (const _Float16*)L.hc_down2.s, (const _Float16*)L.hc_down2.b, 10240, 320, W, s10240);
            ggemm.add(8, L.hc_up2.c, (const _Float16*)L.hc_up2.s, (const _Float16*)L.hc_up2.b, 320, 10240, W, s320);
            ggemm.add(8, L.sh_gate.c, (const _Float16*)L.sh_gate.s, (const _Float16*)L.sh_gate.b, H, SI, W, s2560);
            ggemm.add(8, L.sh_up.c, (const _Float16*)L.sh_up.s, (const _Float16*)L.sh_up.b, H, SI, W, s2560);
            ggemm.add(8, L.sh_down.c, (const _Float16*)L.sh_down.s, (const _Float16*)L.sh_down.b, SI, H, W, s640);
            ggemm.add(8, L.router.c, (const _Float16*)L.router.s, (const _Float16*)L.router.b, H, 512, W, s2560);
          }
          ggemm.add(8, lm_head_quarter.c, (const _Float16*)lm_head_quarter.s, (const _Float16*)lm_head_quarter.b, H,
                    lm_head_quarter.rows, W, s2560);
          int nc = ggemm.prepare();
          for (int i = 0; i < nc; i++) ggemm.copy(i);
          ggemm.submit();
          if (!ggemm.finish()) {
            fprintf(stderr, "ggemm dense finish failed\n");
            return 1;
          }
          ms_d += ms_since(t0);

          auto t1 = clk::now();
          ggemm.begin();
          int se2560 = ggemm.stage(qb_2560);
          int se640 = ggemm.stage(qb_640);
          for (int l = 0; l < NL_SLICE; l++) {
            const LayerW& L = slice[l];
            for (int e = 0; e < u_cnt; e++) {
              const int ne = (int)pos_v[e].size();
              ggemm.add(4, L.exp_gate[e].c, (const _Float16*)L.exp_gate[e].s, (const _Float16*)L.exp_gate[e].b, H, I,
                        ne, se2560, pos_v[e].data());
              ggemm.add(4, L.exp_up[e].c, (const _Float16*)L.exp_up[e].s, (const _Float16*)L.exp_up[e].b, H, I, ne,
                        se2560, pos_v[e].data());
              ggemm.add(4, L.exp_down[e].c, (const _Float16*)L.exp_down[e].s, (const _Float16*)L.exp_down[e].b, I, H,
                        ne, se640, pos_v[e].data());
            }
          }
          int nce = ggemm.prepare();
          for (int i = 0; i < nce; i++) ggemm.copy(i);
          ggemm.submit();
          if (!ggemm.finish()) {
            fprintf(stderr, "ggemm exp finish failed\n");
            return 1;
          }
          ms_e += ms_since(t1);
        }
        if (r > 0) {
          td.push_back(ms_d);
          tt.push_back(ms_d + ms_e);
        }
      }
      gemm_dense_ms = median_of(td);
      gemm_total_ms = median_of(tt);
    }

    // 4. CPU run_rows_n (8 threads, packed i8mm for W > 1)
    double cpu_dense_ms = 0, cpu_total_ms = 0;
    {
      const XQ* xq_2560[W_MAX];
      const XQ* xq_6144[W_MAX];
      const XQ* xq_10240[W_MAX];
      const XQ* xq_320[W_MAX];
      const XQ* xq_640[W_MAX];
      const float* xf_2560[W_MAX];
      const float* xf_6144[W_MAX];
      const float* xf_10240[W_MAX];
      const float* xf_320[W_MAX];
      const float* xf_640[W_MAX];
      float* yo[W_MAX];
      for (int i = 0; i < W; i++) {
        xq_2560[i] = &xb_2560[i].q;
        xq_6144[i] = &xb_6144[i].q;
        xq_10240[i] = &xb_10240[i].q;
        xq_320[i] = &xb_320[i].q;
        xq_640[i] = &xb_640[i].q;
        xf_2560[i] = buf_2560[i].data();
        xf_6144[i] = buf_6144[i].data();
        xf_10240[i] = buf_10240[i].data();
        xf_320[i] = buf_320[i].data();
        xf_640[i] = buf_640[i].data();
        yo[i] = cpu_out.data() + (size_t)i * 65536;
      }
      const XQB* q2560 = W > 1 ? &qb_2560 : nullptr;
      const XQB* q6144 = W > 1 ? &qb_6144 : nullptr;
      const XQB* q10240 = W > 1 ? &qb_10240 : nullptr;
      const XQB* q320 = W > 1 ? &qb_320 : nullptr;
      const XQB* q640 = W > 1 ? &qb_640 : nullptr;

      std::vector<double> td, tt;
      for (int r = 0; r < cpu_rounds + 1; r++) {
        double ms_d = 0, ms_e = 0;
        for (int p = 0; p < PASSES; p++) {
          auto t0 = clk::now();
          for (int l = 0; l < NL_SLICE; l++) {
            const LayerW& L = slice[l];
            std::vector<JobN> jb;
            for (const auto& m : L.in_mats) jb.push_back({&m, W, xq_2560, xf_2560, yo, q2560});
            jb.push_back({&L.out_mat, W, xq_6144, xf_6144, yo, q6144});
            jb.push_back({&L.hc_down1, W, xq_10240, xf_10240, yo, q10240});
            jb.push_back({&L.hc_up1, W, xq_320, xf_320, yo, q320});
            jb.push_back({&L.hc_down2, W, xq_10240, xf_10240, yo, q10240});
            jb.push_back({&L.hc_up2, W, xq_320, xf_320, yo, q320});
            jb.push_back({&L.sh_gate, W, xq_2560, xf_2560, yo, q2560});
            jb.push_back({&L.sh_up, W, xq_2560, xf_2560, yo, q2560});
            jb.push_back({&L.sh_down, W, xq_640, xf_640, yo, q640});
            jb.push_back({&L.router, W, xq_2560, xf_2560, yo, q2560});
            run_rows_n(pool, jb.data(), (int)jb.size(), 32);
          }
          JobN j_lm{&lm_head_quarter, W, xq_2560, xf_2560, yo, q2560};
          run_rows_n(pool, &j_lm, 1, 32);
          ms_d += ms_since(t0);

          auto t1 = clk::now();
          for (int l = 0; l < NL_SLICE; l++) {
            const LayerW& L = slice[l];
            for (int e = 0; e < u_cnt; e++) {
              const int ne = (int)pos_v[e].size();
              const XQ* xqe_in[W_MAX];
              const XQ* xqe_dn[W_MAX];
              const float* xfe_in[W_MAX];
              const float* xfe_dn[W_MAX];
              for (int j = 0; j < ne; j++) {
                int tp = pos_v[e][j];
                xqe_in[j] = &xb_2560[tp].q;
                xqe_dn[j] = &xb_640[tp].q;
                xfe_in[j] = buf_2560[tp].data();
                xfe_dn[j] = buf_640[tp].data();
              }
              JobN je[3] = {{&L.exp_gate[e], ne, xqe_in, xfe_in, yo, nullptr},
                            {&L.exp_up[e], ne, xqe_in, xfe_in, yo, nullptr},
                            {&L.exp_down[e], ne, xqe_dn, xfe_dn, yo, nullptr}};
              run_rows_n(pool, je, 3, 32);
            }
          }
          ms_e += ms_since(t1);
        }
        if (r > 0) {
          td.push_back(ms_d);
          tt.push_back(ms_d + ms_e);
        }
      }
      cpu_dense_ms = median_of(td);
      cpu_total_ms = median_of(tt);
    }

    printf("{\"W\":%d,\"u_cnt\":%d,\"exp_gb_48\":%.4f,\"tot_gb_48\":%.4f,"
           "\"gpu_half_batch_dense_ms\":%.2f,\"gpu_half_batch_total_ms\":%.2f,\"gpu_half_layer_total_ms\":%.2f,"
           "\"gpu_gemm_batch_dense_ms\":%.2f,\"gpu_gemm_batch_total_ms\":%.2f,"
           "\"cpu_dense_ms\":%.2f,\"cpu_total_ms\":%.2f}%s\n",
           W, u_cnt, exp_gb_48, tot_gb_48, half_dense_ms, half_total_ms, half_layer_ms, gemm_dense_ms, gemm_total_ms,
           cpu_dense_ms, cpu_total_ms, wi + 1 < wcases.size() ? "," : "");
    fflush(stdout);
  }
  printf("]}\n");
  return 0;
}
