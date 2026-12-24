// Half-precision products on the GPU for the fast prompt path (see gpu_half.h). Objective-C++ with ARC (-fobjc-arc).
#include "gpu_half_internal.h"
#include <atomic>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <thread>

namespace dm {

// A chip is taken for the GPU only when its copies are WIN times the CPU's and over WIDE_GB_S: about even bandwidth goes to the
// CPU, whose path has no command buffers to wait for and gives the exact mode's bits. The floor is all a base M4's memory can
// move (128-bit LPDDR5X-7500; M1 to M3 less), so other processes' load, which slows the CPU's copies, cannot flip the choice
// (and with it the output's bits) from one run to the next. Both figures are rough: a GPU this briefly busy is not at its full
// clock, and the CPU's copies partly come from its L2; both errors favour the CPU, the default without a probe.
static constexpr double WIN = 1.25, WIDE_GB_S = 120;

static GpuHalf::BwProbe run_bw_probe() {
  using clk = std::chrono::steady_clock;
  auto ms_from = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
  GpuHalf::BwProbe p;
  @autoreleasepool {
    const auto t0 = clk::now();
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return p;
    NSString* nm = dev.name ?: @"";
    p.name = nm.UTF8String;
    p.wide_name = [nm containsString:@"Pro"] || [nm containsString:@"Max"] || [nm containsString:@"Ultra"];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    p.device_ms = ms_from(t0);
    const auto t1 = clk::now();
    const size_t N = (size_t)8 << 20;
    id<MTLBuffer> a = [dev newBufferWithLength:N options:MTLResourceStorageModeShared];
    id<MTLBuffer> b = [dev newBufferWithLength:N options:MTLResourceStorageModeShared];
    if (!q || !a || !b) return p;
    // the GPU: blits (nothing to compile), queued back to back so that its clock stays up. The first maps the pages; the best of
    // the others counts
    id<MTLCommandBuffer> cb[4];
    for (auto& c : cb) {
      c = [q commandBuffer];
      id<MTLBlitCommandEncoder> en = [c blitCommandEncoder];
      [en copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:N];
      [en endEncoding];
      [c commit];
    }
    [cb[3] waitUntilCompleted];
    for (int r = 0; r < 4; r++) {
      const double s = cb[r].GPUEndTime - cb[r].GPUStartTime;
      if (cb[r].status != MTLCommandBufferStatusCompleted || !(s > 0)) return p;
      if (r) p.gpu_gb_s = std::max(p.gpu_gb_s, 2.0 * N / s / 1e9);
    }
    // the CPU: the same copy over the performance cores
    int nt = 0;
    size_t len = sizeof nt;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &nt, &len, nullptr, 0) || nt < 1) nt = 4;
    nt = std::min(nt, 16);
    const size_t part = N / nt / 16384 * 16384;
    const uint8_t* src = (const uint8_t*)a.contents;
    uint8_t* dst = (uint8_t*)b.contents;
    std::atomic<int> at{0};
    double cs[2] = {0, 0};
    auto meet = [&](int k) {  // every thread's k-th arrival (yields: the machine may be busy)
      at.fetch_add(1);
      while (at.load(std::memory_order_acquire) < k * nt) std::this_thread::yield();
    };
    auto copies = [&](int i) {
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
      for (int r = 0; r < 2; r++) {
        meet(2 * r + 1);
        const auto c0 = clk::now();
        std::memcpy(dst + part * i, src + part * i, part);
        meet(2 * r + 2);
        if (!i) cs[r] = ms_from(c0) / 1e3;
      }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) th.emplace_back(copies, i);
    for (auto& t : th) t.join();
    for (double s : cs)
      if (s > 0) p.cpu_gb_s = std::max(p.cpu_gb_s, 2.0 * part * nt / s / 1e9);
    p.gpu_wins = p.gpu_gb_s >= WIDE_GB_S && p.gpu_gb_s >= WIN * p.cpu_gb_s;
    p.ran = true;
    p.ms = ms_from(t1);
  }
  return p;
}

const GpuHalf::BwProbe& GpuHalf::bw_probe() {
  static const BwProbe p = run_bw_probe();
  return p;
}

bool GpuHalf::device_is_high_bw() {
#if TARGET_OS_IPHONE
  return true;  // iOS lacks M4 SME; Metal GPU + Metal DSpark wins (+11% verified on iPhone 15 Plus)
#else
  const BwProbe& p = bw_probe();
  return p.wide_name || p.gpu_wins;
#endif
}

bool GpuHalf::init() {
  @autoreleasepool {
    if (impl) return true;
    HImpl* g = new HImpl();
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) {
      delete g;
      return false;
    }
    NSError* err = nil;
    MTLCompileOptions* co = [MTLCompileOptions new];
    id<MTLLibrary> lib = [g->dev newLibraryWithSource:[NSString stringWithUTF8String:kGpuHalfShaderSrc] options:co error:&err];
    if (!lib) {
      fprintf(stderr, "gpu_half: %s\n", err ? err.localizedDescription.UTF8String : "kernel compile failed");
      delete g;
      return false;
    }
    g->lib = lib;
    const char* nm[3][4] = {
      {"hg_a0", "hg_b0", "hg_c0", "hg_d0"},
      {"hg_a1", "hg_b1", "hg_c1", "hg_d1"},
      {"hg_a2", "hg_b2", "hg_c2", "hg_d2"},
    };
    for (int m = 0; m < 3; m++)
      for (int v = 0; v < 4; v++) {
        g->ps[m][v] = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:nm[m][v]]] error:&err];
        if (!g->ps[m][v] || g->ps[m][v].maxTotalThreadsPerThreadgroup < 128) {
          fprintf(stderr, "gpu_half: kernel %s unavailable\n", nm[m][v]);
          delete g;
          return false;
        }
      }
    g->comb = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc"] error:&err];
    g->qa = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qa"] error:&err];
    g->gd = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn"] error:&err];
    g->df_norm = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"df_rmsnorm"] error:&err];
    g->df_add = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"df_add"] error:&err];
    g->df_silu = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"df_silu_mul"] error:&err];
    g->df_attn = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"df_rope_attn"] error:&err];
    g->df_tap_copy = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"df_tap_copy_k"] error:&err];
    g->hc_norm = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_norm_k"] error:&err];
    g->hc_mix = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_mix_k"] error:&err];
    g->hc_add = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_add_k"] error:&err];
    g->hc_add_norm = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_add_norm_k"] error:&err];
    g->qsa_prep = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_prep_k"] error:&err];
    g->qsa_pool = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_pool_k"] error:&err];
    g->qsa_score = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_score_k"] error:&err];
    g->qsa_select = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_select_k"] error:&err];
    g->gd_conv = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_conv_dec"] error:&err];
    g->gd_dec = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_dec"] error:&err];
    g->gd_dec1 = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_dec1"] error:&err];
    g->route_pick = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"route_pick_k"] error:&err];
    if (g->gd && g->gd.maxTotalThreadsPerThreadgroup < 512) g->gd = nil;
    if (g->gd_dec && g->gd_dec.maxTotalThreadsPerThreadgroup < 512) g->gd_dec = nil;
    if (g->gd_dec1 && g->gd_dec1.maxTotalThreadsPerThreadgroup < 128) g->gd_dec1 = nil;
    if (g->route_pick && g->route_pick.maxTotalThreadsPerThreadgroup < 128) g->route_pick = nil;
    auto kern = [&](const char* nm) -> id<MTLComputePipelineState> {
      id<MTLComputePipelineState> p = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:nm]] error:&err];
      if (p && p.maxTotalThreadsPerThreadgroup >= 128 && p.threadExecutionWidth == 32) return p;
      fprintf(stderr, "gpu_half: kernel %s unavailable (%s)\n", nm, err ? err.localizedDescription.UTF8String : "too few threads");
      return nil;
    };
    g->ink_norm = kern("ink_norm_k"), g->ink_depth = kern("ink_depth_k"), g->ink_gate = kern("ink_gate_k"), g->ink_sconv = kern("ink_sconv_k");
    g->ink_prep = kern("ink_prep_k"), g->ink_attn = kern("ink_attn_k"), g->ink_merge = kern("ink_merge_k");
    g->ds_mix = kern("ds_mix_k"), g->ds_norm = kern("ds_norm_k"), g->ds_engram = kern("ds_engram_k"), g->ds_prep = kern("ds_prep_k");
    g->ds_pool = kern("ds_pool_k"), g->ds_group = kern("ds_group_k"), g->ds_score = kern("ds_score_k"), g->ds_bmax = kern("ds_bmax_k");
    g->ds_select = kern("ds_select_k"), g->ds_attn = kern("ds_attn_k"), g->ds_merge = kern("ds_merge_k");
    g->head_arg = kern("head_argmax_k");
    if (!g->qa) fprintf(stderr, "gpu_half: no attention kernel (%s)\n", err ? err.localizedDescription.UTF8String : "");
    g->q = [g->dev newCommandQueue];
    if (!g->comb || !g->q) {
      fprintf(stderr, "gpu_half: %s\n", err ? err.localizedDescription.UTF8String : "no combination kernel or queue");
      delete g;
      return false;
    }
    g->page = (size_t)getpagesize();
    g->max_len = (size_t)g->dev.maxBufferLength;
    impl = g;
    return true;
  }
}

GpuHalf::~GpuHalf() { delete (HImpl*)impl; }

bool GpuHalf::wrap(const void* base, size_t bytes) {
  @autoreleasepool {
    if (!impl || !base || !bytes) return false;
    HImpl& g = *(HImpl*)impl;
    if ((uintptr_t)base % g.page) return false;
    for (auto& w : g.wb)
      if (w.base == base) return true;  // already
    const size_t len = (bytes + g.page - 1) / g.page * g.page;
    const size_t W = std::min(len, g.max_len / g.page * g.page);
    if (W < (size_t)64 << 20 && W < len) return false;
    const size_t stride = W == len ? len : W / 2;
    bool any = false;
    for (size_t o = 0; o < len; o += stride) {
      const size_t l = std::min(W, len - o);
      id<MTLBuffer> b = [g.dev newBufferWithBytesNoCopy:(void*)((const uint8_t*)base + o) length:l options:MTLResourceStorageModeShared
                                            deallocator:nil];
      if (!b) return any;
      g.wb.push_back({b, (const uint8_t*)base + o, l});
      any = true;
      if (o + l >= len) break;
    }
    return any;
  }
}

bool GpuHalf::holds(const Weight& w) const { return impl && ((const HImpl*)impl)->find_w(w) >= 0; }

size_t GpuHalf::wrapped_bytes() const {
  if (!impl) return 0;
  size_t s = 0;
  for (auto& w : ((const HImpl*)impl)->wb) s += w.len;
  return s;
}

void GpuHalf::touch() {
  if (!impl) return;
  HImpl& g = *(HImpl*)impl;
  id<MTLBuffer> o = [g.dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [g.q commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  for (auto& w : g.wb) [bl copyFromBuffer:w.b sourceOffset:0 toBuffer:o destinationOffset:0 size:16];
  [bl endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
}

void GpuHalf::begin() { ((HImpl*)impl)->clear(); }

int GpuHalf::input(const float* const* rows, int n, int K) {
  HImpl& g = *(HImpl*)impl;
  for (size_t i = 0; i < g.ins.size(); i++)
    if (g.ins[i].rows == rows && g.ins[i].n == n && g.ins[i].K == K) return (int)i;
  g.ins.push_back({rows, n, K, 0});
  return (int)g.ins.size() - 1;
}

int GpuHalf::add(const Weight& w, int R, int in, int n, const int* map) {
  HImpl& g = *(HImpl*)impl;
  if (in < 0 || in >= (int)g.ins.size() || n <= 0 || R <= 0 || R > w.rows || g.ins[in].K != w.cols) return -1;
  const int wbi = g.find_w(w);
  if (wbi < 0) return -1;
  const bool hmv_only = (w.kind == Weight::BF16 || w.kind == Weight::F32 || (w.cols % 64 != 0));
  const int v = hmv_only ? hmv_variant(n) : variant(n);
  const int t = g.push(w, nullptr, wbi, R, n, 0, v);
  int mi = -1;
  if (map) {
    for (size_t i = 0; i < g.maps.size() && mi < 0; i++)
      if (g.maps[i].p == map && g.maps[i].n == n) mi = (int)i;
    if (mi < 0) {
      g.maps.push_back({map, n, 0});
      mi = (int)g.maps.size() - 1;
    }
  }
  g.job_in.push_back(in);
  g.job_map.push_back(mi);
  g.job_n.push_back(n);
  flops += 2.0 * R * w.cols * n;
  return t;
}

bool GpuHalf::run(Pool& pool) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    if (g.jobs.empty()) return true;
    const auto t0 = hclk::now();
    size_t off = 0;
    auto take = [&](size_t n) {
      const size_t o = off;
      off += al(n);
      return o;
    };
    for (auto& I : g.ins) I.off = take((size_t)I.n * I.K * 2);
    for (auto& M : g.maps) M.off = take((size_t)M.n * 4);
    for (size_t i = 0; i < g.jobs.size(); i++) {
      HJob& j = g.jobs[i];
      const int v = g.job_var[i];
      j.x = g.ins[g.job_in[i]].off;
      j.xm = g.job_map[i] >= 0 ? g.maps[g.job_map[i]].off : NOMAP;
      j.ld = (uint32_t)(j.tr * TRv[0][v]);
      const size_t np = (size_t)j.nq * TQv[v];
      // few tiles over a long input (the low-rank mixes: 320 rows of 10,240 inputs): the input split in ks parts, their
      // partial sums added by out()'s reader (fills the GPU; the sum order is fixed)
      const uint32_t tiles = j.tr * j.nq;
      const uint32_t kmin = (v >= 4) ? 512u : 64u;
      j.ks = 1;
      while (tiles * j.ks * 2 <= 160 && j.K % (j.ks * 2 * kmin) == 0 && j.K / (j.ks * 2) >= 512) j.ks *= 2;
      j.ps = (uint32_t)(np * j.ld);
      j.y = take(np * j.ld * 4 * j.ks);
    }
    g.tile();
    if (!g.grow(g.st, g.st_cap, off) || !g.grow(g.jb, g.jb_cap, g.jobs.size() * sizeof(HJob)) || !g.grow(g.tt, g.tt_cap, g.tiles.size() * 4)) {
      failed++;
      return false;
    }
    std::memcpy(g.jb.contents, g.jobs.data(), g.jobs.size() * sizeof(HJob));
    std::memcpy(g.tt.contents, g.tiles.data(), g.tiles.size() * 4);
    uint8_t* S = (uint8_t*)g.st.contents;
    // staging: the inputs to half, row by row (the caller's threads), and the maps
    std::vector<std::pair<int, int>> rowsj;
    for (size_t i = 0; i < g.ins.size(); i++)
      for (int r = 0; r < g.ins[i].n; r += 16) rowsj.push_back({(int)i, r});
    parallel_for(pool, (int)rowsj.size(), [&](int u) {
      const auto& I = g.ins[rowsj[u].first];
      for (int r = rowsj[u].second; r < std::min(I.n, rowsj[u].second + 16); r++) {
        _Float16* d = (_Float16*)(S + I.off) + (size_t)r * I.K;
        const float* s = I.rows[r];
        for (int k = 0; k < I.K; k++) d[k] = (_Float16)s[k];
      }
    });
    for (auto& M : g.maps) {
      uint32_t* d = (uint32_t*)(S + M.off);
      for (int t = 0; t < M.n; t++) d[t] = (uint32_t)M.p[t];
    }
    ms_stage += ms_from(t0);
    const auto t1 = hclk::now();
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setBuffer:g.st offset:0 atIndex:1];
    [en setBuffer:g.jb offset:0 atIndex:2];
    [en setBuffer:g.tt offset:0 atIndex:3];
    g.encode(en, 0, 0);
    [en endEncoding];
    const bool ok = g.commit_wait(cb);
    ms_gpu += ms_from(t1);
    sets++;
    if (!ok) failed++;
    return ok;
  }
}

void GpuHalf::row(int t, int q, float* dst) const {
  const HImpl& g = *(const HImpl*)impl;
  const HJob& j = g.jobs[t];
  const float* y = (const float*)((const uint8_t*)g.st.contents + j.y) + (size_t)q * j.ld;
  if (j.ks == 1) {
    std::memcpy(dst, y, (size_t)j.R * 4);
    return;
  }
  for (uint32_t r = 0; r < j.R; r++) {
    float a = y[r];
    for (uint32_t p = 1; p < j.ks; p++) a += y[(size_t)p * j.ps + r];
    dst[r] = a;
  }
}

// A MoE block in waves: moe_begin stages the inputs and sizes the buffers, each moe_wave encodes and commits its experts'
// gate-up and down (the shared expert's with the first wave; no wait: the GPU runs a wave while the caller waits for the
// next records to land), moe_end commits the combination, waits for every wave and copies the outputs
bool GpuHalf::moe_begin(Pool& pool, const float* const* x, int P, int H, int K, int I, const Weight* sh_gate, const Weight* sh_up,
                        const Weight* sh_down, int SI, int act, float gcap, float ucap) {
  @autoreleasepool {
    if (!impl || P <= 0) return false;
    HImpl& g = *(HImpl*)impl;
    HImpl::Moe& m = g.moe;
    m = HImpl::Moe();
    const auto t0 = hclk::now();
    m.sh = sh_gate && sh_down;
    if (m.sh && (g.find_w(*sh_gate) < 0 || (sh_up && sh_up->kind != Weight::NONE && g.find_w(*sh_up) < 0) || g.find_w(*sh_down) < 0 || SI <= 0))
      return false;
    m.P = P, m.H = H, m.K = K, m.I = I, m.SI = SI, m.act = act, m.gcap = gcap, m.ucap = ucap;
    m.sg = sh_gate, m.su = sh_up, m.sd = sh_down;
    const int A = P * K + (m.sh ? P : 0);
    size_t off = 0;
    auto take = [&](size_t n) {
      const size_t o = off;
      off += al(n);
      return o;
    };
    m.ox = take((size_t)P * H * 2), m.oact = take((size_t)P * K * I * 2), m.oact_sh = m.sh ? take((size_t)P * SI * 2) : 0;
    m.oe = take((size_t)A * H * 2), m.ow = take((size_t)P * K * 4);
    m.osw = take((size_t)P * 4), m.oy = take((size_t)P * H * 4);
    m.omap = take((size_t)A * 8 + (size_t)(P * K + (m.sh ? 2 : 0)) * 512);  // the users' maps (and slack for the alignment of each)
    m.omap_end = off;
    if (!g.grow(g.st, g.st_cap, off)) {
      failed++;
      return false;
    }
    uint8_t* S = (uint8_t*)g.st.contents;
    parallel_for(pool, (P + 15) / 16, [&](int u) {
      for (int i = u * 16; i < std::min(P, u * 16 + 16); i++) {
        _Float16* d = (_Float16*)(S + m.ox) + (size_t)i * H;
        for (int k = 0; k < H; k++) d[k] = (_Float16)x[i][k];
      }
    });
    m.live = true;
    ms_stage += ms_from(t0);
    return true;
  }
}

bool GpuHalf::moe_wave(Pool& pool, const Exp* const* ex, int ne) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    HImpl::Moe& m = g.moe;
    if (!m.live) return false;
    const auto t0 = hclk::now();
    g.clear();
    uint8_t* S = (uint8_t*)g.st.contents;
    auto add2 = [&](const Weight& gw, const Weight* uw, const Weight& dw, int inter, size_t oact_buf, int n, size_t mpos, size_t mrow, size_t mact) {
      const bool fused = (!uw || uw->kind == Weight::NONE);
      if (g.find_w(gw) < 0 || g.find_w(dw) < 0) return false;
      if (!fused && g.find_w(*uw) != g.find_w(gw)) return false;  // gate and up must share a buffer
      const int vg = (gw.cols % 64 != 0) ? hmv_variant(n) : variant(n);
      const int vd = (dw.cols % 64 != 0) ? hmv_variant(n) : variant(n);
      const int a = g.push(gw, fused ? nullptr : uw, g.find_w(gw), inter, n, 1, vg);
      g.jobs[a].x = m.ox;
      g.jobs[a].xm = mpos;
      g.jobs[a].y = oact_buf;
      g.jobs[a].ym = mact;
      g.jobs[a].ld = (uint32_t)inter;
      g.jobs[a].ps = fused ? 1u : 0u;
      const int b = g.push(dw, nullptr, g.find_w(dw), m.H, n, 2, vd);
      g.jobs[b].x = oact_buf;
      g.jobs[b].xm = mact;
      g.jobs[b].y = m.oe;
      g.jobs[b].ym = mrow;
      g.jobs[b].ld = (uint32_t)m.H;
      flops += 2.0 * n * 3.0 * inter * m.H;
      return true;
    };
    auto map = [&](size_t n) {
      const size_t o = m.omap;
      m.omap += al(n * 4);
      return o;
    };
    std::vector<std::pair<size_t, size_t>> mp(ne);
    for (int k = 0; k < ne; k++) {
      const Exp& e = *ex[k];
      if (e.pos.empty()) continue;
      const bool fused = (!e.up || e.up->kind == Weight::NONE);
      if (!e.gate || !e.down || e.gate->cols != m.H || e.down->cols != m.I || e.gate->rows != (fused ? 2 * m.I : m.I))
        return (m.live = false), false;
      mp[k] = {map(e.pos.size()), map(e.row.size())};
      if (m.omap > m.omap_end || !add2(*e.gate, e.up, *e.down, m.I, m.oact, (int)e.pos.size(), mp[k].first, mp[k].second, mp[k].second))
        return (m.live = false), false;
    }
    if (m.sh && !m.sh_done) {
      const size_t a = map(m.P), b = map(m.P);
      uint32_t* dp = (uint32_t*)(S + a);
      uint32_t* dr = (uint32_t*)(S + b);
      for (int i = 0; i < m.P; i++) dp[i] = (uint32_t)i, dr[i] = (uint32_t)(m.P * m.K + i);
      if (m.omap > m.omap_end || !add2(*m.sg, m.su, *m.sd, m.SI, m.oact_sh, m.P, a, b, a)) return (m.live = false), false;
      m.sh_done = true;
    }
    if (g.jobs.empty()) return true;
    parallel_for(pool, ne, [&](int k) {
      const Exp& e = *ex[k];
      if (e.pos.empty()) return;
      uint32_t* dp = (uint32_t*)(S + mp[k].first);
      uint32_t* dr = (uint32_t*)(S + mp[k].second);
      for (size_t t = 0; t < e.pos.size(); t++) dp[t] = (uint32_t)e.pos[t], dr[t] = (uint32_t)e.row[t];
    });
    g.tile();
    id<MTLBuffer> jb = [g.dev newBufferWithBytes:g.jobs.data() length:g.jobs.size() * sizeof(HJob) options:MTLResourceStorageModeShared];
    id<MTLBuffer> tt = [g.dev newBufferWithBytes:g.tiles.data() length:g.tiles.size() * 4 options:MTLResourceStorageModeShared];
    if (!jb || !tt) return (m.live = false), false;
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setBuffer:g.st offset:0 atIndex:1];
    [en setBuffer:jb offset:0 atIndex:2];
    [en setBuffer:tt offset:0 atIndex:3];
    g.encode(en, 1, 1);
    [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
    g.encode(en, 2, 2);
    [en endEncoding];
    [cb commit];
    m.cbs.push_back(cb);
    m.keep.push_back(jb);
    m.keep.push_back(tt);
    ms_stage += ms_from(t0);
    return true;
  }
}

bool GpuHalf::moe_end(Pool& pool, const float* w, const float* shw, float* const* y) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    HImpl::Moe& m = g.moe;
    const auto t1 = hclk::now();
    bool ok = m.live;
    if (ok) {
      uint8_t* S = (uint8_t*)g.st.contents;
      std::memcpy(S + m.ow, w, (size_t)m.P * m.K * 4);
      if (m.sh) std::memcpy(S + m.osw, shw, (size_t)m.P * 4);
      id<MTLCommandBuffer> cb = [g.q commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setBuffer:g.st offset:0 atIndex:1];
      [en setComputePipelineState:g.comb];
      const uint32_t d[4] = {(uint32_t)m.H, (uint32_t)m.K, (uint32_t)m.P, m.sh ? 1u : 0u};
      const uint64_t o[4] = {m.oe, m.ow, m.osw, m.oy};
      [en setBytes:d length:sizeof d atIndex:5];
      [en setBytes:o length:sizeof o atIndex:6];
      [en dispatchThreads:MTLSizeMake(m.H, m.P, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [en endEncoding];
      [cb commit];
      m.cbs.push_back(cb);
    }
    for (id<MTLCommandBuffer> c : m.cbs) {  // (in order on one queue: the last one done means all done; each checked)
      [c waitUntilCompleted];
      ok = ok && c.status == MTLCommandBufferStatusCompleted;
    }
    ms_gpu += ms_from(t1);
    sets++;
    if (ok) {
      const auto t2 = hclk::now();
      const float* Y = (const float*)((const uint8_t*)g.st.contents + m.oy);
      const int P = m.P, H = m.H;
      parallel_for(pool, (P + 15) / 16, [&](int u) {
        for (int i = u * 16; i < std::min(P, u * 16 + 16); i++) std::memcpy(y[i], Y + (size_t)i * H, sizeof(float) * H);
      });
      ms_stage += ms_from(t2);
    } else if (m.live) {
      failed++;
    }
    m = HImpl::Moe();
    return ok;
  }
}

bool GpuHalf::moe(Pool& pool, const float* const* x, int P, int H, int K, int I, const std::vector<Exp>& ex, const float* w, const Weight* sh_gate,
                  const Weight* sh_up, const Weight* sh_down, int SI, const float* shw, float* const* y) {
  if (!moe_begin(pool, x, P, H, K, I, sh_gate, sh_up, sh_down, SI)) return false;
  std::vector<const Exp*> e(ex.size());
  for (size_t i = 0; i < ex.size(); i++) e[i] = &ex[i];
  moe_wave(pool, e.data(), (int)e.size());
  return moe_end(pool, w, shw, y);
}

bool GpuHalf::attn(Pool& pool, const _Float16* K, const _Float16* V, int ctx, int D, int NQ, int NKV, int n, const float* const* q,
                   const std::vector<int>* const* sel, float* const* out) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    const int G = NKV > 0 ? NQ / NKV : 0;
    if (!g.qa || D != 256 || G < 1 || G > 16 || NQ != G * NKV || n <= 0) return false;
    const auto t0 = hclk::now();
    // the cache's keys and values where they are (page-aligned regions), wrapped for this call
    const size_t kvb = ((size_t)NKV * ctx * D * 2 + g.page - 1) / g.page * g.page;
    if ((uintptr_t)K % g.page || (uintptr_t)V % g.page) return false;
    id<MTLBuffer> kb = [g.dev newBufferWithBytesNoCopy:(void*)K length:kvb options:MTLResourceStorageModeShared deallocator:nil];
    id<MTLBuffer> vb = [g.dev newBufferWithBytesNoCopy:(void*)V length:kvb options:MTLResourceStorageModeShared deallocator:nil];
    if (!kb || !vb) return false;
    size_t nsel = 0;
    for (int i = 0; i < n; i++) nsel += sel[i]->size();
    size_t off = 0;
    auto take = [&](size_t b) {
      const size_t o = off;
      off += al(b);
      return o;
    };
    const size_t oq = take((size_t)n * NQ * D * 2), os0 = take((size_t)(n + 1) * 4), os = take(nsel * 4), oo = take((size_t)n * NQ * D * 4);
    if (!g.grow(g.st, g.st_cap, off)) return false;
    uint8_t* S = (uint8_t*)g.st.contents;
    uint32_t* s0 = (uint32_t*)(S + os0);
    s0[0] = 0;
    for (int i = 0; i < n; i++) s0[i + 1] = s0[i] + (uint32_t)sel[i]->size();
    parallel_for(pool, n, [&](int i) {
      _Float16* d = (_Float16*)(S + oq) + (size_t)i * NQ * D;
      for (int k = 0; k < NQ * D; k++) d[k] = (_Float16)q[i][k];
      uint32_t* sd = (uint32_t*)(S + os) + s0[i];
      for (size_t t = 0; t < sel[i]->size(); t++) sd[t] = (uint32_t)(*sel[i])[t];
    });
    struct QA {
      uint32_t n, nkv, G, ctx;
      uint64_t q, sel0, sel, out;
      float scale;
      uint32_t pad;
    } P{(uint32_t)n, (uint32_t)NKV, (uint32_t)G, (uint32_t)ctx, oq, os0, os, oo, 1.f / std::sqrt((float)D), 0};
    ms_stage += ms_from(t0);
    const auto t1 = hclk::now();
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:g.qa];
    [en setBuffer:kb offset:0 atIndex:0];
    [en setBuffer:vb offset:0 atIndex:1];
    [en setBuffer:g.st offset:0 atIndex:2];
    [en setBytes:&P length:sizeof P atIndex:3];
    [en dispatchThreadgroups:MTLSizeMake((size_t)n * NKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [en endEncoding];
    const bool ok = g.commit_wait(cb);
    ms_gpu += ms_from(t1);
    flops += 2.0 * 2.0 * nsel * NKV * 16 * D;
    sets++;
    if (!ok) {
      failed++;
      return false;
    }
    const float* O = (const float*)(S + oo);
    parallel_for(pool, n, [&](int i) { std::memcpy(out[i], O + (size_t)i * NQ * D, sizeof(float) * NQ * D); });
    return true;
  }
}

bool GpuHalf::gdn(Pool& pool, int n, int NKH, int NVH, int DK, int DV, float* S, const float* cv, int C, const float* pj, int ldp, int zoff, int boff,
                  int aoff, float* out, int ldo, const float* A_log, const float* dt_bias, const float* gnorm, bool sigmoid_gate, float eps) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    if (!g.gd || DK != 128 || DV != 128 || n <= 0 || NVH % NKH) return false;
    const auto t0 = hclk::now();
    size_t off = 0;
    auto take = [&](size_t b) {
      const size_t o = off;
      off += al(b);
      return o;
    };
    const size_t sb = (size_t)NVH * DV * DK * 4;
    const size_t oS = take(sb), ocv = take((size_t)n * C * 4), opj = take((size_t)n * ldp * 4), oo = take((size_t)n * ldo * 4), oA = take(NVH * 4),
                 odt = take(NVH * 4), ogn = take(DV * 4);
    if (!g.grow(g.st, g.st_cap, off)) return false;
    uint8_t* B = (uint8_t*)g.st.contents;
    std::memcpy(B + oS, S, sb);
    parallel_for(pool, n, [&](int t) {
      std::memcpy(B + ocv + (size_t)t * C * 4, cv + (size_t)t * C, (size_t)C * 4);
      std::memcpy(B + opj + (size_t)t * ldp * 4, pj + (size_t)t * ldp, (size_t)ldp * 4);
    });
    std::memcpy(B + oA, A_log, NVH * 4);
    std::memcpy(B + odt, dt_bias, NVH * 4);
    std::memcpy(B + ogn, gnorm, DV * 4);
    struct GD {
      uint32_t n, NKH, NVH, C, ldp, zoff, boff, aoff, ldo, sig;
      float eps;
      uint32_t pad;
      uint64_t S, cv, pj, out, A, dt, gn;
    } P{(uint32_t)n, (uint32_t)NKH, (uint32_t)NVH, (uint32_t)C, (uint32_t)ldp, (uint32_t)zoff, (uint32_t)boff, (uint32_t)aoff, (uint32_t)ldo,
        sigmoid_gate ? 1u : 0u, eps, 0, oS, ocv, opj, oo, oA, odt, ogn};
    ms_stage += ms_from(t0);
    const auto t1 = hclk::now();
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:g.gd];
    [en setBuffer:g.st offset:0 atIndex:0];
    [en setBytes:&P length:sizeof P atIndex:1];
    [en dispatchThreadgroups:MTLSizeMake(NVH, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [en endEncoding];
    const bool ok = g.commit_wait(cb);
    ms_gpu += ms_from(t1);
    sets++;
    if (!ok) {
      failed++;
      return false;
    }
    std::memcpy(S, B + oS, sb);
    parallel_for(pool, n, [&](int t) { std::memcpy(out + (size_t)t * ldo, B + oo + (size_t)t * ldo * 4, (size_t)NVH * DV * 4); });
    return true;
  }
}

size_t GpuHalf::buffer_bytes() const {
  if (!impl) return 0;
  const HImpl& g = *(const HImpl*)impl;
  return g.st_cap + g.jb_cap + g.tt_cap + (g.df.b ? (size_t)g.df.b.length : 0);
}

void GpuHalf::trim() {
  if (!impl) return;
  HImpl& g = *(HImpl*)impl;
  g.st = g.jb = g.tt = g.ind = nil;
  g.st_cap = g.jb_cap = g.tt_cap = g.ind_cap = 0;
  g.dec.state_bufs.clear();
}

}  // namespace dm
