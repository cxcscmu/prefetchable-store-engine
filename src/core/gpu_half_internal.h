// Private shared declarations for gpu_half*.mm. Objective-C++ with ARC.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "gpu_half.h"
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace dm {

extern const char* const kGpuHalfShaderSrc;

struct HJob {  // the kernel's HJob (10 x 8 + 12 x 4 = 128 bytes)
  uint64_t co, so, bo, co2, so2, bo2, x, xm, y, ym;
  uint32_t R, K, N, fmt, tr, tbase, ld, ks, nq, ps, pad0, pad1;
};
struct HRun {
  uint32_t t0, act;
  float gcap, ucap;
};
static_assert(sizeof(HJob) == 128, "HJob layout");
constexpr uint64_t NOMAP = ~0ull;
// output rows / positions per tile [mode][variant]: hg_a..d, then hmv_w1, hmv_w2, hmv_w8
constexpr int TRv[3][7] = {
  {64, 128, 128, 64, 8, 8, 16},
  {32,  32,  32, 32, 8, 8,  8},
  {64, 128, 128, 64, 8, 8, 16},
};
constexpr int TQv[7] = {64, 32, 16, 8, 1, 2, 8};
inline int variant(int n) { return n > 32 ? 0 : n > 16 ? 1 : n > 8 ? 2 : n >= 3 ? 3 : n == 2 ? 5 : 4; }
inline int hmv_variant(int n) { return n >= 3 ? 6 : n == 2 ? 5 : 4; }
inline int dec_variant(int n) { return n <= 8 ? hmv_variant(n) : variant(n); }
inline MTLSize tg_threads(int var) { return MTLSizeMake(var == 6 ? 32 : 128, 1, 1); }  // (hmv_w8: a simdgroup is a tile)
inline int hmv_fmt_idx(uint32_t fmt) {
  switch (fmt) {
    case 4: return 0;
    case 8: return 1;
    case 2: return 2;
    case 14: return 3;
    case 12: return 4;
    case 24: return 5;
    case 22: return 6;
    case 16: return 7;
    case 32: return 8;
    case 15: return 9;
    case 28: return 10;
    case 9: return 11;
    default: return 0;
  }
}
inline size_t al(size_t n) { return (n + 255) & ~size_t(255); }
using hclk = std::chrono::steady_clock;
inline double ms_from(hclk::time_point a) { return std::chrono::duration<double, std::milli>(hclk::now() - a).count(); }

struct HImpl {
  id<MTLDevice> dev;
  id<MTLCommandQueue> q;
  id<MTLLibrary> lib = nil;
  id<MTLComputePipelineState> ps[3][4];          // hg [mode][variant 0..3]
  id<MTLComputePipelineState> ps_hmv[12][5][3];  // hmv_k [fmt_idx][mode][wb_idx 0..2] (lazy function-constant)
  id<MTLComputePipelineState> comb, qa, gd, df_norm, df_add, df_silu, df_attn, df_tap_copy;
  id<MTLComputePipelineState> hc_norm, hc_mix, hc_add, hc_add_norm, gd_conv, gd_dec, gd_dec1, route_pick;
  id<MTLComputePipelineState> qsa_prep, qsa_pool, qsa_score, qsa_select;
  id<MTLComputePipelineState> ink_norm, ink_depth, ink_gate, ink_sconv, ink_prep, ink_attn, ink_merge;  // (nil: not available)
  id<MTLComputePipelineState> ds_mix, ds_norm, ds_engram, ds_prep, ds_pool, ds_group, ds_score, ds_bmax, ds_select, ds_attn, ds_merge;  // (or nil)
  id<MTLComputePipelineState> head_arg;  // (or nil)
  struct QsaAttn {
    uint32_t HD, QB;  // head width, query heads per threadgroup (function constants)
    id<MTLComputePipelineState> ps, merge;  // (nil: not available)
  };
  std::vector<QsaAttn> qsa_attn;
  size_t page = 16384, max_len = 0;
  struct WB {
    id<MTLBuffer> b;
    const uint8_t* base;
    size_t len;
  };
  std::vector<WB> wb;
  // the set being built
  struct In {
    const float* const* rows;
    int n, K;
    size_t off;
  };
  std::vector<In> ins;
  struct Map {
    const int* p;
    int n;
    size_t off;
  };
  std::vector<Map> maps;
  std::vector<HJob> jobs;
  std::vector<int> job_wb, job_var, job_mode, job_in, job_map, job_n;
  std::vector<uint32_t> tiles;
  struct Grp {
    int wb, mode, var;
    uint32_t fmt, t0, nt;
  };
  std::vector<Grp> grps;
  id<MTLBuffer> st = nil, jb = nil, tt = nil, ind = nil;
  size_t st_cap = 0, jb_cap = 0, tt_cap = 0, ind_cap = 0;
  struct Moe {  // the MoE block in flight (moe_begin .. moe_end): offsets in st, the waves' command buffers
    bool live = false, sh = false, sh_done = false;
    int P = 0, H = 0, K = 0, I = 0, SI = 0, act = 0;
    float gcap = 0.f, ucap = 0.f;
    const Weight *sg = nullptr, *su = nullptr, *sd = nullptr;
    size_t ox = 0, oact = 0, oact_sh = 0, oe = 0, ow = 0, osw = 0, oy = 0, omap = 0, omap_end = 0;
    std::vector<id<MTLCommandBuffer>> cbs;
    std::vector<id<MTLBuffer>> keep;
  } moe;
  struct DFlash {  // the DFlash drafter's context ring [L][k, v][cap][H] (fp32), then a push's workspace, in one buffer
    id<MTLBuffer> b = nil;
    int L = 0, n_tap = 0, H = 0, cap = 0;
    size_t tap = 0, ctx = 0, nx = 0, nw = 0;  // [n][n_tap H] half; [n][H] fp32; [L][n][H] half; [L][H] fp32
    size_t row(int l, bool v, int slot) const { return (((size_t)l * 2 + v) * cap + slot) * H * 4; }
  } df;
  struct Dec {  // Persistent Single-CB decode/verify workspace & encoder
    id<MTLBuffer> st = nil, jb = nil, tt = nil, cbuf = nil;
    size_t st_cap = 0, jb_cap = 0, tt_cap = 0, cbuf_cap = 0;
    size_t st_off = 0, cbuf_off = 0;
    uint32_t nj = 0, nt = 0;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> en = nil;
    bool conc = false;  // en runs dispatches concurrently between dec_fence's barriers
    std::vector<id<MTLBuffer>> keep;
    std::unordered_map<const void*, std::pair<size_t, id<MTLBuffer>>> state_bufs;
    struct PMat { uint32_t jidx, wb, fmt, var, nt, mode; float arg; };
    std::vector<PMat> pmats;
    struct PAdd {  // a hyper-connection add held back: the norm that follows it runs in the same kernel (dec_hc_norm)
      bool on = false;
      int W = 0, HC = 0, H = 0;
      uint32_t ld_blk = 0;
      size_t hyp = 0, blk = 0, inj = 0, bias = 0;
    } padd;  // (on: pmats is empty)
    bool bad = false;  // a product could not be encoded: the command buffer's results are not to be used
    double t0 = 0;
  } dec;
  bool grow(id<MTLBuffer> __strong& b, size_t& cap, size_t need) {
    if (need <= cap && b) return true;
    b = nil;
    size_t n = std::max<size_t>(need + need / 8, 1 << 20);
    b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    cap = b ? n : 0;
    return b != nil;
  }
  int find(const void* p, size_t n) const {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < wb.size(); i++)
      if (b >= wb[i].base && b + n <= wb[i].base + wb[i].len) return (int)i;
    return -1;
  }
  // one buffer holding the codes, scales and biases. allow_dense (the dec_* products): also BF16 / F16 / F32, and MXFP8, which
  // the hg_* kernels do not read
  int find_w(const Weight& w, bool allow_dense = false) const {
    if (allow_dense && (w.kind == Weight::BF16 || w.kind == Weight::F16 || w.kind == Weight::F32) && w.cols % 8 == 0) {
      const size_t nb = (size_t)w.rows * w.cols * (w.kind == Weight::F32 ? 4 : 2);
      return find(w.w, nb);
    }
    if (w.kind == Weight::NVFP4 || w.kind == Weight::NVFP4_MSB2) {
      if (w.cols % 64) return -1;
      const size_t cb = (size_t)w.rows * (w.cols / 2), sb = (size_t)w.rows * (w.cols / 16);
      for (size_t i = 0; i < wb.size(); i++) {
        auto in = [&](const void* p, size_t nb) { return (const uint8_t*)p >= wb[i].base && (const uint8_t*)p + nb <= wb[i].base + wb[i].len; };
        if (in(w.c, cb) && in(w.s, sb)) return (int)i;
      }
      return -1;
    }
    if (w.kind == Weight::MXFP4 || w.kind == Weight::MXFP4_MSB2 || (allow_dense && w.kind == Weight::MXFP8)) {
      if (w.cols % 64) return -1;
      const size_t cb = (size_t)w.rows * (w.kind == Weight::MXFP8 ? w.cols : w.cols / 2), sb = (size_t)w.rows * (w.cols / 32);
      for (size_t i = 0; i < wb.size(); i++) {
        auto in = [&](const void* p, size_t nb) { return (const uint8_t*)p >= wb[i].base && (const uint8_t*)p + nb <= wb[i].base + wb[i].len; };
        if (in(w.c, cb) && in(w.s, sb)) return (int)i;
      }
      return -1;
    }
    if ((w.kind != Weight::AFF8 && w.kind != Weight::AFF4 && w.kind != Weight::AFF4_MSB2) || w.cols % 64) return -1;
    const size_t cb = (size_t)w.rows * (w.kind == Weight::AFF8 ? w.cols : w.cols / 2), sb = (size_t)w.rows * (w.cols / 64) * 2;
    for (size_t i = 0; i < wb.size(); i++) {
      auto in = [&](const void* p, size_t nb) { return (const uint8_t*)p >= wb[i].base && (const uint8_t*)p + nb <= wb[i].base + wb[i].len; };
      if (in(w.c, cb) && in(w.s, sb) && in(w.b, sb)) return (int)i;
    }
    return -1;
  }
  void clear() {
    ins.clear();
    maps.clear();
    jobs.clear();
    job_wb.clear();
    job_var.clear();
    job_mode.clear();
    job_in.clear();
    job_map.clear();
    job_n.clear();
    tiles.clear();
    grps.clear();
  }
  // a job (weights in buffer wbi) -> its index
  int push(const Weight& g, const Weight* u, int wbi, int R, int n, int mode, int var) {
    const uint8_t* B = wb[wbi].base;
    HJob j{};
    if (g.kind == Weight::BF16 || g.kind == Weight::F16 || g.kind == Weight::F32) {
      j.co = (uint64_t)((const uint8_t*)g.w - B);
      j.fmt = g.kind == Weight::F32 ? 32 : g.kind == Weight::F16 ? 15 : 16;
    } else {
      j.co = (uint64_t)(g.c - B);
      j.so = g.s ? (uint64_t)((const uint8_t*)g.s - B) : 0;
      j.bo = g.b ? (uint64_t)((const uint8_t*)g.b - B) : 0;
      if (u) {
        j.co2 = (uint64_t)(u->c - B);
        j.so2 = u->s ? (uint64_t)((const uint8_t*)u->s - B) : 0;
        j.bo2 = u->b ? (uint64_t)((const uint8_t*)u->b - B) : 0;
        std::memcpy(&j.pad1, &u->gmul, 4);
      }
      std::memcpy(&j.pad0, &g.gmul, 4);
      j.fmt = g.kind == Weight::AFF8 ? 8
            : g.kind == Weight::AFF4_MSB2 ? 2
            : g.kind == Weight::NVFP4 ? 14
            : g.kind == Weight::NVFP4_MSB2 ? 12
            : g.kind == Weight::MXFP4 ? 24
            : g.kind == Weight::MXFP4_MSB2 ? 22
            : 4;
    }
    j.R = (uint32_t)R;
    j.K = (uint32_t)g.cols;
    j.N = (uint32_t)n;
    j.tr = (uint32_t)((R + TRv[mode][var] - 1) / TRv[mode][var]);
    j.nq = (uint32_t)((n + TQv[var] - 1) / TQv[var]);
    j.ks = 1;
    j.xm = NOMAP;
    j.ym = NOMAP;
    jobs.push_back(j);
    job_wb.push_back(wbi);
    job_var.push_back(var);
    job_mode.push_back(mode);
    return (int)jobs.size() - 1;
  }
  // the tile table grouped by (buffer, mode, variant)
  void tile() {
    std::vector<int> order(jobs.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      if (job_wb[a] != job_wb[b]) return job_wb[a] < job_wb[b];
      if (job_mode[a] != job_mode[b]) return job_mode[a] < job_mode[b];
      if (job_var[a] != job_var[b]) return job_var[a] < job_var[b];
      if (job_var[a] >= 4 && jobs[a].fmt != jobs[b].fmt) return jobs[a].fmt < jobs[b].fmt;
      return false;
    });
    for (int i : order) {
      HJob& j = jobs[i];
      const uint32_t nt = j.tr * j.nq * j.ks;
      j.tbase = (uint32_t)tiles.size();
      const uint32_t gfmt = job_var[i] >= 4 ? j.fmt : 0u;
      if (grps.empty() || grps.back().wb != job_wb[i] || grps.back().mode != job_mode[i] || grps.back().var != job_var[i] ||
          grps.back().fmt != gfmt)
        grps.push_back({job_wb[i], job_mode[i], job_var[i], gfmt, j.tbase, 0});
      grps.back().nt += nt;
      for (uint32_t t = 0; t < nt; t++) tiles.push_back((uint32_t)i);
    }
  }
  id<MTLComputePipelineState> get_hmv(uint32_t fmt, int mode, int var) {
    const int fi = hmv_fmt_idx(fmt), wi = var - 4;
    if (ps_hmv[fi][mode][wi]) return ps_hmv[fi][mode][wi];
    static NSString* const names[3] = {@"hmv_w1", @"hmv_w2", @"hmv_w8"};
    MTLFunctionConstantValues* fv = [MTLFunctionConstantValues new];
    const uint32_t kfmt = fmt, kmode = (uint32_t)mode;
    [fv setConstantValue:&kfmt type:MTLDataTypeUInt atIndex:0];
    [fv setConstantValue:&kmode type:MTLDataTypeUInt atIndex:1];
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:names[wi] constantValues:fv error:&err];
    if (!fn) {
      fprintf(stderr, "gpu_half: %s fn(%u,%d): %s\n", names[wi].UTF8String, kfmt, mode, err ? err.localizedDescription.UTF8String : "");
      return nil;
    }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p || p.maxTotalThreadsPerThreadgroup < 128) {
      fprintf(stderr, "gpu_half: %s ps(%u,%d): %s\n", names[wi].UTF8String, kfmt, mode, err ? err.localizedDescription.UTF8String : "");
      return nil;
    }
    ps_hmv[fi][mode][wi] = p;
    return p;
  }
  QsaAttn get_qsa_attn(uint32_t HD, uint32_t QB) {
    for (auto& a : qsa_attn)
      if (a.HD == HD && a.QB == QB) return a;
    MTLFunctionConstantValues* fv = [MTLFunctionConstantValues new];
    [fv setConstantValue:&HD type:MTLDataTypeUInt atIndex:2];
    [fv setConstantValue:&QB type:MTLDataTypeUInt atIndex:3];
    auto make = [&](NSString* nm) -> id<MTLComputePipelineState> {
      NSError* err = nil;
      id<MTLFunction> fn = [lib newFunctionWithName:nm constantValues:fv error:&err];
      id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (p && p.maxTotalThreadsPerThreadgroup >= 128 && p.threadExecutionWidth == 32) return p;
      fprintf(stderr, "gpu_half: %s(%u,%u): %s\n", nm.UTF8String, HD, QB, err ? err.localizedDescription.UTF8String : "too few threads");
      return nil;
    };
    qsa_attn.push_back({HD, QB, make(@"qsa_attn_k"), make(@"qsa_merge_k")});
    return qsa_attn.back();
  }
  // encode the groups of modes [m0, m1] (a barrier between modes)
  void encode(id<MTLComputeCommandEncoder> en, int m0, int m1) {
    int last = -1;
    for (const Grp& G : grps) {
      if (G.mode < m0 || G.mode > m1) continue;
      if (last >= 0 && last != G.mode) [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
      last = G.mode;
      id<MTLComputePipelineState> pso = G.var >= 4 ? get_hmv(G.fmt, G.mode, G.var) : ps[G.mode][G.var];
      if (!pso) continue;
      [en setComputePipelineState:pso];
      [en setBuffer:wb[G.wb].b offset:0 atIndex:0];
      for (uint32_t a = 0; a < G.nt; a += 65535) {
        const HRun hr{G.t0 + a, (uint32_t)(G.mode == 1 ? moe.act : 0), moe.gcap, moe.ucap};
        const uint32_t nt = std::min<uint32_t>(65535, G.nt - a);
        [en setBytes:&hr length:sizeof(hr) atIndex:4];
        [en dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:tg_threads(G.var)];
      }
    }
  }
  bool commit_wait(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
  }
};

}  // namespace dm
