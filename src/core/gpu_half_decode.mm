// DFlash and composable single-CB Metal decode/verify methods for GpuHalf. Objective-C++ with ARC (-fobjc-arc).
#include "gpu_half_internal.h"

namespace dm {

static int w_variant(const Weight& w, int n);
// hmv_w8 for every width up to 8: hmv_w1 and hmv_w2 add four code x input products in half, which overflow from inputs of
// about 64 on (AFF8), and neither the taps (residual streams) nor the SwiGLU's products are normed; hmv_w8 sums in fp32. The
// same bits then whatever the number of positions pushed at once
static int df_variant(const Weight& w, int n) { return n <= 8 ? 6 : w_variant(w, n); }

// ---- DFlash: products of a command buffer's job list (HImpl::jobs, mode 0), encoded as ranges of it
struct DFNormP { uint32_t W, K; uint64_t x, nw, out_h, out_f; };
struct DFAddP { uint32_t n, ld; uint64_t dst, src; };
struct DFSiluP { uint32_t n, ld; uint64_t g_off, u_off, out_h; };
struct DFAttnP { uint32_t W, S, H, NH, hd, ld; float inv_hd; uint32_t start, cap, pad; uint64_t q, kw, vw, ck, cv, att_h; };

static bool df_mat(HImpl& g, const Weight& w, int R, int n, size_t x_off, size_t y_off, uint32_t ld_y) {
  if (w.kind != Weight::AFF8 && w.kind != Weight::F16 && w.kind != Weight::BF16 && w.kind != Weight::F32) return false;
  const int wbi = g.find_w(w, true), var = df_variant(w, n);
  if (wbi < 0) return false;
  HJob& j = g.jobs[g.push(w, nullptr, wbi, R, n, 0, var)];
  j.x = x_off, j.y = y_off, j.ld = ld_y;
  return var < 4 || g.get_hmv(j.fmt, 0, var) != nil;
}

static bool df_tables(HImpl& g) {  // the job and tile tables, once every product is listed
  std::vector<uint32_t>& t = g.tiles;
  t.clear();
  for (size_t i = 0; i < g.jobs.size(); i++) {
    g.jobs[i].tbase = (uint32_t)t.size();
    t.insert(t.end(), (size_t)g.jobs[i].tr * g.jobs[i].nq, (uint32_t)i);
  }
  if (!g.grow(g.jb, g.jb_cap, g.jobs.size() * sizeof(HJob)) || !g.grow(g.tt, g.tt_cap, t.size() * 4)) return false;
  std::memcpy(g.jb.contents, g.jobs.data(), g.jobs.size() * sizeof(HJob));
  std::memcpy(g.tt.contents, t.data(), t.size() * 4);
  return true;
}

// products [first, first + count), independent of each other: one dispatch per run of the same buffer and kernel
static void df_mats(HImpl& g, id<MTLComputeCommandEncoder> en, id<MTLBuffer> st, int first, int count) {
  [en setBuffer:st offset:0 atIndex:1];
  [en setBuffer:g.jb offset:0 atIndex:2];
  [en setBuffer:g.tt offset:0 atIndex:3];
  for (int i = first, k; i < first + count; i = k) {
    uint32_t nt = 0;
    for (k = i; k < first + count && g.job_wb[k] == g.job_wb[i] && g.job_var[k] == g.job_var[i] && g.jobs[k].fmt == g.jobs[i].fmt; k++)
      nt += g.jobs[k].tr * g.jobs[k].nq;
    const int var = g.job_var[i];
    [en setComputePipelineState:var >= 4 ? g.get_hmv(g.jobs[i].fmt, 0, var) : g.ps[0][var]];
    [en setBuffer:g.wb[g.job_wb[i]].b offset:0 atIndex:0];
    const HRun hr{g.jobs[i].tbase, 0, 0.f, 0.f};
    [en setBytes:&hr length:sizeof(hr) atIndex:4];
    [en dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:tg_threads(var)];
  }
}

template <class P>
static void df_params(id<MTLComputeCommandEncoder> en, id<MTLComputePipelineState> ps, id<MTLBuffer> st, const P& p) {
  [en setComputePipelineState:ps];
  [en setBuffer:st offset:0 atIndex:0];
  [en setBytes:&p length:sizeof(p) atIndex:1];
}
static const MTLSize kDfTg = {128, 1, 1};

bool GpuHalf::dflash_ctx_init(int n_layers, int n_tap, int H, int max_ctx) {
  @autoreleasepool {
    if (!impl || n_layers < 1 || n_tap < 1 || H < 1 || max_ctx < 1) return false;
    HImpl::DFlash& c = ((HImpl*)impl)->df;
    if (c.b && c.L == n_layers && c.n_tap == n_tap && c.H == H && c.cap == max_ctx) return true;
    c = HImpl::DFlash();
    c.L = n_layers, c.n_tap = n_tap, c.H = H, c.cap = max_ctx;
    constexpr size_t N = DFLASH_PUSH_MAX;
    c.tap = al(c.row(n_layers, false, 0));
    c.ctx = c.tap + al(N * n_tap * H * 2);
    c.nx = c.ctx + al(N * H * 4);
    c.nw = c.nx + al(n_layers * N * H * 2);
    c.b = [((HImpl*)impl)->dev newBufferWithLength:c.nw + al((size_t)n_layers * H * 4) options:MTLResourceStorageModeShared];
    return c.b != nil;
  }
}

float* GpuHalf::dflash_ctx_row(int layer, bool value, int slot) {
  if (!impl) return nullptr;
  const HImpl::DFlash& c = ((HImpl*)impl)->df;
  if (!c.b || layer < 0 || layer >= c.L || slot < 0 || slot >= c.cap) return nullptr;
  return (float*)((uint8_t*)c.b.contents + c.row(layer, value, slot));
}

bool GpuHalf::dflash_push_ctx(int slot, int n, const float* const* taps, const Weight& tap_proj, const DFlashLayerW* layers) {
  @autoreleasepool {
    if (!impl) return false;
    HImpl& g = *(HImpl*)impl;
    const HImpl::DFlash& c = g.df;
    if (!c.b || !g.df_norm || n < 1 || n > DFLASH_PUSH_MAX || slot < 0 || slot + n > c.cap) return false;
    const size_t H = (size_t)c.H, K = H * c.n_tap;
    if ((size_t)tap_proj.rows != H || (size_t)tap_proj.cols != K) return false;
    g.clear();
    bool ok = df_mat(g, tap_proj, c.H, n, c.tap, c.ctx, (uint32_t)H);
    for (int l = 0; l < c.L && ok; l++)
      for (int v = 0; v < 2 && ok; v++)
        ok = df_mat(g, v ? *layers[l].v : *layers[l].k, c.H, n, c.nx + (size_t)l * n * H * 2, c.row(l, v, slot), (uint32_t)H);
    if (!ok || !df_tables(g)) return false;
    uint8_t* S = (uint8_t*)c.b.contents;
    for (int i = 0; i < n; i++) {
      // residual streams can hold values past fp16's range: such a position is scaled by a power of two, which the norms
      // after tap_proj take out again (all that is read of its output)
      float mx = 0.f, sc = 1.f;
      for (size_t k = 0; k < K; k++) mx = std::max(mx, std::fabs(taps[i][k]));
      if (!std::isfinite(mx)) return false;
      while (mx * sc > 32768.f) sc *= 0.5f;
      _Float16* x = (_Float16*)(S + c.tap) + (size_t)i * K;
      for (size_t k = 0; k < K; k++) x[k] = (_Float16)(taps[i][k] * sc);
    }
    for (int l = 0; l < c.L; l++) std::memcpy(S + c.nw + (size_t)l * H * 4, layers[l].n1, H * 4);
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];  // (serial: every dispatch sees the ones before it)
    if (!en) return false;
    df_mats(g, en, c.b, 0, 1);
    for (int l = 0; l < c.L; l++) {
      const DFNormP p{(uint32_t)n, (uint32_t)H, c.ctx, c.nw + (size_t)l * H * 4, c.nx + (size_t)l * n * H * 2, 0};
      df_params(en, g.df_norm, c.b, p);
      [en dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:kDfTg];
    }
    df_mats(g, en, c.b, 1, 2 * c.L);
    [en endEncoding];
    if (!g.commit_wait(cb)) return failed++, false;
    return true;
  }
}

bool GpuHalf::dflash_forward(int n_layers, int W, int S_ctx, int H, int NH, int inter, const float* x_in, const DFlashLayerW* layers,
                             int ctx_pos, const float* norm_w, const Weight* union_proj, int U, float* nx_out, float* ulog_out) {
  @autoreleasepool {
    if (!impl || n_layers <= 0 || W <= 0 || H <= 0 || NH <= 0 || (H % NH) || S_ctx < 0) return false;
    HImpl& g = *(HImpl*)impl;
    if (!g.df_norm || !g.df_add || !g.df_silu || !g.df_attn) return false;
    const HImpl::DFlash& c = g.df;
    if (S_ctx > 0 && (!c.b || c.L != n_layers || c.H != H || S_ctx > c.cap || ctx_pos < S_ctx)) return false;
    const int hd = H / NH;
    if (hd > 256 || S_ctx + W > 80) return false;
    const bool want_u = U > 0 && union_proj && ulog_out;
    // (the hg kernels, past 8 positions, write whole tiles of up to 128 rows)
    auto ld_of = [&](int R) { return (uint32_t)(W <= 8 ? R : (R + 127) / 128 * 128); };
    const uint32_t ld_h = ld_of(H), ld_i = ld_of(inter), ld_u = ld_of(U);

    size_t off = 0;
    auto take = [&](size_t b) { const size_t o = off; off += al(b); return o; };
    const size_t ox = take((size_t)W * H * 4);
    const size_t onxh = take((size_t)W * std::max(H, inter) * 2);
    const size_t onxf = take((size_t)W * H * 4);
    const size_t oq = take((size_t)W * ld_h * 4), okw = take((size_t)W * ld_h * 4), ovw = take((size_t)W * ld_h * 4);
    const size_t oatt = take((size_t)W * H * 2);
    const size_t oo = take((size_t)W * ld_h * 4);
    const size_t og = take((size_t)W * ld_i * 4), ou = take((size_t)W * ld_i * 4), od = take((size_t)W * ld_h * 4);
    const size_t ou_log = want_u ? take((size_t)W * ld_u * 4) : 0;
    const size_t onw = take((size_t)(2 * n_layers + 1) * H * 4);  // the norms' weights: per layer n1, n2; the final one
    auto nw = [&](int i) { return onw + (size_t)i * H * 4; };

    g.clear();
    enum { J_Q = 0, J_O = 3, J_GU = 4, J_D = 6, J_N = 7 };  // a layer's products
    for (int l = 0; l < n_layers; l++) {
      const DFlashLayerW& L = layers[l];
      if (!df_mat(g, *L.q, H, W, onxh, oq, ld_h) || !df_mat(g, *L.k, H, W, onxh, okw, ld_h) || !df_mat(g, *L.v, H, W, onxh, ovw, ld_h) ||
          !df_mat(g, *L.o, H, W, oatt, oo, ld_h) || !df_mat(g, *L.g, inter, W, onxh, og, ld_i) ||
          !df_mat(g, *L.u, inter, W, onxh, ou, ld_i) || !df_mat(g, *L.d, H, W, onxh, od, ld_h))
        return false;
    }
    if (want_u && !df_mat(g, *union_proj, U, W, onxh, ou_log, ld_u)) return false;
    if (!g.grow(g.st, g.st_cap, off) || !df_tables(g)) return false;
    uint8_t* S = (uint8_t*)g.st.contents;
    std::memcpy(S + ox, x_in, (size_t)W * H * 4);
    for (int l = 0; l < n_layers; l++) {
      std::memcpy(S + nw(2 * l), layers[l].n1, (size_t)H * 4);
      std::memcpy(S + nw(2 * l + 1), layers[l].n2, (size_t)H * 4);
    }
    std::memcpy(S + nw(2 * n_layers), norm_w, (size_t)H * 4);

    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    if (!en) return false;
    auto norm = [&](size_t w_off, size_t out_f) {
      df_params(en, g.df_norm, g.st, DFNormP{(uint32_t)W, (uint32_t)H, ox, w_off, onxh, out_f});
      [en dispatchThreadgroups:MTLSizeMake(W, 1, 1) threadsPerThreadgroup:kDfTg];
    };
    auto add = [&](size_t src) {
      df_params(en, g.df_add, g.st, DFAddP{(uint32_t)H, ld_h, ox, src});
      [en dispatchThreads:MTLSizeMake(H, W, 1) threadsPerThreadgroup:kDfTg];
    };
    const uint32_t cap = S_ctx ? (uint32_t)c.cap : 1, start = S_ctx ? (uint32_t)((ctx_pos - S_ctx) % c.cap) : 0;
    for (int l = 0; l < n_layers; l++) {
      const int j0 = l * J_N;
      norm(nw(2 * l), 0);
      df_mats(g, en, g.st, j0 + J_Q, 3);
      df_params(en, g.df_attn, g.st, DFAttnP{(uint32_t)W, (uint32_t)S_ctx, (uint32_t)H, (uint32_t)NH, (uint32_t)hd, ld_h,
                1.0f / std::sqrt((float)hd), start, cap, 0, oq, okw, ovw, S_ctx ? c.row(l, false, 0) : 0, S_ctx ? c.row(l, true, 0) : 0, oatt});
      [en setBuffer:S_ctx ? c.b : g.st offset:0 atIndex:2];
      [en dispatchThreadgroups:MTLSizeMake(W, NH, 1) threadsPerThreadgroup:kDfTg];
      df_mats(g, en, g.st, j0 + J_O, 1);
      add(oo);
      norm(nw(2 * l + 1), 0);
      df_mats(g, en, g.st, j0 + J_GU, 2);
      df_params(en, g.df_silu, g.st, DFSiluP{(uint32_t)inter, ld_i, og, ou, onxh});
      [en dispatchThreads:MTLSizeMake(inter, W, 1) threadsPerThreadgroup:kDfTg];
      df_mats(g, en, g.st, j0 + J_D, 1);
      add(od);
    }
    norm(nw(2 * n_layers), onxf);
    if (want_u) df_mats(g, en, g.st, n_layers * J_N, 1);
    [en endEncoding];
    if (!g.commit_wait(cb)) return failed++, false;
    std::memcpy(nx_out, S + onxf, (size_t)W * H * 4);
    if (want_u)
      for (int w = 0; w < W; w++) std::memcpy(ulog_out + (size_t)w * U, S + ou_log + (size_t)w * ld_u * 4, (size_t)U * 4);
    return true;
  }
}

// the first of the kernels that is not there (its device takes too few threads a group: GpuHalf::init)
struct NamedPso {
  const char* name;
  id<MTLComputePipelineState> p;
};
static std::string missing_kernel(std::initializer_list<NamedPso> ks) {
  for (auto& k : ks)
    if (!k.p) return std::string("no kernel ") + k.name;
  return "";
}

std::string GpuHalf::dec_why() const {
  if (!impl) return init_error.empty() ? "GpuHalf not initialised" : init_error;
  return missing_kernel({{"route_pick_k", ((const HImpl*)impl)->route_pick}});
}

std::string GpuHalf::dec_qwen_why() const {
  if (std::string w = dec_why(); !w.empty()) return w;
  const HImpl& g = *(const HImpl*)impl;
  return missing_kernel({{"hc_norm_k", g.hc_norm}, {"hc_mix_k", g.hc_mix}, {"hc_add_k", g.hc_add}, {"hc_add_norm_k", g.hc_add_norm},
                         {"gdn_conv_dec", g.gd_conv}, {"gdn_dec", g.gd_dec}, {"gdn_dec1", g.gd_dec1}});
}

bool GpuHalf::dec_supports(const Weight& w, bool allow_dense) const {
  return impl && ((const HImpl*)impl)->find_w(w, allow_dense) >= 0;
}

void GpuHalf::dec_const_reset() {
  if (!impl) return;
  ((HImpl*)impl)->dec.cbuf_off = 0;
}

size_t GpuHalf::dec_const(const void* data, size_t bytes) {
  if (!impl || !data || !bytes) return 0;
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  const size_t o = d.cbuf_off, need = o + al(bytes);
  if (need > d.cbuf_cap) {
    const size_t ncap = std::max<size_t>(need + need / 2, 1 << 20);
    id<MTLBuffer> nb = [g.dev newBufferWithLength:ncap options:MTLResourceStorageModeShared];
    if (!nb) return 0;
    if (d.cbuf && o) std::memcpy(nb.contents, d.cbuf.contents, o);
    d.cbuf = nb;
    d.cbuf_cap = ncap;
  }
  std::memcpy((uint8_t*)d.cbuf.contents + o, data, bytes);
  d.cbuf_off = need;
  return o;
}

bool GpuHalf::dec_begin_pass(size_t workspace_bytes, size_t min_jobs, size_t min_tiles) {
  if (!dec_ready()) return false;
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!g.grow(d.st, d.st_cap, std::max<size_t>(workspace_bytes, 4 << 20)) ||
      !g.grow(d.jb, d.jb_cap, std::max<size_t>(min_jobs, 16384) * sizeof(HJob)) ||
      !g.grow(d.tt, d.tt_cap, std::max<size_t>(min_tiles, 1048576) * sizeof(uint32_t)))
    return false;
  d.st_off = 64;
  *(uint32_t*)d.st.contents = 0;
  d.nj = 0;
  d.nt = 0;
  d.cb = nil;
  d.en = nil;
  d.keep.clear();
  d.pmats.clear();
  d.padd.on = d.bad = false;
  return true;
}

void GpuHalf::dec_state_reset() {
  if (impl) ((HImpl*)impl)->dec.state_bufs.clear();
}

size_t GpuHalf::dec_alloc(size_t bytes) {
  HImpl& g = *(HImpl*)impl;
  const size_t o = g.dec.st_off;
  g.dec.st_off += al(bytes);
  return o;
}

void* GpuHalf::dec_ptr(size_t off) {
  HImpl& g = *(HImpl*)impl;
  return (uint8_t*)g.dec.st.contents + off;
}

bool GpuHalf::dec_cb_open(bool concurrent) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    HImpl::Dec& d = g.dec;
    if (d.en) return true;
    if (d.st) *(uint32_t*)d.st.contents = 0;
    d.nj = 0;
    d.nt = 0;
    d.keep.clear();
    d.pmats.clear();
    d.padd.on = d.bad = false;
    d.cb = [g.q commandBuffer];
    d.conc = concurrent;
    d.en = [d.cb computeCommandEncoderWithDispatchType:concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
    if (!d.cb || !d.en) return false;
    [d.en setBuffer:d.st offset:0 atIndex:1];
    [d.en setBuffer:d.jb offset:0 atIndex:2];
    [d.en setBuffer:d.tt offset:0 atIndex:3];
    return true;
  }
}

// before a dispatch that reads what earlier ones wrote (a serial encoder orders them itself)
static void dec_fence(HImpl::Dec& d) {
  if (d.conc) [d.en memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void dec_emit_add(HImpl& g) {  // the add held back by dec_hc_add, on its own
  HImpl::Dec& d = g.dec;
  if (!d.padd.on || !d.en) return;
  const HImpl::Dec::PAdd& a = d.padd;
  struct P { uint32_t W, HC, H, ld_blk; uint64_t hyp, blk_f, inj_f, bias_f; } p{
    (uint32_t)a.W, (uint32_t)a.HC, (uint32_t)a.H, a.ld_blk, a.hyp, a.blk, a.inj, a.bias};
  [d.en setComputePipelineState:g.hc_add];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBytes:&p length:sizeof(p) atIndex:1];
  dec_fence(d);
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)((a.H + 127) / 128), (NSUInteger)a.W, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
  d.padd.on = false;
}

static void dec_flush_mats(HImpl& g) {  // everything held back, in order
  HImpl::Dec& d = g.dec;
  dec_emit_add(g);
  if (d.pmats.empty() || !d.en) return;
  dec_fence(d);  // (the products held back do not read each other's outputs)
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  size_t i = 0;
  while (i < d.pmats.size()) {
    const HImpl::Dec::PMat& r0 = d.pmats[i];
    uint32_t nt = r0.nt;
    size_t j = i + 1;
    while (j < d.pmats.size() && d.pmats[j].wb == r0.wb && d.pmats[j].fmt == r0.fmt && d.pmats[j].var == r0.var &&
           d.pmats[j].mode == r0.mode && d.pmats[j].arg == r0.arg) {
      nt += d.pmats[j].nt;
      j++;
    }
    id<MTLComputePipelineState> pso = (r0.var >= 4) ? g.get_hmv(r0.fmt, (int)r0.mode, (int)r0.var) : g.ps[0][r0.var];
    if (pso) {
      const HJob& jb0 = ((const HJob*)d.jb.contents)[r0.jidx];
      [d.en setComputePipelineState:pso];
      [d.en setBuffer:g.wb[r0.wb].b offset:0 atIndex:0];
      const HRun hr{jb0.tbase, 0x80000000u, r0.arg, 0.f};
      [d.en setBytes:&hr length:sizeof(hr) atIndex:4];
      [d.en dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:tg_threads((int)r0.var)];
    }
    i = j;
  }
  d.pmats.clear();
}

void GpuHalf::dec_barrier() {
  HImpl& g = *(HImpl*)impl;
  if (!g.dec.pmats.empty()) dec_flush_mats(g);  // (an add waits for its norm)
}

// the kernel for w against n positions: the hmv family for up to 8, and for what the hg_* kernels do not read
static int w_variant(const Weight& w, int n) {
  const bool hmv_only = w.kind == Weight::BF16 || w.kind == Weight::F16 || w.kind == Weight::F32 || w.kind == Weight::MXFP8 || w.cols % 64 != 0;
  return hmv_only ? hmv_variant(n) : dec_variant(n);
}

bool GpuHalf::dec_mat(const Weight& w, int R, int n, size_t x_off, size_t y_off, uint32_t ld_y, bool allow_dense,
                      DecPost post, float arg) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!d.en || R <= 0 || n <= 0 || (post != POST_NONE && n > 8)) return false;
  dec_emit_add(g);
  const int wbi = g.find_w(w, allow_dense);
  if (wbi < 0) return !(d.bad = true);
  const int var = w_variant(w, n);
  const int mode = post == POST_NONE ? 0 : post == POST_HC_MIX ? 4 : 3;
  HJob j{};
  j.ps = post == POST_HC_INJ ? 1u : post == POST_HALF ? 2u : 0u;
  const uint8_t* B = g.wb[wbi].base;
  if (w.kind == Weight::BF16 || w.kind == Weight::F16 || w.kind == Weight::F32) {
    j.co = (uint64_t)((const uint8_t*)w.w - B);
    j.fmt = weight_fmt_id(w.kind);
  } else {
    j.co = (uint64_t)(w.c - B);
    j.so = w.s ? (uint64_t)((const uint8_t*)w.s - B) : 0;
    j.bo = w.b ? (uint64_t)((const uint8_t*)w.b - B) : 0;
    std::memcpy(&j.pad0, &w.gmul, 4);
    j.fmt = weight_fmt_id(w.kind);
  }
  j.R = (uint32_t)R; j.K = (uint32_t)w.cols; j.N = (uint32_t)n;
  j.tr = (uint32_t)((R + TRv[0][var] - 1) / TRv[0][var]);
  j.nq = (uint32_t)((n + TQv[var] - 1) / TQv[var]);
  j.ks = 1; j.x = x_off; j.xm = NOMAP; j.y = y_off; j.ym = NOMAP; j.ld = ld_y;
  const uint32_t nt = j.tr * j.nq;
  id<MTLComputePipelineState> pso = (var >= 4) ? g.get_hmv(j.fmt, mode, var) : g.ps[0][var];
  if (!pso || d.nj >= d.jb_cap / sizeof(HJob) || d.nt + nt > d.tt_cap / sizeof(uint32_t)) return !(d.bad = true);
  j.tbase = d.nt;
  ((HJob*)d.jb.contents)[d.nj++] = j;
  uint32_t* tt = (uint32_t*)d.tt.contents + d.nt;
  for (uint32_t t = 0; t < nt; t++) tt[t] = d.nj - 1;
  d.nt += nt;
  d.pmats.push_back({d.nj - 1, (uint32_t)wbi, j.fmt, (uint32_t)var, nt, (uint32_t)mode, arg});
  flops += 2.0 * R * w.cols * n;
  return true;
}

void GpuHalf::dec_hc_norm(int W, int HC, int H, float eps, size_t hyp_off, size_t nw_coff, size_t nrm_f_off, size_t nrm_h_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (d.padd.on && d.padd.W == W && d.padd.HC == HC && d.padd.H == H && d.padd.hyp == hyp_off) {  // the add before it, in one
    const HImpl::Dec::PAdd& a = d.padd;
    struct P { uint32_t W, HC, H, ld_blk; float eps; uint32_t pad; uint64_t hyp, blk_f, inj_f, bias_f, nw_c, nrm_f, nrm_h; } p{
      (uint32_t)W, (uint32_t)HC, (uint32_t)H, a.ld_blk, eps, 0, hyp_off, a.blk, a.inj, a.bias, nw_coff, nrm_f_off, nrm_h_off};
    [d.en setComputePipelineState:g.hc_add_norm];
    [d.en setBuffer:d.st offset:0 atIndex:0];
    [d.en setBuffer:d.cbuf offset:0 atIndex:1];
    [d.en setBytes:&p length:sizeof(p) atIndex:2];
    dec_fence(d);
    [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)(W * HC), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [d.en setBuffer:d.st offset:0 atIndex:1];
    [d.en setBuffer:d.jb offset:0 atIndex:2];
    d.padd.on = false;
    return;
  }
  dec_flush_mats(g);
  struct P { uint32_t W, HC, H; float eps; uint64_t hyp, nw_c, nrm_f, nrm_h; } p{(uint32_t)W, (uint32_t)HC, (uint32_t)H, eps, hyp_off, nw_coff, nrm_f_off, nrm_h_off};
  [d.en setComputePipelineState:g.hc_norm];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.cbuf offset:0 atIndex:1];
  [d.en setBytes:&p length:sizeof(p) atIndex:2];
  dec_fence(d);
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)(W * HC), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
}

void GpuHalf::dec_hc_mix(int W, int HC, int H, size_t nrm_f_off, size_t up_f_off, uint32_t ld_up, size_t mix_h_off, size_t mix_f_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  struct P { uint32_t W, HC, H, ld_up; uint64_t nrm_f, up_f, mix_h, mix_f; } p{
    (uint32_t)W, (uint32_t)HC, (uint32_t)H, ld_up, nrm_f_off, up_f_off, mix_h_off, mix_f_off};
  [d.en setComputePipelineState:g.hc_mix];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBytes:&p length:sizeof(p) atIndex:1];
  dec_fence(d);
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 127) / 128), (NSUInteger)W, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
}

void GpuHalf::dec_hc_up_mix(const Weight& up, int W, int HC, int H, size_t lo_h_off, size_t nrm_f_off, size_t up_f_off, size_t mix_h_off,
                            size_t mix_f_off) {
  HImpl::Dec& d = ((HImpl*)impl)->dec;
  if (HC == 4 && H % 4 == 0 && W <= 8) {
    if (!dec_mat(up, HC * H, W, lo_h_off, mix_h_off, (uint32_t)H, true, POST_HC_MIX)) return;  // (the pass is marked bad)
    HJob& j = ((HJob*)d.jb.contents)[d.nj - 1];
    j.co2 = nrm_f_off, j.ym = mix_f_off, j.ps = (uint32_t)H;
    return;
  }
  dec_mat(up, HC * H, W, lo_h_off, up_f_off, (uint32_t)(HC * H));
  dec_barrier();
  dec_hc_mix(W, HC, H, nrm_f_off, up_f_off, (uint32_t)(HC * H), mix_h_off, mix_f_off);
}

void GpuHalf::dec_hc_add(int W, int HC, int H, size_t hyp_off, size_t blk_f_off, uint32_t ld_blk, size_t inj_off, size_t bias_off) {
  HImpl& g = *(HImpl*)impl;
  dec_flush_mats(g);
  g.dec.padd = {true, W, HC, H, ld_blk, hyp_off, blk_f_off, inj_off, bias_off};
}

void GpuHalf::dec_copy_tap(int n, int H, int src_stride, int n_tap, int ti, size_t src_f, size_t dst_f) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!g.df_tap_copy || n <= 0 || H <= 0) return;
  dec_flush_mats(g);
  struct P { uint32_t n, H, src_stride, n_tap, ti; uint64_t src_f, dst_f; } p{
    (uint32_t)n, (uint32_t)H, (uint32_t)src_stride, (uint32_t)n_tap, (uint32_t)ti, src_f, dst_f};
  [d.en setComputePipelineState:g.df_tap_copy];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBytes:&p length:sizeof(p) atIndex:1];
  dec_fence(d);
  [d.en dispatchThreads:MTLSizeMake((NSUInteger)H, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
}

static id<MTLBuffer> wrap_state(HImpl& g, void* p, size_t bytes) {
  const size_t len = (bytes + g.page - 1) / g.page * g.page;
  auto it = g.dec.state_bufs.find(p);
  if (it != g.dec.state_bufs.end() && it->second.first >= len) return it->second.second;
  id<MTLBuffer> b = [g.dev newBufferWithBytesNoCopy:p length:len options:MTLResourceStorageModeShared deallocator:nil];
  if (b) g.dec.state_bufs[p] = {len, b};
  return b;
}

bool GpuHalf::dec_gdn_conv(int W, int C, int CK, void* conv_in, void* conv_out, size_t conv_bytes, size_t qkv_off, uint32_t ld_qkv,
                           size_t wc_coff, size_t cv_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  id<MTLBuffer> bi = wrap_state(g, conv_in, conv_bytes);
  id<MTLBuffer> bo = (conv_out == conv_in) ? bi : wrap_state(g, conv_out, conv_bytes);
  if (!bi || !bo) return false;
  struct P { uint32_t W, C, CK, ld_qkv; uint64_t qkv_f, wc_c, cv_f; } p{(uint32_t)W, (uint32_t)C, (uint32_t)CK, ld_qkv, qkv_off, wc_coff, cv_off};
  [d.en setComputePipelineState:g.gd_conv];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:bi offset:0 atIndex:1];
  [d.en setBuffer:bo offset:0 atIndex:2];
  [d.en setBuffer:d.cbuf offset:0 atIndex:3];
  [d.en setBytes:&p length:sizeof(p) atIndex:4];
  dec_fence(d);
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 127) / 128), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  return true;
}

bool GpuHalf::dec_gdn(int W, int NKH, int NVH, int C, uint32_t ldp, uint32_t zoff, uint32_t boff, uint32_t aoff, uint32_t ldo, bool sig,
                      float eps, void* S_in, void* S_out, size_t S_bytes, size_t cv_off, size_t pj_off, size_t out_h_off, size_t A_coff,
                      size_t dt_coff, size_t gn_coff) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  id<MTLBuffer> bi = wrap_state(g, S_in, S_bytes);
  id<MTLBuffer> bo = (S_out == S_in) ? bi : wrap_state(g, S_out, S_bytes);
  if (!bi || !bo) return false;
  struct P { uint32_t n, NKH, NVH, C, ldp, zoff, boff, aoff, ldo, sig; float eps; uint32_t pad; uint64_t cv, pj, out, A, dt, gn; } p{
    (uint32_t)W, (uint32_t)NKH, (uint32_t)NVH, (uint32_t)C, ldp, zoff, boff, aoff, ldo, (uint32_t)(sig ? 1 : 0), eps, 0,
    cv_off, pj_off, out_h_off, A_coff, dt_coff, gn_coff};
  [d.en setComputePipelineState:(W == 1 ? g.gd_dec1 : g.gd_dec)];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:bi offset:0 atIndex:1];
  [d.en setBuffer:bo offset:0 atIndex:2];
  [d.en setBuffer:d.cbuf offset:0 atIndex:3];
  [d.en setBytes:&p length:sizeof(p) atIndex:4];
  dec_fence(d);
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)NVH, 1, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger)(W == 1 ? 128 : 512), 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  return true;
}

static uint32_t qsa_qb(int G) { return G <= 8 ? 8 : 16; }

bool GpuHalf::dec_qsa_ok(const DecQsaCfg& c) const {
  if (!dec_ready()) return false;
  HImpl& g = *(HImpl*)impl;
  if (!g.qsa_prep || !g.qsa_pool || !g.qsa_score || !g.qsa_select) return false;
  if (g.qsa_prep.maxTotalThreadsPerThreadgroup < 128 || g.qsa_pool.maxTotalThreadsPerThreadgroup < 128 ||
      g.qsa_score.maxTotalThreadsPerThreadgroup < 128 || g.qsa_select.maxTotalThreadsPerThreadgroup < 128)
    return false;
  if (c.NKV < 1 || c.NKV > 4 || c.NQ < c.NKV || c.NQ % c.NKV || c.HD < 32 || c.HD % 32 || c.HD > 256 || c.IXH < 1 || c.IXD < 4 ||
      c.IXD % 4 || c.IXD > 1024 || c.ROT < 0 || c.ROT % 2 || c.ROT > c.HD || c.ROT > c.IXD || c.ratio < 1 || c.budget < c.ratio)
    return false;
  const HImpl::QsaAttn a = g.get_qsa_attn((uint32_t)c.HD, qsa_qb(c.NQ / c.NKV));
  return a.ps && a.merge;
}

bool GpuHalf::dec_qsa(const DecQsaCfg& c) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!d.en || c.n < 1 || c.pos < 0 || c.pos + c.n > c.ctx || !dec_qsa_ok(c)) return false;
  // the caches' memory up to the positions in use (rounded up, so that the buffers are not made again every pass): a
  // buffer over a whole region would make every page of the context resident
  const int hi = std::min(c.ctx, (c.pos + c.n + 1023) / 1024 * 1024);
  struct Bind {
    id<MTLBuffer> b;
    size_t off;
  };
  auto bind = [&](const void* p, size_t bytes) -> Bind {
    const uintptr_t a = (uintptr_t)p, a0 = a / g.page * g.page;
    return {wrap_state(g, (void*)a0, (size_t)(a - a0) + bytes), (size_t)(a - a0)};
  };
  Bind K[4], V[4];
  for (int j = 0; j < 4; j++) {
    const size_t at = (size_t)(j < c.NKV ? j : 0) * c.ctx * c.HD;
    K[j] = bind(c.K + at, (size_t)hi * c.HD * 2);
    V[j] = bind(c.V + at, (size_t)hi * c.HD * 2);
    if (!K[j].b || !V[j].b) return false;
  }
  const Bind ixk = bind(c.ixk, (size_t)hi * c.IXD * 2), ixp = bind(c.ixp, (size_t)(hi / c.ratio + 1) * c.IXD * 4);
  if (!ixk.b || !ixp.b) return false;
  size_t off = c.scratch_off;
  auto take = [&](size_t n) { const size_t o = off; off += al(n); return o; };
  const int complete = c.complete();
  struct P {
    uint32_t n, NQ, NKV, HD, rot2, IXH, IXD, ldp;
    uint32_t budget, ratio, pos, b0, sc_ld, sel_ld;
    float eps, scale, ixs;
    uint32_t part_ld;
    uint64_t pj, rope, brope, q_h, ixq, sc, sel, out, part, qn, kn, ixqn, ixkn;
  } p{};
  p.n = (uint32_t)c.n, p.NQ = (uint32_t)c.NQ, p.NKV = (uint32_t)c.NKV, p.HD = (uint32_t)c.HD, p.rot2 = (uint32_t)(c.ROT / 2);
  p.IXH = (uint32_t)c.IXH, p.IXD = (uint32_t)c.IXD, p.ldp = c.ldp, p.budget = (uint32_t)c.budget, p.ratio = (uint32_t)c.ratio;
  p.pos = (uint32_t)c.pos, p.b0 = (uint32_t)(c.pos / c.ratio), p.sc_ld = (uint32_t)complete, p.sel_ld = (uint32_t)(c.budget + c.ratio);
  p.eps = c.eps, p.scale = 1.f / std::sqrt((float)c.HD), p.ixs = 1.f / std::sqrt((float)c.IXD);
  p.pj = c.pj_off, p.rope = c.rope_off, p.brope = c.brope_off, p.out = c.out_h_off;
  p.qn = c.qn_coff, p.kn = c.kn_coff, p.ixqn = c.ixqn_coff, p.ixkn = c.ixkn_coff;
  p.q_h = take((size_t)c.n * c.NQ * c.HD * 2);
  p.ixq = take((size_t)c.n * c.IXH * c.IXD * 4);
  p.sc = take((size_t)c.n * p.sc_ld * 4);
  p.sel = take((size_t)c.n * p.sel_ld * 4);
  p.part_ld = (uint32_t)c.parts();
  if (c.parts() > 1) p.part = take(c.part_bytes());
  if (off > c.scratch_end) return false;
  dec_flush_mats(g);
  auto caches = [&]() {
    for (int j = 0; j < 4; j++) {
      [d.en setBuffer:K[j].b offset:K[j].off atIndex:(NSUInteger)(4 + j)];
      [d.en setBuffer:V[j].b offset:V[j].off atIndex:(NSUInteger)(8 + j)];
    }
  };
  const MTLSize t128 = MTLSizeMake(128, 1, 1);
  const NSUInteger n = (NSUInteger)c.n;
  [d.en setComputePipelineState:g.qsa_prep];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.cbuf offset:0 atIndex:1];
  [d.en setBytes:&p length:sizeof(p) atIndex:2];
  [d.en setBuffer:ixk.b offset:ixk.off atIndex:3];
  caches();
  dec_fence(d);
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)(c.NQ + c.NKV + c.IXH + 1), n, 1) threadsPerThreadgroup:t128];
  if (c.blocks() > 0) {
    [d.en setComputePipelineState:g.qsa_pool];
    [d.en setBuffer:ixp.b offset:ixp.off atIndex:4];
    dec_fence(d);
    [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)c.blocks(), 1, 1) threadsPerThreadgroup:t128];
  }
  [d.en setBytes:&p length:sizeof(p) atIndex:1];
  if (c.pos + c.n > c.budget) {  // a position past the budget: its blocks scored and selected
    [d.en setComputePipelineState:g.qsa_score];
    [d.en setBuffer:ixp.b offset:ixp.off atIndex:2];
    dec_fence(d);
    [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)((complete + 31) / 32), n, 1) threadsPerThreadgroup:t128];
    [d.en setComputePipelineState:g.qsa_select];
    dec_fence(d);
    [d.en dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:t128];
  }
  const int G = c.NQ / c.NKV, QB = (int)qsa_qb(G);
  const HImpl::QsaAttn at = g.get_qsa_attn((uint32_t)c.HD, (uint32_t)QB);
  const NSUInteger hb = (NSUInteger)(c.NKV * ((G + QB - 1) / QB));
  [d.en setComputePipelineState:at.ps];
  caches();
  dec_fence(d);
  [d.en dispatchThreadgroups:MTLSizeMake(hb, n, (NSUInteger)c.parts()) threadsPerThreadgroup:t128];
  if (c.parts() > 1) {
    [d.en setComputePipelineState:at.merge];
    dec_fence(d);
    [d.en dispatchThreadgroups:MTLSizeMake(hb, n, 1) threadsPerThreadgroup:t128];
  }
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  return true;
}

// ---- Inkling's block
static void ink_rebind(HImpl::Dec& d) {  // the products' buffers back where they expect them
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
}

std::string GpuHalf::dec_ink_why() const {
  if (std::string w = dec_why(); !w.empty()) return w;
  const HImpl& g = *(const HImpl*)impl;
  return missing_kernel({{"ink_norm_k", g.ink_norm}, {"ink_depth_k", g.ink_depth}, {"ink_gate_k", g.ink_gate}, {"ink_sconv_k", g.ink_sconv},
                         {"ink_prep_k", g.ink_prep}, {"ink_attn_k", g.ink_attn}, {"ink_merge_k", g.ink_merge}, {"df_tap_copy_k", g.df_tap_copy}});
}

void GpuHalf::dec_ink_norm(const DecNormCfg& c) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  struct P { uint32_t n, m, H, ldxi, ldxj, ldyi, ldyj, ldw; float eps; uint32_t pad; uint64_t x, w, yf, yh; } p{
    (uint32_t)c.n, (uint32_t)c.m, (uint32_t)c.H, c.ldx_i, c.ldx_j, c.ldy_i, c.ldy_j, c.ldw, c.eps, 0, c.x_off, c.w_coff, c.y_f_off, c.y_h_off};
  [d.en setComputePipelineState:g.ink_norm];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.cbuf offset:0 atIndex:1];
  [d.en setBytes:&p length:sizeof(p) atIndex:2];
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)c.m, (NSUInteger)c.n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  ink_rebind(d);
}

bool GpuHalf::dec_ink_depth_attn(int n, int Q, int H, int ns, size_t src_off, uint32_t ld_src, size_t q_coff, size_t y_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (ns < 1 || ns > 16) return !(d.bad = true);
  dec_flush_mats(g);
  struct P { uint32_t n, Q, H, ns, ld, pad; uint64_t src, q, y; } p{(uint32_t)n, (uint32_t)Q, (uint32_t)H, (uint32_t)ns, ld_src, 0, src_off, q_coff, y_off};
  [d.en setComputePipelineState:g.ink_depth];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.cbuf offset:0 atIndex:1];
  [d.en setBytes:&p length:sizeof(p) atIndex:2];
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)Q, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  ink_rebind(d);
  return true;
}

void GpuHalf::dec_ink_gate(int n, int m, int H, size_t hs_off, uint32_t ldh_i, uint32_t ldh_j, size_t msg_off, uint32_t ldm_i, uint32_t ldm_j,
                           size_t f_off, size_t g_off, size_t y_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  struct P { uint32_t n, m, H, ldhi, ldhj, ldmi, ldmj, pad; uint64_t hs, mg, f, g, y; } p{
    (uint32_t)n, (uint32_t)m, (uint32_t)H, ldh_i, ldh_j, ldm_i, ldm_j, 0, hs_off, msg_off, f_off, g_off, y_off};
  [d.en setComputePipelineState:g.ink_gate];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBytes:&p length:sizeof(p) atIndex:1];
  [d.en dispatchThreads:MTLSizeMake((NSUInteger)H, (NSUInteger)m, (NSUInteger)n) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  ink_rebind(d);
}

void GpuHalf::dec_ink_sconv(int n, int C, int SC, size_t x_off, size_t w_coff, size_t st_in, size_t st_out, size_t add_off, size_t y_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  struct P { uint32_t n, C, SC, pad; uint64_t x, w, si, so, add, y; } p{(uint32_t)n, (uint32_t)C, (uint32_t)SC, 0, x_off, w_coff, st_in, st_out, add_off, y_off};
  [d.en setComputePipelineState:g.ink_sconv];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.cbuf offset:0 atIndex:1];
  [d.en setBytes:&p length:sizeof(p) atIndex:2];
  [d.en dispatchThreads:MTLSizeMake((NSUInteger)C, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  ink_rebind(d);
}

std::string GpuHalf::dec_ink_attn_why(const DecInkAttnCfg& c) const {
  if (std::string w = dec_ink_why(); !w.empty()) return w;
  auto s = [](int v) { return std::to_string(v); };
  if (c.n < 1 || c.n > 8 || c.pos < 0) return "n " + s(c.n) + " at " + s(c.pos) + " (1..8 positions)";
  if (c.NKV < 1 || c.NKV > 8 || c.NH % c.NKV || c.NH / c.NKV < 1 || c.NH / c.NKV > 4)
    return "heads " + s(c.NH) + " / kv " + s(c.NKV) + " (kv 1..8, 1..4 heads each)";
  if (c.HD < 4 || c.HD % 4 || c.HD > 256) return "head size " + s(c.HD) + " (4..256, a multiple of 4)";
  if (c.DREL < 1 || c.REXT < 1 || c.SC < 2) return "drel " + s(c.DREL) + ", rext " + s(c.REXT) + ", sc " + s(c.SC);
  // a sliding layer's ring keeps the window of the pass's first position while its last one is written; a global one all positions
  if (c.cap < (c.win > 0 ? std::min(c.pos + c.n, c.win + c.n - 1) : c.pos + c.n))
    return "kv capacity " + s(c.cap) + " at position " + s(c.pos) + " + " + s(c.n) + (c.win > 0 ? ", window " + s(c.win) : ", global");
  return "";
}

bool GpuHalf::dec_ink_attn(const DecInkAttnCfg& c) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!d.en || !dec_ink_attn_ok(c) || c.scratch_end - c.scratch_off < c.scratch_bytes()) return false;
  // the caches: a small region whole; of a long context only the positions in use, per key head (as dec_qsa)
  const size_t row = (size_t)c.HD * 2, reg = (size_t)c.NKV * c.cap * row;
  const int hi = std::min(c.cap, (c.pos + c.n + 1023) / 1024 * 1024);
  const bool whole = hi == c.cap;
  struct Bind {
    id<MTLBuffer> b;
    size_t off;
  } K[8], V[8];
  for (int j = 0; j < 8; j++) {
    const size_t at = (size_t)(j < c.NKV ? j : 0) * c.cap * row;
    auto bind = [&](_Float16* base) -> Bind {
      const uintptr_t a = (uintptr_t)base + (whole ? 0 : at), a0 = a / g.page * g.page;
      return {wrap_state(g, (void*)a0, (size_t)(a - a0) + (whole ? reg : (size_t)hi * row)), (size_t)(a - a0) + (whole ? at : 0)};
    };
    K[j] = bind(c.K), V[j] = bind(c.V);
    if (!K[j].b || !V[j].b) return false;
  }
  size_t off = c.scratch_off;
  auto take = [&](size_t n) { const size_t o = off; off += al(n); return o; };
  const bool dyn = c.dk_off != DEC_NONE;
  struct P {
    uint32_t n, NH, NKV, HD, DREL, REXT, SC, win, cap, pos, part_ld, dyn;
    float eps, qkclip, relclip, scale;
    float tau[8];
    uint64_t q, k, v, r, g, sink, dk, dv, kw, vw, qclip, rclip, rel, ksi, vsi, kso, vso, qf, rf, part, out;
  } p{};
  p.n = (uint32_t)c.n, p.NH = (uint32_t)c.NH, p.NKV = (uint32_t)c.NKV, p.HD = (uint32_t)c.HD, p.DREL = (uint32_t)c.DREL, p.REXT = (uint32_t)c.REXT;
  p.SC = (uint32_t)c.SC, p.win = (uint32_t)c.win, p.cap = (uint32_t)c.cap, p.pos = (uint32_t)c.pos, p.part_ld = (uint32_t)c.parts(), p.dyn = dyn ? 1u : 0u;
  p.eps = c.eps, p.qkclip = c.qkclip, p.relclip = c.relclip, p.scale = 1.f / std::sqrt((float)c.HD);
  for (int i = 0; i < 8; i++) p.tau[i] = c.tau[i];
  p.q = c.q_off, p.k = c.k_off, p.v = c.v_off, p.r = c.r_off, p.g = c.g_off, p.sink = c.sink_off, p.dk = dyn ? c.dk_off : 0, p.dv = dyn ? c.dv_off : 0;
  p.kw = c.kw_coff, p.vw = c.vw_coff, p.qclip = c.qclip_coff, p.rclip = c.rclip_coff, p.rel = c.rel_coff;
  p.ksi = c.kst_in, p.vsi = c.vst_in, p.kso = c.kst_out, p.vso = c.vst_out, p.out = c.out_h_off;
  p.qf = take((size_t)c.n * c.NH * c.HD * 4);
  p.rf = take((size_t)c.n * c.NH * c.DREL * 4);
  p.part = take((size_t)c.n * c.NH * c.parts() * (c.HD + 4) * 4);
  dec_flush_mats(g);
  const MTLSize t128 = MTLSizeMake(128, 1, 1);
  const NSUInteger n = (NSUInteger)c.n;
  [d.en setComputePipelineState:g.ink_prep];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.cbuf offset:0 atIndex:1];
  [d.en setBytes:&p length:sizeof(p) atIndex:2];
  for (int j = 0; j < 8; j++) {
    [d.en setBuffer:K[j].b offset:K[j].off atIndex:(NSUInteger)(4 + j)];
    [d.en setBuffer:V[j].b offset:V[j].off atIndex:(NSUInteger)(12 + j)];
  }
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)(c.NH + c.NKV), n, 1) threadsPerThreadgroup:t128];
  [d.en setComputePipelineState:g.ink_attn];
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)c.NKV, n, (NSUInteger)c.parts()) threadsPerThreadgroup:t128];
  [d.en setComputePipelineState:g.ink_merge];
  [d.en setBytes:&p length:sizeof(p) atIndex:1];
  [d.en dispatchThreads:MTLSizeMake((NSUInteger)(c.HD / 4), (NSUInteger)c.NH, n) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  ink_rebind(d);
  return true;
}

// ---- DeepSeek-V4.1's layer
std::string GpuHalf::dec_ds_why() const {
  if (std::string w = dec_ink_why(); !w.empty()) return w;
  const HImpl& g = *(const HImpl*)impl;
  return missing_kernel({{"ds_mix_k", g.ds_mix}, {"ds_norm_k", g.ds_norm}, {"ds_engram_k", g.ds_engram}, {"ds_prep_k", g.ds_prep},
                         {"ds_pool_k", g.ds_pool}, {"ds_group_k", g.ds_group}, {"ds_score_k", g.ds_score}, {"ds_bmax_k", g.ds_bmax},
                         {"ds_select_k", g.ds_select}, {"ds_attn_k", g.ds_attn}, {"ds_merge_k", g.ds_merge}});
}

void GpuHalf::dec_ds_mix(const DsMixCfg& c) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  struct P {
    uint32_t n, H, post, pre;
    float eps, hc_eps;
    uint32_t iters, pad;
    uint64_t h, blk, z, prew, part, x, w, nh, xf, xh;
    float scale[4], base[24];
  } p{(uint32_t)c.n, (uint32_t)c.H, c.post ? 1u : 0u, c.pre ? 1u : 0u, c.eps, c.hc_eps, (uint32_t)c.iters, 0,
      c.h_off, c.blk_off, c.z_off, c.pre_off, c.scratch_off + al((size_t)c.n * c.H * 4), c.scratch_off, c.w_coff, c.nh_off, c.x_f_off, c.x_h_off, {}, {}};
  if (c.post) std::copy(c.scale, c.scale + 3, p.scale), std::copy(c.base, c.base + 24, p.base);
  const MTLSize grid = MTLSizeMake((NSUInteger)((c.H + 127) / 128), (NSUInteger)c.n, 1), t128 = MTLSizeMake(128, 1, 1);
  [d.en setComputePipelineState:g.ds_mix];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.cbuf offset:0 atIndex:1];
  [d.en setBytes:&p length:sizeof(p) atIndex:2];
  [d.en dispatchThreadgroups:grid threadsPerThreadgroup:t128];
  if (c.pre) {
    [d.en setComputePipelineState:g.ds_norm];
    [d.en dispatchThreadgroups:grid threadsPerThreadgroup:t128];
  }
  ink_rebind(d);
}

void GpuHalf::dec_ds_engram(int n, int H, float eps, size_t h_off, size_t kv_off, size_t w_coff) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  struct P { uint32_t n, H; float eps; uint32_t pad; uint64_t h, kv, w; } p{(uint32_t)n, (uint32_t)H, eps, 0, h_off, kv_off, w_coff};
  [d.en setComputePipelineState:g.ds_engram];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.cbuf offset:0 atIndex:1];
  [d.en setBytes:&p length:sizeof(p) atIndex:2];
  [d.en dispatchThreadgroups:MTLSizeMake(4, (NSUInteger)n, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  ink_rebind(d);
}

std::string GpuHalf::dec_ds_attn_why(const DsAttnCfg& c) const {
  if (std::string w = dec_ds_why(); !w.empty()) return w;
  if (c.n < 1 || c.n > 8 || c.pos < 0 || c.pos + c.n > c.ctx) return "positions (1..8, inside the context)";
  if (c.NH < 1 || c.OG < 1 || c.NH % c.OG || c.D < 4 || c.D % 4 || c.D > 512 || c.RD < 0 || c.RD % 2 || c.RD > c.D || c.window < 1 || c.stride % 4)
    return "head sizes";
  if (c.ratio < 0 || (c.src && !c.idx) || (c.idx && c.ratio < 1)) return "compression ratio";
  if (c.ratio > 0 && (c.topk < 1 || c.ID < 4 || c.ID % 4 || c.ID < c.RD || c.IH < 1)) return "index sizes";
  if (c.idx && c.cmode && (c.block < 1 || (size_t)((c.groups() + c.block - 1) / c.block) > c.cand_ld)) return "candidate blocks";
  if (c.src && !(c.ik && dec_supports(*c.ik) && c.ik->rows == c.ID && c.ik->cols == c.D)) return "index key projection";
  return "";
}

bool GpuHalf::dec_ds_attn(const DsAttnCfg& c) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!d.en || !dec_ds_attn_ok(c) || c.scratch_end - c.scratch_off < c.scratch_bytes()) return false;
  const int hi = std::min(c.ctx, (c.pos + c.n + 1023) / 1024 * 1024);  // (only the positions in use, as dec_qsa)
  id<MTLBuffer> C = (uintptr_t)c.C % g.page ? nil : wrap_state(g, c.C, (size_t)hi * c.stride * 2);
  if (!C) return false;
  size_t off = c.scratch_off;
  auto take = [&](size_t n) { const size_t o = off; off += al(n); return o; };
  const int N = c.groups(), nc = c.closes();
  struct P {
    uint32_t n, NH, D, rot2, OG, window, ratio, pos;
    uint32_t src, cmode, IH, ID, topk, blocks, block, b0;
    uint32_t sc_ld, cand_ld, part_ld, stride, o_kv, o_ckv, o_gate, o_c;
    uint32_t o_ik, bs_ld;
    float eps, scale, ixs;
    uint32_t pad;
    uint64_t q, kv, ckv, gate, iq, iw, rope, grope, sel, nsel, cand, sc, bs, gf, gh, gk, part, out, kn, cn, ikn, sink;
  } p{};
  p.n = (uint32_t)c.n, p.NH = (uint32_t)c.NH, p.D = (uint32_t)c.D, p.rot2 = (uint32_t)(c.RD / 2), p.OG = (uint32_t)c.OG, p.window = (uint32_t)c.window;
  p.ratio = (uint32_t)c.ratio, p.pos = (uint32_t)c.pos, p.src = c.src ? 1u : 0u, p.cmode = (uint32_t)c.cmode, p.IH = (uint32_t)c.IH, p.ID = (uint32_t)c.ID;
  p.topk = (uint32_t)c.topk, p.blocks = (uint32_t)std::max(0, c.blocks), p.block = (uint32_t)std::max(1, c.block), p.b0 = c.ratio ? (uint32_t)(c.pos / c.ratio) : 0u;
  p.sc_ld = (uint32_t)N, p.cand_ld = c.cand_ld, p.part_ld = (uint32_t)c.parts(), p.bs_ld = (uint32_t)((N + (int)p.block - 1) / (int)p.block);
  p.stride = (uint32_t)c.stride, p.o_kv = (uint32_t)c.o_kv, p.o_ckv = (uint32_t)c.o_ckv, p.o_gate = (uint32_t)c.o_gate;
  p.o_c = (uint32_t)c.o_c, p.o_ik = (uint32_t)c.o_ik;
  p.eps = c.eps, p.scale = 1.f / std::sqrt((float)c.D), p.ixs = c.idx ? 1.f / std::sqrt((float)(c.ID * c.IH)) : 0.f;
  p.q = c.q_off, p.kv = c.kv_off, p.ckv = c.ckv_off, p.gate = c.gate_off, p.iq = c.iq_off, p.iw = c.iw_off, p.rope = c.rope_off, p.grope = c.grope_off;
  p.sel = c.sel_off, p.nsel = c.nsel_off, p.cand = c.cand_off, p.out = c.out_h_off;
  p.kn = c.kn_coff, p.cn = c.cn_coff, p.ikn = c.ikn_coff, p.sink = c.sink_coff;
  p.sc = take((size_t)c.n * N * 4);
  p.bs = take((size_t)c.n * p.bs_ld * 4);
  p.gf = take((size_t)nc * c.D * 4);
  p.gh = take((size_t)nc * c.D * 2);
  p.gk = take((size_t)nc * c.ID * 4);
  p.part = take((size_t)c.n * c.NH * p.part_ld * (c.D + 4) * 4);
  const MTLSize t128 = MTLSizeMake(128, 1, 1);
  const NSUInteger n = (NSUInteger)c.n;
  auto bind = [&]() {
    dec_flush_mats(g);
    [d.en setBuffer:d.st offset:0 atIndex:0];
    [d.en setBuffer:d.cbuf offset:0 atIndex:1];
    [d.en setBytes:&p length:sizeof(p) atIndex:2];
    [d.en setBuffer:C offset:0 atIndex:4];
  };
  auto groups = [&](id<MTLComputePipelineState> ps, MTLSize grid) {
    [d.en setComputePipelineState:ps];
    [d.en dispatchThreadgroups:grid threadsPerThreadgroup:t128];
  };
  bind();
  groups(g.ds_prep, MTLSizeMake((NSUInteger)(1 + c.NH + (c.idx ? c.IH : 0)), n, 1));
  if (c.src && nc > 0) {
    groups(g.ds_pool, MTLSizeMake((NSUInteger)nc, 1, 1));
    ink_rebind(d);
    if (!dec_mat(*c.ik, c.ID, nc, p.gh, p.gk, (uint32_t)c.ID)) return false;
    bind();
    groups(g.ds_group, MTLSizeMake((NSUInteger)nc, 1, 1));
  }
  if (c.idx) {
    if (N > 0) groups(g.ds_score, MTLSizeMake((NSUInteger)((N + 31) / 32), n, 1));
    for (uint32_t mode = c.cmode == 1 ? 1u : 0u;; mode = 0u) {  // the candidate blocks, then the groups
      if (mode && N > 0) {
        [d.en setComputePipelineState:g.ds_bmax];
        [d.en dispatchThreads:MTLSizeMake((NSUInteger)p.bs_ld, n, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
      [d.en setBytes:&mode length:4 atIndex:3];
      groups(g.ds_select, MTLSizeMake(n, 1, 1));
      if (!mode) break;
    }
  }
  groups(g.ds_attn, MTLSizeMake((NSUInteger)((c.NH + 3) / 4), n, (NSUInteger)c.parts()));
  [d.en setComputePipelineState:g.ds_merge];
  [d.en dispatchThreads:MTLSizeMake((NSUInteger)(c.D / 4), (NSUInteger)c.NH, n) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  ink_rebind(d);
  return true;
}

bool GpuHalf::dec_moe(int W, int H, int K, int I, int SI, int act, float gcap, float ucap, size_t x_h_off, const Exp* const* ex, int ne,
                      const Weight* sg, const Weight* su, const Weight* sd, const float* w_wts, const float* sh_wts, size_t y_f_off,
                      size_t scratch_off, size_t scratch_end,
                      const Weight* rc_g, const Weight* rc_u, const Weight* rc_d, int RI) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!d.en || W <= 0) return false;
  dec_flush_mats(g);
  const bool sh = sg && sd;
  if (sh && (g.find_w(*sg, true) < 0 || (su && su->kind != Weight::NONE && g.find_w(*su, true) < 0) || g.find_w(*sd, true) < 0 || SI <= 0)) return false;
  const bool rc = rc_g && rc_d && RI > 0;
  if (rc && (g.find_w(*rc_g, true) < 0 || (rc_u && rc_u->kind != Weight::NONE && g.find_w(*rc_u, true) < 0) || g.find_w(*rc_d, true) < 0))
    return false;
  const int sh_cnt = (sh ? 1 : 0) + (rc ? 1 : 0);
  size_t off = scratch_off;
  auto take = [&](size_t n) { const size_t o = off; off += al(n); return o; };
  const int A = W * K + sh_cnt * W;
  const size_t oact = take((size_t)W * K * I * 2), oact_sh = sh ? take((size_t)W * SI * 2) : 0;
  const size_t oact_rc = rc ? take((size_t)W * RI * 2) : 0;
  const size_t oe = take((size_t)A * H * 2), ow = take((size_t)W * K * 4), osw = take((size_t)W * 4);
  uint8_t* S = (uint8_t*)d.st.contents;
  std::memcpy(S + ow, w_wts, (size_t)W * K * 4);
  if (sh) std::memcpy(S + osw, sh_wts, (size_t)W * 4);
  auto alloc_map = [&](size_t n) {
    const size_t o = off;
    off += al(n * 4);
    return o;
  };
  struct JRef { uint32_t jidx, wb, fmt, var, nt; };
  std::vector<JRef> g_jobs, d_jobs;
  auto push_m = [&](const Weight& mw, const Weight* mu, int inter, int n, int mode, int var, size_t x_o, size_t xm_o, size_t y_o, size_t ym_o, uint32_t ld_y, bool fused) -> int {
    const int wbi = g.find_w(mw, true);
    if (wbi < 0) return -1;
    if (mu && mu->kind != Weight::NONE && g.find_w(*mu, true) != wbi) return -1;
    HJob j{};
    const uint8_t* B = g.wb[wbi].base;
    if (mw.kind == Weight::BF16 || mw.kind == Weight::F16 || mw.kind == Weight::F32) {
      j.co = (uint64_t)((const uint8_t*)mw.w - B);
      if (mu && mu->kind != Weight::NONE) j.co2 = (uint64_t)((const uint8_t*)mu->w - B);
    } else {
      j.co = (uint64_t)(mw.c - B);
      j.so = mw.s ? (uint64_t)((const uint8_t*)mw.s - B) : 0;
      j.bo = mw.b ? (uint64_t)((const uint8_t*)mw.b - B) : 0;
      if (mu && mu->kind != Weight::NONE) {
        j.co2 = (uint64_t)(mu->c - B);
        j.so2 = mu->s ? (uint64_t)((const uint8_t*)mu->s - B) : 0;
        j.bo2 = mu->b ? (uint64_t)((const uint8_t*)mu->b - B) : 0;
        std::memcpy(&j.pad1, &mu->gmul, 4);
      }
      std::memcpy(&j.pad0, &mw.gmul, 4);
    }
    j.fmt = weight_fmt_id(mw.kind);
    j.R = (uint32_t)inter; j.K = (uint32_t)mw.cols; j.N = (uint32_t)n;
    j.tr = (uint32_t)((inter + TRv[mode][var] - 1) / TRv[mode][var]);
    j.nq = (uint32_t)((n + TQv[var] - 1) / TQv[var]);
    j.ks = 1; j.x = x_o; j.xm = xm_o; j.y = y_o; j.ym = ym_o; j.ld = ld_y; j.ps = fused ? 1u : 0u;
    const uint32_t nt = j.tr * j.nq;
    if (d.nj >= d.jb_cap / sizeof(HJob) || d.nt + nt > d.tt_cap / sizeof(uint32_t)) return -1;
    j.tbase = d.nt;
    ((HJob*)d.jb.contents)[d.nj++] = j;
    uint32_t* tt = (uint32_t*)d.tt.contents + d.nt;
    for (uint32_t t = 0; t < nt; t++) tt[t] = d.nj - 1;
    d.nt += nt;
    (mode == 1 ? g_jobs : d_jobs).push_back({d.nj - 1, (uint32_t)wbi, j.fmt, (uint32_t)var, nt});
    return (int)d.nj - 1;
  };
  struct Pending {
    const Weight *gw, *uw, *dw;
    int inter, n, wb, vg;
    uint32_t fmt;
    size_t oact_buf, mpos, mrow, mact;
  };
  std::vector<Pending> pend;
  pend.reserve((size_t)ne + (size_t)sh_cnt);
  for (int k = 0; k < ne; k++) {
    const Exp& e = *ex[k];
    if (e.pos.empty()) continue;
    const size_t mp = alloc_map(e.pos.size()), mr = alloc_map(e.row.size());
    if (off > scratch_end) return false;
    uint32_t* dp = (uint32_t*)(S + mp);
    uint32_t* dr = (uint32_t*)(S + mr);
    for (size_t t = 0; t < e.pos.size(); t++) dp[t] = (uint32_t)e.pos[t], dr[t] = (uint32_t)e.row[t];
    const int vg = w_variant(*e.gate, (int)e.pos.size());
    pend.push_back({e.gate, e.up, e.down, I, (int)e.pos.size(), g.find_w(*e.gate, true), vg, weight_fmt_id(e.gate->kind), oact, mp, mr, mr});
  }
  if (sh) {
    const size_t mp = alloc_map(W), mr = alloc_map(W);
    if (off > scratch_end) return false;
    uint32_t* dp = (uint32_t*)(S + mp);
    uint32_t* dr = (uint32_t*)(S + mr);
    for (int i = 0; i < W; i++) dp[i] = (uint32_t)i, dr[i] = (uint32_t)(W * K + i);
    const int vg = w_variant(*sg, W);
    pend.push_back({sg, su, sd, SI, W, g.find_w(*sg, true), vg, weight_fmt_id(sg->kind), oact_sh, mp, mr, mp});
  }
  if (rc) {
    const size_t mp = alloc_map(W), mr = alloc_map(W);
    if (off > scratch_end) return false;
    uint32_t* dp = (uint32_t*)(S + mp);
    uint32_t* dr = (uint32_t*)(S + mr);
    for (int i = 0; i < W; i++) dp[i] = (uint32_t)i, dr[i] = (uint32_t)(W * K + (sh ? W : 0) + i);
    const int vg = hmv_variant(W);
    pend.push_back({rc_g, rc_u, rc_d, RI, W, g.find_w(*rc_g, true), vg, weight_fmt_id(rc_g->kind), oact_rc, mp, mr, mp});
  }
  std::sort(pend.begin(), pend.end(), [](const Pending& a, const Pending& b) {
    return std::tie(a.wb, a.fmt, a.vg) < std::tie(b.wb, b.fmt, b.vg);
  });
  for (const Pending& P : pend) {
    const bool fused = (!P.uw || P.uw->kind == Weight::NONE);
    if (push_m(*P.gw, fused ? nullptr : P.uw, P.inter, P.n, 1, P.vg, x_h_off, P.mpos, P.oact_buf, P.mact, (uint32_t)P.inter, fused) < 0)
      return false;
  }
  for (const Pending& P : pend) {
    const int vd = w_variant(*P.dw, P.n);
    if (push_m(*P.dw, nullptr, H, P.n, 2, vd, P.oact_buf, P.mact, oe, P.mrow, (uint32_t)H, false) < 0) return false;
    flops += 2.0 * P.n * 3.0 * P.inter * H;
  }
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  auto disp = [&](const std::vector<JRef>& list, int mode) {
    size_t i = 0;
    while (i < list.size()) {
      const JRef& r0 = list[i];
      uint32_t nt = r0.nt;
      size_t j = i + 1;
      while (j < list.size() && list[j].wb == r0.wb && list[j].fmt == r0.fmt && list[j].var == r0.var) {
        nt += list[j].nt;
        j++;
      }
      id<MTLComputePipelineState> pso = (r0.var >= 4) ? g.get_hmv(r0.fmt, mode, (int)r0.var) : g.ps[mode][r0.var];
      if (pso) {
        const HJob& jb0 = ((const HJob*)d.jb.contents)[r0.jidx];
        [d.en setComputePipelineState:pso];
        [d.en setBuffer:g.wb[r0.wb].b offset:0 atIndex:0];
        const HRun hr{jb0.tbase, 0x80000000u | (uint32_t)(mode == 1 ? act : 0), gcap, ucap};
        [d.en setBytes:&hr length:sizeof(hr) atIndex:4];
        [d.en dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:tg_threads((int)r0.var)];
      }
      i = j;
    }
  };
  if (!g_jobs.empty()) {
    dec_fence(d);
    disp(g_jobs, 1);
    dec_fence(d);
    disp(d_jobs, 2);
  }
  dec_fence(d);
  [d.en setComputePipelineState:g.comb];
  const uint32_t cd[4] = {(uint32_t)H, (uint32_t)K, (uint32_t)W, 0x80000000u | (uint32_t)sh_cnt};
  const uint64_t co[4] = {oe, ow, osw, y_f_off};
  [d.en setBytes:cd length:sizeof(cd) atIndex:5];
  [d.en setBytes:co length:sizeof(co) atIndex:6];
  [d.en dispatchThreads:MTLSizeMake((NSUInteger)H, (NSUInteger)W, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  return true;
}

size_t GpuHalf::dec_route_scratch(int W, int H, int NE, int K, int I, int SI, int RI) {  // (dec_route_moe's takes)
  const size_t w = (size_t)W, r = w * K;
  return 2 * al((size_t)NE * 4) + al(r * I * 2) + al(w * SI * 2) + al(w * RI * 2) + al((r + 2 * w) * H * 2) + 3 * al(r * 4) + 5 * al(w * 4) + al(128);
}

bool GpuHalf::dec_route_moe(const DecRouteCfg& c) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!d.en || !g.route_pick || c.W <= 0 || c.W > 8 || c.NE > 512 || c.K > 16) return false;
  dec_flush_mats(g);
  const int wbi = g.find(c.slab_base, c.slab_bytes);
  if (wbi < 0) return false;
  const uint64_t s0 = (uint64_t)((const uint8_t*)c.slab_base - g.wb[wbi].base);  // the slab in its buffer
  const bool sh = c.sg && c.sd;
  if (sh && (g.find_w(*c.sg, true) < 0 || (c.su && c.su->kind != Weight::NONE && g.find_w(*c.su, true) < 0) || g.find_w(*c.sd, true) < 0 || c.SI <= 0))
    return false;
  const bool rc = c.rc_g && c.rc_d && c.RI > 0;
  if (rc && (g.find_w(*c.rc_g, true) < 0 || (c.rc_u && c.rc_u->kind != Weight::NONE && g.find_w(*c.rc_u, true) < 0) || g.find_w(*c.rc_d, true) < 0))
    return false;
  const int sh_cnt = (sh ? 1 : 0) + (rc ? 1 : 0);
  size_t off = c.scratch_off;
  auto take = [&](size_t n) { const size_t o = off; off += al(n); return o; };
  const int A = c.W * c.K + sh_cnt * c.W;
  const size_t slot_tab_o = take((size_t)c.NE * 4), rbias_o = take((size_t)c.NE * 4);
  const size_t oact = take((size_t)c.W * c.K * c.I * 2);
  const size_t oact_sh = sh ? take((size_t)c.W * c.SI * 2) : 0;
  const size_t oact_rc = rc ? take((size_t)c.W * c.RI * 2) : 0;
  const size_t oe = take((size_t)A * c.H * 2);
  const size_t ow = take((size_t)c.W * c.K * 4);
  const size_t osw = take((size_t)c.W * 4);
  const size_t mpos = take((size_t)c.W * c.K * 4);
  const size_t mrow = take((size_t)c.W * c.K * 4);
  const size_t sh_mp = sh ? take((size_t)c.W * 4) : 0;
  const size_t sh_mr = sh ? take((size_t)c.W * 4) : 0;
  const size_t rc_mp = rc ? take((size_t)c.W * 4) : 0;
  const size_t rc_mr = rc ? take((size_t)c.W * 4) : 0;
  const size_t ind_off = take(128);
  if (off > c.scratch_end) return false;

  uint8_t* S = (uint8_t*)d.st.contents;
  std::memcpy(S + slot_tab_o, c.slot_tab, (size_t)c.NE * 4);
  if (c.router_bias) std::memcpy(S + rbias_o, c.router_bias, (size_t)c.NE * 4);
  else std::memset(S + rbias_o, 0, (size_t)c.NE * 4);
  if (sh) {
    uint32_t* dp = (uint32_t*)(S + sh_mp);
    uint32_t* dr = (uint32_t*)(S + sh_mr);
    for (int i = 0; i < c.W; i++) dp[i] = (uint32_t)i, dr[i] = (uint32_t)(c.W * c.K + i);
  }
  if (rc) {
    uint32_t* dp = (uint32_t*)(S + rc_mp);
    uint32_t* dr = (uint32_t*)(S + rc_mr);
    for (int i = 0; i < c.W; i++) dp[i] = (uint32_t)i, dr[i] = (uint32_t)(c.W * c.K + (sh ? c.W : 0) + i);
  }

  const int max_u = std::min(c.W * c.K, c.NE);
  const int max_u2 = (c.W >= 2) ? std::min((c.W * c.K) / 2, c.NE) : 0;
  const int rvar = hmv_variant(c.W);
  const uint32_t r_tr_g1 = (uint32_t)((c.I + TRv[1][4] - 1) / TRv[1][4]);
  const uint32_t r_tr_d1 = (uint32_t)((c.H + TRv[2][4] - 1) / TRv[2][4]);
  const uint32_t r_tr_g2 = (uint32_t)((c.I + TRv[1][rvar] - 1) / TRv[1][rvar]);
  const uint32_t r_tr_d2 = (uint32_t)((c.H + TRv[2][rvar] - 1) / TRv[2][rvar]);
  const size_t total_tiles = (size_t)max_u * (r_tr_g1 + r_tr_d1) + (size_t)max_u2 * (r_tr_g2 + r_tr_d2) + 128;
  if (d.nj + (uint32_t)(2 * (max_u + max_u2) + 8) > d.jb_cap / sizeof(HJob) || d.nt + total_tiles > d.tt_cap / sizeof(uint32_t))
    return false;

  id<MTLComputePipelineState> px[2][2][2];  // [full, coarse][gate + up, down][one position, several]
  for (int t = 0; t < (c.prog_fine > 0 ? 2 : 1); t++)
    for (int m = 0; m < 2; m++)
      for (int v = 0; v < (max_u2 ? 2 : 1); v++)
        if (!(px[t][m][v] = g.get_hmv(t ? c.exp_fmt_coarse : c.exp_fmt, m + 1, v ? rvar : 4))) return false;

  struct JRef { uint32_t jidx, wb, fmt, var, nt; };
  std::vector<JRef> g_jobs, d_jobs;
  g_jobs.reserve(4);
  d_jobs.reserve(4);

  auto alloc_exp_jobs = [&](int count, int mode, int inter, int cols, uint32_t tr, size_t x_o, size_t y_o, uint32_t ld_y, bool fused) -> uint32_t {
    const uint32_t j0 = d.nj;
    for (int u = 0; u < count; u++) {
      HJob j{};
      std::memcpy(&j.pad0, &c.exp_gmul, 4);
      if (mode == 1) std::memcpy(&j.pad1, &c.exp_gmul, 4);
      j.fmt = c.exp_fmt;
      j.R = (uint32_t)inter; j.K = (uint32_t)cols; j.N = (uint32_t)c.W;
      j.tr = tr; j.nq = 1; j.ks = 1;
      j.x = x_o; j.y = y_o; j.ld = ld_y; j.ps = fused ? 1u : 0u;
      j.tbase = d.nt;
      ((HJob*)d.jb.contents)[d.nj++] = j;
      uint32_t* tt = (uint32_t*)d.tt.contents + d.nt;
      for (uint32_t t = 0; t < tr; t++) tt[t] = d.nj - 1;
      d.nt += tr;
    }
    return j0;
  };
  const uint32_t g1_j0 = alloc_exp_jobs(max_u, 1, c.I, c.H, r_tr_g1, c.x_h_off, oact, (uint32_t)c.I, c.fused_gu);
  const uint32_t g2_j0 = max_u2 ? alloc_exp_jobs(max_u2, 1, c.I, c.H, r_tr_g2, c.x_h_off, oact, (uint32_t)c.I, c.fused_gu) : 0u;
  const uint32_t d1_j0 = alloc_exp_jobs(max_u, 2, c.H, c.I, r_tr_d1, oact, oe, (uint32_t)c.H, false);
  const uint32_t d2_j0 = max_u2 ? alloc_exp_jobs(max_u2, 2, c.H, c.I, r_tr_d2, oact, oe, (uint32_t)c.H, false) : 0u;

  auto push_extra = [&](const Weight& mw, const Weight* mu, int inter, int mode, int var, size_t x_o, size_t xm_o, size_t y_o, size_t ym_o, uint32_t ld_y, bool fused) -> bool {
    const int ewbi = g.find_w(mw, true);
    if (ewbi < 0) return false;
    if (mu && mu->kind != Weight::NONE && g.find_w(*mu, true) != ewbi) return false;
    HJob j{};
    const uint8_t* B = g.wb[ewbi].base;
    if (mw.kind == Weight::BF16 || mw.kind == Weight::F16 || mw.kind == Weight::F32) {
      j.co = (uint64_t)((const uint8_t*)mw.w - B);
      if (mu && mu->kind != Weight::NONE) j.co2 = (uint64_t)((const uint8_t*)mu->w - B);
    } else {
      j.co = (uint64_t)(mw.c - B);
      j.so = mw.s ? (uint64_t)((const uint8_t*)mw.s - B) : 0;
      j.bo = mw.b ? (uint64_t)((const uint8_t*)mw.b - B) : 0;
      if (mu && mu->kind != Weight::NONE) {
        j.co2 = (uint64_t)(mu->c - B);
        j.so2 = mu->s ? (uint64_t)((const uint8_t*)mu->s - B) : 0;
        j.bo2 = mu->b ? (uint64_t)((const uint8_t*)mu->b - B) : 0;
        std::memcpy(&j.pad1, &mu->gmul, 4);
      }
      std::memcpy(&j.pad0, &mw.gmul, 4);
    }
    j.fmt = weight_fmt_id(mw.kind);
    j.R = (uint32_t)inter; j.K = (uint32_t)mw.cols; j.N = (uint32_t)c.W;
    j.tr = (uint32_t)((inter + TRv[mode][var] - 1) / TRv[mode][var]);
    j.nq = (uint32_t)((c.W + TQv[var] - 1) / TQv[var]);
    j.ks = 1; j.x = x_o; j.xm = xm_o; j.y = y_o; j.ym = ym_o; j.ld = ld_y; j.ps = fused ? 1u : 0u;
    const uint32_t nt = j.tr * j.nq;
    if (d.nj >= d.jb_cap / sizeof(HJob) || d.nt + nt > d.tt_cap / sizeof(uint32_t)) return false;
    j.tbase = d.nt;
    ((HJob*)d.jb.contents)[d.nj++] = j;
    uint32_t* tt = (uint32_t*)d.tt.contents + d.nt;
    for (uint32_t t = 0; t < nt; t++) tt[t] = d.nj - 1;
    d.nt += nt;
    (mode == 1 ? g_jobs : d_jobs).push_back({d.nj - 1, (uint32_t)ewbi, j.fmt, (uint32_t)var, nt});
    return true;
  };
  if (sh) {
    const bool fused = (!c.su || c.su->kind == Weight::NONE);
    const int vg = w_variant(*c.sg, c.W);
    const int vd = w_variant(*c.sd, c.W);
    if (!push_extra(*c.sg, fused ? nullptr : c.su, c.SI, 1, vg, c.x_h_off, sh_mp, oact_sh, sh_mp, (uint32_t)c.SI, fused) ||
        !push_extra(*c.sd, nullptr, c.H, 2, vd, oact_sh, sh_mp, oe, sh_mr, (uint32_t)c.H, false))
      return false;
  }
  if (rc) {
    const bool fused = (!c.rc_u || c.rc_u->kind == Weight::NONE);
    const int vr = hmv_variant(c.W);
    if (!push_extra(*c.rc_g, fused ? nullptr : c.rc_u, c.RI, 1, vr, c.x_h_off, rc_mp, oact_rc, rc_mp, (uint32_t)c.RI, fused) ||
        !push_extra(*c.rc_d, nullptr, c.H, 2, vr, oact_rc, rc_mp, oe, rc_mr, (uint32_t)c.H, false))
      return false;
  }

  struct RoutePickP {
    uint32_t layer, W, NE, K, H, I, exp_fmt, fused_gu;
    uint32_t k_base, renorm, sh_scalar_gate, approx_on, sticky_on, sticky_unbiasw, bdrop, gate_keep;
    float bL, tau_L, read_w, read_mass, gate_thr, exp_gmul;
    uint32_t max_u, g_j0, d_j0, max_u2, g2_j0, d2_j0, r_tr_g1, r_tr_d1, r_tr_g2, r_tr_d2;
    uint32_t x_h_off, oact_off, oe_off, prog_fine;
    uint64_t rec_bytes, gu_c, gu_s, gu_b, up_c, up_s, up_b, dn_c, dn_s, dn_b;
    uint64_t rlog_f, slot_tab, picked_out, ow, osw, mpos, mrow, ind_off, rbias, trailer;
    uint32_t sigmoid;
    float route_scale;
  } rp{
    (uint32_t)c.layer, (uint32_t)c.W, (uint32_t)c.NE, (uint32_t)c.K, (uint32_t)c.H, (uint32_t)c.I, c.exp_fmt, c.fused_gu ? 1u : 0u,
    (uint32_t)c.k_base, c.renorm ? 1u : 0u, c.sh_scalar_gate ? 1u : 0u, c.approx_on ? 1u : 0u,
    c.sticky_on ? 1u : 0u, c.sticky_unbiasw ? 1u : 0u, c.bdrop ? 1u : 0u, (uint32_t)c.gate_keep,
    c.bL, c.tau_L, c.read_w, c.read_mass, c.gate_thr, c.exp_gmul,
    (uint32_t)max_u, g1_j0, d1_j0, (uint32_t)max_u2, g2_j0, d2_j0, r_tr_g1, r_tr_d1, r_tr_g2, r_tr_d2,
    (uint32_t)c.x_h_off, (uint32_t)oact, (uint32_t)oe, (uint32_t)std::max(0, c.prog_fine),
    (uint64_t)c.rec_bytes, s0 + c.gu_c, s0 + c.gu_s, s0 + c.gu_b, s0 + c.up_c, s0 + c.up_s, s0 + c.up_b, s0 + c.dn_c, s0 + c.dn_s, s0 + c.dn_b,
    c.rlog_f_off, slot_tab_o, c.picked_out_off, ow, osw, mpos, mrow, ind_off, rbias_o, c.trailer >= 0 ? s0 + (uint64_t)c.trailer : NOMAP,
    c.sigmoid ? (c.sqrtsoftplus ? 2u : 1u) : 0u, c.route_scale
  };
  [d.en setComputePipelineState:g.route_pick];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.jb offset:0 atIndex:1];
  [d.en setBytes:&rp length:sizeof(rp) atIndex:2];
  [d.en setBuffer:g.wb[wbi].b offset:0 atIndex:3];
  dec_fence(d);
  [d.en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en memoryBarrierWithScope:MTLBarrierScopeBuffers];

  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  // the experts' jobs of [j0, j0 + cnt), as many as route_pick_k filled: the full tier's from the front, the coarse tier's
  // from the end (their tiles run down from the last)
  auto disp_ind = [&](int mode, int v, uint32_t j0, int cnt, uint32_t tr, size_t ioff) {
    const uint32_t t0 = ((const HJob*)d.jb.contents)[j0].tbase;
    [d.en setBuffer:g.wb[wbi].b offset:0 atIndex:0];
    for (int t = 0; t < (c.prog_fine > 0 ? 2 : 1); t++) {
      [d.en setComputePipelineState:px[t][mode - 1][v]];
      const HRun hr{t ? t0 + (uint32_t)cnt * tr - 1u : t0, 0x80000000u | (t ? 0x40000000u : 0u) | (uint32_t)(mode == 1 ? c.act : 0), c.gcap, c.ucap};
      [d.en setBytes:&hr length:sizeof(hr) atIndex:4];
      [d.en dispatchThreadgroupsWithIndirectBuffer:d.st indirectBufferOffset:ioff + (t ? 64 : 0) threadsPerThreadgroup:tg_threads(v ? rvar : 4)];
    }
  };
  auto disp = [&](const std::vector<JRef>& list, int mode) {
    size_t i = 0;
    while (i < list.size()) {
      const JRef& r0 = list[i];
      uint32_t nt = r0.nt;
      size_t j = i + 1;
      while (j < list.size() && list[j].wb == r0.wb && list[j].fmt == r0.fmt && list[j].var == r0.var) {
        nt += list[j].nt;
        j++;
      }
      id<MTLComputePipelineState> pso = (r0.var >= 4) ? g.get_hmv(r0.fmt, mode, (int)r0.var) : g.ps[mode][r0.var];
      if (pso) {
        const HJob& jb0 = ((const HJob*)d.jb.contents)[r0.jidx];
        [d.en setComputePipelineState:pso];
        [d.en setBuffer:g.wb[r0.wb].b offset:0 atIndex:0];
        const HRun hr{jb0.tbase, 0x80000000u | (uint32_t)(mode == 1 ? c.act : 0), c.gcap, c.ucap};
        [d.en setBytes:&hr length:sizeof(hr) atIndex:4];
        [d.en dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:tg_threads((int)r0.var)];
      }
      i = j;
    }
  };
  disp_ind(1, 0, g1_j0, max_u, r_tr_g1, ind_off);
  if (max_u2) disp_ind(1, 1, g2_j0, max_u2, r_tr_g2, ind_off + 16);
  disp(g_jobs, 1);
  dec_fence(d);
  disp_ind(2, 0, d1_j0, max_u, r_tr_d1, ind_off + 32);
  if (max_u2) disp_ind(2, 1, d2_j0, max_u2, r_tr_d2, ind_off + 48);
  disp(d_jobs, 2);
  dec_fence(d);
  [d.en setComputePipelineState:g.comb];
  const uint32_t cd[4] = {(uint32_t)c.H, (uint32_t)c.K, (uint32_t)c.W, 0x80000000u | (uint32_t)sh_cnt};
  const uint64_t co[4] = {oe, ow, osw, c.y_f_off};
  [d.en setBytes:cd length:sizeof(cd) atIndex:5];
  [d.en setBytes:co length:sizeof(co) atIndex:6];
  [d.en dispatchThreads:MTLSizeMake((NSUInteger)c.H, (NSUInteger)c.W, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  return true;
}

uint32_t GpuHalf::dec_abort_flag() const {
  if (!impl) return 0u;
  const HImpl& g = *(const HImpl*)impl;
  return g.dec.st ? *(const uint32_t*)g.dec.st.contents : 0u;
}

bool GpuHalf::dec_cb_commit_wait() {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    HImpl::Dec& d = g.dec;
    if (!d.en || !d.cb) return true;
    dec_flush_mats(g);
    const auto t0 = hclk::now();
    [d.en endEncoding];
    [d.cb commit];
    [d.cb waitUntilCompleted];
    const bool ok = d.cb.status == MTLCommandBufferStatusCompleted && !d.bad;
    if (!ok && d.cb.error) fprintf(stderr, "[gpu_half] dec CB failed: %s\n", d.cb.error.localizedDescription.UTF8String);
    const double wms = ms_from(t0);
    ms_gpu += wms;
    dec_wall_ms += wms;
    dec_cbs++;
    dec_cbs_total++;
    if (d.cb.GPUEndTime > d.cb.GPUStartTime) dec_gpu_ms += (d.cb.GPUEndTime - d.cb.GPUStartTime) * 1000.0;
    d.en = nil;
    d.cb = nil;
    d.keep.clear();
    if (!ok) failed++;
    return ok;
  }
}

bool GpuHalf::dec_mats_run(int n, const DecMatJob* jobs, int nj, uint8_t* done) {
  if (done) std::memset(done, 0, (size_t)nj);
  if (n <= 0 || nj <= 0 || !dec_ready()) return false;
  std::vector<uint8_t> ok(nj, 0);
  int n_ok = 0;
  for (int k = 0; k < nj; k++)
    if (jobs[k].w && jobs[k].R > 0 && dec_supports(*jobs[k].w)) {
      ok[k] = 1;
      n_ok++;
    }
  if (!n_ok) return false;
  struct In {
    const float* const* x;
    int K;
    size_t off;
  };
  std::vector<In> ins;
  std::vector<int> jin(nj, -1);
  for (int k = 0; k < nj; k++) {
    if (!ok[k]) continue;
    const int K = jobs[k].w->cols;
    int id = -1;
    for (size_t i = 0; i < ins.size(); i++)
      if (ins[i].K == K && ins[i].x[0] == jobs[k].x[0]) {
        bool same = true;
        for (int p = 1; p < n && same; p++) same = (ins[i].x[p] == jobs[k].x[p]);
        if (same) { id = (int)i; break; }
      }
    if (id < 0) {
      id = (int)ins.size();
      ins.push_back({jobs[k].x, K, 0});
    }
    jin[k] = id;
  }
  size_t ws = 0;
  for (auto& I : ins) {
    I.off = ws;
    ws += al((size_t)n * I.K * 2);
  }
  std::vector<size_t> jout(nj, 0);
  for (int k = 0; k < nj; k++)
    if (ok[k]) {
      jout[k] = ws;
      ws += al((size_t)n * jobs[k].R * 4);
    }
  if (!dec_begin_pass(ws + 4096)) return false;
  for (auto& I : ins) {
    const size_t o = dec_alloc((size_t)n * I.K * 2);
    _Float16* dst = (_Float16*)dec_ptr(o);
    for (int p = 0; p < n; p++) {
      const float* src = I.x[p];
      _Float16* row = dst + (size_t)p * I.K;
      for (int c = 0; c < I.K; c++) row[c] = (_Float16)src[c];
    }
    I.off = o;
  }
  for (int k = 0; k < nj; k++)
    if (ok[k]) jout[k] = dec_alloc((size_t)n * jobs[k].R * 4);
  if (!dec_cb_open()) return false;
  for (int k = 0; k < nj; k++)
    if (ok[k] && !dec_mat(*jobs[k].w, jobs[k].R, n, ins[jin[k]].off, jout[k], (uint32_t)jobs[k].R)) {
      dec_cb_commit_wait();
      return false;
    }
  if (!dec_cb_commit_wait()) return false;
  for (int k = 0; k < nj; k++) {
    if (!ok[k]) continue;
    const float* src = (const float*)dec_ptr(jout[k]);
    for (int p = 0; p < n; p++) std::memcpy(jobs[k].y[p], src + (size_t)p * jobs[k].R, (size_t)jobs[k].R * 4);
    if (done) done[k] = 1;
  }
  return n_ok == nj;
}

// the pages that hold a weight's codes, scales and biases, when they lie together (their gaps under a page: every page of the
// range has bytes of the weight, so all are mapped)
static bool weight_pages(const Weight& w, size_t page, const void** base, size_t* bytes) {
  const size_t R = (size_t)w.rows, K = (size_t)w.cols;
  struct { const void* p; size_t n; } part[3] = {};
  switch (w.kind) {
    case Weight::F32: part[0] = {w.w, R * K * 4}; break;
    case Weight::BF16: case Weight::F16: part[0] = {w.w, R * K * 2}; break;
    case Weight::AFF8: case Weight::AFF4: case Weight::AFF4_MSB2:
      part[0] = {w.c, w.kind == Weight::AFF8 ? R * K : R * (K / 2)}, part[1] = {w.s, R * (K / 64) * 2}, part[2] = {w.b, R * (K / 64) * 2};
      break;
    case Weight::NVFP4: case Weight::NVFP4_MSB2: part[0] = {w.c, R * (K / 2)}, part[1] = {w.s, R * (K / 16)}; break;
    case Weight::MXFP4: case Weight::MXFP4_MSB2: part[0] = {w.c, R * (K / 2)}, part[1] = {w.s, R * (K / 32)}; break;
    case Weight::MXFP8: part[0] = {w.c, R * K}, part[1] = {w.s, R * (K / 32)}; break;
    default: return false;
  }
  std::sort(part, part + 3, [](const auto& a, const auto& b) { return (uintptr_t)a.p < (uintptr_t)b.p; });
  uintptr_t lo = 0, hi = 0;
  for (const auto& a : part) {
    if (!a.n) continue;
    const uintptr_t p = (uintptr_t)a.p;
    if (!p || (hi && p > hi && p - hi >= page)) return false;
    if (!hi) lo = p;
    hi = std::max(hi, p + a.n);
  }
  if (!hi) return false;
  lo = lo / page * page;
  *base = (const void*)lo;
  *bytes = hi - lo;
  return true;
}

bool GpuHalf::head_argmax_n(const Weight& head, int VO, float softcap, const float* hns, int n, int32_t* out_ids, float* out_conf) {
  @autoreleasepool {
    if (!impl || !hns || !out_ids || n < 1 || n > 8 || VO < 1 || VO > head.rows || !dec_ready()) return false;
    HImpl& g = *(HImpl*)impl;
    HImpl::Dec& d = g.dec;
    if (!g.head_arg || d.en) return false;  // (d.en: a pass is being encoded in the workspace this one would take)
    // the screened head's codes, split into nibble planes (AFF8S: the bytes of an AFF8 matrix in another order): hmv_w8's KFMT 9.
    // Not among find_w's kinds: the passes' own heads stay the screened one, which is exact
    const bool split = head.kind == Weight::AFF8S;
    Weight w = head;
    if (split) w.kind = Weight::AFF8, w.rows = std::max(head.rows, head.srows);
    if (g.find_w(w, true) < 0) {
      const void* base = nullptr;
      size_t bytes = 0;
      if (!weight_pages(w, g.page, &base, &bytes) || !wrap(base, bytes) || g.find_w(w, true) < 0) return false;
    }
    const int H = head.cols, nm = split ? std::max(n, 3) : n;  // (split: hmv_w8 from one position on, the others zero)
    const size_t bx = (size_t)nm * H * 2, by = (size_t)nm * VO * 4;
    if (!dec_begin_pass(al(bx) + al(by) + 4096)) return false;
    const size_t ox = dec_alloc(bx), oy = dec_alloc(by), oi = dec_alloc((size_t)n * 4), oc = dec_alloc((size_t)n * 4);
    _Float16* x = (_Float16*)dec_ptr(ox);
    for (size_t k = 0; k < (size_t)n * H; k++) x[k] = (_Float16)hns[k];
    std::memset(x + (size_t)n * H, 0, (size_t)(nm - n) * H * 2);
    if (!dec_cb_open()) return false;
    if (!dec_mat(w, VO, nm, ox, oy, (uint32_t)VO) || (split && !g.get_hmv(9, 0, 6))) {
      d.pmats.clear();
      dec_cb_commit_wait();  // (closes the encoder)
      return false;
    }
    if (split) {
      HJob& j = ((HJob*)d.jb.contents)[d.nj - 1];
      j.fmt = d.pmats.back().fmt = 9;
      j.co2 = (uint64_t)w.rows;
    }
    dec_flush_mats(g);
    struct P { uint32_t VO, ld, conf; float cap; uint64_t y, id, cf; } p{
      (uint32_t)VO, (uint32_t)VO, out_conf ? 1u : 0u, softcap, oy, oi, oc};
    [d.en setComputePipelineState:g.head_arg];
    [d.en setBuffer:d.st offset:0 atIndex:0];
    [d.en setBytes:&p length:sizeof(p) atIndex:1];
    const NSUInteger nt = std::min<NSUInteger>(g.head_arg.maxTotalThreadsPerThreadgroup, 1024) / 32 * 32;
    [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
    if (!dec_cb_commit_wait()) return false;
    const uint32_t* id = (const uint32_t*)dec_ptr(oi);
    const float* cf = (const float*)dec_ptr(oc);
    for (int i = 0; i < n; i++)  // (logits that are not numbers)
      if (id[i] >= (uint32_t)VO || (out_conf && !(cf[i] > 0.f && cf[i] <= 1.001f))) return false;
    for (int i = 0; i < n; i++) {
      out_ids[i] = (int32_t)id[i];
      if (out_conf) out_conf[i] = std::min(cf[i], 1.f);
    }
    return true;
  }
}

}  // namespace dm
