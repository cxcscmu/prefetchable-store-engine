// Qwen3.8-Flash-Next's batched prefill: layer-major over a span of positions. Each layer runs over the whole span (in
// sub-chunks that bound the scratch), so its resident matrices are read once per sub-chunk (the packed i8mm gemm from 6
// positions, else the multi-vector kernels: the one-vector kernels' bits) and its experts once per span (Core::moe_chunk:
// each expert computed for every position that picked it, the same bits as single steps), with the GPU's share of the
// projections and of the experts when asked. Everything else is the decode path's own per-position arithmetic
// (qwen4_exp.cpp): the hyper-connections, the PLE and its convolution (channel blocks in parallel, positions in order),
// the Gated DeltaNet's convolution and heads (positions in order), QSA's keys, pooled blocks, selection and attention.
// The n-gram rows of the whole span are issued before its first layer. The state and the last logits equal those of n
// single steps, bit for bit (tests/prefill_check.sh, tests/qwen4_exp/tiny_check.py).
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "../../core/gpu_gemm.h"
#include "../../core/gpu_half.h"
#include "dmeng/pagevec.h"
#include "qwen4_exp.h"

namespace dm {
namespace qwen4 {

struct Flash::Span {
  int n_cap = 0, sub_cap = 0;
  // (pages from the system, given back at the release: dmeng/pagevec.h)
  PageVec<float> hyp;  // [n][N] the span's streams
  PageVec<float> mixs, inj2s, ys;  // the fast path: every position's MoE input [n][H] and injection [n][64], a MoE block's outputs
  // per position of a sub-chunk
  PageVec<float> nrm, lo, up, r, mix, y, inj1, inj2, proj, cv, att, e, key, val, gated, normed, pout;
  std::vector<XBuf> xa, xb, xc;
  XQB qa, qc;
  std::vector<std::vector<int>> sel;
  std::vector<int32_t> hist;  // [n + 2] the n-gram history: the two ids before the span, then the span's ids
  std::shared_ptr<RowStore::Batch> rows;
  PageVec<uint8_t> snap;
  size_t bytes() const {
    size_t b = 4 * (hyp.capacity() + mixs.capacity() + inj2s.capacity() + ys.capacity() + nrm.capacity() + lo.capacity() + up.capacity() + r.capacity() + mix.capacity() + y.capacity() + inj1.capacity() +
                    inj2.capacity() + proj.capacity() + cv.capacity() + att.capacity() + e.capacity() + key.capacity() + val.capacity() +
                    gated.capacity() + normed.capacity() + pout.capacity());
    for (auto* v : {&xa, &xb, &xc})
      for (auto& x : *v) b += xq_bytes(x.cap);
    return b + qa.cap + qc.cap;
  }
};

// A verify pass (Flash::verify): the span's own layer-major arithmetic over n <= TMAX positions, with what a rollback needs.
// The Gated DeltaNet: the committed state (A, the model state) is only read; the pass writes the state after its
// positions into B (the convolution channel by channel, the heads head by head, each over the positions in order, with the
// decode path's functions: gdn::conv_channel_io / head_io with the input and output buffers apart). commit(n) swaps A and
// B (no copy); commit(a < n) rebuilds B from A for positions 0..a-1 (the conv rows are the kept projections, the heads run
// again on the kept convolved inputs, state only) and swaps. The PLE's convolution state (small) is copied at the pass's
// start and moved again by the kept positions' inputs. QSA's keys, values and pooled blocks are append-only: a
// rolled-back position's entries are written again when it runs again. Every kept position's state bits and logits are a
// single step's.
struct Flash::Ver {
  int n = 0, pos0 = 0;
  bool live = false;
  Want want = Want::LAST;
  std::vector<AlignedVec<float>> altc, alts;   // [NL] Gated DeltaNet layers: B (conv state, recurrent state)
  std::vector<std::vector<float>> gp, cvp;     // [NL] Gated DeltaNet layers: [TMAX][PW] projections, [TMAX][C] convolved
  std::vector<float> pconv0, ple_in;           // the PLE's conv state at the pass's start; its inputs [TMAX][N]
  int32_t hist[TMAX + 2] = {0};                // the n-gram history: the two ids before the pass, then the pass's ids
  std::vector<float> embs, fx, lg;             // [TMAX][H] embeddings, [TMAX][H] final mixer outputs, [TMAX][V] logits
  std::vector<XBuf> xh;
  XQB qh;
  long steps = 0, positions = 0, rollbacks = 0;
  double ms_rollback = 0;
};

size_t Flash::span_bytes() const { return sp ? sp->bytes() : 0; }

// bytes of a sub-chunk's scratch per position (Span's per-position buffers and input buffers, as span_run sizes them)
double Flash::sub_bytes_per_pos() const {
  const double N = c.N(), H = c.H, PW = std::max((size_t)c.conv_dim() + c.NVH * c.DV + 2 * c.NVH,
                                                    (size_t)2 * c.NQ * c.HD + 2 * c.NKV * c.HD + (c.IXH + 1) * c.IXD + 2 * c.NQ * c.HD);
  const double floats = 6 * N + 3 * H + c.LOW + 3 * 64 + PW + c.conv_dim() + std::max(c.NVH * c.DV, c.NQ * c.HD) + c.ple_dim;
  const int ka = std::max(c.N(), c.H), kc = std::max({c.ple_dim, c.NVH * c.DV, c.NQ * c.HD});
  return 4 * floats + xq_bytes(ka) + xq_bytes(c.LOW) + xq_bytes(kc) + 2.0 * 4 * ka;
}

double Flash::moe_bytes_per_pos() const {
  const double K = c.K, H = c.H, I = std::max(c.I, c.SI);
  // the GPU's block (half inputs, activations and expert outputs of K + 1 rows, fp32 outputs, weights) + the core's routing
  // (logits and scores of NE, the quantised input) + the block's outputs here
  return 2 * H + (K + 1) * (2 * I + 2 * H) + 4 * H + 4 * K + 4 * (3.0 * c.NE + 1) + xq_bytes(c.H) + 4 * H;
}

constexpr int VER_PACK = 9;  // a verify pass (n <= 8): use multi-vector NEON instead of i8mm packing

static size_t proj_width(const FCfg& c) {
  return std::max((size_t)c.conv_dim() + c.NVH * c.DV + 2 * c.NVH,
                  (size_t)2 * c.NQ * c.HD + 2 * c.NKV * c.HD + (c.IXH + 1) * c.IXD + 2 * c.NQ * c.HD);
}

bool Flash::span_run(const int32_t* ids, int n, bool want_last, const std::vector<int>* capture, const LM::StateSink* sink,
                     const std::atomic<bool>* cancel, const PrefillProgress* progress, int prog_base, int prog_total, Ver* ver) {
  const int H = c.H, N = c.N(), NL = c.NL, sub = ver ? n : std::max(1, std::min(po.chunk, n));
  Pool& pool = *core->pool;
  GpuHalf* const GH = px.fast && !ver ? gpu.half() : nullptr;  // the fast path: half-precision products on the GPU (prefill only)
  if (!sp) sp = std::make_shared<Span>();
  Span& P = *sp;
  // sub-chunk boundaries: every `sub` positions and at each capture position (a layer's state is delivered there)
  std::vector<int> bnd;
  for (int p = sub; p < n; p += sub) bnd.push_back(p);
  if (capture)
    for (int p : *capture)
      if (p > 0 && p < n) bnd.push_back(p);
  bnd.push_back(n);
  std::sort(bnd.begin(), bnd.end());
  bnd.erase(std::unique(bnd.begin(), bnd.end()), bnd.end());
  int wmax = 0;
  for (size_t b = 0, s0 = 0; b < bnd.size(); s0 = bnd[b++]) wmax = std::max(wmax, bnd[b] - (int)s0);
  const bool multi = bnd.size() > 1;
  auto captured = [&](int e) { return sink && *sink && capture && std::find(capture->begin(), capture->end(), e) != capture->end(); };
  // buffers
  if (P.n_cap < n) {
    P.hyp.resize((size_t)n * N);
    P.n_cap = n;
  }
  const int PB = GH ? std::max(1, std::min(n, px.moe_block)) : 0;  // the fast path's MoE blocks
  if (GH) {
    if (P.mixs.size() < (size_t)n * H) P.mixs.resize((size_t)n * H);
    if (P.inj2s.size() < (size_t)n * 64) P.inj2s.resize((size_t)n * 64);
    if (P.ys.size() < (size_t)PB * H) P.ys.resize((size_t)PB * H);
  }
  if (P.sub_cap < wmax) {
    const size_t w = wmax, PW = proj_width(c);
    P.nrm.resize(w * N);
    P.lo.resize(w * c.LOW);
    P.up.resize(w * N);
    P.r.resize(w * 64);
    P.mix.resize(w * H);
    P.y.resize(w * H);
    P.inj1.resize(w * 64);
    P.inj2.resize(w * 64);
    P.proj.resize(w * PW);
    P.cv.resize(w * c.conv_dim());
    P.att.resize(w * std::max(c.NVH * c.DV, c.NQ * c.HD));
    P.e.resize(w * c.ple_dim);
    P.key.resize(w * N);
    P.val.resize(w * H);
    P.gated.resize(w * N);
    P.normed.resize(w * N);
    P.pout.resize(w * N);
    // each per-position input buffer at the widest input it takes: xa the mixers' norms (N) and the mixers' outputs (H),
    // xb the mixers' low rank (LOW), xc the PLE rows and the attention outputs
    const int ka = std::max(N, H), kc = std::max({c.ple_dim, c.NVH * c.DV, c.NQ * c.HD});
    while ((int)P.xa.size() < wmax) {
      P.xa.emplace_back();
      P.xa.back().init(ka, prec);
      P.xb.emplace_back();
      P.xb.back().init(c.LOW, prec);
      P.xc.emplace_back();
      P.xc.back().init(kc, prec);
    }
    P.sel.resize(wmax);
    P.sub_cap = wmax;
  }
  // the n-gram rows of every position, read while the first layer computes
  P.hist.resize(n + 2);
  P.hist[0] = S->ng_ctx[0];
  P.hist[1] = S->ng_ctx[1];
  for (int i = 0; i < n; i++) P.hist[i + 2] = ids[i];
  {
    const int nh = c.heads();
    std::vector<int64_t> rws((size_t)n * nh);
    for (int i = 0; i < n; i++) ng.rows(P.hist.data() + i, ids[i], rws.data() + (size_t)i * nh);
    P.rows = ngs.issue(rws.data(), n * nh);
  }
  auto t0 = clk::now();
  stage_mark(ST_EMBED);
  {
    std::vector<float> e(H);
    for (int i = 0; i < n; i++) {
      rows.row(ids[i], e.data());
      for (int s = 0; s < c.HC; s++) std::memcpy(P.hyp.data() + (size_t)i * N + (size_t)s * H, e.data(), sizeof(float) * H);
      if (i + 1 == n) std::copy(e.begin(), e.end(), emb.begin());  // the routers' `emb` of the last position (as a step leaves it)
      if (ver) std::copy(e.begin(), e.end(), ver->embs.begin() + (size_t)i * H);
    }
  }
  const int df_pf_k = (!ver && !df_taps.empty()) ? std::min(64, n) : 0, df_pf_s0 = n - df_pf_k;
  if (ver) {  // what a rollback needs: the PLE's conv state and the n-gram history at the pass's start
    if (!df_taps.empty()) df_tap_ver.assign((size_t)n * df_taps.size() * H, 0.f);
    ver->pconv0 = S->pconv;
    for (int i = 0; i < n + 2; i++) ver->hist[i] = P.hist[i];
  } else if (df_pf_k > 0) {
    df_pf_tap.assign((size_t)df_pf_k * df_taps.size() * H, 0.f);
    df_pf_n = df_pf_k;
  }
  T->embed += ms_since(t0);
  if (cancel && multi && S->pos > 0) {  // a cancel inside the span puts the fixed state back here (at 0: the empty state)
    P.snap.resize(fixed_bytes(*S));
    save_fixed(*S, P.snap.data());
  }
  core->pos = S->pos;
  Cache::CapsOff caps_off(core->cache);  // a span names the next layer's union: caps off for the pass
  if (ver) {  // names inside a verify pass (the routers read the embeddings now, before the layers)
    const float* es[TMAX];
    for (int i = 0; i < n; i++) es[i] = ver->embs.data() + (size_t)i * H;
    core->chunk_start(n, ids, es);
  }
  core->span_mode = multi;
  Cache::ChunkClock span_clock(core->cache, core->tok_clock + n - 1);  // the whole span is one token to the policy
  const Prec sp_prec = (ver && !ref && core->ns.on && n >= 2) ? Prec::I8 : prec;
  struct PrecGuard { Core* c; Prec p; ~PrecGuard() { c->o.prec = p; } } prec_guard{core, core->o.prec};
  core->o.prec = sp_prec;
  const int names = ver && ver_names >= 0 ? ver_names : po.names_for(n, multi);  // the next layer's early names (prefill.h)
  (void)names;
  MoePass moe_pass(*core, po);
  // A verify pass (n <= 8) is bound by the weights' bytes: the multi-vector kernels read each row once for every position
  // at near the one-vector kernels' speed up to 4 positions (1.04x one position's time at 2, 1.3x at 4), while the packed
  // i8mm gemm costs ~2.45x one position's time at every width (compute bound). So the packed kernels only from VER_PACK
  // positions (users of an expert), in the projections and in the MoE (tests/kernels/bench_vmulti.cpp). The same bits.
  if (ver) core->chunk_pack_affine = core->chunk_pack_shared = VER_PACK;
  const bool packed_ok = !ref && prec == Prec::I16 && !GH;
  GpuGemm* const G0 = gpu && po.gpu_frac > 0 && !GH ? gpu.get() : nullptr;
  if (gpu) gpu->set_kernel(po.gpu_kernel);
  const size_t PW = proj_width(c);
  // the n-gram history's slice of the fixed blob at position p (relative): ids p - 2, p - 1 of the history
  auto sink_ng = [&](int p) { (*sink)(S->pos + p, fixed_ng, P.hist.data() + p, 8); };
  for (int L = 0; L < NL; L++) {
    const Lw& W = lw[L];
    if (core->cache.budget_req.load(std::memory_order_relaxed) >= 0) core->cache.apply_budget();
    core->cache.lend_hold();  // (a prompt's loan: what the GPU's first use of the slab faulted back in goes back again)
    // the fast path names this layer whole at its start (its attention runs while the records are read): the names the
    // layer before gave it were mostly refused, the cache holding that layer's pinned union
    if (GH && names == 1) core->span_name(L);
    for (size_t bi = 0, s0 = 0; bi < bnd.size(); s0 = bnd[bi++]) {
      const int i0 = (int)s0, m = bnd[bi] - i0, pos0 = S->pos + i0;
      GpuGemm* const G = G0 && m >= po.gpu_min ? G0 : nullptr;
      const bool packed = packed_ok && m >= (ver ? VER_PACK : 6);  // (the same bits either way; a verify pass packs from 2, as the 35B's)
      auto hp = [&](int i) { return P.hyp.data() + (size_t)(i0 + i) * N; };
      // inputs into per-position XBufs (and the packed batch): x[i] (K values) -> xs[i], qb
      auto quant = [&](std::vector<XBuf>& xs, XQB* qb, const float* base, size_t stride, int K) {
        if (packed) qb->reserve(K, m);
        parallel_for(pool, m, [&](int i) {
          xs[i].reset(K);
          xs[i].q.prec = sp_prec;
          if (!ref) xs[i].prep(base + (size_t)i * stride, K);
          if (packed) xqb_set_from(*qb, i, xs[i].q);
        });
        if (packed) xqb_pad(*qb);
      };
      std::vector<const XQ*> xq(m);
      std::vector<const float*> xf(m);
      std::vector<float*> o1(m), o2(m), o3(m), o4(m);
      auto inputs = [&](std::vector<XBuf>& xs, const float* base, size_t stride) {
        for (int i = 0; i < m; i++) xq[i] = &xs[i].q, xf[i] = base + (size_t)i * stride;
      };
      // a set of products: the exact path (CPU, the GPU's exact share), or the fast path (the GPU's half products; a job it
      // does not take on the CPU, its quantised input prepared then)
      auto prods = [&](JobN* jb, int nj, int chunk, std::vector<XBuf>& xs, XQB* qb, const float* base, size_t stride, int K) {
        if (!GH) {
          quant(xs, qb, base, stride, K);
          run_rows_n_split(pool, G, po.gpu_frac, jb, nj, chunk, ref, &T->bytes_res, &gacct);
          return;
        }
        bool need = false;
        for (int k = 0; k < nj; k++) need |= jb[k].w->quantised() && !GH->holds(*jb[k].w);
        if (need) quant(xs, nullptr, base, stride, K);
        if (!run_rows_n_half(pool, GH, jb, nj, chunk, &T->bytes_res)) {  // the GPU did not complete: all on the CPU
          if (!need) quant(xs, nullptr, base, stride, K);
          run_rows_n(pool, jb, nj, chunk, ref, &T->bytes_res);
        }
      };
      // ---- a GatedResidual over the sub-chunk: mixed [m][H] into mixo, inj [m][64] into injo (null: the final mixer)
      auto hc_chunk = [&](const HCw& w, float* mixo, float* injo) {
        const auto th = clk::now();
        if (ver && !ref && m <= HC_MULTI) {  // a verify pass of a few positions: decode's fused mixer over all of them
          const float* hy[HC_MULTI];
          float *no[HC_MULTI], *lw_[HC_MULTI], *uo[HC_MULTI], *mo[HC_MULTI], *io[HC_MULTI];
          for (int i = 0; i < m; i++) {
            P.xa[i].q.prec = sp_prec;
            P.xb[i].q.prec = sp_prec;
            hy[i] = hp(i), no[i] = P.nrm.data() + (size_t)i * N, lw_[i] = P.lo.data() + (size_t)i * c.LOW, uo[i] = P.up.data() + (size_t)i * N;
            mo[i] = mixo + (size_t)i * H, io[i] = injo ? injo + (size_t)i * 64 : nullptr;
          }
          hc_multi(w, m, hy, no, P.xa.data(), P.xb.data(), lw_, uo, mo, injo ? io : nullptr);
          T->msg += ms_since(th);
          return;
        }
        parallel_for(pool, m, [&](int i) { hc_norm(w, hp(i), P.nrm.data() + (size_t)i * N); });
        inputs(P.xa, P.nrm.data(), N);
        for (int i = 0; i < m; i++) o1[i] = P.lo.data() + (size_t)i * c.LOW, o2[i] = P.r.data() + (size_t)i * 64;
        JobN jb[2] = {{&w.down, m, xq.data(), xf.data(), o1.data(), packed ? &P.qa : nullptr}, {&w.inj, m, nullptr, xf.data(), o2.data(), nullptr}};
        prods(jb, injo ? 2 : 1, 16, P.xa, &P.qa, P.nrm.data(), N, N);
        parallel_for(pool, m, [&](int i) { hc_lo(P.lo.data() + (size_t)i * c.LOW); });
        inputs(P.xb, P.lo.data(), c.LOW);
        for (int i = 0; i < m; i++) o1[i] = P.up.data() + (size_t)i * N;
        JobN ju = {&w.up, m, xq.data(), xf.data(), o1.data(), packed ? &P.qc : nullptr};
        prods(&ju, 1, 32, P.xb, &P.qc, P.lo.data(), c.LOW, c.LOW);
        parallel_for(pool, m, [&](int i) {
          hc_mix(P.nrm.data() + (size_t)i * N, P.up.data() + (size_t)i * N, injo ? P.r.data() + (size_t)i * 64 : nullptr, mixo + (size_t)i * H,
                 injo ? injo + (size_t)i * 64 : nullptr);
        });
        T->msg += ms_since(th);  // the hyper-connection mixers: their own stage, as in decode
      };
      auto inject = [&](const float* yv, const float* ij) {  // h_s += inj_s * y, per position
        const auto tj = clk::now();
        parallel_for(pool, m, [&](int i) {
          float* h = hp(i);
          const float* yy = yv + (size_t)i * H;
          const float* jj = ij + (size_t)i * 64;
          for (int s = 0; s < c.HC; s++)
            for (int k = 0; k < H; k++) h[(size_t)s * H + k] = __builtin_fmaf(yy[k], jj[s], h[(size_t)s * H + k]);
        });
        T->misc += ms_since(tj);
      };
      // ---- the PLE
      if (W.ple) {
        auto tp = clk::now();
        ngs.wait(*P.rows);
        const int nh = c.heads();
        parallel_for(pool, m, [&](int i) {
          for (int h = 0; h < nh; h++)
            ng_row(P.rows->data.data() + ((size_t)(i0 + i) * nh + h) * c.ng_bpr, P.e.data() + (size_t)i * c.ple_dim + (size_t)h * c.ng_dim);
        });
        inputs(P.xc, P.e.data(), c.ple_dim);
        for (int i = 0; i < m; i++) o1[i] = P.key.data() + (size_t)i * N, o2[i] = P.val.data() + (size_t)i * H;
        JobN jb[2] = {{&W.pk, m, xq.data(), xf.data(), o1.data(), packed ? &P.qa : nullptr}, {&W.pv, m, xq.data(), xf.data(), o2.data(), packed ? &P.qa : nullptr}};
        prods(jb, 2, 32, P.xc, &P.qa, P.e.data(), c.ple_dim, c.ple_dim);
        parallel_for(pool, m, [&](int i) {
          ple_gate(W, P.key.data() + (size_t)i * N, P.val.data() + (size_t)i * H, hp(i), P.gated.data() + (size_t)i * N, P.normed.data() + (size_t)i * N);
        });
        float* st = S->pconv.data();
        const int CB = 256;
        parallel_for(pool, (N + CB - 1) / CB, [&](int b) {  // channel blocks; each channel's positions in order
          for (int i = 0; i < m; i++)
            for (int ch = b * CB; ch < std::min(N, b * CB + CB); ch++)
              P.pout[(size_t)i * N + ch] = P.gated[(size_t)i * N + ch] + ple_conv(W, st, P.normed.data() + (size_t)i * N, ch, true);
        });
        parallel_for(pool, m, [&](int i) {
          float* h = hp(i);
          const float* po_ = P.pout.data() + (size_t)i * N;
          for (int k = 0; k < N; k++) h[k] = h[k] + po_[k];
        });
        if (ver) ver->ple_in.assign(P.normed.begin(), P.normed.begin() + (size_t)m * N);  // the conv's inputs (a rollback moves the state by them)
        T->misc += ms_since(tp);
        if (captured(bnd[bi])) (*sink)(S->pos + bnd[bi], fixed_ple, S->pconv.data(), S->pconv.size() * 4);
      }
      // ---- the mixer
      stage_mark(ST_NORMQ);
      hc_chunk(W.ahc, P.mix.data(), P.inj1.data());
      auto ta = clk::now();
      stage_mark(ST_ATTN_PROJ);
      inputs(P.xa, P.mix.data(), H);
      if (W.lin) {
        const int C = c.conv_dim(), ZD = c.NVH * c.DV;
        // a verify pass keeps its projections and convolved inputs per layer (a rollback replays the state from them)
        float* const PJ = ver ? ver->gp[L].data() : P.proj.data();
        float* const CV = ver ? ver->cvp[L].data() : P.cv.data();
        for (int i = 0; i < m; i++) {
          float* pr = PJ + (size_t)i * PW;
          o1[i] = pr, o2[i] = pr + C, o3[i] = pr + C + ZD, o4[i] = pr + C + ZD + c.NVH;
        }
        const XQB* pa = packed ? &P.qa : nullptr;
        JobN jb[4] = {{&W.qkv, m, xq.data(), xf.data(), o1.data(), pa}, {&W.z, m, xq.data(), xf.data(), o2.data(), pa},
                      {&W.wb, m, nullptr, xf.data(), o3.data(), nullptr}, {&W.wa, m, nullptr, xf.data(), o4.data(), nullptr}};
        prods(jb, 4, 32, P.xa, &P.qa, P.mix.data(), H, H);
        auto tb = clk::now();
        T->attn_proj += ms_between(ta, tb);
        stage_mark(ST_ATTN_CORE);
        // the state read from (cin, Sin) for the first position and written to (cout, Sout): the model state itself, or, in a
        // verify pass, the committed state read only and the second buffers written
        float* cst = S->ls[L].conv.data();
        const float* cin = cst;
        float* cout = ver ? ver->altc[L].data() : cst;
        const int CK = c.CK, CB = 256;
        parallel_for(pool, (C + CB - 1) / CB, [&](int b) {  // the convolution: channel blocks, positions in order
          for (int i = 0; i < m; i++) {
            const float* qkv = PJ + (size_t)i * PW;
            float* cv = CV + (size_t)i * C;
            for (int ch = b * CB; ch < std::min(C, b * CB + CB); ch++)
              cv[ch] = gdn::conv_channel_io(i == 0 ? cin : cout, cout, W.g.conv + (size_t)ch * CK, qkv[ch], C, CK, ch);
          }
        });
        const float* Sin = S->ls[L].S.data();
        float* Sst = ver ? ver->alts[L].data() : S->ls[L].S.data();
        // the fast path: the heads on the GPU (fp32, positions in order); else head by head on the CPU
        const bool gpu_heads = !ver && GH && GH->gdn(pool, m, c.NKH, c.NVH, c.DK, c.DV, Sst, CV, C, PJ, (int)PW, C, C + ZD, C + ZD + c.NVH, P.att.data(), ZD,
                                             W.g.A_log, W.g.dt_bias, W.g.gnorm, gd.sigmoid_gate, gd.eps);
        if (!gpu_heads)
        parallel_for(pool, c.NVH, [&](int h) {  // the heads: head by head, positions in order (gdn::head_io, as decode)
          const size_t hb = (size_t)h * c.DV * c.DK;
          for (int i = 0; i < m; i++) {
            const float* pr = PJ + (size_t)i * PW;
            gdn::head_io(gd, W.g, (i == 0 ? Sin : Sst) + hb, Sst + hb, CV + (size_t)i * C, pr + C + h * c.DV, pr[C + ZD + h], pr[C + ZD + c.NVH + h], h,
                         P.att.data() + (size_t)i * ZD + h * c.DV);
          }
        });
        auto tc = clk::now();
        T->attn_core += ms_between(tb, tc);
        px.gdn_ms += ms_between(tb, tc);
        stage_mark(ST_ATTN_OUT);
        inputs(P.xc, P.att.data(), ZD);
        for (int i = 0; i < m; i++) o1[i] = P.y.data() + (size_t)i * H;
        JobN jo = {&W.o, m, xq.data(), xf.data(), o1.data(), packed ? &P.qc : nullptr};
        prods(&jo, 1, 32, P.xc, &P.qc, P.att.data(), ZD, ZD);
        T->attn_out += ms_since(tc);
        if (captured(bnd[bi])) {
          const LState& ls = S->ls[L];
          (*sink)(S->pos + bnd[bi], fixed_off[L], ls.conv.data(), ls.conv.size() * 4);
          (*sink)(S->pos + bnd[bi], fixed_off[L] + ls.conv.size() * 4, ls.S.data(), ls.S.size() * 4);
        }
      } else {
        const int HD = c.HD, QW = 2 * c.NQ * HD, KW = c.NKV * HD;
        for (int i = 0; i < m; i++) {
          float* pr = P.proj.data() + (size_t)i * PW;
          o1[i] = pr, o2[i] = pr + QW, o3[i] = pr + QW + KW, o4[i] = pr + QW + 2 * KW;
        }
        const XQB* pa = packed ? &P.qa : nullptr;
        JobN jb[4] = {{&W.q, m, xq.data(), xf.data(), o1.data(), pa}, {&W.k, m, xq.data(), xf.data(), o2.data(), pa},
                      {&W.v, m, xq.data(), xf.data(), o3.data(), pa}, {&W.ix, m, xq.data(), xf.data(), o4.data(), pa}};
        prods(jb, 4, 32, P.xa, &P.qa, P.mix.data(), H, H);
        auto tb = clk::now();
        T->attn_proj += ms_between(ta, tb);
        stage_mark(ST_ATTN_CORE);
        if (pos0 + m > S->ctx) {
          fprintf(stderr, "context full (%d tokens)\n", S->ctx);
          abort();
        }
        const size_t IXW = (size_t)(c.IXH + 1) * c.IXD;
        auto qv = [&](int i) { return P.proj.data() + (size_t)i * PW + QW + 2 * KW + IXW; };  // q [NQ HD] then gate [NQ HD]
        parallel_for(pool, m, [&](int i) {  // keys, values, indexer keys and queries of every position
          float* pr = P.proj.data() + (size_t)i * PW;
          qsa_kv(L, pos0 + i, pr, pr + QW, pr + QW + KW, pr + QW + 2 * KW, qv(i), qv(i) + (size_t)c.NQ * HD);
        });
        {  // the blocks these positions complete (their raw keys are all in the cache now)
          std::vector<int> blocks;
          for (int i = 0; i < m; i++)
            if ((pos0 + i + 1) % c.ratio == 0) blocks.push_back((pos0 + i) / c.ratio);
          parallel_for(pool, (int)blocks.size(), [&](int k) { pool_key(L, blocks[k]); });
        }
        parallel_for(pool, m, [&](int i) { qsa_select(L, pos0 + i, P.proj.data() + (size_t)i * PW + QW + 2 * KW, P.sel[i], false); });
        bool gpu_attn = false;
        if (GH && S->ls[L].K) {  // the fast path: every position's heads on the GPU over its selected keys, then the gates
          std::vector<const float*> qq(m);
          std::vector<const std::vector<int>*> ss(m);
          std::vector<float*> oo(m);
          for (int i = 0; i < m; i++) qq[i] = qv(i), ss[i] = &P.sel[i], oo[i] = P.att.data() + (size_t)i * c.NQ * HD;
          gpu_attn = GH->attn(pool, S->ls[L].K, S->ls[L].V, S->ctx, HD, c.NQ, c.NKV, m, qq.data(), ss.data(), oo.data());
          if (gpu_attn)
            parallel_for(pool, m, [&](int i) {
              const float* gt = qv(i) + (size_t)c.NQ * HD;
              float* o = P.att.data() + (size_t)i * c.NQ * HD;
              for (int k = 0; k < c.NQ * HD; k++) o[k] *= sigm(gt[k]);
            });
        }
        if (!gpu_attn)
          parallel_for(pool, m * c.NQ, [&](int j) {
            const int i = j / c.NQ, h = j % c.NQ;
            qsa_head(L, h, qv(i) + (size_t)h * HD, qv(i) + (size_t)c.NQ * HD + (size_t)h * HD, P.sel[i], P.att.data() + (size_t)i * c.NQ * HD + (size_t)h * HD);
          });
        auto tc = clk::now();
        T->attn_core += ms_between(tb, tc);
        px.qsa_ms += ms_between(tb, tc);
        stage_mark(ST_ATTN_OUT);
        inputs(P.xc, P.att.data(), c.NQ * HD);
        for (int i = 0; i < m; i++) o1[i] = P.y.data() + (size_t)i * H;
        JobN jo = {&W.o, m, xq.data(), xf.data(), o1.data(), packed ? &P.qc : nullptr};
        prods(&jo, 1, 32, P.xc, &P.qc, P.att.data(), c.NQ * HD, c.NQ * HD);
        T->attn_out += ms_since(tc);
      }
      inject(P.y.data(), P.inj1.data());
      // ---- the MoE
      if (GH) {  // the fast path: the MoE inputs of every position kept; the experts below, over MoE blocks, after the sub-chunks
        hc_chunk(W.mhc, P.mixs.data() + (size_t)i0 * H, P.inj2s.data() + (size_t)i0 * 64);
        if (L == 0 && captured(bnd[bi])) sink_ng(bnd[bi]);
        continue;
      }
      hc_chunk(W.mhc, P.mix.data(), P.inj2.data());
      std::vector<const float*> xm(m);
      std::vector<float*> ym(m);
      for (int i = 0; i < m; i++) xm[i] = P.mix.data() + (size_t)i * H, ym[i] = P.y.data() + (size_t)i * H;
      core->moe_gpu = gpu && po.gpu_experts > 0 && m >= po.gpu_min ? gpu.get() : nullptr;  // the experts' share
      core->moe_gpu_frac = po.gpu_experts;
      if (bi == 0 && names && L + 1 < NL) {  // named inside moe_chunk, behind this layer's own reads
        core->span_next = L + 1;
        core->span_next_router = names == 2;
      }
      if (ver && ver_ra) {  // the pass's run-ahead reads these (Flash::run_ahead_multi)
        ngs.wait(*P.rows);
        rac_.hyp = hp(0), rac_.inj = P.inj2.data(), rac_.pos0 = pos0, rac_.n = m;
        rac_.ng = P.rows->data.data() + (size_t)i0 * c.heads() * c.ng_bpr;
      }
      core->moe_chunk(L, m, xm.data(), ym.data(), views[L], nullptr, nullptr, i0);
      rac_ = RaChunk();
      core->moe_gpu = nullptr;
      inject(P.y.data(), P.inj2.data());
      if (ver && !df_taps.empty()) {
        for (size_t ti = 0; ti < df_taps.size(); ti++)
          if (df_taps[ti] == L && L < NL - 1)
            for (int i = 0; i < m; i++)
              std::memcpy(df_tap_ver.data() + ((size_t)(i0 + i) * df_taps.size() + ti) * H, hp(i), (size_t)H * 4);
      } else if (df_pf_k > 0 && i0 + m > df_pf_s0 && L < NL - 1) {
        const int j0 = std::max(0, df_pf_s0 - i0);
        for (size_t ti = 0; ti < df_taps.size(); ti++)
          if (df_taps[ti] == L)
            for (int i = j0; i < m; i++)
              std::memcpy(df_pf_tap.data() + ((size_t)(i0 + i - df_pf_s0) * df_taps.size() + ti) * H, hp(i), (size_t)H * 4);
      }
      if (ver && L + 1 == NL) {
        hc_chunk(fin, ver->fx.data(), nullptr);  // every position's final mixer (step()'s hc_step, batched)
        for (size_t ti = 0; ti < df_taps.size(); ti++)
          if (df_taps[ti] < 0 || df_taps[ti] == NL - 1)
            for (int i = 0; i < n; i++)
              std::memcpy(df_tap_ver.data() + ((size_t)i * df_taps.size() + ti) * H, ver->fx.data() + (size_t)i * H, (size_t)H * 4);
      }
      if (L == 0 && captured(bnd[bi])) sink_ng(bnd[bi]);
    }
    if (GH) {  // the fast path's MoE: blocks of PB positions, each expert computed on the GPU for the block's positions that picked it
      for (int b0 = 0; b0 < n; b0 += PB) {
        const int pm = std::min(PB, n - b0);
        std::vector<const float*> xm(pm);
        std::vector<float*> ym(pm);
        for (int i = 0; i < pm; i++) xm[i] = P.mixs.data() + (size_t)(b0 + i) * H, ym[i] = P.ys.data() + (size_t)i * H;
        core->moe_half = GH;
        if (b0 == 0 && names && L + 1 < NL) {  // named inside moe_chunk, behind this layer's own reads
          core->span_next = L + 1;
          core->span_next_router = names == 2;
        }
        if (ver && ver_ra) {
          ngs.wait(*P.rows);
          rac_.hyp = P.hyp.data() + (size_t)b0 * N, rac_.inj = P.inj2s.data() + (size_t)b0 * 64, rac_.pos0 = S->pos + b0, rac_.n = pm;
          rac_.ng = P.rows->data.data() + (size_t)b0 * c.heads() * c.ng_bpr;
        }
        core->moe_chunk(L, pm, xm.data(), ym.data(), views[L], nullptr, nullptr, b0);
        rac_ = RaChunk();
        core->moe_half = nullptr;
        const auto tj = clk::now();
        parallel_for(pool, pm, [&](int i) {  // h_s += inj_s * y
          float* h = P.hyp.data() + (size_t)(b0 + i) * N;
          const float* yy = P.ys.data() + (size_t)i * H;
          const float* jj = P.inj2s.data() + (size_t)(b0 + i) * 64;
          for (int s = 0; s < c.HC; s++)
            for (int k = 0; k < H; k++) h[(size_t)s * H + k] = __builtin_fmaf(yy[k], jj[s], h[(size_t)s * H + k]);
        });
        T->misc += ms_since(tj);
      }
      if (ver && !df_taps.empty() && L < NL - 1) {
        for (size_t ti = 0; ti < df_taps.size(); ti++)
          if (df_taps[ti] == L)
            for (int i = 0; i < n; i++)
              std::memcpy(df_tap_ver.data() + ((size_t)i * df_taps.size() + ti) * H, P.hyp.data() + (size_t)i * N, (size_t)H * 4);
      } else if (df_pf_k > 0 && L < NL - 1) {
        for (size_t ti = 0; ti < df_taps.size(); ti++)
          if (df_taps[ti] == L)
            for (int i = 0; i < df_pf_k; i++)
              std::memcpy(df_pf_tap.data() + ((size_t)i * df_taps.size() + ti) * H, P.hyp.data() + (size_t)(df_pf_s0 + i) * N, (size_t)H * 4);
      }
      if (ver && L + 1 == NL) {
        const auto th = clk::now();
        if (!ref && n <= HC_MULTI) {
          const float* hy[HC_MULTI];
          float *no[HC_MULTI], *lw_[HC_MULTI], *uo[HC_MULTI], *mo[HC_MULTI];
          for (int i = 0; i < n; i++) {
            hy[i] = P.hyp.data() + (size_t)i * N, no[i] = P.nrm.data() + (size_t)i * N, lw_[i] = P.lo.data() + (size_t)i * c.LOW;
            uo[i] = P.up.data() + (size_t)i * N, mo[i] = ver->fx.data() + (size_t)i * H;
          }
          hc_multi(fin, n, hy, no, P.xa.data(), P.xb.data(), lw_, uo, mo, nullptr);
        } else {
          std::vector<const float*> xf_(n);
          std::vector<float*> o1_(n);
          parallel_for(pool, n, [&](int i) { hc_norm(fin, P.hyp.data() + (size_t)i * N, P.nrm.data() + (size_t)i * N); });
          for (int i = 0; i < n; i++) xf_[i] = P.nrm.data() + (size_t)i * N, o1_[i] = P.lo.data() + (size_t)i * c.LOW;
          JobN jd = {&fin.down, n, nullptr, xf_.data(), o1_.data(), nullptr};
          if (!run_rows_n_half(pool, GH, &jd, 1, 16, &T->bytes_res)) run_rows_n(pool, &jd, 1, 16, ref, &T->bytes_res);
          parallel_for(pool, n, [&](int i) { hc_lo(P.lo.data() + (size_t)i * c.LOW); });
          for (int i = 0; i < n; i++) xf_[i] = P.lo.data() + (size_t)i * c.LOW, o1_[i] = P.up.data() + (size_t)i * N;
          JobN ju = {&fin.up, n, nullptr, xf_.data(), o1_.data(), nullptr};
          if (!run_rows_n_half(pool, GH, &ju, 1, 32, &T->bytes_res)) run_rows_n(pool, &ju, 1, 32, ref, &T->bytes_res);
          parallel_for(pool, n, [&](int i) {
            hc_mix(P.nrm.data() + (size_t)i * N, P.up.data() + (size_t)i * N, nullptr, ver->fx.data() + (size_t)i * H, nullptr);
          });
        }
        T->msg += ms_since(th);
        for (size_t ti = 0; ti < df_taps.size(); ti++)
          if (df_taps[ti] < 0 || df_taps[ti] == NL - 1)
            for (int i = 0; i < n; i++)
              std::memcpy(df_tap_ver.data() + ((size_t)i * df_taps.size() + ti) * H, ver->fx.data() + (size_t)i * H, (size_t)H * 4);
      }
    }
    core->span_unname(L);  // its union pins and its names
    if (multi && progress && *progress) (*progress)(prog_base + (int)((long)n * (L + 1) / NL), prog_total, 0.0);
    if (cancel && multi && cancel->load() && L + 1 < NL) {  // stop: the fixed state back at the span's start, nothing else moved
      if (S->pos == 0) reset(*S);
      else load_fixed(*S, P.snap.data(), S->pos);
      core->span_unname(L + 1);
      core->span_mode = false;
      return false;
    }
  }
  core->span_mode = false;
  if (ver) {  // every position's logits, as step() computes them under the pass's Want
    auto th = clk::now();
    stage_mark(ST_HEAD);
    const XQ* xq[TMAX];
    const float* xf[TMAX];
    float* lo[TMAX];
    for (int i = 0; i < n; i++) {
      xf[i] = ver->fx.data() + (size_t)i * H;
      ver->xh[i].reset(H);
      ver->xh[i].prep(xf[i], H);
      xq[i] = &ver->xh[i].q;
      lo[i] = ver->lg.data() + (size_t)i * c.V;
    }
    if (fast_head && (ver->want == Want::GREEDY || (ver->want == Want::TOPK && head_topk > 0))) {
      sh.run_n(pool, xq, n, ver->want == Want::GREEDY ? 1 : head_topk, lo, ver_best, nullptr);
    } else {
      const bool pk = packed_ok && n >= VER_PACK && H % 256 == 0;
      if (pk) {
        ver->qh.reserve(H, n);
        for (int i = 0; i < n; i++) xqb_set_from(ver->qh, i, *xq[i]);
        xqb_pad(ver->qh);
      }
      JobN jh = {&head, n, xq, xf, lo, pk ? &ver->qh : nullptr};
      run_rows_n(pool, &jh, 1, 64, ref, &T->bytes_res);
      for (int i = 0; i < n; i++) ver_best[i] = -1;
    }
    T->head += ms_since(th);
  } else if (want_last) {  // the last position's logits, as step() computes them
    std::vector<float> xl(H);
    if (df_pf_k > 0) {
      bool need_fin = false;
      for (int tid : df_taps) if (tid < 0 || tid == NL - 1) need_fin = true;
      for (int p = 0; p < df_pf_k; p++) {
        if (need_fin || p + 1 == df_pf_k) hc_step(fin, P.hyp.data() + (size_t)(df_pf_s0 + p) * N, xl.data(), nullptr);
        if (need_fin)
          for (size_t ti = 0; ti < df_taps.size(); ti++)
            if (df_taps[ti] < 0 || df_taps[ti] == NL - 1)
              std::memcpy(df_pf_tap.data() + ((size_t)p * df_taps.size() + ti) * H, xl.data(), (size_t)H * 4);
      }
      std::memcpy(df_tap_step.data(), df_pf_tap.data() + (size_t)(df_pf_k - 1) * df_taps.size() * H, df_taps.size() * H * 4);
    } else {
      hc_step(fin, P.hyp.data() + (size_t)(n - 1) * N, xl.data(), nullptr);
    }
    head_step(xl.data(), Want::LAST);
  }
  if (mtp && ver) {  // the draft head: the pass's final streams and ids, fed at commit for the kept positions
    mtp->vtap.assign(P.hyp.data(), P.hyp.data() + (size_t)n * N);
    for (int i = 0; i < n; i++) mtp->vid[i] = ids[i];
    mtp->vn = n, mtp->vpos0 = S->pos;
  } else if (mtp) {  // the draft head: every position of the span (its token known) goes in
    for (int i = 0; i < n; i++) {
      mtp_feed(S->pos + i, ids[i]);
      mtp_tap(S->pos + i, P.hyp.data() + (size_t)i * N);
    }
  }
  S->ng_ctx[0] = P.hist[n];
  S->ng_ctx[1] = P.hist[n + 1];
  S->pos += n;
  core->chunk_end(n);
  n_chunks += (long)bnd.size();
  stage_mark(ST_OTHER);
  return true;
}

bool Flash::prefill(State& s0, const int32_t* ids, int n, bool want_logits, const std::vector<int>& capture, const LM::StateSink& sink,
                    PrefillStats* st, const std::atomic<bool>* cancel) {
  S = (FState*)&s0;
  // with the screened head on, the next token is greedy(): the prompt's last logits are the full head's, so their argmax
  // (lowest index on a tie) is it
  auto argmax = [&]() {
    int id = 0;
    for (int r = 1; r < c.V; r++)
      if (lgts[r] > lgts[id]) id = r;
    return id;
  };
  if (po.chunk <= 1 || (core->force && S->pos < core->force_n)) {
    const bool r = Model::prefill(s0, ids, n, want_logits, capture, sink, st, cancel);  // single steps
    if (r && fast_head && want_logits) greedy_ = argmax();
    return r;
  }
  // fast mode (approx:drop): the prompt runs the batched pass losslessly (prefill_spans turns the rule off), as the 35B's
  // prefill does: a span reads the union of its positions' experts once whatever the rule, so leaving picks out saves no
  // reads there, and the prompt's state is exact mode's
  const double be0 = T->bytes_exp, br0 = T->bytes_res;
  const Times tt0 = *T;  // the stages of this prefill (ms in all, under the decode's names)
  const long c0 = n_chunks;
  const GpuSplitAcct ga0 = gacct;
  const double me_w0 = core->moe_gpu_wait_ms, me_m0 = core->moe_gpu_macs, me_c0 = core->moe_cpu_macs;
  const uint64_t me_n0 = core->moe_gpu_sets, me_f0 = core->moe_gpu_failed;
  int spans = 0;
  // The fast path (half-precision products and experts on the GPU) in fast mode only, when the build and the device have
  // it; exact mode never takes it
  bool fast = po.fast && core->ns.on && !ref;
  if (fast && !gpu.half()) {
    bool handled = false;
    std::string e;
    if (!prefill_option("prefill_fast", "1", po, gpu, R.base, R.size, core, handled, e)) {
      fprintf(stderr, "dmeng: the fast prompt path is off (%s)\n", e.c_str());
      po.fast = false;
    }
    fast = po.fast && gpu.half();
  }
  // The scratch bounded by memory (prompt_plan, every family's rule): this model's per-position scratch is large (four
  // streams of the hidden state, 40 KB per position, and about 0.6 MB per position of a sub-chunk); the span's arrays are
  // the streams (and the fast path's MoE inputs); the cancel snapshot when the span does not start empty
  PromptBytes pb;
  pb.sub = sub_bytes_per_pos();
  pb.span = 4.0 * c.N() + (fast ? 4.0 * c.H + 4.0 * 64 : 0.0);
  pb.moe = fast ? moe_bytes_per_pos() : 0.0;
  pb.snap = cancel && S->pos > 0 ? (double)fixed_bytes(*S) : 0.0;
  pb.held = (double)span_bytes();
  const PromptPlan plan = prompt_plan(po, n, pb);
  const int chunk_eff = plan.chunk, span = plan.span;
  px.fast = fast;
  px.moe_block = plan.moe_block;
  // the prompt's transient memory from the cache (PrefillOpts::lend): the GPU's first use of its buffers before the loan
  const int64_t lent = plan.lend;
  if (lent) {
    if (fast) gpu.half()->touch();
    if (gpu) gpu->touch();
  }
  PromptLoan loan(*core, lent);
  px.gdn_ms = px.qsa_ms = 0;
  const double hs0 = gpu.half() ? gpu.half()->ms_stage : 0, hg0 = gpu.half() ? gpu.half()->ms_gpu : 0, hf0 = gpu.half() ? gpu.half()->flops : 0;
  const double mh0 = core->moe_half_ms;
  const std::vector<double> ws0(core->wait_step.begin(), core->wait_step.end());
  const int chunk_keep = po.chunk;
  po.chunk = chunk_eff;  // (span_run's sub-chunks)
  PrefillOpts o = po;
  o.span = span;
  const bool ok = prefill_spans(*core, n, capture, cancel, o, [&](int done, int m, bool last, const std::vector<int>& cap_rel) {
    if (m == 1) {
      step(s0, ids[done], last && want_logits ? Want::LAST : Want::NONE);
      n_chunks++;
      if (sink && !cap_rel.empty()) {
        std::vector<uint8_t> blob(fixed_bytes(s0));
        save_fixed(s0, blob.data());
        sink(s0.pos, 0, blob.data(), blob.size());
      }
      return true;
    }
    return span_run(ids + done, m, last && want_logits, &cap_rel, &sink, cancel, st ? &st->progress : nullptr, done, n);
  }, st, &spans);
  if (st) {
    const int done = st->positions;
    st->chunks = (int)(n_chunks - c0);
    const double np_ = std::max(1, done);
    std::ostringstream o;
    o << "{\"chunk\":" << po.chunk << ",\"chunk_asked\":" << chunk_keep << ",\"span\":" << span << ",\"span_asked\":" << po.span << ",\"spans\":" << spans << ",\"union_batches\":" << core->n_union_batches
      << ",\"mb_read\":" << st->mb_read << ",\"read_mb_per_pos\":" << st->mb_read / np_ << ",\"expert_touched_mb_per_pos\":" << (T->bytes_exp - be0) / MB / np_
      << ",\"resident_touched_mb_per_pos\":" << (T->bytes_res - br0) / MB / np_ << ",\"wait_ms\":" << st->ms_wait
      << ",\"ngram_mb\":" << ngs.n_bytes.load() / 1e6;
    {
      Times d = *T;
      d.embed -= tt0.embed, d.attn_proj -= tt0.attn_proj, d.attn_core -= tt0.attn_core, d.attn_out -= tt0.attn_out, d.depth -= tt0.depth;
      d.msg -= tt0.msg, d.router -= tt0.router, d.experts -= tt0.experts, d.wait -= tt0.wait, d.cache -= tt0.cache, d.pf -= tt0.pf;
      d.head -= tt0.head, d.misc -= tt0.misc, d.ra -= tt0.ra;
      o << ",\"stages_ms\":{" << d.stages_json(1) << "},\"attn_core_ms\":{\"gated_deltanet\":" << px.gdn_ms << ",\"qsa\":" << px.qsa_ms << "}";
    }
    o << ",\"wait_ms_by_layer\":[";
    for (size_t L = 0; L < ws0.size() && L < core->wait_step.size(); L++) o << (L ? "," : "") << (int)(core->wait_step[L] - ws0[L]);
    o << "]";
    if (fast) {
      GpuHalf* h = gpu.half();
      o << ",\"fast\":{\"moe_block\":" << px.moe_block << ",\"gpu_ms\":" << h->ms_gpu - hg0 << ",\"stage_ms\":" << h->ms_stage - hs0
        << ",\"tflop\":" << (h->flops - hf0) / 1e12 << ",\"tflops_in_gpu_time\":" << (h->flops - hf0) / 1e9 / std::max(1.0, h->ms_gpu - hg0)
        << ",\"moe_ms\":" << core->moe_half_ms - mh0 << ",\"moe_failed\":" << core->moe_half_failed << ",\"sets_failed\":" << h->failed << "}";
    }
    if (gpu && (po.gpu_frac > 0 || po.gpu_experts > 0))
      o << ",\"gpu\":{\"kernel\":\"" << (gpu->kernel() == 1 ? "matrix" : "integer") << "\",\"attn\":{\"frac\":" << po.gpu_frac
        << ",\"gmac_gpu\":" << (gacct.macs_gpu - ga0.macs_gpu) / 1e9 << ",\"gmac_cpu\":" << (gacct.macs_cpu - ga0.macs_cpu) / 1e9
        << ",\"wait_ms\":" << gacct.ms_wait - ga0.ms_wait << ",\"sets\":" << gacct.sets - ga0.sets << ",\"failed\":" << gacct.failed - ga0.failed
        << "},\"experts\":{\"frac\":" << po.gpu_experts << ",\"gmac_gpu\":" << (core->moe_gpu_macs - me_m0) / 1e9 << ",\"gmac_cpu\":" << (core->moe_cpu_macs - me_c0) / 1e9 << ",\"wait_ms\":" << core->moe_gpu_wait_ms - me_w0
        << ",\"sets\":" << core->moe_gpu_sets - me_n0 << ",\"failed\":" << core->moe_gpu_failed - me_f0 << "}}";
    // what this prefill held before the release below: the span's scratch and the GPU paths' buffers (MB)
    o << ",\"held_mb\":{\"scratch\":" << span_bytes() / MB << ",\"gpu_split\":" << (gpu ? gpu->buffer_bytes() / MB : 0.0)
      << ",\"gpu_half\":" << (gpu.half() ? gpu.half()->buffer_bytes() / MB : 0.0) << ",\"lent\":" << lent / MB << "}";
    o << "}";
    st->json = o.str();
  }
  po.chunk = chunk_keep;
  px.fast = false;
  if (po.release) {  // the span's scratch (40 KB per position for the streams alone) and the GPU's buffers go back
    sp.reset();
    if (gpu) gpu->trim();
    if (gpu.half()) gpu.half()->trim();
  }
  if (ok && fast_head && want_logits) greedy_ = argmax();
  return ok;
}

const float* Flash::final_hidden(int i) const {
  if (i < 0) return head_in.size() == (size_t)c.H ? head_in.data() : nullptr;
  return V && i < V->n ? V->fx.data() + (size_t)i * c.H : nullptr;
}

const float* Flash::dflash_tap(int i) const {
  if (df_taps.empty()) return final_hidden(i);
  if (i < 0) return df_tap_step.size() == df_taps.size() * c.H ? df_tap_step.data() : nullptr;
  return V && i < V->n && (size_t)(i + 1) * df_taps.size() * c.H <= df_tap_ver.size()
             ? df_tap_ver.data() + (size_t)i * df_taps.size() * c.H
             : nullptr;
}

int Flash::head_argmax(const float* hn, float* conf) {
  if (dh_x.cap < c.H) dh_x.init(c.H, prec);
  dh_x.prep(hn, c.H);
  dh_lg.resize(c.V);
  const int VO = mi.vocab_out > 0 ? mi.vocab_out : c.V;
  Job jh = {&head, &dh_x.q, hn, dh_lg.data()};  // the full head (the confidence needs every logit)
  run_rows(*core->pool, &jh, 1, 64, ref);
  int id = 0;
  for (int r = 1; r < VO; r++)
    if (dh_lg[r] > dh_lg[id]) id = r;
  double zs = 0;
  for (int r = 0; r < VO; r++) zs += std::exp((double)(dh_lg[r] - dh_lg[id]));
  if (conf) *conf = (float)(1.0 / zs);
  return id;
}

int Flash::head_argmax_n(const float* hns, int n, int32_t* out_ids, float* out_conf) {
  if (n <= 0) return 0;
  if (!ref && gpu_head_argmax_n(gpu, head, mi.vocab_out > 0 ? mi.vocab_out : c.V, 0.f, hns, n, out_ids, out_conf)) return n;
  if (n == 1) {
    out_ids[0] = head_argmax(hns, out_conf);
    return out_ids[0] >= 0 ? 1 : 0;
  }
  const int VO = mi.vocab_out > 0 ? mi.vocab_out : c.V;
  if (fast_head && !ref && VO == c.V) {
    static thread_local std::vector<XBuf> xbs;
    static thread_local std::vector<float> lg_buf;
    if ((int)xbs.size() < n) xbs.resize(n);
    lg_buf.assign((size_t)n * c.V, -1e30f);  // no row of an earlier call can reach the confidence below
    std::vector<const XQ*> xq(n);
    std::vector<float*> lo(n);
    for (int i = 0; i < n; i++) {
      if (xbs[i].cap < c.H) xbs[i].init(c.H, prec);
      xbs[i].reset(c.H);
      xbs[i].prep(hns + (size_t)i * c.H, c.H);
      xq[i] = &xbs[i].q;
      lo[i] = lg_buf.data() + (size_t)i * c.V;
    }
    sh.run_n(*core->pool, xq.data(), n, out_conf ? 8 : 1, lo.data(), out_ids, nullptr);
    if (out_conf) {
      for (int i = 0; i < n; i++) {
        const int best = out_ids[i];
        const float* lg = lo[i];
        const float mx = (best >= 0 && best < VO) ? lg[best] : 0.f;
        double zs = 0.0;
        for (int r = 0; r < VO; r++)
          if (lg[r] > mx - 20.0f) zs += std::exp((double)(lg[r] - mx));
        out_conf[i] = (float)(1.0 / std::max(1.0, zs));
      }
    }
    return n;
  }
  static thread_local std::vector<XBuf> xbs;
  static thread_local std::vector<float> lg_buf;
  if ((int)xbs.size() < n) xbs.resize(n);
  lg_buf.resize((size_t)n * c.V);
  std::vector<const XQ*> xq(n);
  std::vector<const float*> xf(n);
  std::vector<float*> lo(n);
  for (int i = 0; i < n; i++) {
    if (xbs[i].cap < c.H) xbs[i].init(c.H, prec);
    xbs[i].reset(c.H);
    xbs[i].prep(hns + (size_t)i * c.H, c.H);
    xq[i] = &xbs[i].q;
    xf[i] = hns + (size_t)i * c.H;
    lo[i] = lg_buf.data() + (size_t)i * c.V;
  }
  JobN jh = {&head, n, xq.data(), xf.data(), lo.data(), nullptr};
  run_rows_n(*core->pool, &jh, 1, 64, ref);
  for (int i = 0; i < n; i++) {
    const float* lg = lo[i];
    int id = 0;
    for (int r = 1; r < VO; r++)
      if (lg[r] > lg[id]) id = r;
    out_ids[i] = id;
    if (out_conf) {
      double zs = 0.0;
      for (int r = 0; r < VO; r++) zs += std::exp((double)(lg[r] - lg[id]));
      out_conf[i] = (float)(1.0 / zs);
    }
  }
  return n;
}

const float* Flash::logits_at(int i) const { return V && i >= 0 && i < V->n ? V->lg.data() + (size_t)i * c.V : nullptr; }

bool Flash::gpu_decode_on(int n) const {
  return gpu_decode >= 0 ? (gpu_decode > 0) : (c.H >= 512 && (GpuHalf::device_is_high_bw() || n >= 6));
}

bool Flash::gpu_pass(const int32_t* ids, int n, Want want, Ver* ver) {
  if (n < 1 || n > TMAX || ref || c.DK != 128 || c.DV != 128 || c.CK > 5) return false;
  if (!gpu.half()) {
    bool h = false;
    std::string e;
    if (!prefill_option("prefill_fast", "1", po, gpu, R.base, R.size, core, h, e) || !gpu.half()) return false;
  }
  GpuHalf* GH = gpu.half();
  if (!GH || !GH->dec_ready()) return false;
  static const bool gpu_prof = std::getenv("DMENG_GPU_PROFILE") != nullptr;
  const auto pt0 = clk::now();
  if (gpu_prof) GH->dec_reset_prof();
  double ple_ms = 0, qsa_ms = 0, moe_prep_ms = 0, moe_enc_ms = 0, head_ms = 0;
  const int H = c.H, N = c.N(), HC = c.HC, LOW = c.LOW, NL = c.NL, NE = c.NE;
  const int C = c.conv_dim(), ZD = c.NVH * c.DV, HD = c.HD;
  const size_t PW = proj_width(c);
  if (!dc_.ready) {
    GH->dec_const_reset();
    dc_.lw.resize(NL);
    dc_.ok = GH->dec_supports(fin.down) && GH->dec_supports(fin.up);
    for (int L = 0; L < NL; L++) {
      const Lw& W = lw[L];
      dc_.ok = dc_.ok && GH->dec_supports(W.ahc.down) && GH->dec_supports(W.ahc.inj) && GH->dec_supports(W.ahc.up) &&
               GH->dec_supports(W.mhc.down) && GH->dec_supports(W.mhc.inj) && GH->dec_supports(W.mhc.up) &&
               GH->dec_supports(W.router) && (W.shgate.kind == Weight::NONE || GH->dec_supports(W.shgate)) &&
               GH->dec_supports(W.o);
      if (W.lin) {
        dc_.ok = dc_.ok && GH->dec_supports(W.qkv) && GH->dec_supports(W.z) && GH->dec_supports(W.wb) && GH->dec_supports(W.wa);
      } else {
        dc_.ok = dc_.ok && GH->dec_supports(W.q) && GH->dec_supports(W.k) && GH->dec_supports(W.v) && GH->dec_supports(W.ix);
      }
      dc_.lw[L].ahc_nw = GH->dec_const(W.ahc.norm, (size_t)N * 4);
      dc_.lw[L].mhc_nw = GH->dec_const(W.mhc.norm, (size_t)N * 4);
      if (W.lin) {
        dc_.lw[L].g_conv = GH->dec_const(W.g.conv, (size_t)C * c.CK * 4);
        dc_.lw[L].g_A = GH->dec_const(W.g.A_log, (size_t)c.NVH * 4);
        dc_.lw[L].g_dt = GH->dec_const(W.g.dt_bias, (size_t)c.NVH * 4);
        dc_.lw[L].g_gn = GH->dec_const(W.g.gnorm, (size_t)c.DV * 4);
      } else {
        dc_.lw[L].qn = GH->dec_const(W.qn, (size_t)HD * 4);
        dc_.lw[L].kn = GH->dec_const(W.kn, (size_t)HD * 4);
        dc_.lw[L].ixqn = GH->dec_const(W.ixqn, (size_t)c.IXD * 4);
        dc_.lw[L].ixkn = GH->dec_const(W.ixkn, (size_t)c.IXD * 4);
      }
    }
    dc_.fin_nw = GH->dec_const(fin.norm, (size_t)N * 4);
    if (core->comp.loaded && !core->comp.w.empty() && core->comp.nl == NL && core->comp.d == H &&
        GH->wrap(core->comp.w.data(), core->comp.w.size() * sizeof(_Float16))) {
      const size_t mat_elems = (size_t)core->comp.inter * (size_t)H;
      bool rc_all = true;
      for (int L = 0; L < NL; L++) {
        const _Float16* wg = core->comp.w.data() + (size_t)L * 3 * mat_elems;
        dc_.lw[L].rc_g = {Weight::F16, core->comp.inter, H, nullptr, nullptr, nullptr, wg};
        dc_.lw[L].rc_u = {Weight::F16, core->comp.inter, H, nullptr, nullptr, nullptr, wg + mat_elems};
        dc_.lw[L].rc_d = {Weight::F16, H, core->comp.inter, nullptr, nullptr, nullptr, wg + 2 * mat_elems};
        rc_all = rc_all && GH->dec_supports(dc_.lw[L].rc_g, true) && GH->dec_supports(dc_.lw[L].rc_u, true) &&
                 GH->dec_supports(dc_.lw[L].rc_d, true);
      }
      dc_.rc_ok = rc_all;
    }
    dc_.ready = true;
  }
  if (!dc_.ok) return false;

  bool can_route_gpu =
      core->mi.formats.size() == 1 && core->cache.P[0].preg.empty() && core->cache.P[0].slab &&
      !(core->force && S->pos < core->force_n) && core->cache.mem != Mem::FILE &&
      views[0].rule == MoeView::SOFTMAX_TOPK_RENORM && NE <= 512 && c.K <= 16;
  Weight xg, xu, xd;  // the experts' format (its first record's matrices)
  if (can_route_gpu) {
    core->mi.formats[0].mats(core->cache.P[0].slab, xg, xu, xd);
    can_route_gpu = (xg.kind == Weight::AFF4 || xg.kind == Weight::AFF8 || xg.kind == Weight::NVFP4 || xg.kind == Weight::MXFP4) &&
                    xd.kind == xg.kind && (xu.kind == Weight::NONE || xu.kind == xg.kind) &&
                    GH->wrap(core->cache.P[0].slab, core->cache.P[0].slab_bytes);
  }
  auto fmt_id = [](Weight::Kind k) -> uint32_t {  // (gpu_half_internal.h hjob_fmt)
    return k == Weight::AFF8 ? 8u : k == Weight::AFF4_MSB2 ? 2u : k == Weight::NVFP4 ? 14u : k == Weight::NVFP4_MSB2 ? 12u
         : k == Weight::MXFP4 ? 24u : k == Weight::MXFP4_MSB2 ? 22u : 4u;
  };
  // the ranks from which fast mode runs an expert from its coarse tier (moe_chunk's rule); 0: never
  const int coarse_from = core->ns.on && core->ns.prog_fine > 0 && Weight::msb2_of(xg.kind) != xg.kind ? core->ns.prog_fine : 0;
  const bool rc_gpu_on = core->ns.on && core->comp.loaded && dc_.rc_ok;
  const int RI = rc_gpu_on ? core->comp.inter : 0;

  // the QSA layers' attention on the GPU: their part of the pass needs no result on the CPU
  static const bool qsa_env = !getenv("DMENG_QSA_GPU") || atoi(getenv("DMENG_QSA_GPU"));  // test switch
  GpuHalf::DecQsaCfg qc;
  qc.n = n, qc.NQ = c.NQ, qc.NKV = c.NKV, qc.HD = HD, qc.ROT = c.ROT, qc.IXH = c.IXH, qc.IXD = c.IXD;
  qc.budget = c.budget, qc.ratio = c.ratio, qc.pos = S->pos, qc.ctx = S->ctx, qc.ldp = (uint32_t)PW, qc.eps = c.eps;
  const bool qsa_gpu = qsa_env && S->pos + n <= S->ctx && GH->dec_qsa_ok(qc);
  if (gpu_state_ != S->uid) {
    GH->dec_state_reset();
    gpu_state_ = S->uid;
  }

  // the pass's buffers: with the routing on the GPU every layer has its own (one command buffer, read after it)
  const size_t per_layer_moe_s = can_route_gpu ? GpuHalf::dec_route_scratch(n, H, NE, c.K, c.I, c.SI, RI) : (size_t)0;
  const size_t moe_scratch_bytes = (size_t)12 << 20;
  const size_t per_layer_ws = can_route_gpu
      ? ((size_t)n * (H * 6 + (NE + 1) * 4 + c.K * 12) + (ver ? (size_t)n * (PW * 4 + C * 4) : 0) + per_layer_moe_s + 4096)
      : 0;
  const size_t rope_row = (size_t)(c.ROT / 2) * 2, rope_bytes = qsa_gpu ? (size_t)(n + qc.blocks()) * rope_row * 4 : 0;
  const size_t qsa_scratch = qsa_gpu ? qc.scratch_bytes() : 0;
  const size_t ws_bytes = (size_t)n * (N * 16 + LOW * 8 + HC * 8 + H * 16 + PW * 4 + C * 4 +
                                       (size_t)std::max(ZD, c.NQ * HD) * 2 + (NE + 1) * 4 + (size_t)c.V * 4 +
                                       df_taps.size() * (size_t)H * 4) +
                          moe_scratch_bytes + rope_bytes + qsa_scratch + (size_t)NL * per_layer_ws + (4 << 20);
  size_t min_jobs = 0, min_tiles = 0;
  if (can_route_gpu) {
    auto tl = [](size_t R) { return R / 8 + 1; };  // (at least 8 rows per tile at n <= 8)
    const size_t mu = (size_t)n * c.K, mu2 = n > 1 ? mu / 2 : 0;
    const size_t mats = 2 * (tl(LOW) + tl(HC) + tl(N)) + tl(H) + tl(NE) + 1 +
                        std::max(tl(C) + tl(ZD) + 2 * tl(c.NVH), tl(2 * c.NQ * HD) + 2 * tl(c.NKV * HD) + tl((c.IXH + 1) * c.IXD));
    const size_t moe = (mu + mu2) * (tl(c.I) + tl(H)) + tl(c.SI) + tl(RI) + 2 * tl(H) + 256;
    min_tiles = (size_t)(NL + 1) * (mats + moe) + tl(LOW) + tl(N) + tl(c.V);
    min_jobs = (size_t)(NL + 1) * (2 * (mu + mu2) + 32) + 32;
  }
  if (!GH->dec_begin_pass(ws_bytes, min_jobs, min_tiles)) return false;

  const size_t hyp_f = GH->dec_alloc((size_t)n * N * 4);
  const size_t nrm_f = GH->dec_alloc((size_t)n * N * 4);
  const size_t nrm_h = GH->dec_alloc((size_t)n * N * 2);
  const size_t lo_h = GH->dec_alloc((size_t)n * LOW * 2);
  const size_t inj_f = GH->dec_alloc((size_t)n * HC * 4);
  const size_t up_f = GH->dec_alloc((size_t)n * N * 4);
  const size_t mix_h_shared = GH->dec_alloc((size_t)n * H * 2);
  const size_t mix_f_shared = GH->dec_alloc((size_t)n * H * 4);
  const size_t blk_f = GH->dec_alloc((size_t)n * H * 4);
  const size_t bias_f = GH->dec_alloc((size_t)n * H * 4);
  const size_t qkv_f_shared = GH->dec_alloc((size_t)n * PW * 4);
  const size_t cv_f_shared = GH->dec_alloc((size_t)n * C * 4);
  const size_t att_h = GH->dec_alloc((size_t)n * (size_t)std::max(ZD, c.NQ * HD) * 2);
  const size_t rlog_f_shared = GH->dec_alloc((size_t)n * (NE + 1) * 4);
  const size_t lg_f = GH->dec_alloc((size_t)n * (size_t)c.V * 4);
  const size_t df_taps_f = !df_taps.empty() ? GH->dec_alloc((size_t)n * df_taps.size() * H * 4) : 0;
  if (qsa_gpu) {
    qc.out_h_off = att_h;
    qc.scratch_off = GH->dec_alloc(qsa_scratch), qc.scratch_end = qc.scratch_off + qsa_scratch;
    qc.rope_off = GH->dec_alloc(rope_bytes), qc.brope_off = qc.rope_off + (size_t)n * rope_row * 4;
    // the rotations of the pass's positions, then of the blocks it completes (rope's own cosines and sines)
    float* t = (float*)GH->dec_ptr(qc.rope_off);
    const int half = c.ROT / 2;
    for (int q = 0; q < n + qc.blocks(); q++, t += rope_row) {
      const int p = q < n ? S->pos + q : (S->pos / c.ratio + q - n) * c.ratio;
      for (int i = 0; i < half; i++) {
        const float ang = (float)p * rope_inv[i];
        t[i] = std::cos(ang), t[half + i] = std::sin(ang);
      }
    }
  }
  const size_t moe_s0 = GH->dec_alloc(moe_scratch_bytes), moe_s1 = moe_s0 + moe_scratch_bytes;
  std::vector<size_t> mix_h_v(NL, mix_h_shared), mix_f_v(NL, mix_f_shared), rlog_f_v(NL, rlog_f_shared), picked_f_v(NL, 0),
      qkv_f_v(NL, qkv_f_shared), cv_f_v(NL, cv_f_shared), moe_s_v(NL, moe_s0);
  if (can_route_gpu) {
    for (int L = 0; L < NL; L++) {
      mix_h_v[L] = GH->dec_alloc((size_t)n * H * 2);
      mix_f_v[L] = GH->dec_alloc((size_t)n * H * 4);
      rlog_f_v[L] = GH->dec_alloc((size_t)n * (NE + 1) * 4);
      picked_f_v[L] = GH->dec_alloc((size_t)n * c.K * 12);
      if (ver) {
        qkv_f_v[L] = GH->dec_alloc((size_t)n * PW * 4);
        cv_f_v[L] = GH->dec_alloc((size_t)n * C * 4);
      }
      moe_s_v[L] = GH->dec_alloc(per_layer_moe_s);
    }
  }

  if (mtp && !ver) { mtp_feed(S->pos, ids[0]); }
  if (ver) {
    if (!df_taps.empty()) df_tap_ver.assign((size_t)n * df_taps.size() * H, 0.f);
    ver->pconv0 = S->pconv;
    ver->hist[0] = S->ng_ctx[0];
    ver->hist[1] = S->ng_ctx[1];
    for (int i = 0; i < n; i++) ver->hist[2 + i] = ids[i];
    ver->ple_in.resize((size_t)n * N);
  }
  float* hyp_p = (float*)GH->dec_ptr(hyp_f);
  for (int i = 0; i < n; i++) {
    rows.row(ids[i], emb.data());
    if (ver) std::memcpy(ver->embs.data() + (size_t)i * H, emb.data(), (size_t)H * 4);
    for (int s = 0; s < HC; s++) std::memcpy(hyp_p + ((size_t)i * HC + s) * H, emb.data(), (size_t)H * 4);
  }
  if (!ver) core->token_start(S->pos, ids[0], emb.data());
  else {
    std::vector<const float*> embs_p(n);
    for (int i = 0; i < n; i++) embs_p[i] = ver->embs.data() + (size_t)i * H;
    core->pos = S->pos;  // (the hooks' and the pick log's position 0 of the pass)
    core->chunk_start(n, ids, embs_p.data());
  }

  static thread_local std::vector<Core::MoeGpuExp> cg_ex;
  static thread_local std::vector<GpuHalf::Exp> gh_ex;
  static thread_local std::vector<float> pw_tmp, shw_tmp, bias_tmp;
  if (core->ns.on && core->comp.loaded) bias_tmp.resize((size_t)n * H);

  bool cb_open = false;
  int prev_moe_L = -1;
  std::vector<int> gpu_routed_layers;
  auto finish_prev_moe = [&]() {
    if (prev_moe_L >= 0) {
      core->moe_chunk_gpu_finish(prev_moe_L, n, views[prev_moe_L], 0);
      prev_moe_L = -1;
    }
  };
  auto open_cb = [&]() -> bool {
    if (cb_open) return true;
    cb_open = GH->dec_cb_open();
    return cb_open;
  };
  // layers per command buffer: all of them while their experts are held; a missing one stops the pass there and what was
  // encoded behind it is encoded again, so the window halves when that was much and grows back after a clean one
  if (gpu_win_ <= 0) gpu_win_ = NL;
  int resume_L = -1;
  auto flush_cb = [&]() -> bool {
    resume_L = -1;
    if (!cb_open) return true;
    core->pool->park();
    const bool ok = GH->dec_cb_commit_wait();
    cb_open = false;
    finish_prev_moe();
    if (!ok) return false;
    if (!gpu_routed_layers.empty()) {
      const uint32_t ab = GH->dec_abort_flag();
      const int miss_L = ab ? (int)ab - 1 : -1;
      const long now_tok = core->tok_clock;
      const int steps = core->mi.steps;
      if (miss_L < 0) gpu_win_ = std::min(NL, 2 * gpu_win_);
      else if (gpu_routed_layers.back() - miss_L >= 4) gpu_win_ = std::max(4, gpu_win_ / 2);
      static thread_local std::vector<int> seen_slots;
      for (int Lr : gpu_routed_layers) {
        if (miss_L >= 0 && Lr >= miss_L) break;
        if (ver && lw[Lr].lin) {
          std::memcpy(ver->gp[Lr].data(), GH->dec_ptr(qkv_f_v[Lr]), (size_t)n * PW * 4);
          std::memcpy(ver->cvp[Lr].data(), GH->dec_ptr(cv_f_v[Lr]), (size_t)n * C * 4);
        }
        // the picks computed, the released router's weights and picks (dec_route_moe)
        const int32_t* pk_p = (const int32_t*)GH->dec_ptr(picked_f_v[Lr]);
        const float* rel_w = (const float*)(pk_p + (size_t)n * c.K);
        const int32_t* rel_pk = pk_p + (size_t)2 * n * c.K;
        if (core->pick_log)
          for (int i = 0; i < n; i++) core->log_picks(core->pos + i, Lr, rel_pk + (size_t)i * c.K);
        const ExpertFormat& F = core->mi.formats[core->mi.layer_fmt[Lr]];
        const long now_s = now_tok * steps + Lr;
        uint64_t uniq_exp = 0;
        seen_slots.clear();
        for (int i = 0; i < n; i++) {
          for (int j = 0; j < c.K; j++) {
            const int e = pk_p[(size_t)i * c.K + j];
            if (e < 0) continue;
            core->cache.st.n_pick_r[1]++;
            core->cache.st.n_hit++;
            core->cache.st.n_hit_r[1]++;
            const int sl = core->cache.slot_of(Lr, e);
            if (sl >= 0 && (!core->ns.on || core->ns.prog_fine == 0 || j < core->ns.prog_fine)) core->cache.ran_full(Lr, sl);
            if (sl >= 0 && std::find(seen_slots.begin(), seen_slots.end(), sl) == seen_slots.end()) {
              seen_slots.push_back(sl);
              core->cache.use(Lr, sl, now_tok + i, now_s);
              uniq_exp++;
            }
          }
        }
        T->bytes_exp += (double)uniq_exp * F.touched;
        if (core->hook && n == 1 && !core->chunk_named) {
          const float* mp_lr = (const float*)GH->dec_ptr(mix_f_v[Lr]);
          core->hook->before_moe(*core, Lr, mp_lr);
          static thread_local std::vector<Job> j1;
          j1.clear();
          core->hook->router_rows(*core, Lr, mp_lr, j1);
          if (!j1.empty()) {
            core->xin.prep(mp_lr, H);
            run_rows(*core->pool, j1.data(), (int)j1.size(), 16, core->o.ref, &T->bytes_res);
          }
          core->hook->after_router(*core, Lr);
          core->hook->after_moe(*core, Lr, rel_pk, rel_w);
          core->hook->release(*core, Lr);
        } else if (core->hook && n >= 2) {  // a verify pass: its inputs for Core::chunk_commit, its names given back
          if (core->chunk_xn != n) {
            core->chunk_xn = n;
            core->chunk_x.resize((size_t)steps * n * H);
          }
          std::memcpy(core->chunk_x.data() + (size_t)Lr * n * H, GH->dec_ptr(mix_f_v[Lr]), (size_t)n * H * 4);
          if (core->chunk_named) {
            core->hook->chunk_after_moe(*core, Lr, n, rel_pk);
            core->hook->chunk_release(*core, Lr, n);
          }
        }
      }
      gpu_routed_layers.clear();
      if (miss_L >= 0) {
        if (ver && lw[miss_L].lin) {
          std::memcpy(ver->gp[miss_L].data(), GH->dec_ptr(qkv_f_v[miss_L]), (size_t)n * PW * 4);
          std::memcpy(ver->cvp[miss_L].data(), GH->dec_ptr(cv_f_v[miss_L]), (size_t)n * C * 4);
        }
        const float* mix_p = (const float*)GH->dec_ptr(mix_f_v[miss_L]);
        float* rlog_p = (float*)GH->dec_ptr(rlog_f_v[miss_L]);
        if (lw[miss_L].shgate.kind == Weight::NONE)
          for (int i = 0; i < n; i++) rlog_p[(size_t)i * (NE + 1) + NE] = 0.f;
        const float* xm[TMAX];
        for (int i = 0; i < n; i++) xm[i] = mix_p + (size_t)i * H;
        bool has_bias = false;
        const auto t_mp = clk::now();
        if (!core->moe_chunk_gpu_prepare(miss_L, n, rlog_p, xm, views[miss_L], cg_ex, pw_tmp, shw_tmp,
                                         (!rc_gpu_on && !bias_tmp.empty()) ? bias_tmp.data() : nullptr, has_bias, 0))
          return false;
        if (has_bias) std::memcpy(GH->dec_ptr(bias_f), bias_tmp.data(), (size_t)n * H * 4);
        if (gpu_prof) moe_prep_ms += ms_since(t_mp);
        gh_ex.resize(cg_ex.size());
        std::vector<const GpuHalf::Exp*> ep(cg_ex.size());
        for (size_t q = 0; q < cg_ex.size(); q++) {
          gh_ex[q].gate = cg_ex[q].gate;
          gh_ex[q].up = cg_ex[q].up;
          gh_ex[q].down = cg_ex[q].down;
          gh_ex[q].pos = cg_ex[q].pos;
          gh_ex[q].row = cg_ex[q].row;
          ep[q] = &gh_ex[q];
        }
        if (!open_cb()) { core->moe_chunk_gpu_finish(miss_L, n, views[miss_L], 0); return false; }
        const MoeView& mv = views[miss_L];
        const auto t_me = clk::now();
        if (!GH->dec_moe(n, H, c.K, c.I, c.SI, (int)mv.act, mv.gate_cap, mv.up_cap, mix_h_v[miss_L], ep.data(), (int)ep.size(),
                         mv.shared ? mv.sh_gate : nullptr, mv.shared ? mv.sh_up : nullptr, mv.shared ? mv.sh_down : nullptr,
                         pw_tmp.data(), shw_tmp.data(), blk_f, moe_s0, moe_s1,
                         rc_gpu_on ? &dc_.lw[miss_L].rc_g : nullptr, rc_gpu_on ? &dc_.lw[miss_L].rc_u : nullptr,
                         rc_gpu_on ? &dc_.lw[miss_L].rc_d : nullptr, rc_gpu_on ? core->comp.inter : 0)) {
          GH->dec_cb_commit_wait();
          cb_open = false;
          core->moe_chunk_gpu_finish(miss_L, n, mv, 0);
          return false;
        }
        if (gpu_prof) moe_enc_ms += ms_since(t_me);
        prev_moe_L = miss_L;
        GH->dec_barrier();
        GH->dec_hc_add(n, HC, H, hyp_f, blk_f, H, inj_f, has_bias ? bias_f : ~(size_t)0);
        GH->dec_barrier();
        for (size_t ti = 0; ti < df_taps.size(); ti++)  // the aborted pass's tap of this layer predates its experts
          if (df_taps[ti] == miss_L && miss_L < NL - 1)
            GH->dec_copy_tap(n, H, N, (int)df_taps.size(), (int)ti, hyp_f, df_taps_f);
        resume_L = miss_L;
      }
    }
    return true;
  };

  for (int L = 0; ;) {
    while (L < NL) {
      const Lw& W = lw[L];
    const size_t mix_h = mix_h_v[L], mix_f = mix_f_v[L], rlog_f = rlog_f_v[L], qkv_f = qkv_f_v[L], cv_f = cv_f_v[L];
    if (W.ple) {
      const auto t_ple = clk::now();
      if (!flush_cb()) return false;
      if (resume_L >= 0) { L = resume_L + 1; resume_L = -1; continue; }
      std::vector<decltype(ngs.issue(nullptr, 0))> bngs(n);
      for (int i = 0; i < n; i++) {
        int32_t h2[2] = {i >= 2 ? ids[i - 2] : (i == 1 ? S->ng_ctx[1] : S->ng_ctx[0]),
                         i >= 1 ? ids[i - 1] : S->ng_ctx[1]};
        int64_t rr[64];
        ng.rows(h2, ids[i], rr);
        bngs[i] = ngs.issue(rr, c.heads());
      }
      for (int i = 0; i < n; i++) {
        ngs.wait(*bngs[i]);
        float* hp = hyp_p + (size_t)i * N;
        if (ver) std::memcpy(ver->ple_in.data() + (size_t)i * N, hp, (size_t)N * 4);
        ple_step(L, hp, ple_out.data(), true, bngs[i]->data.data());
        for (int j = 0; j < N; j++) hp[j] += ple_out[j];
      }
      if (gpu_prof) ple_ms += ms_since(t_ple);
    }
    if (!open_cb()) return false;
    GH->dec_hc_norm(n, HC, H, c.eps, hyp_f, dc_.lw[L].ahc_nw, nrm_f, nrm_h);
    GH->dec_barrier();
    GH->dec_mat(W.ahc.down, LOW, n, nrm_h, lo_h, LOW, true, GpuHalf::POST_HC_LO, (float)HC);
    GH->dec_mat(W.ahc.inj, HC, n, nrm_h, inj_f, HC, true, GpuHalf::POST_HC_INJ, (float)HC);
    GH->dec_barrier();
    GH->dec_mat(W.ahc.up, N, n, lo_h, up_f, N);
    GH->dec_barrier();
    GH->dec_hc_mix(n, HC, H, nrm_f, up_f, N, mix_h, ~(size_t)0);
    GH->dec_barrier();

    if (W.lin) {
      GH->dec_mat(W.qkv, C, n, mix_h, qkv_f, (uint32_t)PW);
      GH->dec_mat(W.z, ZD, n, mix_h, qkv_f + (size_t)C * 4, (uint32_t)PW);
      GH->dec_mat(W.wb, c.NVH, n, mix_h, qkv_f + (size_t)(C + ZD) * 4, (uint32_t)PW);
      GH->dec_mat(W.wa, c.NVH, n, mix_h, qkv_f + (size_t)(C + ZD + c.NVH) * 4, (uint32_t)PW);
      GH->dec_barrier();
      void* cin = S->ls[L].conv.data();
      void* cout = ver ? ver->altc[L].data() : cin;
      void* sin = S->ls[L].S.data();
      void* sout = ver ? ver->alts[L].data() : sin;
      GH->dec_gdn_conv(n, C, c.CK, cin, cout, S->ls[L].conv.size() * 4, qkv_f, (uint32_t)PW, dc_.lw[L].g_conv, cv_f);
      GH->dec_barrier();
      GH->dec_gdn(n, c.NKH, c.NVH, C, (uint32_t)PW, (uint32_t)C, (uint32_t)(C + ZD), (uint32_t)(C + ZD + c.NVH), (uint32_t)ZD,
                  c.sigmoid_gate, c.eps, sin, sout, S->ls[L].S.size() * 4, cv_f, qkv_f, att_h, dc_.lw[L].g_A, dc_.lw[L].g_dt,
                  dc_.lw[L].g_gn);
      GH->dec_barrier();
      GH->dec_mat(W.o, H, n, att_h, blk_f, H);
      GH->dec_barrier();
      GH->dec_hc_add(n, HC, H, hyp_f, blk_f, H, inj_f);
    } else {
      GH->dec_mat(W.q, 2 * c.NQ * HD, n, mix_h, qkv_f, (uint32_t)PW);
      GH->dec_mat(W.k, c.NKV * HD, n, mix_h, qkv_f + (size_t)2 * c.NQ * HD * 4, (uint32_t)PW);
      GH->dec_mat(W.v, c.NKV * HD, n, mix_h, qkv_f + (size_t)(2 * c.NQ + c.NKV) * HD * 4, (uint32_t)PW);
      GH->dec_mat(W.ix, (c.IXH + 1) * c.IXD, n, mix_h, qkv_f + (size_t)(2 * c.NQ + 2 * c.NKV) * HD * 4, (uint32_t)PW);
      bool on_gpu = false;
      if (qsa_gpu) {
        const LState& st = S->ls[L];
        qc.K = st.K, qc.V = st.V, qc.ixk = st.ixk, qc.ixp = st.ixp, qc.pj_off = qkv_f;
        qc.qn_coff = dc_.lw[L].qn, qc.kn_coff = dc_.lw[L].kn, qc.ixqn_coff = dc_.lw[L].ixqn, qc.ixkn_coff = dc_.lw[L].ixkn;
        on_gpu = GH->dec_qsa(qc);
      }
      if (!on_gpu) {
        if (!flush_cb()) return false;
        if (resume_L >= 0) { L = resume_L + 1; resume_L = -1; continue; }
        const auto t_qsa = clk::now();
        float* qkv_p = (float*)GH->dec_ptr(qkv_f);
        _Float16* att_hp = (_Float16*)GH->dec_ptr(att_h);
        const int qd = c.NQ * HD;
        std::vector<float> qtmp(qd), gtmp(qd), atmp(qd);
        for (int i = 0; i < n; i++) {
          const int pos = S->pos + i;
          float* qp = qkv_p + (size_t)i * PW;
          const float* kp = qp + 2 * qd;
          const float* vp = kp + c.NKV * HD;
          float* ixq = (float*)(vp + c.NKV * HD);
          qsa_kv(L, pos, qp, kp, vp, ixq, qtmp.data(), gtmp.data());
          if ((pos + 1) % c.ratio == 0) pool_key(L, pos / c.ratio);
          qsa_select(L, pos, ixq, sel_, true);
          parallel_for(*core->pool, c.NQ, [&](int h) {
            qsa_head(L, h, qtmp.data() + (size_t)h * HD, gtmp.data() + (size_t)h * HD, sel_, atmp.data() + (size_t)h * HD);
          });
          _Float16* dst = att_hp + (size_t)i * qd;
          for (int k = 0; k < qd; k++) dst[k] = (_Float16)atmp[k];
        }
        if (gpu_prof) qsa_ms += ms_since(t_qsa);
        if (!open_cb()) return false;
      }
      GH->dec_mat(W.o, H, n, att_h, blk_f, H);
      GH->dec_barrier();
      GH->dec_hc_add(n, HC, H, hyp_f, blk_f, H, inj_f);
    }

    GH->dec_barrier();
    GH->dec_hc_norm(n, HC, H, c.eps, hyp_f, dc_.lw[L].mhc_nw, nrm_f, nrm_h);
    GH->dec_barrier();
    GH->dec_mat(W.mhc.down, LOW, n, nrm_h, lo_h, LOW, true, GpuHalf::POST_HC_LO, (float)HC);
    GH->dec_mat(W.mhc.inj, HC, n, nrm_h, inj_f, HC, true, GpuHalf::POST_HC_INJ, (float)HC);
    GH->dec_barrier();
    GH->dec_mat(W.mhc.up, N, n, lo_h, up_f, N);
    GH->dec_barrier();
    GH->dec_hc_mix(n, HC, H, nrm_f, up_f, N, mix_h, mix_f);
    GH->dec_barrier();
    GH->dec_mat(W.router, NE, n, mix_h, rlog_f, NE + 1);
    if (W.shgate.kind != Weight::NONE) GH->dec_mat(W.shgate, 1, n, mix_h, rlog_f + (size_t)NE * 4, NE + 1);
    const MoeView& mv = views[L];
    if (can_route_gpu) {
      if (gpu_routed_layers.empty()) {  // (these give slots away: not while the open command buffer reads some)
        if (core->cache.budget_req.load(std::memory_order_relaxed) >= 0) core->cache.apply_budget();
        if (!core->cache.floor_keys.empty()) core->cache.expire_floors();
        if (core->cache.tier_due()) core->cache.tier_step();
      }
      static thread_local std::vector<int32_t> slot_tab;
      slot_tab.resize(NE);
      const SlotPool& P = core->cache.P[0];
      const bool tiers = core->cache.two_plane && core->cache.tp_layer[L];
      for (int e = 0; e < NE; e++) {
        const int sl = core->cache.slot_of(L, e);
        slot_tab[e] = (sl >= 0 && sl < P.n && core->cache.ready(L, sl)) ? sl : -1;
        if (tiers && slot_tab[e] >= 0 && core->cache.tp_tier[0][sl] != 2) slot_tab[e] |= GpuHalf::SLOT_COARSE;
      }
      const ExpertFormat& EF = core->mi.formats[core->mi.layer_fmt[L]];
      const bool do_sticky = core->ns.on && core->ns.sticky_beta > 0;
      const float sscale = !core->ns.sticky_depth ? 1.0f :
          (L < NL / 4 ? 0.70f : L < NL / 2 ? 0.85f : L < (3 * NL) / 4 ? 1.35f : 1.00f);
      const double ds = !core->ns.sticky_depth ? 1.0 :
          ((double)L / NL < 0.25 ? 0.5 : (double)L / NL < 0.50 ? 1.0 : (double)L / NL < 0.75 ? 1.5 : 1.0);
      const float tau_L = core->ns.dynk_thr > 0 ? (float)std::min(0.995, core->ns.dynk_thr / std::max(0.5, ds)) : 0.f;
      GpuHalf::DecRouteCfg rc_cfg{};
      rc_cfg.layer = L; rc_cfg.W = n; rc_cfg.H = H; rc_cfg.NE = NE; rc_cfg.K = c.K; rc_cfg.I = c.I; rc_cfg.SI = c.SI;
      rc_cfg.RI = RI;
      rc_cfg.act = (int)mv.act;
      rc_cfg.k_base = (core->ns.k1 > 0 && core->ns.k1 < c.K) ? core->ns.k1 : c.K;
      rc_cfg.renorm = mv.renorm;
      rc_cfg.sh_scalar_gate = (W.shgate.kind != Weight::NONE);
      rc_cfg.approx_on = core->ns.on;
      rc_cfg.sticky_on = do_sticky;
      rc_cfg.sticky_unbiasw = do_sticky && core->ns.sticky_unbiasw != 0;
      rc_cfg.bdrop = core->ns.on && core->ns.bdrop;
      rc_cfg.gcap = mv.gate_cap; rc_cfg.ucap = mv.up_cap;
      rc_cfg.bL = do_sticky ? (float)(core->ns.sticky_beta * sscale) : 0.f;
      rc_cfg.tau_L = tau_L;
      rc_cfg.read_w = (float)core->ns.read_w;
      rc_cfg.read_mass = (float)core->ns.read_mass;
      rc_cfg.gate_thr = (float)core->ns.gate_thr;
      rc_cfg.gate_keep = std::max(1, core->ns.prog_fine);
      rc_cfg.exp_fmt = fmt_id(xg.kind);
      rc_cfg.exp_fmt_coarse = fmt_id(Weight::msb2_of(xg.kind));
      rc_cfg.prog_fine = coarse_from;
      rc_cfg.exp_gmul = xg.gmul;
      rc_cfg.slab_base = P.slab; rc_cfg.slab_bytes = P.slab_bytes; rc_cfg.rec_bytes = P.rec;
      rc_cfg.gu_c = EF.gu_c; rc_cfg.gu_s = EF.gu_s; rc_cfg.gu_b = EF.gu_b;
      rc_cfg.up_c = EF.up_c; rc_cfg.up_s = EF.up_s; rc_cfg.up_b = EF.up_b;
      rc_cfg.dn_c = EF.dn_c; rc_cfg.dn_s = EF.dn_s; rc_cfg.dn_b = EF.dn_b;
      rc_cfg.fused_gu = (xu.kind == Weight::NONE);
      rc_cfg.slot_tab = slot_tab.data();
      rc_cfg.rlog_f_off = rlog_f; rc_cfg.x_h_off = mix_h; rc_cfg.y_f_off = blk_f;
      rc_cfg.picked_out_off = picked_f_v[L];
      rc_cfg.scratch_off = moe_s_v[L]; rc_cfg.scratch_end = moe_s_v[L] + per_layer_moe_s;
      rc_cfg.sg = mv.shared ? mv.sh_gate : nullptr;
      rc_cfg.su = mv.shared ? mv.sh_up : nullptr;
      rc_cfg.sd = mv.shared ? mv.sh_down : nullptr;
      rc_cfg.rc_g = rc_gpu_on ? &dc_.lw[L].rc_g : nullptr;
      rc_cfg.rc_u = rc_gpu_on ? &dc_.lw[L].rc_u : nullptr;
      rc_cfg.rc_d = rc_gpu_on ? &dc_.lw[L].rc_d : nullptr;
      GH->dec_barrier();
      if (GH->dec_route_moe(rc_cfg)) {
        gpu_routed_layers.push_back(L);
        GH->dec_barrier();
        GH->dec_hc_add(n, HC, H, hyp_f, blk_f, H, inj_f, ~(size_t)0);
        GH->dec_barrier();
        for (size_t ti = 0; ti < df_taps.size(); ti++)
          if (df_taps[ti] == L && L < NL - 1)
            GH->dec_copy_tap(n, H, N, (int)df_taps.size(), (int)ti, hyp_f, df_taps_f);
        if ((int)gpu_routed_layers.size() >= gpu_win_ && L < NL - 1 && !flush_cb()) return false;
        if (resume_L >= 0) { L = resume_L + 1; resume_L = -1; continue; }
        L++;
        continue;
      }
    }
    if (!flush_cb()) return false;
    if (resume_L >= 0) { L = resume_L + 1; resume_L = -1; continue; }
    if (!df_taps.empty()) {
      const float* tp = (const float*)GH->dec_ptr(df_taps_f);
      if (ver) std::memcpy(df_tap_ver.data(), tp, (size_t)n * df_taps.size() * H * 4);
      else std::memcpy(df_tap_step.data(), tp, df_taps.size() * H * 4);
    }

    if (ver && W.lin) {
      std::memcpy(ver->gp[L].data(), GH->dec_ptr(qkv_f), (size_t)n * PW * 4);
      std::memcpy(ver->cvp[L].data(), GH->dec_ptr(cv_f), (size_t)n * C * 4);
    }
    const float* mix_p = (const float*)GH->dec_ptr(mix_f);
    float* rlog_p = (float*)GH->dec_ptr(rlog_f);
    if (W.shgate.kind == Weight::NONE)
      for (int i = 0; i < n; i++) rlog_p[(size_t)i * (NE + 1) + NE] = 0.f;
    const float* xm[TMAX];
    for (int i = 0; i < n; i++) xm[i] = mix_p + (size_t)i * H;
    bool has_bias = false;
    const auto t_mp = clk::now();
    if (!core->moe_chunk_gpu_prepare(L, n, rlog_p, xm, views[L], cg_ex, pw_tmp, shw_tmp,
                                     (!rc_gpu_on && !bias_tmp.empty()) ? bias_tmp.data() : nullptr, has_bias, 0)) {
      return false;
    }
    if (has_bias) std::memcpy(GH->dec_ptr(bias_f), bias_tmp.data(), (size_t)n * H * 4);
    if (gpu_prof) moe_prep_ms += ms_since(t_mp);
    gh_ex.resize(cg_ex.size());
    std::vector<const GpuHalf::Exp*> ep(cg_ex.size());
    for (size_t q = 0; q < cg_ex.size(); q++) {
      gh_ex[q].gate = cg_ex[q].gate;
      gh_ex[q].up = cg_ex[q].up;
      gh_ex[q].down = cg_ex[q].down;
      gh_ex[q].pos = cg_ex[q].pos;
      gh_ex[q].row = cg_ex[q].row;
      ep[q] = &gh_ex[q];
    }
    if (!open_cb()) { core->moe_chunk_gpu_finish(L, n, views[L], 0); return false; }
    const auto t_me = clk::now();
    if (!GH->dec_moe(n, H, c.K, c.I, c.SI, (int)mv.act, mv.gate_cap, mv.up_cap, mix_h, ep.data(), (int)ep.size(),
                     mv.shared ? mv.sh_gate : nullptr, mv.shared ? mv.sh_up : nullptr, mv.shared ? mv.sh_down : nullptr,
                     pw_tmp.data(), shw_tmp.data(), blk_f, moe_s0, moe_s1,
                     rc_gpu_on ? &dc_.lw[L].rc_g : nullptr, rc_gpu_on ? &dc_.lw[L].rc_u : nullptr,
                     rc_gpu_on ? &dc_.lw[L].rc_d : nullptr, rc_gpu_on ? core->comp.inter : 0)) {
      flush_cb();
      core->moe_chunk_gpu_finish(L, n, mv, 0);
      return false;
    }
    if (gpu_prof) moe_enc_ms += ms_since(t_me);
    prev_moe_L = L;
    GH->dec_barrier();
    GH->dec_hc_add(n, HC, H, hyp_f, blk_f, H, inj_f, has_bias ? bias_f : ~(size_t)0);
    GH->dec_barrier();

    for (size_t ti = 0; ti < df_taps.size(); ti++)
      if (df_taps[ti] == L && L < NL - 1)
        GH->dec_copy_tap(n, H, N, (int)df_taps.size(), (int)ti, hyp_f, df_taps_f);
      if (resume_L >= 0) { L = resume_L + 1; resume_L = -1; continue; }
      L++;
    }

    const bool use_sh = want != Want::NONE && fast_head && (n == 1 || !GH->dec_supports(head)) &&
                        (want == Want::GREEDY || (want == Want::TOPK && head_topk > 0));
    const bool gpu_head_ok = want != Want::NONE && !use_sh && GH->dec_supports(head);
    if (want != Want::NONE) {
      if (!open_cb()) return false;
      GH->dec_hc_norm(n, HC, H, c.eps, hyp_f, dc_.fin_nw, nrm_f, nrm_h);
      GH->dec_barrier();
      GH->dec_mat(fin.down, LOW, n, nrm_h, lo_h, LOW, true, GpuHalf::POST_HC_LO, (float)HC);
      GH->dec_barrier();
      GH->dec_mat(fin.up, N, n, lo_h, up_f, N);
      GH->dec_barrier();
      GH->dec_hc_mix(n, HC, H, nrm_f, up_f, N, mix_h_shared, mix_f_shared);
      if (gpu_head_ok) {
        GH->dec_barrier();
        GH->dec_mat(head, c.V, n, mix_h_shared, lg_f, c.V);
      }
    }
    if (!flush_cb()) return false;
    if (resume_L >= 0) { L = resume_L + 1; resume_L = -1; continue; }
    if (!df_taps.empty()) {
      const float* tp = (const float*)GH->dec_ptr(df_taps_f);
      if (ver) std::memcpy(df_tap_ver.data(), tp, (size_t)n * df_taps.size() * H * 4);
      else std::memcpy(df_tap_step.data(), tp, df_taps.size() * H * 4);
    }

    if (want != Want::NONE) {
      const auto t_hd = clk::now();
      const float* mix_p = (const float*)GH->dec_ptr(mix_f_shared);
      if (!ver) {
        head_in.assign(mix_p, mix_p + H);
        for (size_t ti = 0; ti < df_taps.size(); ti++)
          if (df_taps[ti] < 0 || df_taps[ti] == NL - 1) std::memcpy(df_tap_step.data() + ti * H, mix_p, (size_t)H * 4);
        if (use_sh) {
          xin.prep(mix_p, H);
          greedy_ = sh.run(*core->pool, xin.q, want == Want::GREEDY ? 1 : head_topk, lgts.data());
        } else if (gpu_head_ok) {
          std::memcpy(lgts.data(), GH->dec_ptr(lg_f), (size_t)c.V * 4);
        } else {
          xin.prep(mix_p, H);
          Job jh = {&head, &xin.q, mix_p, lgts.data()};
          run_rows(*core->pool, &jh, 1, 64, ref, &T->bytes_res);
        }
      } else {
        std::memcpy(ver->fx.data(), mix_p, (size_t)n * H * 4);
        for (size_t ti = 0; ti < df_taps.size(); ti++)
          if (df_taps[ti] < 0 || df_taps[ti] == NL - 1)
            for (int i = 0; i < n; i++)
              std::memcpy(df_tap_ver.data() + ((size_t)i * df_taps.size() + ti) * H, mix_p + (size_t)i * H, (size_t)H * 4);
        if (use_sh) {
          const XQ* xq[TMAX];
          float* lo[TMAX];
          for (int i = 0; i < n; i++) {
            ver->xh[i].reset(H);
            ver->xh[i].prep(ver->fx.data() + (size_t)i * H, H);
            xq[i] = &ver->xh[i].q;
            lo[i] = ver->lg.data() + (size_t)i * c.V;
          }
          sh.run_n(*core->pool, xq, n, want == Want::GREEDY ? 1 : head_topk, lo, ver_best, nullptr);
          std::memcpy(lgts.data(), ver->lg.data() + (size_t)(n - 1) * c.V, (size_t)c.V * 4);
        } else if (gpu_head_ok) {
          const float* lgp = (const float*)GH->dec_ptr(lg_f);
          std::memcpy(ver->lg.data(), lgp, (size_t)n * c.V * 4);
          std::memcpy(lgts.data(), lgp + (size_t)(n - 1) * c.V, (size_t)c.V * 4);
          for (int i = 0; i < n; i++) ver_best[i] = -1;
        } else {
          const XQ* xq[TMAX];
          const float* xf[TMAX];
          float* lo[TMAX];
          for (int i = 0; i < n; i++) {
            xf[i] = ver->fx.data() + (size_t)i * H;
            ver->xh[i].reset(H);
            ver->xh[i].prep(xf[i], H);
            xq[i] = &ver->xh[i].q;
            lo[i] = ver->lg.data() + (size_t)i * c.V;
          }
          const bool pk = !ref && prec == Prec::I16 && n >= VER_PACK && H % 256 == 0;
          if (pk) {
            ver->qh.reserve(H, n);
            for (int i = 0; i < n; i++) xqb_set_from(ver->qh, i, *xq[i]);
            xqb_pad(ver->qh);
          }
          JobN jh = {&head, n, xq, xf, lo, pk ? &ver->qh : nullptr};
          run_rows_n(*core->pool, &jh, 1, 64, ref, &T->bytes_res);
          std::memcpy(lgts.data(), ver->lg.data() + (size_t)(n - 1) * c.V, (size_t)c.V * 4);
          for (int i = 0; i < n; i++) ver_best[i] = -1;
        }
      }
      if (gpu_prof) head_ms += ms_since(t_hd);
    }
    break;
  }

  if (mtp && ver) {
    mtp->vtap.assign(hyp_p, hyp_p + (size_t)n * N);
    for (int i = 0; i < n; i++) mtp->vid[i] = ids[i];
    mtp->vn = n, mtp->vpos0 = S->pos;
  } else if (mtp) {
    mtp_tap(S->pos, hyp_p);
  }
  S->ng_ctx[0] = ver ? ver->hist[n] : S->ng_ctx[1];
  S->ng_ctx[1] = ver ? ver->hist[n + 1] : ids[0];
  S->pos += n;
  if (ver) core->chunk_end(n);
  else core->token_end();
  if (gpu_prof) {
    fprintf(stderr,
            "[gpu_pass n=%d] total=%.2fms cbs=%ld cb_wall=%.2fms cb_gpu=%.2fms cpu_wait_gap=%.2fms "
            "ple=%.2fms qsa=%.2fms moe_prep=%.2fms moe_enc=%.2fms head=%.2fms\n",
            n, ms_since(pt0), GH->dec_cbs, GH->dec_wall_ms, GH->dec_gpu_ms,
            GH->dec_wall_ms - GH->dec_gpu_ms, ple_ms, qsa_ms, moe_prep_ms, moe_enc_ms, head_ms);
  }
  return true;
}

bool Flash::verify(State& s0, const int32_t* ids, int n, Want want) {
  S = (FState*)&s0;
  if (n < 1 || n > TMAX || (core->force && S->pos < core->force_n) || S->pos + n > S->ctx) return false;
  greedy_ = -1;
  const int H = c.H, C = c.conv_dim();
  const size_t PW = proj_width(c);
  if (!V) {
    V = std::make_shared<Ver>();
    Ver& W8 = *V;
    W8.altc.resize(c.NL);
    W8.alts.resize(c.NL);
    W8.gp.resize(c.NL);
    W8.cvp.resize(c.NL);
    for (int L = 0; L < c.NL; L++)
      if (lw[L].lin) {
        W8.gp[L].resize((size_t)TMAX * PW);
        W8.cvp[L].resize((size_t)TMAX * C);
      }
    W8.embs.resize((size_t)TMAX * H);
    W8.fx.resize((size_t)TMAX * H);
    W8.lg.resize((size_t)TMAX * c.V);
    W8.xh.resize(TMAX);
    for (auto& x : W8.xh) x.init(H, prec);
  }
  Ver& W8 = *V;
  for (int L = 0; L < c.NL; L++)  // B at the state's sizes
    if (lw[L].lin) {
      if (W8.altc[L].size() != S->ls[L].conv.size()) W8.altc[L].resize(S->ls[L].conv.size());
      if (W8.alts[L].size() != S->ls[L].S.size()) W8.alts[L].resize(S->ls[L].S.size());
    }
  W8.want = want;
  W8.pos0 = S->pos;
  if (gpu_decode_on(n) && !ref && gpu_pass(ids, n, want, &W8)) {
    W8.n = n;
    W8.live = true;
    W8.steps++;
    W8.positions += n;
    return true;
  }
  const bool prev_fast = px.fast;
  const int prev_mb = px.moe_block;
  px.fast = false;
  px.moe_block = n;
  span_run(ids, n, false, nullptr, nullptr, nullptr, nullptr, 0, n, &W8);
  px.fast = prev_fast;
  px.moe_block = prev_mb;
  W8.n = n;
  W8.live = true;
  W8.steps++;
  W8.positions += n;
  return true;
}

void Flash::commit(State& s0, int a) {
  S = (FState*)&s0;
  if (!V || !V->live) return;
  Ver& W8 = *V;
  W8.live = false;
  const int n = W8.n, H = c.H, N = c.N(), C = c.conv_dim(), ZD = c.NVH * c.DV, CK = c.CK;
  const size_t PW = proj_width(c);
  a = std::max(1, std::min(a, n));
  Pool& pool = *core->pool;
  auto t0 = clk::now();
  for (int L = 0; L < c.NL; L++) {
    if (!lw[L].lin) continue;
    LState& St = S->ls[L];
    if (a < n) {  // B again from A for positions 0..a-1
      // the conv state after a positions: the last CK - 1 rows of [A's rows, inputs 0 .. a-1]
      const int R = CK - 1;
      float* Bc = W8.altc[L].data();
      for (int r = 0; r < R; r++) {
        const int idx = a + r;  // index into [A rows 0 .. R-1, inputs 0 ..]
        if (idx < R) std::memcpy(Bc + (size_t)r * C, St.conv.data() + (size_t)idx * C, sizeof(float) * C);
        else std::memcpy(Bc + (size_t)r * C, W8.gp[L].data() + (size_t)(idx - R) * PW, sizeof(float) * C);
      }
      const Lw& W = lw[L];
      const float* Asn = St.S.data();
      float* Bs = W8.alts[L].data();
      const float* gp = W8.gp[L].data();
      const float* cvp = W8.cvp[L].data();
      parallel_for(pool, c.NVH, [&](int h) {  // the heads again on the kept positions' inputs (state only, as decode's)
        const size_t hb = (size_t)h * c.DV * c.DK;
        for (int i = 0; i < a; i++) {
          const float* pr = gp + (size_t)i * PW;
          gdn::head_io(gd, W.g, (i == 0 ? Asn : Bs) + hb, Bs + hb, cvp + (size_t)i * C, nullptr, pr[C + ZD + h], pr[C + ZD + c.NVH + h], h, nullptr);
        }
      });
    }
    St.conv.swap(W8.altc[L]);
    St.S.swap(W8.alts[L]);
  }
  if (a < n) {
    // the PLE's conv state: the pass's start, moved by the kept positions' inputs (ple_conv's commit)
    S->pconv = W8.pconv0;
    const int PS = c.pstate();
    float* st = S->pconv.data();
    for (int i = 0; i < a; i++) {
      const float* x = W8.ple_in.data() + (size_t)i * N;
      for (int j = 0; j + 1 < PS; j++) std::memcpy(st + (size_t)j * N, st + (size_t)(j + 1) * N, sizeof(float) * N);
      std::memcpy(st + (size_t)(PS - 1) * N, x, sizeof(float) * N);
    }
    S->ng_ctx[0] = W8.hist[a];
    S->ng_ctx[1] = W8.hist[a + 1];
    S->pos = W8.pos0 + a;
    core->tok_clock -= n - a;
    std::copy(W8.embs.begin() + (size_t)(a - 1) * H, W8.embs.begin() + (size_t)a * H, emb.begin());
    W8.rollbacks++;
    W8.ms_rollback += ms_since(t0);
  }
  std::memcpy(lgts.data(), W8.lg.data() + (size_t)(a - 1) * c.V, sizeof(float) * c.V);
  greedy_ = fast_head ? ver_best[a - 1] : -1;
  if (mtp && mtp->vn) {  // the draft head: the kept positions go in (the rest were never fed)
    for (int i = 0; i < a; i++) {
      mtp_feed(mtp->vpos0 + i, mtp->vid[i]);
      mtp_tap(mtp->vpos0 + i, mtp->vtap.data() + (size_t)i * N);
    }
    mtp->vn = 0;
  }  // (the screened head's argmax of the last kept position; -1: the full head's logits)
  core->chunk_commit(a);
}

std::string Flash::verify_json() const {
  if (!V) return "{}";
  std::ostringstream o;
  o << "{\"steps\":" << V->steps << ",\"positions\":" << V->positions << ",\"rollbacks\":" << V->rollbacks << ",\"ms_rollback\":" << V->ms_rollback << "}";
  return o.str();
}


}  // namespace qwen4
}  // namespace dm
