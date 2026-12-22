// Parallel 5-layer DFlash block-diffusion drafter (DMDF1) + joint [ctx_kv, nx] attention.
#include "dmeng/dflash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "dmeng/kernels.h"
#include "dmeng/pool.h"

namespace dm {

namespace {
inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)(u >> 16);
}

void read_f16_vec(FILE* f, std::vector<float>& dst, size_t n) {
  std::vector<_Float16> tmp(n);
  if (fread(tmp.data(), 2, n, f) != n) {
    dst.clear();
    return;
  }
  dst.resize(n);
  for (size_t i = 0; i < n; i++) dst[i] = (float)tmp[i];
}

bool read_aff8(FILE* f, Pool& pool, OwnedAff8& out, int R, int K) {
  const size_t n = (size_t)R * K;
  std::vector<_Float16> tmp(n);
  if (fread(tmp.data(), 2, n, f) != n) return false;
  std::vector<uint16_t> bf(n);
  for (size_t i = 0; i < n; i++) bf[i] = f32_to_bf16((float)tmp[i]);
  out.from_bf16(pool, bf.data(), R, K);
  return true;
}
}  // namespace

int DFlashSource::bin(double p) {
  static const double lo[NB] = {0, 0.45, 0.60, 0.75, 0.88, 0.96};
  int b = 0;
  while (b + 1 < NB && p >= lo[b + 1]) b++;
  return b;
}

bool DFlashSource::load(const std::string& path, int H_model, Pool* pool, std::string& err) {
  if (!pool) return (err = "dflash: null thread pool"), false;
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return (err = "dflash: cannot open " + path), false;
  char magic[5] = {0};
  uint32_t hdr[9] = {0};
  if (fread(magic, 1, 5, f) != 5 || std::memcmp(magic, "DMDF1", 5) != 0 || fread(hdr, 4, 9, f) != 9) {
    fclose(f);
    return (err = "dflash: bad DMDF1 header in " + path), false;
  }
  n_layers = (int)hdr[0];
  n_tap = (int)hdr[1];
  H = (int)hdr[2];
  NH = (int)hdr[3];
  inter = (int)hdr[4];
  block_len = (int)hdr[5];
  n_moe = (int)hdr[6];
  n_exp = (int)hdr[7];
  flags = hdr[8];
  if (H != H_model || n_layers <= 0 || n_tap <= 0 || NH <= 0 || (H % NH) != 0 || block_len < 2) {
    fclose(f);
    return (err = "dflash: incompatible dimensions in " + path), false;
  }
  tap_ids.resize(n_tap);
  if (fread(tap_ids.data(), 4, n_tap, f) != (size_t)n_tap) {
    fclose(f);
    return (err = "dflash: truncated tap_ids"), false;
  }
  pool_ = pool;
  if (!read_aff8(f, *pool_, tap_proj_, H, H * n_tap)) {
    fclose(f);
    return (err = "dflash: truncated tap_proj"), false;
  }
  read_f16_vec(f, mask_emb_, (size_t)H);
  read_f16_vec(f, pos_emb_, (size_t)block_len * H);
  if (mask_emb_.empty() || pos_emb_.empty()) {
    fclose(f);
    return (err = "dflash: truncated embeddings"), false;
  }
  layers_.resize(n_layers);
  for (int l = 0; l < n_layers; l++) {
    Layer& L = layers_[l];
    read_f16_vec(f, L.n1, (size_t)H);
    bool ok = !L.n1.empty();
    ok = ok && read_aff8(f, *pool_, L.q, H, H);
    ok = ok && read_aff8(f, *pool_, L.k, H, H);
    ok = ok && read_aff8(f, *pool_, L.v, H, H);
    ok = ok && read_aff8(f, *pool_, L.o, H, H);
    read_f16_vec(f, L.n2, (size_t)H);
    ok = ok && !L.n2.empty();
    ok = ok && read_aff8(f, *pool_, L.g, inter, H);
    ok = ok && read_aff8(f, *pool_, L.u, inter, H);
    ok = ok && read_aff8(f, *pool_, L.d, H, inter);
    if (!ok) {
      fclose(f);
      return (err = "dflash: truncated layer " + std::to_string(l)), false;
    }
  }
  read_f16_vec(f, norm_, (size_t)H);
  if (norm_.empty()) {
    fclose(f);
    return (err = "dflash: truncated final norm"), false;
  }
  if ((flags & 1u) && n_moe > 0 && n_exp > 0) {
    if (!read_aff8(f, *pool_, union_proj_, n_moe * n_exp, H)) {
      fclose(f);
      return (err = "dflash: truncated union_proj"), false;
    }
  }
  fclose(f);
  xh_.init(H, Prec::I16);
  xtap_.init(H * n_tap, Prec::I16);
  xinter_.init(inter, Prec::I16);
  xw_.resize(block_len);
  for (auto& b : xw_) b.init(std::max(H, inter), Prec::I16);
  ctx_k_.assign(n_layers, std::vector<float>((size_t)MAX_CTX * H, 0.f));
  ctx_v_.assign(n_layers, std::vector<float>((size_t)MAX_CTX * H, 0.f));
  const int hd = H / std::max(1, NH);
  rope_half_ = hd / 2;
  rope_max_ = MAX_CTX + block_len + 8;
  rope_cos_.resize((size_t)rope_max_ * rope_half_);
  rope_sin_.resize((size_t)rope_max_ * rope_half_);
  for (int i = 0; i < rope_half_; i++) {
    const float inv = std::pow(10000.0f, -2.0f * (float)i / (float)hd);
    for (int pos = 0; pos < rope_max_; pos++) {
      const float ang = (float)pos * inv;
      rope_cos_[(size_t)pos * rope_half_ + i] = std::cos(ang);
      rope_sin_[(size_t)pos * rope_half_ + i] = std::sin(ang);
    }
  }
  const size_t wh = (size_t)block_len * H, wi = (size_t)block_len * inter;
  x_.resize(wh); nx_.resize(wh); emb_.resize(H); q_.resize(wh); kw_.resize(wh); vw_.resize(wh);
  ck_rot_.resize((size_t)MAX_CTX * H); att_.resize(wh); o_.resize(wh);
  g_.resize(wi); u_.resize(wi); d_.resize(wh);
  if ((flags & 1u) && n_moe > 0 && n_exp > 0) ulog_.resize((size_t)block_len * n_moe * n_exp);
  ctx_pos_ = 0;
#if defined(DM_METAL)
  {
    auto pack_list = [&](std::vector<Weight*>& ws) {
      ws.push_back(&tap_proj_.w);
      for (auto& L : layers_) {
        ws.push_back(&L.q.w); ws.push_back(&L.k.w); ws.push_back(&L.v.w); ws.push_back(&L.o.w);
        ws.push_back(&L.g.w); ws.push_back(&L.u.w); ws.push_back(&L.d.w);
      }
      if ((flags & 1u) && n_moe > 0 && n_exp > 0) ws.push_back(&union_proj_.w);
    };
    std::vector<Weight*> ws;
    pack_list(ws);
    size_t tot = 0;
    for (Weight* w : ws) {
      const size_t cb = (size_t)w->rows * w->cols, sb = (size_t)w->rows * (w->cols / 64) * 2;
      tot += ((cb + 63) & ~size_t(63)) + 2 * ((sb + 63) & ~size_t(63));
    }
    gpu_slab_bytes_ = (tot + 16383) & ~size_t(16383);
    if (posix_memalign((void**)&gpu_slab_, 16384, gpu_slab_bytes_) == 0 && gpu_slab_) {
      size_t off = 0;
      for (Weight* w : ws) {
        const size_t cb = (size_t)w->rows * w->cols, sb = (size_t)w->rows * (w->cols / 64) * 2;
        std::memcpy(gpu_slab_ + off, w->c, cb);
        w->c = gpu_slab_ + off;
        off += (cb + 63) & ~size_t(63);
        std::memcpy(gpu_slab_ + off, w->s, sb);
        w->s = (const _Float16*)(gpu_slab_ + off);
        off += (sb + 63) & ~size_t(63);
        std::memcpy(gpu_slab_ + off, w->b, sb);
        w->b = (const _Float16*)(gpu_slab_ + off);
        off += (sb + 63) & ~size_t(63);
      }
      gpu_ = std::make_unique<GpuHalf>();
      if (!gpu_->init() || !gpu_->wrap(gpu_slab_, gpu_slab_bytes_)) gpu_.reset();
    }
  }
#endif
  return true;
}

DFlashSource::~DFlashSource() {
  gpu_.reset();
  if (gpu_slab_) {
    std::free(gpu_slab_);
    gpu_slab_ = nullptr;
  }
}

void DFlashSource::push_ctx(const float* tapped_hs) {
  if (!pool_ || !tapped_hs) return;
  const int slot = ctx_pos_ % MAX_CTX;
  std::vector<float> ctx(H);
  xtap_.prep(tapped_hs, H * n_tap);
  Job jt = {&tap_proj_.w, &xtap_.q, tapped_hs, ctx.data()};
  run_rows(*pool_, &jt, 1, 64, false);
  std::vector<float> nctx(H);
  // Pre-project K and V for every layer once per committed token (64x speedup over re-projecting in run())
  for (int l = 0; l < n_layers; l++) {
    rmsnorm(ctx.data(), layers_[l].n1.data(), H, 1e-6f, nctx.data());
    xh_.prep(nctx.data(), H);
    Job kvj[2] = {
      {&layers_[l].k.w, &xh_.q, nctx.data(), ctx_k_[l].data() + (size_t)slot * H},
      {&layers_[l].v.w, &xh_.q, nctx.data(), ctx_v_[l].data() + (size_t)slot * H},
    };
    run_rows(*pool_, kvj, 2, 64, false);
  }
  ctx_pos_++;
}

size_t DFlashSource::weight_bytes() const {
  size_t b = tap_proj_.bytes() + (mask_emb_.size() + pos_emb_.size() + norm_.size()) * 4 + union_proj_.bytes();
  for (const auto& L : layers_)
    b += (L.n1.size() + L.n2.size()) * 4 + L.q.bytes() + L.k.bytes() + L.v.bytes() + L.o.bytes() + L.g.bytes() + L.u.bytes() + L.d.bytes();
  return b;
}

bool DFlashSource::ask(const std::vector<int32_t>&, double best_gain) {
  return best_gain < 2.5;
}

int DFlashSource::run(int32_t anchor_tok, int block_w, int32_t* out, float* conf) {
  if (!pool_ || !embed || !head || block_w < 2) return 0;
  const int W = std::min(block_len, block_w);
  const int S = std::min(ctx_pos_, MAX_CTX);
  const int KV = S + W;
  const int hd = H / NH;
  const float inv_sqrt_hd = 1.0f / std::sqrt((float)hd);

  float* x = x_.data();
  float* nx = nx_.data();
  float* emb = emb_.data();
  std::fill(emb, emb + H, 0.f);
  if (!embed(anchor_tok, emb)) return 0;
  for (int w = 0; w < W; w++) {
    const float* base = (w == 0) ? emb : mask_emb_.data();
    const float* pe = pos_emb_.data() + (size_t)w * H;
    float* xw = x + (size_t)w * H;
    for (int k = 0; k < H; k++) xw[k] = base[k] + pe[k];
  }

  float* q = q_.data(); float* kw = kw_.data(); float* vw = vw_.data();
  float* att = att_.data(); float* o = o_.data();
  float* g = g_.data(); float* u = u_.data(); float* d = d_.data();
  std::vector<const XQ*> xq(W);
  std::vector<const float*> xf(W);
  std::vector<float*> yo(W), yo2(W), yo3(W);

  auto prep_w = [&](const float* in, int K) {
    parallel_for(*pool_, W, [&](int i) {
      xw_[i].prep(in + (size_t)i * K, K);
      xq[i] = &xw_[i].q;
      xf[i] = in + (size_t)i * K;
    });
  };

#if defined(DM_METAL)
  static const bool df_cpu = std::getenv("DMENG_DFLASH_CPU") != nullptr;
  if (gpu_ && !df_cpu) {
    std::vector<GpuHalf::DFlashLayerW> gl(n_layers);
    std::vector<const float*> ckp(n_layers), cvp(n_layers);
    for (int l = 0; l < n_layers; l++) {
      const Layer& L = layers_[l];
      gl[l] = {L.n1.data(), L.n2.data(), &L.q.w, &L.k.w, &L.v.w, &L.o.w, &L.g.w, &L.u.w, &L.d.w};
      ckp[l] = ctx_k_[l].data();
      cvp[l] = ctx_v_[l].data();
    }
    const bool want_u = (flags & 1u) && n_moe > 0 && n_exp > 0 && prefetch && union_proj_.bytes() > 0;
    const int U = want_u ? n_moe * n_exp : 0;
    if (gpu_->dflash_forward(n_layers, W, S, H, NH, inter, x, gl.data(), ckp.data(), cvp.data(),
                             ctx_pos_, MAX_CTX, norm_.data(), want_u ? &union_proj_.w : nullptr, U,
                             nx, want_u ? ulog_.data() : nullptr)) {
      if (head_n) {
        const int got = head_n(nx, W - 1, out, conf);
        if (got < W - 1) return got;
      } else {
        for (int w = 0; w < W - 1; w++) {
          out[w] = head(nx + (size_t)w * H, conf ? &conf[w] : nullptr);
          if (out[w] < 0) return w;
        }
      }
      if (want_u) {
        const float* ulog = ulog_.data();
        const int K = std::min(union_k, n_exp);
        std::vector<std::pair<float, int32_t>> sc(n_exp);
        std::vector<int32_t> picks(K);
        for (int l = 0; l < n_moe; l++) {
          for (int e = 0; e < n_exp; e++) {
            float mx = -1e30f;
            for (int w = 0; w < W; w++) mx = std::max(mx, ulog[(size_t)w * U + l * n_exp + e]);
            sc[e] = {mx, (int32_t)e};
          }
          std::partial_sort(sc.begin(), sc.begin() + K, sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
          for (int k = 0; k < K; k++) picks[k] = sc[k].second;
          prefetch(l, picks.data(), K);
        }
      }
      return W - 1;
    }
  }
#endif

  for (int l = 0; l < n_layers; l++) {
    const Layer& L = layers_[l];
    for (int w = 0; w < W; w++) rmsnorm(x + (size_t)w * H, L.n1.data(), H, 1e-6f, nx + (size_t)w * H);
    prep_w(nx, H);
    for (int i = 0; i < W; i++) {
      yo[i] = q + (size_t)i * H;
      yo2[i] = kw + (size_t)i * H;
      yo3[i] = vw + (size_t)i * H;
    }
    JobN jqkv[3] = {
      {&L.q.w, W, xq.data(), xf.data(), yo.data()},
      {&L.k.w, W, xq.data(), xf.data(), yo2.data()},
      {&L.v.w, W, xq.data(), xf.data(), yo3.data()},
    };
    run_rows_n(*pool_, jqkv, 3, 64, false);

    // Apply precomputed half-dim RoPE (theta=10000) to q[S..S+W-1], kw[S..S+W-1], and ctx_k_[0..S-1]
    const int half = rope_half_;
    auto apply_rope = [&](float* vec, int pos) {
      const float* cs = rope_cos_.data() + (size_t)pos * half;
      const float* sn = rope_sin_.data() + (size_t)pos * half;
      for (int h = 0; h < NH; h++) {
        float* vh = vec + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
          const float c = cs[i], s = sn[i];
          const float x1 = vh[i], x2 = vh[i + half];
          vh[i] = x1 * c - x2 * s;
          vh[i + half] = x2 * c + x1 * s;
        }
      }
    };
    for (int w = 0; w < W; w++) {
      apply_rope(q + (size_t)w * H, S + w);
      apply_rope(kw + (size_t)w * H, S + w);
    }
    float* ck_rot = ck_rot_.data();
    const float* ck = ctx_k_[l].data();
    for (int j = 0; j < S; j++) {
      std::memcpy(ck_rot + (size_t)j * H, ck + (size_t)((ctx_pos_ - S + j) % MAX_CTX) * H, (size_t)H * sizeof(float));
      apply_rope(ck_rot + (size_t)j * H, j);
    }
    // Multi-head bidirectional attention over RoPE-rotated [ck_rot, kw] and [ctx_v_[l], vw]
    const float* cv = ctx_v_[l].data();
    parallel_for(*pool_, W * NH, [&](int idx) {
      const int w = idx / NH, h = idx % NH;
      const float* qw = q + (size_t)w * H + (size_t)h * hd;
      float* ow = att + (size_t)w * H + (size_t)h * hd;
      std::vector<float> sc(KV);
      float mx = -1e30f;
      for (int j = 0; j < KV; j++) {
        const float* kj = j < S ? ck_rot + (size_t)j * H + (size_t)h * hd
                                : kw + (size_t)(j - S) * H + (size_t)h * hd;
        float s = 0.f;
        for (int d_i = 0; d_i < hd; d_i++) s += qw[d_i] * kj[d_i];
        s *= inv_sqrt_hd;
        sc[j] = s;
        mx = std::max(mx, s);
      }
      double sum = 0.0;
      for (int j = 0; j < KV; j++) {
        sc[j] = std::exp(sc[j] - mx);
        sum += sc[j];
      }
      const float inv = (float)(1.0 / std::max(sum, 1e-20));
      std::fill(ow, ow + hd, 0.f);
      for (int j = 0; j < KV; j++) {
        const float p = sc[j] * inv;
        const float* vj = j < S ? cv + (size_t)((ctx_pos_ - S + j) % MAX_CTX) * H + (size_t)h * hd
                                : vw + (size_t)(j - S) * H + (size_t)h * hd;
        for (int d_i = 0; d_i < hd; d_i++) ow[d_i] += p * vj[d_i];
      }
    });

    prep_w(att, H);
    for (int i = 0; i < W; i++) yo[i] = o + (size_t)i * H;
    JobN jo = {&L.o.w, W, xq.data(), xf.data(), yo.data()};
    run_rows_n(*pool_, &jo, 1, 64, false);
    for (size_t i = 0; i < (size_t)W * H; i++) x[i] += o[i];

    for (int w = 0; w < W; w++) rmsnorm(x + (size_t)w * H, L.n2.data(), H, 1e-6f, nx + (size_t)w * H);
    prep_w(nx, H);
    for (int i = 0; i < W; i++) {
      yo[i] = g + (size_t)i * inter;
      yo2[i] = u + (size_t)i * inter;
    }
    JobN jgu[2] = {{&L.g.w, W, xq.data(), xf.data(), yo.data()}, {&L.u.w, W, xq.data(), xf.data(), yo2.data()}};
    run_rows_n(*pool_, jgu, 2, 64, false);
    for (size_t i = 0; i < (size_t)W * inter; i++) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    prep_w(g, inter);
    for (int i = 0; i < W; i++) yo[i] = d + (size_t)i * H;
    JobN jd = {&L.d.w, W, xq.data(), xf.data(), yo.data()};
    run_rows_n(*pool_, &jd, 1, 64, false);
    for (size_t i = 0; i < (size_t)W * H; i++) x[i] += d[i];
  }

  if (head_n) {
    const int got = head_n(nx, W - 1, out, conf);
    if (got < W - 1) return got;
  } else {
    for (int w = 0; w < W - 1; w++) {
      rmsnorm(x + (size_t)w * H, norm_.data(), H, 1e-6f, nx + (size_t)w * H);
      out[w] = head(nx + (size_t)w * H, conf ? &conf[w] : nullptr);
      if (out[w] < 0) return w;
    }
  }
  if ((flags & 1u) && n_moe > 0 && n_exp > 0 && prefetch && union_proj_.bytes() > 0) {
    rmsnorm(x + (size_t)(W - 1) * H, norm_.data(), H, 1e-6f, nx + (size_t)(W - 1) * H);
    prep_w(nx, H);
    const int U = n_moe * n_exp;
    float* ulog = ulog_.data();
    for (int i = 0; i < W; i++) yo[i] = ulog + (size_t)i * U;
    JobN ju = {&union_proj_.w, W, xq.data(), xf.data(), yo.data()};
    run_rows_n(*pool_, &ju, 1, 64, false);
    const int K = std::min(union_k, n_exp);
    std::vector<std::pair<float, int32_t>> sc(n_exp);
    std::vector<int32_t> picks(K);
    for (int l = 0; l < n_moe; l++) {
      for (int e = 0; e < n_exp; e++) {
        float mx = -1e30f;
        for (int w = 0; w < W; w++) mx = std::max(mx, ulog[(size_t)w * U + l * n_exp + e]);
        sc[e] = {mx, (int32_t)e};
      }
      std::partial_sort(sc.begin(), sc.begin() + K, sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      for (int k = 0; k < K; k++) picks[k] = sc[k].second;
      prefetch(l, picks.data(), K);
    }
  }
  return W - 1;
}

bool DFlashSource::propose(const std::vector<int32_t>& hist, int max, Draft& d) {
  d.clear();
  if (!pool_ || hist.empty() || max < 1) return false;
  const int W = std::min(block_len, max + 1);
  if (W < 2) return false;
  std::vector<int32_t> toks(W - 1);
  std::vector<float> conf(W - 1, 0.f);
  const auto t0 = std::chrono::steady_clock::now();
  const int n = run(hist.back(), W, toks.data(), conf.data());
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  ms_total += ms;
  runs++;
  if (n <= 0) return false;
  offers++;
  drafted_tot += n;
  d.toks.assign(toks.begin(), toks.begin() + n);
  d.conf.resize(n);
  for (int i = 0; i < n; i++) d.conf[i] = (float)cal_[bin(conf[i])];
  d.bucket = bin(conf[0]);
  d.src = -1;
  return true;
}

void DFlashSource::outcome(const DraftCtl&, int l, double, bool chosen, int accepted, double) {
  if (!chosen || l <= 0) return;
  accepted_tot += accepted;
}

std::string DFlashSource::stats_json() const {
  std::ostringstream o;
  o << "{\"runs\":" << runs << ",\"offers\":" << offers << ",\"drafted\":" << drafted_tot
    << ",\"accepted\":" << accepted_tot << ",\"ms_total\":" << ms_total
    << ",\"ms_per_run\":" << ms_total / std::max<long>(1, runs)
    << ",\"memory_gb\":" << weight_bytes() / 1e9 << "}";
  return o.str();
}

}  // namespace dm
