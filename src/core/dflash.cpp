// Parallel 5-layer DFlash block-diffusion drafter (DMDF1) + joint [ctx_kv, nx] attention.
#include "dmeng/dflash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "dmeng/core.h"
#include "dmeng/kernels.h"
#include "dmeng/pool.h"

namespace dm {

namespace {
inline uint16_t f32_to_bf16(float f) {  // to nearest, ties to even; a NaN stays one (quiet)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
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

size_t al64(size_t n) { return (n + 63) & ~size_t(63); }
size_t mat_bytes(bool f16, int R, int K) {
  const size_t n = (size_t)R * K;
  return f16 ? al64(2 * n) : al64(n) + 2 * al64((size_t)R * (K / 64) * 2);
}

// the next matrix of the file into the slab at off (advanced), as fp16 or quantised to AFF8
bool read_mat(FILE* f, Pool& pool, bool f16, uint8_t* slab, size_t& off, Weight& w, int R, int K) {
  const size_t n = (size_t)R * K;
  uint8_t* p = slab + off;
  off += mat_bytes(f16, R, K);
  w = Weight();
  w.rows = R, w.cols = K;
  if (f16) {
    w.kind = Weight::F16;
    w.w = p;
    return fread(p, 2, n, f) == n;
  }
  std::vector<_Float16> tmp(n);
  if (fread(tmp.data(), 2, n, f) != n) return false;
  std::vector<uint16_t> bf(n);
  for (size_t i = 0; i < n; i++) bf[i] = f32_to_bf16((float)tmp[i]);
  OwnedAff8 q;
  q.from_bf16(pool, bf.data(), R, K);
  const size_t sb = q.s.size() * 2;
  w.kind = Weight::AFF8;
  w.c = p, w.s = p + al64(n), w.b = p + al64(n) + al64(sb);
  std::memcpy(p, q.c.data(), n);
  std::memcpy(p + al64(n), q.s.data(), sb);
  std::memcpy(p + al64(n) + al64(sb), q.b.data(), sb);
  return true;
}
}  // namespace

DFlashSource::DFlashSource() { timed = true; }

int DFlashSource::bin(double p) {
  static const double lo[NB] = {0, 0.45, 0.60, 0.75, 0.88, 0.96};
  int b = 0;
  while (b + 1 < NB && p >= lo[b + 1]) b++;
  return b;
}

bool DFlashSource::load(const std::string& path, const ModelInfo& mi, Pool* pool, std::string& err) {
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
  if (H != mi.hidden || n_layers <= 0 || n_tap <= 0 || NH <= 0 || (H % NH) != 0 || block_len < 2) {
    fclose(f);
    return (err = "dflash: incompatible dimensions in " + path), false;
  }
  tap_ids.resize(n_tap);
  if (fread(tap_ids.data(), 4, n_tap, f) != (size_t)n_tap) {
    fclose(f);
    return (err = "dflash: truncated tap_ids"), false;
  }
  for (int t : tap_ids)
    if (t < -1 || t >= mi.layers) {
      fclose(f);
      return (err = "dflash: tap " + std::to_string(t) + " is not a layer of the model (" + std::to_string(mi.layers) + " layers): " + path), false;
    }
  // (a row of the union head names experts of the physical layer of its index, so there are no more rows than layers either)
  if ((flags & 1u) && (n_moe <= 0 || n_moe > mi.steps || n_moe > mi.layers || n_exp != mi.experts)) {
    fclose(f);
    return (err = "dflash: the union head is " + std::to_string(n_moe) + " x " + std::to_string(n_exp) + ", the model has " +
                  std::to_string(mi.layers) + " layers, " + std::to_string(mi.steps) + " MoE steps of " + std::to_string(mi.experts) +
                  " experts: " + path), false;
  }
  if (H % 64 || inter <= 0 || inter % 64) {
    fclose(f);
    return (err = "dflash: widths must be multiples of 64 in " + path), false;
  }
  const char* e16 = std::getenv("DMENG_DFLASH_F16");
  f16_ = e16 && std::atoi(e16) != 0;
  const bool has_union = (flags & 1u) != 0;
  size_t off = 0, tot = mat_bytes(f16_, H, H * n_tap) + (has_union ? mat_bytes(f16_, n_moe * n_exp, H) : 0);
  tot += n_layers * (4 * mat_bytes(f16_, H, H) + 2 * mat_bytes(f16_, inter, H) + mat_bytes(f16_, H, inter));
  gpu_.reset();
  std::free(slab_);
  slab_ = nullptr;
  slab_bytes_ = (tot + 16383) & ~size_t(16383);
  if (posix_memalign((void**)&slab_, 16384, slab_bytes_) != 0 || !slab_) {
    slab_ = nullptr;
    fclose(f);
    return (err = "dflash: no memory for " + path), false;
  }
  pool_ = pool;
  auto read = [&](Weight& w, int R, int K) { return read_mat(f, *pool_, f16_, slab_, off, w, R, K); };
  if (!read(tap_proj_, H, H * n_tap)) {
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
    ok = ok && read(L.q, H, H);
    ok = ok && read(L.k, H, H);
    ok = ok && read(L.v, H, H);
    ok = ok && read(L.o, H, H);
    read_f16_vec(f, L.n2, (size_t)H);
    ok = ok && !L.n2.empty();
    ok = ok && read(L.g, inter, H);
    ok = ok && read(L.u, inter, H);
    ok = ok && read(L.d, H, inter);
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
  if (has_union) {
    if (!read(union_proj_, n_moe * n_exp, H)) {
      fclose(f);
      return (err = "dflash: truncated union_proj"), false;
    }
  }
  shortlist_ids.clear();
  if (flags & FLAG_SHORTLIST) {
    uint32_t vs = 0;
    if (fread(&vs, 4, 1, f) != 1 || vs == 0 || (int)vs > mi.vocab) {
      fclose(f);
      return (err = "dflash: invalid shortlist count in " + path), false;
    }
    shortlist_ids.resize(vs);
    if (fread(shortlist_ids.data(), 4, vs, f) != vs) {
      fclose(f);
      return (err = "dflash: truncated shortlist_ids in " + path), false;
    }
    for (uint32_t rid : shortlist_ids) {
      if ((int)rid >= mi.vocab) {
        fclose(f);
        return (err = "dflash: shortlist id out of vocab range in " + path), false;
      }
    }
  }
  fclose(f);
  xh_.init(H, Prec::I16);
  xtap_.init(H * n_tap, Prec::I16);
  xinter_.init(inter, Prec::I16);
  xw_.resize(block_len);
  for (auto& b : xw_) b.init(std::max(H, inter), Prec::I16);
  ctx_k_.clear(), ctx_v_.clear();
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
  if (has_union) ulog_.resize((size_t)block_len * n_moe * n_exp);
  if (vocab_limit == 0) {
    if (const char* ev = std::getenv("DMENG_DFLASH_VOCAB"); ev && *ev) {
      const int v = std::atoi(ev);
      if (v != 0) vocab_limit = v;
    }
  }
  restart();
  backoff_ = backoff0;
  exp_len_ = block_len - 1;
#if defined(DM_METAL)
  gpu_ = std::make_unique<GpuHalf>();
  if (!gpu_->init() || !gpu_->wrap(slab_, slab_bytes_)) gpu_.reset();
#endif
  return true;
}

DFlashSource::~DFlashSource() {
  gpu_.reset();
  std::free(slab_);
}

// ------------------------------------------------------------------------------------------------ the context
void DFlashSource::push_ctx(const float* const* taps, int n) {
  if (!pool_ || !taps) return;
  std::vector<const float*> t;
  for (int i = 0; i < n; i++)
    if (taps[i]) t.push_back(taps[i]);
  if (t.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  size_t done = t.size();
  if (resting_) {
    const size_t K = (size_t)n_tap * H;
    pend_.resize(MAX_CTX * K);
    for (const float* x : t) std::memcpy(pend_.data() + (size_t)(pend_n_++ % MAX_CTX) * K, x, K * 4);
  } else {
    done += (size_t)std::min<long>(pend_n_, MAX_CTX);
    flush_ctx();
    project_ctx(t.data(), (int)t.size());
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  push_ms_total += ms;
  if (pushed > 0) push_ms_ = push_ms_ > 0 ? 0.9 * push_ms_ + 0.1 * ms / done : ms / done;  // (the first one builds the kernels)
  pushed += (long)t.size();
}

void DFlashSource::flush_ctx() {
  if (pend_n_ <= 0) return;
  const int m = (int)std::min<long>(pend_n_, MAX_CTX);
  std::vector<const float*> t(m);
  for (int i = 0; i < m; i++) t[i] = pend_.data() + (size_t)((pend_n_ - m + i) % MAX_CTX) * n_tap * H;
  ctx_pos_ += (int)(pend_n_ - m);  // (the window holds none of the positions skipped)
  pend_n_ = 0;
  project_ctx(t.data(), m);
}

void DFlashSource::project_ctx(const float* const* taps, int n) {
  int i = std::max(0, n - MAX_CTX);
  ctx_pos_ += i;
  while (i < n) {
    const int slot = ctx_pos_ % MAX_CTX, c = std::min({n - i, GpuHalf::DFLASH_PUSH_MAX, MAX_CTX - slot});
    bool on = false;
    if (gpu_ && !cpu_only && gpu_->dflash_ctx_init(n_layers, n_tap, H, MAX_CTX))
      on = gpu_->dflash_push_ctx(slot, c, taps + i, tap_proj_, gpu_layers().data());
    for (int k = 0; k < c; k++) {
      if (!on) project_cpu(taps[i + k], slot + k);
      ctx_at_[slot + k] = on ? AT_GPU : AT_CPU;
    }
    ctx_pos_ += c;
    i += c;
  }
}

void DFlashSource::project_cpu(const float* tap, int slot) {
  alloc_cpu_ctx();
  std::vector<float> ctx(H), nctx(H);
  if (!f16_) xtap_.prep(tap, H * n_tap);
  Job jt = {&tap_proj_, &xtap_.q, tap, ctx.data()};
  run_rows(*pool_, &jt, 1, 64, false);
  for (int l = 0; l < n_layers; l++) {
    rmsnorm(ctx.data(), layers_[l].n1.data(), H, 1e-6f, nctx.data());
    if (!f16_) xh_.prep(nctx.data(), H);
    Job kvj[2] = {
      {&layers_[l].k, &xh_.q, nctx.data(), ctx_k_[l].data() + (size_t)slot * H},
      {&layers_[l].v, &xh_.q, nctx.data(), ctx_v_[l].data() + (size_t)slot * H},
    };
    run_rows(*pool_, kvj, 2, 64, false);
  }
}

void DFlashSource::alloc_cpu_ctx() {
  if (!ctx_k_.empty()) return;
  ctx_k_.assign(n_layers, std::vector<float>((size_t)MAX_CTX * H, 0.f));
  ctx_v_ = ctx_k_;
}

bool DFlashSource::sync_ctx(bool to_gpu) {
  if (to_gpu && (!gpu_ || !gpu_->dflash_ctx_init(n_layers, n_tap, H, MAX_CTX))) return false;
  if (!to_gpu) alloc_cpu_ctx();
  const uint8_t want = to_gpu ? AT_GPU : AT_CPU;
  for (int j = 1; j <= std::min(ctx_pos_, MAX_CTX); j++) {
    const int slot = (ctx_pos_ - j) % MAX_CTX;
    if (ctx_at_[slot] & want) continue;
    for (int l = 0; l < n_layers; l++)
      for (int v = 0; v < 2; v++) {
        float* g = gpu_ ? gpu_->dflash_ctx_row(l, v != 0, slot) : nullptr;
        float* c = (v ? ctx_v_ : ctx_k_)[l].data() + (size_t)slot * H;
        if (!g) return false;
        std::memcpy(to_gpu ? g : c, to_gpu ? c : g, (size_t)H * 4);
      }
    ctx_at_[slot] |= want;
  }
  return true;
}

bool DFlashSource::ctx_row(int l, int back, float* k, float* v) {
  flush_ctx();
  if (l < 0 || l >= n_layers || back < 0 || back >= std::min(ctx_pos_, MAX_CTX)) return false;
  const int slot = (ctx_pos_ - 1 - back) % MAX_CTX;
  const bool g = ctx_at_[slot] & AT_GPU;
  const float* rk = g ? gpu_->dflash_ctx_row(l, false, slot) : ctx_k_[l].data() + (size_t)slot * H;
  const float* rv = g ? gpu_->dflash_ctx_row(l, true, slot) : ctx_v_[l].data() + (size_t)slot * H;
  if (!rk || !rv) return false;
  std::memcpy(k, rk, (size_t)H * 4);
  std::memcpy(v, rv, (size_t)H * 4);
  return true;
}

std::vector<GpuHalf::DFlashLayerW> DFlashSource::gpu_layers() const {
  std::vector<GpuHalf::DFlashLayerW> g;
  for (const Layer& L : layers_) g.push_back({L.n1.data(), L.n2.data(), &L.q, &L.k, &L.v, &L.o, &L.g, &L.u, &L.d});
  return g;
}

size_t DFlashSource::weight_bytes() const {
  size_t b = slab_bytes_ + (mask_emb_.size() + pos_emb_.size() + norm_.size()) * 4;
  for (const auto& L : layers_) b += (L.n1.size() + L.n2.size()) * 4;
  return b;
}

// ------------------------------------------------------------------------------------------------ the cost rule
double DFlashSource::expected_gain() const {
  const double t1 = est ? est(1) : -1;
  const double tv = est ? est(std::min(DraftCtl::DMAX, 1 + (int)std::lround(exp_len_))) : -1;
  if (t1 <= 0 || tv <= 0 || runs == 0) return 2.5;  // (nothing measured: only a clearly good copy goes first)
  return exp_tok_ * t1 / (run_ms_ + tv);
}

bool DFlashSource::ask(const std::vector<int32_t>& hist, double best_gain) {
  now_ = (long)hist.size();
  if (!adaptive) return resting_ = false, true;
  resting_ = now_ < until_;
  if (resting_) return skipped_backoff++, false;
  if (est && est(1) <= 0) return skipped_cold++, false;  // the controller cannot choose a draft yet
  if (best_gain > 0 && best_gain >= expected_gain()) return skipped_lookup++, false;
  return true;
}

void DFlashSource::feedback(int offered, int accepted) {  // (every verified draft of it, the controller's probes too)
  verified++;
  accepted_tot += accepted;
  exp_tok_ = 0.8 * exp_tok_ + 0.2 * (1 + accepted);
  exp_len_ = 0.8 * exp_len_ + 0.2 * offered;
}

void DFlashSource::outcome(const DraftCtl&, int, double, bool chosen, int accepted, double step_ms) {
  const double t1 = est ? est(1) : -1;
  if (!adaptive || t1 <= 0 || runs < 2) return;  // (the first run builds the kernels)
  const double plain = std::max(0.1 * t1, t1 - push_ms_);
  // its draft not run: the run was spent beside a step that would have been the same without it
  win_earn_ += (chosen ? 1 + accepted : 1) * plain;
  win_spend_ += chosen ? step_ms : plain + push_ms_ + last_ms_;
  win_n_++;
  if (win_n_ < (lost_ ? 3 : WINDOW) && win_spend_ * min_gain - win_earn_ <= 4 * plain) return;
  last_gain_ = win_earn_ / std::max(1e-9, win_spend_);
  lost_ = last_gain_ < min_gain;
  if (lost_) {
    until_ = now_ + 1 + (chosen ? accepted : 0) + backoff_;
    backoff_ = std::min<long>(backoff_max, 2 * backoff_);
    resting_ = true;
    backoffs++;
  } else {
    backoff_ = backoff0;
  }
  win_earn_ = win_spend_ = 0, win_n_ = 0;
}

void DFlashSource::restart() {  // (what was learned of its worth stays: a next sequence that loses again rests as long)
  if (release) release();
  reset_ctx();
  resting_ = false, until_ = 0;
  win_earn_ = win_spend_ = 0, win_n_ = 0;
}

int DFlashSource::run(int32_t anchor_tok, int block_w, int32_t* out, float* conf) {
  if (!pool_ || !embed || !head || block_w < 2) return 0;
  on_gpu = false;
  net_ms_ = head_ms_ = union_ms_ = 0;
  flush_ctx();
  const auto t0 = std::chrono::steady_clock::now();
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
      if (!f16_) xw_[i].prep(in + (size_t)i * K, K);
      xq[i] = &xw_[i].q;
      xf[i] = in + (size_t)i * K;
    });
  };

  const bool want_u = union_proj_.rows > 0 && prefetch;
  const int U = want_u ? n_moe * n_exp : 0;
  if (gpu_ && !cpu_only && sync_ctx(true) &&
      gpu_->dflash_forward(n_layers, W, S, H, NH, inter, x, gpu_layers().data(), ctx_pos_, norm_.data(), want_u ? &union_proj_ : nullptr, U,
                           nx, want_u ? ulog_.data() : nullptr)) {
    on_gpu = true;
    net_ms_ = ms_since(t0);
    return finish(nx, W, out, conf, want_u ? ulog_.data() : nullptr);
  }
  if (!sync_ctx(false)) return 0;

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
      {&L.q, W, xq.data(), xf.data(), yo.data()},
      {&L.k, W, xq.data(), xf.data(), yo2.data()},
      {&L.v, W, xq.data(), xf.data(), yo3.data()},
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
    JobN jo = {&L.o, W, xq.data(), xf.data(), yo.data()};
    run_rows_n(*pool_, &jo, 1, 64, false);
    for (size_t i = 0; i < (size_t)W * H; i++) x[i] += o[i];

    for (int w = 0; w < W; w++) rmsnorm(x + (size_t)w * H, L.n2.data(), H, 1e-6f, nx + (size_t)w * H);
    prep_w(nx, H);
    for (int i = 0; i < W; i++) {
      yo[i] = g + (size_t)i * inter;
      yo2[i] = u + (size_t)i * inter;
    }
    JobN jgu[2] = {{&L.g, W, xq.data(), xf.data(), yo.data()}, {&L.u, W, xq.data(), xf.data(), yo2.data()}};
    run_rows_n(*pool_, jgu, 2, 64, false);
    for (size_t i = 0; i < (size_t)W * inter; i++) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    prep_w(g, inter);
    for (int i = 0; i < W; i++) yo[i] = d + (size_t)i * H;
    JobN jd = {&L.d, W, xq.data(), xf.data(), yo.data()};
    run_rows_n(*pool_, &jd, 1, 64, false);
    for (size_t i = 0; i < (size_t)W * H; i++) x[i] += d[i];
  }

  for (int w = 0; w < W; w++) rmsnorm(x + (size_t)w * H, norm_.data(), H, 1e-6f, nx + (size_t)w * H);
  net_ms_ = ms_since(t0);
  if (want_u) {
    const auto tu = std::chrono::steady_clock::now();
    prep_w(nx, H);
    for (int i = 0; i < W; i++) yo[i] = ulog_.data() + (size_t)i * U;
    JobN ju = {&union_proj_, W, xq.data(), xf.data(), yo.data()};
    run_rows_n(*pool_, &ju, 1, 64, false);
    union_ms_ = ms_since(tu);
  }
  return finish(nx, W, out, conf, want_u ? ulog_.data() : nullptr);
}

// the drafts from the final hidden states nx [W][H]; ulog [W][n_moe * n_exp] (or null): the experts named ahead
int DFlashSource::finish(const float* nx, int W, int32_t* out, float* conf, const float* ulog) {
  const auto th = std::chrono::steady_clock::now();
  int got = 0;
  if (head_n) {
    got = head_n(nx, W - 1, out, conf);
  } else {
    for (; got < W - 1; got++)
      if ((out[got] = head(nx + (size_t)got * H, conf ? &conf[got] : nullptr)) < 0) break;
  }
  head_ms_ = ms_since(th);
  if (got < W - 1 || !ulog) return got;
  const auto tu = std::chrono::steady_clock::now();
  const int U = n_moe * n_exp, K = std::min(union_k, n_exp);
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
  union_ms_ += ms_since(tu);
  return W - 1;
}

bool DFlashSource::propose(const std::vector<int32_t>& hist, int max, Draft& d) {
  d.clear();
  if (!pool_ || hist.empty() || max < 1) return false;
  const int W = std::min(block_len, max + 1);
  if (W < 2) return false;
  std::vector<int32_t> toks(W - 1);
  std::vector<float> conf(W - 1, 0.f);
  flush_ctx();  // (the context's cost, not the run's)
  const auto t0 = std::chrono::steady_clock::now();
  const int n = run(hist.back(), W, toks.data(), conf.data());
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  ms_total += ms;
  net_ms_total += net_ms_, head_ms_total += head_ms_, union_ms_total += union_ms_;
  last_ms_ = ms;
  runs++;
  run_ms_ = runs <= 2 ? ms : 0.8 * run_ms_ + 0.2 * ms;  // (the first run builds the kernels)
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

std::string DFlashSource::stats_json() const {
  std::ostringstream o;
  const double nr = (double)std::max<long>(1, runs);
  o << "{\"runs\":" << runs << ",\"offers\":" << offers << ",\"drafted\":" << drafted_tot
    << ",\"accepted\":" << accepted_tot << ",\"ms_total\":" << ms_total
    << ",\"ms_per_run\":" << ms_total / nr << ",\"net_ms_per_run\":" << net_ms_total / nr << ",\"head_ms_per_run\":" << head_ms_total / nr
    << ",\"union_ms_per_run\":" << union_ms_total / nr << ",\"run_ms\":" << run_ms_ << ",\"pushed\":" << pushed
    << ",\"push_ms_total\":" << push_ms_total << ",\"push_ms_per_token\":" << push_ms_ << ",\"verified\":" << verified
    << ",\"adaptive\":" << (adaptive ? "true" : "false") << ",\"min_gain\":" << min_gain << ",\"window_gain\":" << last_gain_
    << ",\"backoffs\":" << backoffs << ",\"skipped_backoff\":" << skipped_backoff << ",\"skipped_lookup\":" << skipped_lookup
    << ",\"skipped_cold\":" << skipped_cold << ",\"weights\":\"" << (f16_ ? "f16" : "aff8") << "\""
    << ",\"memory_gb\":" << weight_bytes() / 1e9 << "}";
  return o.str();
}

}  // namespace dm
