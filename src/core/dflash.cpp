// Parallel 5-layer DFlash block-diffusion drafter (DMDF1) + joint [ctx_kv, nx] attention.
#include "dmeng/dflash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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
  static const double lo[NB] = {0, 0.8, 0.9, 0.95, 0.98, 0.995};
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
  ctx_pos_ = 0;
  return true;
}

void DFlashSource::push_ctx(const float* tapped_hs) {
  if (!pool_ || !tapped_hs) return;
  const int slot = ctx_pos_ % MAX_CTX;
  std::vector<float> ctx(H);
  xtap_.prep(tapped_hs, H * n_tap);
  Job jt = {&tap_proj_.w, &xtap_.q, tapped_hs, ctx.data()};
  run_rows(*pool_, &jt, 1, 64, false);
  xh_.prep(ctx.data(), H);
  // Pre-project K and V for every layer once per committed token (64x speedup over re-projecting in run())
  std::vector<Job> kvj;
  kvj.reserve(2 * n_layers);
  for (int l = 0; l < n_layers; l++) {
    kvj.push_back({&layers_[l].k.w, &xh_.q, ctx.data(), ctx_k_[l].data() + (size_t)slot * H});
    kvj.push_back({&layers_[l].v.w, &xh_.q, ctx.data(), ctx_v_[l].data() + (size_t)slot * H});
  }
  run_rows(*pool_, kvj.data(), (int)kvj.size(), 64, false);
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

  std::vector<float> x((size_t)W * H), nx((size_t)W * H), emb(H, 0.f);
  if (!embed(anchor_tok, emb.data())) return 0;
  for (int w = 0; w < W; w++) {
    const float* base = (w == 0) ? emb.data() : mask_emb_.data();
    const float* pe = pos_emb_.data() + (size_t)w * H;
    float* xw = x.data() + (size_t)w * H;
    for (int k = 0; k < H; k++) xw[k] = base[k] + pe[k];
  }

  std::vector<float> q((size_t)W * H), kw((size_t)W * H), vw((size_t)W * H), att((size_t)W * H), o((size_t)W * H);
  std::vector<float> g((size_t)W * inter), u((size_t)W * inter), d((size_t)W * H);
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

  for (int l = 0; l < n_layers; l++) {
    const Layer& L = layers_[l];
    for (int w = 0; w < W; w++) rmsnorm(x.data() + (size_t)w * H, L.n1.data(), H, 1e-6f, nx.data() + (size_t)w * H);
    prep_w(nx.data(), H);
    for (int i = 0; i < W; i++) {
      yo[i] = q.data() + (size_t)i * H;
      yo2[i] = kw.data() + (size_t)i * H;
      yo3[i] = vw.data() + (size_t)i * H;
    }
    JobN jqkv[3] = {
      {&L.q.w, W, xq.data(), xf.data(), yo.data()},
      {&L.k.w, W, xq.data(), xf.data(), yo2.data()},
      {&L.v.w, W, xq.data(), xf.data(), yo3.data()},
    };
    run_rows_n(*pool_, jqkv, 3, 64, false);

    // Multi-head bidirectional attention over cached [ctx_k_[l], kw] and [ctx_v_[l], vw]
    const float* ck = ctx_k_[l].data();
    const float* cv = ctx_v_[l].data();
    parallel_for(*pool_, W * NH, [&](int idx) {
      const int w = idx / NH, h = idx % NH;
      const float* qw = q.data() + (size_t)w * H + (size_t)h * hd;
      float* ow = att.data() + (size_t)w * H + (size_t)h * hd;
      std::vector<float> sc(KV);
      float mx = -1e30f;
      for (int j = 0; j < KV; j++) {
        const float* kj = j < S ? ck + (size_t)((ctx_pos_ - S + j) % MAX_CTX) * H + (size_t)h * hd
                                : kw.data() + (size_t)(j - S) * H + (size_t)h * hd;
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
                                : vw.data() + (size_t)(j - S) * H + (size_t)h * hd;
        for (int d_i = 0; d_i < hd; d_i++) ow[d_i] += p * vj[d_i];
      }
    });

    prep_w(att.data(), H);
    for (int i = 0; i < W; i++) yo[i] = o.data() + (size_t)i * H;
    JobN jo = {&L.o.w, W, xq.data(), xf.data(), yo.data()};
    run_rows_n(*pool_, &jo, 1, 64, false);
    for (size_t i = 0; i < (size_t)W * H; i++) x[i] += o[i];

    for (int w = 0; w < W; w++) rmsnorm(x.data() + (size_t)w * H, L.n2.data(), H, 1e-6f, nx.data() + (size_t)w * H);
    prep_w(nx.data(), H);
    for (int i = 0; i < W; i++) {
      yo[i] = g.data() + (size_t)i * inter;
      yo2[i] = u.data() + (size_t)i * inter;
    }
    JobN jgu[2] = {{&L.g.w, W, xq.data(), xf.data(), yo.data()}, {&L.u.w, W, xq.data(), xf.data(), yo2.data()}};
    run_rows_n(*pool_, jgu, 2, 64, false);
    for (size_t i = 0; i < (size_t)W * inter; i++) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    prep_w(g.data(), inter);
    for (int i = 0; i < W; i++) yo[i] = d.data() + (size_t)i * H;
    JobN jd = {&L.d.w, W, xq.data(), xf.data(), yo.data()};
    run_rows_n(*pool_, &jd, 1, 64, false);
    for (size_t i = 0; i < (size_t)W * H; i++) x[i] += d[i];
  }

  for (int w = 0; w < W - 1; w++) {
    rmsnorm(x.data() + (size_t)w * H, norm_.data(), H, 1e-6f, nx.data() + (size_t)w * H);
    out[w] = head(nx.data() + (size_t)w * H, conf ? &conf[w] : nullptr);
    if (out[w] < 0) return w;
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
