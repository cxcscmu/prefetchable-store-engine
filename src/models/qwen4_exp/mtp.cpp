// Qwen4's MTP layer as the engine's draft head (qwen4_exp.h, struct Mtp, for the arithmetic and its source). Drafts only
// decide how many positions a verify pass carries: the tokens are the verify pass's (draft.cpp keeps a drafted token only
// while it equals the model's own pick), so nothing here can change an output. Loaded by set_option("draft_head"); with
// it unloaded no line of this file runs.
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "qwen4_exp.h"
#include "../../format/derive.h"
#include "../../format/manifest.h"

namespace dm {
namespace qwen4 {

static bool exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

// The engine file mtp_q8 (ms_derive mtp DIR, derive.cpp derive_mtp): the manifest's shipped or cached file, derived from
// mtp.safetensors into DIR/.dmeng/ on first use, checked against the manifest's sha256 where it has one.
bool Flash::load_mtp(std::string& err) {
  if (mtp) return true;
  if (!core) return (err = "draft head: bind the model first"), false;
  ms::Manifest m;
  std::string e;
  if (!m.load(dir, e)) return (err = "draft head: " + e), false;
  const ms::Derived* dp = m.derived_of("mtp_q8");
  const ms::Derived d = dp ? *dp : ms::Derived{"mtp_q8", "dmres1", "", {"mtp.safetensors"}};
  std::string path = m.shipped_path(d);
  if (path.empty()) path = m.derived_path(d);
  if (!exists(path)) {
    if (!exists(dir + "/mtp.safetensors"))
      return (err = "draft head: no mtp.safetensors in " + dir + " (the release's MTP layer: convert.py KEEP_MTP=1)"), false;
    mkdir(m.cache_dir().c_str(), 0755);
    ms::DeriveStats st;
    const std::string tmp = path + ".part";
    fprintf(stderr, "dmeng: deriving the draft head mtp_q8 into %s (first use)\n", path.c_str());
    if (!ms::derive_mtp(m, tmp, st, e)) return (err = "draft head: " + e), false;
    if (rename(tmp.c_str(), path.c_str()) != 0) return (err = "draft head: cannot move " + tmp), false;
  }
  if (!d.sha256.empty() && !m.check_derived(d, path, e)) return (err = "draft head: " + e), false;
  std::unique_ptr<Mtp> M(new Mtp());
  if (!M->R.load(path, res_mem == Mem::MLOCK ? Mem::MLOCK : Mem::PLAIN, e)) return (err = "draft head: " + e), false;
  const ResFile& Q = M->R;
  if (!Q.has_cfg("kind") || Q.gets("kind") != "qwen4_mtp") return (err = "draft head: " + path + " is not a qwen4_mtp file"), false;
  if (Q.geti("layers") != 1) return (err = "draft head: one MTP layer expected"), false;
  M->NE = (int)Q.geti("experts");
  M->I = (int)Q.geti("inter");
  if (M->NE != c.NE) return (err = "draft head: the MTP layer's expert count differs from the model's"), false;
  auto hc = [&](const std::string& n, bool combine) {
    HCw w;
    w.norm = Q.f32(n + "_n");
    w.down = Q.weight(n + "_d");
    w.up = Q.weight(n + "_u");
    if (combine) w.inj = Q.weight(n + "_i");
    return w;
  };
  // the layer: lw[NL] (the decode functions take a layer index; c.NL stays the model's layer count)
  const Lw* lw0 = lw.data();
  lw.resize(c.NL + 1);
  if (lw.data() != lw0)  // (load reserves the room; were lw ever moved, the MoE views point into it)
    for (int L = 0; L < c.NL; L++) {
      MoeView& v = views[L];
      v.router = &lw[L].router, v.sh_gate = &lw[L].sg, v.sh_up = &lw[L].su, v.sh_down = &lw[L].sd, v.sh_scalar_gate = &lw[L].shgate;
    }
  Lw& w = lw[c.NL];
  w.lin = false, w.ple = false;
  w.ahc = hc("m.ahc", true);
  w.mhc = hc("m.mhc", true);
  w.q = Q.weight("m.q"), w.k = Q.weight("m.k"), w.v = Q.weight("m.v"), w.o = Q.weight("m.o"), w.ix = Q.weight("m.ix");
  w.qn = Q.f32("m.qn"), w.kn = Q.f32("m.kn"), w.ixqn = Q.f32("m.ixqn"), w.ixkn = Q.f32("m.ixkn");
  w.router = Q.weight("m.router"), w.sg = Q.weight("m.sg"), w.su = Q.weight("m.su"), w.sd = Q.weight("m.sd"), w.shgate = Q.weight("m.shgate");
  M->fin = hc("m.fhc", false);
  M->fce = Q.weight("m.fce"), M->fch = Q.weight("m.fch");
  M->nemb = Q.f32("m.nemb"), M->nhid = Q.f32("m.nhid");
  if (w.q.rows != 2 * c.NQ * c.HD || w.k.rows != c.NKV * c.HD || w.ix.rows != (c.IXH + 1) * c.IXD || w.router.rows != c.NE ||
      M->fce.rows != c.H || M->fch.rows != c.H || w.ahc.down.cols != c.N())
    return (err = "draft head: the MTP layer's shapes differ from the model's"), false;
  M->ex.resize(M->NE);
  for (int x = 0; x < M->NE; x++) {
    const std::string n = "m.e." + std::to_string(x) + ".";
    M->ex[x] = {Q.weight(n + "g"), Q.weight(n + "u"), Q.weight(n + "d")};
    if (M->ex[x][0].rows != M->I || M->ex[x][2].rows != c.H) return (err = "draft head: bad expert " + std::to_string(x)), false;
  }
  const int H = c.H, N = c.N(), KI = std::max(M->I, c.SI);
  M->x.assign(N, 0.f), M->o.assign(N, 0.f), M->mix.assign(H, 0.f), M->blk.assign(H, 0.f), M->fe.assign(H, 0.f);
  M->seen.assign(c.V, 0);
  M->vocab = mtp_vocab;
  M->nh.assign(N, 0.f), M->xf.assign(H, 0.f), M->lg.assign(c.V, 0.f), M->rl.assign(c.NE, 0.f), M->y.assign(H, 0.f);
  M->act.assign((size_t)2 * (c.K + 1) * KI, 0.f);
  M->ya.assign(c.K + 1, std::vector<float>(H, 0.f));
  M->xh.init(H, prec), M->xe2.init(H, prec);
  M->xs.resize(c.HC);
  for (auto& b : M->xs) b.init(H, prec);
  M->xd.resize(c.K + 1);
  for (auto& b : M->xd) b.init(KI, prec);
  M->head_k = std::max(1, head_topk);
  M->kv_only = mtp_kv_only;
  mtp = std::move(M);
  return true;
}

size_t Flash::draft_head_bytes() const {
  if (!mtp) return 0;
  size_t b = mtp->R.size;
  if (S && (int)S->ls.size() > c.NL) {
    const LState& st = S->ls[c.NL];
    b += 2 * st.kv_bytes + st.ix_bytes + st.ixp_bytes;
  }
  return b;
}

// the layer's K, V, raw and pooled indexer keys, as a QSA layer's (new_state), in s.ls[NL]
void Flash::mtp_state(FState& s) {
  if ((int)s.ls.size() > c.NL) return;
  s.ls.resize(c.NL + 1);
  LState& st = s.ls[c.NL];
  const size_t es = ref ? 4 : 2;
  st.kv_bytes = (size_t)c.NKV * s.ctx * c.HD * es;
  st.ix_bytes = (size_t)s.ctx * c.IXD * es;
  st.ixp_bytes = ((size_t)s.ctx / c.ratio + 1) * c.IXD * 4;
  std::string err;
  void *k = alloc_region(st.kv_bytes, Mem::PLAIN, &err), *v = alloc_region(st.kv_bytes, Mem::PLAIN, &err),
       *ix = alloc_region(st.ix_bytes, Mem::PLAIN, &err);
  st.ixp = (float*)alloc_region(st.ixp_bytes, Mem::PLAIN, &err);
  if (!k || !v || !ix || !st.ixp) {
    fprintf(stderr, "draft head: %s\n", err.c_str());
    abort();
  }
  if (ref) st.Kf = (float*)k, st.Vf = (float*)v, st.ixkf = (float*)ix;
  else st.K = (_Float16*)k, st.V = (_Float16*)v, st.ixk = (_Float16*)ix;
}

void Flash::mtp_tap(int pos, const float* streams) {
  mtp->tap.assign(streams, streams + c.N());
  mtp->tap_pos = pos;
}

// a committed token: an id at or above the drafts' vocabulary goes into their extra rows
void Flash::mtp_seen(int32_t tok) {
  Mtp& M = *mtp;
  if (M.vocab <= 0 || tok < M.vocab || tok >= c.V || M.seen[tok]) return;
  if ((int)M.extra.size() < Mtp::XMAX) {
    M.extra.push_back(tok);
  } else {
    M.seen[M.extra[M.xnext]] = 0;
    M.extra[M.xnext] = tok;
    M.xnext = (M.xnext + 1) % Mtp::XMAX;
  }
  M.seen[tok] = 1;
}

void Flash::mtp_feed(int pos, int32_t tok) {
  Mtp& M = *mtp;
  mtp_seen(tok);
  if (pos < 1 || M.done >= pos) return;  // (position pos - 1 already in: a draft ran it)
  if (M.tap_pos == pos - 1) {
    const auto t0 = clk::now();
    Times* keep = T;
    T = &M.t;
    mtp_state(*S);
    mtp_layer(pos - 1, tok, M.tap.data(), !M.kv_only);
    T = keep;
    M.ms_feed += ms_since(t0);
  }
  M.done = pos;  // (a position without its streams, after a restore that had none, is left as it is: drafts only)
}

// x_s = fc_embedding(norm_e(e)) + fc_hidden(norm_h(h)_s), then the decoder layer at position p (qwen4_exp.h)
void Flash::mtp_layer(int p, int32_t tok, const float* h, bool full) {
  Mtp& M = *mtp;
  const int H = c.H, N = c.N(), L = c.NL;
  Pool& pool = *core->pool;
  float* x = M.x.data();
  const auto tf = clk::now();
  {  // the input fusion
    std::vector<float>& en = M.y;  // (scratch)
    rows.row(tok, M.blk.data());
    rmsnorm(M.blk.data(), M.nemb, H, c.eps, en.data());
    M.xe2.reset(H);
    if (!ref) M.xe2.prep(en.data(), H);
    rmsnorm(h, M.nhid, N, c.eps, M.nh.data());  // one RMSNorm over all HC x H values (sglang's GemmaRMSNorm(hc * hidden))
    // fc_embedding, and fc_hidden over the HC streams in one pass over its rows (each stream's rows as one product alone)
    const XQ* xq[64];
    const float* xf[64];
    float* xo[64];
    for (int s = 0; s < c.HC; s++) {
      const float* ns = M.nh.data() + (size_t)s * H;
      M.xs[s].reset(H);
      if (!ref) M.xs[s].prep(ns, H);
      xq[s] = &M.xs[s].q, xf[s] = ns, xo[s] = x + (size_t)s * H;
    }
    const XQ* xe[1] = {&M.xe2.q};
    const float* fe[1] = {en.data()};
    float* oe[1] = {M.fe.data()};
    JobN jf[2] = {{&M.fce, 1, xe, fe, oe}, {&M.fch, c.HC, xq, xf, xo}};
    run_rows_n(pool, jf, 2, 32, ref, &T->bytes_res);
    for (int s = 0; s < c.HC; s++)
      for (int i = 0; i < H; i++) x[(size_t)s * H + i] = M.fe[i] + x[(size_t)s * H + i];
  }
  T->embed += ms_since(tf);  // (the draft head's own times: the input fusion under embed)
  const Lw& W = lw[L];
  float inj1[64], inj2[64];
  hc_step(W.ahc, x, M.mix.data(), inj1);
  if (!full) {  // the K, V and indexer key of position p only (qsa_step's projections and qsa_kv's writes)
    float* qp = buf.data();
    float* kp = qp + 2 * c.NQ * c.HD;
    float* vp = kp + c.NKV * c.HD;
    float* ixq = vp + c.NKV * c.HD;
    float* q = ixq + (c.IXH + 1) * c.IXD;
    float* gate = q + c.NQ * c.HD;
    std::fill(qp, qp + 2 * c.NQ * c.HD, 0.f);
    Job jb[3] = {{&W.k, &xin.q, M.mix.data(), kp}, {&W.v, &xin.q, M.mix.data(), vp}, {&W.ix, &xin.q, M.mix.data(), ixq}};
    XBuf* qs[1] = {&xin};
    const float* xs[1] = {M.mix.data()};
    const int ks[1] = {H};
    run_rows_q(pool, jb, 3, 32, ref, &T->bytes_res, qs, xs, ks, 1);
    qsa_kv(L, p, qp, kp, vp, ixq, q, gate);
    if ((p + 1) % c.ratio == 0) pool_key(L, p / c.ratio);
    M.kvonly++;
    return;
  }
  qsa_step(L, M.mix.data(), M.blk.data(), p);
  for (int s = 0; s < c.HC; s++)
    for (int i = 0; i < H; i++) x[(size_t)s * H + i] = __builtin_fmaf(M.blk[i], inj1[s], x[(size_t)s * H + i]);
  hc_step(W.mhc, x, M.mix.data(), inj2);
  const auto te = clk::now();
  mtp_moe(M.mix.data(), M.blk.data());
  T->experts += ms_since(te);
  for (int s = 0; s < c.HC; s++)
    for (int i = 0; i < H; i++) x[(size_t)s * H + i] = __builtin_fmaf(M.blk[i], inj2[s], x[(size_t)s * H + i]);
  std::memcpy(M.o.data(), x, sizeof(float) * N);
  M.full++;
}

// The layer's MoE: the released router (softmax over every expert, the top k, renormalised), its experts in memory
// (SwiGLU), the shared expert with its sigmoid scalar gate; the picks summed in pick order, then the shared expert
void Flash::mtp_moe(const float* x, float* y) {
  Mtp& M = *mtp;
  const int H = c.H, K = c.K, I = M.I, SI = c.SI, NE = c.NE, KI = std::max(I, SI);
  const Lw& W = lw[c.NL];
  Pool& pool = *core->pool;
  M.xh.reset(H);
  if (!ref) M.xh.prep(x, H);
  float sgv = 0;
  {
    Job jr[2] = {{&W.router, &M.xh.q, x, M.rl.data()}, {&W.shgate, &M.xh.q, x, &sgv}};
    run_rows(pool, jr, 2, 16, ref, &T->bytes_res);
  }
  float mx = -INFINITY;
  for (int e = 0; e < NE; e++) mx = std::max(mx, M.rl[e]);
  double zs = 0;
  for (int e = 0; e < NE; e++) zs += std::exp((double)(M.rl[e] - mx));
  std::vector<int> idx(NE);
  for (int e = 0; e < NE; e++) idx[e] = e;
  std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return M.rl[a] > M.rl[b] || (M.rl[a] == M.rl[b] && a < b); });
  float wk[64], ws = 0;
  for (int k = 0; k < K; k++) ws += (wk[k] = (float)(std::exp((double)(M.rl[idx[k]] - mx)) / zs));
  if (c.norm_topk)
    for (int k = 0; k < K; k++) wk[k] /= ws;
  // gate and up of every pick and of the shared expert, then their down projections
  std::vector<Job> j1;
  for (int k = 0; k < K; k++) {
    const auto& E = M.ex[idx[k]];
    float* g = M.act.data() + (size_t)(2 * k) * KI;
    j1.push_back({&E[0], &M.xh.q, x, g});
    j1.push_back({&E[1], &M.xh.q, x, g + KI});
  }
  float* gs = M.act.data() + (size_t)(2 * K) * KI;
  j1.push_back({&W.sg, &M.xh.q, x, gs});
  j1.push_back({&W.su, &M.xh.q, x, gs + KI});
  run_rows(pool, j1.data(), (int)j1.size(), 16, ref, &T->bytes_res);
  std::vector<Job> j2;
  for (int k = 0; k <= K; k++) {
    const int n = k < K ? I : SI;
    float* g = M.act.data() + (size_t)(2 * k) * KI;
    for (int i = 0; i < n; i++) g[i] = silu(g[i]) * g[KI + i];
    M.xd[k].reset(n);
    if (!ref) M.xd[k].prep(g, n);
    j2.push_back({k < K ? &M.ex[idx[k]][2] : &W.sd, &M.xd[k].q, g, M.ya[k].data()});
  }
  run_rows(pool, j2.data(), (int)j2.size(), 16, ref, &T->bytes_res);
  const float sg = sigm(sgv);
  for (int i = 0; i < H; i++) {
    float acc = 0;
    for (int k = 0; k < K; k++) acc = __builtin_fmaf(wk[k], M.ya[k][i], acc);
    y[i] = acc + sg * M.ya[K][i];
  }
}

// The drafted token from the final mixer's output: the screened head (exact top-k rows of the 8-bit head; k = 1 for
// greedy, the sampler's k when one is set) when the model has built it, else the full head. prob: the top row's softmax
// over the rows computed (over every row with the full head; with the screened head an upper bound of the true value)
int Flash::mtp_head(const float* xf, int k, float* lg, float* prob) {
  Mtp& M = *mtp;
  const auto th = clk::now();
  const int VO = mi.vocab_out > 0 ? mi.vocab_out : c.V;
  M.xh.reset(c.H);
  if (!ref) M.xh.prep(xf, c.H);
  int best = 0, rows = VO;
  if (fast_head && !ref && k >= 1) {
    if (M.vocab > 0 && M.vocab < VO) rows = M.vocab;
    best = sh.run(*core->pool, M.xh.q, std::min(k, ScreenHead::KMAX), lg, 0.f, rows);
    const int nx = rows < VO ? (int)M.extra.size() : 0;
    if (nx) {  // the context's ids above the rows screened: their exact rows (the full head's row kernel)
      M.xv.resize(nx);
      auto one = [&](int i) {
        mv_aff8s_i16(head.c, head.srows, (const _Float16*)head.s, (const _Float16*)head.b, head.cols, M.extra[i], M.extra[i] + 1, M.xh.q, &M.xv[i]);
      };
      if (nx <= 256) {
        for (int i = 0; i < nx; i++) one(i);
      } else {
        parallel_for(*core->pool, (nx + 127) / 128, [&](int ch) {
          for (int i = ch * 128; i < std::min(nx, ch * 128 + 128); i++) one(i);
        });
      }
      for (int i = 0; i < nx; i++) {
        const int r = M.extra[i];
        lg[r] = M.xv[i];
        if (lg[r] > lg[best] || (lg[r] == lg[best] && r < best)) best = r;
      }
    }
  } else {
    if (!ref && k >= 1 && M.vocab > 0 && M.vocab < VO) rows = M.vocab;
    Weight hsub = head;
    hsub.rows = rows;
    Job jh = {&hsub, &M.xh.q, xf, lg};
    run_rows(*core->pool, &jh, 1, 64, ref, &T->bytes_res);
    for (int r = 1; r < rows; r++)
      if (lg[r] > lg[best]) best = r;
    const int nx = rows < VO ? (int)M.extra.size() : 0;
    if (nx) {
      M.xv.resize(nx);
      auto one = [&](int i) { mv(head, M.extra[i], M.extra[i] + 1, &M.xh.q, xf, &M.xv[i], ref); };
      if (nx <= 256) {
        for (int i = 0; i < nx; i++) one(i);
      } else {
        parallel_for(*core->pool, (nx + 127) / 128, [&](int ch) {
          for (int i = ch * 128; i < std::min(nx, ch * 128 + 128); i++) one(i);
        });
      }
      for (int i = 0; i < nx; i++) {
        const int r = M.extra[i];
        lg[r] = M.xv[i];
        if (lg[r] > lg[best] || (lg[r] == lg[best] && r < best)) best = r;
      }
    }
  }
  double zs = 0;
  for (int r = 0; r < rows; r++)
    if (std::isfinite(lg[r])) zs += std::exp((double)(lg[r] - lg[best]));
  if (rows < VO)
    for (int r : M.extra) zs += std::exp((double)(lg[r] - lg[best]));
  if (prob) *prob = (float)(1.0 / zs);
  T->head += ms_since(th);
  return best;
}

// draft_head (model.h): positions S->pos - 1 (the last committed one, its next token tok) then the chain
int Flash::draft_head(int32_t tok, int max, float thr, int32_t* out, float* prob, float* logits1) {
  if (!mtp || !S) return 0;
  Mtp& M = *mtp;
  const int n = S->pos, N = c.N(), H = c.H;
  if (n < 1 || M.tap_pos != n - 1 || max < 1) return 0;
  const auto t0 = clk::now();
  Times* keep = T;
  T = &M.t;
  mtp_state(*S);
  mtp_seen(tok);
  std::vector<float> h(M.tap);  // the chain's h: the main model's streams, then the layer's own
  if (mtp_tap_dump) {
    const int32_t pt[2] = {n - 1, tok};
    fwrite(pt, 4, 2, mtp_tap_dump);
    fwrite(h.data(), 4, N, mtp_tap_dump);
    fflush(mtp_tap_dump);
  }
  int32_t cur = tok, got = 0;
  for (int k = 0; k < max && n - 1 + k < S->ctx; k++) {
    mtp_layer(n - 1 + k, cur, h.data(), true);
    if (k == 0) M.done = std::max(M.done, n);  // position n - 1: committed data, kept
    hc_step(M.fin, M.o.data(), M.xf.data(), nullptr);
    float pr = 1.f;
    int d;
    if (logits1 && k < std::max(1, M.logits_depths)) {  // the port check: the full head's logits, its argmax drafted
      const bool fh = fast_head;
      fast_head = false;
      d = mtp_head(M.xf.data(), 0, logits1 + (size_t)k * c.V, &pr);
      fast_head = fh;
    } else {
      d = mtp_head(M.xf.data(), M.head_k, M.lg.data(), &pr);
      if (mtp_prob_dump) {  // the check: the full head's argmax and probability beside the draft's
        std::vector<float> lf(c.V);
        const bool fh = fast_head;
        fast_head = false;
        float pf = 0;
        const int b = mtp_head(M.xf.data(), 0, lf.data(), &pf);
        fast_head = fh;
        const int32_t rec[4] = {n - 1, k, d, b};
        fwrite(rec, 4, 4, mtp_prob_dump);
        fwrite(&pr, 4, 1, mtp_prob_dump);
        fwrite(&pf, 4, 1, mtp_prob_dump);
        fflush(mtp_prob_dump);
      }
    }
    if (pr < thr) break;
    out[got] = d;
    if (prob) prob[got] = pr;
    M.drafted[std::min(k, 7)]++;
    got++;
    std::memcpy(h.data(), M.o.data(), sizeof(float) * N);
    cur = d;
    if (draft_more && got < max && !draft_more(got, pr)) break;  // (the caller's cost rule: the next draft would not pay)
  }
  (void)H;
  if (M.ngram_ahead && got > 0) {  // the verify pass's positions (tok, then the drafts): their n-gram rows by token id
    std::vector<int64_t> r((size_t)(got + 1) * c.heads());
    int32_t ctx2[2] = {S->ng_ctx[0], S->ng_ctx[1]};
    for (int i = 0; i <= got; i++) {
      const int32_t t = i == 0 ? tok : out[i - 1];
      ng.rows(ctx2, t, r.data() + (size_t)i * c.heads());
      ctx2[0] = ctx2[1], ctx2[1] = t;
    }
    M.ng_ahead = ngs.issue(r.data(), (int)r.size());
  }
  T = keep;
  M.calls++;
  M.ms += ms_since(t0);
  return got;
}

}  // namespace qwen4
}  // namespace dm
