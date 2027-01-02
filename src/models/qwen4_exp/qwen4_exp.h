// Qwen3.8-Flash-Next (qwen4_exp) and Qwen4-35B-A3B (qwen4_moe, the same architecture at other sizes): the model's private declarations, shared by the decode path (qwen4_exp.cpp) and the
// batched prefill (prefill.cpp). Every per-position piece of arithmetic is one function both paths call, and the matrix
// products go through kernels that give the same bits for one position or many (weights.h mv / mv_multi, the GPU split),
// so a prefill leaves the state a run of single steps leaves, bit for bit.
//
// The architecture (transformers' modeling_qwen4_exp):
//   h = 4 copies of the token's embedding row: the hyper-connection streams [HC, H]
//   per layer L:  (the PLE layer only) h += PLE(h, the token's n-gram rows)
//                 x, inj = GatedResidual_attn(h);  h_s += inj_s * mixer(x)     mixer: Gated DeltaNet or QSA attention
//                 x, inj = GatedResidual_mlp(h);   h_s += inj_s * MoE(x)       the MoE runs in the core (Core::moe_step)
//   logits = lm_head(GatedResidual_final(h))
// GatedResidual: normed = per-stream RMSNorm (weight + 1); mix = sigmoid(up(silu(down(normed) / HC))); x = mean over the
// streams of mix * normed; inj = 2 sigmoid(inject(normed) / HC).
// QSA attention: gated attention (q / k RMSNorm, partial RoPE, sigmoid output gate) over every visible position while
// they are within the indexer budget, else over the indexer's top budget / ratio blocks of `ratio` keys plus the incomplete
// tail block (block scores: relu(q_h . pooled block key) summed over the indexer heads / sqrt(head dim); the pooled key is
// the RMSNormed mean of the block's raw indexer keys, rotated at the block's first position; ties: the earlier block).
// PLE: the n-gram rows (16 = 2 n-gram sizes x 8 heads, hashed from the token and its two predecessors) give a value and
// one key per stream; a signed-square-root gate per stream; plus a dilated depthwise convolution of the gated values.
//
// Precision: the streams, norms, recurrent states and every intermediate in fp32; weights as stored (8-bit resident,
// 4-bit experts, bf16 router and small gates, int8 n-gram rows exactly widened); matvec activations I16 by default. K and
// V and the raw indexer keys in fp16 (fp32 in the reference path, --prec f32).
#pragma once
#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "../common/gdn.h"
#include "dmeng/model.h"
#include "dmeng/prefill.h"
#include "dmeng/rowstore.h"
#include "dmeng/screen_head.h"
#include "dmeng/sticky_gates.h"
#include "../../core/gpu_split.h"

namespace dm {
struct GpuGemm;
namespace qwen4 {

struct FCfg {
  int H = 0, HC = 4, LOW = 0, NL = 0, NE = 0, K = 0, I = 0, SI = 0, norm_topk = 1;
  int rec_bits = 4;                                 // the expert records' affine codes: 4 (two per byte) or 8; groups of 64
  std::string rec_kind = "affine";                  // or fp8_b128 / fp8_b128_f32: E4M3 codes, a bf16 / fp32 scale per 128 x 128 block
  size_t lite_rec = 0, lite_off[3] = {0}, lite_soff[3] = {0}, lite_boff[3] = {0};  // light copies, affine 4-bit (0: none)
  std::string lite_file;
  bool ng_fp8 = false;   // n-gram rows: E4M3 codes as released with one scale for the table (else int8 + fp16 scale per row)
  float ng_scale = 1.f;  // ... that scale (the release's bf16 weight_scale)
  bool ng_aff4 = false;  // n-gram rows: 4-bit codes with an fp16 scale and bias per row (aff4_row_ngram)
  int NKH = 0, NVH = 0, DK = 0, DV = 0, CK = 0;     // Gated DeltaNet
  int NQ = 0, NKV = 0, HD = 0, ROT = 0;             // QSA attention (ROT: rotary dims, half-split)
  int IXH = 0, IXKV = 1, IXD = 0, budget = 0, ratio = 0;
  int ple = -1, ple_dim = 0, ple_ck = 4, ng_size = 3, hpn = 0, ng_div = 128, eos = 0;
  int64_t ng_base = 0, ng_seed = 0, ng_rows = 0, ng_rpp = 0;
  int ng_parts = 0, ng_dim = 0, ng_bpr = 0, V = 0;
  float eps = 1e-6f;
  double theta = 1e7;
  bool sigmoid_gate = true;
  std::string family = "qwen4_exp";               // cfg model: qwen4_exp or qwen4_moe (the same code)
  std::string types, ng_files, emb_file, layer_file;  // types: 'L' Gated DeltaNet, 'Q' QSA attention
  size_t rec = 0, off[3] = {0}, soff[3] = {0}, boff[3] = {0};
  long emb_off = 0;
  int N() const { return HC * H; }
  int conv_dim() const { return 2 * NKH * DK + NVH * DV; }
  int heads() const { return (ng_size - 1) * hpn; }  // n-gram rows per token
  int pstate() const { return (ple_ck - 1) * ng_size; }  // PLE convolution state (positions)
  bool from(const ResFile& R, std::string& err);
};

struct HCw {  // a GatedResidual: grouped norm weight (+1) [HC H], low-rank mix [LOW, HC H] and [HC H, LOW], injection [HC, HC H]
  const float* norm = nullptr;
  Weight down, up, inj;  // inj.kind NONE: the final mixer (no injection)
};

struct Lw {
  bool lin = true, ple = false;
  HCw ahc, mhc;
  Weight qkv, z, wa, wb, o;  // Gated DeltaNet (o: also the QSA output projection)
  gdn::Weights g;
  Weight q, k, v, ix;        // QSA
  const float *qn = nullptr, *kn = nullptr, *ixqn = nullptr, *ixkn = nullptr;
  Weight router, sg, su, sd, shgate;
  Weight pk, pv;             // PLE
  const float *pnk = nullptr, *pnq = nullptr, *pnc = nullptr, *pconv = nullptr;
};

struct LState {
  AlignedVec<float> conv, S;           // Gated DeltaNet: [CK - 1, C] oldest first, [NVH, DV, DK]
  _Float16 *K = nullptr, *V = nullptr; // QSA: [NKV, ctx, HD]
  float *Kf = nullptr, *Vf = nullptr;  // ... fp32 (reference path)
  _Float16* ixk = nullptr;             // raw indexer keys [ctx, IXD]
  float* ixkf = nullptr;               // ... fp32 (reference path)
  float* ixp = nullptr;                // pooled block keys [ctx / ratio, IXD], normed and rotated (fp32)
  size_t kv_bytes = 0, ix_bytes = 0, ixp_bytes = 0;
};

struct FState : State {
  std::vector<LState> ls;
  std::vector<float> pconv;  // the PLE convolution state [pstate, HC H], oldest first
  int32_t ng_ctx[2] = {0, 0};  // id(t - 2), id(t - 1): the n-gram history (EOS before the first token)
  int ctx = 0;
  const uint64_t uid = next_uid();  // (an address can come back with another state's memory: Flash::gpu_pass)
  static uint64_t next_uid() {
    static std::atomic<uint64_t> u{0};
    return ++u;
  }
  ~FState() override {
    for (auto& s : ls) {
      free_region((uint8_t*)s.K, s.kv_bytes);
      free_region((uint8_t*)s.V, s.kv_bytes);
      free_region((uint8_t*)s.Kf, s.kv_bytes);
      free_region((uint8_t*)s.Vf, s.kv_bytes);
      free_region((uint8_t*)s.ixk, s.ix_bytes);
      free_region((uint8_t*)s.ixkf, s.ix_bytes);
      free_region((uint8_t*)s.ixp, s.ixp_bytes);
    }
  }
};

// the n-gram hash (transformers' Qwen4ExpTextNGramEmbedding)
struct NGramHash {
  int ngram_size = 3, hpn = 8, heads = 16, eos = 0;
  std::vector<uint64_t> mult;        // [ngram_size]
  std::vector<int64_t> sizes, offs;  // [heads]
  int64_t padded = 0;                // rows of the table
  void build(int vocab, int ngram_size, int hpn, int64_t base, int divisor, int ple_index, uint64_t seed, int eos);
  // rows [heads] of token `cur` after ctx[0] = id(t - 2), ctx[1] = id(t - 1)
  void rows(const int32_t* ctx, int32_t cur, int64_t* out) const;
};

// Qwen4's MTP layer as the engine's draft head (mtp.cpp; set_option draft_head). From sglang's qwen4_exp_mtp.py
// (Qwen4ExpForCausalLMMTP, main, 2026-12): at position p the input streams are fc_embedding(norm_e(embed(x_{p+1}))) +
// fc_hidden(norm_h(h_p)_s) per stream s, with h_p the main model's final streams [HC, H] before its final mixer and
// norm_h one RMSNorm over all HC x H values (GemmaRMSNorm(hc * hidden); llama.cpp normalises per stream instead); then
// one QSA decoder layer with hyper-connections and its own MoE (no PLE), its own final mixer, the model's output head.
// A chained draft feeds the layer's own output streams as h with the drafted token, one position later (the positions
// are the main model's: sglang's draft extend shifts the ids left and keeps the positions). Committed positions are fed
// as they are committed (the K, V and indexer key only, by default: mtp_kv_only), the last committed position's streams
// kept until its next token is known; a draft runs that position in full, then the chain on speculative positions,
// which the committed ones overwrite later.
struct Mtp {
  ResFile R;
  HCw fin;
  Weight fce, fch;
  const float *nemb = nullptr, *nhid = nullptr;
  std::vector<std::array<Weight, 3>> ex;  // [NE] the layer's routed experts in memory (4-bit affine): gate, up, down
  int NE = 0, I = 0;
  std::vector<float> tap;  // the streams [N] of position tap_pos (-1: none) whose next token is not yet known
  int tap_pos = -1, done = 0;  // positions [0, done) have the layer's K, V and indexer key from committed data
  std::vector<float> vtap;  // a verify pass's streams [TMAX][N] and ids, fed at commit
  int32_t vid[8] = {0};
  int vn = 0, vpos0 = 0;
  bool kv_only = true;      // committed positions: the K, V and indexer key only (the rest of the layer is not needed)
  int head_k = 1;           // the screened head's k for drafts (greedy 1; the sampler's k when one is set)
  int logits_depths = 0;    // the port check: every depth's logits from the full head into logits1 [depths][V]
  bool ngram_ahead = true;  // the drafted positions' n-gram rows read while the verify pass is prepared (their ids are known)
  // drafts through the screened head over a part of the vocabulary: rows [0, vocab) (byte-level BPE ids run roughly by
  // merge order, so the common tokens come first), plus every id at or above it seen in the context (the committed
  // tokens: rare words that come back), at most XMAX of them, the oldest replaced. 0: every row. Drafts only propose (the
  // verify pass decides every token), so the outputs do not depend on it; the head's bytes per draft do
  int vocab = 65536;
  static constexpr int XMAX = 4096;
  std::vector<uint8_t> seen;   // [V] 1: the id is in extra
  std::vector<int32_t> extra;  // the context's ids at or above vocab
  std::vector<float> xv;       // their logits
  int xnext = 0;
  std::shared_ptr<RowStore::Batch> ng_ahead;  // (held until the next draft: the reads land in the file cache meanwhile)
  std::vector<float> x, o, mix, blk, fe, nh, xf, lg, rl, act, y;
  std::vector<std::vector<float>> ya;  // per pick: the expert's activation and output
  XBuf xh, xe2;                         // inputs: the layer's [H], the embedding's norm [H]
  std::vector<XBuf> xs;                 // each stream's norm [H] (fc_hidden over the HC streams in one pass)
  std::vector<XBuf> xd;                 // per pick: the down projection's input [I]
  Times t;                              // the layer's own stages (the model's counters keep the main model's)
  long full = 0, kvonly = 0, calls = 0, drafted[8] = {0};
  double ms = 0, ms_feed = 0;
};

// the prompt path's state of this model (the shared options, the scratch bound among them: dmeng/prefill.h PrefillOpts,
// their values from the manifest)
struct PrefillExtra {
  bool fast = false;        // the prefill running now takes the fast path (PrefillOpts::fast, fast mode)
  int moe_block = 0;        // its MoE blocks (positions)
  double gdn_ms = 0, qsa_ms = 0;  // the attention cores of the prefill running now: Gated DeltaNet, QSA
};

struct Flash : Model {
  FCfg c;
  ResFile R;
  ModelInfo mi;
  Core* core = nullptr;
  Prec prec = Prec::I16;
  bool ref = false;
  Mem res_mem = Mem::MLOCK;
  std::string dir;
  std::vector<Lw> lw;
  HCw fin;
  Weight head;
  std::vector<MoeView> views;
  gdn::Dims gd;
  EmbedRows rows;
  NGramHash ng;
  RowStore ngs;
  std::shared_ptr<RowStore::Batch> ng_cur;  // the current step's rows (issued at its start)
  std::vector<float> rope_inv;              // [ROT / 2] inverse frequencies
  FState* S = nullptr;
  Times* T = nullptr;
  // decode scratch
  XBuf xin, xlo, xatt, xe;
  std::vector<float> hyp, nrm, mix, blk, lo, up, emb, lgts, buf, att, ple_e, ple_out, x;
  std::vector<int> sel_;  // the keys the current QSA query attends to
  int greedy_ = -1;
  bool fast_head = false;
  int head_topk = 0;
  ScreenHead sh;
  StickyGates sticky_gates;
  // run-ahead (Core::run_ahead)
  std::vector<float> ra_hyp, ra_mix, ra_blk, ra_lg, ra_inj2;
  XBuf ra_xq;
  const float* cur_inj2 = nullptr;  // the MLP injection weights of the layer whose MoE runs now
  int run_ahead_step(int L, const float* ypart, int32_t* picks, int maxk);
  // the run-ahead of one position from its own streams, MoE injection weights, position and n-gram rows (null: the step's)
  int run_ahead_at(int L, const float* ypart, const float* hy, const float* inj2, int pos, const uint8_t* ngd, int32_t* picks, int maxk);
  // a verify pass's run-ahead (set_option verify_run_ahead; Core::run_ahead_chunk): all of the pass's positions at once
  // (the multi-vector kernels read each row once), picks [n][maxk], counts in np; rac_: the pass's positions, set by
  // span_run around each layer's MoE
  int run_ahead_multi(int L, int n, const float* const* yp, int32_t* picks, int* np, int maxk);
  std::vector<float> rm_hyp, rm_mix, rm_blk, rm_proj, rm_cv, rm_att, rm_lg;
  std::vector<XBuf> rm_xa, rm_xb;
  std::vector<std::vector<int>> rm_sel;
  struct RaChunk {
    const float* hyp = nullptr;  // [n][N] streams
    const float* inj = nullptr;  // [n][64] MoE injection weights
    const uint8_t* ng = nullptr;  // the n-gram rows of position 0 (each position's nh rows after the last's)
    int pos0 = 0, n = 0;
  } rac_;
  bool ver_ra = false;
  // prefill
  PrefillOpts po;
  PrefillExtra px;
  GpuShare gpu;  // the GPU's share of the prompt path (dmeng/prefill.h)
  GpuSplitAcct gacct;
  long n_chunks = 0;
  std::vector<size_t> fixed_off;  // [NL] offset of a Gated DeltaNet layer's states in the fixed blob
  size_t fixed_ple = 0, fixed_ng = 0;
  struct Span;                    // prefill.cpp
  std::shared_ptr<Span> sp;
  // multi-position verify of drafted tokens (prefill.cpp): the batched pass over n <= TMAX positions, every position's
  // logits kept, the Gated DeltaNet's states written to second buffers so commit(a) keeps a positions without a copy
  static constexpr int TMAX = 8;
  // the Gated DeltaNet layers' second state buffers [NL]: a GPU or verify pass writes them, lin_swap makes them the state's
  std::vector<AlignedVec<float>> altc, alts;
  void lin_alts();  // sized as the state's
  void lin_swap();
  struct Ver;
  std::shared_ptr<Ver> V;
  int gpu_decode = -1;
  GpuDecodeStats gpu_stats;
  struct DecConst {
    bool ready = false, ok = false;
    std::string why;  // !ok: what the GPU does not take
    size_t fin_nw = 0;
    struct L { size_t ahc_nw = 0, mhc_nw = 0, g_conv = 0, g_A = 0, g_dt = 0, g_gn = 0, qn = 0, kn = 0, ixqn = 0, ixkn = 0; };
    std::vector<L> lw;
  } dc_;
  uint64_t gpu_state_ = 0;  // the state (FState::uid) whose memory the GPU's buffers wrap
  int gpu_win_ = 0;         // GPU-routed layers per command buffer (gpu_pass; 0: not yet set)
  bool gpu_pass(const int32_t* ids, int n, Want want, Ver* ver);
  // the MTP draft head (mtp.cpp); null until set_option("draft_head")
  std::unique_ptr<Mtp> mtp;
  bool mtp_kv_only = true;
  int mtp_vocab = 16384;  // Mtp::vocab (set_option draft_vocab)
  // a verify pass's early names of the next layer (set_option verify_names): 0 none (the default: on the real model the
  // released router's names of a 2-4 position pass read about twice the bytes the pass needs and slowed the pass by
  // 2-18 ms against none), -1 the prompt path's rule (PrefillOpts::names_for), 2 the router
  int ver_names = 0;
  FILE* mtp_tap_dump = nullptr;
  FILE* mtp_prob_dump = nullptr;  // checks: every draft: int32 pos, int32 depth, int32 draft, int32 the full head's argmax,
                                  // float its probability as drafted (the screened head's), float the full head's  // checks: every draft_head call writes int32 pos, int32 tok, its input streams float [N]
  bool load_mtp(std::string& err);
  void mtp_seen(int32_t tok);                 // a committed token, for the drafts' vocabulary (Mtp::vocab)
  void mtp_state(FState& s);                  // its K / V / indexer state in s.ls[NL] (allocated on first use)
  void mtp_feed(int pos, int32_t tok);        // the token at pos is known: the pending streams of pos - 1 go in
  void mtp_tap(int pos, const float* streams);  // the final streams of committed position pos
  // one position of the layer: input streams from (tok, h) at position p; full: the whole layer and its output streams
  // into M.o (else the K, V and indexer key only)
  void mtp_layer(int p, int32_t tok, const float* h, bool full);
  void mtp_moe(const float* x, float* y);
  int mtp_head(const float* xf, int k, float* lg, float* prob);  // the drafted token from the final mixer's output
  int draft_head(int32_t tok, int max, float thr, int32_t* out, float* prob, float* logits1) override;
  size_t draft_head_bytes() const override;
  int ver_best[TMAX] = {-1, -1, -1, -1, -1, -1, -1, -1};  // the screened head's argmax per position of the last verify

  Flash();
  ~Flash() override;
  const ModelInfo& info() const override { return mi; }
  bool load(const LoadOpts& o, std::string& err) override;
  bool bind(Core& core, std::string& err) override;
  std::unique_ptr<State> new_state(int ctx_max, std::string& err) override;
  void reset(State& s) override;
  size_t fixed_bytes(const State& s) const override;
  size_t pos_bytes() const override;
  bool save_fixed(const State& s, void* dst) const override;
  bool load_fixed(State& s, const void* src, int pos) override;
  bool save_pos(const State& s, int p0, int p1, void* dst) const override;
  bool load_pos(State& s, int p0, int p1, const void* src) override;
  void step(State& s, int32_t id, Want want) override;
  bool prefill(State& s, const int32_t* ids, int n, bool want_logits, const std::vector<int>& capture, const LM::StateSink& sink,
               PrefillStats* st, const std::atomic<bool>* cancel) override;
  bool verify(State& s, const int32_t* ids, int n, Want want) override;
  void commit(State& s, int a) override;
  const float* logits_at(int i) const override;
  const std::vector<float>& logits() const override { return lgts; }
  int greedy() const override { return fast_head ? greedy_ : -1; }
  const float* router_emb() const override { return emb.data(); }
  bool set_option(const std::string& name, const std::string& value, std::string& err) override;
  std::string stats_json(int ntok) const override;
  void reset_stats() override;
  ModelMem mem(const State& s) const override;
  // light draft heads (draft.h LightHeadSource), as the other families: the output head's input of the last step (i < 0)
  // or of position i of the last verify, and the full head's argmax with its top-1 probability
  const float* final_hidden(int i) const override;
  void set_dflash_taps(const std::vector<int>& tap_ids) override {
    df_taps = tap_ids;
    df_tap_step.assign(df_taps.size() * c.H, 0.f);
  }
  const float* dflash_tap(int i = -1) const override;
  int dflash_prefill_count() const override { return df_pf_n; }
  const float* dflash_prefill_tap(int i) const override {
    return i >= 0 && i < df_pf_n && !df_taps.empty() ? df_pf_tap.data() + (size_t)i * df_taps.size() * c.H : nullptr;
  }
  bool embed_row(int32_t tok, float* out) const override;
  int head_argmax(const float* hn, float* conf, int vocab_limit = 0, const uint32_t* row_ids = nullptr) override;
  int head_argmax_n(const float* hns, int n, int32_t* out_ids, float* out_conf, int vocab_limit = 0,
                    const uint32_t* row_ids = nullptr) override;
  std::vector<float> head_in, dh_lg;  // the last step's head input [H] (head_step); head_argmax's logits
  std::vector<int> df_taps;
  std::vector<float> df_tap_step, df_tap_ver, df_pf_tap;
  int df_pf_n = 0;
  XBuf dh_x;

  // ---- per-position pieces, shared by decode and prefill
  // the n-gram rows of token cur after the context: ids into out[heads]
  void ng_rows(const int32_t* ctx, int32_t cur, int64_t* out) const { ng.rows(ctx, cur, out); }
  // a row's bytes -> its values (int8 code x fp16 scale, exact in fp32)
  void ng_row(const uint8_t* rec, float* out) const;
  // GatedResidual, after its products: normed (per-stream norms) -> mixed [H] and inj [HC] from down / up / inject rows
  void hc_norm(const HCw& w, const float* hyper, float* normed) const;
  void hc_lo(float* lo) const;  // silu(lo / HC), in place
  bool fast_sigm() const { return !ref && core->ns.on && core->ns.read_w > 0; }  // fast mode: the mixers' sigmoid in NEON lanes (exact & w=0 keep expf's bits)
  void hc_mix(const float* normed, const float* up, const float* inj_raw, float* mixed, float* inj) const;
  // the PLE after its products: key [HC H] (raw), value [H], hyper -> gated and normed [HC H]; then per channel the
  // convolution over [state, normed] (silu), the state moving by one (commit) or not
  void ple_gate(const Lw& w, const float* key, const float* value, const float* hyper, float* gated, float* normed) const;
  float ple_conv(const Lw& w, float* st, const float* normed, int ch, bool commit) const;
  // QSA, one position after its projections: the indexer query (normed, rotated) and the raw key; K and V into the cache.
  // qp: the q projection [NQ, 2 HD] (normed + rotated into q [NQ, HD], its second halves copied into gate [NQ, HD]),
  // kp, vp [NKV HD], ixq [(IXH + 1) IXD] (the indexer queries normed + rotated in place, then the raw key)
  void qsa_kv(int L, int pos, float* qp, const float* kp, const float* vp, float* ixq, float* q, float* gate);
  // the pooled key of block b (once its last position's raw key is in the cache)
  void pool_key(int L, int b) const;
  // the selected keys of position pos (ascending); par: the block scores on the pool (the decode path)
  void qsa_select(int L, int pos, const float* ixq, std::vector<int>& sel, bool par) const;
  // the attention of one query head over sel; o: [HD] (times the gate)
  void qsa_head(int L, int h, const float* q, const float* gate, const std::vector<int>& sel, float* o) const;
  void rope(float* x, int pos) const;
  // the per-layer decode blocks
  void hc_step(const HCw& w, const float* hyper, float* mixed, float* inj);
  // hc_step for m <= HC_MULTI positions in two fork-joins (a verify pass): each position's values are hc_step's for it;
  // scratch per position: nrm [N], xa (N), xb (LOW), lo [LOW], up [N]; inj_out: null for the final mixer
  static constexpr int HC_MULTI = 4;
  void hc_multi(const HCw& w, int m, const float* const* hyper, float* const* nrm, XBuf* xa, XBuf* xb, float* const* lo, float* const* up,
                float* const* mixed, float* const* inj_out);
  void gdn_step(int L, const float* x, float* y);
  void qsa_step(int L, const float* x, float* y, int pos = -1);  // pos < 0: S->pos
  void ple_step(int L, const float* hyper, float* out, bool commit, const uint8_t* ngd = nullptr);  // ngd: rows (null: the step's)
  void head_step(const float* x, Want want);
  // the batched prefill (prefill.cpp)
  // ver (a verify pass): every position's logits into it, the Gated DeltaNet states into its second buffers
  bool span_run(const int32_t* ids, int n, bool want_last, const std::vector<int>* capture, const LM::StateSink* sink,
                const std::atomic<bool>* cancel, const PrefillProgress* progress, int prog_base, int prog_total, Ver* ver = nullptr);
  std::string verify_json() const;
  size_t span_bytes() const;
  double sub_bytes_per_pos() const;
  double moe_bytes_per_pos() const;  // the fast path's MoE block (the GPU's buffers and the core's routing) per position
};

}  // namespace qwen4
}  // namespace dm
