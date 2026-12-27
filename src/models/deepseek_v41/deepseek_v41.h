#pragma once
#include "dmeng/kernels_batch.h"
#include "dmeng/model.h"
#include "dmeng/prefill.h"
#include "dmeng/screen_head.h"
#include "dmeng/sticky_gates.h"
#include "../../core/gpu_split.h"
#include <array>
#include <atomic>

namespace dm::deepseek_v41 {
// A read-only file mapping (the Engram row tables) or an anonymous zero-filled region (the KV cache: its pages are only
// reserved until positions fill them).
struct Mapping {
  void* data = nullptr;
  size_t bytes = 0;
  Mapping() = default;
  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;
  ~Mapping();
  bool open(const std::string&, size_t expected, std::string&);
  bool anon(size_t bytes, std::string&);
};
// What one position carries from layer to layer of its attention: the compressed groups the last index layer selected
// (sel[0, nsel)) and the candidate blocks the candidate layer chose (blk[0, nblk) of ncand blocks). The bitmap of the
// candidate blocks (Sequence::cand) is scratch: it holds the blocks of Sequence::cand_of, and a position whose bitmap
// is not there (another position of a chunk ran the candidate layer since) rebuilds it from blk first.
struct Sel {
  int* sel = nullptr;  // [index_topk] (a single step: Sequence::sel, the selection's scratch itself)
  int* blk = nullptr;  // [candidate_topk_blocks]
  int nsel = 0, ncand = 0, nblk = 0;
};
// Position-major caches keep partial compressor groups and index keys alongside KV.
// A prefix snapshot therefore needs no hidden global/shared-attention state.
// One position's slots (Flash::stride elements of _Float16, or of float on the reference path), per layer l:
//   kv [D]                                                       every layer
//   ckv [D], cgate [D] (compress ratio > 1 only), c [D], ik [ID] the KV source layers only (Layer::o_*)
// c / ik hold the pooled group at a group's last position and zeros elsewhere, so every byte of a position is written.
// A verify pass writes the slots of its positions; the ones commit() rolls back lie at or past pos, where nothing reads
// before a later position writes them again: the rollback is pos and the Engram history alone.
struct Sequence : State {
  const uint64_t uid = next_uid();  // (an address can come back with another state's memory: Flash::gpu_pass)
  static uint64_t next_uid() {
    static std::atomic<uint64_t> n{0};
    return ++n;
  }
  int ctx = 0;
  bool f16 = true;          // the cache's element type (Flash::f16 when the state was made)
  Mapping cache;            // ctx * stride elements
  std::vector<int64_t> history;
  // the indexer's per-step scratch, sized for the context (left uninitialised: written before read)
  std::unique_ptr<float[]> iscore, bscore;
  std::unique_ptr<int[]> sel, order;
  std::unique_ptr<uint8_t[]> cand;
  // the single step's choice (cur.sel = sel, cur.blk = blk) and whose candidate blocks `cand` holds
  Sel cur;
  std::vector<int> blk;
  const Sel* cand_of = nullptr;
};
struct Layer {
  Weight hc[2], qa, qb, kv, oa, ob, router, sg, su, sd;
  const float *base[2]{}, *scale[2]{}, *norm[2]{}, *qn{}, *kn{}, *sink{}, *bias{};
  Weight ckv, cgate, iq, ik, iw, ekv;
  const float *cn{}, *ikn{}, *eq{}, *ek{};
  const int64_t *mult{}, *primes{}, *offsets{};
  std::unique_ptr<Mapping> table, table_scales;
  int64_t rows = 0;
  float weight_scale = 1;
  int source = -1, index_source = -1, ratio = 0;
  // element offsets of this layer's slots inside one position (NONE: not stored for this layer)
  static constexpr size_t NONE = ~size_t(0);
  size_t o_kv = NONE, o_ckv = NONE, o_gate = NONE, o_c = NONE, o_ik = NONE;
};
struct Flash final : Model {
  ResFile R;
  EmbedRows embeddings;
  ModelInfo mi;
  Core* core = nullptr;
  Mem res_mem = Mem::MLOCK;
  Prec prec = Prec::I16;
  int H{}, NL{}, D{}, NH{}, QR{}, OG{}, OR{}, RD{}, window{}, IH{}, ID{}, topk{}, candidate{}, blocks{}, block_size{};
  int ng{}, nh{}, ed{}, pad{};
  float eps{}, hc_eps{};
  int sinkhorn = 20;
  std::vector<int> ratios;
  std::vector<Layer> layers;
  std::vector<MoeView> views;
  std::vector<float> emb, output, inv, cinv;
  const int64_t* token_map = nullptr;
  Weight head;
  const float* norm = nullptr;
  bool ref = false;
  bool f16 = true;    // KV cache element: _Float16 on the speed path, float on the reference path (set in bind)
  size_t stride = 0;  // elements per position (the compact layout of Sequence)
  // ---- per-token scratch, allocated once in bind (step() and its parts allocate nothing)
  XBuf xb;                  // the quantised input of every dense row phase (one input at a time)
  std::vector<XBuf> xo;     // wo_a's per-group inputs
  std::vector<float> h, hn, xv, yv;                       // mHC streams [4H] (and the next), block in / out [H]
  std::vector<float> qr, q, o, low, kvf, ckvf, gatef, cf, ikf, iqv, iwv, att, erows, ekvv;
  std::vector<const void*> keys;                          // this layer's attention keys (window + selected)
  std::vector<float> rope;  // [4][RD/2] cos / sin of position p, per frequency table (inv, cinv), forward
  std::vector<float> ropei; // the same for the inverse rotation
  std::vector<float> ropec; // [2][RD/2] the compressed group's position (computed when a group closes)
  float e4m3_lut[256]{};

  // ---- the screened output head (core ScreenHead): Want::GREEDY / Want::TOPK with the fast_head option (8-bit head,
  // I16 activations); its argmax and top k (rows, order, logits) are the full head's, bit for bit
  ScreenHead sh;
  StickyGates sticky_gates;
  bool fast_head = false;
  int head_topk = 0;  // Want::TOPK's k
  int greedy_ = -1;   // the screened head's argmax of the last step / kept position (-1: the full head's logits)
  int greedy() const override { return fast_head ? greedy_ : -1; }

  // ---- a chunk of positions in one pass (batched prefill, multi-position verify): layer-major, every dense projection
  // through the multi-input row kernels (run_rows_n: each input's rows mv's bits) and each layer's MoE through
  // Core::moe_chunk (each position's routing, experts and combination a single step's); the attention of a layer runs
  // position by position in order (a position reads the slots the earlier ones wrote), with the single step's code.
  // Every per-position piece of arithmetic is one out-of-line function both paths call: the state bits and logits of a
  // chunk are those of single steps.
  PrefillOpts po;
  GpuShare gpu;  // Metal GPU prefill split (GpuGemm exact / GpuHalf fast) for resident projections
  int gpu_decode = -1;
  bool gpu_dec_tried = false;
  GpuDecodeStats gpu_stats;
  GpuHalf* step_gh = nullptr;
  GpuHalf* dec_gpu(int n = 1);
  // ---- a step or a verify pass (n <= TMAX) in persistent command buffers (deepseek_v41.cpp, "the pass on the GPU"); false:
  // nothing of the state has changed, the CPU path computes it
  bool gpu_pass(Sequence& s, const int32_t* ids, int n, Want want, bool verify);
  bool gpu_const(GpuHalf&);
  struct GpuConst {  // the small tensors' places in GpuHalf's constant buffer, and the matrices' views
    bool ready = false, ok = false;
    std::string why;   // !ok: what the GPU does not take
    double bytes = 0;  // resident bytes a pass reads (the head aside)
    const void* rc = nullptr;  // the compensator's weights rc_* views (null: not on the GPU)
    struct L {
      size_t norm[2]{}, qn = 0, kn = 0, sink = 0, cn = 0, ikn = 0, eng = 0;
      std::vector<Weight> oa;      // wo_a's rows by group
      Weight rc_g, rc_u, rc_d;
    };
    std::vector<L> lw;
    size_t fnorm = 0;
  } gc_;
  uint64_t gpu_state_ = 0;  // Sequence::uid
  int gpu_win_ = 0;         // layers per command buffer (0: not yet set)
  GpuSplitAcct gacct;
  bool pf_fast = false, pf_verify = false;
  struct Span;   // the span's per-position arrays and the sub-chunk's scratch (deepseek_v41.cpp)
  std::shared_ptr<Span> sp;
  long n_chunks = 0;
  double pf_ms_attn = 0, pf_ms_moe = 0, pf_ms_dense = 0;  // the batched pass's wall ms by part (the prefill JSON)
  static constexpr int TMAX = 8;  // a verify pass's positions at most (Model::verify)
  static constexpr int VER_PACK = 9;  // a verify pass: the packed kernels (projections, experts) from this many positions
  struct Ver {
    bool live = false;
    int n = 0, pos0 = 0;
    Want want = Want::LAST;
    std::vector<float> lg;     // [TMAX][vocab] every position's logits
    std::vector<int64_t> hist; // [TMAX + 1][ng - 1] the Engram history before each position (and after the last)
    std::vector<float> embs;   // [TMAX][H] the embedding rows (the routers' `emb` of the last kept position)
    std::vector<float> fx;     // [TMAX][H] post-final-norm hidden states for DFlash context cache
    std::vector<float> df_tap; // [TMAX][n_tap][H]
    int best[TMAX] = {-1, -1, -1, -1, -1, -1, -1, -1};  // the screened head's argmax per position (-1: the full head's)
    double passes = 0, positions = 0, rollbacks = 0, res_bytes = 0, head_bytes = 0;
    double hb_last = 0;        // the last pass's full-head bytes (counted in Core::t.bytes_res; 0 when screened)
  } ver;

  const ModelInfo& info() const override { return mi; }
  bool load(const LoadOpts&, std::string&) override;
  bool bind(Core&, std::string&) override;
  std::unique_ptr<State> new_state(int, std::string&) override;
  void reset(State&) override;
  size_t fixed_bytes(const State&) const override;
  size_t pos_bytes() const override { return stride * (f16 ? sizeof(_Float16) : sizeof(float)); }
  bool save_fixed(const State&, void*) const override;
  bool load_fixed(State&, const void*, int) override;
  bool save_pos(const State&, int, int, void*) const override;
  bool load_pos(State&, int, int, const void*) override;
  void step(State&, int32_t, Want) override;
  bool prefill(State& s, const int32_t* ids, int n, bool want_logits, const std::vector<int>& capture, const LM::StateSink& sink,
               PrefillStats* st, const std::atomic<bool>* cancel) override;
  bool verify(State& s, const int32_t* ids, int n, Want want) override;
  void commit(State& s, int a) override;
  const float* logits_at(int i) const override;
  const std::vector<float>& logits() const override { return output; }
  const float* router_emb() const override { return emb.data(); }
  const float* final_hidden(int i = -1) const override;
  void set_dflash_taps(const std::vector<int>& tap_ids) override {
    df_taps = tap_ids;
    df_tap_step.assign(df_taps.size() * H, 0.f);
  }
  const float* dflash_tap(int i = -1) const override;
  int dflash_prefill_count() const override { return df_pf_n; }
  const float* dflash_prefill_tap(int i) const override {
    return i >= 0 && i < df_pf_n && !df_taps.empty() ? df_pf_tap.data() + size_t(i) * df_taps.size() * H : nullptr;
  }
  bool embed_row(int32_t tok, float* out) const override;
  int head_argmax(const float* h, float* conf = nullptr) override;
  int head_argmax_n(const float* hns, int n, int32_t* out_ids, float* out_conf, int vocab_limit = 0) override;
  std::vector<float> head_in, df_tap_step, df_pf_tap;
  std::vector<int> df_taps;
  int df_pf_n = 0;
  bool set_option(const std::string& name, const std::string& value, std::string& err) override;
  std::string stats_json(int ntok) const override;
  void reset_stats() override;
  ModelMem mem(const State&) const override;

  // ---- the single step's row phases (one input)
  void rows(const Job* jobs, int n, int chunk, const float* x, int K);
  void product(const Weight&, const float*, float*, int chunk = 32);
  // ---- per-position arithmetic, shared by step() and the chunk pass
  void hc_finish(const Layer&, int j, const float* hh, const float* z, float* pre, float* post, float* comb) const;
  void hc_pre(const float* hh, const float* pre, float* x) const;
  void hc_post(const float* hh, const float* x, const float* post, const float* comb, float* out) const;
  void engram_rows(const Layer&, int tok, const int64_t* hist, float* rows) const;
  void engram_gate(const Layer&, float* hh, const float* kv) const;
  void rope_at(int p, float* rp, float* rpi) const;
  // layer l's attention of position p after its input projections, up to the heads' output o [NH * D]: q / kv rotated,
  // this position's slots written, a compressor group pooled when it closes, the indexer's choice (into sel), the heads
  template <class T>
  void attn_core(Sequence&, int l, int p, Sel& sel, const float* rp, const float* rpi, float* q, float* kv, const float* ckv,
                 const float* gate, float* iq, const float* iw, float* o);
  template <class T> void attention(Sequence&, int);  // the single step's: xv -> yv
  void head_out(const float* x, Want want);           // the single step's output head on the final normed input
  // ---- the chunk pass (deepseek_v41.cpp, "chunk")
  // positions [s.pos, s.pos + n) of ids, layer-major, in sub-chunks of `sub`; verify: n <= TMAX, every position's logits
  // into ver (under ver.want); else want_last: the last position's logits (the full head, as a step under Want::LAST).
  // capture / sink: the Engram history after each captured position (the whole fixed state). False: cancelled inside
  // the span (the state as it was before it: pos and the history are only moved at the end).
  bool span_run(Sequence& s, const int32_t* ids, int n, int sub, bool want_last, bool verify, const std::vector<int>* capture,
                const LM::StateSink* sink, const std::atomic<bool>* cancel, const PrefillProgress* progress, int prog_base, int prog_total);
  template <class T> void layer_chunk(Sequence& s, int l, int i0, int m, const int32_t* ids, bool packed, int names);
  // m inputs base + i * stride (K values each) quantised into the sub-chunk's buffers (and packed when `packed`), then
  // the jobs over them (their w, out, r0 / r1 set by the caller)
  void rows_n(JobN* jobs, int nj, int chunk, const float* base, size_t stride, int K, int m, bool packed);
  void span_alloc(int n, int sub);
  double sub_bytes_per_pos() const;
  double span_bytes_per_pos() const;
  size_t span_bytes() const;

  // ---- run-ahead while a step waits on expert reads (Core::run_ahead; one layer ahead, zero state mutation)
  int ra_tok = 0;
  const int64_t* ra_hist = nullptr;
  float ra_post[4]{}, ra_comb[16]{}, ra_next[4]{};
  std::vector<float> ra_h, ra_xv, ra_lg, ra_er, ra_ek;
  int run_ahead_step(int l, const float* ypart, int32_t* picks, int maxk);
};
}  // namespace dm::deepseek_v41
