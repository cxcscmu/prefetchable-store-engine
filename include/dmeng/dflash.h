// Parallel 5-layer DFlash block-diffusion drafter (DMDF1 binary format).
// Shares the target model's embed_row() and head_argmax() (zero duplicate vocab weights).
#pragma once
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "dmeng/draft.h"
#include "dmeng/weights.h"
#include "../../src/core/gpu_half.h"

namespace dm {

struct ModelInfo;  // core.h

class DFlashSource : public DraftSource {
 public:
  static constexpr int NB = 6;
  DFlashSource();  // (out of line, as the destructor: GpuHalf differs in units built without DM_METAL)
  ~DFlashSource();

  // The matrices as AFF8 (default), or with DMENG_DFLASH_F16=1 as the file's own fp16 values (Weight::F16, twice the memory)
  // mi: the model it drafts for. The file is refused unless its width, its taps (-1: the final hidden state, else a layer of
  // the model) and its union head (one row of mi.experts scores per layer) are that model's.
  bool load(const std::string& path, const ModelInfo& mi, Pool* pool, std::string& err);

  std::function<const float*()> hidden;            // post-norm final hidden state of last committed pos
  std::function<bool(int32_t, float*)> embed;      // embedding row [H]
  std::function<int(const float*, float*)> head;   // target head_argmax(h, &conf)
  std::function<int(const float*, int, int32_t*, float*)> head_n;  // batched head_argmax_n(hns, n, out, conf)
  std::function<double(int)> est;                  // Drafter::est(n)
  // t=0 Draft-as-Address union prefetch(layer, picks, k), layers 0, 1, .. of one batch per run; null: the union head is not run
  std::function<void(int, const int32_t*, int)> prefetch;
  std::function<void()> release;  // the last batch is no longer wanted (restart())
  int union_k = 8;
  int vocab_limit = 0;        // 0: embedded shortlist or full; <0: force full vocab; >0: cap shortlist VO
  std::vector<uint32_t> shortlist_ids;  // optional frequency-ranked token IDs (FLAG_SHORTLIST)
  const uint32_t* shortlist_ptr() const {
    return (vocab_limit < 0 || shortlist_ids.empty()) ? nullptr : shortlist_ids.data();
  }
  int shortlist_n() const {
    if (vocab_limit < 0) return 0;
    if (shortlist_ids.empty()) return vocab_limit;
    const int n = (int)shortlist_ids.size();
    return (vocab_limit > 0 && vocab_limit < n) ? vocab_limit : n;
  }
  bool cpu_only = env_cpu();  // run() on the CPU kernels, not Metal
  bool on_gpu = false;        // the last run() was computed by Metal

  // The tapped hidden states [n_tap * H] of committed positions, in order (null: skipped): projected to every layer's context
  // key and value once. On Metal up to 8 positions per command buffer, into the ring the GPU keeps (GpuHalf::dflash_push_ctx),
  // which run() reads in place; on the CPU into ctx_k_ / ctx_v_. A row is copied to the other side only when a run there needs
  // it (cpu_only toggled, a failed command buffer). While the source is backed off the taps are only kept (the last MAX_CTX),
  // and projected before the next run.
  void push_ctx(const float* tapped_hs) { push_ctx(&tapped_hs, 1); }
  void push_ctx(const float* const* taps, int n);
  void reset_ctx() { ctx_pos_ = 0, pend_n_ = 0; }
  // layer l's context key and value [H] of the back-th last position (0: the last), wherever they are (checks); false: none
  bool ctx_row(int l, int back, float* k, float* v);
  int ctx_on_gpu() const {  // how many of the window's positions Metal's ring holds
    int n = 0;
    for (int j = 1; j <= (ctx_pos_ < MAX_CTX ? ctx_pos_ : MAX_CTX); j++) n += (ctx_at_[(ctx_pos_ - j) % MAX_CTX] & AT_GPU) != 0;
    return n;
  }

  const char* name() const override { return "dflash"; }
  int buckets() const override { return NB; }
  bool ask(const std::vector<int32_t>& hist, double best_gain) override;
  bool propose(const std::vector<int32_t>& hist, int max, Draft& d) override;
  void outcome(const DraftCtl& ctl, int l, double gain, bool chosen, int accepted, double step_ms) override;
  void feedback(int offered, int accepted) override;
  void restart() override;
  bool resting() const override { return resting_; }
  bool whole_plain() const override { return true; }

  // Run one forward pass (used by propose and unit check).
  int run(int32_t anchor_tok, int block_w, int32_t* out, float* conf);

  static constexpr uint32_t FLAG_UNION = 1u << 0;
  static constexpr uint32_t FLAG_SHORTLIST = 1u << 2;
  int n_layers = 0, n_tap = 0, H = 0, NH = 0, inter = 0, block_len = 0, n_moe = 0, n_exp = 0;
  uint32_t flags = 0;
  std::vector<int32_t> tap_ids;
  size_t weight_bytes() const;
  std::string stats_json() const;

  // The cost rule. A run (the net and the output head) is paid whether or not its draft is then verified, so it is judged by
  // the steps it ran in, over windows of WINDOW runs (3 after a window that lost; either ends early once it is 4 plain steps
  // behind): speedup = committed tokens x plain step / (draft + verify), the plain step without the context projection, which
  // only this source needs. Below min_gain the source rests: nothing runs for backoff0 tokens, doubling to backoff_max while
  // windows keep losing. It is not run either before a plain step is measured, nor while an earlier source's offer is worth at
  // least what this one is expected to be (expected_gain). adaptive off (--draft-fixed 1, --draft-gate 0): it runs every step.
  static constexpr int WINDOW = 8;
  bool adaptive = true;
  double min_gain = 1.0;  // raised when the expert cache is small (DraftSession)
  int backoff0 = 32, backoff_max = 256;
  double expected_gain() const;  // committed tokens per ms of a run's step over a plain step's, from the runs so far
  double run_ms() const { return run_ms_; }    // per run: the net and the head (running)
  double push_ms() const { return push_ms_; }  // the context's projection per committed token (running)

  long runs = 0, offers = 0, accepted_tot = 0, drafted_tot = 0;
  long verified = 0, backoffs = 0, skipped_backoff = 0, skipped_lookup = 0, skipped_cold = 0, pushed = 0;
  double ms_total = 0.0, push_ms_total = 0.0;
  // ms_total's parts: the net, the output head, the union head (its product on the CPU, the top-k, the prefetch calls). On
  // Metal the union head's product is in the net's command buffer, so in net_ms_total.
  double net_ms_total = 0.0, head_ms_total = 0.0, union_ms_total = 0.0;

 private:
  static bool env_cpu() {  // DMENG_DFLASH_CPU=1 (unset or 0: Metal where there is one)
    const char* e = std::getenv("DMENG_DFLASH_CPU");
    return e && std::atoi(e) != 0;
  }
  struct Layer {
    std::vector<float> n1, n2;
    Weight q, k, v, o, g, u, d;
  };
  Weight tap_proj_, union_proj_;  // (every matrix: views into slab_)
  bool f16_ = false;
  std::vector<float> mask_emb_, pos_emb_, norm_;
  std::vector<Layer> layers_;
  uint8_t* slab_ = nullptr;  // page-aligned: wrapped by gpu_ without a copy
  size_t slab_bytes_ = 0;
  std::unique_ptr<GpuHalf> gpu_;
  Pool* pool_ = nullptr;
  XBuf xh_, xtap_, xinter_;
  std::vector<XBuf> xw_;
  std::vector<std::vector<float>> ctx_k_, ctx_v_;  // [n_layers][MAX_CTX * H] the context K/V on the CPU (allocated when used)
  std::vector<float> rope_cos_, rope_sin_;         // [MAX_ROPE * (H / NH / 2)] precomputed RoPE tables
  std::vector<float> x_, nx_, emb_, q_, kw_, vw_, ck_rot_, att_, o_, g_, u_, d_, ulog_;
  static constexpr int MAX_CTX = 64;
  int rope_max_ = 0, rope_half_ = 0;
  int ctx_pos_ = 0;                    // positions pushed; position p is in slot p % MAX_CTX
  enum : uint8_t { AT_CPU = 1, AT_GPU = 2 };
  uint8_t ctx_at_[MAX_CTX] = {0};      // where a slot's rows are valid
  std::vector<float> pend_;            // [MAX_CTX][n_tap * H] the taps kept while resting, a ring of pend_n_ pushes
  long pend_n_ = 0;
  double run_ms_ = 0, last_ms_ = 0, push_ms_ = 0;
  double net_ms_ = 0, head_ms_ = 0, union_ms_ = 0;  // the last run()'s parts
  double exp_tok_ = 3, exp_len_ = 7;   // a verified draft's committed tokens and length (running)
  double win_earn_ = 0, win_spend_ = 0, last_gain_ = 0;  // the window: ms of plain steps its tokens were worth, ms spent
  int win_n_ = 0;
  bool lost_ = false, resting_ = false;
  long now_ = 0, until_ = 0, backoff_ = 0;
  std::vector<GpuHalf::DFlashLayerW> gpu_layers() const;
  void flush_ctx();
  void project_ctx(const float* const* taps, int n);
  void project_cpu(const float* tap, int slot);
  void alloc_cpu_ctx();
  bool sync_ctx(bool to_gpu);  // the window's rows on that side
  int finish(const float* nx, int W, int32_t* out, float* conf, const float* ulog);
  double cal_[NB] = {0.45, 0.60, 0.72, 0.82, 0.90, 0.96};
  static int bin(double p);
};

}  // namespace dm
