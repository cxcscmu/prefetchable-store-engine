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

class DFlashSource : public DraftSource {
 public:
  static constexpr int NB = 6;
  DFlashSource() { timed = true; }
  ~DFlashSource();

  bool load(const std::string& path, int H_model, Pool* pool, std::string& err);

  std::function<const float*()> hidden;            // post-norm final hidden state of last committed pos
  std::function<bool(int32_t, float*)> embed;      // embedding row [H]
  std::function<int(const float*, float*)> head;   // target head_argmax(h, &conf)
  std::function<int(const float*, int, int32_t*, float*)> head_n;  // batched head_argmax_n(hns, n, out, conf)
  std::function<double(int)> est;                  // Drafter::est(n)
  std::function<void(int, const int32_t*, int)> prefetch;  // t=0 Draft-as-Address union prefetch(step, picks, k)
  int union_k = 8;
  bool cpu_only = std::getenv("DMENG_DFLASH_CPU") != nullptr;  // run() on the CPU kernels, not Metal
  bool on_gpu = false;                                         // the last run() was computed by Metal

  // Optional 5-layer tapped hidden states [n_tap * H] appended per committed token.
  void push_ctx(const float* tapped_hs);
  void reset_ctx() { ctx_pos_ = 0; }

  const char* name() const override { return "dflash"; }
  int buckets() const override { return NB; }
  bool ask(const std::vector<int32_t>& hist, double best_gain) override;
  bool propose(const std::vector<int32_t>& hist, int max, Draft& d) override;
  void outcome(const DraftCtl& ctl, int l, double gain, bool chosen, int accepted, double step_ms) override;
  void restart() override { ctx_pos_ = 0; }
  bool whole_plain() const override { return true; }

  // Run one forward pass (used by propose and unit check).
  int run(int32_t anchor_tok, int block_w, int32_t* out, float* conf);

  int n_layers = 0, n_tap = 0, H = 0, NH = 0, inter = 0, block_len = 0, n_moe = 0, n_exp = 0;
  uint32_t flags = 0;
  std::vector<int32_t> tap_ids;
  size_t weight_bytes() const;
  std::string stats_json() const;

  long runs = 0, offers = 0, accepted_tot = 0, drafted_tot = 0;
  double ms_total = 0.0;

 private:
  struct Layer {
    std::vector<float> n1, n2;
    OwnedAff8 q, k, v, o, g, u, d;
  };
  OwnedAff8 tap_proj_, union_proj_;
  std::vector<float> mask_emb_, pos_emb_, norm_;
  std::vector<Layer> layers_;
  uint8_t* gpu_slab_ = nullptr;
  size_t gpu_slab_bytes_ = 0;
  std::unique_ptr<GpuHalf> gpu_;
  Pool* pool_ = nullptr;
  XBuf xh_, xtap_, xinter_;
  std::vector<XBuf> xw_;
  std::vector<std::vector<float>> ctx_k_, ctx_v_;  // [n_layers][MAX_CTX * H] cached context K/V
  std::vector<float> rope_cos_, rope_sin_;         // [MAX_ROPE * (H / NH / 2)] precomputed RoPE tables
  std::vector<float> x_, nx_, emb_, q_, kw_, vw_, ck_rot_, att_, o_, g_, u_, d_, ulog_;
  static constexpr int MAX_CTX = 64;
  int rope_max_ = 0, rope_half_ = 0;
  int ctx_pos_ = 0;
  double cal_[NB] = {0.45, 0.60, 0.72, 0.82, 0.90, 0.96};
  static int bin(double p);
};

}  // namespace dm
