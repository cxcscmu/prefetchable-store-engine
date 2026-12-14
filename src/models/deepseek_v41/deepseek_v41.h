#pragma once
#include "dmeng/model.h"
#include <array>

namespace dm::deepseek_v41 {
// Position-major caches keep partial compressor groups and index keys alongside KV.
// A prefix snapshot therefore needs no hidden global/shared-attention state.
struct Sequence : State {
  int ctx = 0;
  std::vector<float> cache;
  std::vector<int64_t> history;
};
struct Mapping {
  void* data = nullptr;
  size_t bytes = 0;
  ~Mapping();
  bool open(const std::string&, size_t expected, std::string&);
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
};
struct Flash final : Model {
  ResFile R;
  EmbedRows embeddings;
  ModelInfo mi;
  Core* core = nullptr;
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
  XBuf xb;
  bool ref = false;
  size_t stride = 0;
  const ModelInfo& info() const override { return mi; }
  bool load(const LoadOpts&, std::string&) override;
  bool bind(Core&, std::string&) override;
  std::unique_ptr<State> new_state(int, std::string&) override;
  void reset(State&) override;
  size_t fixed_bytes(const State&) const override;
  size_t pos_bytes() const override { return stride * sizeof(float); }
  bool save_fixed(const State&, void*) const override;
  bool load_fixed(State&, const void*, int) override;
  bool save_pos(const State&, int, int, void*) const override;
  bool load_pos(State&, int, int, const void*) override;
  void step(State&, int32_t, Want) override;
  const std::vector<float>& logits() const override { return output; }
  const float* router_emb() const override { return emb.data(); }
  ModelMem mem(const State&) const override;
  void product(const Weight&, const float*, float*);
  void hc_mixes(const Layer&, int, const std::vector<float>&, float*, float*, float*);
  void hc_pre(const std::vector<float>&, const float*, std::vector<float>&);
  void hc_post(std::vector<float>&, const std::vector<float>&, const float*, const float*);
  void attention(Sequence&, int, const std::vector<float>&, std::vector<float>&, std::vector<int>&, std::vector<int>&);
  void engram(Sequence&, int, int, std::vector<float>&);
};
}  // namespace dm::deepseek_v41
