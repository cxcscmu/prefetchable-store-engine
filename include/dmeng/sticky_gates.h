// Temporal cache-sticky MoE router gate sidecar loader (DMG1 & DMG2 formats, fast/approx mode only).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "dmeng/weights.h"

namespace dm {

struct StickyGates {
  int layers = 0, experts = 0, hidden = 0, rule = 0;  // rule: 0=softmax, 1=sigmoid
  bool loaded = false;
  bool has_weights = false;
  bool has_cache_bias = false;
  std::vector<AlignedVec<uint16_t>> u16_layers;
  std::vector<AlignedVec<float>> f32_layers;
  std::vector<float> cache_bias_f32;  // [layers * experts], decoded from DMG2 fp16

  bool load(const std::string& path, std::string& err);
  bool apply(int layer, Weight& router_w, std::string& err);
  static const char* env_path();

 private:
  std::vector<uint16_t> raw_f16_;
};

}  // namespace dm
