// Cache-sticky MoE router gate sidecar loader (DMG2 format, fast/approx mode only).
#pragma once
#include <string>
#include <vector>

namespace dm {

struct StickyGates {
  int layers = 0, experts = 0, hidden = 0, rule = 0;  // rule: 0=softmax, 1=sigmoid/sqrtsoftplus
  bool loaded = false;
  bool has_cache_bias = false;
  std::vector<float> cache_bias_f32;  // [layers * experts], decoded from DMG2 fp16

  bool load(const std::string& path, std::string& err);
  static const char* env_path();
  static std::string auto_path(const std::string& model_dir);
};

}  // namespace dm
