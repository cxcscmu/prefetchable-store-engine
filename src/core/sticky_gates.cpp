#include "dmeng/sticky_gates.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace dm {
namespace {

inline float f16_to_f32(uint16_t h) {
  _Float16 v;
  std::memcpy(&v, &h, 2);
  return (float)v;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return (uint16_t)(u >> 16);
}

}  // namespace

const char* StickyGates::env_path() {
  const char* p = std::getenv("DMENG_STICKY_GATES");
  return (p && p[0]) ? p : nullptr;
}

bool StickyGates::load(const std::string& path, std::string& err) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    err = "sticky_gates: cannot open " + path;
    return false;
  }
  loaded = false;
  has_weights = false;
  has_cache_bias = false;
  raw_f16_.clear();
  cache_bias_f32.clear();

  uint8_t magic[4] = {};
  if (std::fread(magic, 1, 4, f) != 4) {
    std::fclose(f);
    err = "sticky_gates: invalid header in " + path;
    return false;
  }
  const bool is_dmg1 = std::memcmp(magic, "DMG1", 4) == 0;
  const bool is_dmg2 = std::memcmp(magic, "DMG2", 4) == 0;
  if (!is_dmg1 && !is_dmg2) {
    std::fclose(f);
    err = "sticky_gates: invalid DMG1/DMG2 magic in " + path;
    return false;
  }
  uint32_t hdr[6] = {};
  const size_t nhdr = is_dmg1 ? 5 : 6;
  if (std::fread(hdr, sizeof(uint32_t), nhdr, f) != nhdr) {
    std::fclose(f);
    err = "sticky_gates: truncated header in " + path;
    return false;
  }
  if ((is_dmg1 && hdr[0] != 1) || (is_dmg2 && hdr[0] != 2) ||
      hdr[1] == 0 || hdr[2] == 0 || hdr[3] == 0 || hdr[4] > 1) {
    std::fclose(f);
    err = "sticky_gates: unsupported DMG version or shape in " + path;
    return false;
  }
  layers = (int)hdr[1];
  experts = (int)hdr[2];
  hidden = (int)hdr[3];
  rule = (int)hdr[4];
  const uint32_t flags = is_dmg1 ? 1u : hdr[5];
  has_weights = (flags & 1u) != 0;
  has_cache_bias = (flags & 2u) != 0;
  if (!has_weights && !has_cache_bias) {
    std::fclose(f);
    err = "sticky_gates: DMG2 file has neither weights nor cache_bias in " + path;
    return false;
  }
  if (has_weights) {
    const size_t n_elems = (size_t)layers * experts * hidden;
    raw_f16_.resize(n_elems);
    if (std::fread(raw_f16_.data(), sizeof(uint16_t), n_elems, f) != n_elems) {
      std::fclose(f);
      raw_f16_.clear();
      err = "sticky_gates: truncated weights payload in " + path;
      return false;
    }
    u16_layers.resize(layers);
    f32_layers.resize(layers);
  }
  if (has_cache_bias) {
    const size_t n_cb = (size_t)layers * experts;
    std::vector<uint16_t> cb_f16(n_cb);
    if (std::fread(cb_f16.data(), sizeof(uint16_t), n_cb, f) != n_cb) {
      std::fclose(f);
      raw_f16_.clear();
      err = "sticky_gates: truncated cache_bias payload in " + path;
      return false;
    }
    cache_bias_f32.resize(n_cb);
    for (size_t i = 0; i < n_cb; i++) cache_bias_f32[i] = f16_to_f32(cb_f16[i]);
  }
  std::fclose(f);
  loaded = true;
  return true;
}

bool StickyGates::apply(int layer, Weight& w, std::string& err) {
  if (!loaded) {
    err = "sticky_gates: not loaded";
    return false;
  }
  if (!has_weights) return true;
  if (layer < 0 || layer >= layers) {
    err = "sticky_gates: layer index out of range";
    return false;
  }
  if (w.rows != experts || w.cols != hidden) {
    err = "sticky_gates: router shape mismatch (expected " + std::to_string(experts) + "x" + std::to_string(hidden) +
          ", got " + std::to_string(w.rows) + "x" + std::to_string(w.cols) + ")";
    return false;
  }
  const size_t count = (size_t)experts * hidden;
  const uint16_t* src = raw_f16_.data() + (size_t)layer * count;
  if (w.kind == Weight::F32) {
    f32_layers[layer].resize(count);
    for (size_t i = 0; i < count; i++) f32_layers[layer][i] = f16_to_f32(src[i]);
    w.w = f32_layers[layer].data();
  } else if (w.kind == Weight::BF16) {
    u16_layers[layer].resize(count);
    for (size_t i = 0; i < count; i++) u16_layers[layer][i] = f32_to_bf16(f16_to_f32(src[i]));
    w.w = u16_layers[layer].data();
  } else {
    u16_layers[layer].resize(count);
    std::memcpy(u16_layers[layer].data(), src, count * sizeof(uint16_t));
    w.kind = Weight::F16;
    w.w = u16_layers[layer].data();
  }
  w.c = nullptr;
  w.s = nullptr;
  w.b = nullptr;
  return true;
}

}  // namespace dm
