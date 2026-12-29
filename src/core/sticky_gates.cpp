#include "dmeng/sticky_gates.h"

#include <unistd.h>

#include <cstdint>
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

}  // namespace

const char* StickyGates::env_path() {
  const char* p = std::getenv("DMENG_STICKY_GATES");
  return (p && p[0]) ? p : nullptr;
}

std::string StickyGates::auto_path(const std::string& model_dir) {
  if (const char* env = env_path()) {
    return (std::strcmp(env, "0") == 0) ? std::string() : std::string(env);
  }
  const std::string cand = model_dir + "/derived/sticky.dmg2.bin";
  if (access(cand.c_str(), R_OK) == 0) return cand;
  return {};
}

bool StickyGates::load(const std::string& path, std::string& err) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    err = "sticky_gates: cannot open " + path;
    return false;
  }
  loaded = false;
  has_cache_bias = false;
  cache_bias_f32.clear();

  uint8_t magic[4] = {};
  if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "DMG2", 4) != 0) {
    std::fclose(f);
    err = "sticky_gates: invalid DMG2 magic in " + path;
    return false;
  }
  uint32_t hdr[6] = {};
  if (std::fread(hdr, sizeof(uint32_t), 6, f) != 6) {
    std::fclose(f);
    err = "sticky_gates: truncated header in " + path;
    return false;
  }
  if (hdr[0] != 2 || hdr[1] == 0 || hdr[2] == 0 || hdr[3] == 0 || hdr[4] > 1) {
    std::fclose(f);
    err = "sticky_gates: unsupported DMG2 version or shape in " + path;
    return false;
  }
  layers = (int)hdr[1];
  experts = (int)hdr[2];
  hidden = (int)hdr[3];
  rule = (int)hdr[4];
  const uint32_t flags = hdr[5];
  has_cache_bias = (flags & 2u) != 0;
  if ((flags & 1u) != 0 || !has_cache_bias) {
    std::fclose(f);
    err = "sticky_gates: DMG2 file must contain cache_bias only (DMG1 weights deprecated) in " + path;
    return false;
  }
  const size_t n_cb = (size_t)layers * experts;
  std::vector<uint16_t> cb_f16(n_cb);
  if (std::fread(cb_f16.data(), sizeof(uint16_t), n_cb, f) != n_cb) {
    std::fclose(f);
    err = "sticky_gates: truncated cache_bias payload in " + path;
    return false;
  }
  cache_bias_f32.resize(n_cb);
  for (size_t i = 0; i < n_cb; i++) cache_bias_f32[i] = f16_to_f32(cb_f16[i]);
  std::fclose(f);
  loaded = true;
  return true;
}

}  // namespace dm
