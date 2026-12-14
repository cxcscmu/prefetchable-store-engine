// Single-command-buffer whole-pass Metal decode for Qwen4-35B-A3B (DMENG_GPU_DECODE=1).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace dm::qwen4 {

struct Flash;
struct FState;

struct GpuDecode {
  void* impl = nullptr;
  struct RunOut {
    int miss_layer = -1;
    int done_layers = 0;
    bool fin_done = false;
    float inj2[64]{};
  };

  bool init(const Flash& f, std::string& err);
  void ensure_state(FState* s);
  void mark_pos(int next_pos);
  void sync_to_cpu(FState* s) const;
  void invalidate_state();
  bool run_range(Flash& f, int L0, int L1, int pos, bool do_fin, RunOut& out);
  // Access picks/slots/weights written by GPU for completed layers [L0, L0 + out.done_layers)
  void layer_picks(int L, int32_t* picks_out, int32_t* slots_out, float* weights_out, int& n_out) const;
  ~GpuDecode();
};

}  // namespace dm::qwen4
