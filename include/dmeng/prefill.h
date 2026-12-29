// The batched prompt path's shared parts, the same for every family: its options (the prefill_* names of
// Model::set_option, and the values each manifest declares under "prefill"), the GPU share's setup, and the driver that
// cuts a prompt into spans, delivers checkpoints, honours a cancel and counts. A family supplies only its span pass (a
// layer-major or application-major forward over one span: what is architectural).
#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "dmeng/lm.h"

namespace dm {

struct GpuGemm;
struct GpuHalf;
struct Weight;
class Core;

struct PrefillOpts {
  // declared per model (manifest "prefill"; python/convert/<family>/moved-store.json): positions per sub-chunk (the
  // scratch bound; 1 = single steps), per layer-major span (a layer's experts read once per span), the span size from
  // which the next layer is named whole, sub-chunks of at least gpu_min positions using the GPU's share
  int chunk = 512, span = 8192, whole_from = 0, gpu_min = 256;
  // early names in a span: 0 none, 1 every expert of the next layer, 2 the next layer's released router on this layer's
  // MoE inputs, 3 automatic: 1 for spans of several sub-chunks from whole_from positions, else 2 if short_router (the
  // 35B), else none
  int stream = 3;
  bool short_router = false;
  // the last span: a rest under max(64, join x span) positions joins the span before (no short span reading every layer's
  // experts again for a few positions)
  double join = 0.25;
  // the experts of a span (Core::moe_chunk): in waves as they land (a wave given the GPU only from gpu_min_wave rows),
  // packed kernels from pack_min users (-1: the core's rule), down projections in dn_rows-row jobs
  bool waves = false;
  int gpu_min_wave = 128, pack_min = -1, dn_rows = 32;
  // the GPU's share of the projections' / experts' rows (exact; 0 = CPU only), its kernel (1 matrix units, 0 integer)
  double gpu_frac = 0, gpu_experts = 0;
  int gpu_kernel = 1;
  bool release = false;  // give the scratch and the GPU's buffers back after each prefill
  // the fast prompt path (fast mode only; exact mode never takes it): the prompt's 8- and 4-bit matrix products and its
  // experts on the GPU in half precision (gpu_half.h), the experts of a layer computed over MoE blocks of up to
  // moe_block positions (0: as the scratch bound allows). Not exact: decode after it is checked against exact prefill's.
  bool fast = false;
  int moe_block = 0;
  // the scratch bound of a prefill in MB (the span's streams first, then the sub-chunk and MoE-block buffers); 0: the
  // family's own default. A longer span reads each layer's experts once for more positions.
  double scratch_mb = 0;
  // fast mode: a prompt of at most drop_upto positions keeps the decode's leave-out rule (approx:drop) in its batched pass
  // (each position's light missing picks left out, as a decode step leaves them; its short-span names are only the picks
  // the rule would read), as an approximate decode would run them; longer prompts, and
  // every prompt in exact mode, run lossless. 0: never (every family's default)
  int drop_upto = 0;
  // a prompt apart from the decode's cache (Cache::apart_on; the hazard policy only): its uses do not count in the
  // policy's statistics, its positions do not move the policy's clock, and its reads take the slots of its own earlier
  // reads before any record held before it. Placement only. false: every family's default
  bool apart = false;
  // the prompt's transient memory (its scratch, the GPU path's buffers, its cancel snapshot) lent by the cache for the
  // prefill (Cache::lend; with release only): the process's peak through a prompt stays the decode's. false: every
  // family's default
  bool lend = false;
  // the early names of a span of n positions (multi: several sub-chunks): 0 none, 1 whole next layer, 2 router picks
  int names_for(int n, bool multi) const {
    if (stream != 3) return stream;
    return multi && n >= whole_from ? 1 : short_router ? 2 : 0;
  }
};

// The GPU's share of a prefill (Metal builds): created at the first non-zero share, the resident weights wrapped where
// they are, the expert slab(s) too once the experts get a share (FILE records stay on the CPU). Kept across prefills.
struct GpuShare {
  std::unique_ptr<GpuGemm> g;
  bool slab_wrapped = false;
  std::unique_ptr<GpuHalf> h;  // the fast prompt path's half-precision products (PrefillOpts::fast), the resident weights and
                               // the expert slab(s) wrapped
  std::unique_ptr<GpuHalf> hh;  // the output head's alone (gpu_head_argmax_n without h)
  bool hh_tried = false;
  GpuHalf* half() const { return h.get(); }
  GpuShare();
  ~GpuShare();
  GpuGemm* get() const { return g.get(); }
  explicit operator bool() const { return (bool)g; }
  GpuGemm* operator->() const { return g.get(); }
};

// Whether and how a model's decode and verify passes ran on the GPU (its stats_json's "gpu_decode"). gpu_passes: computed there;
// gpu_fallbacks: the GPU was chosen, gpu_pass declined and the CPU computed the pass (its layers may still have put single
// products on the GPU: gpu_cbs_total then counts); gpu_cbs_total: GpuHalf's decode command buffers inside step() and verify();
// gpu_decline_reason: why the last pass that was not the GPU's was not ("": every pass was)
struct GpuDecodeStats {
  long gpu_passes = 0, gpu_fallbacks = 0, gpu_cbs_total = 0;
  std::string gpu_decline_reason;
  std::string gpu_setup_error;  // prefill_option's, from setting the GPU up for decoding (not a statistic: kept by a reset)
  bool gpu_decline(std::string why) { return gpu_decline_reason = std::move(why), false; }
  bool gpu_decline_setup(const GpuShare& g);  // dec_gpu() gave none: the setup's error, or the kernel every pass needs
  bool gpu_count(bool ran) { return ++(ran ? gpu_passes : gpu_fallbacks), ran; }
  // the option gpu_decode (-1 auto, 0, 1): auto takes the GPU in fast mode only (its half-precision products are not exact
  // mode's bits), for a model of its size, where the measured bandwidth favours it (GpuHalf::device_is_high_bw)
  static bool gpu_decode_pick(int opt, bool fast, int hidden);
  bool gpu_decode_wanted(int opt, bool fast, int hidden);  // ... recording why not
  std::string gpu_decode_json() const;                     // {"passes":..,"fallbacks":..,"cbs":..,"decline_reason":".."}
  void gpu_decode_reset() { gpu_passes = gpu_fallbacks = gpu_cbs_total = 0, gpu_decline_reason.clear(); }
};
// counts the command buffers of the scope
struct GpuCbScope {
  GpuDecodeStats& s;
  const GpuShare& g;
  const long n0;
  GpuCbScope(GpuDecodeStats& stats, const GpuShare& gpu);
  ~GpuCbScope();
  GpuCbScope(const GpuCbScope&) = delete;
  GpuCbScope& operator=(const GpuCbScope&) = delete;
};
// a matrix GpuHalf::dec_supports refuses: its name, format number and sizes, and the condition that fails
std::string gpu_weight_why(const std::string& name, const Weight& w);

// One prefill_* option (or run_ahead's family-independent ones) into o; the GPU shares also set up `gpu` (res_base /
// res_size: the resident weights' region). false + err on a bad value; handled = false if the name is not a prefill option.
bool prefill_option(const std::string& name, const std::string& value, PrefillOpts& o, GpuShare& gpu, const void* res_base, size_t res_size,
                    Core* core, bool& handled, std::string& err);

// Model::head_argmax_n on the GPU (GpuHalf::head_argmax_n): on the fast prompt path's GpuHalf when there is one, else on one of
// its own that wraps nothing but the head (gpu_decode=0, exact mode: neither that path nor the options change). false: not
// computed, the caller's CPU path does it
bool gpu_head_argmax_n(GpuShare& gpu, const Weight& head, int VO, float softcap, const float* hns, int n, int32_t* out_ids, float* out_conf,
                       const uint32_t* row_ids = nullptr);

// A span's MoE settings on the core (Core::chunk_waves, chunk_wave_gpu_min, chunk_pack_affine / _shared,
// chunk_dn_rows) for the life of the object, put back after: every family's span pass holds one around its layers
struct MoePass {
  Core& c;
  MoePass(Core& core, const PrefillOpts& o);
  ~MoePass();
};

// The values a manifest declares under "prefill" (LoadOpts::prefill: key -> value, e.g. chunk -> 512) into o, as the
// prefill_<key> options; false + err on an unknown key or a bad value
bool prefill_declared(const std::vector<std::pair<std::string, std::string>>& kv, PrefillOpts& o, std::string& err);

// A prompt's memory, every family the same way. The family gives its bytes per position: a sub-chunk's scratch (sub), the
// span's own arrays (span: its residual streams and whatever else lives for the whole span), the fast path's MoE block
// (moe; 0 off), the cancel snapshot (snap; 0 none) and what its scratch holds now (held). From the bound scratch_mb:
// the sub-chunk takes at most a quarter of it (a layer's resident matrices are read once per sub-chunk), the fast path's
// MoE block at most a quarter, the span the rest; a short rest (PrefillOpts::join) joins the span before while the bound
// allows; then the prompt is cut into equal spans (a span reads each needed expert of each layer once, so as few spans as
// the bound allows, of equal length). No bound (scratch_mb 0): the declared chunk and span. lend: what the cache lends
// for the prompt (PrefillOpts::lend with release; else 0).
struct PromptBytes {
  double sub = 0, span = 0, moe = 0, snap = 0, held = 0;
};
struct PromptPlan {
  int chunk = 0, span = 0, moe_block = 0;
  int64_t lend = 0;
};
PromptPlan prompt_plan(const PrefillOpts& o, int n, const PromptBytes& b);

// The loan for the life of the object (Cache::lend; nothing when 0), given back after
struct PromptLoan {
  Core& c;
  const int64_t bytes;
  PromptLoan(Core& core, int64_t b);
  ~PromptLoan();
};

// The driver: the prompt in spans (o.span, o.join), each run by span(done, m, last, cap_rel) where cap_rel are the
// checkpoint positions inside the span relative to its start; a cancel checked before each span; fast mode's leave-out
// rule off while it runs (a span reads its positions' union once whatever the rule: the prompt's state is exact mode's).
// Fills st's common counters (positions, spans, wall ms, wait ms, MB read); the family adds its detail to st->json.
bool prefill_spans(Core& core, int n, const std::vector<int>& capture, const std::atomic<bool>* cancel, const PrefillOpts& o,
                   const std::function<bool(int done, int m, bool last, const std::vector<int>& cap_rel)>& span, PrefillStats* st, int* spans);

}  // namespace dm
