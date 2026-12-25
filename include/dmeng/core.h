// The model-independent core: the expert store, the MoE step (released router, early-address hooks, slots and reads,
// expert compute, fixed-order combination) in lossless or approximate mode, and the per-token bookkeeping.
//
// A model's forward pass calls core.moe_step(step, x, y, view) at each MoE application ("step"): x is the MoE block's
// input in fp32 (what the early-address routers call h), y receives the block's output. Steps are numbered per token:
// = the layer for a model with one MoE block per layer, = the application for a looped model (Inkling: 48).
//
// Lossless (the default): the released router decides at every step. Named experts only schedule reads; a pick that has
// not landed is waited for and a pick that was not named is read on the spot. Every output row is computed by one thread
// and the experts are combined in pick order, so token ids never depend on the cache size, the routers or the timing.
#pragma once
#include <TargetConditionals.h>

#include <atomic>
#include <functional>

#include "dmeng/expert_step.h"
#include "dmeng/pagevec.h"
#include <memory>
#include <string>
#include <vector>

#include "dmeng/store.h"
#include "dmeng/weights.h"

namespace dm {

// What the core needs to know about a model, filled by the model from its resident file (later: the manifest).
struct ModelInfo {
  std::string family;
  int hidden = 0, vocab = 0, vocab_out = 0;  // vocab_out: logits actually produced (Inkling: the unpadded vocabulary)
  int layers = 0, steps = 0;                 // physical layers, MoE applications per token
  std::vector<int> step_layer;               // [steps] physical layer of each step
  std::vector<int> step_pass;                // [steps] loop pass of each step, -1 outside a loop
  int experts = 0, top_k = 0;
  int shared_inter = 0;                      // intermediate size of the shared expert (0: none)
  std::vector<ExpertFormat> formats;         // record formats (one slot pool each)
  std::vector<int> layer_fmt;                // [layers] index into formats
  std::vector<double> pool_share;            // default budget share per format
  // light copies of the experts (fast mode's mix rule, approx:mix; LiteStore in store.h): their record format (rec 0:
  // none) and layer files (printf pattern relative to the model folder)
  ExpertFormat lite;
  std::string lite_layer_file;
  std::string layer_file;                    // printf pattern relative to the model folder, e.g. store/layer_%02d.bin
  std::vector<std::string> layer_paths;      // per layer, relative to the folder (a profile's own files); empty = layer_file
  int eos = -1;
  bool has_ref_path = false;                 // supports the exact fp32-activation reference path
  bool has_verify = false;                   // a multi-position verify pass (Model::verify): drafting; without one every front end refuses it
  // what this family's code supports, in every front end's JSON (dmeng's line, dmserve's READY, dm_stats_json)
  std::string caps_json() const {
    return std::string("{\"verify\":") + (has_verify ? "true" : "false") + ",\"ref_path\":" + (has_ref_path ? "true" : "false") + "}";
  }
  // Core::moe_chunk computes affine records (4-bit experts, the 8-bit shared expert) with the packed batched kernels
  // (gemm_aff4_i16 / gemm_aff8_i16, inputs a multiple of 64) from PACK_MIN users and gives the GPU its share of them
  // (moe_gpu): the same bits as the multi-vector path. On for every family (a model without affine records has nothing
  // it changes); off (Core::set_option chunk_aff4 0): the multi-vector path
  bool chunk_aff4 = true;
};

// Read-only description of one MoE application, so the core can run the block itself.
struct MoeView {
  enum Rule { SOFTMAX_TOPK_RENORM, SIGMOID_BIAS_TOPK_SCALED, SQRTSOFTPLUS_BIAS_TOPK_SCALED } rule = SOFTMAX_TOPK_RENORM;
  bool renorm = true;                  // softmax rule: renormalise the top-K weights
  float route_scale = 1.f;             // non-softmax rules: weights x this after renormalising
  const Weight* router = nullptr;      // bf16 or f32 [experts, hidden], computed on the fp32 input
  const float* router_bias = nullptr;  // non-softmax rules: optional selection-only bias
  enum Act { SWIGLU, SOFTCAP_SWIGLU, CLAMPED_SWIGLU } act = SWIGLU;  // softcap: softcap(g, gate_cap) sigmoid(g) softcap(u, up_cap)
  float gate_cap = 0.f, up_cap = 0.f;
  bool shared = false;                 // shared expert; null scalar gate means unconditional weight 1
  const Weight *sh_gate = nullptr, *sh_up = nullptr, *sh_down = nullptr, *sh_scalar_gate = nullptr;
};

// Stage times (ms) and weight bytes traversed, accumulated; the models add theirs to the same counters.
// One megabyte in every counter the engine prints (MB = 10^6 bytes; GB = 10^9), every front end and family alike
constexpr double MB = 1e6;

struct Times {
  double embed = 0, attn_proj = 0, attn_core = 0, attn_out = 0, depth = 0, msg = 0, router = 0, experts = 0, wait = 0,
         cache = 0, pf = 0, head = 0, misc = 0;
  double ra = 0;  // run-ahead (Core::ra_predict) inside the MoE steps' expert sections: out of `experts`, which it used to inflate
  double bytes_res = 0, bytes_exp = 0;
  void zero() { *this = Times(); }
  // a fork-join that ran the attention's heads and then the output projection fused after them (t0 -> t1; heads_done_ns:
  // steady-clock ns when the last head finished, 0 if not fused): attn_core up to the last head, attn_out after it
  void split_heads_out(clk::time_point t0, clk::time_point t1, int64_t heads_done_ns) {
    const double all = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!heads_done_ns) {
      attn_core += all;
      return;
    }
    const auto th = clk::time_point(std::chrono::duration_cast<clk::duration>(std::chrono::nanoseconds(heads_done_ns)));
    const double core_ms = std::min(all, std::max(0.0, std::chrono::duration<double, std::milli>(th - t0).count()));
    attn_core += core_ms;
    attn_out += all - core_ms;
  }
  // the stages, ms per token (divided by n), under the one set of names every front end prints (dmeng's
  // by_stage_ms_per_token, the server's and the C API's decode statistics); the same work has the same name in every
  // family (the output projection is attn_out also where it runs fused with the attention's heads)
  std::string stages_json(double n) const;
};

// Fast mode (opt-in, approx:drop): a released pick that is not in memory is left out when its released weight is at most
// read_w (no substitute; the kept picks keep their released weights, the release's top-K weighting, no re-weighting over
// the kept set); a heavier one is read on the spot and waited for, and a pick whose read is in flight is waited for. With
// nothing left out, set, weights and order are the lossless path's, bit for bit.
struct Approx {
  bool on = false;
  double read_w = 2;       // a missing pick whose released weight > read_w is read on the spot (approx:drop: 0.1; :w=W)
  // Flash-Next's capped form (approx:drop:w=W:mass=M:late=-1), kept until it is recalibrated:
  double read_mass = 2;    // ... then the largest missing picks until the step's missing released weight <= read_mass
  double late_ms = 1000;   // a light pick (weight <= read_w) still in flight: >= 1000 waited for; < 0 left out at once
  double sticky_beta = 0;  // Paper 2 Law 1: cache-aware logit bias for resident experts (:beta=B)
  int sticky_depth = 0;    // depth-weighted quartile scale (:depth=0|1)
  int k1 = 0;              // Paper 2 decoupled routing gain: active experts kept (0 = all K; 1..K)
  int sticky_unbiasw = 1;  // 1: bias selection only, compute weights from raw logits; 0: legacy biased weights
  int prog_fine = 0;       // Paper 2 progressive: ranks < prog_fine use full AFF4; >= prog_fine use 2-bit MSB Plane 0
  double gate_thr = 0;     // Paper 2 confidence gate: if frac[0] >= gate_thr, skip uncached tail at j >= max(1, prog_fine)
  double dynk_thr = 0;     // Paper 2 dynamic k: keep fewest top picks reaching cumulative mass >= tau_L (:dynk=T)
  // NVFP4 routed experts with I8 activations (:nvi8=1; fast mode only, never lossless): one SDOT plane instead of I16's
  // two for the expert input and the down projection's input. Applies at steps whose routed format is NVFP4 with the
  // engine's I16 activations (not ref); the shared expert, and light copies of other kinds, keep I16.
  int nvi8 = 0;
  // batch-aware tail drop (:bdrop=1; Core::moe_chunk, a pass of several positions: verify, a short prompt): a missing pick
  // that two or more of the pass's positions chose is read and kept for all of them whatever its weight at each (one read
  // serves the batch); the leave-out rule (w, mass) then applies only to misses a single position chose
  int bdrop = 0;
  bool prio = true, cancel = true;  // reader settings that go with it: nearest step first, stale reads dropped
  // the mix rule (approx:mix, a folder with light copies, ModelInfo::lite): a released pick whose full record is in memory
  // (or in flight) is computed from it; a missing one is read in full when it is among the top k8 picks or its released
  // weight is over w8; else its light copy is computed (held, or read now when its weight is over read_w), and a light
  // pick with no copy held is left out. Names ranked k8n and below read light copies. share: the light copies' part of the
  // expert budget. The kept picks keep their released weights, as in the drop rule.
  bool mix = false;
  double w8 = 0.25, share = 0.5;
  int k8 = 1, k8n = 2;
  double n_full = 0, n_lite = 0, n_lite_read = 0;  // picks computed from a full record / a light copy; light copies read for a pick
  double n_i8 = 0;  // expert applications computed with I8 activations (:nvi8=1)
  // statistics (the picks left out are counted under the "replaced" keys the JSON reports)
  double steps = 0, w_replaced = 0, n_replaced = 0, n_read_now = 0, w_read_now = 0, n_late_waited = 0, n_late_dropped = 0,
         steps_replaced = 0, w_replaced_max = 0;
  double w_hist[6] = {0};  // left-out picks by released weight: <.02, <.05, <.1, <.2, <.4, >=.4
  double w_tok_cur = 0;          // released weight left out in the current token (summed over its steps)
  std::vector<float> w_tok;      // ... per finished token since the last reset (mean and p90 in the stats)
  void reset_stats();
  // "drop", optionally followed by :w=W (and Flash-Next's :mass=M:late=-1), or "mix" with :w=W:w8=X:k8=K:k8n=K:share=F
  // (and :mass=M); false if the name, a key or a value is unknown
  bool preset(const std::string& spec);
  // the preset's levers as JSON members for a front end's "approx" object (no braces): beta, depth, unbiasw, dynk, k1,
  // prog_fine, gate_thr, bdrop, nvi8 (0 when fast mode is off) and i8_experts (n_i8 since the last reset)
  std::string approx_json() const;
  // the engine's mode string: "lossless" (nothing left out) or "approx:" + a preset; false if it is neither (every front
  // end's --mode / mode, after resolve_run)
  bool mode(const std::string& engine_mode);
  static const char* presets_help();
};

struct GpuGemm;  // src/core/gpu_gemm.h
struct GpuHalf;  // src/core/gpu_half.h

struct CoreOpts {
  int threads = 8, readers = 4, split = 1;
  int qos = -1, reader_qos = -1;  // QoS class (qos_class_t) of the compute workers / the readers; -1: user-interactive /
                                  // user-initiated (the defaults before these options)
#if TARGET_OS_IPHONE && !TARGET_OS_MACCATALYST
  bool reader_io_low = true;      // the readers' disk I/O one tier below the app's (iOS: the UI's page-ins go first)
#else
  bool reader_io_low = false;     // macOS: off (the readers are the critical path; a lower tier is throttled by others' I/O)
#endif
  Prec prec = Prec::I16;
  bool ref = false;          // exact reference path (fp32 activations, scalar kernels)
  double cache_gb = 5.0, half_life = 8.0;
  double cache_start_gb = 0;  // > 0 and < cache_gb (mlock): slots for cache_gb reserved, only this much locked at start
  Mem mem = Mem::MLOCK;
  bool spare_mem = false;  // the spare tier: a probation tier in the OS file cache under the slab (store.h; --spare-mem)
  double spare_gb = 0;     // its probation budget in GB (Cache::prob_bytes; --spare-gb; 0: SPARE_GB_DEFAULT)
  int spare_uses = 3;      // its promotion rule (Cache::prom_uses / prom_margin; --spare-uses, --spare-margin)
  double spare_margin = 0.1;
  double spare_copy_mb = 32;  // its promotions' copies per token at most (MB; Cache::prom_copy_budget; --spare-copy-mb; 0: no limit)
  double drive_gbs = 0;    // bench only: the readers' combined drive rate capped at this many GB/s (Readers::drive_bps,
                           // --drive-gbs); 0 = off, the default, in no profile
  bool skip_reads = false;   // timing without reads (the slots keep whatever bytes they have)
  bool loop_hold = true;     // looped layers: what an earlier pass of the token used stays pinned until its last pass
  std::vector<double> pool_share;  // empty: the model's default
  // the eviction policy (results/cache-policy/POLICY.md): auto = the hazard keep-score, with uniform per-layer caps
  // while the cache holds fewer than 4 records per layer per pick (Cache::caps_rule); freq = the decayed use count
  // (one pool), pred = the planner's estimate-aware order, hazard = hazard with caps as layer_caps says
  std::string evict = "auto";
  std::string layer_caps = "auto";  // auto (the rule above; hazard only) | uniform | none
};

struct Hook;

class Core {
 public:
  ModelInfo mi;
  CoreOpts o;
  std::unique_ptr<Pool> pool;
  LiteStore lite;  // fast mode's light copies (before the cache: its readers stop before the copies' memory goes)
  Cache cache;
  Hook* hook = nullptr;
  Approx ns;
  std::vector<float> sticky_cache_bias;  // optional DMG2 [NL * NE] per-layer, per-expert cache stickiness
  bool sticky_cache_bias_on = false;
  Times t;
  int H = 0, NE = 0, K = 0, steps = 0;
  long tok_clock = 0;  // forward passes so far (the cache's time)
  int pos = 0;         // position of the token being computed
  // the routing of the last forward pass, [steps][K]: released picks / weights, and what was used (= released when
  // nothing was left out)
  std::vector<int32_t> picks, used;
  std::vector<float> pw, uw;
  std::vector<double> wait_step;      // [steps] wait ms (decode statistics)
  std::vector<uint64_t> miss_step;    // [steps] picks read on the spot
  // [steps] the wait of steps the run-ahead had not named (a chain's first miss: wait_not_named_ms split by step) and
  // how many such steps waited (decode statistics; without run-ahead every waiting step is one)
  std::vector<double> wait_unnamed_step;
  std::vector<uint64_t> nwait_unnamed_step;
  std::vector<int> next_same;         // [steps] the next step of the same physical layer in the token, -1 if none
  const int16_t* force = nullptr;     // forced routing [npos, steps, K] (timing with skipped reads)
  int force_n = 0;
  XBuf xin;                           // the MoE input of the step running now, quantised (the hooks' rows read it)
  XBuf xin8;                          // the same input as I8, at steps where fast mode's :nvi8=1 applies (nvi8_on)
  bool cancel_stale = false;          // drop queued speculative reads whose step has run
  std::vector<const MoeView*> views;  // [steps] the model's MoE views (set by the model at bind), for hooks that need them
  // released picks by position, [position][steps][K] (null: not kept; -1: not run). moe_step and moe_chunk write the
  // picks of the positions they ran, so a position rolled back by a verify is overwritten when it runs again (a model's
  // own batched prefill, Qwen4's, does not write here).
  std::vector<int16_t>* pick_log = nullptr;
  // RUN-AHEAD: when a lossless step is about to wait for a pick's read, the model continues one step
  // ahead from an approximate state (this step's output from the experts in memory only: ypart) and returns the next
  // step's picks it names (best first, at most maxk); the core issues reads for the absent ones (as early names, below
  // the confirmed reads) and counts, when the real pass reaches that step, how many of its reads were already issued.
  // Only reads change: the model must leave its state as it was. Off unless the model sets it.
  std::function<int(int step, const float* ypart, int32_t* picks, int maxk)> run_ahead;
  std::vector<float> ra_lgv;  // the run-ahead's router logits (the model fills NE): fast mode names by their routing weights
  // A verify pass's run-ahead (moe_chunk, passes of at most 8 positions): when the pass is about to wait for a read, the
  // model runs every position's next step from its approximate output (ypart[i]: the experts in memory only) and returns
  // each one's picks (picks [n][maxk], np[i] of them; the return value: positions done, 0 when it gave up); the absent
  // ones are named for the next step (span_names, released after it). Gives up when the awaited read lands. Only reads
  // change. Off unless the model sets it.
  std::function<int(int step, int n, const float* const* ypart, int32_t* picks, int* np, int maxk)> run_ahead_chunk;
  double cra_ms = 0, cra_events = 0, cra_pos = 0, cra_named = 0, cra_aborted = 0;  // its time, passes, positions run, names, give-ups
  void chunk_ra(int step, int n, const MoeView& v, const uint8_t* keep);
  std::atomic<int64_t> exp_spin_ns{0};
  // the expert step's fork-joins in place: per number of jobs in the call (0..MAXK + 1), and split by whether a wait on a
  // read came between the call and the one before it: calls, ns, weight bytes
  double xc_calls[2][18] = {}, xc_ns[2][18] = {}, xc_bytes[2][18] = {};  // [after a wait][jobs, 0 .. 17]
  // expert calls by where their records are: [0] every routed record in the slab, [1] some in the file mapping (the spare
  // tier's probation records), [2] all of them there; calls, ns, bytes of the routed records and of the file's share
  double xt_calls[3] = {}, xt_ns[3] = {}, xt_bytes[3] = {}, xt_file_bytes[3] = {};
  std::string xt_json() const;
  double xc_wait_seen = 0;
  // measurement (DMENG_RERUN_AB=1): STEP_RERUN off / on call by call: ns, weight bytes, calls; chunks re-run
  double rr_ns[2] = {0, 0}, rr_bytes[2] = {0, 0}, rr_calls[2] = {0, 0};
  std::atomic<int64_t> rr_count{0};
  std::string xc_json() const;
  int ra_k = 8;  // picks named per run-ahead
  // MEASUREMENT of deeper run-ahead (no reads issued): after the run-ahead's step + 1, the model continues to step + d
  // (d = 2 .. ra_depth) from its approximate state with that step's MoE left out, and returns its top picks; each is scored
  // when the real pass reaches step + d (top-8 match, the share of its on-demand reads it would have issued)
  std::function<int(int depth, int32_t* picks, int maxk)> run_ahead_deeper;
  int ra_depth = 1;
  bool ra_off = false;
  // run-ahead limits (engine options a profile sets): speculative ms per token at most ra_budget x the token's compute
  // (running average; 0 = no limit), at most ra_max_tok run-aheads per token (0 = no limit); ra_sat_skip: none while
  // every reader is busy and reads are queued behind them (the drive has work: earlier names add no lead). (The next
  // layer's attention is the run-ahead's cost, and it is needed: the 35B's router on the residual without it matched
  // 0.79-0.83 of the top 8 and wasted two thirds of its names; PARITY.md.)
  // the experts' exact CPU + GPU split in moe_chunk (a model's batched prefill sets it for its passes): the GPU computes
  // the first moe_gpu_frac of each packed NVFP4 expert's gate / up chunks and down rows (gpu_gemm.h add_nvfp4: the CPU
  // kernel's bits); null = CPU only
  GpuGemm* moe_gpu = nullptr;
  double moe_gpu_frac = 0;
  double moe_gpu_wait_ms = 0, moe_gpu_stage_ms = 0, moe_gpu_macs = 0, moe_cpu_macs = 0;
  uint64_t moe_gpu_sets = 0, moe_gpu_failed = 0;
  // the fast prompt path (fast mode only; a model's batched prefill sets it for its passes): moe_chunk computes the whole
  // pass's experts and their combination on the GPU in half precision (gpu_half.h moe) once every record of its union has
  // landed; not exact. A pass it cannot take (records outside the wrapped slab, unions in batches) runs the exact path.
  GpuHalf* moe_half = nullptr;
  // a prompt's batched pass is running (prefill_spans): each multi-position MoE leaves its last position's input in the
  // early-name hooks' previous-token state (Hook::observe), as a single step would, so the token after the prompt is named
  // from the prompt's last position (names only: no output changes)
  bool chunk_prefill = false;
  double moe_half_ms = 0;
  uint64_t moe_half_sets = 0, moe_half_failed = 0;
  double ra_budget = 0;
  int ra_max_tok = 0;
  bool ra_sat_skip = false;
  double ra_tok_ms = 0, ra_comp_ema = 0, ra_tok_wait0 = 0;
  int ra_tok_events = 0;
  std::chrono::steady_clock::time_point ra_tok_t0{};  // measurement (DMENG_RA_AB=1): run-ahead skipped for this token
  struct Deep {
    int step = -1;
    std::vector<int32_t> pred;
    std::vector<uint8_t> absent;
  };
  std::vector<Deep> ra_deep[4];  // [depth - 1][target step]
  double deep_top8[4] = {0}, deep_n[4] = {0}, deep_would[4] = {0}, deep_found[4] = {0}, deep_events[4] = {0}, deep_issued[4] = {0}, deep_wasted[4] = {0};
  // where the remaining wait sits (run-ahead on): at steps the previous step named reads for, or not (a chain's first miss);
  // steps that never waited (where a run-ahead with no miss would have to start)
  bool ra_cov = false;
  double wait_cov_ms = 0, wait_uncov_ms = 0, steps_wait_cov = 0, steps_wait_uncov = 0, steps_no_wait = 0, steps_total = 0;
  std::string ra_json() const;
  struct RunAhead {
    int step = -1;                 // the step named ahead (-1: none pending)
    std::vector<uint8_t> absent;   // [NE] absent from memory when the run-ahead named it
    std::vector<int32_t> pred;     // the picks it named
    std::vector<int> pslot;        // their pinned slots (-1: none had)
    clk::time_point t;
    const std::atomic<int>* watch = nullptr;  // the read the step was about to wait for (0: landed)
    clk::time_point seen;                     // when the model first saw it landed (the overrun starts)
    bool landed = false;
    double events = 0, ms = 0, would_read = 0, found = 0, lead_ms = 0, issued = 0, wasted = 0, top8 = 0, top8_n = 0;
    double aborted = 0, over_ms = 0, refused = 0, withheld = 0, skip_budget = 0, skip_sat = 0;  // withheld: absent, below fast mode's read rule
  } ra;
  int ra_reserve = 0;  // slots a run-ahead name leaves free (as a miss: 0; the early routers' names leave 2K + holds)
  // the model, between its run-ahead sub-stages: true once the awaited read has landed (stop: the work is thrown away)
  bool ra_stopped() {
    if (ra.landed) return true;
    if (ra.watch && ra.watch->load(std::memory_order_acquire) == 0) {
      ra.landed = true;
      ra.seen = clk::now();
    }
    return ra.landed;
  }

  bool init(const ModelInfo& info, const CoreOpts& opts, const std::string& dir, std::string& err);
  // the engine's own options for every family: chunk_aff4 0|1 (moe_chunk's packed affine kernels, ModelInfo::chunk_aff4);
  // a model passes on the names it does not know
  bool set_option(const std::string& name, const std::string& value, std::string& err);
  // per token: the model calls token_start before its first MoE step and token_end after its last
  void token_start(int position, int tok, const float* router_emb);
  void moe_step(int step, const float* x, float* y, const MoeView& v);
  void token_end();
  // EXTENSION (batched prefill, multi-position verify): one MoE application for n positions (core.pos + i, the cache's
  // time tok_clock + i), lossless. x[i] / y[i]: position i's input / output; position i's released picks / weights go to
  // pk[i * K ..] / w[i * K ..] (null: not kept). Each position's routing, expert arithmetic and combination order are the
  // single step's (the multi-vector kernels are bit-identical to the one-vector ones), so the outputs equal n single
  // steps'; the union of the positions' experts is pinned and read once and each expert computed for every position that
  // picked it (NVFP4 from 6 users through the packed i8mm kernel). No hooks, forced routing or approximate mode inside.
  // The caller advances tok_clock / pos by n afterwards (chunk_end). off: the chunk is positions [off, off + n) of a longer
  // span run application by application (Inkling's span prefill): position i's clock is then tok_clock + off + i.
  void moe_chunk(int step, int n, const float* const* x, float* const* y, const MoeView& v, int32_t* pk = nullptr, float* w = nullptr,
                 int off = 0);
  // GPU-fused verify helpers (moe_chunk.cpp): prepare routes/pins/waits experts from precomputed router logits; finish updates cache/counters.
  struct MoeGpuExp {
    const Weight *gate = nullptr, *up = nullptr, *down = nullptr;
    std::vector<int> pos, row;
  };
  bool moe_chunk_gpu_prepare(int step, int n, const float* router_lg, const float* const* x, const MoeView& v,
                             std::vector<MoeGpuExp>& ex_out, std::vector<float>& pw_out, std::vector<float>& shw_out,
                             float* bias_out, bool& has_bias, int off = 0);
  void moe_chunk_gpu_finish(int step, int n, const MoeView& v, int off = 0);
  // a step the GPU routed and computed itself (GpuHalf::dec_route_moe) for positions pos + i, i < n: the bookkeeping, statistics and
  // hook calls of moe_chunk_gpu_prepare / _finish afterwards. pk, w, kept [n][K]: the released picks and weights, the picks
  // computed (-1: left out); x [n][H] the MoE inputs (read only while a hook is set)
  void moe_chunk_gpu_routed(int step, int n, const MoeView& v, const int32_t* pk, const float* w, const int32_t* kept, const float* x);
  bool moe_chunk_gpu_run(GpuHalf& gh, int step, int n, const float* const* x, float* const* y, const MoeView& v, int off = 0);
  // a span run application by application: no loop holds (a layer's next pass comes after every other looped layer of the
  // span, so holding its experts would only pin the pool; outputs never depend on it)
  bool span_mode = false;
  // In span mode a step's union stays pinned from one sub-chunk to the next (the later sub-chunks hit it, and the next
  // application's names cannot evict it) until span_unname(step) after its last sub-chunk.
  // A span's next application named early: every expert of `step`'s layer, read behind the running step's own misses and
  // pinned until span_unname(step). Names only: the outputs cannot change.
  void span_name(int step);
  void span_unname(int step);
  // ... or the step's own released router run on the running step's MoE inputs names its top K per position
  void span_name_router(int step, int n, const float* const* x);
  // the next step a span names, set by the model before a moe_chunk call: moe_chunk issues the names behind the running
  // step's own reads (first sub-chunk only, off = 0), every expert of its layer or (span_next_router) the router's picks;
  // released by span_unname(step) after that step's last sub-chunk. -1: none
  int span_next = -1;
  bool span_next_router = false;
  // the experts of a chunk that are not in memory: all at once once landed (false), or in waves as they land (true), a
  // wave given the GPU's share only from chunk_wave_gpu_min (position, expert) rows (no GPU round trip per trickle)
  bool chunk_waves = false;
  int chunk_wave_gpu_min = 0;
  // moe_chunk's packed kernels for affine records: routed experts from chunk_pack_affine users (-1: PACK_MIN when
  // ModelInfo::chunk_aff4, else never), the shared expert from chunk_pack_shared positions (0: never); a model's pass sets
  // them for its own kind of pass and puts them back
  int chunk_pack_affine = -1, chunk_pack_shared = 0;
  int chunk_dn_rows = 32;  // rows per down-projection job (a multiple of 4; the 35B's prefill: 64, as it ran)
  std::vector<std::vector<std::pair<int, int>>> span_names;  // [steps] (slot, expert) named
  std::vector<std::vector<int>> span_hold;                   // [steps] the step's union pins kept across its sub-chunks
  void chunk_end(int n) {
    for (int i = 0; i < n; i++) token_end();
    chunk_named = false;
  }
  // Names inside a multi-position verify (n <= 8 positions from core.pos): the model calls chunk_start with the
  // positions' token ids and router embeddings before the pass's first MoE step; while the pass runs, the hooks name
  // every position's experts of later steps (Hook::chunk_*), as single steps do. Names only schedule reads (deadline: the
  // chunk's own step, so they are served in the order the pass needs them); the output cannot change. Off with
  // chunk_names = false (dmeng --verify-names 0).
  bool chunk_names = true;
  bool chunk_named = false;  // the running chunk is named (set by chunk_start)
  void chunk_start(int n, const int32_t* toks, const float* const* embs);
  clk::time_point step_t0;  // the running MoE step's start (Naming's lead statistics)
  // A multi-position verify kept the first a positions of its last chunk: the hooks see the MoE inputs of the last kept
  // position (Hook::observe), as a single step there would have shown them, so trained routers name the next token from
  // the right previous hidden states. Names only: nothing computed changes. moe_chunk keeps the inputs while a hook is set.
  void chunk_commit(int a);
  std::vector<float> chunk_x;  // [steps][chunk_xn][H] the last chunk's MoE inputs (kept only while a hook is set)
  int chunk_xn = 0;
  // released picks of position p at `step` into pick_log (when it is kept); a model's own batched prefill calls it
  void log_picks(int p, int step, const int32_t* pk);
  long n_hold_release = 0;  // chunks whose union needed the loop holds' slots (holds released early: no effect on outputs)
  long n_union_batches = 0; // chunk applications whose union did not fit and ran in batches (Core::moe_chunk; phone sizes)
  struct Chunk;                // the chunk step's buffers (moe_chunk.cpp)
  std::shared_ptr<Chunk> ch_;
  void moe_chunk_route_pin(int step, int n, const MoeView& v, const float* const* x, int off, long now_s,
                           Hook* nh, uint8_t*& keep_out, int& deferred_out);
  void moe_chunk_finish_book(int step, int n, const MoeView& v, int off, Hook* nh, const uint8_t* keep,
                             double wait0, clk::time_point t2);
  long now(int step) const { return tok_clock * steps + step; }
  long next_abs(int step) const;      // the next occurrence of this step index after the step running now
  long next_use(int step) const;      // the next application of the step's physical layer after this one
  bool looped(int step) const { return mi.step_pass[step] >= 0; }
  void reset_stats();                 // cache, approximate mode, per-step counters, times

  // Optional Resident SwiGLU Compensator (comp.bin or DMENG_COMP_PATH): adds compact dense compensation in approx mode.
  struct ResComp {
    bool loaded = false;
    int nl = 0, d = 0, inter = 0;
    PageVec<_Float16> w;  // [nl] layers of: gate [inter, d], up [inter, d], down [d, inter]
    bool load(const std::string& path, int expect_nl, int expect_d);
    void add(int L, const float* x, float* y) const;
  } comp;

 private:
  using ExpJob = ExpertJob;
  std::vector<XBuf> act;              // [K + 1] expert activations, quantised (K = shared expert)
  std::vector<XBuf> act8;             // [K + 1] the same as I8 (:nvi8=1; allocated at its first step)
  std::vector<float> eout, actf, lg, sc, bz;
  std::vector<int> ord;
  std::vector<std::vector<int>> holds, used_tok;
  void route(const MoeView& v, int step);
  void weights(const MoeView& v, const int* set, int n, float* w) const;
  // i8: the jobs read xin8 / act8 (fast mode's :nvi8=1) instead of xin / act
  void run_experts(ExpJob* jobs, int n, const MoeView& v, const float* x, bool i8 = false);
  bool nvi8_on(int step) const;  // fast mode's :nvi8=1 applies at this step (approx, NVFP4 routed format, I16, not ref)
  void combine(const MoeView& v, const float* w, const int* rows, int n, float shw, float* y) const;
  void finish_step(int step, const int* slots, int n);
  void lossless(int step, const float* x, float* y, const MoeView& v);
  // run-ahead from a step about to wait for the read whose pending count is `watch`
  void ra_predict(int step, const MoeView& v, const bool* done, const float* w, const std::atomic<int>* watch);
  void ra_where(int step, double wait_ms);  // where this step's wait sits
  void ra_score(int step, const int32_t* pk);                                     // the real picks of a step named ahead
  void approx(int step, const float* x, float* y, const MoeView& v);
  void mix_setup();  // the mix rule's light copies, at its first step: the budget split, the files opened
  bool mix_tried_ = false;
  std::string dir_;
  int take_slot(int L, int e, int step);  // a slot for a miss read now (urgent): pins it
  ExpJob shared_job(const MoeView& v) const;
  float shw_ = 0.f, mx_ = 0.f;
  double zsum_ = 0;
  int sh_inter_ = 0, I_ = 0;
};

// Hooks that name a step's experts early (oracle replay, trained routers, the read planner). Naming only schedules reads
// and pins what is named until its step has run; the output cannot change.
struct Hook {
  virtual ~Hook() {}
  virtual void token_start(Core&, int tok, const float* emb) {}
  virtual void before_moe(Core&, int step, const float* x) {}
  // the MoE input of `step` of a position that ran outside the hooks (the last kept position of a multi-position verify),
  // for hooks that keep the previous token's inputs; called once per step after the chunk is committed
  virtual void observe(Core&, int step, const float* x) {}
  // rows to compute in the released router's own fork-join (input: this step's MoE input, x fp32 / core.xin quantised)
  virtual void router_rows(Core&, int step, const float* x, std::vector<Job>& jobs) {}
  virtual void after_router(Core&, int step) {}  // the step's own misses have been issued
  virtual void after_moe(Core&, int step, const int32_t* picks, const float* w) {}
  virtual void release(Core&, int step) {}       // the step has run
  virtual void reset_stats() {}
  virtual std::string stats_json(Core&, int ntok) { return "{}"; }
  virtual const int* names() const { return nullptr; }  // [steps, 16] this token's top-16 names per step (routers)
  // names inside a multi-position verify (Core::chunk_start): positions core.pos + i, i < n
  virtual void chunk_start(Core&, int n, const int32_t* toks, const float* const* embs) {}
  // rows to run in the chunk's released-router fork-join (inputs: every position's MoE input at `step`)
  virtual void chunk_rows(Core&, int step, int n, const XQ* const* xq, const float* const* x, std::vector<JobN>& jobs) {}
  virtual void chunk_after_router(Core&, int step, int n) {}            // the chunk's own misses have been issued
  virtual void chunk_after_moe(Core&, int step, int n, const int32_t* pk) {}  // [n][K] released picks
  virtual void chunk_release(Core&, int step, int n) {}                 // the step has run for every position
};

}  // namespace dm
