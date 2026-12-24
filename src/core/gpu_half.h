// Half-precision products on the GPU for the fast prompt path (fast mode only; exact mode never uses it): the weights as
// stored (8- and 4-bit affine records, groups of 64 along the input) dequantised to half inside the kernel, the inputs
// rounded to half, the products accumulated in fp32 on the matrix units. This is MLX's standard (its
// quantised matmul in fp16), not the CPU's bits: a prompt computed this way leaves a state close to exact prefill's, and
// fast mode's decode from it is checked against exact prefill's (by teacher forcing after a long prompt: Flash-Next's manifest, prefill.notes).
//
// Two kinds of work, each one GPU command buffer, synchronous for the caller:
//   gemm sets  begin(); input() the fp32 rows of each input once; add() products (rows [0, R) of a wrapped matrix against
//              an input, optionally at a list of its positions); run() (staging by the caller's threads, then the GPU);
//              row(ticket, q) gives position q's outputs.
//   MoE blocks moe(): P positions' routed experts (each expert computed for the positions that picked it, gate and up
//              fused with the activation, then down) and the shared expert, combined per position in pick order on the
//              GPU (fixed order: the same bits from run to run), into fp32 outputs.
// Weights are read where they are: the resident weights and the expert slab are wrapped without a copy (page-aligned).
// A matrix outside every wrapped region, or of another kind, is not taken (add() returns -1; moe() returns false): the
// caller computes it on the CPU.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dmeng/pool.h"
#include "dmeng/weights.h"

namespace dm {

#if defined(DM_METAL)
struct GpuHalf {
  void* impl = nullptr;
  static bool device_is_high_bw();
  bool init();
  bool wrap(const void* base, size_t bytes);
  bool holds(const Weight& w) const;  // an 8- or 4-bit affine matrix inside one wrapped region
  size_t wrapped_bytes() const;
  void touch();  // one GPU use of every wrapped buffer (their pages made resident for the GPU now)
  // ---- gemm sets
  void begin();
  int input(const float* const* rows, int n, int K);  // n fp32 rows of K values (pointers kept until run())
  // rows [0, R) of w (R <= w.rows) against input `in` at its positions [0, n), or at map[0..n) of them; -1: not taken
  int add(const Weight& w, int R, int in, int n, const int* map = nullptr);
  bool run(Pool& pool);                       // false: the GPU did not complete the set (the caller computes it)
  void row(int ticket, int q, float* dst) const;  // position q's R outputs of the ticket (fp32)
  // ---- a MoE block: x [P][H] fp32 inputs; per routed expert e its record's gate / up / down and its users (position
  // i, pick j: row i * K + j); w [P][K] the routing weights (0: left out); the shared expert (sh_* null: none) with its
  // scalar gates shw [P]. y[i] = fma chain over j of w[i K + j] * down_e(act) in pick order, then + shw[i] * shared.
  struct Exp {
    const Weight *gate, *up, *down;
    std::vector<int> pos, row;  // users: position in the block, assignment row (i * K + j)
  };
  bool moe(Pool& pool, const float* const* x, int P, int H, int K, int I, const std::vector<Exp>& ex, const float* w,
           const Weight* sh_gate, const Weight* sh_up, const Weight* sh_down, int SI, const float* shw, float* const* y);
  // the same block in waves (a pipelined union: compute the records that have landed while the rest are
  // read): moe_begin stages the inputs; each moe_wave commits its experts (and, with the first, the shared expert) without
  // waiting; moe_end adds the combination, waits for all and writes y. false anywhere: the block is dropped (caller: CPU)
  bool moe_begin(Pool& pool, const float* const* x, int P, int H, int K, int I, const Weight* sh_gate, const Weight* sh_up,
                 const Weight* sh_down, int SI, int act = 0, float gcap = 0.f, float ucap = 0.f);
  bool moe_wave(Pool& pool, const Exp* const* ex, int ne);
  bool moe_end(Pool& pool, const float* w, const float* shw, float* const* y);
  // ---- attention of n positions over listed keys (QSA's selection; all earlier keys while within its budget): K, V the
  // cache's half keys and values [NKV][ctx][D] (page-aligned regions), q[i] the position's NQ query heads [NQ][D] (fp32,
  // normed and rotated), sel[i] its keys; out[i] [NQ][D] = softmax(q K^T / sqrt(D)) V per head (fp32; the caller gates)
  bool attn(Pool& pool, const _Float16* K, const _Float16* V, int ctx, int D, int NQ, int NKV, int n, const float* const* q,
            const std::vector<int>* const* sel, float* const* out);
  // ---- the Gated DeltaNet's heads over n positions in order (gdn.h head_io, in fp32 with other summation orders; key and
  // value heads of 128): S the state [NVH][DV][DK] (read, then written back), cv[t] the convolved q, k, v [C], pj[t] the
  // projections (z at zoff [NVH DV], beta inputs at boff, alpha inputs at aoff [NVH]); out[t] the gated-normed heads [NVH DV]
  bool gdn(Pool& pool, int n, int NKH, int NVH, int DK, int DV, float* S, const float* cv, int C, const float* pj, int ldp, int zoff, int boff,
           int aoff, float* out, int ldo, const float* A_log, const float* dt_bias, const float* gnorm, bool sigmoid_gate, float eps);
  // ---- DFlash parallel block-diffusion forward (all n_layers in 1 Metal command buffer)
  struct DFlashLayerW {
    const float *n1, *n2;
    const Weight *q, *k, *v, *o, *g, *u, *d;
  };
  bool dflash_forward(int n_layers, int W, int S, int H, int NH, int inter, const float* x_in,
                      const DFlashLayerW* layers, const float* const* ctx_k, const float* const* ctx_v, int ctx_pos, int max_ctx,
                      const float* norm_w, const Weight* union_proj, int U, float* nx_out, float* ulog_out);
  // ---- Composable Single-CB Metal Decode / Verify API (W=1..8)
  bool dec_ready() const;
  bool dec_supports(const Weight& w, bool allow_dense = true) const;
  void dec_const_reset();
  size_t dec_const(const void* data, size_t bytes);
  // min_jobs, min_tiles: the job and tile tables' least capacity (one command buffer's products)
  bool dec_begin_pass(size_t workspace_bytes, size_t min_jobs = 0, size_t min_tiles = 0);
  void dec_state_reset();  // forget the wrapped state memory (a pass over another state: its addresses may be reused ones)
  size_t dec_alloc(size_t bytes);
  void* dec_ptr(size_t off);
  bool dec_cb_open();
  void dec_barrier();
  // post (n <= 8): what is written of the product y. NONE: y, fp32; HC_LO: silu(y / arg), half; HC_INJ: 2 sigmoid(y / arg), fp32
  // (a hyper-connection's low-rank and injection outputs, arg its streams)
  enum DecPost { POST_NONE = 0, POST_HC_LO = 1, POST_HC_INJ = 2 };
  bool dec_mat(const Weight& w, int R, int n, size_t x_off, size_t y_off, uint32_t ld_y, bool allow_dense = true,
               DecPost post = POST_NONE, float arg = 0.f);
  void dec_hc_norm(int W, int HC, int H, float eps, size_t hyp_off, size_t nw_coff, size_t nrm_f_off, size_t nrm_h_off);
  void dec_hc_mix(int W, int HC, int H, size_t nrm_f_off, size_t up_f_off, uint32_t ld_up, size_t mix_h_off, size_t mix_f_off);
  // (encoded with the dec_hc_norm that follows, if one does: the same bits in one dispatch)
  void dec_hc_add(int W, int HC, int H, size_t hyp_off, size_t blk_f_off, uint32_t ld_blk, size_t inj_off,
                  size_t bias_off = ~(size_t)0);
  void dec_copy_tap(int n, int H, int src_stride, int n_tap, int ti, size_t src_f, size_t dst_f);
  bool dec_gdn_conv(int W, int C, int CK, void* conv_in, void* conv_out, size_t conv_bytes, size_t qkv_off, uint32_t ld_qkv,
                    size_t wc_coff, size_t cv_off);
  bool dec_gdn(int W, int NKH, int NVH, int C, uint32_t ldp, uint32_t zoff, uint32_t boff, uint32_t aoff, uint32_t ldo, bool sig,
               float eps, void* S_in, void* S_out, size_t S_bytes, size_t cv_off, size_t pj_off, size_t out_h_off, size_t A_coff,
               size_t dt_coff, size_t gn_coff);
  // ---- QSA attention of n positions from pos (Flash::qsa_kv, pool_key, qsa_select, qsa_head): the projections at pj_off
  // [n][ldp] (per position [q | gate] per query head, k, v, the indexer's query heads and raw key; fp32), the caches K, V
  // [NKV][ctx][HD], ixk [ctx][IXD] (half) and ixp [ctx / ratio][IXD] (fp32) in page-aligned regions, written at the
  // positions and the blocks they complete; the gated heads to out_h_off [n][NQ HD] (half). rope_off: per position the
  // cosines and the sines [2][ROT / 2]; brope_off: the same per completed block (qsa_blocks), at its first position
  struct DecQsaCfg {
    int n = 0, NQ = 0, NKV = 0, HD = 0, ROT = 0, IXH = 0, IXD = 0, budget = 0, ratio = 1, pos = 0, ctx = 0;
    uint32_t ldp = 0;
    float eps = 0.f;
    _Float16 *K = nullptr, *V = nullptr, *ixk = nullptr;
    float* ixp = nullptr;
    size_t pj_off = 0, rope_off = 0, brope_off = 0, out_h_off = 0, scratch_off = 0, scratch_end = 0;
    size_t qn_coff = 0, kn_coff = 0, ixqn_coff = 0, ixkn_coff = 0;
    int blocks() const { return (pos + n) / ratio - pos / ratio; }  // completed by the pass
    int complete() const { return (pos + n) / ratio; }              // at its last position
    size_t scratch_bytes() const {
      return (size_t)n * ((size_t)NQ * HD * 2 + (size_t)IXH * IXD * 4 + (size_t)complete() * 4 + (size_t)(budget + ratio) * 4) +
             part_bytes() + 2048;
    }
    int parts() const { return (std::min(pos + n, budget + ratio) + 255) / 256; }  // of a position's keys, at most (QSA_PART)
    size_t part_bytes() const { return (size_t)n * (NQ + 15 * NKV) * parts() * (HD + 2) * 4; }  // (a key head's queries in 8s or 16s)
  };
  bool dec_qsa_ok(const DecQsaCfg& cfg) const;  // the sizes are ones dec_qsa runs
  bool dec_qsa(const DecQsaCfg& cfg);           // (false: nothing encoded)
  bool dec_moe(int W, int H, int K, int I, int SI, int act, float gcap, float ucap, size_t x_h_off, const Exp* const* ex, int ne,
               const Weight* sg, const Weight* su, const Weight* sd, const float* w_wts, const float* sh_wts, size_t y_f_off,
               size_t scratch_off, size_t scratch_end,
               const Weight* rc_g = nullptr, const Weight* rc_u = nullptr, const Weight* rc_d = nullptr, int RI = 0);
  struct DecRouteCfg {
    int layer, W, H, NE, K, I, SI, RI, act, k_base;
    bool renorm, sh_scalar_gate, approx_on, sticky_on, sticky_unbiasw, bdrop;
    float gcap, ucap, bL, tau_L, read_w, read_mass, gate_thr;
    int gate_keep;
    uint32_t exp_fmt;
    float exp_gmul;
    const void* slab_base;
    size_t slab_bytes, rec_bytes;
    size_t gu_c, gu_s, gu_b, up_c, up_s, up_b, dn_c, dn_s, dn_b;
    bool fused_gu;
    const int32_t* slot_tab;  // [NE] the expert's slot, -1 not held; | SLOT_COARSE: only the coarse tier of its record is
    // picked_out [n][K] x 3: the picks computed (-1: left out), the released weights (float), the released picks
    size_t rlog_f_off, x_h_off, y_f_off, picked_out_off, scratch_off, scratch_end;
    const Weight *sg, *su, *sd, *rc_g, *rc_u, *rc_d;
    // > 0: experts at rank prog_fine or below for every position run from the coarse tier, in format exp_fmt_coarse
    int prog_fine = 0;
    uint32_t exp_fmt_coarse = 0;
  };
  static constexpr int32_t SLOT_COARSE = 0x40000000;
  static size_t dec_route_scratch(int W, int H, int NE, int K, int I, int SI, int RI);  // bytes (scratch_end - scratch_off)
  bool dec_route_moe(const DecRouteCfg& cfg);
  uint32_t dec_abort_flag() const;
  bool dec_cb_commit_wait();
  struct DecMatJob {
    const Weight* w;
    int R;
    const float* const* x;
    float* const* y;
  };
  bool dec_mats_run(int n, const DecMatJob* jobs, int nj, uint8_t* done = nullptr);
  // counters
  double ms_stage = 0, ms_gpu = 0, flops = 0;
  double dec_wall_ms = 0, dec_gpu_ms = 0;
  long sets = 0, failed = 0, dec_cbs = 0;
  void dec_reset_prof() { dec_wall_ms = dec_gpu_ms = 0; dec_cbs = 0; }
  size_t buffer_bytes() const;
  void trim();  // give the staging / output buffers back
  GpuHalf() = default;
  GpuHalf(const GpuHalf&) = delete;
  GpuHalf& operator=(const GpuHalf&) = delete;
  ~GpuHalf();
};
#else
struct GpuHalf {
  struct Exp {
    const Weight *gate, *up, *down;
    std::vector<int> pos, row;
  };
  static bool device_is_high_bw() { return false; }
  bool init() { return false; }
  bool wrap(const void*, size_t) { return false; }
  bool holds(const Weight&) const { return false; }
  size_t wrapped_bytes() const { return 0; }
  void touch() {}
  void begin() {}
  int input(const float* const*, int, int) { return -1; }
  int add(const Weight&, int, int, int, const int* = nullptr) { return -1; }
  bool run(Pool&) { return false; }
  void row(int, int, float*) const {}
  bool moe(Pool&, const float* const*, int, int, int, int, const std::vector<Exp>&, const float*, const Weight*, const Weight*,
           const Weight*, int, const float*, float* const*) {
    return false;
  }
  bool moe_begin(Pool&, const float* const*, int, int, int, int, const Weight*, const Weight*, const Weight*, int, int = 0, float = 0.f, float = 0.f) {
    return false;
  }
  bool attn(Pool&, const _Float16*, const _Float16*, int, int, int, int, int, const float* const*, const std::vector<int>* const*, float* const*) {
    return false;
  }
  bool gdn(Pool&, int, int, int, int, int, float*, const float*, int, const float*, int, int, int, int, float*, int, const float*, const float*,
           const float*, bool, float) {
    return false;
  }
  bool moe_wave(Pool&, const Exp* const*, int) { return false; }
  bool moe_end(Pool&, const float*, const float*, float* const*) { return false; }
  struct DFlashLayerW {
    const float *n1, *n2;
    const Weight *q, *k, *v, *o, *g, *u, *d;
  };
  bool dflash_forward(int, int, int, int, int, int, const float*, const DFlashLayerW*, const float* const*, const float* const*, int, int,
                      const float*, const Weight*, int, float*, float*) { return false; }
  bool dec_ready() const { return false; }
  bool dec_supports(const Weight&, bool = true) const { return false; }
  void dec_const_reset() {}
  size_t dec_const(const void*, size_t) { return 0; }
  bool dec_begin_pass(size_t, size_t = 0, size_t = 0) { return false; }
  void dec_state_reset() {}
  size_t dec_alloc(size_t) { return 0; }
  void* dec_ptr(size_t) { return nullptr; }
  bool dec_cb_open() { return false; }
  void dec_barrier() {}
  enum DecPost { POST_NONE = 0, POST_HC_LO = 1, POST_HC_INJ = 2 };
  bool dec_mat(const Weight&, int, int, size_t, size_t, uint32_t, bool = true, DecPost = POST_NONE, float = 0.f) { return false; }
  void dec_hc_norm(int, int, int, float, size_t, size_t, size_t, size_t) {}
  void dec_hc_mix(int, int, int, size_t, size_t, uint32_t, size_t, size_t) {}
  void dec_hc_add(int, int, int, size_t, size_t, uint32_t, size_t, size_t = ~(size_t)0) {}
  void dec_copy_tap(int, int, int, int, int, size_t, size_t) {}
  bool dec_gdn_conv(int, int, int, void*, void*, size_t, size_t, uint32_t, size_t, size_t) { return false; }
  bool dec_gdn(int, int, int, int, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, float, void*, void*, size_t, size_t,
               size_t, size_t, size_t, size_t, size_t) { return false; }
  struct DecQsaCfg {
    int n = 0, NQ = 0, NKV = 0, HD = 0, ROT = 0, IXH = 0, IXD = 0, budget = 0, ratio = 1, pos = 0, ctx = 0;
    uint32_t ldp = 0;
    float eps = 0.f;
    _Float16 *K = nullptr, *V = nullptr, *ixk = nullptr;
    float* ixp = nullptr;
    size_t pj_off = 0, rope_off = 0, brope_off = 0, out_h_off = 0, scratch_off = 0, scratch_end = 0;
    size_t qn_coff = 0, kn_coff = 0, ixqn_coff = 0, ixkn_coff = 0;
    int blocks() const { return (pos + n) / ratio - pos / ratio; }  // completed by the pass
    int complete() const { return (pos + n) / ratio; }              // at its last position
    size_t scratch_bytes() const {
      return (size_t)n * ((size_t)NQ * HD * 2 + (size_t)IXH * IXD * 4 + (size_t)complete() * 4 + (size_t)(budget + ratio) * 4) +
             part_bytes() + 2048;
    }
    int parts() const { return (std::min(pos + n, budget + ratio) + 255) / 256; }  // of a position's keys, at most (QSA_PART)
    size_t part_bytes() const { return (size_t)n * (NQ + 15 * NKV) * parts() * (HD + 2) * 4; }  // (a key head's queries in 8s or 16s)
  };
  bool dec_qsa_ok(const DecQsaCfg&) const { return false; }
  bool dec_qsa(const DecQsaCfg&) { return false; }
  bool dec_moe(int, int, int, int, int, int, float, float, size_t, const Exp* const*, int, const Weight*, const Weight*,
               const Weight*, const float*, const float*, size_t, size_t, size_t,
               const Weight* = nullptr, const Weight* = nullptr, const Weight* = nullptr, int = 0) { return false; }
  struct DecRouteCfg {
    int layer = 0, W = 0, H = 0, NE = 0, K = 0, I = 0, SI = 0, RI = 0, act = 0, k_base = 0;
    bool renorm = true, sh_scalar_gate = false, approx_on = false, sticky_on = false, sticky_unbiasw = false, bdrop = false;
    float gcap = 0, ucap = 0, bL = 0, tau_L = 0, read_w = 0, read_mass = 0, gate_thr = 0;
    int gate_keep = 0;
    uint32_t exp_fmt = 0;
    float exp_gmul = 1.f;
    const void* slab_base = nullptr;
    size_t slab_bytes = 0, rec_bytes = 0;
    size_t gu_c = 0, gu_s = 0, gu_b = 0, up_c = 0, up_s = 0, up_b = 0, dn_c = 0, dn_s = 0, dn_b = 0;
    bool fused_gu = false;
    const int32_t* slot_tab = nullptr;
    size_t rlog_f_off = 0, x_h_off = 0, y_f_off = 0, picked_out_off = 0, scratch_off = 0, scratch_end = 0;
    const Weight *sg = nullptr, *su = nullptr, *sd = nullptr, *rc_g = nullptr, *rc_u = nullptr, *rc_d = nullptr;
    int prog_fine = 0;
    uint32_t exp_fmt_coarse = 0;
  };
  static constexpr int32_t SLOT_COARSE = 0x40000000;
  static size_t dec_route_scratch(int, int, int, int, int, int, int) { return 0; }
  bool dec_route_moe(const DecRouteCfg&) { return false; }
  uint32_t dec_abort_flag() const { return 0; }
  bool dec_cb_commit_wait() { return false; }
  struct DecMatJob {
    const Weight* w;
    int R;
    const float* const* x;
    float* const* y;
  };
  bool dec_mats_run(int, const DecMatJob*, int, uint8_t* = nullptr) { return false; }
  double ms_stage = 0, ms_gpu = 0, flops = 0;
  double dec_wall_ms = 0, dec_gpu_ms = 0;
  long sets = 0, failed = 0, dec_cbs = 0;
  void dec_reset_prof() { dec_wall_ms = dec_gpu_ms = 0; dec_cbs = 0; }
  size_t buffer_bytes() const { return 0; }
  void trim() {}
};
#endif

// run_rows_n with the products on the GPU in half precision (fast prompt path): every job whose matrix the GPU takes
// (8- / 4-bit affine, wrapped, whole rows) runs there, the rest on the CPU (their exact kernels). false: the GPU did not
// complete its set (its jobs' outputs are not written; the caller computes them). gpu null: run_rows_n.
bool run_rows_n_half(Pool& pool, GpuHalf* gpu, const JobN* jobs, int nj, int chunk, double* bytes);

}  // namespace dm
