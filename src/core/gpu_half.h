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
#include <string>
#include <vector>

#include "dmeng/pool.h"
#include "dmeng/weights.h"

namespace dm {

// ---- DeepSeek-V4.1's layer (src/models/deepseek_v41) of n <= 8 positions, fp32 as its CPU path (GpuHalf::dec_ds_*): *_off workspace
// offsets, *_coff the constant buffer's (dec_const); GPU_NONE: not given
constexpr size_t GPU_NONE = ~(size_t)0;
// the hyper-connection between two blocks over the streams h [n][4][H]. post: the block's output blk [n][H] into them by the mixes of
// z [n][24], the block's projection of nh (Flash::hc_finish, hc_post); the next block's mix goes to pre [n][4]. pre: the next
// block's input, pre's mix of the streams rms-normed times w [H], to x_f (fp32) and / or x_h (half) [n][H], and nh [n][4 H] (half),
// the streams over their rms: what the next block's z is projected from
struct DsMixCfg {
  int n = 0, H = 0, iters = 20;
  bool post = false, pre = false;
  float eps = 0.f, hc_eps = 0.f;
  const float *scale = nullptr, *base = nullptr;  // the block's [3], [24] (post)
  size_t h_off = 0, blk_off = 0, z_off = 0, pre_off = 0, w_coff = 0, nh_off = GPU_NONE, x_f_off = GPU_NONE, x_h_off = GPU_NONE, scratch_off = 0;
  size_t scratch_bytes() const { return (size_t)n * ((size_t)H * 4 + (size_t)((H + 127) / 128) * 8) + 512; }
};
// the attention from its projections (fp32: q [n][NH D], kv [n][D]; a KV source layer's ckv, gate [n][D]; an index layer's iq
// [n][IH ID], iw [n][IH]) to the heads out_h_off, half, in wo_a's group order [OG][n][NH D / OG] (Flash::attn_core). C: the
// position-major cache (page-aligned, `stride` halves a position), o_* a slot's place in it; written at the pass's positions
struct DsAttnCfg {
  int n = 0, NH = 0, D = 0, RD = 0, OG = 1, window = 0, ratio = 0, pos = 0, ctx = 0;
  bool src = false, idx = false;  // (src: idx too)
  int IH = 0, ID = 0, topk = 0, cmode = 0, blocks = 0, block = 1;  // cmode: 0 all groups, 1 this layer chooses the candidate blocks, 2 within them
  float eps = 0.f;
  _Float16* C = nullptr;
  size_t stride = 0, o_kv = 0, o_ckv = 0, o_gate = 0, o_c = 0, o_ik = 0;  // o_c, o_ik: the source layer's (src: this one's)
  size_t q_off = 0, kv_off = 0, ckv_off = 0, gate_off = 0, iq_off = 0, iw_off = 0;
  size_t rope_off = 0, grope_off = 0;  // cosines, sines [2][RD / 2] per position; per group the pass completes, at its first position
  // the pass's choice, from an index layer to the ones behind it: sel [n][topk], nsel [n], cand [n][cand_ld] (uint32, both 0 at first)
  size_t sel_off = 0, nsel_off = 0, cand_off = 0;
  uint32_t cand_ld = 1;  // >= the candidate blocks of any index layer
  size_t kn_coff = 0, cn_coff = 0, ikn_coff = 0, sink_coff = 0;
  const Weight* ik = nullptr;  // the index keys' projection (src)
  size_t out_h_off = 0, scratch_off = 0, scratch_end = 0;
  int groups() const { return ratio > 0 ? (pos + n) / ratio : 0; }              // complete at the last position
  int closes() const { return ratio > 0 ? groups() - pos / ratio : 0; }         // ... by the pass
  int parts() const { return (std::min(window, pos + n) + std::min(topk, groups()) + 255) / 256; }  // of a position's keys, at most (DS_PART)
  size_t scratch_bytes() const {
    const size_t G = (size_t)groups();
    return (size_t)n * (G + (G + block - 1) / block + (size_t)NH * parts() * (D + 4)) * 4 + (size_t)closes() * ((size_t)D * 6 + (size_t)ID * 4) + 4096;
  }
};

// a weight format's number in the kernels (gpu_half_shaders.mm KFMT)
static inline uint32_t weight_fmt_id(Weight::Kind k) {
  switch (k) {
    case Weight::BF16: return 16;
    case Weight::F16: return 15;
    case Weight::F32: return 32;
    case Weight::AFF8: return 8;
    case Weight::AFF4_MSB2: return 2;
    case Weight::NVFP4: return 14;
    case Weight::NVFP4_MSB2: return 12;
    case Weight::MXFP4: return 24;
    case Weight::MXFP4_MSB2: return 22;
    case Weight::MXFP8: return 28;
    default: return 4;  // AFF4
  }
}

#if defined(DM_METAL)
struct GpuHalf {
  void* impl = nullptr;
  std::string init_error;  // why init() returned false
  // the default of gpu_decode in fast mode (--model-opt gpu_decode=0|1 is read first and overrides it; exact mode's default is
  // the CPU): does the GPU decode a few positions faster than the CPU here? Measured on every device (bw_probe)
  static bool device_is_high_bw();
  // Decoding a few positions streams the weights once per pass, so the side with more memory bandwidth wins it: large copies
  // timed on each side, once per process at the first call (a few ms)
  struct BwProbe {
    bool ran = false, gpu_wins = false;
    double gpu_gb_s = 0, cpu_gb_s = 0;  // bytes read + written
    double ms = 0, device_ms = 0;       // the probe, and opening the Metal device before it
    std::string name;
  };
  static const BwProbe& bw_probe();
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
  // Its context, kept on the GPU between drafts: per layer the projected keys and values of the last max_ctx committed
  // positions, a ring of fp32 rows [n_layers][k, v][max_ctx][H] in shared memory. dflash_ctx_init allocates it (once; again
  // only for other sizes, which empties it).
  static constexpr int DFLASH_PUSH_MAX = 8;
  bool dflash_ctx_init(int n_layers, int n_tap, int H, int max_ctx);
  float* dflash_ctx_row(int layer, bool value, int slot);  // the row in shared memory, between command buffers (null: no ring)
  // n <= DFLASH_PUSH_MAX positions' taps [n_tap H] into slots slot .. slot + n - 1 (no wrap), one command buffer: tap_proj,
  // then per layer the norm n1 and the k and v products, written straight to the ring. false: the slots are not to be used
  bool dflash_push_ctx(int slot, int n, const float* const* taps, const Weight& tap_proj, const DFlashLayerW* layers);
  // W positions after the ring's last S = min(S, max_ctx) positions, the next one's slot being ctx_pos % max_ctx
  bool dflash_forward(int n_layers, int W, int S, int H, int NH, int inter, const float* x_in, const DFlashLayerW* layers,
                      int ctx_pos, const float* norm_w, const Weight* union_proj, int U, float* nx_out, float* ulog_out);
  // ---- Composable Single-CB Metal Decode / Verify API (W=1..8)
  // what a pass needs, "" or the first condition that fails: every model's kernels, and those of one model's own blocks
  std::string dec_why() const, dec_qwen_why() const, dec_ink_why() const, dec_ds_why() const;
  bool dec_ready() const { return dec_why().empty(); }
  bool dec_supports(const Weight& w, bool allow_dense = true) const;
  void dec_const_reset();
  size_t dec_const(const void* data, size_t bytes);
  // min_jobs, min_tiles: the job and tile tables' least capacity (one command buffer's products)
  bool dec_begin_pass(size_t workspace_bytes, size_t min_jobs = 0, size_t min_tiles = 0);
  void dec_state_reset();  // forget the wrapped state memory (a pass over another state: its addresses may be reused ones)
  size_t dec_alloc(size_t bytes);
  void* dec_ptr(size_t off);
  // concurrent: products with no dec_barrier between them overlap on the GPU, whatever their format or buffer. For passes of the
  // products, the hyper-connection, Gated DeltaNet, QSA and MoE steps only (the ink and ds steps need the serial encoder)
  bool dec_cb_open(bool concurrent = false);
  void dec_barrier();
  // post (n <= 8): what is written of the product y. NONE: y, fp32; HC_LO: silu(y / arg), half; HC_INJ: 2 sigmoid(y / arg), fp32
  // (a hyper-connection's low-rank and injection outputs, arg its streams); HALF: y, half
  // HC_MIX: dec_hc_up_mix's own
  enum DecPost { POST_NONE = 0, POST_HC_LO = 1, POST_HC_INJ = 2, POST_HALF = 3, POST_HC_MIX = 4 };
  bool dec_mat(const Weight& w, int R, int n, size_t x_off, size_t y_off, uint32_t ld_y, bool allow_dense = true,
               DecPost post = POST_NONE, float arg = 0.f);
  void dec_hc_norm(int W, int HC, int H, float eps, size_t hyp_off, size_t nw_coff, size_t nrm_f_off, size_t nrm_h_off);
  void dec_hc_mix(int W, int HC, int H, size_t nrm_f_off, size_t up_f_off, uint32_t ld_up, size_t mix_h_off, size_t mix_f_off);
  // the up product (its rows [HC H] of the low-rank lo_h) and dec_hc_mix: with 4 streams one dispatch and the same bits (up_f_off
  // then not written), else the two
  void dec_hc_up_mix(const Weight& up, int W, int HC, int H, size_t lo_h_off, size_t nrm_f_off, size_t up_f_off, size_t mix_h_off,
                     size_t mix_f_off = ~(size_t)0);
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
  // ---- Inkling's block (src/models/inkling2_loop) of n <= 8 positions, fp32 as its CPU path: workspace offsets unless named
  // *_coff (dec_const); strides ld* in values, i the position
  bool dec_ink_ready() const { return dec_ink_why().empty(); }
  static constexpr size_t DEC_NONE = ~(size_t)0;
  struct DecNormCfg {
    int n = 0, m = 1, H = 0;
    float eps = 0.f;
    size_t x_off = 0, w_coff = DEC_NONE, y_f_off = DEC_NONE, y_h_off = DEC_NONE;
    uint32_t ldx_i = 0, ldx_j = 0, ldy_i = 0, ldy_j = 0, ldw = 0;
  };
  // rms norms of n x m vectors of H: x at i ldx_i + j ldx_j, times the weights at w_coff + j ldw, to y at i ldy_i + j ldy_j in
  // fp32 (y_f_off) and / or half (y_h_off); in place allowed
  void dec_ink_norm(const DecNormCfg& cfg);
  // depth attention: y [n][Q][H] = per query (q_coff [Q][H]) the ns <= 16 sources src [n][ld_src] of H weighted by their softmax
  bool dec_ink_depth_attn(int n, int Q, int H, int ns, size_t src_off, uint32_t ld_src, size_t q_coff, size_t y_off);
  // m message gates' combination: y [n][m][H] = (1 - tanh(f)) hs + tanh(g) msg, f and g [m][n][H]
  void dec_ink_gate(int n, int m, int H, size_t hs_off, uint32_t ldh_i, uint32_t ldh_j, size_t msg_off, uint32_t ldm_i, uint32_t ldm_j,
                    size_t f_off, size_t g_off, size_t y_off);
  // short convolution over the positions: x, y (not x), add (DEC_NONE: nothing) [n][C], weights [C][SC], state [SC - 1][C] oldest
  // first, st_out not st_in
  void dec_ink_sconv(int n, int C, int SC, size_t x_off, size_t w_coff, size_t st_in, size_t st_out, size_t add_off, size_t y_off);
  // the attention from its projections (fp32: q, g [n][NH HD], k, v [n][NKV HD], r [n][NH DREL], sink [n][NH]) to the gated heads
  // out_h_off [n][NH HD] (half): k and v convolved (weights [C][SC]; with dk_off, dv_off [n][NKV SC] [SC][C] + those), clipped /
  // normed and written to the page-aligned caches K, V [NKV][cap][HD]; win > 0: the last win keys in a ring of cap slots
  struct DecInkAttnCfg {
    int n = 0, NH = 0, NKV = 0, HD = 0, DREL = 0, REXT = 0, SC = 0, win = 0, cap = 0, pos = 0;
    float eps = 0.f, qkclip = 0.f, relclip = 0.f, tau[8] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    _Float16 *K = nullptr, *V = nullptr;
    size_t q_off = 0, k_off = 0, v_off = 0, r_off = 0, g_off = 0, sink_off = 0, dk_off = DEC_NONE, dv_off = DEC_NONE;
    size_t kw_coff = 0, vw_coff = 0, qclip_coff = 0, rclip_coff = 0, rel_coff = 0;
    size_t kst_in = 0, vst_in = 0, kst_out = 0, vst_out = 0, out_h_off = 0, scratch_off = 0, scratch_end = 0;
    int parts() const { return ((win > 0 ? std::min(pos + n, win) : pos + n) + 255) / 256; }  // of a position's keys, at most (INK_PART)
    size_t scratch_bytes() const { return (size_t)n * NH * ((size_t)HD + DREL + (size_t)parts() * (HD + 4)) * 4 + 1024; }
  };
  std::string dec_ink_attn_why(const DecInkAttnCfg& cfg) const;  // "": sizes dec_ink_attn runs, else the condition that fails
  bool dec_ink_attn_ok(const DecInkAttnCfg& cfg) const { return dec_ink_attn_why(cfg).empty(); }
  bool dec_ink_attn(const DecInkAttnCfg& cfg);           // (false: nothing encoded)
  // ---- DeepSeek-V4.1's layer (DsMixCfg, DsAttnCfg above)
  bool dec_ds_ready() const { return dec_ds_why().empty(); }
  void dec_ds_mix(const DsMixCfg& cfg);
  // the gated Engram value into the streams h [n][4][H]: kv [n][5 H] its projection, w [4 H] the products of the q and k weights
  void dec_ds_engram(int n, int H, float eps, size_t h_off, size_t kv_off, size_t w_coff);
  std::string dec_ds_attn_why(const DsAttnCfg& cfg) const;  // "": sizes dec_ds_attn runs, else the condition that fails
  bool dec_ds_attn_ok(const DsAttnCfg& cfg) const { return dec_ds_attn_why(cfg).empty(); }
  bool dec_ds_attn(const DsAttnCfg& cfg);           // (false: not to be used)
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
    // MoeView::SIGMOID_BIAS_TOPK_SCALED instead of SOFTMAX_TOPK_RENORM: top K by sigmoid + router_bias [NE], weights x route_scale
    bool sigmoid = false;
    bool sqrtsoftplus = false;  // with sigmoid: MoeView::SQRTSOFTPLUS_BIAS_TOPK_SCALED, the scores sqrt(softplus)
    float route_scale = 1.f;
    const float* router_bias = nullptr;
    long trailer = -1;  // NVFP4 records with their own multipliers (ExpertFormat::trailer; exp_gmul is then not read)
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
  // ---- the output head of n <= 8 final hidden states hns [n][head.cols] in one command buffer: per position the argmax over
  // rows [0, VO) (the first on ties) and, with out_conf, its softmax probability after the softcap (c > 0: c tanh(x / c)).
  // Only the ids and probabilities are read back. A head outside every wrapped region is wrapped here (its memory must then
  // outlive this object). false: not computed, nothing written (caller: CPU)
  bool head_argmax_n(const Weight& head, int VO, float softcap, const float* hns, int n, int32_t* out_ids, float* out_conf);
  // counters
  double ms_stage = 0, ms_gpu = 0, flops = 0;
  double dec_wall_ms = 0, dec_gpu_ms = 0;
  long sets = 0, failed = 0, dec_cbs = 0;
  long dec_cbs_total = 0;  // (dec_reset_prof leaves it)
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
  std::string init_error = "this build has no Metal (DM_METAL off)";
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
  static constexpr int DFLASH_PUSH_MAX = 8;
  bool dflash_ctx_init(int, int, int, int) { return false; }
  float* dflash_ctx_row(int, bool, int) { return nullptr; }
  bool dflash_push_ctx(int, int, const float* const*, const Weight&, const DFlashLayerW*) { return false; }
  bool dflash_forward(int, int, int, int, int, int, const float*, const DFlashLayerW*, int, const float*, const Weight*, int, float*,
                      float*) { return false; }
  std::string dec_why() const { return init_error; }
  std::string dec_qwen_why() const { return init_error; }
  std::string dec_ink_why() const { return init_error; }
  std::string dec_ds_why() const { return init_error; }
  bool dec_ready() const { return false; }
  bool dec_supports(const Weight&, bool = true) const { return false; }
  void dec_const_reset() {}
  size_t dec_const(const void*, size_t) { return 0; }
  bool dec_begin_pass(size_t, size_t = 0, size_t = 0) { return false; }
  void dec_state_reset() {}
  size_t dec_alloc(size_t) { return 0; }
  void* dec_ptr(size_t) { return nullptr; }
  bool dec_cb_open(bool = false) { return false; }
  void dec_barrier() {}
  enum DecPost { POST_NONE = 0, POST_HC_LO = 1, POST_HC_INJ = 2, POST_HALF = 3 };
  bool dec_mat(const Weight&, int, int, size_t, size_t, uint32_t, bool = true, DecPost = POST_NONE, float = 0.f) { return false; }
  void dec_hc_norm(int, int, int, float, size_t, size_t, size_t, size_t) {}
  void dec_hc_mix(int, int, int, size_t, size_t, uint32_t, size_t, size_t) {}
  void dec_hc_up_mix(const Weight&, int, int, int, size_t, size_t, size_t, size_t, size_t = ~(size_t)0) {}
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
  bool dec_ink_ready() const { return false; }
  static constexpr size_t DEC_NONE = ~(size_t)0;
  struct DecNormCfg {
    int n = 0, m = 1, H = 0;
    float eps = 0.f;
    size_t x_off = 0, w_coff = DEC_NONE, y_f_off = DEC_NONE, y_h_off = DEC_NONE;
    uint32_t ldx_i = 0, ldx_j = 0, ldy_i = 0, ldy_j = 0, ldw = 0;
  };
  void dec_ink_norm(const DecNormCfg&) {}
  bool dec_ink_depth_attn(int, int, int, int, size_t, uint32_t, size_t, size_t) { return false; }
  void dec_ink_gate(int, int, int, size_t, uint32_t, uint32_t, size_t, uint32_t, uint32_t, size_t, size_t, size_t) {}
  void dec_ink_sconv(int, int, int, size_t, size_t, size_t, size_t, size_t, size_t) {}
  struct DecInkAttnCfg {
    int n = 0, NH = 0, NKV = 0, HD = 0, DREL = 0, REXT = 0, SC = 0, win = 0, cap = 0, pos = 0;
    float eps = 0.f, qkclip = 0.f, relclip = 0.f, tau[8] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    _Float16 *K = nullptr, *V = nullptr;
    size_t q_off = 0, k_off = 0, v_off = 0, r_off = 0, g_off = 0, sink_off = 0, dk_off = DEC_NONE, dv_off = DEC_NONE;
    size_t kw_coff = 0, vw_coff = 0, qclip_coff = 0, rclip_coff = 0, rel_coff = 0;
    size_t kst_in = 0, vst_in = 0, kst_out = 0, vst_out = 0, out_h_off = 0, scratch_off = 0, scratch_end = 0;
    int parts() const { return ((win > 0 ? std::min(pos + n, win) : pos + n) + 255) / 256; }  // of a position's keys, at most (INK_PART)
    size_t scratch_bytes() const { return (size_t)n * NH * ((size_t)HD + DREL + (size_t)parts() * (HD + 4)) * 4 + 1024; }
  };
  std::string dec_ink_attn_why(const DecInkAttnCfg&) const { return init_error; }
  bool dec_ink_attn_ok(const DecInkAttnCfg&) const { return false; }
  bool dec_ink_attn(const DecInkAttnCfg&) { return false; }
  bool dec_ds_ready() const { return false; }
  void dec_ds_mix(const DsMixCfg&) {}
  void dec_ds_engram(int, int, float, size_t, size_t, size_t) {}
  std::string dec_ds_attn_why(const DsAttnCfg&) const { return init_error; }
  bool dec_ds_attn_ok(const DsAttnCfg&) const { return false; }
  bool dec_ds_attn(const DsAttnCfg&) { return false; }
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
    // MoeView::SIGMOID_BIAS_TOPK_SCALED instead of SOFTMAX_TOPK_RENORM: top K by sigmoid + router_bias [NE], weights x route_scale
    bool sigmoid = false;
    bool sqrtsoftplus = false;  // with sigmoid: MoeView::SQRTSOFTPLUS_BIAS_TOPK_SCALED, the scores sqrt(softplus)
    float route_scale = 1.f;
    const float* router_bias = nullptr;
    long trailer = -1;  // NVFP4 records with their own multipliers (ExpertFormat::trailer; exp_gmul is then not read)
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
  bool head_argmax_n(const Weight&, int, float, const float*, int, int32_t*, float*) { return false; }
  double ms_stage = 0, ms_gpu = 0, flops = 0;
  double dec_wall_ms = 0, dec_gpu_ms = 0;
  long sets = 0, failed = 0, dec_cbs = 0;
  long dec_cbs_total = 0;  // (dec_reset_prof leaves it)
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
