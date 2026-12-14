// Single-command-buffer whole-pass Metal decode for Qwen4-35B-A3B (DMENG_GPU_DECODE=1).
#if defined(DM_METAL)
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu_decode.h"
#include "qwen4_exp.h"

namespace dm::qwen4 {

namespace {

struct MatDesc {
  uint64_t co, so, bo;
  uint32_t R, K, fmt, pad;
};

struct GdLayer {
  uint32_t lin, rec_bytes, gu_c, gu_s, gu_b, up_c, up_s, up_b, dn_c, dn_s, dn_b, pad;
  uint64_t ahc_n, mhc_n, g_conv, g_A, g_dt, g_gn, qn, kn, gdn_conv_off, gdn_S_off;
  MatDesc ahc_d, ahc_i, ahc_u, mhc_d, mhc_i, mhc_u;
  MatDesc qkv, z, wb, wa, o, q, k, v, router, shgate, sg, su, sd;
};

struct GdCfg {
  uint32_t H, HC, LOW, N, NL, NE, K, I, SI;
  uint32_t NKH, NVH, DK, DV, CK, NQ, NKV, HD, ROT, ctx;
  uint32_t sticky_depth, prog_fine, approx_on, k1, sigmoid_gate;
  float eps, sticky_beta, read_w, read_mass, gate_thr, dynk_thr;
  uint64_t fin_n;
  MatDesc fin_d, fin_u;
};

struct GdCtrl {
  int32_t miss_flag;
  int32_t miss_layer;
  int32_t kept_cnt[64];
  int32_t picks[64 * 16];
  int32_t slots[64 * 16];
  float weights[64 * 16];
  int32_t slot_tab[64 * 512];
};

// Scratch layout inside act_buf (in floats):
constexpr size_t ACT_HYP = 0;                 // 8192 (4 * 2048)
constexpr size_t ACT_NRM = 8192;              // 8192
constexpr size_t ACT_LO = 16384;              // 512
constexpr size_t ACT_UP = 16896;              // 8192
constexpr size_t ACT_INJ = 25088;             // 64
constexpr size_t ACT_MIX = 25152;             // 2048
constexpr size_t ACT_PROJ = 29248;            // 16384 (qkv/z/wb/wa or q/k/v)
constexpr size_t ACT_ATT = 53824;             // 4096
constexpr size_t ACT_RLOG = 57920;            // 512
constexpr size_t ACT_SHG = 58432;             // 64
constexpr size_t ACT_FLOATS = 110000;

static inline uint32_t weight_fmt(Weight::Kind k) {
  switch (k) {
    case Weight::AFF4: return 0;
    case Weight::AFF8: return 1;
    case Weight::BF16: return 4;
    case Weight::F32: return 5;
    case Weight::AFF4_MSB2: return 8;
    default: return 0;
  }
}

static MatDesc make_desc(const Weight& w, const uint8_t* base) {
  MatDesc d{};
  if (w.kind == Weight::NONE) return d;
  if (w.kind == Weight::AFF8S) {
    fprintf(stderr, "gpu_decode: unsupported AFF8S weight (%dx%d)\n", w.rows, w.cols);
    return d;
  }
  const uint8_t* p = (w.kind == Weight::BF16 || w.kind == Weight::F32) ? (const uint8_t*)w.w : w.c;
  if (!p) return d;
  d.co = (uint64_t)(p - base);
  d.so = w.s ? (uint64_t)((const uint8_t*)w.s - base) : 0;
  d.bo = w.b ? (uint64_t)((const uint8_t*)w.b - base) : 0;
  d.R = (uint32_t)w.rows;
  d.K = (uint32_t)w.cols;
  d.fmt = weight_fmt(w.kind);
  return d;
}

static const char* GD_SRC = R"(
#include <metal_stdlib>
using namespace metal;

struct MatDesc {
  ulong co, so, bo;
  uint R, K, fmt, pad;
};

struct GdLayer {
  uint lin, rec_bytes, gu_c, gu_s, gu_b, up_c, up_s, up_b, dn_c, dn_s, dn_b, pad;
  ulong ahc_n, mhc_n, g_conv, g_A, g_dt, g_gn, qn, kn, gdn_conv_off, gdn_S_off;
  MatDesc ahc_d, ahc_i, ahc_u, mhc_d, mhc_i, mhc_u;
  MatDesc qkv, z, wb, wa, o, q, k, v, router, shgate, sg, su, sd;
};

struct GdCfg {
  uint H, HC, LOW, N, NL, NE, K, I, SI;
  uint NKH, NVH, DK, DV, CK, NQ, NKV, HD, ROT, ctx;
  uint sticky_depth, prog_fine, approx_on, k1, sigmoid_gate;
  float eps, sticky_beta, read_w, read_mass, gate_thr, dynk_thr;
  ulong fin_n;
  MatDesc fin_d, fin_u;
};

struct GdCtrl {
  int miss_flag;
  int miss_layer;
  int kept_cnt[64];
  int picks[64 * 16];
  int slots[64 * 16];
  float weights[64 * 16];
  int slot_tab[64 * 512];
};

inline float2 mv_row2_dot(device const uchar* w, MatDesc m, uint r0, uint r1, bool has_r1, device const float* x, uint lane) {
  const uint K = m.K, NG = K / 64u;
  float a0 = 0.f, a1 = 0.f;
  if (m.fmt == 0u || m.fmt == 1u || m.fmt == 8u) {
    const ulong stride_w = m.fmt == 1u ? (ulong)K : (ulong)(K / 2u);
    device const uchar* w0p = w + m.co + (ulong)r0 * stride_w;
    device const uchar* w1p = w0p + stride_w;
    device const half* s0p = (device const half*)(w + m.so) + (ulong)r0 * NG;
    device const half* b0p = (device const half*)(w + m.bo) + (ulong)r0 * NG;
    device const half* s1p = s0p + NG;
    device const half* b1p = b0p + NG;
    for (uint k0 = 0; k0 < K; k0 += 256u) {
      const uint k = k0 + lane * 8u;
      if (k >= K) continue;
      const uint g = k / 64u;
      const float4 x0 = *(device const float4*)(x + k);
      const float4 x1 = *(device const float4*)(x + k + 4u);
      const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
      auto one = [&](device const uchar* wp, float sc, float bi, thread float& acc) {
        float4 c0, c1;
        if (m.fmt == 1u) {
          c0 = float4(*(device const uchar4*)(wp + k));
          c1 = float4(*(device const uchar4*)(wp + k + 4u));
        } else {
          const uint pk = *(device const uint*)(wp + k / 2u);
          if (m.fmt == 8u) {
            c0 = float4(float((pk & 12u)) + 1.5f, float(((pk >> 4) & 12u)) + 1.5f, float(((pk >> 8) & 12u)) + 1.5f, float(((pk >> 12) & 12u)) + 1.5f);
            c1 = float4(float(((pk >> 16) & 12u)) + 1.5f, float(((pk >> 20) & 12u)) + 1.5f, float(((pk >> 24) & 12u)) + 1.5f, float(((pk >> 28) & 12u)) + 1.5f);
          } else {
            c0 = float4(float(pk & 15u), float((pk >> 4) & 15u), float((pk >> 8) & 15u), float((pk >> 12) & 15u));
            c1 = float4(float((pk >> 16) & 15u), float((pk >> 20) & 15u), float((pk >> 24) & 15u), float((pk >> 28) & 15u));
          }
        }
        acc = fma(sc, dot(c0, x0) + dot(c1, x1), fma(bi, xs, acc));
      };
      one(w0p, float(s0p[g]), float(b0p[g]), a0);
      if (has_r1) one(w1p, float(s1p[g]), float(b1p[g]), a1);
    }
  } else if (m.fmt == 4u) {
    device const ushort* w0p = (device const ushort*)(w + m.co) + (ulong)r0 * K;
    device const ushort* w1p = w0p + K;
    for (uint k0 = 0; k0 < K; k0 += 256u) {
      const uint k = k0 + lane * 8u;
      if (k >= K) continue;
      const float4 x0 = *(device const float4*)(x + k);
      const float4 x1 = *(device const float4*)(x + k + 4u);
      const float4 w0 = as_type<float4>(uint4(*(device const ushort4*)(w0p + k)) << 16);
      const float4 w1 = as_type<float4>(uint4(*(device const ushort4*)(w0p + k + 4u)) << 16);
      a0 += dot(w0, x0) + dot(w1, x1);
      if (has_r1) {
        const float4 u0 = as_type<float4>(uint4(*(device const ushort4*)(w1p + k)) << 16);
        const float4 u1 = as_type<float4>(uint4(*(device const ushort4*)(w1p + k + 4u)) << 16);
        a1 += dot(u0, x0) + dot(u1, x1);
      }
    }
  } else {
    device const float* w0p = (device const float*)(w + m.co) + (ulong)r0 * K;
    device const float* w1p = w0p + K;
    for (uint k0 = 0; k0 < K; k0 += 256u) {
      const uint k = k0 + lane * 8u;
      if (k >= K) continue;
      const float4 x0 = *(device const float4*)(x + k);
      const float4 x1 = *(device const float4*)(x + k + 4u);
      a0 += dot(*(device const float4*)(w0p + k), x0) + dot(*(device const float4*)(w0p + k + 4u), x1);
      if (has_r1) a1 += dot(*(device const float4*)(w1p + k), x0) + dot(*(device const float4*)(w1p + k + 4u), x1);
    }
  }
  return float2(simd_sum(a0), has_r1 ? simd_sum(a1) : 0.f);
}

// 4 simdgroups / TG, 2 rows / simdgroup = 8 rows / TG (fused x load per 2 rows)
kernel void gd_mv(device const uchar* w [[buffer(0)]], device float* act [[buffer(1)]], device const GdCtrl* ctrl [[buffer(2)]],
                  constant MatDesc& m [[buffer(3)]], constant uint2& io [[buffer(4)]],
                  uint tgi [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  const uint r0 = tgi * 8u + sg * 2u, r1 = r0 + 1u;
  if (r0 >= m.R) return;
  const bool has_r1 = r1 < m.R;
  const float2 y = mv_row2_dot(w, m, r0, r1, has_r1, act + io.x, lane);
  if (lane == 0u) {
    device float* yp = act + io.y;
    yp[r0] = y.x;
    if (has_r1) yp[r1] = y.y;
  }
}

// Fused 2-matrix projection sharing one input vector (e.g. [ahc_d, ahc_i], [mhc_d, mhc_i], [router, shgate])
kernel void gd_mv2(device const uchar* w [[buffer(0)]], device float* act [[buffer(1)]], device const GdCtrl* ctrl [[buffer(2)]],
                   constant MatDesc& m0 [[buffer(3)]], constant MatDesc& m1 [[buffer(4)]], constant uint4& io [[buffer(5)]],
                   uint tgi [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  const uint g0 = tgi * 8u + sg * 2u;
  if (g0 < m0.R) {
    const uint r0 = g0, r1 = r0 + 1u;
    const bool has_r1 = r1 < m0.R;
    const float2 y = mv_row2_dot(w, m0, r0, r1, has_r1, act + io.x, lane);
    if (lane == 0u) {
      device float* yp = act + io.y;
      yp[r0] = y.x;
      if (has_r1) yp[r1] = y.y;
    }
  } else {
    const uint r0 = g0 - m0.R, r1 = r0 + 1u;
    if (r0 >= m1.R) return;
    const bool has_r1 = r1 < m1.R;
    const float2 y = mv_row2_dot(w, m1, r0, r1, has_r1, act + io.x, lane);
    if (lane == 0u) {
      device float* yp = act + io.z;
      yp[r0] = y.x;
      if (has_r1) yp[r1] = y.y;
    }
  }
}

// Fused 3-matrix projection sharing one input vector (e.g. [q, k, v])
kernel void gd_mv3(device const uchar* w [[buffer(0)]], device float* act [[buffer(1)]], device const GdCtrl* ctrl [[buffer(2)]],
                   constant MatDesc& m0 [[buffer(3)]], constant MatDesc& m1 [[buffer(4)]], constant MatDesc& m2 [[buffer(5)]],
                   constant uint4& io [[buffer(6)]],
                   uint tgi [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  const uint g0 = tgi * 8u + sg * 2u;
  MatDesc m;
  uint r0, yoff;
  if (g0 < m0.R) { m = m0; r0 = g0; yoff = io.y; }
  else if (g0 < m0.R + m1.R) { m = m1; r0 = g0 - m0.R; yoff = io.z; }
  else { m = m2; r0 = g0 - m0.R - m1.R; yoff = io.w; }
  if (r0 >= m.R) return;
  const uint r1 = r0 + 1u;
  const bool has_r1 = r1 < m.R;
  const float2 y = mv_row2_dot(w, m, r0, r1, has_r1, act + io.x, lane);
  if (lane == 0u) {
    device float* yp = act + yoff;
    yp[r0] = y.x;
    if (has_r1) yp[r1] = y.y;
  }
}

// Fused 4-matrix projection sharing one input vector (e.g. [qkv, z, wb, wa])
kernel void gd_mv4(device const uchar* w [[buffer(0)]], device float* act [[buffer(1)]], device const GdCtrl* ctrl [[buffer(2)]],
                   constant MatDesc& m0 [[buffer(3)]], constant MatDesc& m1 [[buffer(4)]],
                   constant MatDesc& m2 [[buffer(5)]], constant MatDesc& m3 [[buffer(6)]],
                   constant uint4& io [[buffer(7)]], constant uint& y3 [[buffer(8)]],
                   uint tgi [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  const uint g0 = tgi * 8u + sg * 2u;
  MatDesc m;
  uint r0, yoff;
  if (g0 < m0.R) { m = m0; r0 = g0; yoff = io.y; }
  else if (g0 < m0.R + m1.R) { m = m1; r0 = g0 - m0.R; yoff = io.z; }
  else if (g0 < m0.R + m1.R + m2.R) { m = m2; r0 = g0 - m0.R - m1.R; yoff = io.w; }
  else { m = m3; r0 = g0 - m0.R - m1.R - m2.R; yoff = y3; }
  if (r0 >= m.R) return;
  const uint r1 = r0 + 1u;
  const bool has_r1 = r1 < m.R;
  const float2 y = mv_row2_dot(w, m, r0, r1, has_r1, act + io.x, lane);
  if (lane == 0u) {
    device float* yp = act + yoff;
    yp[r0] = y.x;
    if (has_r1) yp[r1] = y.y;
  }
}

// Fused output projection + hyper-connection stream residual add (saves gd_hc_res dispatch after o)
kernel void gd_mv_res(device const uchar* w [[buffer(0)]], device float* act [[buffer(1)]], device const GdCtrl* ctrl [[buffer(2)]],
                      constant MatDesc& m [[buffer(3)]], constant uint& xoff [[buffer(4)]], constant uint& HC [[buffer(5)]],
                      uint tgi [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  const uint r0 = tgi * 8u + sg * 2u, r1 = r0 + 1u;
  if (r0 >= m.R) return;
  const bool has_r1 = r1 < m.R;
  const float2 y = mv_row2_dot(w, m, r0, r1, has_r1, act + xoff, lane);
  if (lane == 0u) {
    const uint H = m.R;
    for (uint s = 0u; s < HC; s++) {
      const float inj = act[25088u + s];
      act[(ulong)s * H + r0] = fma(y.x, inj, act[(ulong)s * H + r0]);
      if (has_r1) act[(ulong)s * H + r1] = fma(y.y, inj, act[(ulong)s * H + r1]);
    }
  }
}

// 1 TG per stream (HC TGs, 128 threads/TG)
kernel void gd_hc_norm(device const uchar* res [[buffer(0)]], device float* act [[buffer(1)]], device const GdCtrl* ctrl [[buffer(2)]],
                       constant ulong& noff [[buffer(3)]], constant uint& H [[buffer(4)]], constant float& eps [[buffer(5)]],
                       uint s [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  device const float* x = act + 0u + (ulong)s * H;
  device const float* nw = (device const float*)(res + noff) + (ulong)s * H;
  device float* o = act + 8192u + (ulong)s * H;
  float ss = 0.f;
  for (uint i = tid; i < H; i += 128u) ss += x[i] * x[i];
  ss = simd_sum(ss);
  threadgroup float red[4];
  if (lane == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float t = lane < 4u ? red[lane] : 0.f;
    t = simd_sum(t);
    if (lane == 0u) red[0] = rsqrt(t / float(H) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rs = red[0];
  for (uint i = tid; i < H; i += 128u) o[i] = x[i] * rs * nw[i];
}

kernel void gd_hc_lo(device float* act [[buffer(1)]], device const GdCtrl* ctrl [[buffer(2)]],
                     constant uint& LOW [[buffer(3)]], constant uint& HC [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
  if (ctrl->miss_flag != 0 || tid >= LOW) return;
  const float v = act[16384u + tid] / float(HC);
  act[16384u + tid] = v / (1.0f + exp(-v));
}

kernel void gd_hc_mix(device float* act [[buffer(1)]], device const GdCtrl* ctrl [[buffer(2)]],
                      constant uint& H [[buffer(3)]], constant uint& HC [[buffer(4)]], constant uint& has_inj [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
  if (ctrl->miss_flag != 0) return;
  if (i < H) {
    float acc = 0.f;
    for (uint s = 0; s < HC; s++) {
      const float u = act[16896u + (ulong)s * H + i];
      const float nm = act[8192u + (ulong)s * H + i];
      acc = fma(1.0f / (1.0f + exp(-u)), nm, acc);
    }
    act[25152u + i] = acc / float(HC);
  }
  if (has_inj && i < HC) {
    act[25088u + i] = 2.0f / (1.0f + exp(-act[25088u + i] / float(HC)));
  }
}

kernel void gd_hc_res(device float* act [[buffer(1)]], device const GdCtrl* ctrl [[buffer(2)]],
                      constant uint& H [[buffer(3)]], constant uint& HC [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (ctrl->miss_flag != 0 || i >= H) return;
  const float b = act[27200u + i];
  for (uint s = 0; s < HC; s++) {
    act[(ulong)s * H + i] = fma(b, act[25088u + s], act[(ulong)s * H + i]);
  }
}

// Conv1d (CK = 4) over qkv -> cv (ACT_CV = 45632), updates gdn conv state in place.
kernel void gd_gdn_conv(device const uchar* res [[buffer(0)]], device float* act [[buffer(1)]],
                        device float* gdn_st [[buffer(2)]], device const GdCtrl* ctrl [[buffer(3)]],
                        constant ulong& conv_w_off [[buffer(4)]], constant ulong& conv_st_off [[buffer(5)]],
                        constant uint& C [[buffer(6)]], uint ch [[thread_position_in_grid]]) {
  if (ctrl->miss_flag != 0 || ch >= C) return;
  device const float* cw = (device const float*)(res + conv_w_off);
  device float* st = (device float*)((device uchar*)gdn_st + conv_st_off);
  const float x3 = act[29248u + ch];
  const float s0 = st[ch], s1 = st[C + ch], s2 = st[2u * C + ch];
  st[ch] = s1;
  st[C + ch] = s2;
  st[2u * C + ch] = x3;
  const float a = cw[(ulong)ch * 4u + 0u] * s0 + cw[(ulong)ch * 4u + 1u] * s1 + cw[(ulong)ch * 4u + 2u] * s2 + cw[(ulong)ch * 4u + 3u] * x3;
  act[45632u + ch] = a / (1.0f + exp(-a));
}

// 1 TG per value head (NVH TGs, 128 threads/TG), n = 1 step
kernel void gd_gdn_step(device const uchar* res [[buffer(0)]], device float* act [[buffer(1)]],
                        device float* gdn_st [[buffer(2)]], device const GdCtrl* ctrl [[buffer(3)]],
                        constant GdLayer& gl [[buffer(4)]], constant GdCfg& cfg [[buffer(5)]],
                        uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  constexpr uint DK = 128u, DV = 128u;
  threadgroup float qk[2u * DK];
  threadgroup float ys[DV];
  threadgroup float red[2];
  const uint row = tid / 4u, part = tid % 4u, kh = h / (cfg.NVH / cfg.NKH);
  device float* S = (device float*)((device uchar*)gdn_st + gl.gdn_S_off) + ((ulong)h * DV + row) * DK + part * 32u;
  device const float* cv = act + 45632u;
  device const float* z = act + 29248u + gl.qkv.R;
  device const float* bb = z + cfg.NVH * DV;
  device const float* aa = bb + cfg.NVH;
  if (tid < 2u * DK) qk[tid] = tid < DK ? cv[kh * DK + tid] : cv[cfg.NKH * DK + kh * DK + tid - DK];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2u) {
    float a = 0.f;
    for (uint i = ln; i < DK; i += 32u) a += qk[sg * DK + i] * qk[sg * DK + i];
    a = simd_sum(a);
    if (ln == 0u) red[sg] = a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rq = 1.0f / sqrt(red[0] + 1e-6f) / sqrt((float)DK), rk = 1.0f / sqrt(red[1] + 1e-6f);
  const float A_h = ((device const float*)(res + gl.g_A))[h];
  const float dt_h = ((device const float*)(res + gl.g_dt))[h];
  const float beta = 1.0f / (1.0f + exp(-bb[h]));
  const float xa = aa[h] + dt_h;
  const float g = exp(-exp(A_h) * (xa > 20.0f ? xa : log(1.0f + exp(xa))));
  float pr = 0.f;
  float sreg[32];
  for (uint j = 0; j < 32u; j++) {
    sreg[j] = S[j] * g;
    pr += sreg[j] * qk[DK + part * 32u + j] * rk;
  }
  pr += simd_shuffle_xor(pr, 1);
  pr += simd_shuffle_xor(pr, 2);
  const float v = cv[2u * cfg.NKH * DK + h * DV + row];
  const float delta = (v - pr) * beta;
  float o = 0.f;
  for (uint j = 0; j < 32u; j++) {
    sreg[j] += qk[DK + part * 32u + j] * rk * delta;
    S[j] = sreg[j];
    o += sreg[j] * qk[part * 32u + j] * rq;
  }
  o += simd_shuffle_xor(o, 1);
  o += simd_shuffle_xor(o, 2);
  if (part == 0u) ys[row] = o;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float sum2 = 0.f;
    for (uint i = ln; i < DV; i += 32u) sum2 += ys[i] * ys[i];
    sum2 = simd_sum(sum2);
    if (ln == 0u) red[0] = 1.0f / sqrt(sum2 / float(DV) + cfg.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = red[0];
  device const float* gn = (device const float*)(res + gl.g_gn);
  device float* out = act + 53824u + (ulong)h * DV;
  if (tid < DV) {
    const float zv = z[(ulong)h * DV + tid];
    const float gz = cfg.sigmoid_gate ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
    out[tid] = ys[tid] * inv * gn[tid] * gz;
  }
}

// QSA KV + RoPE: NQ + NKV TGs, 128 threads/TG
kernel void gd_qsa_kv(device const uchar* res [[buffer(0)]], device float* act [[buffer(1)]],
                      device half* Kc [[buffer(2)]], device half* Vc [[buffer(3)]],
                      device const float* rope_inv [[buffer(4)]], device const GdCtrl* ctrl [[buffer(5)]],
                      constant GdLayer& gl [[buffer(6)]], constant GdCfg& cfg [[buffer(7)]],
                      constant uint& pos [[buffer(8)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  const uint HD = cfg.HD, half_r = cfg.ROT / 2u;
  const bool is_q = tg < cfg.NQ;
  const uint h = is_q ? tg : tg - cfg.NQ;
  device const float* src = is_q ? (act + 29248u + (ulong)h * 2u * HD) : (act + 29248u + gl.q.R + (ulong)h * HD);
  device const float* nw = (device const float*)(res + (is_q ? gl.qn : gl.kn));
  threadgroup float tmp[512];
  threadgroup float red[4];
  float ss = 0.f;
  for (uint i = tid; i < HD; i += 128u) {
    const float v = src[i];
    tmp[i] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float t = lane < 4u ? red[lane] : 0.f;
    t = simd_sum(t);
    if (lane == 0u) red[0] = rsqrt(t / float(HD) + cfg.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rs = red[0];
  for (uint i = tid; i < HD; i += 128u) tmp[i] = tmp[i] * rs * nw[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < half_r) {
    const float ang = float(pos) * rope_inv[tid];
    const float cs = cos(ang), sn = sin(ang);
    const float a = tmp[tid], b = tmp[tid + half_r];
    tmp[tid] = a * cs - b * sn;
    tmp[tid + half_r] = b * cs + a * sn;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_q) {
    device float* q_out = act + 45632u + (ulong)h * HD;
    device const float* g_src = src + HD;
    for (uint i = tid; i < HD; i += 128u) {
      q_out[i] = tmp[i];
      act[45632u + cfg.NQ * HD + (ulong)h * HD + i] = g_src[i];
    }
  } else {
    const ulong at = ((ulong)h * cfg.ctx + pos) * HD;
    device const float* vp = act + 29248u + gl.q.R + gl.k.R + (ulong)h * HD;
    for (uint i = tid; i < HD; i += 128u) {
      Kc[at + i] = half(tmp[i]);
      Vc[at + i] = half(vp[i]);
    }
  }
}

// QSA dense attention (pos < budget): NQ TGs, 128 threads/TG (4 simdgroups split keys t=sg, sg+4... with 0 barriers in loop)
kernel void gd_qsa_attn(device float* act [[buffer(1)]], device const half* Kc [[buffer(2)]], device const half* Vc [[buffer(3)]],
                        device const GdCtrl* ctrl [[buffer(4)]], constant GdCfg& cfg [[buffer(5)]], constant uint& pos [[buffer(6)]],
                        uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  const uint HD = cfg.HD, kvh = h / (cfg.NQ / cfg.NKV), n = pos + 1u;
  const float scale = rsqrt(float(HD));
  device const float* q = act + 45632u + (ulong)h * HD;
  device const float* gate = act + 45632u + cfg.NQ * HD + (ulong)h * HD;
  device const half* Kb = Kc + (ulong)kvh * cfg.ctx * HD;
  device const half* Vb = Vc + (ulong)kvh * cfg.ctx * HD;

  // Each of the 4 simdgroups handles t = sg, sg+4, ...; 32 lanes each hold HD/32 = 8 elems
  float qh[8], acc[8];
  for (uint k = 0; k < 8u; k++) {
    const uint d = lane + k * 32u;
    qh[k] = d < HD ? float(half(q[d])) : 0.f;
    acc[k] = 0.f;
  }
  float m = -INFINITY, l = 0.f;
  for (uint t = sg; t < n; t += 4u) {
    const ulong off = (ulong)t * HD;
    float p = 0.f;
    for (uint k = 0; k < 8u; k++) {
      const uint d = lane + k * 32u;
      if (d < HD) p += qh[k] * float(Kb[off + d]);
    }
    const float sc = simd_sum(p) * scale;
    const float mn = max(m, sc);
    const float alpha = exp(m - mn), w = exp(sc - mn);
    l = l * alpha + w;
    for (uint k = 0; k < 8u; k++) {
      const uint d = lane + k * 32u;
      if (d < HD) acc[k] = acc[k] * alpha + w * float(Vb[off + d]);
    }
    m = mn;
  }
  threadgroup float sm[4], sl[4], sacc[4 * 256];
  if (lane == 0u) { sm[sg] = m; sl[sg] = l; }
  for (uint k = 0; k < 8u; k++) {
    const uint d = lane + k * 32u;
    if (d < HD) sacc[sg * 256u + d] = acc[k];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mg = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
  const float w0 = sm[0] > -1e30f ? sl[0] * exp(sm[0] - mg) : 0.f;
  const float w1 = sm[1] > -1e30f ? sl[1] * exp(sm[1] - mg) : 0.f;
  const float w2 = sm[2] > -1e30f ? sl[2] * exp(sm[2] - mg) : 0.f;
  const float w3 = sm[3] > -1e30f ? sl[3] * exp(sm[3] - mg) : 0.f;
  const float invl = 1.0f / (w0 + w1 + w2 + w3);
  const float e0 = sm[0] > -1e30f ? exp(sm[0] - mg) : 0.f;
  const float e1 = sm[1] > -1e30f ? exp(sm[1] - mg) : 0.f;
  const float e2 = sm[2] > -1e30f ? exp(sm[2] - mg) : 0.f;
  const float e3 = sm[3] > -1e30f ? exp(sm[3] - mg) : 0.f;
  device float* o = act + 53824u + (ulong)h * HD;
  for (uint d = tid; d < HD; d += 128u) {
    const float v = (sacc[d] * e0 + sacc[256u + d] * e1 + sacc[512u + d] * e2 + sacc[768u + d] * e3) * invl;
    o[d] = v / (1.0f + exp(-gate[d]));
  }
}

// MoE router softmax + sticky + dynk/drop + cache lookup (1 TG, 256 threads)
kernel void gd_moe_route(device const float* act [[buffer(1)]], device GdCtrl* ctrl [[buffer(2)]],
                         constant GdCfg& cfg [[buffer(3)]], constant uint& L [[buffer(4)]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  const uint NE = cfg.NE;
  threadgroup float lg[512], pr[512], sel[512], red[8];
  float mx = -INFINITY;
  for (uint e = tid; e < NE; e += 256u) {
    const float v = act[57920u + e];
    lg[e] = v;
    mx = max(mx, v);
  }
  mx = simd_max(mx);
  if (lane == 0u) red[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float m = lane < 8u ? red[lane] : -INFINITY;
    m = simd_max(m);
    if (lane == 0u) red[0] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float gmax = red[0];
  float zs = 0.f;
  for (uint e = tid; e < NE; e += 256u) {
    const float p = exp(lg[e] - gmax);
    pr[e] = p;
    zs += p;
  }
  zs = simd_sum(zs);
  if (lane == 0u) red[sg] = zs;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float s = lane < 8u ? red[lane] : 0.f;
    s = simd_sum(s);
    if (lane == 0u) red[0] = 1.0f / s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float invz = red[0];
  float ds = 1.0f;
  if (cfg.sticky_depth) {
    const float q = float(L) / float(max(1u, cfg.NL));
    ds = q < 0.25f ? 0.5f : (q < 0.50f ? 1.0f : (q < 0.75f ? 1.5f : 1.0f));
  }
  const float beta_L = cfg.approx_on ? cfg.sticky_beta * ds : 0.f;
  for (uint e = tid; e < NE; e += 256u) {
    pr[e] *= invz;
    const int sl = ctrl->slot_tab[L * 512u + e];
    sel[e] = lg[e] + (sl >= 0 ? beta_L : 0.f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    int pk[16];
    float pw[16];
    float psum = 0.f;
    for (uint j = 0; j < cfg.K; j++) {
      int best_e = -1;
      float best_v = -INFINITY;
      for (uint e = 0; e < NE; e++) {
        if (sel[e] > best_v) { best_v = sel[e]; best_e = int(e); }
      }
      pk[j] = best_e;
      pw[j] = pr[best_e];
      psum += pw[j];
      sel[best_e] = -INFINITY;
    }
    const float norm_inv = 1.0f / max(psum, 1e-20f);
    for (uint j = 0; j < cfg.K; j++) pw[j] *= norm_inv;
    uint k_eff = cfg.K;
    if (cfg.approx_on) {
      if (cfg.k1 > 0u && cfg.k1 < cfg.K) k_eff = cfg.k1;
      if (cfg.dynk_thr > 0.f) {
        const float tau_L = min(0.995f, cfg.dynk_thr / max(0.5f, ds));
        float csum = 0.f;
        uint kd = 0;
        for (uint j = 0; j < k_eff; j++) {
          if (csum >= tau_L && kd > 0u) break;
          csum += pw[j];
          kd++;
        }
        k_eff = max(1u, kd);
      }
    }
    const bool gate_easy = cfg.approx_on && cfg.gate_thr > 0.f && pw[0] >= cfg.gate_thr;
    const uint gate_keep = max(1u, cfg.prog_fine);
    int out_n = 0;
    float miss_mass = 0.f;
    bool must[16];
    int stt[16];
    for (uint j = 0; j < k_eff; j++) {
      stt[j] = ctrl->slot_tab[L * 512u + pk[j]];
      must[j] = false;
      if (cfg.approx_on && stt[j] < 0) {
        if (!(gate_easy && j >= gate_keep)) {
          if (pw[j] > cfg.read_w) must[j] = true;
          else miss_mass += pw[j];
        }
      }
    }
    if (cfg.approx_on) {
      while (miss_mass > cfg.read_mass) {
        int b = -1;
        for (uint j = 0; j < k_eff; j++) {
          if (stt[j] < 0 && !must[j] && !(gate_easy && j >= gate_keep) && (b < 0 || pw[j] > pw[b])) b = int(j);
        }
        if (b < 0) break;
        must[b] = true;
        miss_mass -= pw[b];
      }
    }
    for (uint j = 0; j < k_eff; j++) {
      const int sl = stt[j];
      if (sl < 0) {
        if (!cfg.approx_on || must[j]) {
          // Need SSD read! Stop GPU CB at this layer
          ctrl->miss_flag = 1;
          ctrl->miss_layer = int(L);
          return;
        }
        continue; // approx dropped
      }
      ctrl->picks[L * 16u + out_n] = pk[j];
      ctrl->slots[L * 16u + out_n] = sl;
      ctrl->weights[L * 16u + out_n] = pw[j];
      out_n++;
    }
    ctrl->kept_cnt[L] = out_n;
  }
}

// Fused gate + up SwiGLU (loads mix once for r0, r1, gate, up)
inline void gu_pair(device const uchar* w, MatDesc mg, MatDesc mu, uint r0, uint r1, bool has_r1,
                    device const float* mix, device float* out, uint lane) {
  const uint K = mg.K, NG = K / 64u;
  float g0 = 0.f, u0 = 0.f, g1 = 0.f, u1 = 0.f;
  const ulong sw = mg.fmt == 1u ? (ulong)K : (ulong)(K / 2u);
  device const uchar* wg0 = w + mg.co + (ulong)r0 * sw;
  device const uchar* wu0 = w + mu.co + (ulong)r0 * sw;
  device const half* sg0 = (device const half*)(w + mg.so) + (ulong)r0 * NG;
  device const half* bg0 = (device const half*)(w + mg.bo) + (ulong)r0 * NG;
  device const half* su0 = (device const half*)(w + mu.so) + (ulong)r0 * NG;
  device const half* bu0 = (device const half*)(w + mu.bo) + (ulong)r0 * NG;
  for (uint k0 = 0; k0 < K; k0 += 256u) {
    const uint k = k0 + lane * 8u;
    if (k >= K) continue;
    const uint g = k / 64u;
    const float4 x0 = *(device const float4*)(mix + k);
    const float4 x1 = *(device const float4*)(mix + k + 4u);
    const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    auto one = [&](device const uchar* wp, float sc, float bi, thread float& acc) {
      float4 c0, c1;
      if (mg.fmt == 1u) {
        c0 = float4(*(device const uchar4*)(wp + k));
        c1 = float4(*(device const uchar4*)(wp + k + 4u));
      } else {
        const uint pk = *(device const uint*)(wp + k / 2u);
        if (mg.fmt == 8u) {
          c0 = float4(float((pk & 12u)) + 1.5f, float(((pk >> 4) & 12u)) + 1.5f, float(((pk >> 8) & 12u)) + 1.5f, float(((pk >> 12) & 12u)) + 1.5f);
          c1 = float4(float(((pk >> 16) & 12u)) + 1.5f, float(((pk >> 20) & 12u)) + 1.5f, float(((pk >> 24) & 12u)) + 1.5f, float(((pk >> 28) & 12u)) + 1.5f);
        } else {
          c0 = float4(float(pk & 15u), float((pk >> 4) & 15u), float((pk >> 8) & 15u), float((pk >> 12) & 15u));
          c1 = float4(float((pk >> 16) & 15u), float((pk >> 20) & 15u), float((pk >> 24) & 15u), float((pk >> 28) & 15u));
        }
      }
      acc = fma(sc, dot(c0, x0) + dot(c1, x1), fma(bi, xs, acc));
    };
    one(wg0, float(sg0[g]), float(bg0[g]), g0);
    one(wu0, float(su0[g]), float(bu0[g]), u0);
    if (has_r1) {
      one(wg0 + sw, float(sg0[g + NG]), float(bg0[g + NG]), g1);
      one(wu0 + sw, float(su0[g + NG]), float(bu0[g + NG]), u1);
    }
  }
  const float sg_0 = simd_sum(g0), su_0 = simd_sum(u0);
  if (lane == 0u) out[r0] = (sg_0 / (1.0f + exp(-sg_0))) * su_0;
  if (has_r1) {
    const float sg_1 = simd_sum(g1), su_1 = simd_sum(u1);
    if (lane == 0u) out[r1] = (sg_1 / (1.0f + exp(-sg_1))) * su_1;
  }
}

kernel void gd_moe_gu(device const uchar* res [[buffer(0)]], device const uchar* slab [[buffer(1)]],
                      device float* act [[buffer(2)]], device const GdCtrl* ctrl [[buffer(3)]],
                      constant GdLayer& gl [[buffer(4)]], constant GdCfg& cfg [[buffer(5)]], constant uint& L [[buffer(6)]],
                      uint tgi [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  const uint rt_per_exp = cfg.I / 8u, total_rt = cfg.K * rt_per_exp;
  device const float* mix = act + 25152u;
  if (tgi < total_rt) {
    const uint j = tgi / rt_per_exp, rt = tgi % rt_per_exp;
    if (int(j) >= ctrl->kept_cnt[L]) return;
    const int sl = ctrl->slots[L * 16u + j];
    const uint r0 = rt * 8u + sg * 2u, r1 = r0 + 1u;
    if (r0 >= cfg.I) return;
    const uint fmt = (cfg.approx_on && cfg.prog_fine > 0u && j >= cfg.prog_fine) ? 8u : 0u;
    device const uchar* rec = slab + (ulong)sl * gl.rec_bytes;
    MatDesc mg{gl.gu_c, gl.gu_s, gl.gu_b, cfg.I, cfg.H, fmt, 0u};
    MatDesc mu{gl.up_c, gl.up_s, gl.up_b, cfg.I, cfg.H, fmt, 0u};
    gu_pair(rec, mg, mu, r0, r1, r1 < cfg.I, mix, act + 58496u + j * cfg.I, lane);
  } else {
    const uint rt = tgi - total_rt;
    const uint r0 = rt * 8u + sg * 2u, r1 = r0 + 1u;
    if (r0 >= cfg.SI) return;
    gu_pair(res, gl.sg, gl.su, r0, r1, r1 < cfg.SI, mix, act + 58496u + cfg.K * cfg.I, lane);
  }
}

kernel void gd_moe_dn(device const uchar* res [[buffer(0)]], device const uchar* slab [[buffer(1)]],
                      device float* act [[buffer(2)]], device const GdCtrl* ctrl [[buffer(3)]],
                      constant GdLayer& gl [[buffer(4)]], constant GdCfg& cfg [[buffer(5)]], constant uint& L [[buffer(6)]],
                      uint tgi [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  if (ctrl->miss_flag != 0) return;
  const uint tg_per = cfg.H / 8u, j = tgi / tg_per, rt = tgi % tg_per;
  const uint r0 = rt * 8u + sg * 2u, r1 = r0 + 1u;
  if (r0 >= cfg.H) return;
  const bool has_r1 = r1 < cfg.H;
  if (j < cfg.K) {
    if (int(j) >= ctrl->kept_cnt[L]) return;
    const int sl = ctrl->slots[L * 16u + j];
    const uint fmt = (cfg.approx_on && cfg.prog_fine > 0u && j >= cfg.prog_fine) ? 8u : 0u;
    device const uchar* rec = slab + (ulong)sl * gl.rec_bytes;
    MatDesc md{gl.dn_c, gl.dn_s, gl.dn_b, cfg.H, cfg.I, fmt, 0u};
    const float2 y = mv_row2_dot(rec, md, r0, r1, has_r1, act + 58496u + j * cfg.I, lane);
    if (lane == 0u) {
      act[74880u + j * cfg.H + r0] = y.x;
      if (has_r1) act[74880u + j * cfg.H + r1] = y.y;
    }
  } else {
    const float2 y = mv_row2_dot(res, gl.sd, r0, r1, has_r1, act + 58496u + cfg.K * cfg.I, lane);
    if (lane == 0u) {
      act[74880u + cfg.K * cfg.H + r0] = y.x;
      if (has_r1) act[74880u + cfg.K * cfg.H + r1] = y.y;
    }
  }
}

kernel void gd_moe_comb(device float* act [[buffer(1)]], device const GdCtrl* ctrl [[buffer(2)]],
                        constant GdCfg& cfg [[buffer(3)]], constant uint& L [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (ctrl->miss_flag != 0 || i >= cfg.H) return;
  const int kc = ctrl->kept_cnt[L];
  float acc = 0.f;
  for (int j = 0; j < kc; j++) {
    acc = fma(ctrl->weights[L * 16u + uint(j)], act[74880u + uint(j) * cfg.H + i], acc);
  }
  const float shg = 1.0f / (1.0f + exp(-act[58432u]));
  acc = fma(shg, act[74880u + cfg.K * cfg.H + i], acc);
  for (uint s = 0u; s < cfg.HC; s++) {
    act[(ulong)s * cfg.H + i] = fma(acc, act[25088u + s], act[(ulong)s * cfg.H + i]);
  }
}
)";

struct GdImpl {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLComputePipelineState> p_mv, p_mv2, p_mv3, p_mv4, p_mv_res, p_hc_norm, p_hc_lo, p_hc_mix, p_hc_res, p_gdn_conv, p_gdn_step, p_qsa_kv, p_qsa_attn, p_route, p_gu, p_dn, p_comb;
  id<MTLBuffer> res_buf = nil, slab_buf = nil, act_buf = nil, ctrl_buf = nil, gdn_st_buf = nil, rope_buf = nil;
  std::vector<id<MTLBuffer>> kv_k, kv_v;
  std::vector<GdLayer> layers;
  std::vector<size_t> gdn_conv_off, gdn_S_off;
  GdCfg cfg{};
  const FState* cur_state = nullptr;
  int cur_pos = -1;
  mutable bool dirty_gpu = false;
};

}  // namespace

bool GpuDecode::init(const Flash& f, std::string& err) {
  @autoreleasepool {
    if (impl) return true;
    if (!f.core || f.core->cache.pool(0).slab == nullptr) {
      err = "gpu_decode: requires contiguous RAM expert slab";
      return false;
    }
    const uint8_t* r_ptr = f.R.map ? f.R.map : f.R.base;
    const size_t r_len = f.R.map ? f.R.map_size : f.R.size;
    if (!r_ptr || !r_len) return false;

    auto* g = new GdImpl();
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev || r_len > g->dev.maxBufferLength || f.core->cache.pool(0).slab_bytes > g->dev.maxBufferLength) {
      delete g;
      return false;
    }
    NSError* ns_err = nil;
    id<MTLLibrary> lib = [g->dev newLibraryWithSource:[NSString stringWithUTF8String:GD_SRC] options:[MTLCompileOptions new] error:&ns_err];
    if (!lib) {
      err = ns_err ? ns_err.localizedDescription.UTF8String : "gpu_decode: metal compile failed";
      delete g;
      return false;
    }
    auto mk = [&](const char* nm) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
      if (!fn) return nil;
      return [g->dev newComputePipelineStateWithFunction:fn error:&ns_err];
    };
    g->p_mv = mk("gd_mv");
    g->p_mv2 = mk("gd_mv2");
    g->p_mv3 = mk("gd_mv3");
    g->p_mv4 = mk("gd_mv4");
    g->p_mv_res = mk("gd_mv_res");
    g->p_hc_norm = mk("gd_hc_norm");
    g->p_hc_lo = mk("gd_hc_lo");
    g->p_hc_mix = mk("gd_hc_mix");
    g->p_hc_res = mk("gd_hc_res");
    g->p_gdn_conv = mk("gd_gdn_conv");
    g->p_gdn_step = mk("gd_gdn_step");
    g->p_qsa_kv = mk("gd_qsa_kv");
    g->p_qsa_attn = mk("gd_qsa_attn");
    g->p_route = mk("gd_moe_route");
    g->p_gu = mk("gd_moe_gu");
    g->p_dn = mk("gd_moe_dn");
    g->p_comb = mk("gd_moe_comb");
    g->q = [g->dev newCommandQueue];
    if (!g->p_mv || !g->p_mv2 || !g->p_mv3 || !g->p_mv4 || !g->p_mv_res || !g->p_hc_norm || !g->p_gdn_step || !g->p_qsa_attn || !g->p_route || !g->p_gu || !g->p_dn || !g->p_comb || !g->q) {
      delete g;
      return false;
    }

    const size_t pg = (size_t)getpagesize();
    auto align_len = [&](size_t n) { return (n + pg - 1) / pg * pg; };
    g->res_buf = [g->dev newBufferWithBytesNoCopy:(void*)r_ptr length:align_len(r_len) options:MTLResourceStorageModeShared deallocator:nil];
    g->slab_buf = [g->dev newBufferWithBytesNoCopy:(void*)f.core->cache.pool(0).slab length:align_len(f.core->cache.pool(0).slab_bytes)
                                           options:MTLResourceStorageModeShared deallocator:nil];
    g->act_buf = [g->dev newBufferWithLength:ACT_FLOATS * 4 options:MTLResourceStorageModeShared];
    g->ctrl_buf = [g->dev newBufferWithLength:sizeof(GdCtrl) options:MTLResourceStorageModeShared];
    g->rope_buf = [g->dev newBufferWithLength:std::max<size_t>(1, f.rope_inv.size()) * 4 options:MTLResourceStorageModeShared];
    if (!g->res_buf || !g->slab_buf || !g->act_buf || !g->ctrl_buf || !g->rope_buf) {
      delete g;
      return false;
    }
    std::memcpy(g->rope_buf.contents, f.rope_inv.data(), f.rope_inv.size() * 4);

    const auto& c = f.c;
    g->cfg.H = c.H;
    g->cfg.HC = c.HC;
    g->cfg.LOW = c.LOW;
    g->cfg.N = c.N();
    g->cfg.NL = c.NL;
    g->cfg.NE = c.NE;
    g->cfg.K = c.K;
    g->cfg.I = c.I;
    g->cfg.SI = c.SI;
    g->cfg.NKH = c.NKH;
    g->cfg.NVH = c.NVH;
    g->cfg.DK = c.DK;
    g->cfg.DV = c.DV;
    g->cfg.CK = c.CK;
    g->cfg.NQ = c.NQ;
    g->cfg.NKV = c.NKV;
    g->cfg.HD = c.HD;
    g->cfg.ROT = c.ROT;
    g->cfg.sigmoid_gate = c.sigmoid_gate ? 1u : 0u;
    g->cfg.eps = c.eps;
    g->cfg.fin_n = (uint64_t)((const uint8_t*)f.fin.norm - r_ptr);
    g->cfg.fin_d = make_desc(f.fin.down, r_ptr);
    g->cfg.fin_u = make_desc(f.fin.up, r_ptr);

    const ExpertFormat& EF = f.mi.formats[0];
    size_t gdn_bytes = 0;
    const size_t conv_b = (size_t)(c.CK - 1) * c.conv_dim() * 4;
    const size_t s_b = (size_t)c.NVH * c.DV * c.DK * 4;
    g->layers.resize(c.NL);
    g->gdn_conv_off.assign(c.NL, 0);
    g->gdn_S_off.assign(c.NL, 0);

    for (int L = 0; L < c.NL; L++) {
      const Lw& W = f.lw[L];
      GdLayer& gl = g->layers[L];
      gl.lin = W.lin ? 1 : 0;
      gl.rec_bytes = (uint32_t)EF.rec;
      gl.gu_c = (uint32_t)EF.gu_c;
      gl.gu_s = (uint32_t)EF.gu_s;
      gl.gu_b = (uint32_t)EF.gu_b;
      gl.up_c = (uint32_t)EF.up_c;
      gl.up_s = (uint32_t)EF.up_s;
      gl.up_b = (uint32_t)EF.up_b;
      gl.dn_c = (uint32_t)EF.dn_c;
      gl.dn_s = (uint32_t)EF.dn_s;
      gl.dn_b = (uint32_t)EF.dn_b;
      gl.ahc_n = (uint64_t)((const uint8_t*)W.ahc.norm - r_ptr);
      gl.mhc_n = (uint64_t)((const uint8_t*)W.mhc.norm - r_ptr);
      gl.ahc_d = make_desc(W.ahc.down, r_ptr);
      gl.ahc_i = make_desc(W.ahc.inj, r_ptr);
      gl.ahc_u = make_desc(W.ahc.up, r_ptr);
      gl.mhc_d = make_desc(W.mhc.down, r_ptr);
      gl.mhc_i = make_desc(W.mhc.inj, r_ptr);
      gl.mhc_u = make_desc(W.mhc.up, r_ptr);
      if (W.lin) {
        gl.qkv = make_desc(W.qkv, r_ptr);
        gl.z = make_desc(W.z, r_ptr);
        gl.wb = make_desc(W.wb, r_ptr);
        gl.wa = make_desc(W.wa, r_ptr);
        gl.g_conv = (uint64_t)((const uint8_t*)W.g.conv - r_ptr);
        gl.g_A = (uint64_t)((const uint8_t*)W.g.A_log - r_ptr);
        gl.g_dt = (uint64_t)((const uint8_t*)W.g.dt_bias - r_ptr);
        gl.g_gn = (uint64_t)((const uint8_t*)W.g.gnorm - r_ptr);
        gl.gdn_conv_off = gdn_bytes;
        g->gdn_conv_off[L] = gdn_bytes;
        gdn_bytes += conv_b;
        gl.gdn_S_off = gdn_bytes;
        g->gdn_S_off[L] = gdn_bytes;
        gdn_bytes += s_b;
      } else {
        gl.q = make_desc(W.q, r_ptr);
        gl.k = make_desc(W.k, r_ptr);
        gl.v = make_desc(W.v, r_ptr);
        gl.qn = (uint64_t)((const uint8_t*)W.qn - r_ptr);
        gl.kn = (uint64_t)((const uint8_t*)W.kn - r_ptr);
      }
      gl.o = make_desc(W.o, r_ptr);
      gl.router = make_desc(W.router, r_ptr);
      gl.shgate = make_desc(W.shgate, r_ptr);
      gl.sg = make_desc(W.sg, r_ptr);
      gl.su = make_desc(W.su, r_ptr);
      gl.sd = make_desc(W.sd, r_ptr);
    }
    g->gdn_st_buf = [g->dev newBufferWithLength:std::max<size_t>(4096, gdn_bytes) options:MTLResourceStorageModeShared];
    if (!g->gdn_st_buf) {
      delete g;
      return false;
    }
    g->kv_k.assign(c.NL, nil);
    g->kv_v.assign(c.NL, nil);
    impl = g;
    return true;
  }
}

void GpuDecode::ensure_state(FState* s) {
  auto* g = (GdImpl*)impl;
  if (!g || !s) return;
  if (g->cur_state == s && g->cur_pos == s->pos) return;
  if (g->dirty_gpu && g->cur_state) sync_to_cpu((FState*)g->cur_state);
  const int NL = (int)g->layers.size();
  g->cfg.ctx = (uint32_t)s->ctx;
  uint8_t* dst = (uint8_t*)g->gdn_st_buf.contents;
  for (int L = 0; L < NL; L++) {
    const LState& ls = s->ls[L];
    if (g->layers[L].lin) {
      std::memcpy(dst + g->gdn_conv_off[L], ls.conv.data(), ls.conv.size() * 4);
      std::memcpy(dst + g->gdn_S_off[L], ls.S.data(), ls.S.size() * 4);
    } else if (g->cur_state != s && ls.K && ls.V) {
      g->kv_k[L] = [g->dev newBufferWithBytesNoCopy:ls.K length:ls.kv_bytes options:MTLResourceStorageModeShared deallocator:nil];
      g->kv_v[L] = [g->dev newBufferWithBytesNoCopy:ls.V length:ls.kv_bytes options:MTLResourceStorageModeShared deallocator:nil];
    }
  }
  g->cur_state = s;
  g->cur_pos = s->pos;
  g->dirty_gpu = false;
}

void GpuDecode::mark_pos(int next_pos) {
  auto* g = (GdImpl*)impl;
  if (g) g->cur_pos = next_pos;
}

void GpuDecode::sync_to_cpu(FState* s) const {
  auto* g = (GdImpl*)impl;
  if (!g || !s || !g->dirty_gpu || g->cur_state != s) return;
  const int NL = (int)g->layers.size();
  const uint8_t* src = (const uint8_t*)g->gdn_st_buf.contents;
  for (int L = 0; L < NL; L++) {
    if (g->layers[L].lin) {
      LState& ls = s->ls[L];
      std::memcpy(ls.conv.data(), src + g->gdn_conv_off[L], ls.conv.size() * 4);
      std::memcpy(ls.S.data(), src + g->gdn_S_off[L], ls.S.size() * 4);
    }
  }
  g->dirty_gpu = false;
}

void GpuDecode::invalidate_state() {
  auto* g = (GdImpl*)impl;
  if (!g) return;
  g->cur_state = nullptr;
  g->cur_pos = -1;
  g->dirty_gpu = false;
}

bool GpuDecode::run_range(Flash& f, int L0, int L1, int pos, bool do_fin, RunOut& out) {
  @autoreleasepool {
    auto* g = (GdImpl*)impl;
    if (!g || L0 < 0 || L1 > (int)g->layers.size() || L0 >= L1) return false;
    ensure_state(f.S);
    const auto& ns = f.core->ns;
    g->cfg.approx_on = ns.on ? 1u : 0u;
    g->cfg.sticky_beta = (float)ns.sticky_beta;
    g->cfg.sticky_depth = (uint32_t)ns.sticky_depth;
    g->cfg.k1 = (uint32_t)ns.k1;
    g->cfg.prog_fine = (uint32_t)ns.prog_fine;
    g->cfg.read_w = (float)ns.read_w;
    g->cfg.read_mass = (float)ns.read_mass;
    g->cfg.gate_thr = (float)ns.gate_thr;
    g->cfg.dynk_thr = (float)ns.dynk_thr;

    std::memcpy(g->act_buf.contents, f.hyp.data(), f.hyp.size() * 4);
    auto* ctrl = (GdCtrl*)g->ctrl_buf.contents;
    ctrl->miss_flag = 0;
    ctrl->miss_layer = -1;
    const int NE = (int)g->cfg.NE;
    for (int L = L0; L < L1; L++) {
      ctrl->kept_cnt[L] = 0;
      const int32_t* src_tab = f.core->cache.tab.data() + (size_t)L * NE;
      int32_t* dst_tab = ctrl->slot_tab + L * 512;
      const bool need_full = f.core->cache.two_plane && f.core->cache.tp_layer[L] && !ns.on;
      const int p = f.core->cache.layer_pool[L];
      for (int e = 0; e < NE; e++) {
        const int sl = src_tab[e];
        bool ok = (sl >= 0 && f.core->cache.ready(L, sl));
        if (ok && need_full) ok = (f.core->cache.tp_tier[p][sl] == 2);
        dst_tab[e] = ok ? sl : -1;
      }
    }

    id<MTLCommandBuffer> cb = [g->q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];

    auto enc_mv = [&](const MatDesc& m, uint32_t xoff, uint32_t yoff) {
      [en setComputePipelineState:g->p_mv];
      [en setBuffer:g->res_buf offset:0 atIndex:0];
      [en setBuffer:g->act_buf offset:0 atIndex:1];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:2];
      [en setBytes:&m length:sizeof(MatDesc) atIndex:3];
      uint32_t io[2] = {xoff, yoff};
      [en setBytes:io length:8 atIndex:4];
      [en dispatchThreadgroups:MTLSizeMake((m.R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto enc_mv2 = [&](const MatDesc& m0, const MatDesc& m1, uint32_t xoff, uint32_t y0, uint32_t y1) {
      [en setComputePipelineState:g->p_mv2];
      [en setBuffer:g->res_buf offset:0 atIndex:0];
      [en setBuffer:g->act_buf offset:0 atIndex:1];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:2];
      [en setBytes:&m0 length:sizeof(MatDesc) atIndex:3];
      [en setBytes:&m1 length:sizeof(MatDesc) atIndex:4];
      uint32_t io[4] = {xoff, y0, y1, 0};
      [en setBytes:io length:16 atIndex:5];
      [en dispatchThreadgroups:MTLSizeMake((m0.R + m1.R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto enc_mv3 = [&](const MatDesc& m0, const MatDesc& m1, const MatDesc& m2, uint32_t xoff, uint32_t y0, uint32_t y1, uint32_t y2) {
      [en setComputePipelineState:g->p_mv3];
      [en setBuffer:g->res_buf offset:0 atIndex:0];
      [en setBuffer:g->act_buf offset:0 atIndex:1];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:2];
      [en setBytes:&m0 length:sizeof(MatDesc) atIndex:3];
      [en setBytes:&m1 length:sizeof(MatDesc) atIndex:4];
      [en setBytes:&m2 length:sizeof(MatDesc) atIndex:5];
      uint32_t io[4] = {xoff, y0, y1, y2};
      [en setBytes:io length:16 atIndex:6];
      [en dispatchThreadgroups:MTLSizeMake((m0.R + m1.R + m2.R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto enc_mv4 = [&](const MatDesc& m0, const MatDesc& m1, const MatDesc& m2, const MatDesc& m3, uint32_t xoff, uint32_t y0, uint32_t y1, uint32_t y2, uint32_t y3) {
      [en setComputePipelineState:g->p_mv4];
      [en setBuffer:g->res_buf offset:0 atIndex:0];
      [en setBuffer:g->act_buf offset:0 atIndex:1];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:2];
      [en setBytes:&m0 length:sizeof(MatDesc) atIndex:3];
      [en setBytes:&m1 length:sizeof(MatDesc) atIndex:4];
      [en setBytes:&m2 length:sizeof(MatDesc) atIndex:5];
      [en setBytes:&m3 length:sizeof(MatDesc) atIndex:6];
      uint32_t io[4] = {xoff, y0, y1, y2};
      [en setBytes:io length:16 atIndex:7];
      [en setBytes:&y3 length:4 atIndex:8];
      [en dispatchThreadgroups:MTLSizeMake((m0.R + m1.R + m2.R + m3.R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto enc_mv_res = [&](const MatDesc& m, uint32_t xoff) {
      [en setComputePipelineState:g->p_mv_res];
      [en setBuffer:g->res_buf offset:0 atIndex:0];
      [en setBuffer:g->act_buf offset:0 atIndex:1];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:2];
      [en setBytes:&m length:sizeof(MatDesc) atIndex:3];
      [en setBytes:&xoff length:4 atIndex:4];
      [en setBytes:&g->cfg.HC length:4 atIndex:5];
      [en dispatchThreadgroups:MTLSizeMake((m.R + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto enc_hc = [&](uint64_t noff, const MatDesc& md, const MatDesc& mi, const MatDesc& mu, bool has_inj) {
      [en setComputePipelineState:g->p_hc_norm];
      [en setBuffer:g->res_buf offset:0 atIndex:0];
      [en setBuffer:g->act_buf offset:0 atIndex:1];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:2];
      [en setBytes:&noff length:8 atIndex:3];
      [en setBytes:&g->cfg.H length:4 atIndex:4];
      [en setBytes:&g->cfg.eps length:4 atIndex:5];
      [en dispatchThreadgroups:MTLSizeMake(g->cfg.HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      if (has_inj) enc_mv2(md, mi, ACT_NRM, ACT_LO, ACT_INJ);
      else enc_mv(md, ACT_NRM, ACT_LO);

      [en setComputePipelineState:g->p_hc_lo];
      [en setBuffer:g->act_buf offset:0 atIndex:1];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:2];
      [en setBytes:&g->cfg.LOW length:4 atIndex:3];
      [en setBytes:&g->cfg.HC length:4 atIndex:4];
      [en dispatchThreadgroups:MTLSizeMake((g->cfg.LOW + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      enc_mv(mu, ACT_LO, ACT_UP);

      [en setComputePipelineState:g->p_hc_mix];
      [en setBuffer:g->act_buf offset:0 atIndex:1];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:2];
      [en setBytes:&g->cfg.H length:4 atIndex:3];
      [en setBytes:&g->cfg.HC length:4 atIndex:4];
      uint32_t hi = has_inj ? 1u : 0u;
      [en setBytes:&hi length:4 atIndex:5];
      [en dispatchThreadgroups:MTLSizeMake((g->cfg.H + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    const uint32_t pos_u = (uint32_t)pos;
    for (int L = L0; L < L1; L++) {
      const GdLayer& gl = g->layers[L];
      const uint32_t lu = (uint32_t)L;
      enc_hc(gl.ahc_n, gl.ahc_d, gl.ahc_i, gl.ahc_u, true);

      if (gl.lin) {
        enc_mv4(gl.qkv, gl.z, gl.wb, gl.wa, ACT_MIX, ACT_PROJ, ACT_PROJ + gl.qkv.R, ACT_PROJ + gl.qkv.R + gl.z.R,
                ACT_PROJ + gl.qkv.R + gl.z.R + gl.wb.R);

        const uint32_t C = gl.qkv.R;
        [en setComputePipelineState:g->p_gdn_conv];
        [en setBuffer:g->res_buf offset:0 atIndex:0];
        [en setBuffer:g->act_buf offset:0 atIndex:1];
        [en setBuffer:g->gdn_st_buf offset:0 atIndex:2];
        [en setBuffer:g->ctrl_buf offset:0 atIndex:3];
        [en setBytes:&gl.g_conv length:8 atIndex:4];
        [en setBytes:&gl.gdn_conv_off length:8 atIndex:5];
        [en setBytes:&C length:4 atIndex:6];
        [en dispatchThreadgroups:MTLSizeMake((C + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [en setComputePipelineState:g->p_gdn_step];
        [en setBuffer:g->res_buf offset:0 atIndex:0];
        [en setBuffer:g->act_buf offset:0 atIndex:1];
        [en setBuffer:g->gdn_st_buf offset:0 atIndex:2];
        [en setBuffer:g->ctrl_buf offset:0 atIndex:3];
        [en setBytes:&gl length:sizeof(GdLayer) atIndex:4];
        [en setBytes:&g->cfg length:sizeof(GdCfg) atIndex:5];
        [en dispatchThreadgroups:MTLSizeMake(g->cfg.NVH, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        enc_mv_res(gl.o, ACT_ATT);
      } else {
        enc_mv3(gl.q, gl.k, gl.v, ACT_MIX, ACT_PROJ, ACT_PROJ + gl.q.R, ACT_PROJ + gl.q.R + gl.k.R);

        [en setComputePipelineState:g->p_qsa_kv];
        [en setBuffer:g->res_buf offset:0 atIndex:0];
        [en setBuffer:g->act_buf offset:0 atIndex:1];
        [en setBuffer:g->kv_k[L] offset:0 atIndex:2];
        [en setBuffer:g->kv_v[L] offset:0 atIndex:3];
        [en setBuffer:g->rope_buf offset:0 atIndex:4];
        [en setBuffer:g->ctrl_buf offset:0 atIndex:5];
        [en setBytes:&gl length:sizeof(GdLayer) atIndex:6];
        [en setBytes:&g->cfg length:sizeof(GdCfg) atIndex:7];
        [en setBytes:&pos_u length:4 atIndex:8];
        [en dispatchThreadgroups:MTLSizeMake(g->cfg.NQ + g->cfg.NKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [en setComputePipelineState:g->p_qsa_attn];
        [en setBuffer:g->act_buf offset:0 atIndex:1];
        [en setBuffer:g->kv_k[L] offset:0 atIndex:2];
        [en setBuffer:g->kv_v[L] offset:0 atIndex:3];
        [en setBuffer:g->ctrl_buf offset:0 atIndex:4];
        [en setBytes:&g->cfg length:sizeof(GdCfg) atIndex:5];
        [en setBytes:&pos_u length:4 atIndex:6];
        [en dispatchThreadgroups:MTLSizeMake(g->cfg.NQ, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        enc_mv_res(gl.o, ACT_ATT);
      }

      enc_hc(gl.mhc_n, gl.mhc_d, gl.mhc_i, gl.mhc_u, true);

      enc_mv2(gl.router, gl.shgate, ACT_MIX, ACT_RLOG, ACT_SHG);

      [en setComputePipelineState:g->p_route];
      [en setBuffer:g->act_buf offset:0 atIndex:1];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:2];
      [en setBytes:&g->cfg length:sizeof(GdCfg) atIndex:3];
      [en setBytes:&lu length:4 atIndex:4];
      [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      const uint32_t gu_tgs = g->cfg.K * (g->cfg.I / 8u) + (g->cfg.SI + 7u) / 8u;
      [en setComputePipelineState:g->p_gu];
      [en setBuffer:g->res_buf offset:0 atIndex:0];
      [en setBuffer:g->slab_buf offset:0 atIndex:1];
      [en setBuffer:g->act_buf offset:0 atIndex:2];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:3];
      [en setBytes:&gl length:sizeof(GdLayer) atIndex:4];
      [en setBytes:&g->cfg length:sizeof(GdCfg) atIndex:5];
      [en setBytes:&lu length:4 atIndex:6];
      [en dispatchThreadgroups:MTLSizeMake(gu_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      const uint32_t dn_tgs = (g->cfg.K + 1u) * (g->cfg.H / 8u);
      [en setComputePipelineState:g->p_dn];
      [en setBuffer:g->res_buf offset:0 atIndex:0];
      [en setBuffer:g->slab_buf offset:0 atIndex:1];
      [en setBuffer:g->act_buf offset:0 atIndex:2];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:3];
      [en setBytes:&gl length:sizeof(GdLayer) atIndex:4];
      [en setBytes:&g->cfg length:sizeof(GdCfg) atIndex:5];
      [en setBytes:&lu length:4 atIndex:6];
      [en dispatchThreadgroups:MTLSizeMake(dn_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [en setComputePipelineState:g->p_comb];
      [en setBuffer:g->act_buf offset:0 atIndex:1];
      [en setBuffer:g->ctrl_buf offset:0 atIndex:2];
      [en setBytes:&g->cfg length:sizeof(GdCfg) atIndex:3];
      [en setBytes:&lu length:4 atIndex:4];
      [en dispatchThreadgroups:MTLSizeMake((g->cfg.H + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (do_fin) {
      MatDesc dummy{};
      enc_hc(g->cfg.fin_n, g->cfg.fin_d, dummy, g->cfg.fin_u, false);
    }
    [en endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return false;

    const float* act = (const float*)g->act_buf.contents;
    std::memcpy(f.hyp.data(), act + ACT_HYP, f.hyp.size() * 4);
    g->dirty_gpu = true;
    if (ctrl->miss_flag != 0) {
      out.miss_layer = ctrl->miss_layer;
      out.done_layers = ctrl->miss_layer - L0;
      out.fin_done = false;
      std::memcpy(f.mix.data(), act + ACT_MIX, f.mix.size() * 4);
      std::memcpy(out.inj2, act + ACT_INJ, 64 * 4);
    } else {
      out.miss_layer = -1;
      out.done_layers = L1 - L0;
      out.fin_done = do_fin;
      if (do_fin) std::memcpy(f.x.data(), act + ACT_MIX, f.x.size() * 4);
    }
    return true;
  }
}

void GpuDecode::layer_picks(int L, int32_t* picks_out, int32_t* slots_out, float* weights_out, int& n_out) const {
  const auto* g = (const GdImpl*)impl;
  if (!g) { n_out = 0; return; }
  const auto* ctrl = (const GdCtrl*)g->ctrl_buf.contents;
  n_out = ctrl->kept_cnt[L];
  for (int j = 0; j < n_out; j++) {
    picks_out[j] = ctrl->picks[L * 16 + j];
    slots_out[j] = ctrl->slots[L * 16 + j];
    weights_out[j] = ctrl->weights[L * 16 + j];
  }
}

GpuDecode::~GpuDecode() { delete (GdImpl*)impl; }

}  // namespace dm::qwen4
#else
namespace dm::qwen4 {
struct Flash;
struct FState;
bool GpuDecode::init(const Flash&, std::string&) { return false; }
void GpuDecode::ensure_state(FState*) {}
void GpuDecode::mark_pos(int) {}
void GpuDecode::sync_to_cpu(FState*) const {}
void GpuDecode::invalidate_state() {}
bool GpuDecode::run_range(Flash&, int, int, int, bool, RunOut&) { return false; }
void GpuDecode::layer_picks(int, int32_t*, int32_t*, float*, int&) const {}
GpuDecode::~GpuDecode() = default;
}  // namespace dm::qwen4
#endif
