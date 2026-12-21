// Half-precision products on the GPU for the fast prompt path (see gpu_half.h). Objective-C++ with ARC (-fobjc-arc).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <TargetConditionals.h>

#include "gpu_half.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace dm {

// The kernel: one threadgroup (4 simdgroups) computes a TR x TQ tile (rows x positions) of one job, over the input in
// steps of 32: the weights' codes dequantised (code * scale + bias, fp32, rounded to half) into threadgroup memory, the
// positions' inputs (half, gathered through the job's map) beside them, then 8 x 8 half multiply-accumulates into fp32.
// Modes: 0 fp32 out [n][ld] (stored transposed straight from the matrix units); 1 gate and up of an expert at once, the
// SwiGLU activation half into the rows the out map names; 2 half out into the rows the out map names (an expert's down).
// The combination (kernel hc) sums a position's rows in pick order with fp32 fmas: a fixed order, so a run's bits do not
// depend on the GPU's scheduling.
static const char* HSRC = R"(
#include <metal_stdlib>
using namespace metal;
// ks: the input split in ks parts (mode 0 only), part p's partial sums at y + p * ps floats
struct HJob { ulong co, so, bo, co2, so2, bo2, x, xm, y, ym; uint R, K, N, fmt, tr, tbase, ld, ks, nq, ps, pad0, pad1; };
struct HRun { uint t0, act; float gcap, ucap; };
inline float apply_act(float g, float u, uint act, float gcap, float ucap) {
  if (act == 1u) return (gcap * tanh(g / gcap)) * (1.0f / (1.0f + exp(-g))) * (ucap * tanh(u / ucap));
  if (act == 2u) {
    const float gg = min(g, gcap), uu = clamp(u, -ucap, ucap);
    return (gg / (1.0f + exp(-gg))) * uu;
  }
  return (g / (1.0f + exp(-g))) * u;
}
constant ulong NOMAP = 0xFFFFFFFFFFFFFFFFul;

constant half E2M1X2_H[16] = {0.h, 1.h, 2.h, 3.h, 4.h, 6.h, 8.h, 12.h, 0.h, -1.h, -2.h, -3.h, -4.h, -6.h, -8.h, -12.h};
constant half E2M1X2_M2_H[16] = {2.h, 2.h, 2.h, 2.h, 8.h, 8.h, 8.h, 8.h, -2.h, -2.h, -2.h, -2.h, -8.h, -8.h, -8.h, -8.h};

inline float nv_e4m3_x256_inv(uchar cb) {
  return float(as_type<half>((ushort)(((ushort)(cb & 0x7Fu) << 7u) | ((ushort)(cb & 0x80u) << 8u))));
}

inline float mx_ue8m0(uchar e) {
  return e == 0u ? as_type<float>(0x00400000u) : (e < 255u ? as_type<float>(uint(e) << 23u) : 0.f);
}

// WPT consecutive codes of one row (inside one group of 16/32/64) into registers
template <uint WPT>
struct WReg {
  uint4 c[WPT / 16 > 0 ? WPT / 16 : 1];
  float sn[WPT / 16 > 0 ? WPT / 16 : 1];
  float s, b;
  inline void load(device const uchar* w, ulong co, ulong so, ulong bo, uint fmt, float gmul, uint row, uint K, uint k) {
    if (fmt == 14u || fmt == 12u) {
      const uint NG = K / 16u;
      device const uchar* sc = w + so + (ulong)row * NG + k / 16u;
      const float pm = 128.f * gmul;
      for (uint m = 0; m < WPT / 16; m++) sn[m] = nv_e4m3_x256_inv(sc[m]) * pm;
      device const uint4* p = (device const uint4*)(w + co + (ulong)row * (K / 2u) + k / 2u);
      for (uint i = 0; i < WPT / 32; i++) c[i] = p[i];
    } else if (fmt == 24u || fmt == 22u) {
      const uint NG = K / 32u;
      device const uchar* sc = w + so + (ulong)row * NG + k / 32u;
      for (uint m = 0; m < WPT / 32; m++) sn[m] = mx_ue8m0(sc[m]) * 0.5f;
      device const uint4* p = (device const uint4*)(w + co + (ulong)row * (K / 2u) + k / 2u);
      for (uint i = 0; i < WPT / 32; i++) c[i] = p[i];
    } else {
      const uint NG = K / 64u;
      s = float(((device const half*)(w + so))[(ulong)row * NG + k / 64u]);
      b = float(((device const half*)(w + bo))[(ulong)row * NG + k / 64u]);
      if (fmt == 8u) {
        device const uint4* p = (device const uint4*)(w + co + (ulong)row * K + k);
        for (uint i = 0; i < WPT / 16; i++) c[i] = p[i];
      } else {
        device const uint4* p = (device const uint4*)(w + co + (ulong)row * (K / 2u) + k / 2u);
        for (uint i = 0; i < WPT / 32; i++) c[i] = p[i];
      }
    }
  }
  inline void store(uint fmt, threadgroup half* dst) const {
    if (fmt == 14u || fmt == 24u) {
      for (uint i = 0; i < WPT / 32; i++)
        for (uint q = 0; q < 4; q++) {
          const uint v = c[i][q];
          const float sv = (fmt == 14u) ? sn[2 * i + (q >> 1)] : sn[i];
          for (uint t = 0; t < 8; t++) dst[32 * i + 8 * q + t] = half(float(E2M1X2_H[(v >> (4 * t)) & 15u]) * sv);
        }
    } else if (fmt == 12u || fmt == 22u) {
      for (uint i = 0; i < WPT / 32; i++)
        for (uint q = 0; q < 4; q++) {
          const uint v = c[i][q];
          const float sv = (fmt == 12u) ? sn[2 * i + (q >> 1)] : sn[i];
          for (uint t = 0; t < 8; t++) dst[32 * i + 8 * q + t] = half(float(E2M1X2_M2_H[(v >> (4 * t)) & 15u]) * sv);
        }
    } else if (fmt == 8u) {
      for (uint i = 0; i < WPT / 16; i++)
        for (uint q = 0; q < 4; q++) {
          const uint v = c[i][q];
          for (uint t = 0; t < 4; t++) dst[16 * i + 4 * q + t] = half(fma(float((v >> (8 * t)) & 255u), s, b));
        }
    } else if (fmt == 2u) {
      for (uint i = 0; i < WPT / 32; i++)
        for (uint q = 0; q < 4; q++) {
          const uint v = c[i][q];
          for (uint t = 0; t < 8; t++) dst[32 * i + 8 * q + t] = half(fma(float((v >> (4 * t)) & 12u) + 1.5f, s, b));
        }
    } else {
      for (uint i = 0; i < WPT / 32; i++)
        for (uint q = 0; q < 4; q++) {
          const uint v = c[i][q];
          for (uint t = 0; t < 8; t++) dst[32 * i + 8 * q + t] = half(fma(float((v >> (4 * t)) & 15u), s, b));
        }
    }
  }
};

template <uint TR, uint TQ, uint SR, uint SQ, uint MODE>
inline void hg_impl(device const uchar* w, device uchar* st, device const HJob* jobs, device const uint* tj, HRun hr, uint t, uint tid,
                    uint sg, threadgroup half* Tg, threadgroup uint* src, threadgroup uint* dstr) {
  // MODE 1: the tile's first TR / 2 rows are gate rows, the rest the same rows of up (one accumulator set, as mode 0)
  constexpr uint BK = 64, NT = 128, FR = TR / SR / 8, FQ = TQ / SQ / 8, WPT = TR * BK / NT, XPT = TQ * BK / NT;
  constexpr uint TRo = MODE == 1 ? TR / 2 : TR;  // output rows per tile
  threadgroup half* Wt = Tg;
  threadgroup half* Xt = Tg + TR * BK;
  const HJob j = jobs[tj[t]];
  const uint local = t - j.tbase, rt = local % j.tr, rest = local / j.tr, qt = rest % j.nq, kp = rest / j.nq;
  const uint r0 = rt * TRo, q0 = qt * TQ;
  const uint Kp = j.K / j.ks, ka = kp * Kp, kb = ka + Kp;  // this tile's part of the input
  for (uint u = tid; u < TQ; u += NT) {
    const uint q = min(q0 + u, j.N - 1);
    src[u] = j.xm != NOMAP ? ((device const uint*)(st + j.xm))[q] : q;
    if (MODE != 0) dstr[u] = q0 + u < j.N ? ((device const uint*)(st + j.ym))[q0 + u] : 0xFFFFFFFFu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 acc[FR][FQ];
  for (uint a = 0; a < FR; a++)
    for (uint b = 0; b < FQ; b++) acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const uint sr = (sg % SR) * (TR / SR), sq = (sg / SR) * (TQ / SQ);
  const uint K = j.K;
  const uint we = tid * WPT, wr = we / BK, wk = we % BK;
  const bool fused = (MODE == 1 && j.ps != 0u);
  const bool up = !fused && MODE == 1 && wr >= TRo;
  const uint row = fused ? min(2u * r0 + wr, 2u * j.R - 1u) : min(r0 + (up ? wr - TRo : wr), j.R - 1);
  const ulong co = up ? j.co2 : j.co, so = up ? j.so2 : j.so, bo = up ? j.bo2 : j.bo;
  const float gmul = as_type<float>(up ? j.pad1 : j.pad0);
  const uint xe = tid * XPT, xp = xe / BK, xk = xe % BK;
  device const half* xrow = (device const half*)(st + j.x) + (ulong)src[xp] * K + xk;
  WReg<WPT> g1;
  half4 xr[XPT / 4];
  g1.load(w, co, so, bo, j.fmt, gmul, row, K, ka + wk);
  for (uint i = 0; i < XPT / 4; i++) xr[i] = ((device const half4*)(xrow + ka))[i];
  for (uint k0 = ka; k0 < kb; k0 += BK) {
    g1.store(j.fmt, Wt + wr * BK + wk);
    for (uint i = 0; i < XPT / 4; i++) ((threadgroup half4*)(Xt + xp * BK + xk))[i] = xr[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + BK < kb) {  // the next step's codes and inputs in flight while this one multiplies
      g1.load(w, co, so, bo, j.fmt, gmul, row, K, k0 + BK + wk);
      for (uint i = 0; i < XPT / 4; i++) xr[i] = ((device const half4*)(xrow + k0 + BK))[i];
    }
    for (uint k8 = 0; k8 < BK; k8 += 8) {
      simdgroup_half8x8 A[FR], B[FQ];
      for (uint a = 0; a < FR; a++) simdgroup_load(A[a], Wt + (sr + 8 * a) * BK + k8, BK);
      for (uint b = 0; b < FQ; b++) simdgroup_load(B[b], Xt + (sq + 8 * b) * BK + k8, BK, ulong2(0, 0), true);
      for (uint a = 0; a < FR; a++)
        for (uint b = 0; b < FQ; b++) simdgroup_multiply_accumulate(acc[a][b], A[a], B[b], acc[a][b]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (MODE == 0) {
    device float* Y = (device float*)(st + j.y) + (ulong)kp * j.ps;
    if (q0 + TQ <= j.N && r0 + TRo <= j.R && j.ld >= r0 + TRo) {
      for (uint a = 0; a < FR; a++)
        for (uint b = 0; b < FQ; b++)
          simdgroup_store(acc[a][b], Y + (ulong)(q0 + sq + 8 * b) * j.ld + r0 + sr + 8 * a, j.ld, ulong2(0, 0), true);
    } else {
      threadgroup float* C = (threadgroup float*)Tg;
      for (uint a = 0; a < FR; a++)
        for (uint b = 0; b < FQ; b++) simdgroup_store(acc[a][b], C + (sr + 8 * a) * TQ + sq + 8 * b, TQ);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint e = tid; e < TRo * TQ; e += NT) {
        const uint r = e % TRo, q = e / TRo;
        if (r0 + r < j.R && q0 + q < j.N) Y[(ulong)(q0 + q) * j.ld + r0 + r] = C[r * TQ + q];
      }
    }
    return;
  }
  // modes 1 and 2: the tile through threadgroup memory ([row][position] fp32, over the operand tiles), then into the rows
  // the out map names, consecutive threads on consecutive rows
  threadgroup float* C = (threadgroup float*)Tg;
  for (uint a = 0; a < FR; a++)
    for (uint b = 0; b < FQ; b++) simdgroup_store(acc[a][b], C + (sr + 8 * a) * TQ + sq + 8 * b, TQ);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device half* Y = (device half*)(st + j.y);
  for (uint e = tid; e < TRo * TQ; e += NT) {
    const uint r = e % TRo, q = e / TRo, d = dstr[q];
    if (r0 + r < j.R && d != 0xFFFFFFFFu) {
      float v = fused ? C[(2u * r) * TQ + q] : C[r * TQ + q];
      if (MODE == 1) v = apply_act(v, fused ? C[(2u * r + 1u) * TQ + q] : C[(r + TRo) * TQ + q], hr.act, hr.gcap, hr.ucap);
      Y[(ulong)d * j.ld + r0 + r] = half(v);
    }
  }
}

#define HG(NAME, TR, TQ, SR, SQ, MODE)                                                                                          \
  kernel void NAME(device const uchar* w [[buffer(0)]], device uchar* st [[buffer(1)]], device const HJob* jobs [[buffer(2)]],  \
                   device const uint* tj [[buffer(3)]], constant HRun& hr [[buffer(4)]], uint3 tgi [[threadgroup_position_in_grid]], \
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    /* the operand tiles (half), overlaid by the output tile (fp32) in modes 1 and 2 */                                          \
    threadgroup half Tg[(TR + TQ) * 64 > 2 * TR * TQ ? (TR + TQ) * 64 : 2 * TR * TQ];                                          \
    threadgroup uint src[TQ], dstr[TQ];                                                                                          \
    hg_impl<TR, TQ, SR, SQ, MODE>(w, st, jobs, tj, hr, hr.t0 + tgi.x, tid, sg, Tg, src, dstr);                                  \
  }
HG(hg_a0, 64, 64, 2, 2, 0)
HG(hg_b0, 128, 32, 4, 1, 0)
HG(hg_c0, 128, 16, 4, 1, 0)
HG(hg_d0, 64, 8, 4, 1, 0)
HG(hg_a1, 64, 64, 2, 2, 1)
HG(hg_b1, 64, 32, 2, 2, 1)
HG(hg_c1, 64, 16, 4, 1, 1)
HG(hg_d1, 64, 8, 4, 1, 1)
HG(hg_a2, 64, 64, 2, 2, 2)
HG(hg_b2, 128, 32, 4, 1, 2)
HG(hg_c2, 128, 16, 4, 1, 2)
HG(hg_d2, 64, 8, 4, 1, 2)

// Unified vectorized Matvec kernel (16 elems/lane = 512 elems/iter) specialized via Metal function constants + template WB.
// KFMT: 4=AFF4, 8=AFF8, 2=AFF4_MSB2, 14=NVFP4, 12=NVFP4_MSB2, 24=MXFP4, 22=MXFP4_MSB2, 16=BF16, 32=F32
// KMODE: 0=fp32 out, 1=fused gate+up SwiGLU half out, 2=half out
constant uint KFMT [[function_constant(0)]];
constant uint KMODE [[function_constant(1)]];

inline half4 load_x_h4(device const half* xb, uint s, uint K, uint k) {
  return *(device const half4*)(xb + (ulong)s * K + k);
}

inline void unpack_q4(uint2 pk, thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3) {
  uint p0 = pk.x, p1 = pk.y;
  if (KFMT == 4u) {
    w0 = half4(half(p0 & 15u), half((p0 >> 4) & 15u), half((p0 >> 8) & 15u), half((p0 >> 12) & 15u));
    w1 = half4(half((p0 >> 16) & 15u), half((p0 >> 20) & 15u), half((p0 >> 24) & 15u), half((p0 >> 28) & 15u));
    w2 = half4(half(p1 & 15u), half((p1 >> 4) & 15u), half((p1 >> 8) & 15u), half((p1 >> 12) & 15u));
    w3 = half4(half((p1 >> 16) & 15u), half((p1 >> 20) & 15u), half((p1 >> 24) & 15u), half((p1 >> 28) & 15u));
  } else if (KFMT == 2u) {
    w0 = half4(half(p0 & 12u) + 1.5h, half((p0 >> 4) & 12u) + 1.5h, half((p0 >> 8) & 12u) + 1.5h, half((p0 >> 12) & 12u) + 1.5h);
    w1 = half4(half((p0 >> 16) & 12u) + 1.5h, half((p0 >> 20) & 12u) + 1.5h, half((p0 >> 24) & 12u) + 1.5h, half((p0 >> 28) & 12u) + 1.5h);
    w2 = half4(half(p1 & 12u) + 1.5h, half((p1 >> 4) & 12u) + 1.5h, half((p1 >> 8) & 12u) + 1.5h, half((p1 >> 12) & 12u) + 1.5h);
    w3 = half4(half((p1 >> 16) & 12u) + 1.5h, half((p1 >> 20) & 12u) + 1.5h, half((p1 >> 24) & 12u) + 1.5h, half((p1 >> 28) & 12u) + 1.5h);
  } else if (KFMT == 14u || KFMT == 24u) {
    w0 = half4(E2M1X2_H[p0 & 15u], E2M1X2_H[(p0 >> 4) & 15u], E2M1X2_H[(p0 >> 8) & 15u], E2M1X2_H[(p0 >> 12) & 15u]);
    w1 = half4(E2M1X2_H[(p0 >> 16) & 15u], E2M1X2_H[(p0 >> 20) & 15u], E2M1X2_H[(p0 >> 24) & 15u], E2M1X2_H[(p0 >> 28) & 15u]);
    w2 = half4(E2M1X2_H[p1 & 15u], E2M1X2_H[(p1 >> 4) & 15u], E2M1X2_H[(p1 >> 8) & 15u], E2M1X2_H[(p1 >> 12) & 15u]);
    w3 = half4(E2M1X2_H[(p1 >> 16) & 15u], E2M1X2_H[(p1 >> 20) & 15u], E2M1X2_H[(p1 >> 24) & 15u], E2M1X2_H[(p1 >> 28) & 15u]);
  } else {
    w0 = half4(E2M1X2_M2_H[p0 & 15u], E2M1X2_M2_H[(p0 >> 4) & 15u], E2M1X2_M2_H[(p0 >> 8) & 15u], E2M1X2_M2_H[(p0 >> 12) & 15u]);
    w1 = half4(E2M1X2_M2_H[(p0 >> 16) & 15u], E2M1X2_M2_H[(p0 >> 20) & 15u], E2M1X2_M2_H[(p0 >> 24) & 15u], E2M1X2_M2_H[(p0 >> 28) & 15u]);
    w2 = half4(E2M1X2_M2_H[p1 & 15u], E2M1X2_M2_H[(p1 >> 4) & 15u], E2M1X2_M2_H[(p1 >> 8) & 15u], E2M1X2_M2_H[(p1 >> 12) & 15u]);
    w3 = half4(E2M1X2_M2_H[(p1 >> 16) & 15u], E2M1X2_M2_H[(p1 >> 20) & 15u], E2M1X2_M2_H[(p1 >> 24) & 15u], E2M1X2_M2_H[(p1 >> 28) & 15u]);
  }
}

inline float dot16_h4(half4 w0, half4 w1, half4 w2, half4 w3, half4 x0, half4 x1, half4 x2, half4 x3) {
  half4 s = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
  return float(s.x) + float(s.y) + float(s.z) + float(s.w);
}

template <uint WB>
inline void hmv_impl(device const uchar* w, device uchar* st, device const HJob* jobs, device const uint* tj, HRun hr,
                     uint3 tgi, uint tid, uint sg) {
  const uint lane = tid & 31u;
  const HJob j = jobs[tj[hr.t0 + tgi.x]];
  if (((hr.act & 0x80000000u) && *(device const uint*)st != 0u) || j.N == 0u) return;
  const uint act = hr.act & 0x7FFFFFFFu;
  const uint local = (hr.t0 + tgi.x) - j.tbase, rt = local % j.tr, rest = local / j.tr, qt = rest % j.nq, kp = rest / j.nq;
  constexpr uint R_PER_SG = (WB >= 8u) ? 1u : 2u;
  const uint r0 = rt * (4u * R_PER_SG) + sg * R_PER_SG;
  if (r0 >= j.R) return;
  const bool has_r1 = (R_PER_SG == 2u) && (r0 + 1u < j.R);
  const uint r1 = r0 + 1u;
  const uint K = j.K, Kp = K / j.ks, ka = kp * Kp, kb = ka + Kp;
  const uint q0 = qt * WB, n = min(j.N - q0, WB);
  uint s[WB];
  float a0[WB], a1[WB], u0[WB], u1[WB];
  #pragma unroll
  for (uint q = 0u; q < WB; q++) {
    const uint qi = min(q0 + q, j.N - 1u);
    s[q] = j.xm != NOMAP ? ((device const uint*)(st + j.xm))[qi] : qi;
    a0[q] = 0.f; a1[q] = 0.f; u0[q] = 0.f; u1[q] = 0.f;
  }

  const uint GS = (KFMT == 14u || KFMT == 12u) ? 16u : (KFMT == 24u || KFMT == 22u) ? 32u : 64u;
  const uint NG = K / GS;
  const bool fused = (KMODE == 1u && j.ps != 0u);
  const ulong stride_w = (KFMT == 32u) ? (ulong)K * 4u : (KFMT == 16u || KFMT == 15u) ? (ulong)K * 2u : (KFMT == 8u) ? (ulong)K : (ulong)(K / 2u);
  device const uchar* w0p = w + j.co + (ulong)(fused ? 2u * r0 : r0) * stride_w;
  device const uchar* w1p = w0p + (fused ? 2u : 1u) * stride_w;
  device const uchar* w20p = (KMODE == 1u) ? (fused ? (w0p + stride_w) : (w + j.co2 + (ulong)r0 * stride_w)) : nullptr;
  device const uchar* w21p = (KMODE == 1u) ? (fused ? (w0p + 3u * stride_w) : (w20p + stride_w)) : nullptr;
  device const half* xb = (device const half*)(st + j.x);

  const bool is_aff = (KFMT == 4u || KFMT == 8u || KFMT == 2u);
  const bool is_nv = (KFMT == 14u || KFMT == 12u);
  const bool is_mx = (KFMT == 24u || KFMT == 22u);
  device const half* sp0 = is_aff ? (device const half*)(w + j.so) + (ulong)(fused ? 2u * r0 : r0) * NG : nullptr;
  device const half* bp0 = is_aff ? (device const half*)(w + j.bo) + (ulong)(fused ? 2u * r0 : r0) * NG : nullptr;
  device const half* sp1 = sp0 ? sp0 + (fused ? 2u : 1u) * NG : nullptr;
  device const half* bp1 = bp0 ? bp0 + (fused ? 2u : 1u) * NG : nullptr;
  device const half* sp20 = (KMODE == 1u && is_aff) ? (fused ? (sp0 + NG) : ((device const half*)(w + j.so2) + (ulong)r0 * NG)) : nullptr;
  device const half* bp20 = (KMODE == 1u && is_aff) ? (fused ? (bp0 + NG) : ((device const half*)(w + j.bo2) + (ulong)r0 * NG)) : nullptr;
  device const half* sp21 = sp20 ? sp20 + (fused ? 2u : 1u) * NG : nullptr;
  device const half* bp21 = bp20 ? bp20 + (fused ? 2u : 1u) * NG : nullptr;

  device const uchar* sc0 = (is_nv || is_mx) ? (w + j.so + (ulong)(fused ? 2u * r0 : r0) * NG) : nullptr;
  device const uchar* sc1 = sc0 ? sc0 + (fused ? 2u : 1u) * NG : nullptr;
  device const uchar* sc20 = (KMODE == 1u && (is_nv || is_mx)) ? (fused ? (sc0 + NG) : (w + j.so2 + (ulong)r0 * NG)) : nullptr;
  device const uchar* sc21 = sc20 ? sc20 + (fused ? 2u : 1u) * NG : nullptr;

  for (uint k0 = ka; k0 < kb; k0 += 512u) {
    const uint k = k0 + lane * 16u;
    if (k + 16u <= kb) {
      const uint g = k / GS;
      if (KFMT == 4u || KFMT == 2u || KFMT == 14u || KFMT == 12u || KFMT == 24u || KFMT == 22u) {
        const uint2 pk0 = *(device const uint2*)(w0p + k / 2u);
        const uint2 pk1 = (R_PER_SG == 2u && has_r1) ? *(device const uint2*)(w1p + k / 2u) : uint2(0u);
        const float s0_ = is_aff ? float(sp0[g]) : is_nv ? nv_e4m3_x256_inv(sc0[g]) : mx_ue8m0(sc0[g]);
        const float b0_ = is_aff ? float(bp0[g]) : 0.f;
        const float s1_ = (R_PER_SG == 2u && has_r1) ? (is_aff ? float(sp1[g]) : is_nv ? nv_e4m3_x256_inv(sc1[g]) : mx_ue8m0(sc1[g])) : 0.f;
        const float b1_ = (R_PER_SG == 2u && has_r1 && is_aff) ? float(bp1[g]) : 0.f;
        uint2 uk0(0u), uk1(0u);
        float us0 = 0.f, ub0 = 0.f, us1 = 0.f, ub1 = 0.f;
        if (KMODE == 1u) {
          uk0 = *(device const uint2*)(w20p + k / 2u);
          us0 = is_aff ? float(sp20[g]) : is_nv ? nv_e4m3_x256_inv(sc20[g]) : mx_ue8m0(sc20[g]);
          ub0 = is_aff ? float(bp20[g]) : 0.f;
          if (R_PER_SG == 2u && has_r1) {
            uk1 = *(device const uint2*)(w21p + k / 2u);
            us1 = is_aff ? float(sp21[g]) : is_nv ? nv_e4m3_x256_inv(sc21[g]) : mx_ue8m0(sc21[g]);
            ub1 = is_aff ? float(bp21[g]) : 0.f;
          }
        }
        if (WB == 1u) {
          const half4 x0 = load_x_h4(xb, s[0], K, k);
          const half4 x1 = load_x_h4(xb, s[0], K, k + 4u);
          const half4 x2 = load_x_h4(xb, s[0], K, k + 8u);
          const half4 x3 = load_x_h4(xb, s[0], K, k + 12u);
          const float xs = is_aff ? (float(x0.x + x0.y + x0.z + x0.w) + float(x1.x + x1.y + x1.z + x1.w) +
                                     float(x2.x + x2.y + x2.z + x2.w) + float(x3.x + x3.y + x3.z + x3.w)) : 0.f;
          half4 w0, w1, w2, w3;
          unpack_q4(pk0, w0, w1, w2, w3);
          a0[0] = fma(s0_, dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3), is_aff ? fma(b0_, xs, a0[0]) : a0[0]);
          if (has_r1) {
            unpack_q4(pk1, w0, w1, w2, w3);
            a1[0] = fma(s1_, dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3), is_aff ? fma(b1_, xs, a1[0]) : a1[0]);
          }
          if (KMODE == 1u) {
            unpack_q4(uk0, w0, w1, w2, w3);
            u0[0] = fma(us0, dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3), is_aff ? fma(ub0, xs, u0[0]) : u0[0]);
            if (has_r1) {
              unpack_q4(uk1, w0, w1, w2, w3);
              u1[0] = fma(us1, dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3), is_aff ? fma(ub1, xs, u1[0]) : u1[0]);
            }
          }
        } else {
          half4 g0a, g0b, g0c, g0d, g1a, g1b, g1c, g1d, u0a, u0b, u0c, u0d, u1a, u1b, u1c, u1d;
          unpack_q4(pk0, g0a, g0b, g0c, g0d);
          if (R_PER_SG == 2u && has_r1) unpack_q4(pk1, g1a, g1b, g1c, g1d);
          if (KMODE == 1u) {
            unpack_q4(uk0, u0a, u0b, u0c, u0d);
            if (R_PER_SG == 2u && has_r1) unpack_q4(uk1, u1a, u1b, u1c, u1d);
          }
          #pragma unroll
          for (uint q = 0u; q < WB; q++) {
            if (q >= n) break;
            const half4 x0 = load_x_h4(xb, s[q], K, k), x1 = load_x_h4(xb, s[q], K, k + 4u);
            const half4 x2 = load_x_h4(xb, s[q], K, k + 8u), x3 = load_x_h4(xb, s[q], K, k + 12u);
            const float xs = is_aff ? (float(x0.x + x0.y + x0.z + x0.w) + float(x1.x + x1.y + x1.z + x1.w) +
                                       float(x2.x + x2.y + x2.z + x2.w) + float(x3.x + x3.y + x3.z + x3.w)) : 0.f;
            a0[q] = fma(s0_, dot16_h4(g0a, g0b, g0c, g0d, x0, x1, x2, x3), is_aff ? fma(b0_, xs, a0[q]) : a0[q]);
            if (R_PER_SG == 2u && has_r1)
              a1[q] = fma(s1_, dot16_h4(g1a, g1b, g1c, g1d, x0, x1, x2, x3), is_aff ? fma(b1_, xs, a1[q]) : a1[q]);
            if (KMODE == 1u) {
              u0[q] = fma(us0, dot16_h4(u0a, u0b, u0c, u0d, x0, x1, x2, x3), is_aff ? fma(ub0, xs, u0[q]) : u0[q]);
              if (R_PER_SG == 2u && has_r1)
                u1[q] = fma(us1, dot16_h4(u1a, u1b, u1c, u1d, x0, x1, x2, x3), is_aff ? fma(ub1, xs, u1[q]) : u1[q]);
            }
          }
        }
      } else if (KFMT == 8u) {
        const uchar4 c0a = *(device const uchar4*)(w0p + k), c0b = *(device const uchar4*)(w0p + k + 4u);
        const uchar4 c0c = *(device const uchar4*)(w0p + k + 8u), c0d = *(device const uchar4*)(w0p + k + 12u);
        const float s0_ = float(sp0[g]), b0_ = float(bp0[g]);
        uchar4 c1a(0), c1b(0), c1c(0), c1d(0);
        float s1_ = 0.f, b1_ = 0.f;
        if (R_PER_SG == 2u && has_r1) {
          c1a = *(device const uchar4*)(w1p + k); c1b = *(device const uchar4*)(w1p + k + 4u);
          c1c = *(device const uchar4*)(w1p + k + 8u); c1d = *(device const uchar4*)(w1p + k + 12u);
          s1_ = float(sp1[g]); b1_ = float(bp1[g]);
        }
        uchar4 u0a(0), u0b(0), u0c(0), u0d(0), u1a(0), u1b(0), u1c(0), u1d(0);
        float us0 = 0.f, ub0 = 0.f, us1 = 0.f, ub1 = 0.f;
        if (KMODE == 1u) {
          u0a = *(device const uchar4*)(w20p + k); u0b = *(device const uchar4*)(w20p + k + 4u);
          u0c = *(device const uchar4*)(w20p + k + 8u); u0d = *(device const uchar4*)(w20p + k + 12u);
          us0 = float(sp20[g]); ub0 = float(bp20[g]);
          if (R_PER_SG == 2u && has_r1) {
            u1a = *(device const uchar4*)(w21p + k); u1b = *(device const uchar4*)(w21p + k + 4u);
            u1c = *(device const uchar4*)(w21p + k + 8u); u1d = *(device const uchar4*)(w21p + k + 12u);
            us1 = float(sp21[g]); ub1 = float(bp21[g]);
          }
        }
        #pragma unroll
        for (uint q = 0u; q < WB; q++) {
          if (q >= n) break;
          const half4 x0 = load_x_h4(xb, s[q], K, k), x1 = load_x_h4(xb, s[q], K, k + 4u);
          const half4 x2 = load_x_h4(xb, s[q], K, k + 8u), x3 = load_x_h4(xb, s[q], K, k + 12u);
          const float xs = float(x0.x + x0.y + x0.z + x0.w) + float(x1.x + x1.y + x1.z + x1.w) +
                           float(x2.x + x2.y + x2.z + x2.w) + float(x3.x + x3.y + x3.z + x3.w);
          const float d0 = dot16_h4(half4(c0a), half4(c0b), half4(c0c), half4(c0d), x0, x1, x2, x3);
          a0[q] = fma(s0_, d0, fma(b0_, xs, a0[q]));
          if (R_PER_SG == 2u && has_r1) {
            const float d1 = dot16_h4(half4(c1a), half4(c1b), half4(c1c), half4(c1d), x0, x1, x2, x3);
            a1[q] = fma(s1_, d1, fma(b1_, xs, a1[q]));
          }
          if (KMODE == 1u) {
            const float du0 = dot16_h4(half4(u0a), half4(u0b), half4(u0c), half4(u0d), x0, x1, x2, x3);
            u0[q] = fma(us0, du0, fma(ub0, xs, u0[q]));
            if (R_PER_SG == 2u && has_r1) {
              const float du1 = dot16_h4(half4(u1a), half4(u1b), half4(u1c), half4(u1d), x0, x1, x2, x3);
              u1[q] = fma(us1, du1, fma(ub1, xs, u1[q]));
            }
          }
        }
      } else if (KFMT == 15u) {
        const half4 b0a = *(device const half4*)(w0p + (ulong)k * 2u), b0b = *(device const half4*)(w0p + (ulong)(k + 4u) * 2u);
        const half4 b0c = *(device const half4*)(w0p + (ulong)(k + 8u) * 2u), b0d = *(device const half4*)(w0p + (ulong)(k + 12u) * 2u);
        half4 b1a(0), b1b(0), b1c(0), b1d(0);
        if (R_PER_SG == 2u && has_r1) {
          b1a = *(device const half4*)(w1p + (ulong)k * 2u); b1b = *(device const half4*)(w1p + (ulong)(k + 4u) * 2u);
          b1c = *(device const half4*)(w1p + (ulong)(k + 8u) * 2u); b1d = *(device const half4*)(w1p + (ulong)(k + 12u) * 2u);
        }
        half4 u0a(0), u0b(0), u0c(0), u0d(0), u1a(0), u1b(0), u1c(0), u1d(0);
        if (KMODE == 1u) {
          u0a = *(device const half4*)(w20p + (ulong)k * 2u); u0b = *(device const half4*)(w20p + (ulong)(k + 4u) * 2u);
          u0c = *(device const half4*)(w20p + (ulong)(k + 8u) * 2u); u0d = *(device const half4*)(w20p + (ulong)(k + 12u) * 2u);
          if (R_PER_SG == 2u && has_r1) {
            u1a = *(device const half4*)(w21p + (ulong)k * 2u); u1b = *(device const half4*)(w21p + (ulong)(k + 4u) * 2u);
            u1c = *(device const half4*)(w21p + (ulong)(k + 8u) * 2u); u1d = *(device const half4*)(w21p + (ulong)(k + 12u) * 2u);
          }
        }
        #pragma unroll
        for (uint q = 0u; q < WB; q++) {
          if (q >= n) break;
          const half4 x0 = load_x_h4(xb, s[q], K, k), x1 = load_x_h4(xb, s[q], K, k + 4u);
          const half4 x2 = load_x_h4(xb, s[q], K, k + 8u), x3 = load_x_h4(xb, s[q], K, k + 12u);
          a0[q] += dot16_h4(b0a, b0b, b0c, b0d, x0, x1, x2, x3);
          if (R_PER_SG == 2u && has_r1) a1[q] += dot16_h4(b1a, b1b, b1c, b1d, x0, x1, x2, x3);
          if (KMODE == 1u) {
            u0[q] += dot16_h4(u0a, u0b, u0c, u0d, x0, x1, x2, x3);
            if (R_PER_SG == 2u && has_r1) u1[q] += dot16_h4(u1a, u1b, u1c, u1d, x0, x1, x2, x3);
          }
        }
      } else if (KFMT == 16u) {
        const ushort4 b0a = *(device const ushort4*)(w0p + (ulong)k * 2u), b0b = *(device const ushort4*)(w0p + (ulong)(k + 4u) * 2u);
        const ushort4 b0c = *(device const ushort4*)(w0p + (ulong)(k + 8u) * 2u), b0d = *(device const ushort4*)(w0p + (ulong)(k + 12u) * 2u);
        #pragma unroll
        for (uint q = 0u; q < WB; q++) {
          if (q >= n) break;
          const float4 x0 = float4(load_x_h4(xb, s[q], K, k)), x1 = float4(load_x_h4(xb, s[q], K, k + 4u));
          const float4 x2 = float4(load_x_h4(xb, s[q], K, k + 8u)), x3 = float4(load_x_h4(xb, s[q], K, k + 12u));
          a0[q] += dot(as_type<float4>(uint4(b0a) << 16u), x0) + dot(as_type<float4>(uint4(b0b) << 16u), x1) +
                   dot(as_type<float4>(uint4(b0c) << 16u), x2) + dot(as_type<float4>(uint4(b0d) << 16u), x3);
          if (R_PER_SG == 2u && has_r1) {
            const ushort4 b1a = *(device const ushort4*)(w1p + (ulong)k * 2u), b1b = *(device const ushort4*)(w1p + (ulong)(k + 4u) * 2u);
            const ushort4 b1c = *(device const ushort4*)(w1p + (ulong)(k + 8u) * 2u), b1d = *(device const ushort4*)(w1p + (ulong)(k + 12u) * 2u);
            a1[q] += dot(as_type<float4>(uint4(b1a) << 16u), x0) + dot(as_type<float4>(uint4(b1b) << 16u), x1) +
                     dot(as_type<float4>(uint4(b1c) << 16u), x2) + dot(as_type<float4>(uint4(b1d) << 16u), x3);
          }
        }
      } else {
        #pragma unroll
        for (uint q = 0u; q < WB; q++) {
          if (q >= n) break;
          const float4 x0 = float4(load_x_h4(xb, s[q], K, k)), x1 = float4(load_x_h4(xb, s[q], K, k + 4u));
          const float4 x2 = float4(load_x_h4(xb, s[q], K, k + 8u)), x3 = float4(load_x_h4(xb, s[q], K, k + 12u));
          a0[q] += dot(*(device const float4*)(w0p + (ulong)k * 4u), x0) + dot(*(device const float4*)(w0p + (ulong)(k + 4u) * 4u), x1) +
                   dot(*(device const float4*)(w0p + (ulong)(k + 8u) * 4u), x2) + dot(*(device const float4*)(w0p + (ulong)(k + 12u) * 4u), x3);
          if (R_PER_SG == 2u && has_r1)
            a1[q] += dot(*(device const float4*)(w1p + (ulong)k * 4u), x0) + dot(*(device const float4*)(w1p + (ulong)(k + 4u) * 4u), x1) +
                     dot(*(device const float4*)(w1p + (ulong)(k + 8u) * 4u), x2) + dot(*(device const float4*)(w1p + (ulong)(k + 12u) * 4u), x3);
        }
      }
    } else if (k < kb) {
      // Rare tail when K % 512 != 0 (handles 8-elem chunk at k and optional k+8)
      for (uint sub = 0u; sub < 16u && k + sub < kb; sub += 8u) {
        const uint kk = k + sub, g = kk / GS;
        const float s0_ = is_aff ? float(sp0[g]) : is_nv ? nv_e4m3_x256_inv(sc0[g]) : is_mx ? mx_ue8m0(sc0[g]) : 1.f;
        const float b0_ = is_aff ? float(bp0[g]) : 0.f;
        const float s1_ = (R_PER_SG == 2u && has_r1) ? (is_aff ? float(sp1[g]) : is_nv ? nv_e4m3_x256_inv(sc1[g]) : is_mx ? mx_ue8m0(sc1[g]) : 1.f) : 0.f;
        const float b1_ = (R_PER_SG == 2u && has_r1 && is_aff) ? float(bp1[g]) : 0.f;
        #pragma unroll
        for (uint q = 0u; q < WB; q++) {
          if (q >= n) break;
          const float4 x0 = float4(load_x_h4(xb, s[q], K, kk)), x1 = float4(load_x_h4(xb, s[q], K, kk + 4u));
          if (KFMT == 32u) {
            a0[q] += dot(*(device const float4*)(w0p + (ulong)kk * 4u), x0) + dot(*(device const float4*)(w0p + (ulong)(kk + 4u) * 4u), x1);
            if (R_PER_SG == 2u && has_r1) a1[q] += dot(*(device const float4*)(w1p + (ulong)kk * 4u), x0) + dot(*(device const float4*)(w1p + (ulong)(kk + 4u) * 4u), x1);
          } else if (KFMT == 15u) {
            a0[q] += dot(float4(*(device const half4*)(w0p + (ulong)kk * 2u)), x0) +
                     dot(float4(*(device const half4*)(w0p + (ulong)(kk + 4u) * 2u)), x1);
            if (R_PER_SG == 2u && has_r1)
              a1[q] += dot(float4(*(device const half4*)(w1p + (ulong)kk * 2u)), x0) +
                       dot(float4(*(device const half4*)(w1p + (ulong)(kk + 4u) * 2u)), x1);
            if (KMODE == 1u) {
              u0[q] += dot(float4(*(device const half4*)(w20p + (ulong)kk * 2u)), x0) +
                       dot(float4(*(device const half4*)(w20p + (ulong)(kk + 4u) * 2u)), x1);
              if (R_PER_SG == 2u && has_r1)
                u1[q] += dot(float4(*(device const half4*)(w21p + (ulong)kk * 2u)), x0) +
                         dot(float4(*(device const half4*)(w21p + (ulong)(kk + 4u) * 2u)), x1);
            }
          } else if (KFMT == 16u) {
            a0[q] += dot(as_type<float4>(uint4(*(device const ushort4*)(w0p + (ulong)kk * 2u)) << 16u), x0) +
                     dot(as_type<float4>(uint4(*(device const ushort4*)(w0p + (ulong)(kk + 4u) * 2u)) << 16u), x1);
            if (R_PER_SG == 2u && has_r1)
              a1[q] += dot(as_type<float4>(uint4(*(device const ushort4*)(w1p + (ulong)kk * 2u)) << 16u), x0) +
                       dot(as_type<float4>(uint4(*(device const ushort4*)(w1p + (ulong)(kk + 4u) * 2u)) << 16u), x1);
          } else if (KFMT == 8u) {
            const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            a0[q] = fma(s0_, dot(float4(*(device const uchar4*)(w0p + kk)), x0) + dot(float4(*(device const uchar4*)(w0p + kk + 4u)), x1), fma(b0_, xs, a0[q]));
            if (R_PER_SG == 2u && has_r1)
              a1[q] = fma(s1_, dot(float4(*(device const uchar4*)(w1p + kk)), x0) + dot(float4(*(device const uchar4*)(w1p + kk + 4u)), x1), fma(b1_, xs, a1[q]));
          } else {
            const float xs = is_aff ? ((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)) : 0.f;
            auto d8 = [&](device const uchar* wp) {
              const uint pk = *(device const uint*)(wp + kk / 2u);
              float4 c0, c1;
              if (KFMT == 4u) {
                c0 = float4(float(pk & 15u), float((pk >> 4) & 15u), float((pk >> 8) & 15u), float((pk >> 12) & 15u));
                c1 = float4(float((pk >> 16) & 15u), float((pk >> 20) & 15u), float((pk >> 24) & 15u), float((pk >> 28) & 15u));
              } else if (KFMT == 2u) {
                c0 = float4(float(pk & 12u) + 1.5f, float((pk >> 4) & 12u) + 1.5f, float((pk >> 8) & 12u) + 1.5f, float((pk >> 12) & 12u) + 1.5f);
                c1 = float4(float((pk >> 16) & 12u) + 1.5f, float((pk >> 20) & 12u) + 1.5f, float((pk >> 24) & 12u) + 1.5f, float((pk >> 28) & 12u) + 1.5f);
              } else if (KFMT == 14u || KFMT == 24u) {
                c0 = float4(float(E2M1X2_H[pk & 15u]), float(E2M1X2_H[(pk >> 4) & 15u]), float(E2M1X2_H[(pk >> 8) & 15u]), float(E2M1X2_H[(pk >> 12) & 15u]));
                c1 = float4(float(E2M1X2_H[(pk >> 16) & 15u]), float(E2M1X2_H[(pk >> 20) & 15u]), float(E2M1X2_H[(pk >> 24) & 15u]), float(E2M1X2_H[(pk >> 28) & 15u]));
              } else {
                c0 = float4(float(E2M1X2_M2_H[pk & 15u]), float(E2M1X2_M2_H[(pk >> 4) & 15u]), float(E2M1X2_M2_H[(pk >> 8) & 15u]), float(E2M1X2_M2_H[(pk >> 12) & 15u]));
                c1 = float4(float(E2M1X2_M2_H[(pk >> 16) & 15u]), float(E2M1X2_M2_H[(pk >> 20) & 15u]), float(E2M1X2_M2_H[(pk >> 24) & 15u]), float(E2M1X2_M2_H[(pk >> 28) & 15u]));
              }
              return dot(c0, x0) + dot(c1, x1);
            };
            a0[q] = fma(s0_, d8(w0p), is_aff ? fma(b0_, xs, a0[q]) : a0[q]);
            if (R_PER_SG == 2u && has_r1) a1[q] = fma(s1_, d8(w1p), is_aff ? fma(b1_, xs, a1[q]) : a1[q]);
            if (KMODE == 1u) {
              const float us0 = is_aff ? float(sp20[g]) : is_nv ? nv_e4m3_x256_inv(sc20[g]) : mx_ue8m0(sc20[g]);
              const float ub0 = is_aff ? float(bp20[g]) : 0.f;
              u0[q] = fma(us0, d8(w20p), is_aff ? fma(ub0, xs, u0[q]) : u0[q]);
              if (R_PER_SG == 2u && has_r1) {
                const float us1 = is_aff ? float(sp21[g]) : is_nv ? nv_e4m3_x256_inv(sc21[g]) : mx_ue8m0(sc21[g]);
                const float ub1 = is_aff ? float(bp21[g]) : 0.f;
                u1[q] = fma(us1, d8(w21p), is_aff ? fma(ub1, xs, u1[q]) : u1[q]);
              }
            }
          }
        }
      }
    }
  }

  const float post1 = is_nv ? (128.f * as_type<float>(j.pad0)) : is_mx ? 0.5f : 1.f;
  const float post2 = (KMODE == 1u) ? (fused ? post1 : (is_nv ? (128.f * as_type<float>(j.pad1)) : is_mx ? 0.5f : 1.f)) : 1.f;
#define HMV_EMIT_ROW(R_EXPR, A_ARR, U_ARR)                                                              \
  do {                                                                                                  \
    float ys[WB], zs[WB];                                                                               \
    _Pragma("unroll")                                                                                   \
    for (uint q = 0u; q < WB; q++) {                                                                    \
      ys[q] = simd_sum(A_ARR[q]) * post1;                                                               \
      zs[q] = (KMODE == 1u) ? (simd_sum(U_ARR[q]) * post2) : 0.f;                                       \
    }                                                                                                   \
    if (lane == 0u) {                                                                                   \
      if (KMODE == 0u) {                                                                                \
        device float* Y = (device float*)(st + j.y) + (ulong)kp * j.ps + (ulong)q0 * j.ld;              \
        _Pragma("unroll")                                                                               \
        for (uint q = 0u; q < WB; q++) if (q < n) Y[(ulong)q * j.ld + (R_EXPR)] = ys[q];                \
      } else {                                                                                          \
        device half* Y = (device half*)(st + j.y);                                                      \
        _Pragma("unroll")                                                                               \
        for (uint q = 0u; q < WB; q++) if (q < n) {                                                     \
          const uint dq = ((device const uint*)(st + j.ym))[q0 + q];                                    \
          if (dq != 0xFFFFFFFFu) Y[(ulong)dq * j.ld + (R_EXPR)] = half(KMODE == 1u ? apply_act(ys[q], zs[q], act, hr.gcap, hr.ucap) : ys[q]); \
        }                                                                                               \
      }                                                                                                 \
    }                                                                                                   \
  } while (0)
  HMV_EMIT_ROW(r0, a0, u0);
  if (R_PER_SG == 2u && has_r1) HMV_EMIT_ROW(r1, a1, u1);
#undef HMV_EMIT_ROW
}

#define HMV_K(NAME, WB)                                                                                                      \
  kernel void NAME(device const uchar* w [[buffer(0)]], device uchar* st [[buffer(1)]], device const HJob* jobs [[buffer(2)]], \
                   device const uint* tj [[buffer(3)]], constant HRun& hr [[buffer(4)]], uint3 tgi [[threadgroup_position_in_grid]], \
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                   \
    hmv_impl<WB>(w, st, jobs, tj, hr, tgi, tid, sg);                                                                         \
  }
HMV_K(hmv_w1, 1u)
HMV_K(hmv_w2, 2u)
HMV_K(hmv_w4, 4u)
HMV_K(hmv_w8, 8u)

// Attention over listed keys (QSA's selected positions; a dense prefix is the list 0..p): one threadgroup per (position,
// key head), its G <= 16 query heads at once, the keys in chunks of 32 (half keys and values as the cache holds them,
// scores and the running softmax in fp32: max, rescale, sum), the output divided by the sum at the end. D = 256.
// The Gated DeltaNet's heads over n positions in order (gdn.h head_io's arithmetic in fp32, other summation orders): one
// threadgroup per value head, four threads per state row (32 of its 128 key columns each, in registers); per position
// the l2-normed q and k, beta and the decay, S = g S, S += k (v - S k) beta, y = S q, then the gated RMSNorm over the head.
struct GD { uint n, NKH, NVH, C, ldp, zoff, boff, aoff, ldo, sig; float eps; uint pad; ulong S, cv, pj, out, A, dt, gn; };
kernel void gdn(device uchar* st [[buffer(0)]], constant GD& p [[buffer(1)]], uint h [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  constexpr uint DK = 128, DV = 128;
  threadgroup float qk[2 * DK];
  threadgroup float ys[DV];
  threadgroup float red[2];
  const uint row = tid / 4, part = tid % 4, kh = h / (p.NVH / p.NKH);
  device float* S = (device float*)(st + p.S) + ((ulong)h * DV + row) * DK + part * 32;
  float s[32];
  for (uint j = 0; j < 32; j++) s[j] = S[j];
  device const float* A = (device const float*)(st + p.A);
  device const float* dt = (device const float*)(st + p.dt);
  device const float* gn = (device const float*)(st + p.gn);
  const float Ah = exp(A[h]);
  for (uint t = 0; t < p.n; t++) {
    device const float* cv = (device const float*)(st + p.cv) + (ulong)t * p.C;
    device const float* pj = (device const float*)(st + p.pj) + (ulong)t * p.ldp;
    if (tid < 2 * DK) qk[tid] = tid < DK ? cv[kh * DK + tid] : cv[p.NKH * DK + kh * DK + tid - DK];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {  // the norms of q (simdgroup 0) and k (1)
      float a = 0;
      for (uint i = ln; i < DK; i += 32) a += qk[sg * DK + i] * qk[sg * DK + i];
      a = simd_sum(a);
      if (ln == 0) red[sg] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rq = 1.0f / sqrt(red[0] + 1e-6f) / sqrt((float)DK), rk = 1.0f / sqrt(red[1] + 1e-6f);
    const float beta = 1.0f / (1.0f + exp(-pj[p.boff + h]));
    const float xa = pj[p.aoff + h] + dt[h];
    const float g = exp(-Ah * (xa > 20.0f ? xa : log(1.0f + exp(xa))));
    float pr = 0;
    for (uint j = 0; j < 32; j++) {
      s[j] *= g;
      pr += s[j] * qk[DK + part * 32 + j] * rk;
    }
    pr += simd_shuffle_xor(pr, 1);
    pr += simd_shuffle_xor(pr, 2);
    const float v = cv[2 * p.NKH * DK + h * DV + row];
    const float delta = (v - pr) * beta;
    float o = 0;
    for (uint j = 0; j < 32; j++) {
      s[j] += qk[DK + part * 32 + j] * rk * delta;
      o += s[j] * qk[part * 32 + j] * rq;
    }
    o += simd_shuffle_xor(o, 1);
    o += simd_shuffle_xor(o, 2);
    if (part == 0) ys[row] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float a = 0;
      for (uint i = ln; i < DV; i += 32) a += ys[i] * ys[i];
      a = simd_sum(a);
      if (ln == 0) red[0] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
      const float r = 1.0f / sqrt(red[0] / DV + p.eps), z = pj[p.zoff + h * DV + row];
      const float gate = p.sig ? 1.0f / (1.0f + exp(-z)) : z / (1.0f + exp(-z));
      ((device float*)(st + p.out))[(ulong)t * p.ldo + h * DV + row] = o * r * gn[row] * gate;
    }
  }
  for (uint j = 0; j < 32; j++) S[j] = s[j];
}

struct QA { uint n, nkv, G, ctx; ulong q, sel0, sel, out; float scale; uint pad; };
kernel void qa(device const half* Kc [[buffer(0)]], device const half* Vc [[buffer(1)]], device uchar* st [[buffer(2)]],
               constant QA& p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  constexpr uint D = 256, KC = 32, NT = 128;
  threadgroup half Qs[16 * D];           // the query heads (rows >= G zero)
  threadgroup half KV[KC * D];           // a chunk's keys, then its values; at the end the output rows (fp32, 16 x D)
  threadgroup float Ss[16 * KC];         // scores
  threadgroup half Ps[16 * KC];          // probabilities
  threadgroup float Dg[2 * 64];          // the rows' rescale factors as two 8 x 8 diagonals
  threadgroup float mrow[16], lrow[16];
  threadgroup uint ks[KC];
  const uint i = tg / p.nkv, g = tg % p.nkv;
  device const uint* sel0 = (device const uint*)(st + p.sel0);
  device const uint* sel = (device const uint*)(st + p.sel) + sel0[i];
  const uint nk = sel0[i + 1] - sel0[i];
  device const half* q = (device const half*)(st + p.q) + ((ulong)i * p.nkv * p.G + (ulong)g * p.G) * D;
  for (uint e = tid; e < 16 * D; e += NT) Qs[e] = e / D < p.G ? q[e] : half(0);
  if (tid < 16) mrow[tid] = -INFINITY, lrow[tid] = 0.0f;
  device const half* Kg = Kc + (ulong)g * p.ctx * D;
  device const half* Vg = Vc + (ulong)g * p.ctx * D;
  simdgroup_float8x8 O[2][8];  // rows 0-15 x this simdgroup's 64 columns
  for (uint a = 0; a < 2; a++)
    for (uint b = 0; b < 8; b++) O[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c0 = 0; c0 < nk; c0 += KC) {
    const uint nc = min(KC, nk - c0);
    if (tid < KC) ks[tid] = tid < nc ? sel[c0 + tid] : sel[c0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < KC * D / 8; e += NT) {  // keys, 8 halves per load
      const uint r = e / (D / 8), c = e % (D / 8);
      ((threadgroup half4*)KV)[2 * e] = ((device const half4*)(Kg + (ulong)ks[r] * D))[2 * c];
      ((threadgroup half4*)KV)[2 * e + 1] = ((device const half4*)(Kg + (ulong)ks[r] * D))[2 * c + 1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // scores: simdgroup sg the keys [8 sg, 8 sg + 8) for both row blocks
      simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), S1 = S0;
      for (uint k8 = 0; k8 < D; k8 += 8) {
        simdgroup_half8x8 A0, A1, B;
        simdgroup_load(A0, Qs + k8, D);
        simdgroup_load(A1, Qs + 8 * D + k8, D);
        simdgroup_load(B, KV + (8 * sg) * D + k8, D, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(S0, A0, B, S0);
        simdgroup_multiply_accumulate(S1, A1, B, S1);
      }
      simdgroup_store(S0, Ss + 8 * sg, KC);
      simdgroup_store(S1, Ss + 8 * KC + 8 * sg, KC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16) {  // the running softmax of row tid
      const uint r = tid;
      float mx = mrow[r];
      for (uint j = 0; j < nc; j++) mx = max(mx, Ss[r * KC + j] * p.scale);
      const float corr = exp(mrow[r] - mx);
      float l = lrow[r] * corr;
      for (uint j = 0; j < KC; j++) {
        const float e = j < nc ? exp(Ss[r * KC + j] * p.scale - mx) : 0.0f;
        l += e;
        Ps[r * KC + j] = half(e);
      }
      mrow[r] = mx, lrow[r] = l;
      for (uint c = 0; c < 8; c++) Dg[(r / 8) * 64 + (r % 8) * 8 + c] = c == r % 8 ? corr : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < KC * D / 8; e += NT) {  // values over the keys' tile
      const uint r = e / (D / 8), c = e % (D / 8);
      ((threadgroup half4*)KV)[2 * e] = ((device const half4*)(Vg + (ulong)ks[r] * D))[2 * c];
      ((threadgroup half4*)KV)[2 * e + 1] = ((device const half4*)(Vg + (ulong)ks[r] * D))[2 * c + 1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      simdgroup_float8x8 D0, D1;
      simdgroup_load(D0, Dg, 8);
      simdgroup_load(D1, Dg + 64, 8);
      for (uint b = 0; b < 8; b++) {
        simdgroup_multiply(O[0][b], D0, O[0][b]);
        simdgroup_multiply(O[1][b], D1, O[1][b]);
      }
      for (uint k8 = 0; k8 < KC; k8 += 8) {
        simdgroup_half8x8 P0, P1, Vb;
        simdgroup_load(P0, Ps + k8, KC);
        simdgroup_load(P1, Ps + 8 * KC + k8, KC);
        for (uint b = 0; b < 8; b++) {
          simdgroup_load(Vb, KV + k8 * D + 64 * sg + 8 * b, D);
          simdgroup_multiply_accumulate(O[0][b], P0, Vb, O[0][b]);
          simdgroup_multiply_accumulate(O[1][b], P1, Vb, O[1][b]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* Of = (threadgroup float*)KV;  // 16 x D fp32 = 16 KB = the tile's memory
  for (uint b = 0; b < 8; b++) {
    simdgroup_store(O[0][b], Of + 64 * sg + 8 * b, D);
    simdgroup_store(O[1][b], Of + 8 * D + 64 * sg + 8 * b, D);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* out = (device float*)(st + p.out) + ((ulong)i * p.nkv * p.G + (ulong)g * p.G) * D;
  for (uint e = tid; e < p.G * D; e += NT) out[e] = Of[e] / lrow[e / D];
}

// the combination: y[i][r] = fma chain over the picks in order of w[i K + j] * e[i K + j][r], then shw[i] * e[P K + i][r] (+ rc)
kernel void hc(device uchar* st [[buffer(1)]], constant uint4& d [[buffer(5)]], constant ulong4& o [[buffer(6)]],
               uint2 g [[thread_position_in_grid]]) {
  if ((d.w & 0x80000000u) && *(device const uint*)st != 0u) return;
  const uint H = d.x, K = d.y, P = d.z, sh = d.w & 0xFFu, r = g.x, i = g.y;
  if (r >= H || i >= P) return;
  device const half* e = (device const half*)(st + o.x);
  device const float* w = (device const float*)(st + o.y);
  device const float* shw = (device const float*)(st + o.z);
  device float* y = (device float*)(st + o.w);
  float acc = 0.0f;
  for (uint j = 0; j < K; j++) {
    const float wj = w[(ulong)i * K + j];
    if (wj != 0.0f) acc = fma(wj, float(e[((ulong)i * K + j) * H + r]), acc);
  }
  if (sh >= 1u) acc = fma(shw[i], float(e[((ulong)P * K + i) * H + r]), acc);
  if (sh >= 2u) acc += float(e[((ulong)P * K + P + i) * H + r]);
  y[(ulong)i * H + r] = acc;
}

struct DFNormP { uint W, K; ulong x, nw, out_h, out_f; };
kernel void df_rmsnorm(device uchar* st [[buffer(0)]], constant DFNormP& p [[buffer(1)]],
                       uint w [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  threadgroup float red[4];
  device const float* x = (device const float*)(st + p.x) + (ulong)w * p.K;
  device const float* nw = (device const float*)(st + p.nw);
  device half* oh = (device half*)(st + p.out_h) + (ulong)w * p.K;
  device float* of = p.out_f ? (device float*)(st + p.out_f) + (ulong)w * p.K : nullptr;
  float ss = 0.0f;
  for (uint i = tid; i < p.K; i += 128u) ss += x[i] * x[i];
  ss = simd_sum(ss);
  if (ln == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = red[0] + red[1] + red[2] + red[3];
  float inv = rsqrt(tot / float(p.K) + 1e-6f);
  for (uint i = tid; i < p.K; i += 128u) {
    float v = x[i] * inv * nw[i];
    oh[i] = half(v);
    if (of) of[i] = v;
  }
}

struct DFAddP { uint n, ld; ulong dst, src; };
kernel void df_add(device uchar* st [[buffer(0)]], constant DFAddP& p [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
  const uint r = g.x, w = g.y;
  if (r >= p.n) return;
  device float* d = (device float*)(st + p.dst) + (ulong)w * p.n;
  device const float* s = (device const float*)(st + p.src) + (ulong)w * p.ld;
  d[r] += s[r];
}

struct DFSiluP { uint n, ld; ulong g_off, u_off, out_h; };
kernel void df_silu_mul(device uchar* st [[buffer(0)]], constant DFSiluP& p [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
  const uint r = g.x, w = g.y;
  if (r >= p.n) return;
  const float gv = ((device const float*)(st + p.g_off))[(ulong)w * p.ld + r];
  const float uv = ((device const float*)(st + p.u_off))[(ulong)w * p.ld + r];
  ((device half*)(st + p.out_h))[(ulong)w * p.n + r] = half((gv / (1.0f + exp(-gv))) * uv);
}

struct DFAttnP { uint W, S, H, NH, hd, ld; float inv_hd; uint pad; ulong q, kw, vw, ck, cv, att_h; };
kernel void df_rope_attn(device uchar* st [[buffer(0)]], constant DFAttnP& p [[buffer(1)]],
                         uint2 tgi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  const uint w = tgi.x, h = tgi.y, half_d = p.hd / 2u, KV = p.S + p.W;
  device const float* q = (device const float*)(st + p.q) + (ulong)w * p.ld + h * p.hd;
  device const float* kw_b = (device const float*)(st + p.kw) + h * p.hd;
  device const float* vw_b = (device const float*)(st + p.vw) + h * p.hd;
  device const float* ck_b = (device const float*)(st + p.ck) + h * p.hd;
  device const float* cv_b = (device const float*)(st + p.cv) + h * p.hd;
  threadgroup float qrot[256];
  threadgroup float sc[80];
  threadgroup float red[4];
  for (uint i = tid; i < half_d; i += 128u) {
    float ang = float(p.S + w) * pow(10000.0f, -2.0f * float(i) / float(p.hd));
    float c = cos(ang), s = sin(ang), x1 = q[i], x2 = q[i + half_d];
    qrot[i] = x1 * c - x2 * s;
    qrot[i + half_d] = x2 * c + x1 * s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = -1e30f;
  for (uint j = 0; j < KV; j++) {
    const bool is_c = j < p.S;
    device const float* kj = is_c ? (ck_b + (ulong)j * p.H) : (kw_b + (ulong)(j - p.S) * p.ld);
    const uint pos_j = is_c ? j : (p.S + w - w + j);  // j < S ? j : S + (j - S) == j
    float dot = 0.0f;
    for (uint i = tid; i < half_d; i += 128u) {
      float ang = float(pos_j) * pow(10000.0f, -2.0f * float(i) / float(p.hd));
      float c = cos(ang), s = sin(ang), k1 = kj[i], k2 = kj[i + half_d];
      dot += qrot[i] * (k1 * c - k2 * s) + qrot[i + half_d] * (k2 * c + k1 * s);
    }
    dot = simd_sum(dot);
    if (ln == 0) red[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float s_j = (red[0] + red[1] + red[2] + red[3]) * p.inv_hd;
      sc[j] = s_j;
      mx = max(mx, s_j);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    float sum = 0.0f;
    for (uint j = 0; j < KV; j++) {
      sc[j] = exp(sc[j] - mx);
      sum += sc[j];
    }
    red[0] = 1.0f / max(sum, 1e-20f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = red[0];
  device half* ow = (device half*)(st + p.att_h) + (ulong)w * p.H + h * p.hd;
  for (uint i = tid; i < p.hd; i += 128u) {
    float acc = 0.0f;
    for (uint j = 0; j < KV; j++) {
      device const float* vj = (j < p.S) ? (cv_b + (ulong)j * p.H) : (vw_b + (ulong)(j - p.S) * p.ld);
      acc = fma(sc[j] * inv, vj[i], acc);
    }
    ow[i] = half(acc);
  }
}

struct HCNormP { uint W, HC, H; float eps; ulong hyp, nw_c, nrm_f, nrm_h; };
kernel void hc_norm_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant HCNormP& p [[buffer(2)]],
                      uint tgi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float red[4];
  const uint w = tgi / p.HC, s = tgi % p.HC;
  device const float* x = (device const float*)(st + p.hyp) + ((ulong)w * p.HC + s) * p.H;
  device const float* nw = (device const float*)(cbuf + p.nw_c) + (ulong)s * p.H;
  float ss = 0.0f;
  for (uint i = tid; i < p.H; i += 128u) { float v = x[i]; ss = fma(v, v, ss); }
  ss = simd_sum(ss);
  if (ln == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) red[0] = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(p.H) + p.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = red[0];
  device float* nf = (device float*)(st + p.nrm_f) + ((ulong)w * p.HC + s) * p.H;
  device half* nh = (device half*)(st + p.nrm_h) + ((ulong)w * p.HC + s) * p.H;
  for (uint i = tid; i < p.H; i += 128u) { float v = x[i] * r * nw[i]; nf[i] = v; nh[i] = half(v); }
}

struct HCLoP { uint W, HC, LOW, ld_lo, ld_inj; uint pad; ulong lo_f, lo_h, rinj_f, inj_f; };
kernel void hc_lo_k(device uchar* st [[buffer(0)]], constant HCLoP& p [[buffer(1)]],
                    uint w [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (*(device const uint*)st != 0u) return;
  device const float* lof = (device const float*)(st + p.lo_f) + (ulong)w * p.ld_lo;
  device half* loh = (device half*)(st + p.lo_h) + (ulong)w * p.LOW;
  for (uint i = tid; i < p.LOW; i += 128u) {
    float v = lof[i] / float(p.HC);
    loh[i] = half(v / (1.0f + exp(-v)));
  }
  if (p.inj_f != NOMAP && tid < p.HC) {
    device const float* rf = (device const float*)(st + p.rinj_f) + (ulong)w * p.ld_inj;
    ((device float*)(st + p.inj_f))[(ulong)w * p.HC + tid] = 2.0f / (1.0f + exp(-rf[tid] / float(p.HC)));
  }
}

struct HCMixP { uint W, HC, H, ld_up; ulong nrm_f, up_f, mix_h, mix_f; };
kernel void hc_mix_k(device uchar* st [[buffer(0)]], constant HCMixP& p [[buffer(1)]],
                     uint2 tgi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (*(device const uint*)st != 0u) return;
  const uint i = tgi.x * 128u + tid, w = tgi.y;
  if (i >= p.H) return;
  device const float* nf = (device const float*)(st + p.nrm_f) + (ulong)w * p.HC * p.H + i;
  device const float* uf = (device const float*)(st + p.up_f) + (ulong)w * p.ld_up + i;
  float acc = 0.0f;
  for (uint s = 0; s < p.HC; s++) acc = fma(1.0f / (1.0f + exp(-uf[(ulong)s * p.H])), nf[(ulong)s * p.H], acc);
  const float m = acc / float(p.HC);
  ((device half*)(st + p.mix_h))[(ulong)w * p.H + i] = half(m);
  if (p.mix_f != NOMAP) ((device float*)(st + p.mix_f))[(ulong)w * p.H + i] = m;
}

struct HCAddP { uint W, HC, H, ld_blk; ulong hyp, blk_f, inj_f, bias_f; };
kernel void hc_add_k(device uchar* st [[buffer(0)]], constant HCAddP& p [[buffer(1)]],
                     uint2 tgi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (*(device const uint*)st != 0u) return;
  const uint i = tgi.x * 128u + tid, w = tgi.y;
  if (i >= p.H) return;
  float b = ((device const float*)(st + p.blk_f))[(ulong)w * p.ld_blk + i];
  if (p.bias_f != NOMAP) b += ((device const float*)(st + p.bias_f))[(ulong)w * p.H + i];
  device const float* inj = (device const float*)(st + p.inj_f) + (ulong)w * p.HC;
  device float* hy = (device float*)(st + p.hyp) + (ulong)w * p.HC * p.H + i;
  for (uint s = 0; s < p.HC; s++) hy[(ulong)s * p.H] = fma(b, inj[s], hy[(ulong)s * p.H]);
}

struct GDConvP { uint W, C, CK, ld_qkv; ulong qkv_f, wc_c, cv_f; };
kernel void gdn_conv_dec(device uchar* st [[buffer(0)]], device const float* Sin [[buffer(1)]], device float* Sout [[buffer(2)]],
                         device const uchar* cbuf [[buffer(3)]], constant GDConvP& p [[buffer(4)]],
                         uint tgi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (*(device const uint*)st != 0u) return;
  const uint ch = tgi * 128u + tid;
  if (ch >= p.C) return;
  device const float* wc = (device const float*)(cbuf + p.wc_c) + (ulong)ch * p.CK;
  float stv[4];
  const uint nm1 = p.CK - 1u;
  for (uint k = 0; k < nm1; k++) stv[k] = Sin[(ulong)k * p.C + ch];
  for (uint t = 0; t < p.W; t++) {
    const float x = ((device const float*)(st + p.qkv_f))[(ulong)t * p.ld_qkv + ch];
    float v = 0.0f;
    for (uint k = 0; k < nm1; k++) v = fma(stv[k], wc[k], v);
    v = fma(x, wc[nm1], v);
    ((device float*)(st + p.cv_f))[(ulong)t * p.C + ch] = v / (1.0f + exp(-v));
    for (uint k = 0; k + 1u < nm1; k++) stv[k] = stv[k + 1u];
    stv[nm1 - 1u] = x;
  }
  for (uint k = 0; k < nm1; k++) Sout[(ulong)k * p.C + ch] = stv[k];
}

struct GDDec { uint n, NKH, NVH, C, ldp, zoff, boff, aoff, ldo, sig; float eps; uint pad; ulong cv, pj, out, A, dt, gn; };
kernel void gdn_dec(device uchar* st [[buffer(0)]], device const float* Sin [[buffer(1)]], device float* Sout [[buffer(2)]],
                    device const uchar* cbuf [[buffer(3)]], constant GDDec& p [[buffer(4)]],
                    uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  constexpr uint DK = 128, DV = 128;
  threadgroup float qk[2 * DK];
  threadgroup float ys[DV];
  threadgroup float red[2];
  const uint row = tid / 4, part = tid % 4, kh = h / (p.NVH / p.NKH);
  const ulong row_off4 = ((ulong)h * DV + row) * (DK / 4u);
  device const float4* Si = (device const float4*)Sin + row_off4;
  device float4* So = (device float4*)Sout + row_off4;
  float4 s[8];
  for (uint j = 0; j < 8; j++) s[j] = Si[j * 4u + part];
  threadgroup const float4* q4 = (threadgroup const float4*)qk;
  threadgroup const float4* k4 = (threadgroup const float4*)(qk + DK);
  device const float* A = (device const float*)(cbuf + p.A);
  device const float* dt = (device const float*)(cbuf + p.dt);
  device const float* gn = (device const float*)(cbuf + p.gn);
  const float Ah = exp(A[h]);
  for (uint t = 0; t < p.n; t++) {
    device const float* cv = (device const float*)(st + p.cv) + (ulong)t * p.C;
    device const float* pj = (device const float*)(st + p.pj) + (ulong)t * p.ldp;
    if (tid < 2 * DK) qk[tid] = tid < DK ? cv[kh * DK + tid] : cv[p.NKH * DK + kh * DK + tid - DK];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
      float a = 0;
      for (uint i = ln; i < DK; i += 32) a += qk[sg * DK + i] * qk[sg * DK + i];
      a = simd_sum(a);
      if (ln == 0) red[sg] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rq = 1.0f / sqrt(red[0] + 1e-6f) / sqrt((float)DK), rk = 1.0f / sqrt(red[1] + 1e-6f);
    const float beta = 1.0f / (1.0f + exp(-pj[p.boff + h]));
    const float xa = pj[p.aoff + h] + dt[h];
    const float g = exp(-Ah * (xa > 20.0f ? xa : log(1.0f + exp(xa))));
    float pr = 0;
    for (uint j = 0; j < 8; j++) { s[j] *= g; pr += dot(s[j], k4[j * 4u + part] * rk); }
    pr += simd_shuffle_xor(pr, 1); pr += simd_shuffle_xor(pr, 2);
    const float v = cv[2 * p.NKH * DK + h * DV + row];
    const float delta = (v - pr) * beta;
    float o = 0;
    for (uint j = 0; j < 8; j++) { s[j] += k4[j * 4u + part] * (rk * delta); o += dot(s[j], q4[j * 4u + part] * rq); }
    o += simd_shuffle_xor(o, 1); o += simd_shuffle_xor(o, 2);
    if (part == 0) ys[row] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float a = 0;
      for (uint i = ln; i < DV; i += 32) a += ys[i] * ys[i];
      a = simd_sum(a);
      if (ln == 0) red[0] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
      const float r = 1.0f / sqrt(red[0] / DV + p.eps), z = pj[p.zoff + h * DV + row];
      const float gate = p.sig ? 1.0f / (1.0f + exp(-z)) : z / (1.0f + exp(-z));
      ((device half*)(st + p.out))[(ulong)t * p.ldo + h * DV + row] = half(o * r * gn[row] * gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint j = 0; j < 8; j++) So[j * 4u + part] = s[j];
}

kernel void gdn_dec1(device uchar* st [[buffer(0)]], device const float* Sin [[buffer(1)]], device float* Sout [[buffer(2)]],
                     device const uchar* cbuf [[buffer(3)]], constant GDDec& p [[buffer(4)]],
                     uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  constexpr uint DK = 128, DV = 128;
  threadgroup float qk[2 * DK];
  threadgroup float ys[DV];
  threadgroup float red[2];
  const uint row_base = tid / 4, part = tid % 4, kh = h / (p.NVH / p.NKH);
  device const float* cv = (device const float*)(st + p.cv);
  device const float* pj = (device const float*)(st + p.pj);
  qk[tid] = cv[kh * DK + tid];
  qk[DK + tid] = cv[p.NKH * DK + kh * DK + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2) {
    float a = 0;
    for (uint i = ln; i < DK; i += 32) a += qk[sg * DK + i] * qk[sg * DK + i];
    a = simd_sum(a);
    if (ln == 0) red[sg] = a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rq = 1.0f / sqrt(red[0] + 1e-6f) / sqrt((float)DK), rk = 1.0f / sqrt(red[1] + 1e-6f);
  device const float* A = (device const float*)(cbuf + p.A);
  device const float* dt = (device const float*)(cbuf + p.dt);
  device const float* gn = (device const float*)(cbuf + p.gn);
  const float Ah = exp(A[h]);
  const float beta = 1.0f / (1.0f + exp(-pj[p.boff + h]));
  const float xa = pj[p.aoff + h] + dt[h];
  const float g = exp(-Ah * (xa > 20.0f ? xa : log(1.0f + exp(xa))));
  threadgroup const float4* q4 = (threadgroup const float4*)qk;
  threadgroup const float4* k4 = (threadgroup const float4*)(qk + DK);
  for (uint rb = 0; rb < 4; rb++) {
    const uint row = rb * 32u + row_base;
    const ulong row_off4 = ((ulong)h * DV + row) * (DK / 4u);
    device const float4* Si = (device const float4*)Sin + row_off4;
    device float4* So = (device float4*)Sout + row_off4;
    float4 s[8];
    for (uint j = 0; j < 8; j++) s[j] = Si[j * 4u + part];
    float pr = 0;
    for (uint j = 0; j < 8; j++) { s[j] *= g; pr += dot(s[j], k4[j * 4u + part] * rk); }
    pr += simd_shuffle_xor(pr, 1); pr += simd_shuffle_xor(pr, 2);
    const float v = cv[2 * p.NKH * DK + h * DV + row];
    const float delta = (v - pr) * beta;
    float o = 0;
    for (uint j = 0; j < 8; j++) { s[j] += k4[j * 4u + part] * (rk * delta); o += dot(s[j], q4[j * 4u + part] * rq); }
    o += simd_shuffle_xor(o, 1); o += simd_shuffle_xor(o, 2);
    if (part == 0) ys[row] = o;
    for (uint j = 0; j < 8; j++) So[j * 4u + part] = s[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float a = 0;
    for (uint i = ln; i < DV; i += 32) a += ys[i] * ys[i];
    a = simd_sum(a);
    if (ln == 0) red[0] = a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = 1.0f / sqrt(red[0] / DV + p.eps);
  if (part == 0) {
    for (uint rb = 0; rb < 4; rb++) {
      const uint row = rb * 32u + row_base;
      const float z = pj[p.zoff + h * DV + row];
      const float gate = p.sig ? 1.0f / (1.0f + exp(-z)) : z / (1.0f + exp(-z));
      ((device half*)(st + p.out))[h * DV + row] = half(ys[row] * r * gn[row] * gate);
    }
  }
}

struct RoutePickP {
  uint layer, W, NE, K, H, I, exp_fmt, fused_gu;
  uint k_base, renorm, sh_scalar_gate, approx_on, sticky_on, sticky_unbiasw, bdrop, gate_keep;
  float bL, tau_L, read_w, read_mass, gate_thr, exp_gmul;
  uint max_u, g_j0, d_j0, max_u2, g2_j0, d2_j0, r_tr_g1, r_tr_d1, r_tr_g2, r_tr_d2;
  uint x_h_off, oact_off, oe_off, pad_rp;
  ulong rec_bytes, gu_c, gu_s, gu_b, up_c, up_s, up_b, dn_c, dn_s, dn_b;
  ulong rlog_f, slot_tab, picked_out, ow, osw, mpos, mrow, ind_off;
};

kernel void route_pick_k(device uchar* st [[buffer(0)]], device HJob* jobs [[buffer(1)]],
                         constant RoutePickP& p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  device uint* ind = (device uint*)(st + p.ind_off);
  if (*(device const uint*)st != 0u) {
    if (tid == 0u) {
      for (uint b = 0u; b < 4u; b++) { ind[b * 4u] = 0u; ind[b * 4u + 1u] = 1u; ind[b * 4u + 2u] = 1u; }
    }
    return;
  }
  threadgroup float bz[512];
  threadgroup float raw[512];
  threadgroup float pw_s[512];
  threadgroup float red[4];
  threadgroup int red_e[4];
  threadgroup int kept_pk[128];
  threadgroup float kept_pw[128];
  threadgroup int u_exp[128];
  threadgroup uint u_cnt[128];
  threadgroup uint shared_cnt[512];
  threadgroup uint rd[512];
  threadgroup int exp_to_u[512];
  threadgroup uint keep_m[128];
  threadgroup uint u_base[128];
  threadgroup uint u_cur[128];
  threadgroup uint aborted;

  device const int* slots = (device const int*)(st + p.slot_tab);
  device const float* rlog = (device const float*)(st + p.rlog_f);
  device int* picked = (device int*)(st + p.picked_out);
  device float* ow = (device float*)(st + p.ow);
  device float* osw = (device float*)(st + p.osw);
  device uint* mpos = (device uint*)(st + p.mpos);
  device uint* mrow = (device uint*)(st + p.mrow);

  if (tid == 0u) aborted = 0u;
  for (uint e = tid; e < p.NE; e += 128u) {
    shared_cnt[e] = 0u;
    rd[e] = 0u;
    exp_to_u[e] = -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint w = 0u; w < p.W; w++) {
    device const float* lg = rlog + (ulong)w * (p.NE + 1u);
    for (uint e = tid; e < p.NE; e += 128u) {
      const float v = lg[e];
      raw[e] = v;
      bz[e] = (p.sticky_on && slots[e] >= 0) ? (v + p.bL) : v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint e = tid; e < p.NE; e += 128u) mx = max(mx, p.sticky_unbiasw ? raw[e] : bz[e]);
    mx = simd_max(mx);
    if (ln == 0u) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmx = max(max(red[0], red[1]), max(red[2], red[3]));
    float zs = 0.0f;
    for (uint e = tid; e < p.NE; e += 128u) {
      const float ev = exp((p.sticky_unbiasw ? raw[e] : bz[e]) - gmx);
      pw_s[e] = ev;
      zs += ev;
    }
    zs = simd_sum(zs);
    if (ln == 0u) red[sg] = zs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gz = red[0] + red[1] + red[2] + red[3];

    for (uint j = 0u; j < p.K; j++) {
      float lv = -INFINITY;
      int le = 0x7FFFFFFF;
      for (uint e = tid; e < p.NE; e += 128u) {
        const float bv = bz[e];
        if (bv > lv) { lv = bv; le = (int)e; }
      }
      const float smx = simd_max(lv);
      const uint se = simd_min((lv == smx && le != 0x7FFFFFFF) ? (uint)le : 0xFFFFFFFFu);
      if (ln == 0u) { red[sg] = smx; red_e[sg] = (int)se; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        int best = -1;
        float best_v = -INFINITY;
        for (uint s = 0u; s < 4u; s++) {
          const float bv = red[s];
          const int be = red_e[s];
          if (be >= 0 && (bv > best_v || (bv == best_v && (best < 0 || be < best)))) {
            best_v = bv;
            best = be;
          }
        }
        bz[best] = -INFINITY;
        kept_pk[w * p.K + j] = best;
        kept_pw[w * p.K + j] = pw_s[best] / gz;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      if (p.renorm) {
        float ssum = 0.0f;
        for (uint j = 0u; j < p.K; j++) ssum += kept_pw[w * p.K + j];
        for (uint j = 0u; j < p.K; j++) kept_pw[w * p.K + j] /= ssum;
      }
      osw[w] = p.sh_scalar_gate ? (1.0f / (1.0f + exp(-lg[p.NE]))) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    uint keff[8];
    for (uint w = 0u; w < p.W; w++) {
      keff[w] = p.k_base;
      if (p.approx_on && p.tau_L > 0.0f) {
        float wtot = 0.0f;
        for (uint j = 0u; j < p.K; j++) wtot += kept_pw[w * p.K + j];
        if (wtot <= 0.0f) wtot = 1.0f;
        float csum = 0.0f;
        uint kd = 0u;
        for (uint j = 0u; j < p.k_base; j++) {
          if (csum >= p.tau_L * wtot && kd > 0u) break;
          csum += kept_pw[w * p.K + j];
          kd++;
        }
        keff[w] = max(1u, kd);
      }
    }
    if (p.approx_on && p.bdrop && p.W > 1u) {
      for (uint w = 0u; w < p.W; w++)
        for (uint j = 0u; j < keff[w]; j++) {
          const int e = kept_pk[w * p.K + j];
          if (shared_cnt[e] < 2u) shared_cnt[e]++;
        }
    }

    for (uint q = 0u; q < p.W * p.K; q++) keep_m[q] = p.approx_on ? 0u : 1u;
    if (p.approx_on) {
      for (uint w = 0u; w < p.W; w++) {
        const bool gate_easy = p.gate_thr > 0.0f && kept_pw[w * p.K] >= p.gate_thr;
        bool must[16], miss[16];
        for (uint j = 0u; j < p.K; j++) must[j] = miss[j] = false;
        float mass = 0.0f;
        for (uint j = 0u; j < keff[w]; j++) {
          const int e = kept_pk[w * p.K + j];
          if (slots[e] >= 0) continue;
          miss[j] = true;
          if (gate_easy && j >= p.gate_keep) continue;
          const float f = kept_pw[w * p.K + j];
          if (f > p.read_w || shared_cnt[e] >= 2u) must[j] = true;
          else mass += f;
        }
        while (mass > p.read_mass) {
          int b = -1;
          for (uint j = 0u; j < keff[w]; j++)
            if (miss[j] && !must[j] && (b < 0 || kept_pw[w * p.K + j] > kept_pw[w * p.K + (uint)b])) b = (int)j;
          if (b < 0) break;
          must[(uint)b] = true;
          mass -= kept_pw[w * p.K + (uint)b];
        }
        for (uint j = 0u; j < keff[w]; j++) {
          if (!miss[j] || must[j]) keep_m[w * p.K + j] = 1u;
          if (must[j]) rd[kept_pk[w * p.K + j]] = 1u;
        }
      }
      for (uint w = 0u; w < p.W; w++)
        for (uint j = 0u; j < p.K; j++) {
          const uint r = w * p.K + j;
          if (j < keff[w] && !keep_m[r] && rd[kept_pk[r]]) keep_m[r] = 1u;
        }
    }

    for (uint w = 0u; w < p.W; w++) {
      for (uint j = 0u; j < p.K; j++) {
        const uint r = w * p.K + j;
        const int e = kept_pk[r];
        if (keep_m[r] && slots[e] < 0) { aborted = 1u; break; }
      }
      if (aborted) break;
    }
    if (aborted) {
      *(device uint*)st = p.layer + 1u;
      for (uint b = 0u; b < 4u; b++) { ind[b * 4u] = 0u; ind[b * 4u + 1u] = 1u; ind[b * 4u + 2u] = 1u; }
      return;
    }

    uint n_u = 0u;
    for (uint w = 0u; w < p.W; w++) {
      for (uint j = 0u; j < p.K; j++) {
        const uint r = w * p.K + j;
        device float* pw_out = (device float*)(st + p.picked_out + (ulong)p.W * p.K * 4u);
        if (keep_m[r]) {
          const int e = kept_pk[r];
          picked[r] = e;
          ow[r] = kept_pw[r];
          pw_out[r] = kept_pw[r];
          int u = exp_to_u[e];
          if (u < 0) {
            u = (int)n_u++;
            exp_to_u[e] = u;
            u_exp[u] = e;
            u_cnt[u] = 0u;
          }
          u_cnt[u]++;
        } else {
          picked[r] = -1;
          ow[r] = 0.0f;
          pw_out[r] = 0.0f;
        }
      }
    }

    uint off = 0u;
    for (uint u = 0u; u < n_u; u++) { u_base[u] = off; u_cur[u] = off; off += u_cnt[u]; }
    for (uint w = 0u; w < p.W; w++) {
      for (uint j = 0u; j < p.K; j++) {
        const uint r = w * p.K + j;
        if (!keep_m[r]) continue;
        const uint u = (uint)exp_to_u[kept_pk[r]];
        const uint idx = u_cur[u]++;
        mpos[idx] = w;
        mrow[idx] = r;
      }
    }

    uint n1 = 0u, n2 = 0u;
    for (uint u = 0u; u < n_u; u++) {
      const ulong base = (ulong)slots[u_exp[u]] * p.rec_bytes;
      const uint cnt = u_cnt[u];
      const ulong mo = (ulong)u_base[u] * 4u;
      const bool b1 = (p.W == 1u || cnt == 1u);
      const uint gi = b1 ? (p.g_j0 + n1) : (p.g2_j0 + n2);
      const uint di = b1 ? (p.d_j0 + n1) : (p.d2_j0 + n2);
      if (b1) n1++;
      else n2++;
      jobs[gi].co = base + p.gu_c;
      jobs[gi].so = base + p.gu_s;
      jobs[gi].bo = base + p.gu_b;
      if (!p.fused_gu) {
        jobs[gi].co2 = base + p.up_c;
        jobs[gi].so2 = base + p.up_s;
        jobs[gi].bo2 = base + p.up_b;
      }
      jobs[gi].xm = p.mpos + mo;
      jobs[gi].ym = p.mrow + mo;
      jobs[gi].N = cnt;
      jobs[di].co = base + p.dn_c;
      jobs[di].so = base + p.dn_s;
      jobs[di].bo = base + p.dn_b;
      jobs[di].xm = p.mrow + mo;
      jobs[di].ym = p.mrow + mo;
      jobs[di].N = cnt;
    }
    ind[0u] = n1 * p.r_tr_g1; ind[1u] = 1u; ind[2u] = 1u;
    ind[4u] = n2 * p.r_tr_g2; ind[5u] = 1u; ind[6u] = 1u;
    ind[8u] = n1 * p.r_tr_d1; ind[9u] = 1u; ind[10u] = 1u;
    ind[12u] = n2 * p.r_tr_d2; ind[13u] = 1u; ind[14u] = 1u;
  }
}

)";

namespace {
struct HJob {  // the kernel's HJob (10 x 8 + 12 x 4 = 128 bytes)
  uint64_t co, so, bo, co2, so2, bo2, x, xm, y, ym;
  uint32_t R, K, N, fmt, tr, tbase, ld, ks, nq, ps, pad0, pad1;
};
struct HRun {
  uint32_t t0, act;
  float gcap, ucap;
};
static_assert(sizeof(HJob) == 128, "HJob layout");
constexpr uint64_t NOMAP = ~0ull;
constexpr int TRv[3][8] = {
  {64, 128, 128, 64, 8, 8, 8, 4},
  {32,  32,  32, 32, 8, 8, 8, 4},
  {64, 128, 128, 64, 8, 8, 8, 4},
};
constexpr int TQv[8] = {64, 32, 16, 8, 1, 2, 4, 8};  // output rows/positions per tile [mode][variant]
inline int variant(int n) { return n > 32 ? 0 : n > 16 ? 1 : n > 8 ? 2 : n >= 3 ? 3 : n == 2 ? 5 : 4; }
inline int hmv_variant(int n) { return n >= 5 ? 7 : n >= 3 ? 6 : n == 2 ? 5 : 4; }
inline int dec_variant(int n, int R) {
  if (n <= 4) return hmv_variant(n);
  if (n <= 8 && R < 256) return hmv_variant(n);
  return variant(n);
}
inline int hmv_fmt_idx(uint32_t fmt) {
  switch (fmt) {
    case 4: return 0;
    case 8: return 1;
    case 2: return 2;
    case 14: return 3;
    case 12: return 4;
    case 24: return 5;
    case 22: return 6;
    case 16: return 7;
    case 32: return 8;
    case 15: return 9;
    default: return 0;
  }
}
inline size_t al(size_t n) { return (n + 255) & ~size_t(255); }
using hclk = std::chrono::steady_clock;
inline double ms_from(hclk::time_point a) { return std::chrono::duration<double, std::milli>(hclk::now() - a).count(); }
}  // namespace

struct HImpl {
  id<MTLDevice> dev;
  id<MTLCommandQueue> q;
  id<MTLLibrary> lib = nil;
  id<MTLComputePipelineState> ps[3][4];          // hg [mode][variant 0..3]
  id<MTLComputePipelineState> ps_hmv[10][3][4];  // hmv_k [fmt_idx][mode][wb_idx 0..3] (lazy function-constant)
  id<MTLComputePipelineState> comb, qa, gd, df_norm, df_add, df_silu, df_attn;
  id<MTLComputePipelineState> hc_norm, hc_lo, hc_mix, hc_add, gd_conv, gd_dec, gd_dec1, route_pick;
  size_t page = 16384, max_len = 0;
  struct WB {
    id<MTLBuffer> b;
    const uint8_t* base;
    size_t len;
  };
  std::vector<WB> wb;
  // the set being built
  struct In {
    const float* const* rows;
    int n, K;
    size_t off;
  };
  std::vector<In> ins;
  struct Map {
    const int* p;
    int n;
    size_t off;
  };
  std::vector<Map> maps;
  std::vector<HJob> jobs;
  std::vector<int> job_wb, job_var, job_mode, job_in, job_map, job_n;
  std::vector<uint32_t> tiles;
  struct Grp {
    int wb, mode, var;
    uint32_t fmt, t0, nt;
  };
  std::vector<Grp> grps;
  id<MTLBuffer> st = nil, jb = nil, tt = nil, ind = nil;
  size_t st_cap = 0, jb_cap = 0, tt_cap = 0, ind_cap = 0;
  struct Moe {  // the MoE block in flight (moe_begin .. moe_end): offsets in st, the waves' command buffers
    bool live = false, sh = false, sh_done = false;
    int P = 0, H = 0, K = 0, I = 0, SI = 0, act = 0;
    float gcap = 0.f, ucap = 0.f;
    const Weight *sg = nullptr, *su = nullptr, *sd = nullptr;
    size_t ox = 0, oact = 0, oact_sh = 0, oe = 0, ow = 0, osw = 0, oy = 0, omap = 0, omap_end = 0;
    std::vector<id<MTLCommandBuffer>> cbs;
    std::vector<id<MTLBuffer>> keep;
  } moe;
  struct Dec {  // Persistent Single-CB decode/verify workspace & encoder
    id<MTLBuffer> st = nil, jb = nil, tt = nil, cbuf = nil;
    size_t st_cap = 0, jb_cap = 0, tt_cap = 0, cbuf_cap = 0;
    size_t st_off = 0, cbuf_off = 0;
    uint32_t nj = 0, nt = 0;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> en = nil;
    std::vector<id<MTLBuffer>> keep;
    std::unordered_map<const void*, std::pair<size_t, id<MTLBuffer>>> state_bufs;
    struct PMat { uint32_t jidx, wb, fmt, var, nt; };
    std::vector<PMat> pmats;
    double t0 = 0;
  } dec;
  bool grow(id<MTLBuffer> __strong& b, size_t& cap, size_t need) {
    if (need <= cap && b) return true;
    b = nil;
    size_t n = std::max<size_t>(need + need / 8, 1 << 20);
    b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    cap = b ? n : 0;
    return b != nil;
  }
  int find(const void* p, size_t n) const {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < wb.size(); i++)
      if (b >= wb[i].base && b + n <= wb[i].base + wb[i].len) return (int)i;
    return -1;
  }
  int find_w(const Weight& w, bool allow_dense = false) const {  // one buffer holding the codes, scales and biases (or BF16/F16/F32 if allow_dense)
    if (allow_dense && (w.kind == Weight::BF16 || w.kind == Weight::F16 || w.kind == Weight::F32) && w.cols % 8 == 0) {
      const size_t nb = (size_t)w.rows * w.cols * (w.kind == Weight::F32 ? 4 : 2);
      return find(w.w, nb);
    }
    if (w.kind == Weight::NVFP4 || w.kind == Weight::NVFP4_MSB2) {
      if (w.cols % 64) return -1;
      const size_t cb = (size_t)w.rows * (w.cols / 2), sb = (size_t)w.rows * (w.cols / 16);
      for (size_t i = 0; i < wb.size(); i++) {
        auto in = [&](const void* p, size_t nb) { return (const uint8_t*)p >= wb[i].base && (const uint8_t*)p + nb <= wb[i].base + wb[i].len; };
        if (in(w.c, cb) && in(w.s, sb)) return (int)i;
      }
      return -1;
    }
    if (w.kind == Weight::MXFP4 || w.kind == Weight::MXFP4_MSB2) {
      if (w.cols % 64) return -1;
      const size_t cb = (size_t)w.rows * (w.cols / 2), sb = (size_t)w.rows * (w.cols / 32);
      for (size_t i = 0; i < wb.size(); i++) {
        auto in = [&](const void* p, size_t nb) { return (const uint8_t*)p >= wb[i].base && (const uint8_t*)p + nb <= wb[i].base + wb[i].len; };
        if (in(w.c, cb) && in(w.s, sb)) return (int)i;
      }
      return -1;
    }
    if ((w.kind != Weight::AFF8 && w.kind != Weight::AFF4 && w.kind != Weight::AFF4_MSB2) || w.cols % 64) return -1;
    const size_t cb = (size_t)w.rows * (w.kind == Weight::AFF8 ? w.cols : w.cols / 2), sb = (size_t)w.rows * (w.cols / 64) * 2;
    for (size_t i = 0; i < wb.size(); i++) {
      auto in = [&](const void* p, size_t nb) { return (const uint8_t*)p >= wb[i].base && (const uint8_t*)p + nb <= wb[i].base + wb[i].len; };
      if (in(w.c, cb) && in(w.s, sb) && in(w.b, sb)) return (int)i;
    }
    return -1;
  }
  void clear() {
    ins.clear();
    maps.clear();
    jobs.clear();
    job_wb.clear();
    job_var.clear();
    job_mode.clear();
    job_in.clear();
    job_map.clear();
    job_n.clear();
    tiles.clear();
    grps.clear();
  }
  // a job (weights in buffer wbi) -> its index
  int push(const Weight& g, const Weight* u, int wbi, int R, int n, int mode, int var) {
    const uint8_t* B = wb[wbi].base;
    HJob j{};
    if (g.kind == Weight::BF16 || g.kind == Weight::F32) {
      j.co = (uint64_t)((const uint8_t*)g.w - B);
      j.fmt = g.kind == Weight::F32 ? 32 : 16;
    } else {
      j.co = (uint64_t)(g.c - B);
      j.so = g.s ? (uint64_t)((const uint8_t*)g.s - B) : 0;
      j.bo = g.b ? (uint64_t)((const uint8_t*)g.b - B) : 0;
      if (u) {
        j.co2 = (uint64_t)(u->c - B);
        j.so2 = u->s ? (uint64_t)((const uint8_t*)u->s - B) : 0;
        j.bo2 = u->b ? (uint64_t)((const uint8_t*)u->b - B) : 0;
        std::memcpy(&j.pad1, &u->gmul, 4);
      }
      std::memcpy(&j.pad0, &g.gmul, 4);
      j.fmt = g.kind == Weight::AFF8 ? 8
            : g.kind == Weight::AFF4_MSB2 ? 2
            : g.kind == Weight::NVFP4 ? 14
            : g.kind == Weight::NVFP4_MSB2 ? 12
            : g.kind == Weight::MXFP4 ? 24
            : g.kind == Weight::MXFP4_MSB2 ? 22
            : 4;
    }
    j.R = (uint32_t)R;
    j.K = (uint32_t)g.cols;
    j.N = (uint32_t)n;
    j.tr = (uint32_t)((R + TRv[mode][var] - 1) / TRv[mode][var]);
    j.nq = (uint32_t)((n + TQv[var] - 1) / TQv[var]);
    j.ks = 1;
    j.xm = NOMAP;
    j.ym = NOMAP;
    jobs.push_back(j);
    job_wb.push_back(wbi);
    job_var.push_back(var);
    job_mode.push_back(mode);
    return (int)jobs.size() - 1;
  }
  // the tile table grouped by (buffer, mode, variant)
  void tile() {
    std::vector<int> order(jobs.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      if (job_wb[a] != job_wb[b]) return job_wb[a] < job_wb[b];
      if (job_mode[a] != job_mode[b]) return job_mode[a] < job_mode[b];
      if (job_var[a] != job_var[b]) return job_var[a] < job_var[b];
      if (job_var[a] >= 4 && jobs[a].fmt != jobs[b].fmt) return jobs[a].fmt < jobs[b].fmt;
      return false;
    });
    for (int i : order) {
      HJob& j = jobs[i];
      const uint32_t nt = j.tr * j.nq * j.ks;
      j.tbase = (uint32_t)tiles.size();
      const uint32_t gfmt = job_var[i] >= 4 ? j.fmt : 0u;
      if (grps.empty() || grps.back().wb != job_wb[i] || grps.back().mode != job_mode[i] || grps.back().var != job_var[i] ||
          grps.back().fmt != gfmt)
        grps.push_back({job_wb[i], job_mode[i], job_var[i], gfmt, j.tbase, 0});
      grps.back().nt += nt;
      for (uint32_t t = 0; t < nt; t++) tiles.push_back((uint32_t)i);
    }
  }
  id<MTLComputePipelineState> get_hmv(uint32_t fmt, int mode, int var) {
    const int fi = hmv_fmt_idx(fmt), wi = var - 4;
    if (ps_hmv[fi][mode][wi]) return ps_hmv[fi][mode][wi];
    static NSString* const names[4] = {@"hmv_w1", @"hmv_w2", @"hmv_w4", @"hmv_w8"};
    MTLFunctionConstantValues* fv = [MTLFunctionConstantValues new];
    const uint32_t kfmt = fmt, kmode = (uint32_t)mode;
    [fv setConstantValue:&kfmt type:MTLDataTypeUInt atIndex:0];
    [fv setConstantValue:&kmode type:MTLDataTypeUInt atIndex:1];
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:names[wi] constantValues:fv error:&err];
    if (!fn) {
      fprintf(stderr, "gpu_half: %s fn(%u,%d): %s\n", names[wi].UTF8String, kfmt, mode, err ? err.localizedDescription.UTF8String : "");
      return nil;
    }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p || p.maxTotalThreadsPerThreadgroup < 128) {
      fprintf(stderr, "gpu_half: %s ps(%u,%d): %s\n", names[wi].UTF8String, kfmt, mode, err ? err.localizedDescription.UTF8String : "");
      return nil;
    }
    ps_hmv[fi][mode][wi] = p;
    return p;
  }
  // encode the groups of modes [m0, m1] (a barrier between modes)
  void encode(id<MTLComputeCommandEncoder> en, int m0, int m1) {
    int last = -1;
    for (const Grp& G : grps) {
      if (G.mode < m0 || G.mode > m1) continue;
      if (last >= 0 && last != G.mode) [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
      last = G.mode;
      id<MTLComputePipelineState> pso = G.var >= 4 ? get_hmv(G.fmt, G.mode, G.var) : ps[G.mode][G.var];
      if (!pso) continue;
      [en setComputePipelineState:pso];
      [en setBuffer:wb[G.wb].b offset:0 atIndex:0];
      for (uint32_t a = 0; a < G.nt; a += 65535) {
        const HRun hr{G.t0 + a, (uint32_t)(G.mode == 1 ? moe.act : 0), moe.gcap, moe.ucap};
        const uint32_t nt = std::min<uint32_t>(65535, G.nt - a);
        [en setBytes:&hr length:sizeof(hr) atIndex:4];
        [en dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    }
  }
  bool commit_wait(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
  }
};

bool GpuHalf::device_is_high_bw() {
#if TARGET_OS_IPHONE
  return true;  // iOS lacks M4 SME; Metal GPU + Metal DSpark wins (+11% verified on iPhone 15 Plus)
#else
  static const bool high_bw = []() {
    @autoreleasepool {
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev || !dev.name) return false;
      NSString* nm = dev.name;
      return [nm containsString:@"Pro"] || [nm containsString:@"Max"] || [nm containsString:@"Ultra"];
    }
  }();
  return high_bw;
#endif
}

bool GpuHalf::init() {
  @autoreleasepool {
    if (impl) return true;
    HImpl* g = new HImpl();
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) {
      delete g;
      return false;
    }
    NSError* err = nil;
    MTLCompileOptions* co = [MTLCompileOptions new];
    id<MTLLibrary> lib = [g->dev newLibraryWithSource:[NSString stringWithUTF8String:HSRC] options:co error:&err];
    if (!lib) {
      fprintf(stderr, "gpu_half: %s\n", err ? err.localizedDescription.UTF8String : "kernel compile failed");
      delete g;
      return false;
    }
    g->lib = lib;
    const char* nm[3][4] = {
      {"hg_a0", "hg_b0", "hg_c0", "hg_d0"},
      {"hg_a1", "hg_b1", "hg_c1", "hg_d1"},
      {"hg_a2", "hg_b2", "hg_c2", "hg_d2"},
    };
    for (int m = 0; m < 3; m++)
      for (int v = 0; v < 4; v++) {
        g->ps[m][v] = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:nm[m][v]]] error:&err];
        if (!g->ps[m][v] || g->ps[m][v].maxTotalThreadsPerThreadgroup < 128) {
          fprintf(stderr, "gpu_half: kernel %s unavailable\n", nm[m][v]);
          delete g;
          return false;
        }
      }
    g->comb = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc"] error:&err];
    g->qa = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qa"] error:&err];
    g->gd = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn"] error:&err];
    g->df_norm = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"df_rmsnorm"] error:&err];
    g->df_add = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"df_add"] error:&err];
    g->df_silu = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"df_silu_mul"] error:&err];
    g->df_attn = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"df_rope_attn"] error:&err];
    g->hc_norm = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_norm_k"] error:&err];
    g->hc_lo = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_lo_k"] error:&err];
    g->hc_mix = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_mix_k"] error:&err];
    g->hc_add = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_add_k"] error:&err];
    g->gd_conv = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_conv_dec"] error:&err];
    g->gd_dec = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_dec"] error:&err];
    g->gd_dec1 = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_dec1"] error:&err];
    g->route_pick = [g->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"route_pick_k"] error:&err];
    if (g->gd && g->gd.maxTotalThreadsPerThreadgroup < 512) g->gd = nil;
    if (g->gd_dec && g->gd_dec.maxTotalThreadsPerThreadgroup < 512) g->gd_dec = nil;
    if (g->gd_dec1 && g->gd_dec1.maxTotalThreadsPerThreadgroup < 128) g->gd_dec1 = nil;
    if (g->route_pick && g->route_pick.maxTotalThreadsPerThreadgroup < 128) g->route_pick = nil;
    if (!g->qa) fprintf(stderr, "gpu_half: no attention kernel (%s)\n", err ? err.localizedDescription.UTF8String : "");
    g->q = [g->dev newCommandQueue];
    if (!g->comb || !g->q) {
      fprintf(stderr, "gpu_half: %s\n", err ? err.localizedDescription.UTF8String : "no combination kernel or queue");
      delete g;
      return false;
    }
    g->page = (size_t)getpagesize();
    g->max_len = (size_t)g->dev.maxBufferLength;
    impl = g;
    return true;
  }
}

GpuHalf::~GpuHalf() { delete (HImpl*)impl; }

bool GpuHalf::wrap(const void* base, size_t bytes) {
  @autoreleasepool {
    if (!impl || !base || !bytes) return false;
    HImpl& g = *(HImpl*)impl;
    if ((uintptr_t)base % g.page) return false;
    for (auto& w : g.wb)
      if (w.base == base) return true;  // already
    const size_t len = (bytes + g.page - 1) / g.page * g.page;
    const size_t W = std::min(len, g.max_len / g.page * g.page);
    if (W < (size_t)64 << 20 && W < len) return false;
    const size_t stride = W == len ? len : W / 2;
    bool any = false;
    for (size_t o = 0; o < len; o += stride) {
      const size_t l = std::min(W, len - o);
      id<MTLBuffer> b = [g.dev newBufferWithBytesNoCopy:(void*)((const uint8_t*)base + o) length:l options:MTLResourceStorageModeShared
                                            deallocator:nil];
      if (!b) return any;
      g.wb.push_back({b, (const uint8_t*)base + o, l});
      any = true;
      if (o + l >= len) break;
    }
    return any;
  }
}

bool GpuHalf::holds(const Weight& w) const { return impl && ((const HImpl*)impl)->find_w(w) >= 0; }

size_t GpuHalf::wrapped_bytes() const {
  if (!impl) return 0;
  size_t s = 0;
  for (auto& w : ((const HImpl*)impl)->wb) s += w.len;
  return s;
}

void GpuHalf::touch() {
  if (!impl) return;
  HImpl& g = *(HImpl*)impl;
  id<MTLBuffer> o = [g.dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [g.q commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  for (auto& w : g.wb) [bl copyFromBuffer:w.b sourceOffset:0 toBuffer:o destinationOffset:0 size:16];
  [bl endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
}

void GpuHalf::begin() { ((HImpl*)impl)->clear(); }

int GpuHalf::input(const float* const* rows, int n, int K) {
  HImpl& g = *(HImpl*)impl;
  for (size_t i = 0; i < g.ins.size(); i++)
    if (g.ins[i].rows == rows && g.ins[i].n == n && g.ins[i].K == K) return (int)i;
  g.ins.push_back({rows, n, K, 0});
  return (int)g.ins.size() - 1;
}

int GpuHalf::add(const Weight& w, int R, int in, int n, const int* map) {
  HImpl& g = *(HImpl*)impl;
  if (in < 0 || in >= (int)g.ins.size() || n <= 0 || R <= 0 || R > w.rows || g.ins[in].K != w.cols) return -1;
  const int wbi = g.find_w(w);
  if (wbi < 0) return -1;
  const bool hmv_only = (w.kind == Weight::BF16 || w.kind == Weight::F32 || (w.cols % 64 != 0));
  const int v = hmv_only ? hmv_variant(n) : variant(n);
  const int t = g.push(w, nullptr, wbi, R, n, 0, v);
  int mi = -1;
  if (map) {
    for (size_t i = 0; i < g.maps.size() && mi < 0; i++)
      if (g.maps[i].p == map && g.maps[i].n == n) mi = (int)i;
    if (mi < 0) {
      g.maps.push_back({map, n, 0});
      mi = (int)g.maps.size() - 1;
    }
  }
  g.job_in.push_back(in);
  g.job_map.push_back(mi);
  g.job_n.push_back(n);
  flops += 2.0 * R * w.cols * n;
  return t;
}

bool GpuHalf::run(Pool& pool) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    if (g.jobs.empty()) return true;
    const auto t0 = hclk::now();
    size_t off = 0;
    auto take = [&](size_t n) {
      const size_t o = off;
      off += al(n);
      return o;
    };
    for (auto& I : g.ins) I.off = take((size_t)I.n * I.K * 2);
    for (auto& M : g.maps) M.off = take((size_t)M.n * 4);
    for (size_t i = 0; i < g.jobs.size(); i++) {
      HJob& j = g.jobs[i];
      const int v = g.job_var[i];
      j.x = g.ins[g.job_in[i]].off;
      j.xm = g.job_map[i] >= 0 ? g.maps[g.job_map[i]].off : NOMAP;
      j.ld = (uint32_t)(j.tr * TRv[0][v]);
      const size_t np = (size_t)j.nq * TQv[v];
      // few tiles over a long input (the low-rank mixes: 320 rows of 10,240 inputs): the input split in ks parts, their
      // partial sums added by out()'s reader (fills the GPU; the sum order is fixed)
      const uint32_t tiles = j.tr * j.nq;
      const uint32_t kmin = (v >= 4) ? 512u : 64u;
      j.ks = 1;
      while (tiles * j.ks * 2 <= 160 && j.K % (j.ks * 2 * kmin) == 0 && j.K / (j.ks * 2) >= 512) j.ks *= 2;
      j.ps = (uint32_t)(np * j.ld);
      j.y = take(np * j.ld * 4 * j.ks);
    }
    g.tile();
    if (!g.grow(g.st, g.st_cap, off) || !g.grow(g.jb, g.jb_cap, g.jobs.size() * sizeof(HJob)) || !g.grow(g.tt, g.tt_cap, g.tiles.size() * 4)) {
      failed++;
      return false;
    }
    std::memcpy(g.jb.contents, g.jobs.data(), g.jobs.size() * sizeof(HJob));
    std::memcpy(g.tt.contents, g.tiles.data(), g.tiles.size() * 4);
    uint8_t* S = (uint8_t*)g.st.contents;
    // staging: the inputs to half, row by row (the caller's threads), and the maps
    std::vector<std::pair<int, int>> rowsj;
    for (size_t i = 0; i < g.ins.size(); i++)
      for (int r = 0; r < g.ins[i].n; r += 16) rowsj.push_back({(int)i, r});
    parallel_for(pool, (int)rowsj.size(), [&](int u) {
      const auto& I = g.ins[rowsj[u].first];
      for (int r = rowsj[u].second; r < std::min(I.n, rowsj[u].second + 16); r++) {
        _Float16* d = (_Float16*)(S + I.off) + (size_t)r * I.K;
        const float* s = I.rows[r];
        for (int k = 0; k < I.K; k++) d[k] = (_Float16)s[k];
      }
    });
    for (auto& M : g.maps) {
      uint32_t* d = (uint32_t*)(S + M.off);
      for (int t = 0; t < M.n; t++) d[t] = (uint32_t)M.p[t];
    }
    ms_stage += ms_from(t0);
    const auto t1 = hclk::now();
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setBuffer:g.st offset:0 atIndex:1];
    [en setBuffer:g.jb offset:0 atIndex:2];
    [en setBuffer:g.tt offset:0 atIndex:3];
    g.encode(en, 0, 0);
    [en endEncoding];
    const bool ok = g.commit_wait(cb);
    ms_gpu += ms_from(t1);
    sets++;
    if (!ok) failed++;
    return ok;
  }
}

void GpuHalf::row(int t, int q, float* dst) const {
  const HImpl& g = *(const HImpl*)impl;
  const HJob& j = g.jobs[t];
  const float* y = (const float*)((const uint8_t*)g.st.contents + j.y) + (size_t)q * j.ld;
  if (j.ks == 1) {
    std::memcpy(dst, y, (size_t)j.R * 4);
    return;
  }
  for (uint32_t r = 0; r < j.R; r++) {
    float a = y[r];
    for (uint32_t p = 1; p < j.ks; p++) a += y[(size_t)p * j.ps + r];
    dst[r] = a;
  }
}

// A MoE block in waves: moe_begin stages the inputs and sizes the buffers, each moe_wave encodes and commits its experts'
// gate-up and down (the shared expert's with the first wave; no wait: the GPU runs a wave while the caller waits for the
// next records to land), moe_end commits the combination, waits for every wave and copies the outputs
bool GpuHalf::moe_begin(Pool& pool, const float* const* x, int P, int H, int K, int I, const Weight* sh_gate, const Weight* sh_up,
                        const Weight* sh_down, int SI, int act, float gcap, float ucap) {
  @autoreleasepool {
    if (!impl || P <= 0) return false;
    HImpl& g = *(HImpl*)impl;
    HImpl::Moe& m = g.moe;
    m = HImpl::Moe();
    const auto t0 = hclk::now();
    m.sh = sh_gate && sh_down;
    if (m.sh && (g.find_w(*sh_gate) < 0 || (sh_up && sh_up->kind != Weight::NONE && g.find_w(*sh_up) < 0) || g.find_w(*sh_down) < 0 || SI <= 0))
      return false;
    m.P = P, m.H = H, m.K = K, m.I = I, m.SI = SI, m.act = act, m.gcap = gcap, m.ucap = ucap;
    m.sg = sh_gate, m.su = sh_up, m.sd = sh_down;
    const int A = P * K + (m.sh ? P : 0);
    size_t off = 0;
    auto take = [&](size_t n) {
      const size_t o = off;
      off += al(n);
      return o;
    };
    m.ox = take((size_t)P * H * 2), m.oact = take((size_t)P * K * I * 2), m.oact_sh = m.sh ? take((size_t)P * SI * 2) : 0;
    m.oe = take((size_t)A * H * 2), m.ow = take((size_t)P * K * 4);
    m.osw = take((size_t)P * 4), m.oy = take((size_t)P * H * 4);
    m.omap = take((size_t)A * 8 + (size_t)(P * K + (m.sh ? 2 : 0)) * 512);  // the users' maps (and slack for the alignment of each)
    m.omap_end = off;
    if (!g.grow(g.st, g.st_cap, off)) {
      failed++;
      return false;
    }
    uint8_t* S = (uint8_t*)g.st.contents;
    parallel_for(pool, (P + 15) / 16, [&](int u) {
      for (int i = u * 16; i < std::min(P, u * 16 + 16); i++) {
        _Float16* d = (_Float16*)(S + m.ox) + (size_t)i * H;
        for (int k = 0; k < H; k++) d[k] = (_Float16)x[i][k];
      }
    });
    m.live = true;
    ms_stage += ms_from(t0);
    return true;
  }
}

bool GpuHalf::moe_wave(Pool& pool, const Exp* const* ex, int ne) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    HImpl::Moe& m = g.moe;
    if (!m.live) return false;
    const auto t0 = hclk::now();
    g.clear();
    uint8_t* S = (uint8_t*)g.st.contents;
    auto add2 = [&](const Weight& gw, const Weight* uw, const Weight& dw, int inter, size_t oact_buf, int n, size_t mpos, size_t mrow, size_t mact) {
      const bool fused = (!uw || uw->kind == Weight::NONE);
      if (g.find_w(gw) < 0 || g.find_w(dw) < 0) return false;
      if (!fused && g.find_w(*uw) != g.find_w(gw)) return false;  // gate and up must share a buffer
      const int vg = (gw.cols % 64 != 0) ? hmv_variant(n) : variant(n);
      const int vd = (dw.cols % 64 != 0) ? hmv_variant(n) : variant(n);
      const int a = g.push(gw, fused ? nullptr : uw, g.find_w(gw), inter, n, 1, vg);
      g.jobs[a].x = m.ox;
      g.jobs[a].xm = mpos;
      g.jobs[a].y = oact_buf;
      g.jobs[a].ym = mact;
      g.jobs[a].ld = (uint32_t)inter;
      g.jobs[a].ps = fused ? 1u : 0u;
      const int b = g.push(dw, nullptr, g.find_w(dw), m.H, n, 2, vd);
      g.jobs[b].x = oact_buf;
      g.jobs[b].xm = mact;
      g.jobs[b].y = m.oe;
      g.jobs[b].ym = mrow;
      g.jobs[b].ld = (uint32_t)m.H;
      flops += 2.0 * n * 3.0 * inter * m.H;
      return true;
    };
    auto map = [&](size_t n) {
      const size_t o = m.omap;
      m.omap += al(n * 4);
      return o;
    };
    std::vector<std::pair<size_t, size_t>> mp(ne);
    for (int k = 0; k < ne; k++) {
      const Exp& e = *ex[k];
      if (e.pos.empty()) continue;
      const bool fused = (!e.up || e.up->kind == Weight::NONE);
      if (!e.gate || !e.down || e.gate->cols != m.H || e.down->cols != m.I || e.gate->rows != (fused ? 2 * m.I : m.I))
        return (m.live = false), false;
      mp[k] = {map(e.pos.size()), map(e.row.size())};
      if (m.omap > m.omap_end || !add2(*e.gate, e.up, *e.down, m.I, m.oact, (int)e.pos.size(), mp[k].first, mp[k].second, mp[k].second))
        return (m.live = false), false;
    }
    if (m.sh && !m.sh_done) {
      const size_t a = map(m.P), b = map(m.P);
      uint32_t* dp = (uint32_t*)(S + a);
      uint32_t* dr = (uint32_t*)(S + b);
      for (int i = 0; i < m.P; i++) dp[i] = (uint32_t)i, dr[i] = (uint32_t)(m.P * m.K + i);
      if (m.omap > m.omap_end || !add2(*m.sg, m.su, *m.sd, m.SI, m.oact_sh, m.P, a, b, a)) return (m.live = false), false;
      m.sh_done = true;
    }
    if (g.jobs.empty()) return true;
    parallel_for(pool, ne, [&](int k) {
      const Exp& e = *ex[k];
      if (e.pos.empty()) return;
      uint32_t* dp = (uint32_t*)(S + mp[k].first);
      uint32_t* dr = (uint32_t*)(S + mp[k].second);
      for (size_t t = 0; t < e.pos.size(); t++) dp[t] = (uint32_t)e.pos[t], dr[t] = (uint32_t)e.row[t];
    });
    g.tile();
    id<MTLBuffer> jb = [g.dev newBufferWithBytes:g.jobs.data() length:g.jobs.size() * sizeof(HJob) options:MTLResourceStorageModeShared];
    id<MTLBuffer> tt = [g.dev newBufferWithBytes:g.tiles.data() length:g.tiles.size() * 4 options:MTLResourceStorageModeShared];
    if (!jb || !tt) return (m.live = false), false;
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setBuffer:g.st offset:0 atIndex:1];
    [en setBuffer:jb offset:0 atIndex:2];
    [en setBuffer:tt offset:0 atIndex:3];
    g.encode(en, 1, 1);
    [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
    g.encode(en, 2, 2);
    [en endEncoding];
    [cb commit];
    m.cbs.push_back(cb);
    m.keep.push_back(jb);
    m.keep.push_back(tt);
    ms_stage += ms_from(t0);
    return true;
  }
}

bool GpuHalf::moe_end(Pool& pool, const float* w, const float* shw, float* const* y) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    HImpl::Moe& m = g.moe;
    const auto t1 = hclk::now();
    bool ok = m.live;
    if (ok) {
      uint8_t* S = (uint8_t*)g.st.contents;
      std::memcpy(S + m.ow, w, (size_t)m.P * m.K * 4);
      if (m.sh) std::memcpy(S + m.osw, shw, (size_t)m.P * 4);
      id<MTLCommandBuffer> cb = [g.q commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setBuffer:g.st offset:0 atIndex:1];
      [en setComputePipelineState:g.comb];
      const uint32_t d[4] = {(uint32_t)m.H, (uint32_t)m.K, (uint32_t)m.P, m.sh ? 1u : 0u};
      const uint64_t o[4] = {m.oe, m.ow, m.osw, m.oy};
      [en setBytes:d length:sizeof d atIndex:5];
      [en setBytes:o length:sizeof o atIndex:6];
      [en dispatchThreads:MTLSizeMake(m.H, m.P, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [en endEncoding];
      [cb commit];
      m.cbs.push_back(cb);
    }
    for (id<MTLCommandBuffer> c : m.cbs) {  // (in order on one queue: the last one done means all done; each checked)
      [c waitUntilCompleted];
      ok = ok && c.status == MTLCommandBufferStatusCompleted;
    }
    ms_gpu += ms_from(t1);
    sets++;
    if (ok) {
      const auto t2 = hclk::now();
      const float* Y = (const float*)((const uint8_t*)g.st.contents + m.oy);
      const int P = m.P, H = m.H;
      parallel_for(pool, (P + 15) / 16, [&](int u) {
        for (int i = u * 16; i < std::min(P, u * 16 + 16); i++) std::memcpy(y[i], Y + (size_t)i * H, sizeof(float) * H);
      });
      ms_stage += ms_from(t2);
    } else if (m.live) {
      failed++;
    }
    m = HImpl::Moe();
    return ok;
  }
}

bool GpuHalf::moe(Pool& pool, const float* const* x, int P, int H, int K, int I, const std::vector<Exp>& ex, const float* w, const Weight* sh_gate,
                  const Weight* sh_up, const Weight* sh_down, int SI, const float* shw, float* const* y) {
  if (!moe_begin(pool, x, P, H, K, I, sh_gate, sh_up, sh_down, SI)) return false;
  std::vector<const Exp*> e(ex.size());
  for (size_t i = 0; i < ex.size(); i++) e[i] = &ex[i];
  moe_wave(pool, e.data(), (int)e.size());
  return moe_end(pool, w, shw, y);
}

bool GpuHalf::attn(Pool& pool, const _Float16* K, const _Float16* V, int ctx, int D, int NQ, int NKV, int n, const float* const* q,
                   const std::vector<int>* const* sel, float* const* out) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    const int G = NKV > 0 ? NQ / NKV : 0;
    if (!g.qa || D != 256 || G < 1 || G > 16 || NQ != G * NKV || n <= 0) return false;
    const auto t0 = hclk::now();
    // the cache's keys and values where they are (page-aligned regions), wrapped for this call
    const size_t kvb = ((size_t)NKV * ctx * D * 2 + g.page - 1) / g.page * g.page;
    if ((uintptr_t)K % g.page || (uintptr_t)V % g.page) return false;
    id<MTLBuffer> kb = [g.dev newBufferWithBytesNoCopy:(void*)K length:kvb options:MTLResourceStorageModeShared deallocator:nil];
    id<MTLBuffer> vb = [g.dev newBufferWithBytesNoCopy:(void*)V length:kvb options:MTLResourceStorageModeShared deallocator:nil];
    if (!kb || !vb) return false;
    size_t nsel = 0;
    for (int i = 0; i < n; i++) nsel += sel[i]->size();
    size_t off = 0;
    auto take = [&](size_t b) {
      const size_t o = off;
      off += al(b);
      return o;
    };
    const size_t oq = take((size_t)n * NQ * D * 2), os0 = take((size_t)(n + 1) * 4), os = take(nsel * 4), oo = take((size_t)n * NQ * D * 4);
    if (!g.grow(g.st, g.st_cap, off)) return false;
    uint8_t* S = (uint8_t*)g.st.contents;
    uint32_t* s0 = (uint32_t*)(S + os0);
    s0[0] = 0;
    for (int i = 0; i < n; i++) s0[i + 1] = s0[i] + (uint32_t)sel[i]->size();
    parallel_for(pool, n, [&](int i) {
      _Float16* d = (_Float16*)(S + oq) + (size_t)i * NQ * D;
      for (int k = 0; k < NQ * D; k++) d[k] = (_Float16)q[i][k];
      uint32_t* sd = (uint32_t*)(S + os) + s0[i];
      for (size_t t = 0; t < sel[i]->size(); t++) sd[t] = (uint32_t)(*sel[i])[t];
    });
    struct QA {
      uint32_t n, nkv, G, ctx;
      uint64_t q, sel0, sel, out;
      float scale;
      uint32_t pad;
    } P{(uint32_t)n, (uint32_t)NKV, (uint32_t)G, (uint32_t)ctx, oq, os0, os, oo, 1.f / std::sqrt((float)D), 0};
    ms_stage += ms_from(t0);
    const auto t1 = hclk::now();
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:g.qa];
    [en setBuffer:kb offset:0 atIndex:0];
    [en setBuffer:vb offset:0 atIndex:1];
    [en setBuffer:g.st offset:0 atIndex:2];
    [en setBytes:&P length:sizeof P atIndex:3];
    [en dispatchThreadgroups:MTLSizeMake((size_t)n * NKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [en endEncoding];
    const bool ok = g.commit_wait(cb);
    ms_gpu += ms_from(t1);
    flops += 2.0 * 2.0 * nsel * NKV * 16 * D;
    sets++;
    if (!ok) {
      failed++;
      return false;
    }
    const float* O = (const float*)(S + oo);
    parallel_for(pool, n, [&](int i) { std::memcpy(out[i], O + (size_t)i * NQ * D, sizeof(float) * NQ * D); });
    return true;
  }
}

bool GpuHalf::gdn(Pool& pool, int n, int NKH, int NVH, int DK, int DV, float* S, const float* cv, int C, const float* pj, int ldp, int zoff, int boff,
                  int aoff, float* out, int ldo, const float* A_log, const float* dt_bias, const float* gnorm, bool sigmoid_gate, float eps) {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    if (!g.gd || DK != 128 || DV != 128 || n <= 0 || NVH % NKH) return false;
    const auto t0 = hclk::now();
    size_t off = 0;
    auto take = [&](size_t b) {
      const size_t o = off;
      off += al(b);
      return o;
    };
    const size_t sb = (size_t)NVH * DV * DK * 4;
    const size_t oS = take(sb), ocv = take((size_t)n * C * 4), opj = take((size_t)n * ldp * 4), oo = take((size_t)n * ldo * 4), oA = take(NVH * 4),
                 odt = take(NVH * 4), ogn = take(DV * 4);
    if (!g.grow(g.st, g.st_cap, off)) return false;
    uint8_t* B = (uint8_t*)g.st.contents;
    std::memcpy(B + oS, S, sb);
    parallel_for(pool, n, [&](int t) {
      std::memcpy(B + ocv + (size_t)t * C * 4, cv + (size_t)t * C, (size_t)C * 4);
      std::memcpy(B + opj + (size_t)t * ldp * 4, pj + (size_t)t * ldp, (size_t)ldp * 4);
    });
    std::memcpy(B + oA, A_log, NVH * 4);
    std::memcpy(B + odt, dt_bias, NVH * 4);
    std::memcpy(B + ogn, gnorm, DV * 4);
    struct GD {
      uint32_t n, NKH, NVH, C, ldp, zoff, boff, aoff, ldo, sig;
      float eps;
      uint32_t pad;
      uint64_t S, cv, pj, out, A, dt, gn;
    } P{(uint32_t)n, (uint32_t)NKH, (uint32_t)NVH, (uint32_t)C, (uint32_t)ldp, (uint32_t)zoff, (uint32_t)boff, (uint32_t)aoff, (uint32_t)ldo,
        sigmoid_gate ? 1u : 0u, eps, 0, oS, ocv, opj, oo, oA, odt, ogn};
    ms_stage += ms_from(t0);
    const auto t1 = hclk::now();
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:g.gd];
    [en setBuffer:g.st offset:0 atIndex:0];
    [en setBytes:&P length:sizeof P atIndex:1];
    [en dispatchThreadgroups:MTLSizeMake(NVH, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [en endEncoding];
    const bool ok = g.commit_wait(cb);
    ms_gpu += ms_from(t1);
    sets++;
    if (!ok) {
      failed++;
      return false;
    }
    std::memcpy(S, B + oS, sb);
    parallel_for(pool, n, [&](int t) { std::memcpy(out + (size_t)t * ldo, B + oo + (size_t)t * ldo * 4, (size_t)NVH * DV * 4); });
    return true;
  }
}

size_t GpuHalf::buffer_bytes() const {
  if (!impl) return 0;
  const HImpl& g = *(const HImpl*)impl;
  return g.st_cap + g.jb_cap + g.tt_cap;
}

bool GpuHalf::dflash_forward(int n_layers, int W, int S_ctx, int H, int NH, int inter, const float* x_in,
                             const DFlashLayerW* layers, const float* const* ctx_k, const float* const* ctx_v, int ctx_pos, int max_ctx,
                             const float* norm_w, const Weight* union_proj, int U, float* nx_out, float* ulog_out) {
  @autoreleasepool {
    if (!impl || n_layers <= 0 || W <= 0 || H <= 0 || NH <= 0 || (H % NH)) return false;
    HImpl& g = *(HImpl*)impl;
    if (!g.df_norm || !g.df_add || !g.df_silu || !g.df_attn) return false;
    const int var = variant(W);
    const int hd = H / NH;
    if (hd > 256 || S_ctx + W > 80) return false;
    g.clear();
    const uint32_t tr_h = (uint32_t)((H + TRv[0][var] - 1) / TRv[0][var]);
    const uint32_t ld_h = tr_h * (uint32_t)TRv[0][var];
    const uint32_t tr_i = (uint32_t)((inter + TRv[0][var] - 1) / TRv[0][var]);
    const uint32_t ld_i = tr_i * (uint32_t)TRv[0][var];
    const uint32_t tr_u = U > 0 ? (uint32_t)((U + TRv[0][var] - 1) / TRv[0][var]) : 0;
    const uint32_t ld_u = tr_u * (uint32_t)TRv[0][var];

    size_t off = 0;
    auto take = [&](size_t b) { const size_t o = off; off += al(b); return o; };
    const size_t ox = take((size_t)W * H * 4);
    const size_t onxh = take((size_t)W * std::max(H, inter) * 2);
    const size_t onxf = take((size_t)W * H * 4);
    const size_t oq = take((size_t)W * ld_h * 4), okw = take((size_t)W * ld_h * 4), ovw = take((size_t)W * ld_h * 4);
    const size_t oatt = take((size_t)W * H * 2);
    const size_t oo = take((size_t)W * ld_h * 4);
    const size_t og = take((size_t)W * ld_i * 4), ou = take((size_t)W * ld_i * 4), od = take((size_t)W * ld_h * 4);
    const size_t ou_log = U > 0 ? take((size_t)W * ld_u * 4) : 0;
    const size_t onorm = take((size_t)H * 4);
    std::vector<size_t> on1(n_layers), on2(n_layers), ock(n_layers), ocv(n_layers);
    for (int l = 0; l < n_layers; l++) {
      on1[l] = take((size_t)H * 4);
      on2[l] = take((size_t)H * 4);
      ock[l] = take((size_t)std::max(1, S_ctx) * H * 4);
      ocv[l] = take((size_t)std::max(1, S_ctx) * H * 4);
    }

    // Build all HJobs across all n_layers (+ union_proj) into g.jobs
    struct LayerJobs { int qkv_base, o_base, gu_base, d_base; };
    std::vector<LayerJobs> ljobs(n_layers);
    auto push_mat = [&](const Weight& w, int R, size_t x_off, size_t y_off, uint32_t ld_y) -> int {
      const int wbi = g.find_w(w);
      if (wbi < 0) return -1;
      const int idx = g.push(w, nullptr, wbi, R, W, 0, var);
      HJob& j = g.jobs[idx];
      j.x = x_off; j.y = y_off; j.xm = NOMAP; j.ld = ld_y; j.ks = 1; j.ps = 0;
      return idx;
    };
    for (int l = 0; l < n_layers; l++) {
      const DFlashLayerW& L = layers[l];
      ljobs[l].qkv_base = (int)g.jobs.size();
      if (push_mat(*L.q, H, onxh, oq, ld_h) < 0 || push_mat(*L.k, H, onxh, okw, ld_h) < 0 || push_mat(*L.v, H, onxh, ovw, ld_h) < 0) return false;
      ljobs[l].o_base = (int)g.jobs.size();
      if (push_mat(*L.o, H, oatt, oo, ld_h) < 0) return false;
      ljobs[l].gu_base = (int)g.jobs.size();
      if (push_mat(*L.g, inter, onxh, og, ld_i) < 0 || push_mat(*L.u, inter, onxh, ou, ld_i) < 0) return false;
      ljobs[l].d_base = (int)g.jobs.size();
      if (push_mat(*L.d, H, onxh, od, ld_h) < 0) return false;
    }
    int u_job = -1;
    if (U > 0 && union_proj && ulog_out) {
      u_job = push_mat(*union_proj, U, onxh, ou_log, ld_u);
      if (u_job < 0) return false;
    }
    if (!g.grow(g.st, g.st_cap, off) || !g.grow(g.jb, g.jb_cap, g.jobs.size() * sizeof(HJob))) return false;
    uint8_t* S = (uint8_t*)g.st.contents;
    std::memcpy(S + ox, x_in, (size_t)W * H * 4);
    std::memcpy(S + onorm, norm_w, (size_t)H * 4);
    for (int l = 0; l < n_layers; l++) {
      std::memcpy(S + on1[l], layers[l].n1, (size_t)H * 4);
      std::memcpy(S + on2[l], layers[l].n2, (size_t)H * 4);
      for (int s = 0; s < S_ctx; s++) {
        const int idx = (ctx_pos - S_ctx + s) % max_ctx;
        std::memcpy(S + ock[l] + (size_t)s * H * 4, ctx_k[l] + (size_t)idx * H, (size_t)H * 4);
        std::memcpy(S + ocv[l] + (size_t)s * H * 4, ctx_v[l] + (size_t)idx * H, (size_t)H * 4);
      }
    }
    std::vector<uint32_t> tj;
    tj.reserve(g.jobs.size() * 64);
    for (size_t i = 0; i < g.jobs.size(); i++) {
      g.jobs[i].tbase = (uint32_t)tj.size();
      const uint32_t nt = g.jobs[i].tr * g.jobs[i].nq;
      for (uint32_t t = 0; t < nt; t++) tj.push_back((uint32_t)i);
    }
    if (!g.grow(g.tt, g.tt_cap, tj.size() * 4)) return false;
    std::memcpy(g.jb.contents, g.jobs.data(), g.jobs.size() * sizeof(HJob));
    std::memcpy(g.tt.contents, tj.data(), tj.size() * 4);

    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    auto enc_hjob_range = [&](int first_j, int count_j) {
      for (int k = 0; k < count_j; k++) {
        const HJob& j = g.jobs[first_j + k];
        const uint32_t nt = j.tr * j.nq;
        id<MTLComputePipelineState> pso = (var >= 4) ? g.get_hmv(j.fmt, 0, var) : g.ps[0][var];
        [en setComputePipelineState:pso];
        [en setBuffer:g.wb[g.job_wb[first_j + k]].b offset:0 atIndex:0];
        [en setBuffer:g.st offset:0 atIndex:1];
        [en setBuffer:g.jb offset:0 atIndex:2];
        [en setBuffer:g.tt offset:0 atIndex:3];
        const HRun hr{j.tbase, 0, 0.f, 0.f};
        [en setBytes:&hr length:sizeof(hr) atIndex:4];
        [en dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    };
    struct DFNormP { uint32_t W, K; uint64_t x, nw, out_h, out_f; };
    struct DFAddP { uint32_t n, ld; uint64_t dst, src; };
    struct DFSiluP { uint32_t n, ld; uint64_t g_off, u_off, out_h; };
    struct DFAttnP { uint32_t W, S, H, NH, hd, ld; float inv_hd; uint32_t pad; uint64_t q, kw, vw, ck, cv, att_h; };

    for (int l = 0; l < n_layers; l++) {
      DFNormP p1{(uint32_t)W, (uint32_t)H, ox, on1[l], onxh, 0};
      [en setComputePipelineState:g.df_norm]; [en setBuffer:g.st offset:0 atIndex:0]; [en setBytes:&p1 length:sizeof p1 atIndex:1];
      [en dispatchThreadgroups:MTLSizeMake(W, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      enc_hjob_range(ljobs[l].qkv_base, 3);
      DFAttnP pa{(uint32_t)W, (uint32_t)S_ctx, (uint32_t)H, (uint32_t)NH, (uint32_t)hd, ld_h, 1.0f / std::sqrt((float)hd), 0,
                 oq, okw, ovw, ock[l], ocv[l], oatt};
      [en setComputePipelineState:g.df_attn]; [en setBuffer:g.st offset:0 atIndex:0]; [en setBytes:&pa length:sizeof pa atIndex:1];
      [en dispatchThreadgroups:MTLSizeMake(W, NH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      enc_hjob_range(ljobs[l].o_base, 1);
      DFAddP padd1{(uint32_t)H, ld_h, ox, oo};
      [en setComputePipelineState:g.df_add]; [en setBuffer:g.st offset:0 atIndex:0]; [en setBytes:&padd1 length:sizeof padd1 atIndex:1];
      [en dispatchThreads:MTLSizeMake(H, W, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      DFNormP p2{(uint32_t)W, (uint32_t)H, ox, on2[l], onxh, 0};
      [en setComputePipelineState:g.df_norm]; [en setBuffer:g.st offset:0 atIndex:0]; [en setBytes:&p2 length:sizeof p2 atIndex:1];
      [en dispatchThreadgroups:MTLSizeMake(W, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      enc_hjob_range(ljobs[l].gu_base, 2);
      DFSiluP psilu{(uint32_t)inter, ld_i, og, ou, onxh};
      [en setComputePipelineState:g.df_silu]; [en setBuffer:g.st offset:0 atIndex:0]; [en setBytes:&psilu length:sizeof psilu atIndex:1];
      [en dispatchThreads:MTLSizeMake(inter, W, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      enc_hjob_range(ljobs[l].d_base, 1);
      DFAddP padd2{(uint32_t)H, ld_h, ox, od};
      [en setComputePipelineState:g.df_add]; [en setBuffer:g.st offset:0 atIndex:0]; [en setBytes:&padd2 length:sizeof padd2 atIndex:1];
      [en dispatchThreads:MTLSizeMake(H, W, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    DFNormP pf{(uint32_t)W, (uint32_t)H, ox, onorm, onxh, onxf};
    [en setComputePipelineState:g.df_norm]; [en setBuffer:g.st offset:0 atIndex:0]; [en setBytes:&pf length:sizeof pf atIndex:1];
    [en dispatchThreadgroups:MTLSizeMake(W, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (u_job >= 0) enc_hjob_range(u_job, 1);
    [en endEncoding];
    const bool ok = g.commit_wait(cb);
    if (!ok) { failed++; return false; }
    std::memcpy(nx_out, S + onxf, (size_t)W * H * 4);
    if (u_job >= 0 && ulog_out) {
      const float* ul = (const float*)(S + ou_log);
      for (int w = 0; w < W; w++) std::memcpy(ulog_out + (size_t)w * U, ul + (size_t)w * ld_u, (size_t)U * 4);
    }
    return true;
  }
}

void GpuHalf::trim() {
  if (!impl) return;
  HImpl& g = *(HImpl*)impl;
  g.st = g.jb = g.tt = g.ind = nil;
  g.st_cap = g.jb_cap = g.tt_cap = g.ind_cap = 0;
  g.dec.state_bufs.clear();
}

bool GpuHalf::dec_ready() const {
  if (!impl) return false;
  const HImpl& g = *(const HImpl*)impl;
  return g.hc_norm && g.hc_lo && g.hc_mix && g.hc_add && g.gd_conv && g.gd_dec && g.gd_dec1 && g.route_pick;
}

bool GpuHalf::dec_supports(const Weight& w, bool allow_dense) const {
  return impl && ((const HImpl*)impl)->find_w(w, allow_dense) >= 0;
}

void GpuHalf::dec_const_reset() {
  if (!impl) return;
  ((HImpl*)impl)->dec.cbuf_off = 0;
}

size_t GpuHalf::dec_const(const void* data, size_t bytes) {
  if (!impl || !data || !bytes) return 0;
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  const size_t o = d.cbuf_off, need = o + al(bytes);
  if (need > d.cbuf_cap) {
    const size_t ncap = std::max<size_t>(need + need / 2, 1 << 20);
    id<MTLBuffer> nb = [g.dev newBufferWithLength:ncap options:MTLResourceStorageModeShared];
    if (!nb) return 0;
    if (d.cbuf && o) std::memcpy(nb.contents, d.cbuf.contents, o);
    d.cbuf = nb;
    d.cbuf_cap = ncap;
  }
  std::memcpy((uint8_t*)d.cbuf.contents + o, data, bytes);
  d.cbuf_off = need;
  return o;
}

bool GpuHalf::dec_begin_pass(size_t workspace_bytes) {
  if (!dec_ready()) return false;
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!g.grow(d.st, d.st_cap, std::max<size_t>(workspace_bytes, 4 << 20)) ||
      !g.grow(d.jb, d.jb_cap, 16384 * sizeof(HJob)) ||
      !g.grow(d.tt, d.tt_cap, 1048576 * sizeof(uint32_t)))
    return false;
  d.st_off = 64;
  *(uint32_t*)d.st.contents = 0;
  d.nj = 0;
  d.nt = 0;
  d.cb = nil;
  d.en = nil;
  d.keep.clear();
  d.pmats.clear();
  return true;
}

size_t GpuHalf::dec_alloc(size_t bytes) {
  HImpl& g = *(HImpl*)impl;
  const size_t o = g.dec.st_off;
  g.dec.st_off += al(bytes);
  return o;
}

void* GpuHalf::dec_ptr(size_t off) {
  HImpl& g = *(HImpl*)impl;
  return (uint8_t*)g.dec.st.contents + off;
}

bool GpuHalf::dec_cb_open() {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    HImpl::Dec& d = g.dec;
    if (d.en) return true;
    if (d.st) *(uint32_t*)d.st.contents = 0;
    d.nj = 0;
    d.nt = 0;
    d.keep.clear();
    d.pmats.clear();
    d.cb = [g.q commandBuffer];
    d.en = [d.cb computeCommandEncoder];
    if (!d.cb || !d.en) return false;
    [d.en setBuffer:d.st offset:0 atIndex:1];
    [d.en setBuffer:d.jb offset:0 atIndex:2];
    [d.en setBuffer:d.tt offset:0 atIndex:3];
    return true;
  }
}

static void dec_flush_mats(HImpl& g) {
  HImpl::Dec& d = g.dec;
  if (d.pmats.empty() || !d.en) return;
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  size_t i = 0;
  while (i < d.pmats.size()) {
    const HImpl::Dec::PMat& r0 = d.pmats[i];
    uint32_t nt = r0.nt;
    size_t j = i + 1;
    while (j < d.pmats.size() && d.pmats[j].wb == r0.wb && d.pmats[j].fmt == r0.fmt && d.pmats[j].var == r0.var) {
      nt += d.pmats[j].nt;
      j++;
    }
    id<MTLComputePipelineState> pso = (r0.var >= 4) ? g.get_hmv(r0.fmt, 0, (int)r0.var) : g.ps[0][r0.var];
    if (pso) {
      const HJob& jb0 = ((const HJob*)d.jb.contents)[r0.jidx];
      [d.en setComputePipelineState:pso];
      [d.en setBuffer:g.wb[r0.wb].b offset:0 atIndex:0];
      const HRun hr{jb0.tbase, 0x80000000u, 0.f, 0.f};
      [d.en setBytes:&hr length:sizeof(hr) atIndex:4];
      [d.en dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    i = j;
  }
  d.pmats.clear();
}

void GpuHalf::dec_barrier() {
  HImpl& g = *(HImpl*)impl;
  dec_flush_mats(g);
}

static uint32_t hjob_fmt(const Weight& w) {
  return w.kind == Weight::BF16 ? 16 : w.kind == Weight::F16 ? 15 : w.kind == Weight::F32 ? 32 : w.kind == Weight::AFF8 ? 8
       : w.kind == Weight::AFF4_MSB2 ? 2 : w.kind == Weight::NVFP4 ? 14 : w.kind == Weight::NVFP4_MSB2 ? 12
       : w.kind == Weight::MXFP4 ? 24 : w.kind == Weight::MXFP4_MSB2 ? 22 : 4;
}

bool GpuHalf::dec_mat(const Weight& w, int R, int n, size_t x_off, size_t y_off, uint32_t ld_y, bool allow_dense) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!d.en || R <= 0 || n <= 0) return false;
  const int wbi = g.find_w(w, allow_dense);
  if (wbi < 0) return false;
  const bool hmv_only = (w.kind == Weight::BF16 || w.kind == Weight::F16 || w.kind == Weight::F32 || (w.cols % 64 != 0));
  const int var = hmv_only ? hmv_variant(n) : dec_variant(n, R);
  HJob j{};
  const uint8_t* B = g.wb[wbi].base;
  if (w.kind == Weight::BF16 || w.kind == Weight::F16 || w.kind == Weight::F32) {
    j.co = (uint64_t)((const uint8_t*)w.w - B);
    j.fmt = hjob_fmt(w);
  } else {
    j.co = (uint64_t)(w.c - B);
    j.so = w.s ? (uint64_t)((const uint8_t*)w.s - B) : 0;
    j.bo = w.b ? (uint64_t)((const uint8_t*)w.b - B) : 0;
    std::memcpy(&j.pad0, &w.gmul, 4);
    j.fmt = hjob_fmt(w);
  }
  j.R = (uint32_t)R; j.K = (uint32_t)w.cols; j.N = (uint32_t)n;
  j.tr = (uint32_t)((R + TRv[0][var] - 1) / TRv[0][var]);
  j.nq = (uint32_t)((n + TQv[var] - 1) / TQv[var]);
  j.ks = 1; j.x = x_off; j.xm = NOMAP; j.y = y_off; j.ym = NOMAP; j.ld = ld_y;
  const uint32_t nt = j.tr * j.nq;
  if (d.nj >= d.jb_cap / sizeof(HJob) || d.nt + nt > d.tt_cap / sizeof(uint32_t)) return false;
  j.tbase = d.nt;
  ((HJob*)d.jb.contents)[d.nj++] = j;
  uint32_t* tt = (uint32_t*)d.tt.contents + d.nt;
  for (uint32_t t = 0; t < nt; t++) tt[t] = d.nj - 1;
  d.nt += nt;
  id<MTLComputePipelineState> pso = (var >= 4) ? g.get_hmv(j.fmt, 0, var) : g.ps[0][var];
  if (!pso) return false;
  d.pmats.push_back({d.nj - 1, (uint32_t)wbi, j.fmt, (uint32_t)var, nt});
  flops += 2.0 * R * w.cols * n;
  return true;
}

void GpuHalf::dec_hc_norm(int W, int HC, int H, float eps, size_t hyp_off, size_t nw_coff, size_t nrm_f_off, size_t nrm_h_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  struct P { uint32_t W, HC, H; float eps; uint64_t hyp, nw_c, nrm_f, nrm_h; } p{(uint32_t)W, (uint32_t)HC, (uint32_t)H, eps, hyp_off, nw_coff, nrm_f_off, nrm_h_off};
  [d.en setComputePipelineState:g.hc_norm];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.cbuf offset:0 atIndex:1];
  [d.en setBytes:&p length:sizeof(p) atIndex:2];
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)(W * HC), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
}

void GpuHalf::dec_hc_lo(int W, int HC, int LOW, size_t lo_f_off, uint32_t ld_lo, size_t lo_h_off, size_t rinj_f_off, uint32_t ld_inj, size_t inj_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  struct P { uint32_t W, HC, LOW, ld_lo, ld_inj, pad; uint64_t lo_f, lo_h, rinj_f, inj_f; } p{
    (uint32_t)W, (uint32_t)HC, (uint32_t)LOW, ld_lo, ld_inj, 0, lo_f_off, lo_h_off, rinj_f_off, inj_off};
  [d.en setComputePipelineState:g.hc_lo];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBytes:&p length:sizeof(p) atIndex:1];
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)W, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
}

void GpuHalf::dec_hc_mix(int W, int HC, int H, size_t nrm_f_off, size_t up_f_off, uint32_t ld_up, size_t mix_h_off, size_t mix_f_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  struct P { uint32_t W, HC, H, ld_up; uint64_t nrm_f, up_f, mix_h, mix_f; } p{
    (uint32_t)W, (uint32_t)HC, (uint32_t)H, ld_up, nrm_f_off, up_f_off, mix_h_off, mix_f_off};
  [d.en setComputePipelineState:g.hc_mix];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBytes:&p length:sizeof(p) atIndex:1];
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 127) / 128), (NSUInteger)W, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
}

void GpuHalf::dec_hc_add(int W, int HC, int H, size_t hyp_off, size_t blk_f_off, uint32_t ld_blk, size_t inj_off, size_t bias_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  struct P { uint32_t W, HC, H, ld_blk; uint64_t hyp, blk_f, inj_f, bias_f; } p{
    (uint32_t)W, (uint32_t)HC, (uint32_t)H, ld_blk, hyp_off, blk_f_off, inj_off, bias_off};
  [d.en setComputePipelineState:g.hc_add];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBytes:&p length:sizeof(p) atIndex:1];
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 127) / 128), (NSUInteger)W, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
}

static id<MTLBuffer> wrap_state(HImpl& g, void* p, size_t bytes) {
  const size_t len = (bytes + g.page - 1) / g.page * g.page;
  auto it = g.dec.state_bufs.find(p);
  if (it != g.dec.state_bufs.end() && it->second.first >= len) return it->second.second;
  id<MTLBuffer> b = [g.dev newBufferWithBytesNoCopy:p length:len options:MTLResourceStorageModeShared deallocator:nil];
  if (b) g.dec.state_bufs[p] = {len, b};
  return b;
}

bool GpuHalf::dec_gdn_conv(int W, int C, int CK, void* conv_in, void* conv_out, size_t conv_bytes, size_t qkv_off, uint32_t ld_qkv,
                           size_t wc_coff, size_t cv_off) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  id<MTLBuffer> bi = wrap_state(g, conv_in, conv_bytes);
  id<MTLBuffer> bo = (conv_out == conv_in) ? bi : wrap_state(g, conv_out, conv_bytes);
  if (!bi || !bo) return false;
  struct P { uint32_t W, C, CK, ld_qkv; uint64_t qkv_f, wc_c, cv_f; } p{(uint32_t)W, (uint32_t)C, (uint32_t)CK, ld_qkv, qkv_off, wc_coff, cv_off};
  [d.en setComputePipelineState:g.gd_conv];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:bi offset:0 atIndex:1];
  [d.en setBuffer:bo offset:0 atIndex:2];
  [d.en setBuffer:d.cbuf offset:0 atIndex:3];
  [d.en setBytes:&p length:sizeof(p) atIndex:4];
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 127) / 128), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  return true;
}

bool GpuHalf::dec_gdn(int W, int NKH, int NVH, int C, uint32_t ldp, uint32_t zoff, uint32_t boff, uint32_t aoff, uint32_t ldo, bool sig,
                      float eps, void* S_in, void* S_out, size_t S_bytes, size_t cv_off, size_t pj_off, size_t out_h_off, size_t A_coff,
                      size_t dt_coff, size_t gn_coff) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  dec_flush_mats(g);
  id<MTLBuffer> bi = wrap_state(g, S_in, S_bytes);
  id<MTLBuffer> bo = (S_out == S_in) ? bi : wrap_state(g, S_out, S_bytes);
  if (!bi || !bo) return false;
  struct P { uint32_t n, NKH, NVH, C, ldp, zoff, boff, aoff, ldo, sig; float eps; uint32_t pad; uint64_t cv, pj, out, A, dt, gn; } p{
    (uint32_t)W, (uint32_t)NKH, (uint32_t)NVH, (uint32_t)C, ldp, zoff, boff, aoff, ldo, (uint32_t)(sig ? 1 : 0), eps, 0,
    cv_off, pj_off, out_h_off, A_coff, dt_coff, gn_coff};
  [d.en setComputePipelineState:(W == 1 ? g.gd_dec1 : g.gd_dec)];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:bi offset:0 atIndex:1];
  [d.en setBuffer:bo offset:0 atIndex:2];
  [d.en setBuffer:d.cbuf offset:0 atIndex:3];
  [d.en setBytes:&p length:sizeof(p) atIndex:4];
  [d.en dispatchThreadgroups:MTLSizeMake((NSUInteger)NVH, 1, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger)(W == 1 ? 128 : 512), 1, 1)];
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  return true;
}

bool GpuHalf::dec_moe(int W, int H, int K, int I, int SI, int act, float gcap, float ucap, size_t x_h_off, const Exp* const* ex, int ne,
                      const Weight* sg, const Weight* su, const Weight* sd, const float* w_wts, const float* sh_wts, size_t y_f_off,
                      size_t scratch_off, size_t scratch_end,
                      const Weight* rc_g, const Weight* rc_u, const Weight* rc_d, int RI) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!d.en || W <= 0) return false;
  dec_flush_mats(g);
  const bool sh = sg && sd;
  if (sh && (g.find_w(*sg) < 0 || (su && su->kind != Weight::NONE && g.find_w(*su) < 0) || g.find_w(*sd) < 0 || SI <= 0)) return false;
  const bool rc = rc_g && rc_d && RI > 0;
  if (rc && (g.find_w(*rc_g, true) < 0 || (rc_u && rc_u->kind != Weight::NONE && g.find_w(*rc_u, true) < 0) || g.find_w(*rc_d, true) < 0))
    return false;
  const int sh_cnt = (sh ? 1 : 0) + (rc ? 1 : 0);
  size_t off = scratch_off;
  auto take = [&](size_t n) { const size_t o = off; off += al(n); return o; };
  const int A = W * K + sh_cnt * W;
  const size_t oact = take((size_t)W * K * I * 2), oact_sh = sh ? take((size_t)W * SI * 2) : 0;
  const size_t oact_rc = rc ? take((size_t)W * RI * 2) : 0;
  const size_t oe = take((size_t)A * H * 2), ow = take((size_t)W * K * 4), osw = take((size_t)W * 4);
  uint8_t* S = (uint8_t*)d.st.contents;
  std::memcpy(S + ow, w_wts, (size_t)W * K * 4);
  if (sh) std::memcpy(S + osw, sh_wts, (size_t)W * 4);
  auto alloc_map = [&](size_t n) {
    const size_t o = off;
    off += al(n * 4);
    return o;
  };
  struct JRef { uint32_t jidx, wb, fmt, var, nt; };
  std::vector<JRef> g_jobs, d_jobs;
  auto push_m = [&](const Weight& mw, const Weight* mu, int inter, int n, int mode, int var, size_t x_o, size_t xm_o, size_t y_o, size_t ym_o, uint32_t ld_y, bool fused) -> int {
    const int wbi = g.find_w(mw, true);
    if (wbi < 0) return -1;
    if (mu && mu->kind != Weight::NONE && g.find_w(*mu, true) != wbi) return -1;
    HJob j{};
    const uint8_t* B = g.wb[wbi].base;
    if (mw.kind == Weight::BF16 || mw.kind == Weight::F16 || mw.kind == Weight::F32) {
      j.co = (uint64_t)((const uint8_t*)mw.w - B);
      if (mu && mu->kind != Weight::NONE) j.co2 = (uint64_t)((const uint8_t*)mu->w - B);
    } else {
      j.co = (uint64_t)(mw.c - B);
      j.so = mw.s ? (uint64_t)((const uint8_t*)mw.s - B) : 0;
      j.bo = mw.b ? (uint64_t)((const uint8_t*)mw.b - B) : 0;
      if (mu && mu->kind != Weight::NONE) {
        j.co2 = (uint64_t)(mu->c - B);
        j.so2 = mu->s ? (uint64_t)((const uint8_t*)mu->s - B) : 0;
        j.bo2 = mu->b ? (uint64_t)((const uint8_t*)mu->b - B) : 0;
        std::memcpy(&j.pad1, &mu->gmul, 4);
      }
      std::memcpy(&j.pad0, &mw.gmul, 4);
    }
    j.fmt = hjob_fmt(mw);
    j.R = (uint32_t)inter; j.K = (uint32_t)mw.cols; j.N = (uint32_t)n;
    j.tr = (uint32_t)((inter + TRv[mode][var] - 1) / TRv[mode][var]);
    j.nq = (uint32_t)((n + TQv[var] - 1) / TQv[var]);
    j.ks = 1; j.x = x_o; j.xm = xm_o; j.y = y_o; j.ym = ym_o; j.ld = ld_y; j.ps = fused ? 1u : 0u;
    const uint32_t nt = j.tr * j.nq;
    if (d.nj >= d.jb_cap / sizeof(HJob) || d.nt + nt > d.tt_cap / sizeof(uint32_t)) return -1;
    j.tbase = d.nt;
    ((HJob*)d.jb.contents)[d.nj++] = j;
    uint32_t* tt = (uint32_t*)d.tt.contents + d.nt;
    for (uint32_t t = 0; t < nt; t++) tt[t] = d.nj - 1;
    d.nt += nt;
    (mode == 1 ? g_jobs : d_jobs).push_back({d.nj - 1, (uint32_t)wbi, j.fmt, (uint32_t)var, nt});
    return (int)d.nj - 1;
  };
  struct Pending {
    const Weight *gw, *uw, *dw;
    int inter, n, wb, vg;
    uint32_t fmt;
    size_t oact_buf, mpos, mrow, mact;
  };
  std::vector<Pending> pend;
  pend.reserve((size_t)ne + (size_t)sh_cnt);
  for (int k = 0; k < ne; k++) {
    const Exp& e = *ex[k];
    if (e.pos.empty()) continue;
    const size_t mp = alloc_map(e.pos.size()), mr = alloc_map(e.row.size());
    if (off > scratch_end) return false;
    uint32_t* dp = (uint32_t*)(S + mp);
    uint32_t* dr = (uint32_t*)(S + mr);
    for (size_t t = 0; t < e.pos.size(); t++) dp[t] = (uint32_t)e.pos[t], dr[t] = (uint32_t)e.row[t];
    const int vg = (e.gate->cols % 64 != 0) ? hmv_variant((int)e.pos.size()) : dec_variant((int)e.pos.size(), I);
    pend.push_back({e.gate, e.up, e.down, I, (int)e.pos.size(), g.find_w(*e.gate, true), vg, hjob_fmt(*e.gate), oact, mp, mr, mr});
  }
  if (sh) {
    const size_t mp = alloc_map(W), mr = alloc_map(W);
    if (off > scratch_end) return false;
    uint32_t* dp = (uint32_t*)(S + mp);
    uint32_t* dr = (uint32_t*)(S + mr);
    for (int i = 0; i < W; i++) dp[i] = (uint32_t)i, dr[i] = (uint32_t)(W * K + i);
    const int vg = (sg->cols % 64 != 0) ? hmv_variant(W) : dec_variant(W, SI);
    pend.push_back({sg, su, sd, SI, W, g.find_w(*sg, true), vg, hjob_fmt(*sg), oact_sh, mp, mr, mp});
  }
  if (rc) {
    const size_t mp = alloc_map(W), mr = alloc_map(W);
    if (off > scratch_end) return false;
    uint32_t* dp = (uint32_t*)(S + mp);
    uint32_t* dr = (uint32_t*)(S + mr);
    for (int i = 0; i < W; i++) dp[i] = (uint32_t)i, dr[i] = (uint32_t)(W * K + (sh ? W : 0) + i);
    const int vg = hmv_variant(W);
    pend.push_back({rc_g, rc_u, rc_d, RI, W, g.find_w(*rc_g, true), vg, hjob_fmt(*rc_g), oact_rc, mp, mr, mp});
  }
  std::sort(pend.begin(), pend.end(), [](const Pending& a, const Pending& b) {
    return std::tie(a.wb, a.fmt, a.vg) < std::tie(b.wb, b.fmt, b.vg);
  });
  for (const Pending& P : pend) {
    const bool fused = (!P.uw || P.uw->kind == Weight::NONE);
    if (push_m(*P.gw, fused ? nullptr : P.uw, P.inter, P.n, 1, P.vg, x_h_off, P.mpos, P.oact_buf, P.mact, (uint32_t)P.inter, fused) < 0)
      return false;
  }
  for (const Pending& P : pend) {
    const bool dense_d = (P.dw->kind == Weight::BF16 || P.dw->kind == Weight::F16 || P.dw->kind == Weight::F32);
    const int vd = (dense_d || P.dw->cols % 64 != 0) ? hmv_variant(P.n) : dec_variant(P.n, H);
    if (push_m(*P.dw, nullptr, H, P.n, 2, vd, P.oact_buf, P.mact, oe, P.mrow, (uint32_t)H, false) < 0) return false;
    flops += 2.0 * P.n * 3.0 * P.inter * H;
  }
  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  auto disp = [&](const std::vector<JRef>& list, int mode) {
    size_t i = 0;
    while (i < list.size()) {
      const JRef& r0 = list[i];
      uint32_t nt = r0.nt;
      size_t j = i + 1;
      while (j < list.size() && list[j].wb == r0.wb && list[j].fmt == r0.fmt && list[j].var == r0.var) {
        nt += list[j].nt;
        j++;
      }
      id<MTLComputePipelineState> pso = (r0.var >= 4) ? g.get_hmv(r0.fmt, mode, (int)r0.var) : g.ps[mode][r0.var];
      if (pso) {
        const HJob& jb0 = ((const HJob*)d.jb.contents)[r0.jidx];
        [d.en setComputePipelineState:pso];
        [d.en setBuffer:g.wb[r0.wb].b offset:0 atIndex:0];
        const HRun hr{jb0.tbase, 0x80000000u | (uint32_t)(mode == 1 ? act : 0), gcap, ucap};
        [d.en setBytes:&hr length:sizeof(hr) atIndex:4];
        [d.en dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      i = j;
    }
  };
  if (!g_jobs.empty()) {
    disp(g_jobs, 1);
    disp(d_jobs, 2);
  }
  [d.en setComputePipelineState:g.comb];
  const uint32_t cd[4] = {(uint32_t)H, (uint32_t)K, (uint32_t)W, 0x80000000u | (uint32_t)sh_cnt};
  const uint64_t co[4] = {oe, ow, osw, y_f_off};
  [d.en setBytes:cd length:sizeof(cd) atIndex:5];
  [d.en setBytes:co length:sizeof(co) atIndex:6];
  [d.en dispatchThreads:MTLSizeMake((NSUInteger)H, (NSUInteger)W, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  return true;
}

bool GpuHalf::dec_route_moe(const DecRouteCfg& c) {
  HImpl& g = *(HImpl*)impl;
  HImpl::Dec& d = g.dec;
  if (!d.en || !g.route_pick || c.W <= 0 || c.W > 8 || c.NE > 512 || c.K > 16) return false;
  dec_flush_mats(g);
  const int wbi = g.find(c.slab_base, c.slab_bytes);
  if (wbi < 0) return false;
  const bool sh = c.sg && c.sd;
  if (sh && (g.find_w(*c.sg) < 0 || (c.su && c.su->kind != Weight::NONE && g.find_w(*c.su) < 0) || g.find_w(*c.sd) < 0 || c.SI <= 0))
    return false;
  const bool rc = c.rc_g && c.rc_d && c.RI > 0;
  if (rc && (g.find_w(*c.rc_g, true) < 0 || (c.rc_u && c.rc_u->kind != Weight::NONE && g.find_w(*c.rc_u, true) < 0) || g.find_w(*c.rc_d, true) < 0))
    return false;
  const int sh_cnt = (sh ? 1 : 0) + (rc ? 1 : 0);
  size_t off = c.scratch_off;
  auto take = [&](size_t n) { const size_t o = off; off += al(n); return o; };
  const int A = c.W * c.K + sh_cnt * c.W;
  const size_t slot_tab_o = take((size_t)c.NE * 4);
  const size_t oact = take((size_t)c.W * c.K * c.I * 2);
  const size_t oact_sh = sh ? take((size_t)c.W * c.SI * 2) : 0;
  const size_t oact_rc = rc ? take((size_t)c.W * c.RI * 2) : 0;
  const size_t oe = take((size_t)A * c.H * 2);
  const size_t ow = take((size_t)c.W * c.K * 4);
  const size_t osw = take((size_t)c.W * 4);
  const size_t mpos = take((size_t)c.W * c.K * 4);
  const size_t mrow = take((size_t)c.W * c.K * 4);
  const size_t sh_mp = sh ? take((size_t)c.W * 4) : 0;
  const size_t sh_mr = sh ? take((size_t)c.W * 4) : 0;
  const size_t rc_mp = rc ? take((size_t)c.W * 4) : 0;
  const size_t rc_mr = rc ? take((size_t)c.W * 4) : 0;
  const size_t ind_off = take(64);
  if (off > c.scratch_end) return false;

  uint8_t* S = (uint8_t*)d.st.contents;
  std::memcpy(S + slot_tab_o, c.slot_tab, (size_t)c.NE * 4);
  if (sh) {
    uint32_t* dp = (uint32_t*)(S + sh_mp);
    uint32_t* dr = (uint32_t*)(S + sh_mr);
    for (int i = 0; i < c.W; i++) dp[i] = (uint32_t)i, dr[i] = (uint32_t)(c.W * c.K + i);
  }
  if (rc) {
    uint32_t* dp = (uint32_t*)(S + rc_mp);
    uint32_t* dr = (uint32_t*)(S + rc_mr);
    for (int i = 0; i < c.W; i++) dp[i] = (uint32_t)i, dr[i] = (uint32_t)(c.W * c.K + (sh ? c.W : 0) + i);
  }

  const int max_u = std::min(c.W * c.K, c.NE);
  const int max_u2 = (c.W >= 2) ? std::min((c.W * c.K) / 2, c.NE) : 0;
  const int rvar = hmv_variant(c.W);
  const uint32_t r_tr_g1 = (uint32_t)((c.I + TRv[1][4] - 1) / TRv[1][4]);
  const uint32_t r_tr_d1 = (uint32_t)((c.H + TRv[2][4] - 1) / TRv[2][4]);
  const uint32_t r_tr_g2 = (uint32_t)((c.I + TRv[1][rvar] - 1) / TRv[1][rvar]);
  const uint32_t r_tr_d2 = (uint32_t)((c.H + TRv[2][rvar] - 1) / TRv[2][rvar]);
  const size_t total_tiles = (size_t)max_u * (r_tr_g1 + r_tr_d1) + (size_t)max_u2 * (r_tr_g2 + r_tr_d2) + 128;
  if (d.nj + (uint32_t)(2 * (max_u + max_u2) + 8) > d.jb_cap / sizeof(HJob) || d.nt + total_tiles > d.tt_cap / sizeof(uint32_t))
    return false;

  struct JRef { uint32_t jidx, wb, fmt, var, nt; };
  std::vector<JRef> g_jobs, d_jobs;
  g_jobs.reserve(4);
  d_jobs.reserve(4);

  auto alloc_exp_jobs = [&](int count, int mode, int inter, int cols, uint32_t tr, size_t x_o, size_t y_o, uint32_t ld_y, bool fused) -> uint32_t {
    const uint32_t j0 = d.nj;
    for (int u = 0; u < count; u++) {
      HJob j{};
      std::memcpy(&j.pad0, &c.exp_gmul, 4);
      if (mode == 1) std::memcpy(&j.pad1, &c.exp_gmul, 4);
      j.fmt = c.exp_fmt;
      j.R = (uint32_t)inter; j.K = (uint32_t)cols; j.N = (uint32_t)c.W;
      j.tr = tr; j.nq = 1; j.ks = 1;
      j.x = x_o; j.y = y_o; j.ld = ld_y; j.ps = fused ? 1u : 0u;
      j.tbase = d.nt;
      ((HJob*)d.jb.contents)[d.nj++] = j;
      uint32_t* tt = (uint32_t*)d.tt.contents + d.nt;
      for (uint32_t t = 0; t < tr; t++) tt[t] = d.nj - 1;
      d.nt += tr;
    }
    return j0;
  };
  const uint32_t g1_j0 = alloc_exp_jobs(max_u, 1, c.I, c.H, r_tr_g1, c.x_h_off, oact, (uint32_t)c.I, c.fused_gu);
  const uint32_t g2_j0 = max_u2 ? alloc_exp_jobs(max_u2, 1, c.I, c.H, r_tr_g2, c.x_h_off, oact, (uint32_t)c.I, c.fused_gu) : 0u;
  const uint32_t d1_j0 = alloc_exp_jobs(max_u, 2, c.H, c.I, r_tr_d1, oact, oe, (uint32_t)c.H, false);
  const uint32_t d2_j0 = max_u2 ? alloc_exp_jobs(max_u2, 2, c.H, c.I, r_tr_d2, oact, oe, (uint32_t)c.H, false) : 0u;

  auto push_extra = [&](const Weight& mw, const Weight* mu, int inter, int mode, int var, size_t x_o, size_t xm_o, size_t y_o, size_t ym_o, uint32_t ld_y, bool fused) -> bool {
    const int ewbi = g.find_w(mw, true);
    if (ewbi < 0) return false;
    if (mu && mu->kind != Weight::NONE && g.find_w(*mu, true) != ewbi) return false;
    HJob j{};
    const uint8_t* B = g.wb[ewbi].base;
    if (mw.kind == Weight::BF16 || mw.kind == Weight::F16 || mw.kind == Weight::F32) {
      j.co = (uint64_t)((const uint8_t*)mw.w - B);
      if (mu && mu->kind != Weight::NONE) j.co2 = (uint64_t)((const uint8_t*)mu->w - B);
    } else {
      j.co = (uint64_t)(mw.c - B);
      j.so = mw.s ? (uint64_t)((const uint8_t*)mw.s - B) : 0;
      j.bo = mw.b ? (uint64_t)((const uint8_t*)mw.b - B) : 0;
      if (mu && mu->kind != Weight::NONE) {
        j.co2 = (uint64_t)(mu->c - B);
        j.so2 = mu->s ? (uint64_t)((const uint8_t*)mu->s - B) : 0;
        j.bo2 = mu->b ? (uint64_t)((const uint8_t*)mu->b - B) : 0;
        std::memcpy(&j.pad1, &mu->gmul, 4);
      }
      std::memcpy(&j.pad0, &mw.gmul, 4);
    }
    j.fmt = hjob_fmt(mw);
    j.R = (uint32_t)inter; j.K = (uint32_t)mw.cols; j.N = (uint32_t)c.W;
    j.tr = (uint32_t)((inter + TRv[mode][var] - 1) / TRv[mode][var]);
    j.nq = (uint32_t)((c.W + TQv[var] - 1) / TQv[var]);
    j.ks = 1; j.x = x_o; j.xm = xm_o; j.y = y_o; j.ym = ym_o; j.ld = ld_y; j.ps = fused ? 1u : 0u;
    const uint32_t nt = j.tr * j.nq;
    if (d.nj >= d.jb_cap / sizeof(HJob) || d.nt + nt > d.tt_cap / sizeof(uint32_t)) return false;
    j.tbase = d.nt;
    ((HJob*)d.jb.contents)[d.nj++] = j;
    uint32_t* tt = (uint32_t*)d.tt.contents + d.nt;
    for (uint32_t t = 0; t < nt; t++) tt[t] = d.nj - 1;
    d.nt += nt;
    (mode == 1 ? g_jobs : d_jobs).push_back({d.nj - 1, (uint32_t)ewbi, j.fmt, (uint32_t)var, nt});
    return true;
  };
  if (sh) {
    const bool fused = (!c.su || c.su->kind == Weight::NONE);
    const int vg = (c.sg->cols % 64 != 0) ? hmv_variant(c.W) : dec_variant(c.W, c.SI);
    const int vd = (c.sd->cols % 64 != 0) ? hmv_variant(c.W) : dec_variant(c.W, c.H);
    if (!push_extra(*c.sg, fused ? nullptr : c.su, c.SI, 1, vg, c.x_h_off, sh_mp, oact_sh, sh_mp, (uint32_t)c.SI, fused) ||
        !push_extra(*c.sd, nullptr, c.H, 2, vd, oact_sh, sh_mp, oe, sh_mr, (uint32_t)c.H, false))
      return false;
  }
  if (rc) {
    const bool fused = (!c.rc_u || c.rc_u->kind == Weight::NONE);
    const int vr = hmv_variant(c.W);
    if (!push_extra(*c.rc_g, fused ? nullptr : c.rc_u, c.RI, 1, vr, c.x_h_off, rc_mp, oact_rc, rc_mp, (uint32_t)c.RI, fused) ||
        !push_extra(*c.rc_d, nullptr, c.H, 2, vr, oact_rc, rc_mp, oe, rc_mr, (uint32_t)c.H, false))
      return false;
  }

  struct RoutePickP {
    uint32_t layer, W, NE, K, H, I, exp_fmt, fused_gu;
    uint32_t k_base, renorm, sh_scalar_gate, approx_on, sticky_on, sticky_unbiasw, bdrop, gate_keep;
    float bL, tau_L, read_w, read_mass, gate_thr, exp_gmul;
    uint32_t max_u, g_j0, d_j0, max_u2, g2_j0, d2_j0, r_tr_g1, r_tr_d1, r_tr_g2, r_tr_d2;
    uint32_t x_h_off, oact_off, oe_off, pad_rp;
    uint64_t rec_bytes, gu_c, gu_s, gu_b, up_c, up_s, up_b, dn_c, dn_s, dn_b;
    uint64_t rlog_f, slot_tab, picked_out, ow, osw, mpos, mrow, ind_off;
  } rp{
    (uint32_t)c.layer, (uint32_t)c.W, (uint32_t)c.NE, (uint32_t)c.K, (uint32_t)c.H, (uint32_t)c.I, c.exp_fmt, c.fused_gu ? 1u : 0u,
    (uint32_t)c.k_base, c.renorm ? 1u : 0u, c.sh_scalar_gate ? 1u : 0u, c.approx_on ? 1u : 0u,
    c.sticky_on ? 1u : 0u, c.sticky_unbiasw ? 1u : 0u, c.bdrop ? 1u : 0u, (uint32_t)c.gate_keep,
    c.bL, c.tau_L, c.read_w, c.read_mass, c.gate_thr, c.exp_gmul,
    (uint32_t)max_u, g1_j0, d1_j0, (uint32_t)max_u2, g2_j0, d2_j0, r_tr_g1, r_tr_d1, r_tr_g2, r_tr_d2,
    (uint32_t)c.x_h_off, (uint32_t)oact, (uint32_t)oe, 0u,
    (uint64_t)c.rec_bytes, c.gu_c, c.gu_s, c.gu_b, c.up_c, c.up_s, c.up_b, c.dn_c, c.dn_s, c.dn_b,
    c.rlog_f_off, slot_tab_o, c.picked_out_off, ow, osw, mpos, mrow, ind_off
  };
  [d.en setComputePipelineState:g.route_pick];
  [d.en setBuffer:d.st offset:0 atIndex:0];
  [d.en setBuffer:d.jb offset:0 atIndex:1];
  [d.en setBytes:&rp length:sizeof(rp) atIndex:2];
  [d.en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [d.en memoryBarrierWithScope:MTLBarrierScopeBuffers];

  [d.en setBuffer:d.st offset:0 atIndex:1];
  [d.en setBuffer:d.jb offset:0 atIndex:2];
  [d.en setBuffer:d.tt offset:0 atIndex:3];
  auto disp_ind = [&](int mode, int var, uint32_t j0, size_t ioff) {
    id<MTLComputePipelineState> pso = g.get_hmv(c.exp_fmt, mode, var);
    if (!pso) return;
    const HJob& jb0 = ((const HJob*)d.jb.contents)[j0];
    [d.en setComputePipelineState:pso];
    [d.en setBuffer:g.wb[wbi].b offset:0 atIndex:0];
    const HRun hr{jb0.tbase, 0x80000000u | (uint32_t)(mode == 1 ? c.act : 0), c.gcap, c.ucap};
    [d.en setBytes:&hr length:sizeof(hr) atIndex:4];
    [d.en dispatchThreadgroupsWithIndirectBuffer:d.st indirectBufferOffset:ioff threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  };
  auto disp = [&](const std::vector<JRef>& list, int mode) {
    size_t i = 0;
    while (i < list.size()) {
      const JRef& r0 = list[i];
      uint32_t nt = r0.nt;
      size_t j = i + 1;
      while (j < list.size() && list[j].wb == r0.wb && list[j].fmt == r0.fmt && list[j].var == r0.var) {
        nt += list[j].nt;
        j++;
      }
      id<MTLComputePipelineState> pso = (r0.var >= 4) ? g.get_hmv(r0.fmt, mode, (int)r0.var) : g.ps[mode][r0.var];
      if (pso) {
        const HJob& jb0 = ((const HJob*)d.jb.contents)[r0.jidx];
        [d.en setComputePipelineState:pso];
        [d.en setBuffer:g.wb[r0.wb].b offset:0 atIndex:0];
        const HRun hr{jb0.tbase, 0x80000000u | (uint32_t)(mode == 1 ? c.act : 0), c.gcap, c.ucap};
        [d.en setBytes:&hr length:sizeof(hr) atIndex:4];
        [d.en dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      i = j;
    }
  };
  disp_ind(1, 4, g1_j0, ind_off);
  if (max_u2) disp_ind(1, rvar, g2_j0, ind_off + 16);
  disp(g_jobs, 1);
  disp_ind(2, 4, d1_j0, ind_off + 32);
  if (max_u2) disp_ind(2, rvar, d2_j0, ind_off + 48);
  disp(d_jobs, 2);
  [d.en setComputePipelineState:g.comb];
  const uint32_t cd[4] = {(uint32_t)c.H, (uint32_t)c.K, (uint32_t)c.W, 0x80000000u | (uint32_t)sh_cnt};
  const uint64_t co[4] = {oe, ow, osw, c.y_f_off};
  [d.en setBytes:cd length:sizeof(cd) atIndex:5];
  [d.en setBytes:co length:sizeof(co) atIndex:6];
  [d.en dispatchThreads:MTLSizeMake((NSUInteger)c.H, (NSUInteger)c.W, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  return true;
}

uint32_t GpuHalf::dec_abort_flag() const {
  if (!impl) return 0u;
  const HImpl& g = *(const HImpl*)impl;
  return g.dec.st ? *(const uint32_t*)g.dec.st.contents : 0u;
}

bool GpuHalf::dec_cb_commit_wait() {
  @autoreleasepool {
    HImpl& g = *(HImpl*)impl;
    HImpl::Dec& d = g.dec;
    if (!d.en || !d.cb) return true;
    dec_flush_mats(g);
    const auto t0 = hclk::now();
    [d.en endEncoding];
    [d.cb commit];
    [d.cb waitUntilCompleted];
    const bool ok = d.cb.status == MTLCommandBufferStatusCompleted;
    if (!ok && d.cb.error) fprintf(stderr, "[gpu_half] dec CB failed: %s\n", d.cb.error.localizedDescription.UTF8String);
    const double wms = ms_from(t0);
    ms_gpu += wms;
    dec_wall_ms += wms;
    dec_cbs++;
    if (d.cb.GPUEndTime > d.cb.GPUStartTime) dec_gpu_ms += (d.cb.GPUEndTime - d.cb.GPUStartTime) * 1000.0;
    d.en = nil;
    d.cb = nil;
    d.keep.clear();
    if (!ok) failed++;
    return ok;
  }
}

bool GpuHalf::dec_mats_run(int n, const DecMatJob* jobs, int nj, uint8_t* done) {
  if (done) std::memset(done, 0, (size_t)nj);
  if (n <= 0 || nj <= 0 || !dec_ready()) return false;
  std::vector<uint8_t> ok(nj, 0);
  int n_ok = 0;
  for (int k = 0; k < nj; k++)
    if (jobs[k].w && jobs[k].R > 0 && dec_supports(*jobs[k].w)) {
      ok[k] = 1;
      n_ok++;
    }
  if (!n_ok) return false;
  struct In {
    const float* const* x;
    int K;
    size_t off;
  };
  std::vector<In> ins;
  std::vector<int> jin(nj, -1);
  for (int k = 0; k < nj; k++) {
    if (!ok[k]) continue;
    const int K = jobs[k].w->cols;
    int id = -1;
    for (size_t i = 0; i < ins.size(); i++)
      if (ins[i].K == K && ins[i].x[0] == jobs[k].x[0]) {
        bool same = true;
        for (int p = 1; p < n && same; p++) same = (ins[i].x[p] == jobs[k].x[p]);
        if (same) { id = (int)i; break; }
      }
    if (id < 0) {
      id = (int)ins.size();
      ins.push_back({jobs[k].x, K, 0});
    }
    jin[k] = id;
  }
  size_t ws = 0;
  for (auto& I : ins) {
    I.off = ws;
    ws += al((size_t)n * I.K * 2);
  }
  std::vector<size_t> jout(nj, 0);
  for (int k = 0; k < nj; k++)
    if (ok[k]) {
      jout[k] = ws;
      ws += al((size_t)n * jobs[k].R * 4);
    }
  if (!dec_begin_pass(ws + 4096)) return false;
  for (auto& I : ins) {
    const size_t o = dec_alloc((size_t)n * I.K * 2);
    _Float16* dst = (_Float16*)dec_ptr(o);
    for (int p = 0; p < n; p++) {
      const float* src = I.x[p];
      _Float16* row = dst + (size_t)p * I.K;
      for (int c = 0; c < I.K; c++) row[c] = (_Float16)src[c];
    }
    I.off = o;
  }
  for (int k = 0; k < nj; k++)
    if (ok[k]) jout[k] = dec_alloc((size_t)n * jobs[k].R * 4);
  if (!dec_cb_open()) return false;
  for (int k = 0; k < nj; k++)
    if (ok[k] && !dec_mat(*jobs[k].w, jobs[k].R, n, ins[jin[k]].off, jout[k], (uint32_t)jobs[k].R)) {
      dec_cb_commit_wait();
      return false;
    }
  if (!dec_cb_commit_wait()) return false;
  for (int k = 0; k < nj; k++) {
    if (!ok[k]) continue;
    const float* src = (const float*)dec_ptr(jout[k]);
    for (int p = 0; p < n; p++) std::memcpy(jobs[k].y[p], src + (size_t)p * jobs[k].R, (size_t)jobs[k].R * 4);
    if (done) done[k] = 1;
  }
  return n_ok == nj;
}

}  // namespace dm
