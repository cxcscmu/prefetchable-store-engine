// Metal MSL kernels for GpuHalf prefill, DFlash, and single-CB decode. Objective-C++ with ARC.
#include "gpu_half_internal.h"

namespace dm {
const char* const kGpuHalfShaderSrc = R"(
#include <metal_stdlib>
using namespace metal;
// ks: the input split in ks parts (mode 0 only), part p's partial sums at y + p * ps floats
struct HJob { ulong co, so, bo, co2, so2, bo2, x, xm, y, ym; uint R, K, N, fmt, tr, tbase, ld, ks, nq, ps, pad0, pad1; };
struct HRun { uint t0, act; float gcap, ucap; };
// act: bits 0-7 the activation, bit 31 skip once the pass has aborted, bit 30 the tiles run down from t0 (jobs filled from a
// table's end: route_pick_k's coarse-tier experts)
inline uint hr_tile(HRun hr, uint x) { return (hr.act & 0x40000000u) ? hr.t0 - x : hr.t0 + x; }
// a hyper-connection's low-rank and injection outputs over its HC streams (KMODE 3)
inline float post_silu(float y, float hc) { const float v = y / hc; return v / (1.0f + exp(-v)); }
inline float post_sig2(float y, float hc) { return 2.0f / (1.0f + exp(-y / hc)); }
// one more stream of a hyper-connection's mix: its up product's output u through the sigmoid, times its normed value
inline float hc_mix_add(float acc, float u, float nrm) { return fma(1.0f / (1.0f + exp(-u)), nrm, acc); }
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
// KFMT: 4=AFF4, 8=AFF8, 2=AFF4_MSB2, 14=NVFP4, 12=NVFP4_MSB2, 24=MXFP4, 22=MXFP4_MSB2, 28=MXFP8, 16=BF16, 32=F32,
// 9=AFF8S (hmv_w8 in KMODE 0 only: head_argmax_n)
// KMODE: 0=fp32 out, 1=fused gate+up SwiGLU half out, 2=half out, 3=by job.ps: 0 silu(y / gcap) half, 1 2 sigmoid(y / gcap) fp32, 2 y half,
// 4=a hyper-connection's up product and hc_mix_k in one: a tile holds its outputs' rows of all 4 streams (job.ps rows apart), the
//   normed streams (fp32) at st + co2, the mix to y (half) and, unless NOMAP, ym (fp32)
constant uint KFMT [[function_constant(0)]];
constant uint KMODE [[function_constant(1)]];

// MXFP8's codes (E4M3) as halves: the value x 2^-8
inline half4 mx8_h4(uchar4 c) {
  return as_type<half4>(ushort4((ushort4(short4(as_type<char4>(c))) << ushort(7)) & ushort(0xBFFF)));
}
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

// 8 codes of a row (KFMT 4, 2, 14, 24, 12, 22, 28) from column kk against x0, x1. A function, not a lambda: those need Metal 3.2
// (macOS 15, iOS 18), and one construct the language lacks costs the whole library
inline float codes8_dot(device const uchar* wp, uint kk, float4 x0, float4 x1) {
  if (KFMT == 28u)
    return dot(float4(mx8_h4(*(device const uchar4*)(wp + kk))), x0) + dot(float4(mx8_h4(*(device const uchar4*)(wp + kk + 4u))), x1);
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
}

// 8 values of a BF16 (KFMT 16) or F32 row from column k
inline float dot8_f(device const uchar* w, uint k, float4 x0, float4 x1) {
  if (KFMT == 32u) return dot(*(device const float4*)(w + (ulong)k * 4u), x0) + dot(*(device const float4*)(w + (ulong)(k + 4u) * 4u), x1);
  return dot(as_type<float4>(uint4(*(device const ushort4*)(w + (ulong)k * 2u)) << 16u), x0) +
         dot(as_type<float4>(uint4(*(device const ushort4*)(w + (ulong)(k + 4u) * 2u)) << 16u), x1);
}

inline void hc_mix_out(device uchar* st, HJob j, ulong at, float m) {
  ((device half*)(st + j.y))[at] = half(m);
  if (j.ym != NOMAP) ((device float*)(st + j.ym))[at] = m;
}

template <uint WB>
inline void hmv_impl(device const uchar* w, device uchar* st, device const HJob* jobs, device const uint* tj, HRun hr,
                     uint3 tgi, uint tid, uint sg, threadgroup float* up) {  // up: KMODE 4's outputs of a tile [row][position]
  const uint lane = tid & 31u;
  const uint tile = hr_tile(hr, tgi.x);
  const HJob j = jobs[tj[tile]];
  if (((hr.act & 0x80000000u) && *(device const uint*)st != 0u) || j.N == 0u) return;
  const uint act = hr.act & 0xFFu;
  const uint local = tile - j.tbase, rt = local % j.tr, rest = local / j.tr, qt = rest % j.nq, kp = rest / j.nq;
  constexpr uint R_PER_SG = 2u;
  const uint r0 = KMODE == 4u ? sg * j.ps + rt * R_PER_SG : rt * (4u * R_PER_SG) + sg * R_PER_SG;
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

  const uint GS = (KFMT == 14u || KFMT == 12u) ? 16u : (KFMT == 24u || KFMT == 22u || KFMT == 28u) ? 32u : 64u;
  const uint NG = K / GS;
  const bool fused = (KMODE == 1u && j.ps != 0u);
  const ulong stride_w = (KFMT == 32u) ? (ulong)K * 4u : (KFMT == 16u || KFMT == 15u) ? (ulong)K * 2u : (KFMT == 8u || KFMT == 28u) ? (ulong)K : (ulong)(K / 2u);
  device const uchar* w0p = w + j.co + (ulong)(fused ? 2u * r0 : r0) * stride_w;
  device const uchar* w1p = w0p + (fused ? 2u : 1u) * stride_w;
  device const uchar* w20p = (KMODE == 1u) ? (fused ? (w0p + stride_w) : (w + j.co2 + (ulong)r0 * stride_w)) : nullptr;
  device const uchar* w21p = (KMODE == 1u) ? (fused ? (w0p + 3u * stride_w) : (w20p + stride_w)) : nullptr;
  device const half* xb = (device const half*)(st + j.x);

  const bool is_aff = (KFMT == 4u || KFMT == 8u || KFMT == 2u);
  const bool is_nv = (KFMT == 14u || KFMT == 12u);
  const bool is_mx = (KFMT == 24u || KFMT == 22u || KFMT == 28u);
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
      } else if (KFMT == 28u) {
        half4 g0[4], g1[4], v0[4], v1[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; i++) {
          g0[i] = mx8_h4(*(device const uchar4*)(w0p + k + 4u * i));
          g1[i] = has_r1 ? mx8_h4(*(device const uchar4*)(w1p + k + 4u * i)) : half4(0.h);
          v0[i] = KMODE == 1u ? mx8_h4(*(device const uchar4*)(w20p + k + 4u * i)) : half4(0.h);
          v1[i] = KMODE == 1u && has_r1 ? mx8_h4(*(device const uchar4*)(w21p + k + 4u * i)) : half4(0.h);
        }
        const float s0_ = mx_ue8m0(sc0[g]), s1_ = has_r1 ? mx_ue8m0(sc1[g]) : 0.f;
        const float us0 = KMODE == 1u ? mx_ue8m0(sc20[g]) : 0.f, us1 = KMODE == 1u && has_r1 ? mx_ue8m0(sc21[g]) : 0.f;
        #pragma unroll
        for (uint q = 0u; q < WB; q++) {
          if (q >= n) break;
          const half4 x0 = load_x_h4(xb, s[q], K, k), x1 = load_x_h4(xb, s[q], K, k + 4u);
          const half4 x2 = load_x_h4(xb, s[q], K, k + 8u), x3 = load_x_h4(xb, s[q], K, k + 12u);
          a0[q] = fma(s0_, dot16_h4(g0[0], g0[1], g0[2], g0[3], x0, x1, x2, x3), a0[q]);
          if (has_r1) a1[q] = fma(s1_, dot16_h4(g1[0], g1[1], g1[2], g1[3], x0, x1, x2, x3), a1[q]);
          if (KMODE == 1u) {
            u0[q] = fma(us0, dot16_h4(v0[0], v0[1], v0[2], v0[3], x0, x1, x2, x3), u0[q]);
            if (has_r1) u1[q] = fma(us1, dot16_h4(v1[0], v1[1], v1[2], v1[3], x0, x1, x2, x3), u1[q]);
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
      } else {
        #pragma unroll
        for (uint q = 0u; q < WB; q++) {
          if (q >= n) break;
          const float4 x0 = float4(load_x_h4(xb, s[q], K, k)), x1 = float4(load_x_h4(xb, s[q], K, k + 4u));
          const float4 x2 = float4(load_x_h4(xb, s[q], K, k + 8u)), x3 = float4(load_x_h4(xb, s[q], K, k + 12u));
          a0[q] += dot8_f(w0p, k, x0, x1) + dot8_f(w0p, k + 8u, x2, x3);
          if (R_PER_SG == 2u && has_r1) a1[q] += dot8_f(w1p, k, x0, x1) + dot8_f(w1p, k + 8u, x2, x3);
          if (KMODE == 1u) {
            u0[q] += dot8_f(w20p, k, x0, x1) + dot8_f(w20p, k + 8u, x2, x3);
            if (R_PER_SG == 2u && has_r1) u1[q] += dot8_f(w21p, k, x0, x1) + dot8_f(w21p, k + 8u, x2, x3);
          }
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
          if (KFMT == 32u || KFMT == 16u) {
            a0[q] += dot8_f(w0p, kk, x0, x1);
            if (R_PER_SG == 2u && has_r1) a1[q] += dot8_f(w1p, kk, x0, x1);
            if (KMODE == 1u) {
              u0[q] += dot8_f(w20p, kk, x0, x1);
              if (R_PER_SG == 2u && has_r1) u1[q] += dot8_f(w21p, kk, x0, x1);
            }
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
          } else if (KFMT == 8u) {
            const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            a0[q] = fma(s0_, dot(float4(*(device const uchar4*)(w0p + kk)), x0) + dot(float4(*(device const uchar4*)(w0p + kk + 4u)), x1), fma(b0_, xs, a0[q]));
            if (R_PER_SG == 2u && has_r1)
              a1[q] = fma(s1_, dot(float4(*(device const uchar4*)(w1p + kk)), x0) + dot(float4(*(device const uchar4*)(w1p + kk + 4u)), x1), fma(b1_, xs, a1[q]));
          } else {
            const float xs = is_aff ? ((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)) : 0.f;
            a0[q] = fma(s0_, codes8_dot(w0p, kk, x0, x1), is_aff ? fma(b0_, xs, a0[q]) : a0[q]);
            if (R_PER_SG == 2u && has_r1) a1[q] = fma(s1_, codes8_dot(w1p, kk, x0, x1), is_aff ? fma(b1_, xs, a1[q]) : a1[q]);
            if (KMODE == 1u) {
              const float us0 = is_aff ? float(sp20[g]) : is_nv ? nv_e4m3_x256_inv(sc20[g]) : mx_ue8m0(sc20[g]);
              const float ub0 = is_aff ? float(bp20[g]) : 0.f;
              u0[q] = fma(us0, codes8_dot(w20p, kk, x0, x1), is_aff ? fma(ub0, xs, u0[q]) : u0[q]);
              if (R_PER_SG == 2u && has_r1) {
                const float us1 = is_aff ? float(sp21[g]) : is_nv ? nv_e4m3_x256_inv(sc21[g]) : mx_ue8m0(sc21[g]);
                const float ub1 = is_aff ? float(bp21[g]) : 0.f;
                u1[q] = fma(us1, codes8_dot(w21p, kk, x0, x1), is_aff ? fma(ub1, xs, u1[q]) : u1[q]);
              }
            }
          }
        }
      }
    }
  }

  const float post_mx = KFMT == 28u ? 256.f : 0.5f;
  const float post1 = is_nv ? (128.f * as_type<float>(j.pad0)) : is_mx ? post_mx : 1.f;
  const float post2 = (KMODE == 1u) ? (fused ? post1 : (is_nv ? (128.f * as_type<float>(j.pad1)) : is_mx ? post_mx : 1.f)) : 1.f;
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
      } else if (KMODE == 4u) {                                                                         \
        _Pragma("unroll")                                                                               \
        for (uint q = 0u; q < WB; q++) up[(sg * R_PER_SG + ((R_EXPR) - r0)) * WB + q] = ys[q];          \
      } else if (KMODE == 3u) {                                                                         \
        device half* Yh = (device half*)(st + j.y) + (ulong)q0 * j.ld;                                  \
        device float* Yf = (device float*)(st + j.y) + (ulong)q0 * j.ld;                                \
        _Pragma("unroll")                                                                               \
        for (uint q = 0u; q < WB; q++)                                                                  \
          if (q < n) {                                                                                  \
            if (j.ps == 0u) Yh[(ulong)q * j.ld + (R_EXPR)] = half(post_silu(ys[q], hr.gcap));           \
            else if (j.ps == 2u) Yh[(ulong)q * j.ld + (R_EXPR)] = half(ys[q]);                          \
            else Yf[(ulong)q * j.ld + (R_EXPR)] = post_sig2(ys[q], hr.gcap);                            \
          }                                                                                             \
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
  if (KMODE == 4u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint o = tid / WB, q = tid % WB, i = rt * R_PER_SG + o;
    if (o >= R_PER_SG || q >= n) return;
    device const float* nf = (device const float*)(st + j.co2) + (ulong)(q0 + q) * j.R + i;
    float acc = 0.0f;
    for (uint s = 0u; s < 4u; s++) acc = hc_mix_add(acc, up[(s * R_PER_SG + o) * WB + q], nf[(ulong)s * j.ps]);
    hc_mix_out(st, j, (ulong)(q0 + q) * j.ld + i, acc / 4.0f);
  }
}

#define HMV_K(NAME, WB)                                                                                                      \
  kernel void NAME(device const uchar* w [[buffer(0)]], device uchar* st [[buffer(1)]], device const HJob* jobs [[buffer(2)]], \
                   device const uint* tj [[buffer(3)]], constant HRun& hr [[buffer(4)]], uint3 tgi [[threadgroup_position_in_grid]], \
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float up[8u * WB];                                                                                           \
    hmv_impl<WB>(w, st, jobs, tj, hr, tgi, tid, sg, up);                                                                     \
  }
HMV_K(hmv_w1, 1u)
HMV_K(hmv_w2, 2u)

// Matvec on 3..8 positions: a 32-thread threadgroup multiplies NR = 16 rows (mode 1: 8 gate rows, then the same 8 of up) by up
// to 8 positions with simdgroup matrices. A step unpacks BK columns of the rows and of the inputs into threadgroup memory; the
// next step's codes and inputs are in flight meanwhile. Unrolled fmas over registers, as hmv_impl has them, stop at a third of
// the ALUs' rate from 4 positions on. HmxQuant / HmxDense: the operands as half / float, one lane's part of a step (half a row).
struct HmxQuant {
  using E = half;
  static constant constexpr uint BK = 64;
  uint4 c0, c1;
  half s0, s1, b;
  ulong lo = 0ul;  // KFMT 9 (AFF8S, weights.h): from a row's high nibbles to its low ones
  inline void planes(ulong d) { lo = d; }
  inline void fetch(device const uchar* c, device const uchar* s, device const uchar* o, uint k, uint) {
    const bool b8 = KFMT == 8u || KFMT == 28u;
    c0 = *(device const uint4*)(c + (b8 ? k : k / 2u));
    c1 = b8 ? *(device const uint4*)(c + k + 16u) : KFMT == 9u ? *(device const uint4*)(c + lo + k / 2u) : uint4(0u);
    b = 0.h;
    if (KFMT == 14u || KFMT == 12u) {
      s0 = half(nv_e4m3_x256_inv(s[k / 16u]) * 32768.f);
      s1 = half(nv_e4m3_x256_inv(s[k / 16u + 1u]) * 32768.f);
    } else if (KFMT == 24u || KFMT == 22u) {
      s0 = s1 = half(mx_ue8m0(s[k / 32u]) * 256.f);
    } else if (KFMT == 28u) {
      s0 = s1 = half(mx_ue8m0(s[k / 32u]) * 4096.f);
    } else {
      s0 = s1 = ((device const half*)s)[k / 64u];
      b = ((device const half*)o)[k / 64u];
      if (KFMT == 2u) b += 1.5h * s0;
    }
  }
  inline void store(threadgroup half4* T) const {
    if (KFMT == 8u) {
#pragma unroll
      for (uint i = 0u; i < 4u; i++) {
        T[i] = fma(half4(as_type<uchar4>(c0[i])), s0, b);
        T[i + 4u] = fma(half4(as_type<uchar4>(c1[i])), s0, b);
      }
      return;
    }
    if (KFMT == 9u) {  // 16 bytes of either plane: codes 0..15 in the low nibbles, 16..31 in the high ones
      const uint4 a = ((c0 & 0x0F0F0F0Fu) << 4) | (c1 & 0x0F0F0F0Fu), d = (c0 & 0xF0F0F0F0u) | ((c1 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
      for (uint i = 0u; i < 4u; i++) {
        T[i] = fma(half4(as_type<uchar4>(a[i])), s0, b);
        T[i + 4u] = fma(half4(as_type<uchar4>(d[i])), s0, b);
      }
      return;
    }
    if (KFMT == 28u) {
#pragma unroll
      for (uint i = 0u; i < 4u; i++) {
        T[i] = mx8_h4(as_type<uchar4>(c0[i])) * s0;
        T[i + 4u] = mx8_h4(as_type<uchar4>(c1[i])) * s0;
      }
      return;
    }
#pragma unroll
    for (uint h = 0u; h < 2u; h++) {
      const uint2 c = h ? c0.zw : c0.xy;
      half4 w[4];
#pragma unroll
      for (uint t = 0u; t < 4u; t++) {  // codes t, t + 4, t + 8, t + 12, two to a word
        const uint2 v = c >> (4u * t);
        if (KFMT == 4u || KFMT == 2u) w[t] = fma(half4(as_type<ushort4>(v & (KFMT == 4u ? 0x000F000Fu : 0x000C000Cu))), s0, b);
        else if (KFMT == 14u || KFMT == 24u)  // E2M1's exponent and mantissa as half's: the value x 2^-14 (0.5: a subnormal)
          w[t] = as_type<half4>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12)) * (h ? s1 : s0);
        else w[t] = as_type<half4>(((v & 0x00040004u) << 9) | ((v & 0x00080008u) << 12) | 0x04000400u) * (h ? s1 : s0);
      }
#pragma unroll
      for (uint e = 0u; e < 4u; e++) T[h * 4u + e] = half4(w[0][e], w[1][e], w[2][e], w[3][e]);
    }
  }
  static inline float post(float gmul) {  // what fetch's scales and the 2^-14 leave
    return (KFMT == 14u || KFMT == 12u) ? 128.f * gmul : (KFMT == 24u || KFMT == 22u) ? 64.f : KFMT == 28u ? 0.0625f : 1.f;
  }
};
struct HmxDense {
  using E = float;
  static constant constexpr uint BK = 32;
  float4 v[4];
  inline void planes(ulong) {}
  inline void fetch(device const uchar* c, device const uchar*, device const uchar*, uint k, uint kb) {
#pragma unroll
    for (uint i = 0u; i < 4u; i++) {
      const uint kk = k + 4u * i;  // (a row's length is a multiple of 8, not of BK)
      if (kk >= kb) v[i] = float4(0.f);
      else if (KFMT == 32u) v[i] = *(device const float4*)(c + (ulong)kk * 4u);
      else if (KFMT == 16u) v[i] = as_type<float4>(uint4(*(device const ushort4*)(c + (ulong)kk * 2u)) << 16u);
      else v[i] = float4(*(device const half4*)(c + (ulong)kk * 2u));
    }
  }
  inline void store(threadgroup float4* T) const {
#pragma unroll
    for (uint i = 0u; i < 4u; i++) T[i] = v[i];
  }
  static inline float post(float) { return 1.f; }
};

constant constexpr uint HMX_NR = 16, HMX_WB = 8;
template <typename Op>
inline void hmx_impl(device const uchar* w, device uchar* st, device const HJob* jobs, device const uint* tj, HRun hr, uint t, uint lane,
                     threadgroup typename Op::E* T) {
  using E = typename Op::E;
  using E4 = vec<E, 4>;
  constexpr uint NR = HMX_NR, WB = HMX_WB, BK = Op::BK, XN = BK / 32u;
  const HJob j = jobs[tj[t]];
  if (((hr.act & 0x80000000u) && *(device const uint*)st != 0u) || j.N == 0u) return;
  const uint local = t - j.tbase, rt = local % j.tr, rest = local / j.tr, qt = rest % j.nq, kp = rest / j.nq;
  const bool gu = KMODE == 1u, fused = gu && j.ps != 0u;
  const uint RP = gu ? NR / 2u : NR, r0 = rt * RP;  // output rows per tile
  const uint K = j.K, Kp = K / j.ks, ka = kp * Kp, kb = ka + Kp;
  const uint q0 = qt * WB, n = min(j.N - q0, WB);
  // the lane's half row of weights
  const uint row = lane / 2u, wk = (lane & 1u) * (BK / 2u);
  const bool up = gu && row >= RP, rec2 = up && !fused;
  const uint r = KMODE == 4u ? row / 4u * j.ps + rt * 4u + row % 4u : min(r0 + (up ? row - RP : row), j.R - 1u);
  const ulong wr = fused ? 2ul * r + (up ? 1u : 0u) : (ulong)r;
  const ulong cb = KFMT == 32u ? K * 4ul : (KFMT == 16u || KFMT == 15u) ? K * 2ul : (KFMT == 8u || KFMT == 28u) ? K : K / 2u;
  const ulong sb = (KFMT == 14u || KFMT == 12u) ? K / 16u : K / 32u;  // (affine: a half per 64)
  // (KFMT 9: blocks of 64 rows, each its rows' high nibbles, then their low ones; co2: the rows of the whole layout)
  device const uchar* c = w + (rec2 ? j.co2 : j.co) + (KFMT == 9u ? (wr & ~63ul) * K + (wr & 63ul) * cb : wr * cb);
  device const uchar* s = w + (rec2 ? j.so2 : j.so) + wr * sb;
  device const uchar* o = w + (rec2 ? j.bo2 : j.bo) + wr * sb;
  // and its 8 of every 32 inputs of one position
  const uint xq = lane / 4u, xk = (lane & 3u) * 8u, qi = min(q0 + xq, j.N - 1u);
  device const half* x = (device const half*)(st + j.x) + (ulong)(j.xm != NOMAP ? ((device const uint*)(st + j.xm))[qi] : qi) * K + xk;
  threadgroup E* X = T + NR * BK;
  threadgroup E4* Tl = (threadgroup E4*)(T + row * BK + wk);
  threadgroup E4* Xl = (threadgroup E4*)(X + xq * BK + xk);
  Op op;
  if (KFMT == 9u) op.planes(min(64ul, j.co2 - (wr & ~63ul)) * cb);
  uint4 xv[XN];
  op.fetch(c, s, o, ka + wk, kb);
#pragma unroll
  for (uint u = 0u; u < XN; u++) xv[u] = ka + xk + 32u * u < kb ? *(device const uint4*)(x + ka + 32u * u) : uint4(0u);
  simdgroup_float8x8 acc[NR / 8u];
#pragma unroll
  for (uint a = 0u; a < NR / 8u; a++) acc[a] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  for (uint k = ka; k < kb; k += BK) {
    op.store(Tl);
#pragma unroll
    for (uint u = 0u; u < XN; u++) {
      Xl[8u * u] = E4(as_type<half4>(xv[u].xy));
      Xl[8u * u + 1u] = E4(as_type<half4>(xv[u].zw));
    }
    if (k + BK < kb) {
      op.fetch(c, s, o, k + BK + wk, kb);
#pragma unroll
      for (uint u = 0u; u < XN; u++) xv[u] = k + BK + xk + 32u * u < kb ? *(device const uint4*)(x + k + BK + 32u * u) : uint4(0u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint k8 = 0u; k8 < BK; k8 += 8u) {
      simdgroup_matrix<E, 8, 8> A, B;
      simdgroup_load(B, X + k8, BK, ulong2(0, 0), true);
#pragma unroll
      for (uint a = 0u; a < NR / 8u; a++) {
        simdgroup_load(A, T + a * 8u * BK + k8, BK);
        simdgroup_multiply_accumulate(acc[a], A, B, acc[a]);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* C = (threadgroup float*)T;  // [row][position], over the operands
#pragma unroll
  for (uint a = 0u; a < NR / 8u; a++) simdgroup_store(acc[a], C + a * 8u * WB, WB);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (KMODE == 4u) {
    if (lane >= 4u) return;
    const uint i = rt * 4u + lane;
    for (uint q = 0u; q < n; q++) {
      device const float* nf = (device const float*)(st + j.co2) + (ulong)(q0 + q) * j.R + i;
      float acc = 0.0f;
      for (uint s = 0u; s < 4u; s++) acc = hc_mix_add(acc, C[(s * 4u + lane) * WB + q] * Op::post(as_type<float>(j.pad0)), nf[(ulong)s * j.ps]);
      hc_mix_out(st, j, (ulong)(q0 + q) * j.ld + i, acc / 4.0f);
    }
    return;
  }
  const uint ro = r0 + lane;
  if (lane >= RP || ro >= j.R) return;
  const float p1 = Op::post(as_type<float>(j.pad0)), p2 = fused ? p1 : Op::post(as_type<float>(j.pad1));
  for (uint q = 0u; q < n; q++) {
    const float y = C[lane * WB + q] * p1;
    if (KMODE == 0u) {
      ((device float*)(st + j.y))[(ulong)kp * j.ps + (ulong)(q0 + q) * j.ld + ro] = y;
      continue;
    }
    if (KMODE == 3u) {
      const ulong at = (ulong)(q0 + q) * j.ld + ro;
      if (j.ps == 0u) ((device half*)(st + j.y))[at] = half(post_silu(y, hr.gcap));
      else if (j.ps == 2u) ((device half*)(st + j.y))[at] = half(y);
      else ((device float*)(st + j.y))[at] = post_sig2(y, hr.gcap);
      continue;
    }
    const uint d = ((device const uint*)(st + j.ym))[q0 + q];
    if (d == 0xFFFFFFFFu) continue;
    ((device half*)(st + j.y))[(ulong)d * j.ld + ro] =
        half(gu ? apply_act(y, C[(lane + RP) * WB + q] * p2, hr.act & 0xFFu, hr.gcap, hr.ucap) : y);
  }
}
kernel void hmv_w8(device const uchar* w [[buffer(0)]], device uchar* st [[buffer(1)]], device const HJob* jobs [[buffer(2)]],
                   device const uint* tj [[buffer(3)]], constant HRun& hr [[buffer(4)]], uint3 tgi [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float4 T[(HMX_NR + HMX_WB) * HmxDense::BK / 4];  // (HmxQuant: twice the columns at half the size)
  if (KFMT == 16u || KFMT == 15u || KFMT == 32u) hmx_impl<HmxDense>(w, st, jobs, tj, hr, hr_tile(hr, tgi.x), lane, (threadgroup float*)T);
  else hmx_impl<HmxQuant>(w, st, jobs, tj, hr, hr_tile(hr, tgi.x), lane, (threadgroup half*)T);
}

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

// The context's keys and values: rows of the ring at ck, cv in ctx, the oldest of the S at slot `start` of `cap`
struct DFAttnP { uint W, S, H, NH, hd, ld; float inv_hd; uint start, cap, pad; ulong q, kw, vw, ck, cv, att_h; };
inline ulong df_slot(uint j, constant DFAttnP& p) {
  const uint s = p.start + j;
  return (ulong)(s < p.cap ? s : s - p.cap);
}
kernel void df_rope_attn(device uchar* st [[buffer(0)]], constant DFAttnP& p [[buffer(1)]], device const uchar* ctx [[buffer(2)]],
                         uint2 tgi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  const uint w = tgi.x, h = tgi.y, half_d = p.hd / 2u, KV = p.S + p.W;
  device const float* q = (device const float*)(st + p.q) + (ulong)w * p.ld + h * p.hd;
  device const float* kw_b = (device const float*)(st + p.kw) + h * p.hd;
  device const float* vw_b = (device const float*)(st + p.vw) + h * p.hd;
  device const float* ck_b = (device const float*)(ctx + p.ck) + h * p.hd;
  device const float* cv_b = (device const float*)(ctx + p.cv) + h * p.hd;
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
    device const float* kj = is_c ? (ck_b + df_slot(j, p) * p.H) : (kw_b + (ulong)(j - p.S) * p.ld);
    const uint pos_j = j;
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
      device const float* vj = (j < p.S) ? (cv_b + df_slot(j, p) * p.H) : (vw_b + (ulong)(j - p.S) * p.ld);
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

struct HCMixP { uint W, HC, H, ld_up; ulong nrm_f, up_f, mix_h, mix_f; };
kernel void hc_mix_k(device uchar* st [[buffer(0)]], constant HCMixP& p [[buffer(1)]],
                     uint2 tgi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (*(device const uint*)st != 0u) return;
  const uint i = tgi.x * 128u + tid, w = tgi.y;
  if (i >= p.H) return;
  device const float* nf = (device const float*)(st + p.nrm_f) + (ulong)w * p.HC * p.H + i;
  device const float* uf = (device const float*)(st + p.up_f) + (ulong)w * p.ld_up + i;
  float acc = 0.0f;
  for (uint s = 0; s < p.HC; s++) acc = hc_mix_add(acc, uf[(ulong)s * p.H], nf[(ulong)s * p.H]);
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

// hc_add_k and the next hc_norm_k in one: a threadgroup per (position, stream) adds its stream, then norms what it wrote (the
// two kernels' expressions and reduction order: the same bits)
struct HCAddNormP { uint W, HC, H, ld_blk; float eps; uint pad; ulong hyp, blk_f, inj_f, bias_f, nw_c, nrm_f, nrm_h; };
kernel void hc_add_norm_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant HCAddNormP& p [[buffer(2)]],
                          uint tgi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float red[4];
  const uint w = tgi / p.HC, s = tgi % p.HC;
  const ulong at = ((ulong)w * p.HC + s) * p.H;
  device const float* blk = (device const float*)(st + p.blk_f) + (ulong)w * p.ld_blk;
  device const float* bias = (device const float*)(st + (p.bias_f != NOMAP ? p.bias_f : p.blk_f)) + (ulong)w * p.H;
  const float inj = ((device const float*)(st + p.inj_f))[(ulong)w * p.HC + s];
  device float* hy = (device float*)(st + p.hyp) + at;
  device const float* nw = (device const float*)(cbuf + p.nw_c) + (ulong)s * p.H;
  float ss = 0.0f;
  for (uint i = tid; i < p.H; i += 128u) {
    float b = blk[i];
    if (p.bias_f != NOMAP) b += bias[i];
    const float v = fma(b, inj, hy[i]);
    hy[i] = v;
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  if (ln == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) red[0] = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(p.H) + p.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = red[0];
  device float* nf = (device float*)(st + p.nrm_f) + at;
  device half* nh = (device half*)(st + p.nrm_h) + at;
  for (uint i = tid; i < p.H; i += 128u) { float v = hy[i] * r * nw[i]; nf[i] = v; nh[i] = half(v); }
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
  uint x_h_off, oact_off, oe_off, prog_fine;
  ulong rec_bytes, gu_c, gu_s, gu_b, up_c, up_s, up_b, dn_c, dn_s, dn_b;
  ulong rlog_f, slot_tab, picked_out, ow, osw, mpos, mrow, ind_off;
  ulong rbias, trailer;  // trailer (NOMAP: none): NVFP4 records with multipliers of their own, [amax gate_up, down, denominators]
  uint sigmoid; float route_scale;  // sigmoid: 0 softmax, 1 sigmoid, 2 sqrt(softplus)
};

// slot_tab: -1 not held, else the slot, with SLOT_COARSE when only the record's Plane 0 is in memory. prog_fine > 0: an expert
// whose best rank over the pass is prog_fine or below runs from the coarse tier (its codes' high two bits, whether Plane 1
// landed or not: Core::moe_chunk's rule), its jobs filled from the end of the job tables; any other needs both planes.
// sigmoid: MoeView::SIGMOID_BIAS_TOPK_SCALED or SQRTSOFTPLUS_BIAS_TOPK_SCALED (the top K by score + bias, weights the scores over
// their sum, x route_scale; the leave-out rules read them before that factor), else SOFTMAX_TOPK_RENORM.
inline float sqrt_softplus(float l) {  // (log(1 + x) loses a small x: its series there)
  const float x = exp(min(l, 20.0f));
  return sqrt(l > 20.0f ? l : l < -4.0f ? x * (1.0f - x * (0.5f - x * (1.0f / 3.0f - 0.25f * x))) : log(1.0f + x));
}
constant uint SLOT_COARSE = 0x40000000u;
kernel void route_pick_k(device uchar* st [[buffer(0)]], device HJob* jobs [[buffer(1)]],
                         constant RoutePickP& p [[buffer(2)]], device const uchar* slab [[buffer(3)]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  device uint* ind = (device uint*)(st + p.ind_off);
  if (*(device const uint*)st != 0u) {
    if (tid == 0u) {
      for (uint b = 0u; b < 8u; b++) { ind[b * 4u] = 0u; ind[b * 4u + 1u] = 1u; ind[b * 4u + 2u] = 1u; }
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
  threadgroup uint u_rank[128];
  threadgroup uint shared_cnt[512];
  threadgroup uint rd[512];
  threadgroup int exp_to_u[512];
  threadgroup uint keep_m[128];
  threadgroup uint u_base[128];
  threadgroup uint u_cur[128];
  threadgroup uint aborted;

  device const int* slots = (device const int*)(st + p.slot_tab);
  device const float* rlog = (device const float*)(st + p.rlog_f);
  device const float* rbias = (device const float*)(st + p.rbias);
  const bool sigm = p.sigmoid != 0u;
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
      const float l = lg[e], y = 1.0f / (1.0f + exp(fabs(l))), v = p.sigmoid == 2u ? sqrt_softplus(l) : sigm ? (l < 0.0f ? y : 1.0f - y) : l;
      raw[e] = v;
      bz[e] = v + (sigm ? rbias[e] : 0.0f) + (p.sticky_on && slots[e] >= 0 ? p.bL : 0.0f);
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
        kept_pw[w * p.K + j] = sigm ? raw[best] : pw_s[best] / gz;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      if (p.renorm) {
        float ssum = sigm ? 1e-20f : 0.0f;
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
            if (miss[j] && !must[j] && !(gate_easy && j >= p.gate_keep) && (b < 0 || kept_pw[w * p.K + j] > kept_pw[w * p.K + (uint)b])) b = (int)j;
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
    uint n_u = 0u;
    for (uint r = 0u; r < p.W * p.K && !aborted; r++) {
      if (!keep_m[r]) continue;
      const int e = kept_pk[r];
      int u = exp_to_u[e];
      if (u < 0) {
        u = (int)n_u++;
        exp_to_u[e] = u;
        u_exp[u] = e;
        u_cnt[u] = 0u;
        u_rank[u] = p.K;
      }
      u_cnt[u]++;
      u_rank[u] = min(u_rank[u], r % p.K);
    }
    for (uint u = 0u; u < n_u; u++)
      if ((p.prog_fine == 0u || u_rank[u] < p.prog_fine) && ((uint)slots[u_exp[u]] & SLOT_COARSE)) aborted = 1u;
    if (aborted) {
      *(device uint*)st = p.layer + 1u;
      for (uint b = 0u; b < 8u; b++) { ind[b * 4u] = 0u; ind[b * 4u + 1u] = 1u; ind[b * 4u + 2u] = 1u; }
      return;
    }
    {  // the picks computed (-1: left out), the released weights, the released picks
      device float* pw_out = (device float*)(picked + p.W * p.K);
      device int* rel_out = picked + 2u * p.W * p.K;
      for (uint r = 0u; r < p.W * p.K; r++) {
        picked[r] = keep_m[r] ? kept_pk[r] : -1;
        const float wr = kept_pw[r] * p.route_scale;
        ow[r] = keep_m[r] ? wr : 0.0f;
        pw_out[r] = wr;
        rel_out[r] = kept_pk[r];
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

    uint n1 = 0u, n2 = 0u, c1 = 0u, c2 = 0u;  // full-tier jobs from the tables' fronts, coarse ones from their ends
    for (uint u = 0u; u < n_u; u++) {
      const ulong base = (ulong)((uint)slots[u_exp[u]] & ~SLOT_COARSE) * p.rec_bytes;
      const bool coarse = p.prog_fine > 0u && u_rank[u] >= p.prog_fine;
      const uint cnt = u_cnt[u];
      const ulong mo = (ulong)u_base[u] * 4u;
      const bool b1 = (p.W == 1u || cnt == 1u);
      uint jx;
      if (b1) jx = coarse ? p.max_u - ++c1 : n1++;
      else jx = coarse ? p.max_u2 - ++c2 : n2++;
      const uint gi = (b1 ? p.g_j0 : p.g2_j0) + jx, di = (b1 ? p.d_j0 : p.d2_j0) + jx;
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
      if (p.trailer != NOMAP) {  // (store.cpp nv_gmul)
        device const float* t = (device const float*)(slab + base + p.trailer);
        jobs[gi].pad0 = jobs[gi].pad1 = as_type<uint>(t[2] > 0.0f ? t[0] / t[2] : 0.0f);
        jobs[di].pad0 = as_type<uint>(t[3] > 0.0f ? t[1] / t[3] : 0.0f);
      }
    }
    ind[0u] = n1 * p.r_tr_g1; ind[4u] = n2 * p.r_tr_g2; ind[8u] = n1 * p.r_tr_d1; ind[12u] = n2 * p.r_tr_d2;
    ind[16u] = c1 * p.r_tr_g1; ind[20u] = c2 * p.r_tr_g2; ind[24u] = c1 * p.r_tr_d1; ind[28u] = c2 * p.r_tr_d2;
    for (uint b = 0u; b < 8u; b++) { ind[b * 4u + 1u] = 1u; ind[b * 4u + 2u] = 1u; }
  }
}

// QSA attention of a decode step or verify pass (n positions from pos), Flash::qsa_kv / pool_key / qsa_select / qsa_head in
// fp32. The caches and the query keep the CPU path's fp16 storage (a query is rounded to half before its scores, as there);
// the rotary cosines and sines are the CPU's (tables: Metal's are not accurate at a long context's angles). A position's
// values do not depend on n. pj: per position [q | gate] per head, k, v, the indexer's queries and raw key.
struct QsaP {
  uint n, NQ, NKV, HD, rot2, IXH, IXD, ldp;
  uint budget, ratio, pos, b0, sc_ld, sel_ld; float eps, scale;
  float ixs; uint part_ld;  // parts per position in the table of them
  ulong pj, rope, brope, q_h, ixq, sc, sel, out, part, qn, kn, ixqn, ixkn;
};
inline float qsa_rot(float a, float b, float cs, float sn, bool hi) { return hi ? fma(b, cs, a * sn) : fma(a, cs, -(b * sn)); }

// one vector per threadgroup: the query heads (to q_h, half), the key heads (K and V into the cache), the indexer's query
// heads (to ixq), its raw key (into the cache)
kernel void qsa_prep_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant QsaP& p [[buffer(2)]],
                       device half* ixk [[buffer(3)]], device half* K0 [[buffer(4)]], device half* K1 [[buffer(5)]],
                       device half* K2 [[buffer(6)]], device half* K3 [[buffer(7)]], device half* V0 [[buffer(8)]],
                       device half* V1 [[buffer(9)]], device half* V2 [[buffer(10)]], device half* V3 [[buffer(11)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float red[4];
  const uint i = tg.y, at = p.pos + i, nqk = p.NQ + p.NKV;
  device const float* pj = (device const float*)(st + p.pj) + (ulong)i * p.ldp;
  device const float* ix = pj + 2u * (p.NQ + p.NKV) * p.HD;
  if (tg.x == nqk + p.IXH) {
    device const float* raw = ix + p.IXH * p.IXD;
    for (uint e = tid; e < p.IXD; e += 128u) ixk[(ulong)at * p.IXD + e] = half(raw[e]);
    return;
  }
  const bool is_q = tg.x < p.NQ, is_k = !is_q && tg.x < nqk;
  const uint h = is_q ? tg.x : is_k ? tg.x - p.NQ : tg.x - nqk, D = is_q || is_k ? p.HD : p.IXD;
  device const float* x = is_q ? pj + 2u * h * p.HD : is_k ? pj + (2u * p.NQ + h) * p.HD : ix + h * p.IXD;
  device const float* w = (device const float*)(cbuf + (is_q ? p.qn : is_k ? p.kn : p.ixqn));
  float ss = 0.0f;
  for (uint e = tid; e < D; e += 128u) ss = fma(x[e], x[e], ss);
  ss = simd_sum(ss);
  if (ln == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = 1.0f / sqrt((red[0] + red[1] + red[2] + red[3]) / float(D) + p.eps);
  device const float* cs = (device const float*)(st + p.rope) + (ulong)i * 2u * p.rot2;
  device half* qo = (device half*)(st + p.q_h) + ((ulong)i * p.NQ + h) * p.HD;
  device float* io = (device float*)(st + p.ixq) + ((ulong)i * p.IXH + h) * p.IXD;
  device half* ko = (h == 0u ? K0 : h == 1u ? K1 : h == 2u ? K2 : K3) + (ulong)at * p.HD;
  device half* vo = (h == 0u ? V0 : h == 1u ? V1 : h == 2u ? V2 : V3) + (ulong)at * p.HD;
  device const float* v = pj + (2u * p.NQ + p.NKV + h) * p.HD;
  for (uint e = tid; e < D; e += 128u) {
    float y = x[e] * r * w[e];
    if (e < 2u * p.rot2) {
      const bool hi = e >= p.rot2;
      const uint a = hi ? e - p.rot2 : e, o = hi ? a : e + p.rot2;
      const float z = x[o] * r * w[o];
      y = qsa_rot(hi ? z : y, hi ? y : z, cs[a], cs[p.rot2 + a], hi);
    }
    if (is_q) qo[e] = half(y);
    else if (is_k) { ko[e] = half(y); vo[e] = half(v[e]); }
    else io[e] = y;
  }
}

// the pooled key of each block the pass completes: the mean of its raw keys, normed, rotated at the block's first position
kernel void qsa_pool_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant QsaP& p [[buffer(2)]],
                       device const half* ixk [[buffer(3)]], device float* ixp [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float m[1024];
  threadgroup float red[4];
  const uint b = p.b0 + tg;
  float ss = 0.0f;
  for (uint e = tid; e < p.IXD; e += 128u) {
    float s = 0.0f;
    for (uint r = 0u; r < p.ratio; r++) s += float(ixk[((ulong)b * p.ratio + r) * p.IXD + e]);
    s /= float(p.ratio);
    m[e] = s;
    ss = fma(s, s, ss);
  }
  ss = simd_sum(ss);
  if (ln == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = 1.0f / sqrt((red[0] + red[1] + red[2] + red[3]) / float(p.IXD) + p.eps);
  device const float* w = (device const float*)(cbuf + p.ixkn);
  device const float* cs = (device const float*)(st + p.brope) + (ulong)tg * 2u * p.rot2;
  device float* o = ixp + (ulong)b * p.IXD;
  for (uint e = tid; e < p.IXD; e += 128u) {
    float y = m[e] * r * w[e];
    if (e < 2u * p.rot2) {
      const bool hi = e >= p.rot2;
      const uint a = hi ? e - p.rot2 : e, t = hi ? a : e + p.rot2;
      const float z = m[t] * r * w[t];
      y = qsa_rot(hi ? z : y, hi ? y : z, cs[a], cs[p.rot2 + a], hi);
    }
    o[e] = y;
  }
}

// block scores: a simdgroup per block, 32 blocks per threadgroup
kernel void qsa_score_k(device uchar* st [[buffer(0)]], constant QsaP& p [[buffer(1)]], device const float* ixp [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  const uint i = tg.y, visible = p.pos + i + 1u, complete = visible / p.ratio;
  if (visible <= p.budget) return;
  device const float* q = (device const float*)(st + p.ixq) + (ulong)i * p.IXH * p.IXD;
  device float* sc = (device float*)(st + p.sc) + (ulong)i * p.sc_ld;
  for (uint b = tg.x * 32u + sg; b < min(complete, tg.x * 32u + 32u); b += 4u) {
    device const float* pb = ixp + (ulong)b * p.IXD;
    float s = 0.0f;
    for (uint h = 0u; h < p.IXH; h++) {
      float a = 0.0f;
      for (uint e = ln * 4u; e < p.IXD; e += 128u)
        a += dot(*(device const float4*)(q + h * p.IXD + e), *(device const float4*)(pb + e));
      s += max(simd_sum(a), 0.0f);
    }
    if (ln == 0u) sc[b] = s * p.ixs;
  }
}

// the attended keys of a position past the budget: the top budget / ratio blocks (ties: the earlier), ascending, then the
// incomplete tail. Scores are >= 0, so their bits order them: the kb-th largest by bisection over the bits, exactly.
kernel void qsa_select_k(device uchar* st [[buffer(0)]], constant QsaP& p [[buffer(1)]], uint i [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  const uint visible = p.pos + i + 1u, complete = visible / p.ratio;
  if (visible <= p.budget) return;
  threadgroup uint red[2][4];
  threadgroup uint gt[128], eq[128], at[128];
  const uint kb = min(p.budget / p.ratio, complete), cs = (complete + 127u) / 128u;
  const uint b0 = min(complete, tid * cs), b1 = min(complete, b0 + cs);
  device const uint* sc = (device const uint*)(st + p.sc) + (ulong)i * p.sc_ld;
  device uint* sel = (device uint*)(st + p.sel) + (ulong)i * p.sel_ld;
  uint lo = 0u;
  for (uint k = 0u; k < 31u; k++) {
    const uint cand = lo | (1u << (30u - k));
    uint c = 0u;
    for (uint b = b0; b < b1; b++) c += sc[b] >= cand ? 1u : 0u;
    c = simd_sum(c);
    if (ln == 0u) red[k & 1u][sg] = c;  // (two rows: the other threads may still read the last step's)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (red[k & 1u][0] + red[k & 1u][1] + red[k & 1u][2] + red[k & 1u][3] >= kb) lo = cand;
  }
  uint g = 0u, e = 0u;
  for (uint b = b0; b < b1; b++) { g += sc[b] > lo ? 1u : 0u; e += sc[b] == lo ? 1u : 0u; }
  gt[tid] = g, eq[tid] = e;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint tot = 0u, o = 0u;
    for (uint t = 0u; t < 128u; t++) tot += gt[t];
    uint left = kb - tot;  // of the blocks at the threshold, the earliest
    for (uint t = 0u; t < 128u; t++) {
      eq[t] = min(eq[t], left);
      left -= eq[t];
      at[t] = o;
      o += gt[t] + eq[t];
    }
    for (uint j = complete * p.ratio; j < visible; j++) sel[kb * p.ratio + j - complete * p.ratio] = j;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint o = at[tid], left = eq[tid];
  for (uint b = b0; b < b1; b++) {
    bool take = sc[b] > lo;
    if (sc[b] == lo && left > 0u) take = true, left--;
    if (!take) continue;
    for (uint r = 0u; r < p.ratio; r++) sel[o * p.ratio + r] = b * p.ratio + r;
    o++;
  }
}

// The heads: a threadgroup per (up to KQB query heads of one key head, QSA_PART of the position's keys), 32 keys at a time in
// 8 x 8 products as qa does, but in fp32 throughout (its probabilities are halves), the softmax online: the part's maximum,
// the sum and the values relative to it. A position with one part is finished here (divided by the sum, times sigmoid(gate));
// the parts of a longer one go to p.part [KQB (max, sum), KQB x KQD values] and qsa_merge_k joins them. The split is the
// position's own, so its bits do not depend on the pass.
constant uint KQD [[function_constant(2)]];  // head width (a multiple of 32, at most 256)
constant uint KQB [[function_constant(3)]];  // query heads per threadgroup: 8 or 16
constant uint QSA_PART = 256;
inline uint qsa_nkeys(constant QsaP& p, uint i) {
  const uint visible = p.pos + i + 1u, complete = visible / p.ratio;
  return visible <= p.budget ? visible : min(p.budget / p.ratio, complete) * p.ratio + visible - complete * p.ratio;
}
kernel void qsa_attn_k(device uchar* st [[buffer(0)]], constant QsaP& p [[buffer(1)]], device const half* K0 [[buffer(4)]],
                       device const half* K1 [[buffer(5)]], device const half* K2 [[buffer(6)]], device const half* K3 [[buffer(7)]],
                       device const half* V0 [[buffer(8)]], device const half* V1 [[buffer(9)]], device const half* V2 [[buffer(10)]],
                       device const half* V3 [[buffer(11)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint ln [[thread_index_in_simdgroup]]) {
  constexpr uint KC = 32u, NT = 128u;
  const uint i = tg.y, nk = qsa_nkeys(p, i), np = (nk + QSA_PART - 1u) / QSA_PART;
  if (*(device const uint*)st != 0u || tg.z >= np) return;
  threadgroup half4 Qs[16 * 64];   // the query heads (rows past the last: 0)
  threadgroup half4 KV[KC * 64];   // the keys of the 32, then their values; at the end the output rows (fp32)
  threadgroup float Ss[16 * KC];   // scores, then probabilities relative to the maximum
  threadgroup float Dg[2 * 64];    // the rows' rescale factors as two 8 x 8 diagonals
  threadgroup float mrow[16], lrow[16];
  const uint D = KQD, D4 = KQD / 4u, RB = KQB / 8u, CB = KQD / 32u;  // row blocks; 8-column blocks per simdgroup
  const uint G = p.NQ / p.NKV, nb = (G + KQB - 1u) / KQB, j = tg.x / nb, h0 = (tg.x % nb) * KQB, nh = min(KQB, G - h0), qh = j * G + h0;
  const bool dense = p.pos + i + 1u <= p.budget;
  const uint k0 = tg.z * QSA_PART, k1 = min(nk, k0 + QSA_PART);
  device const uint* sel = (device const uint*)(st + p.sel) + (ulong)i * p.sel_ld;
  device const half4* K = (device const half4*)(j == 0u ? K0 : j == 1u ? K1 : j == 2u ? K2 : K3);
  device const half4* V = (device const half4*)(j == 0u ? V0 : j == 1u ? V1 : j == 2u ? V2 : V3);
  device const half4* qp = (device const half4*)((device const half*)(st + p.q_h) + ((ulong)i * p.NQ + qh) * D);
  for (uint e = tid; e < KQB * D4; e += NT) Qs[e] = e / D4 < nh ? qp[e] : half4(0.0h);
  if (tid < 16u) mrow[tid] = -1e30f, lrow[tid] = 0.0f;
  threadgroup half* Q1 = (threadgroup half*)Qs;
  threadgroup half* X1 = (threadgroup half*)KV;
  simdgroup_float8x8 O[2][8];  // the rows x this simdgroup's quarter of the columns
#pragma unroll
  for (uint a = 0u; a < 2u; a++)
#pragma unroll
    for (uint b = 0u; b < 8u; b++) O[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint c0 = k0; c0 < k1; c0 += KC) {
    const uint nc = min(KC, k1 - c0);
    for (uint e = tid; e < KC * D4; e += NT) {
      const uint r = c0 + min(e / D4, nc - 1u);
      KV[e] = K[(ulong)(dense ? r : sel[r]) * D4 + e % D4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint a = 0u; a < RB; a++) {  // simdgroup sg: the keys [8 sg, 8 sg + 8)
      simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint k8 = 0u; k8 < D; k8 += 8u) {
        simdgroup_half8x8 A, B;
        simdgroup_load(A, Q1 + a * 8u * D + k8, D);
        simdgroup_load(B, X1 + 8u * sg * D + k8, D, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(S, A, B, S);
      }
      simdgroup_store(S, Ss + a * 8u * KC + 8u * sg, KC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint a = 0u; a < KQB / 4u; a++) {  // rows [KQB / 4 sg, + KQB / 4), a key per lane
      const uint r = sg * (KQB / 4u) + a;
      const float x = Ss[r * KC + ln] * p.scale, m0 = mrow[r], mx = max(m0, simd_max(ln < nc ? x : -1e30f)), corr = exp(m0 - mx);
      const float e = ln < nc ? exp(x - mx) : 0.0f, l = simd_sum(e);
      Ss[r * KC + ln] = e;
      simdgroup_barrier(mem_flags::mem_threadgroup);  // (every lane has read mrow[r])
      if (ln == 0u) mrow[r] = mx, lrow[r] = fma(lrow[r], corr, l);
      if (ln < 8u) Dg[(r / 8u) * 64u + (r % 8u) * 8u + ln] = ln == r % 8u ? corr : 0.0f;
    }
    for (uint e = tid; e < KC * D4; e += NT) {
      const uint r = c0 + min(e / D4, nc - 1u);
      KV[e] = V[(ulong)(dense ? r : sel[r]) * D4 + e % D4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint a = 0u; a < RB; a++) {
      simdgroup_float8x8 S;
      simdgroup_load(S, Dg + 64u * a, 8);
#pragma unroll
      for (uint b = 0u; b < CB; b++) simdgroup_multiply(O[a][b], S, O[a][b]);
    }
#pragma unroll
    for (uint k8 = 0u; k8 < KC; k8 += 8u)
#pragma unroll
      for (uint a = 0u; a < RB; a++) {
        simdgroup_float8x8 P;
        simdgroup_load(P, Ss + a * 8u * KC + k8, KC);
#pragma unroll
        for (uint b = 0u; b < CB; b++) {
          simdgroup_half8x8 X;
          simdgroup_load(X, X1 + k8 * D + 8u * (CB * sg + b), D);
          simdgroup_multiply_accumulate(O[a][b], P, X, O[a][b]);
        }
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* Y = (threadgroup float*)KV;
#pragma unroll
  for (uint a = 0u; a < RB; a++)
#pragma unroll
    for (uint b = 0u; b < CB; b++) simdgroup_store(O[a][b], Y + a * 8u * D + 8u * (CB * sg + b), D);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (np > 1u) {
    device float* o = (device float*)(st + p.part) + (((ulong)i * p.NKV * nb + tg.x) * p.part_ld + tg.z) * (KQB * (D + 2u));
    if (tid < KQB) o[2u * tid] = mrow[tid], o[2u * tid + 1u] = lrow[tid];
    for (uint e = tid; e < KQB * D4; e += NT) *(device float4*)(o + 2u * KQB + 4u * e) = ((threadgroup float4*)Y)[e];
    return;
  }
  device const float* gate = (device const float*)(st + p.pj) + (ulong)i * p.ldp + (2u * qh + 1u) * D;
  device half4* out = (device half4*)((device half*)(st + p.out) + ((ulong)i * p.NQ + qh) * D);
  for (uint e = tid; e < nh * D4; e += NT) {
    const uint r = e / D4;
    const float4 gv = *(device const float4*)(gate + 2u * r * D + 4u * (e % D4));
    out[e] = half4(((threadgroup float4*)Y)[e] / lrow[r] / (1.0f + exp(-gv)));
  }
}

// the parts of a position joined: 128 threads per (query heads of a threadgroup above, position)
kernel void qsa_merge_k(device uchar* st [[buffer(0)]], constant QsaP& p [[buffer(1)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  const uint i = tg.y, np = (qsa_nkeys(p, i) + QSA_PART - 1u) / QSA_PART;
  if (*(device const uint*)st != 0u || np < 2u) return;
  const uint D = KQD, D4 = KQD / 4u, G = p.NQ / p.NKV, nb = (G + KQB - 1u) / KQB, j = tg.x / nb, h0 = (tg.x % nb) * KQB;
  const uint nh = min(KQB, G - h0), qh = j * G + h0, sz = KQB * (D + 2u);
  device const float* t = (device const float*)(st + p.part) + ((ulong)i * p.NKV * nb + tg.x) * p.part_ld * sz;
  device const float* gate = (device const float*)(st + p.pj) + (ulong)i * p.ldp + (2u * qh + 1u) * D;
  device half4* out = (device half4*)((device half*)(st + p.out) + ((ulong)i * p.NQ + qh) * D);
  const uint per = 128u / KQB, r = tid / per;  // the thread's row
  if (r >= nh) return;
  float mx = -1e30f, z = 0.0f;
  for (uint q = 0u; q < np; q++) mx = max(mx, t[q * sz + 2u * r]);
  for (uint q = 0u; q < np; q++) z += t[q * sz + 2u * r + 1u] * exp(t[q * sz + 2u * r] - mx);
  for (uint c = tid % per; c < D4; c += per) {
    float4 o = float4(0.0f);
    for (uint q = 0u; q < np; q++)
      o = fma(*(device const float4*)(t + q * sz + 2u * KQB + r * D + 4u * c), float4(exp(t[q * sz + 2u * r] - mx)), o);
    const float4 gv = *(device const float4*)(gate + 2u * r * D + 4u * c);
    out[r * D4 + c] = half4(o / z / (1.0f + exp(-gv)));
  }
}

struct DFTapCopyP { uint n, H, src_stride, n_tap, ti; ulong src_f, dst_f; };
kernel void df_tap_copy_k(device uchar* st [[buffer(0)]], constant DFTapCopyP& p [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
  const uint k = g.x, w = g.y;
  if (k >= p.H || w >= p.n) return;
  device const float* s = (device const float*)(st + p.src_f) + (ulong)w * p.src_stride;
  device float* d = (device float*)(st + p.dst_f) + ((ulong)w * p.n_tap + p.ti) * p.H;
  d[k] = s[k];
}

// The output head's rows reduced on the GPU (GpuHalf::head_argmax_n), one threadgroup per position q: the argmax of its VO logits
// (the first on ties; the softcap is monotone, so before it), then 1 / sum exp(lg - max) over the capped ones. The precise tanh:
// the fast one is not to be trusted far beyond the cap. No logit above -FLT_MAX: the id stays 0xFFFFFFFF (the caller rejects it)
struct HeadArgP { uint VO, ld, conf; float cap; ulong y, id, cf; };
kernel void head_argmax_k(device uchar* st [[buffer(0)]], constant HeadArgP& p [[buffer(1)]], uint q [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint ns [[simdgroups_per_threadgroup]]) {
  threadgroup float mv[32], zv[32];  // per simdgroup (at most 1,024 threads)
  threadgroup uint mi[32];
  device const float* y = (device const float*)(st + p.y) + (ulong)q * p.ld;
  float v = -FLT_MAX;
  uint id = 0xFFFFFFFFu;
  for (uint r = tid; r < p.VO; r += nt)
    if (y[r] > v) v = y[r], id = r;
  const float sm = simd_max(v);
  const uint si = simd_min(v == sm ? id : 0xFFFFFFFFu);
  if (simd_is_first()) mv[sg] = sm, mi[sg] = si;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float top = mv[0];
  uint best = mi[0];
  for (uint s = 1u; s < ns; s++)
    if (mv[s] > top || (mv[s] == top && mi[s] < best)) top = mv[s], best = mi[s];
  if (tid == 0u) ((device uint*)(st + p.id))[q] = best;
  if (p.conf == 0u) return;
  const float cap = p.cap;
  if (cap > 0.f) top = cap * precise::tanh(top / cap);
  float z = 0.f;
  for (uint r = tid; r < p.VO; r += nt) z += exp(min((cap > 0.f ? cap * precise::tanh(y[r] / cap) : y[r]) - top, 0.f));
  z = simd_sum(z);
  if (simd_is_first()) zv[sg] = z;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0u) return;
  z = 0.f;
  for (uint s = 0u; s < ns; s++) z += zv[s];
  ((device float*)(st + p.cf))[q] = 1.f / z;
}

// Inkling's block (src/models/inkling2_loop): fp32 throughout, as its CPU path; a position's values do not depend on the pass's
// other positions. i: the position. Offsets into st, or (weights) cbuf.

// rms norms of n x m vectors of H values, x at i ldxi + j ldxj, y at i ldyi + j ldyj, the weights (w, NOMAP: none) at j ldw
struct InkNormP { uint n, m, H, ldxi, ldxj, ldyi, ldyj, ldw; float eps; uint pad; ulong x, w, yf, yh; };
kernel void ink_norm_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant InkNormP& p [[buffer(2)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float red[4];
  const uint j = tg.x, i = tg.y;
  const ulong o = (ulong)i * p.ldyi + (ulong)j * p.ldyj;
  device const float* x = (device const float*)(st + p.x) + (ulong)i * p.ldxi + (ulong)j * p.ldxj;
  float ss = 0.0f;
  for (uint e = tid; e < p.H; e += 128u) ss = fma(x[e], x[e], ss);
  ss = simd_sum(ss);
  if (ln == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = 1.0f / sqrt((red[0] + red[1] + red[2] + red[3]) / float(p.H) + p.eps);
  for (uint e = tid; e < p.H; e += 128u) {
    float v = x[e] * r;
    if (p.w != NOMAP) v *= ((device const float*)(cbuf + p.w))[(ulong)j * p.ldw + e];
    if (p.yf != NOMAP) ((device float*)(st + p.yf))[o + e] = v;
    if (p.yh != NOMAP) ((device half*)(st + p.yh))[o + e] = half(v);
  }
}

// depth attention: y[i][j] = the ns <= 16 sources of position i weighted by softmax(source . query j / sqrt(H))
struct InkDepthP { uint n, Q, H, ns, ld, pad; ulong src, q, y; };
kernel void ink_depth_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant InkDepthP& p [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float red[4 * 16];
  const uint j = tg.x, i = tg.y;
  device const float* src = (device const float*)(st + p.src) + (ulong)i * p.ld;
  device const float* q = (device const float*)(cbuf + p.q) + (ulong)j * p.H;
  device float* y = (device float*)(st + p.y) + ((ulong)i * p.Q + j) * p.H;
  for (uint s = 0u; s < p.ns; s++) {
    float d = 0.0f;
    for (uint e = tid; e < p.H; e += 128u) d = fma(src[s * p.H + e], q[e], d);
    d = simd_sum(d);
    if (ln == 0u) red[sg * 16u + s] = d;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = 1.0f / sqrt(float(p.H));
  float w[16], mx = -INFINITY, z = 0.0f;
  for (uint s = 0u; s < p.ns; s++) {
    w[s] = (red[s] + red[16u + s] + red[32u + s] + red[48u + s]) * scale;
    mx = max(mx, w[s]);
  }
  for (uint s = 0u; s < p.ns; s++) { w[s] = exp(w[s] - mx); z += w[s]; }
  for (uint s = 0u; s < p.ns; s++) w[s] /= z;
  for (uint e = tid; e < p.H; e += 128u) {
    float t = 0.0f;
    for (uint s = 0u; s < p.ns; s++) t = fma(w[s], src[s * p.H + e], t);
    y[e] = t;
  }
}

// message gates' combination: y[i][j] = (1 - tanh(f)) hs + tanh(g) msg, f and g [m][n][H]
struct InkGateP { uint n, m, H, ldhi, ldhj, ldmi, ldmj, pad; ulong hs, mg, f, g, y; };
kernel void ink_gate_k(device uchar* st [[buffer(0)]], constant InkGateP& p [[buffer(1)]], uint3 at [[thread_position_in_grid]]) {
  if (*(device const uint*)st != 0u) return;
  const uint e = at.x, j = at.y, i = at.z;
  const ulong fo = ((ulong)j * p.n + i) * p.H + e;
  const float hs = ((device const float*)(st + p.hs))[(ulong)i * p.ldhi + (ulong)j * p.ldhj + e];
  const float mg = ((device const float*)(st + p.mg))[(ulong)i * p.ldmi + (ulong)j * p.ldmj + e];
  const float f = tanh(clamp(((device const float*)(st + p.f))[fo], -20.0f, 20.0f));  // (fast math's tanh overflows)
  const float g = tanh(clamp(((device const float*)(st + p.g))[fo], -20.0f, 20.0f));
  ((device float*)(st + p.y))[((ulong)i * p.m + j) * p.H + e] = (1.0f - f) * hs + g * mg;
}

// short convolution of channel ch over the pass's positions behind the state [SC - 1][C] (oldest first): the value at
// position t (t < 0: from the state)
inline float ink_hist(device const float* x, device const float* si, uint C, uint SC, int t, uint ch) {
  return t >= 0 ? x[(ulong)t * C + ch] : si[(ulong)(int(SC) - 1 + t) * C + ch];
}
// y = (sum_k w[ch][k] window[k] + x) / sqrt(SC + 1), + add; the state after the last position to so (not si; y not x)
struct InkConvP { uint n, C, SC, pad; ulong x, w, si, so, add, y; };
kernel void ink_sconv_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant InkConvP& p [[buffer(2)]],
                        uint2 at [[thread_position_in_grid]]) {
  if (*(device const uint*)st != 0u) return;
  const uint ch = at.x, i = at.y, R = p.SC - 1u;
  device const float* x = (device const float*)(st + p.x);
  device const float* si = (device const float*)(st + p.si);
  device const float* w = (device const float*)(cbuf + p.w) + (ulong)ch * p.SC;
  const float xc = x[(ulong)i * p.C + ch];
  float t = w[R] * xc;
  for (uint k = 0u; k < R; k++) t += w[k] * ink_hist(x, si, p.C, p.SC, int(i + k) - int(R), ch);
  float y = (t + xc) * (1.0f / sqrt(float(p.SC + 1u)));
  if (p.add != NOMAP) y += ((device const float*)(st + p.add))[(ulong)i * p.C + ch];
  ((device float*)(st + p.y))[(ulong)i * p.C + ch] = y;
  if (i + 1u == p.n)
    for (uint k = 0u; k < R; k++) ((device float*)(st + p.so))[(ulong)k * p.C + ch] = ink_hist(x, si, p.C, p.SC, int(p.n + k) - int(R), ch);
}

// The attention of n positions from pos: keys in a ring of cap slots (win > 0: the last win positions) or all earlier ones.
// ink_prep_k: a threadgroup per query head (its q and r clipped, x tau) and per key head (k and v convolved, clipped / normed,
// stored as halves at the position's slot). ink_attn_k: a threadgroup per (key head, position, INK_PART of its keys): the
// scores of the key head's G <= 4 query heads with the learned relative bias, their maximum, the sum and the values relative
// to it. ink_merge_k: the parts joined with the sink (a key without a value), x sigmoid(gate), to halves.
struct InkAttnP {
  uint n, NH, NKV, HD, DREL, REXT, SC, win, cap, pos, part_ld, dyn;
  float eps, qkclip, relclip, scale;
  float tau[8];
  ulong q, k, v, r, g, sink, dk, dv, kw, vw, qclip, rclip, rel, ksi, vsi, kso, vso, qf, rf, part, out;
};
constant uint INK_PART = 256;
#define INK_KV(T) T K0 [[buffer(4)]], T K1 [[buffer(5)]], T K2 [[buffer(6)]], T K3 [[buffer(7)]], T K4 [[buffer(8)]], T K5 [[buffer(9)]], \
                  T K6 [[buffer(10)]], T K7 [[buffer(11)]], T V0 [[buffer(12)]], T V1 [[buffer(13)]], T V2 [[buffer(14)]],                 \
                  T V3 [[buffer(15)]], T V4 [[buffer(16)]], T V5 [[buffer(17)]], T V6 [[buffer(18)]], T V7 [[buffer(19)]]
#define INK_SEL(A, j) ((j) == 0u ? A##0 : (j) == 1u ? A##1 : (j) == 2u ? A##2 : (j) == 3u ? A##3 : (j) == 4u ? A##4 : (j) == 5u ? A##5 : (j) == 6u ? A##6 : A##7)
inline uint ink_slot(constant InkAttnP& p, uint t) { return p.win ? t % p.cap : t; }
inline uint ink_t0(constant InkAttnP& p, uint i) { return p.win && p.pos + i + 1u > p.win ? p.pos + i + 1u - p.win : 0u; }

kernel void ink_prep_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant InkAttnP& p [[buffer(2)]],
                       INK_KV(device half*), uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float2 red[4];
  const uint i = tg.y, HD = p.HD;
  float2 ss = float2(0.0f);
  if (tg.x < p.NH) {
    const uint h = tg.x, D = p.DREL;
    device const float* q = (device const float*)(st + p.q) + ((ulong)i * p.NH + h) * HD;
    device const float* r = (device const float*)(st + p.r) + ((ulong)i * p.NH + h) * D;
    device const float* qc = (device const float*)(cbuf + p.qclip) + h * HD;
    device const float* rc = (device const float*)(cbuf + p.rclip) + h * D;
    for (uint e = tid; e < HD; e += 128u) { const float a = q[e] * qc[e]; ss.x = fma(a, a, ss.x); }
    for (uint e = tid; e < D; e += 128u) { const float a = r[e] * rc[e]; ss.y = fma(a, a, ss.y); }
    ss = simd_sum(ss);
    if (ln == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 f = min(float2(p.qkclip, p.relclip) / (sqrt(red[0] + red[1] + red[2] + red[3]) + 1e-6f), 1.0f) * p.tau[i];
    device float* qo = (device float*)(st + p.qf) + ((ulong)i * p.NH + h) * HD;
    device float* ro = (device float*)(st + p.rf) + ((ulong)i * p.NH + h) * D;
    for (uint e = tid; e < HD; e += 128u) qo[e] = q[e] * qc[e] * f.x;
    for (uint e = tid; e < D; e += 128u) ro[e] = r[e] * rc[e] * f.y;
    return;
  }
  const uint j = tg.x - p.NH, C = p.NKV * HD, SC = p.SC;
  device const float* xs[2] = {(device const float*)(st + p.k), (device const float*)(st + p.v)};
  device const float* si[2] = {(device const float*)(st + p.ksi), (device const float*)(st + p.vsi)};
  device const float* sw[2] = {(device const float*)(cbuf + p.kw), (device const float*)(cbuf + p.vw)};
  device const float* dy[2] = {(device const float*)(st + p.dk) + ((ulong)i * p.NKV + j) * SC, (device const float*)(st + p.dv) + ((ulong)i * p.NKV + j) * SC};
  device float* so[2] = {(device float*)(st + p.kso), (device float*)(st + p.vso)};
  const float inv = 1.0f / sqrt(float(p.dyn ? 2u * SC + 1u : SC + 1u));
  float2 y[2] = {float2(0.0f), float2(0.0f)};  // (HD <= 256: at most two channels a thread)
  for (uint e = tid, a = 0u; e < HD; e += 128u, a++) {
    const uint ch = j * HD + e;
    for (uint b = 0u; b < 2u; b++) {
      float t = 0.0f;
      for (uint lag = 0u; lag < SC; lag++)
        t += (p.dyn ? sw[b][(ulong)lag * C + ch] + dy[b][lag] : sw[b][(ulong)ch * SC + SC - 1u - lag]) * ink_hist(xs[b], si[b], C, SC, int(i) - int(lag), ch);
      y[a][b] = (t + xs[b][(ulong)i * C + ch]) * inv;
      if (i + 1u == p.n)
        for (uint k = 0u; k + 1u < SC; k++) so[b][(ulong)k * C + ch] = ink_hist(xs[b], si[b], C, SC, int(p.n + k + 1u) - int(SC), ch);
    }
    ss = fma(y[a], y[a], ss);
  }
  ss = simd_sum(ss);
  if (ln == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float2 tot = red[0] + red[1] + red[2] + red[3];
  const float2 f = float2(min(p.qkclip / (sqrt(tot.x) + 1e-6f), 1.0f), 1.0f / sqrt(tot.y / float(HD) + p.eps));
  const ulong at = (ulong)ink_slot(p, p.pos + i) * HD;
  device half* K = INK_SEL(K, j);
  device half* V = INK_SEL(V, j);
  for (uint e = tid, a = 0u; e < HD; e += 128u, a++) {
    K[at + e] = half(y[a].x * f.x);
    V[at + e] = half(y[a].y * f.y);
  }
}

kernel void ink_attn_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant InkAttnP& p [[buffer(2)]],
                       INK_KV(device const half*), uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  const uint j = tg.x, i = tg.y, T = p.pos + i + 1u, k0 = ink_t0(p, i) + tg.z * INK_PART;
  if (*(device const uint*)st != 0u || k0 >= T) return;
  threadgroup float4 Q[4 * 64];      // the query heads
  threadgroup float S[4 * INK_PART];  // scores, then probabilities relative to the maximum
  threadgroup float4 O[4][4 * 64];    // [simdgroup] the values over its quarter of the keys
  threadgroup float4 red[4];
  const uint G = p.NH / p.NKV, D4 = p.HD / 4u, nc = min(INK_PART, T - k0);
  const uint s0 = ink_slot(p, k0), wrap = p.win ? p.cap - s0 : INK_PART;  // key k0 + k at slot s0 + k, from k = wrap on - cap
  device const float4* qf = (device const float4*)((device const float*)(st + p.qf) + ((ulong)i * p.NH + j * G) * p.HD);
  device const float* rf = (device const float*)(st + p.rf) + ((ulong)i * p.NH + j * G) * p.DREL;
  device const float* rel = (device const float*)(cbuf + p.rel);
  device const half4* K = (device const half4*)INK_SEL(K, j);
  device const half4* V = (device const half4*)INK_SEL(V, j);
  for (uint e = tid; e < G * D4; e += 128u) Q[e] = qf[e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 mx = float4(-INFINITY);
  for (uint k = tid; k < nc; k += 128u) {
    device const half4* kr = K + (ulong)(s0 + k - (k >= wrap ? p.cap : 0u)) * D4;
    const uint d = T - 1u - (k0 + k);
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint a = 0u; a < D4; a++) {
      const float4 kv = float4(kr[a]);
      for (uint h = 0u; h < G; h++) s[h] += dot(kv, Q[h * D4 + a]);
    }
    for (uint h = 0u; h < G; h++) {
      float b = 0.0f;
      if (d < p.REXT)
        for (uint c = 0u; c < p.DREL; c++) b = fma(rf[h * p.DREL + c], rel[c * p.REXT + d], b);
      s[h] = s[h] * p.scale + b;
      S[h * INK_PART + k] = s[h];
      mx[h] = max(mx[h], s[h]);
    }
  }
  mx = simd_max(mx);
  if (ln == 0u) red[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = max(max(red[0], red[1]), max(red[2], red[3]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 l = float4(0.0f);
  for (uint k = tid; k < nc; k += 128u)
    for (uint h = 0u; h < G; h++) {
      const float e = exp(S[h * INK_PART + k] - mx[h]);
      S[h * INK_PART + k] = e;
      l[h] += e;
    }
  l = simd_sum(l);
  if (ln == 0u) red[sg] = l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  l = red[0] + red[1] + red[2] + red[3];
  const uint c0 = sg * (INK_PART / 4u), c1 = min(nc, c0 + INK_PART / 4u);
  for (uint a = ln; a < D4; a += 32u) {
    float4 acc[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    for (uint k = c0; k < c1; k++) {
      const float4 v = float4(V[(ulong)(s0 + k - (k >= wrap ? p.cap : 0u)) * D4 + a]);
      for (uint h = 0u; h < G; h++) acc[h] = fma(float4(S[h * INK_PART + k]), v, acc[h]);
    }
    for (uint h = 0u; h < G; h++) O[sg][h * D4 + a] = acc[h];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint ld = D4 + 1u;  // a head's part: its values, then (maximum, sum)
  device float4* o = (device float4*)(st + p.part) + (ulong)(((ulong)i * p.NH + j * G) * p.part_ld) * ld;
  for (uint e = tid; e < G * D4; e += 128u) o[((ulong)(e / D4) * p.part_ld + tg.z) * ld + e % D4] = O[0][e] + O[1][e] + O[2][e] + O[3][e];
  if (tid < G) o[((ulong)tid * p.part_ld + tg.z) * ld + D4] = float4(mx[tid], l[tid], 0.0f, 0.0f);
}

kernel void ink_merge_k(device uchar* st [[buffer(0)]], constant InkAttnP& p [[buffer(1)]], uint3 at [[thread_position_in_grid]]) {
  if (*(device const uint*)st != 0u) return;
  const uint a = at.x, h = at.y, i = at.z, D4 = p.HD / 4u, ld = D4 + 1u;
  const uint np = (p.pos + i + 1u - ink_t0(p, i) + INK_PART - 1u) / INK_PART;
  device const float4* t = (device const float4*)(st + p.part) + ((ulong)i * p.NH + h) * p.part_ld * ld;
  const float sink = ((device const float*)(st + p.sink))[(ulong)i * p.NH + h];
  float mx = sink;
  for (uint z = 0u; z < np; z++) mx = max(mx, t[z * ld + D4].x);
  float s = exp(sink - mx);
  float4 o = float4(0.0f);
  for (uint z = 0u; z < np; z++) {
    const float f = exp(t[z * ld + D4].x - mx);
    s = fma(t[z * ld + D4].y, f, s);
    o = fma(t[z * ld + a], float4(f), o);
  }
  const float4 g = ((device const float4*)(st + p.g))[((ulong)i * p.NH + h) * D4 + a];
  ((device half4*)(st + p.out))[((ulong)i * p.NH + h) * D4 + a] = half4(o / s / (1.0f + exp(-g)));
}

// DeepSeek-V4.1's layer (src/models/deepseek_v41) in fp32, as its CPU path; the caches keep that path's fp16 storage. A
// position's values do not depend on the pass's other positions. i: the position.

// The hyper-connection between two blocks, H values by 128 per threadgroup. post: the mixes from the block's projection z [24]
// of the normed streams (Flash::hc_finish: the next pre [4], post [4], comb [4][4] after p.iters Sinkhorn steps), then the
// streams h [4][H] = comb^T h + post blk. pre: the next block's raw input x = pre . h and the chunk's sums of squares of h and
// x (part). ds_norm_k: the streams over their joint rms (nh, half: the next z's input) and the block's normed input.
struct DsMixP {
  uint n, H, post, pre; float eps, hc_eps; uint iters, pad;
  ulong h, blk, z, prew, part, x, w, nh, xf, xh;
  float scale[4]; float base[24];
};
kernel void ds_mix_k(device uchar* st [[buffer(0)]], constant DsMixP& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float M[24];  // the next pre, post, comb
  threadgroup float2 red[4];
  const uint i = tg.y, H = p.H, k = tg.x * 128u + tid;
  device float* pw = (device float*)(st + p.prew) + i * 4u;
  if (tid == 0u) {
    if (p.post) {
      device const float* z = (device const float*)(st + p.z) + i * 24u;
      float c[16];
      for (uint a = 0u; a < 4u; a++) {
        M[a] = 1.0f / (1.0f + exp(-(z[a] * p.scale[0] + p.base[a]))) + p.hc_eps;
        M[4u + a] = 2.0f / (1.0f + exp(-(z[4u + a] * p.scale[1] + p.base[4u + a])));
        float mx = -INFINITY, s = 0.0f;
        for (uint b = 0u; b < 4u; b++) c[4u * a + b] = z[8u + 4u * a + b] * p.scale[2] + p.base[8u + 4u * a + b], mx = max(mx, c[4u * a + b]);
        for (uint b = 0u; b < 4u; b++) s += (c[4u * a + b] = exp(c[4u * a + b] - mx));
        for (uint b = 0u; b < 4u; b++) c[4u * a + b] = c[4u * a + b] / s + p.hc_eps;
      }
      for (uint it = 0u; it < p.iters; it++) {
        if (it)
          for (uint a = 0u; a < 4u; a++) {
            float s = p.hc_eps;
            for (uint b = 0u; b < 4u; b++) s += c[4u * a + b];
            for (uint b = 0u; b < 4u; b++) c[4u * a + b] /= s;
          }
        for (uint b = 0u; b < 4u; b++) {
          float s = p.hc_eps;
          for (uint a = 0u; a < 4u; a++) s += c[4u * a + b];
          for (uint a = 0u; a < 4u; a++) c[4u * a + b] /= s;
        }
      }
      for (uint q = 0u; q < 16u; q++) M[8u + q] = c[q];
      if (tg.x == 0u)
        for (uint a = 0u; a < 4u; a++) pw[a] = M[a];
    } else {
      for (uint a = 0u; a < 4u; a++) M[a] = pw[a];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 ss = float2(0.0f);
  if (k < H) {
    device float* h = (device float*)(st + p.h) + (ulong)i * 4u * H + k;
    float4 s = float4(h[0], h[H], h[2u * H], h[3u * H]);
    if (p.post) {
      const float x = ((device const float*)(st + p.blk))[(ulong)i * H + k];
      float4 o;
      for (uint b = 0u; b < 4u; b++) o[b] = fma(M[4u + b], x, dot(float4(M[8u + b], M[12u + b], M[16u + b], M[20u + b]), s));
      for (uint b = 0u; b < 4u; b++) h[b * H] = o[b];
      s = o;
    }
    if (p.pre) {
      const float x = dot(float4(M[0], M[1], M[2], M[3]), s);
      ((device float*)(st + p.x))[(ulong)i * H + k] = x;
      ss = float2(dot(s, s), x * x);
    }
  }
  if (!p.pre) return;
  ss = simd_sum(ss);
  if (ln == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) ((device float2*)(st + p.part))[i * ((H + 127u) / 128u) + tg.x] = red[0] + red[1] + red[2] + red[3];
}

kernel void ds_norm_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant DsMixP& p [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  const uint i = tg.y, H = p.H, k = tg.x * 128u + tid, np = (H + 127u) / 128u;
  device const float2* part = (device const float2*)(st + p.part) + i * np;
  float2 s = float2(0.0f);
  for (uint q = ln; q < np; q += 32u) s += part[q];
  s = simd_sum(s);
  if (k >= H) return;
  const float2 r = 1.0f / sqrt(s / float2(float(4u * H), float(H)) + p.eps);
  if (p.nh != NOMAP) {
    device const float* h = (device const float*)(st + p.h) + (ulong)i * 4u * H + k;
    device half* o = (device half*)(st + p.nh) + (ulong)i * 4u * H + k;
    for (uint b = 0u; b < 4u; b++) o[b * H] = half(h[b * H] * r.x);
  }
  const ulong at = (ulong)i * H + k;
  const float x = ((device const float*)(st + p.x))[at] * r.y * ((device const float*)(cbuf + p.w))[k];
  if (p.xf != NOMAP) ((device float*)(st + p.xf))[at] = x;
  if (p.xh != NOMAP) ((device half*)(st + p.xh))[at] = half(x);
}

// the gated Engram value into stream a (Flash::engram_gate): kv [n][5 H] its projection, w [4 H] the products of the q and k weights
struct DsEngramP { uint n, H; float eps; uint pad; ulong h, kv, w; };
kernel void ds_engram_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant DsEngramP& p [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float3 red[4];
  const uint a = tg.x, i = tg.y, H = p.H;
  device float* h = (device float*)(st + p.h) + ((ulong)i * 4u + a) * H;
  device const float* kv = (device const float*)(st + p.kv) + (ulong)i * 5u * H;
  device const float* w = (device const float*)(cbuf + p.w) + a * H;
  float3 s = float3(0.0f);
  for (uint e = tid; e < H; e += 128u) {
    const float q = h[e], k = kv[a * H + e];
    s += float3(q * q, k * k, q * w[e] * k);
  }
  s = simd_sum(s);
  if (ln == 0u) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  s = red[0] + red[1] + red[2] + red[3];
  const float d = s.z / sqrt(s.x / float(H) + p.eps) / sqrt(s.y / float(H) + p.eps) / sqrt(float(H));
  const float m = sqrt(max(fabs(d), 1e-6f)), g = 1.0f / (1.0f + exp(d < 0.0f ? m : -m));
  for (uint e = tid; e < H; e += 128u) h[e] = fma(g, kv[4u * H + e], h[e]);
}

// The attention (Flash::attn_core): keys that are their own values, of width D, one set for every query head: the last
// `window` positions' and the pooled groups the last index layer selected. The cache C is position-major: slot `o` of position
// t at t stride + o. ds_prep_k: a threadgroup per vector: q and the index queries rotated in place, the key normed, rotated
// and stored with the raw compressor row and gate. ds_pool_k, ds_group_k: the groups the pass completes. ds_score_k, ds_bmax_k,
// ds_select_k: an index layer's choice. ds_attn_k: the heads, by 4 query heads and DS_PART keys; ds_merge_k: the parts joined
// with the sink (a key without a value), rotated back, to halves in wo_a's group order [OG][n][NH D / OG].
struct DsAttnP {
  uint n, NH, D, rot2, OG, window, ratio, pos;
  uint src, cmode, IH, ID, topk, blocks, block, b0;  // cmode (index layers): 0 all groups, 1 chooses the candidate blocks, 2 within them
  uint sc_ld, cand_ld, part_ld, stride, o_kv, o_ckv, o_gate, o_c;
  uint o_ik, bs_ld; float eps, scale, ixs; uint pad;
  ulong q, kv, ckv, gate, iq, iw, rope, grope, sel, nsel, cand, sc, bs, gf, gh, gk, part, out, kn, cn, ikn, sink;
};
constant uint DS_PART = 256;
inline float ds_rot(float x, float t, float cs, float sn, bool odd) { return odd ? fma(x, cs, t * sn) : fma(x, cs, -(t * sn)); }

kernel void ds_prep_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant DsAttnP& p [[buffer(2)]],
                      device half* C [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  const uint i = tg.y, D = p.D;
  device const float* cs = (device const float*)(st + p.rope) + (ulong)i * 2u * p.rot2;
  device const float* sn = cs + p.rot2;
  if (tg.x != 0u) {
    const uint v = tg.x - 1u;
    const bool ix = v >= p.NH;
    const uint W = ix ? p.ID : D;
    device float* x = (device float*)(st + (ix ? p.iq : p.q)) + ((ulong)i * (ix ? p.IH : p.NH) + (ix ? v - p.NH : v)) * W + (W - 2u * p.rot2);
    for (uint e = tid; e < p.rot2; e += 128u) {
      const float u = x[2u * e], w = x[2u * e + 1u];
      x[2u * e] = ds_rot(u, w, cs[e], sn[e], false);
      x[2u * e + 1u] = ds_rot(w, u, cs[e], sn[e], true);
    }
    return;
  }
  threadgroup float red[4];
  device const float* x = (device const float*)(st + p.kv) + i * D;
  device const float* w = (device const float*)(cbuf + p.kn);
  float ss = 0.0f;
  for (uint e = tid; e < D; e += 128u) ss = fma(x[e], x[e], ss);
  ss = simd_sum(ss);
  if (ln == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = 1.0f / sqrt((red[0] + red[1] + red[2] + red[3]) / float(D) + p.eps);
  device half* c = C + (ulong)(p.pos + i) * p.stride;
  const uint r0 = D - 2u * p.rot2;
  for (uint e = tid; e < D; e += 128u) {
    float y = x[e] * r * w[e];
    if (e >= r0) {
      const uint f = e - r0, o = r0 + (f ^ 1u);
      y = ds_rot(y, x[o] * r * w[o], cs[f / 2u], sn[f / 2u], (f & 1u) != 0u);
    }
    c[p.o_kv + e] = half(y);
  }
  if (!p.src) return;
  const bool open = (p.pos + i + 1u) % p.ratio != 0u;  // (its group is not complete: zeros in the group's slots)
  device const float* ck = (device const float*)(st + p.ckv) + i * D;
  device const float* gt = (device const float*)(st + p.gate) + i * D;
  for (uint e = tid; e < D; e += 128u) {
    if (p.ratio > 1u) c[p.o_ckv + e] = half(ck[e]), c[p.o_gate + e] = half(gt[e]);
    if (open) c[p.o_c + e] = 0.0h;
  }
  if (open)
    for (uint e = tid; e < p.ID; e += 128u) c[p.o_ik + e] = 0.0h;
}

// group b0 + g: its rows weighted per value by the softmax of their gates, normed (gf; gh: half, its index key's input)
kernel void ds_pool_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant DsAttnP& p [[buffer(2)]],
                      device const half* C [[buffer(4)]], uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float red[4];
  const uint D = p.D, t0 = (p.b0 + g) * p.ratio;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ss = 0.0f;  // (D <= 512)
  for (uint e = tid, a = 0u; e < D; e += 128u, a++) {
    if (p.ratio > 1u) {
      device const half* c = C + (ulong)t0 * p.stride + e;
      float mx = -INFINITY, z = 0.0f;
      for (uint t = 0u; t < p.ratio; t++) mx = max(mx, float(c[(ulong)t * p.stride + p.o_gate]));
      for (uint t = 0u; t < p.ratio; t++) {
        const float w = exp(float(c[(ulong)t * p.stride + p.o_gate]) - mx);
        z += w;
        v[a] = fma(w, float(c[(ulong)t * p.stride + p.o_ckv]), v[a]);
      }
      v[a] /= z;
    } else {
      v[a] = ((device const float*)(st + p.ckv))[(t0 - p.pos) * D + e];
    }
    ss = fma(v[a], v[a], ss);
  }
  ss = simd_sum(ss);
  if (ln == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = 1.0f / sqrt((red[0] + red[1] + red[2] + red[3]) / float(D) + p.eps);
  device const float* w = (device const float*)(cbuf + p.cn);
  for (uint e = tid, a = 0u; e < D; e += 128u, a++) {
    const float y = v[a] * r * w[e];
    ((device float*)(st + p.gf))[g * D + e] = y;
    ((device half*)(st + p.gh))[g * D + e] = half(y);
  }
}

// ... and stored at the group's last position, rotated at its first, with its index key (gk: the projection of gh)
kernel void ds_group_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant DsAttnP& p [[buffer(2)]],
                       device half* C [[buffer(4)]], uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup float red[4];
  device const float* k = (device const float*)(st + p.gk) + g * p.ID;
  device const float* f = (device const float*)(st + p.gf) + g * p.D;
  device const float* w = (device const float*)(cbuf + p.ikn);
  device const float* cs = (device const float*)(st + p.grope) + g * 2u * p.rot2;
  device const float* sn = cs + p.rot2;
  float ss = 0.0f;
  for (uint e = tid; e < p.ID; e += 128u) ss = fma(k[e], k[e], ss);
  ss = simd_sum(ss);
  if (ln == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = 1.0f / sqrt((red[0] + red[1] + red[2] + red[3]) / float(p.ID) + p.eps);
  device half* c = C + (ulong)((p.b0 + g + 1u) * p.ratio - 1u) * p.stride;
  const uint i0 = p.ID - 2u * p.rot2, c0 = p.D - 2u * p.rot2;
  for (uint e = tid; e < p.ID; e += 128u) {
    float y = k[e] * r * w[e];
    if (e >= i0) {
      const uint a = e - i0, o = i0 + (a ^ 1u);
      y = ds_rot(y, k[o] * r * w[o], cs[a / 2u], sn[a / 2u], (a & 1u) != 0u);
    }
    c[p.o_ik + e] = half(y);
  }
  for (uint e = tid; e < p.D; e += 128u) {
    float y = f[e];
    if (e >= c0) {
      const uint a = e - c0;
      y = ds_rot(y, f[c0 + (a ^ 1u)], cs[a / 2u], sn[a / 2u], (a & 1u) != 0u);
    }
    c[p.o_c + e] = half(y);
  }
}

// the groups' scores as integers of the same order (0: left out by the candidate blocks), a simdgroup per group
kernel void ds_score_k(device uchar* st [[buffer(0)]], constant DsAttnP& p [[buffer(2)]], device const half* C [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  const uint i = tg.y, N = (p.pos + i + 1u) / p.ratio;
  device const float* q = (device const float*)(st + p.iq) + (ulong)i * p.IH * p.ID;
  device const float* w = (device const float*)(st + p.iw) + i * p.IH;
  device const uint* cand = (device const uint*)(st + p.cand) + (ulong)i * p.cand_ld;
  device uint* sc = (device uint*)(st + p.sc) + (ulong)i * p.sc_ld;
  for (uint t = tg.x * 32u + sg; t < min(N, tg.x * 32u + 32u); t += 4u) {
    if (p.cmode == 2u && cand[t / p.block] == 0u) {
      if (ln == 0u) sc[t] = 0u;
      continue;
    }
    device const half* k = C + (ulong)((t + 1u) * p.ratio - 1u) * p.stride + p.o_ik;
    float v = 0.0f;
    for (uint h = 0u; h < p.IH; h++) {
      float a = 0.0f;
      for (uint e = ln * 4u; e < p.ID; e += 128u) a += dot(*(device const float4*)(q + h * p.ID + e), float4(*(device const half4*)(k + e)));
      v += max(simd_sum(a), 0.0f) * w[h];
    }
    const uint b = as_type<uint>(v * p.ixs);
    if (ln == 0u) sc[t] = (b << 1u) == 0u ? 0x80000000u : (b >> 31u) ? ~b : b | 0x80000000u;
  }
}

// a candidate block's score: its groups' largest; the last block is always chosen
kernel void ds_bmax_k(device uchar* st [[buffer(0)]], constant DsAttnP& p [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  if (*(device const uint*)st != 0u) return;
  const uint b = at.x, i = at.y, N = (p.pos + i + 1u) / p.ratio;
  if (b * p.block >= N) return;
  device const uint* sc = (device const uint*)(st + p.sc) + (ulong)i * p.sc_ld;
  uint m = (b + 1u) * p.block >= N ? 0xFFFFFFFFu : 0u;
  for (uint t = b * p.block; t < min(N, (b + 1u) * p.block); t++) m = max(m, sc[t]);
  ((device uint*)(st + p.bs))[(ulong)i * p.bs_ld + b] = m;
}

// the largest of a position's scores (ties: the earlier; 0: never), found by bisection over their bits. mode 1: the `blocks`
// candidate blocks, as flags; mode 0: the topk groups, ascending, and their number
kernel void ds_select_k(device uchar* st [[buffer(0)]], constant DsAttnP& p [[buffer(2)]], constant uint& mode [[buffer(3)]],
                        uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  threadgroup uint red[2][4];
  threadgroup uint gt[128], eq[128], at[128];
  const uint N = (p.pos + i + 1u) / p.ratio, cnt = mode ? (N + p.block - 1u) / p.block : N, per = (cnt + 127u) / 128u;
  const uint b0 = min(cnt, tid * per), b1 = min(cnt, b0 + per);
  device const uint* sc = mode ? (device const uint*)(st + p.bs) + (ulong)i * p.bs_ld : (device const uint*)(st + p.sc) + (ulong)i * p.sc_ld;
  device uint* sel = (device uint*)(st + p.sel) + (ulong)i * p.topk;
  device uint* cand = (device uint*)(st + p.cand) + (ulong)i * p.cand_ld;
  uint kb = 0u, lo = 0u;
  for (uint k = 0u; k <= 32u; k++) {  // (k = 0: how many there are)
    const uint c0 = k ? lo | (1u << (32u - k)) : 1u;
    uint c = 0u;
    for (uint b = b0; b < b1; b++) c += sc[b] >= c0 ? 1u : 0u;
    c = simd_sum(c);
    if (ln == 0u) red[k & 1u][sg] = c;  // (two rows: the other threads may still read the last step's)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    c = red[k & 1u][0] + red[k & 1u][1] + red[k & 1u][2] + red[k & 1u][3];
    if (k == 0u) kb = min(mode ? p.blocks : p.topk, c);
    else if (c >= kb) lo = c0;
  }
  uint g = 0u, e = 0u;
  for (uint b = b0; b < b1; b++) g += sc[b] > lo ? 1u : 0u, e += sc[b] == lo ? 1u : 0u;
  gt[tid] = g, eq[tid] = e;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint tot = 0u, o = 0u;
    for (uint t = 0u; t < 128u; t++) tot += gt[t];
    uint left = kb - tot;  // of those at the threshold, the earliest
    for (uint t = 0u; t < 128u; t++) {
      eq[t] = min(eq[t], left);
      left -= eq[t];
      at[t] = o;
      o += gt[t] + eq[t];
    }
    if (!mode) ((device uint*)(st + p.nsel))[i] = kb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint o = at[tid], left = eq[tid];
  for (uint b = b0; b < b1; b++) {
    bool take = sc[b] > lo;
    if (sc[b] == lo && left > 0u) take = true, left--;
    if (mode) cand[b] = take ? 1u : 0u;
    else if (take) sel[o++] = b;
  }
  if (mode)
    for (uint b = cnt + tid; b < p.cand_ld; b += 128u) cand[b] = 0u;
}

// key k of a position with T visible ones: its kw window keys, then the selected groups
inline device const half4* ds_key(constant DsAttnP& p, device const half* C, device const uint* sel, uint kw, uint T, uint k) {
  return (device const half4*)(C + (k < kw ? (ulong)(T - kw + k) * p.stride + p.o_kv : (ulong)((sel[k - kw] + 1u) * p.ratio - 1u) * p.stride + p.o_c));
}
kernel void ds_attn_k(device uchar* st [[buffer(0)]], constant DsAttnP& p [[buffer(2)]], device const half* C [[buffer(4)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
  if (*(device const uint*)st != 0u) return;
  const uint i = tg.y, T = p.pos + i + 1u, kw = min(p.window, T), k0 = tg.z * DS_PART;
  const uint nk = kw + (p.ratio ? ((device const uint*)(st + p.nsel))[i] : 0u);
  if (k0 >= nk) return;
  threadgroup float4 Q[4 * 128];      // the query heads
  threadgroup float S[4 * DS_PART];   // scores, then probabilities relative to the maximum
  threadgroup float4 O[4 * 128];      // [head][column][share of the keys]
  threadgroup float4 red[4];
  const uint D4 = p.D / 4u, h0 = tg.x * 4u, nh = min(4u, p.NH - h0), nc = min(DS_PART, nk - k0);
  device const uint* sel = (device const uint*)(st + p.sel) + (ulong)i * p.topk;
  device const float4* q = (device const float4*)((device const float*)(st + p.q) + ((ulong)i * p.NH + h0) * p.D);
  for (uint e = tid; e < 4u * D4; e += 128u) Q[e] = e / D4 < nh ? q[e] : float4(0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 mx = float4(-INFINITY);
  for (uint k = tid; k < nc; k += 128u) {
    device const half4* kr = ds_key(p, C, sel, kw, T, k0 + k);
    float4 s = float4(0.0f);
    for (uint a = 0u; a < D4; a++) {
      const float4 v = float4(kr[a]);
      s += float4(dot(v, Q[a]), dot(v, Q[D4 + a]), dot(v, Q[2u * D4 + a]), dot(v, Q[3u * D4 + a]));
    }
    s *= p.scale;
    for (uint h = 0u; h < 4u; h++) S[h * DS_PART + k] = s[h];
    mx = max(mx, s);
  }
  mx = simd_max(mx);
  if (ln == 0u) red[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = max(max(red[0], red[1]), max(red[2], red[3]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 l = float4(0.0f);
  for (uint k = tid; k < nc; k += 128u)
    for (uint h = 0u; h < 4u; h++) l[h] += (S[h * DS_PART + k] = exp(S[h * DS_PART + k] - mx[h]));
  l = simd_sum(l);
  if (ln == 0u) red[sg] = l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  l = red[0] + red[1] + red[2] + red[3];
  const uint KP = 128u / D4, a = tid % D4, kp = tid / D4, per = (nc + KP - 1u) / KP;  // a thread: a column over its share of the keys
  if (kp < KP) {
    float4 acc[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    for (uint k = kp * per; k < min(nc, (kp + 1u) * per); k++) {
      const float4 v = float4(ds_key(p, C, sel, kw, T, k0 + k)[a]);
      for (uint h = 0u; h < 4u; h++) acc[h] = fma(float4(S[h * DS_PART + k]), v, acc[h]);
    }
    for (uint h = 0u; h < 4u; h++) O[(h * D4 + a) * KP + kp] = acc[h];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint ld = D4 + 1u;  // a head's part: its values, then (maximum, sum)
  device float4* o = (device float4*)(st + p.part) + ((ulong)i * p.NH + h0) * p.part_ld * ld;
  for (uint e = tid; e < nh * D4; e += 128u) {
    float4 v = float4(0.0f);
    for (uint c = 0u; c < KP; c++) v += O[e * KP + c];
    o[((e / D4) * p.part_ld + tg.z) * ld + e % D4] = v;
  }
  if (tid < nh) o[(tid * p.part_ld + tg.z) * ld + D4] = float4(mx[tid], l[tid], 0.0f, 0.0f);
}

kernel void ds_merge_k(device uchar* st [[buffer(0)]], device const uchar* cbuf [[buffer(1)]], constant DsAttnP& p [[buffer(2)]],
                       uint3 at [[thread_position_in_grid]]) {
  if (*(device const uint*)st != 0u) return;
  const uint a = at.x, h = at.y, i = at.z, D4 = p.D / 4u, ld = D4 + 1u;
  const uint np = (min(p.window, p.pos + i + 1u) + (p.ratio ? ((device const uint*)(st + p.nsel))[i] : 0u) + DS_PART - 1u) / DS_PART;
  device const float4* t = (device const float4*)(st + p.part) + ((ulong)i * p.NH + h) * p.part_ld * ld;
  const float sink = ((device const float*)(cbuf + p.sink))[h];
  float mx = sink;
  for (uint z = 0u; z < np; z++) mx = max(mx, t[z * ld + D4].x);
  float s = exp(sink - mx);
  float4 o = float4(0.0f);
  for (uint z = 0u; z < np; z++) {
    const float f = exp(t[z * ld + D4].x - mx);
    s = fma(t[z * ld + D4].y, f, s);
    o = fma(t[z * ld + a], float4(f), o);
  }
  o /= s;
  device const float* cs = (device const float*)(st + p.rope) + (ulong)i * 2u * p.rot2;
  const uint r0 = p.D - 2u * p.rot2;
  for (uint b = 0u; b < 4u; b += 2u) {  // (r0 is even: a pair lies in one half of o)
    const uint e = 4u * a + b;
    if (e < r0) continue;
    const float c = cs[(e - r0) / 2u], sn = -cs[p.rot2 + (e - r0) / 2u], u = o[b], v = o[b + 1u];
    o[b] = ds_rot(u, v, c, sn, false);
    o[b + 1u] = ds_rot(v, u, c, sn, true);
  }
  const uint G = p.NH / p.OG;
  ((device half4*)(st + p.out))[(((ulong)(h / G) * p.n + i) * G + h % G) * D4 + a] = half4(o);
}

)";

}  // namespace dm
