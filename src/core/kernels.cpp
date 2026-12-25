// NEON matrix-vector kernels for the store formats (see include/dmeng/kernels.h). Written for Apple M4 P-cores:
// SDOT/USDOT (dotprod, i8mm) for the integer paths, FMLAL (fp16fml) for the fp16 path.
#include "dmeng/kernels.h"

#include <arm_neon.h>

#include <cmath>
#include <cstring>

namespace dm {

static inline size_t up64(size_t n) { return (n + 63) & ~size_t(63); }

size_t xq_bytes(int K) {
  return 2 * up64(sizeof(float) * (K / XB)) + 4 * up64(K) + 2 * up64(2 * K);
}

void xq_bind(XQ& q, void* mem, int K, Prec p) {
  uint8_t* m = (uint8_t*)mem;
  q.K = K;
  q.prec = p;
  q.gsum = (float*)m; m += up64(sizeof(float) * (K / XB));
  q.d = (float*)m; m += up64(sizeof(float) * (K / XB));
  q.hp = (int8_t*)m; m += up64(K);
  q.lp = (int8_t*)m; m += up64(K);
  q.hn = (int8_t*)m; m += up64(K);
  q.ln = (int8_t*)m; m += up64(K);
  q.fp = (_Float16*)m; m += up64(2 * K);
  q.fn = (_Float16*)m;
}

// position of natural element i (0..63) in the perm order of a 64 block
static inline int perm_pos(int i) {
  int half = i & 32, j = i & 31;
  return half + ((j & 1) ? 16 + (j >> 1) : (j >> 1));
}

// The I16 block with NEON: the same values as the scalar code below (the sum in order; the max is order-free; each
// product x * id rounded once and converted with ties to even as lrintf; the fp16 conversions round to nearest even
// as the casts), the perm order by unzipping even and odd elements of each 32-element half
static void xq_block_i16(XQ& q, int b, const float* x) {
  float s = 0.f;
  for (int i = 0; i < XB; i++) s += x[i];
  q.gsum[b] = s;
  float32x4_t xv[16], m = vdupq_n_f32(0.f);
  for (int k = 0; k < 16; k++) {
    xv[k] = vld1q_f32(x + 4 * k);
    m = vmaxq_f32(m, vabsq_f32(xv[k]));
  }
  const float amax = vmaxvq_f32(m);
  _Float16 *fp = q.fp + XB * b, *fn = q.fn + XB * b;
  float16x8_t h[8];
  for (int k = 0; k < 8; k++) {
    h[k] = vcombine_f16(vcvt_f16_f32(xv[2 * k]), vcvt_f16_f32(xv[2 * k + 1]));
    vst1q_f16((float16_t*)fn + 8 * k, h[k]);
  }
  for (int half = 0; half < 2; half++) {  // 32 elements = h[4 half .. 4 half + 3]
    const float16x8_t* g = h + 4 * half;
    float16_t* o = (float16_t*)fp + 32 * half;
    vst1q_f16(o, vuzp1q_f16(g[0], g[1]));
    vst1q_f16(o + 8, vuzp1q_f16(g[2], g[3]));
    vst1q_f16(o + 16, vuzp2q_f16(g[0], g[1]));
    vst1q_f16(o + 24, vuzp2q_f16(g[2], g[3]));
  }
  const float d = amax / 32384.f, id = d > 0 ? 1.f / d : 0.f;
  q.d[b] = d;
  const int32x4_t lim = vdupq_n_s32(32384), nlim = vdupq_n_s32(-32384);
  int8x16_t hi[4], lo[4];
  for (int k = 0; k < 4; k++) {  // 16 elements
    int16x8_t v16[2];
    for (int u = 0; u < 2; u++) {
      int32x4_t a0 = vcvtnq_s32_f32(vmulq_n_f32(xv[4 * k + 2 * u], id));
      int32x4_t a1 = vcvtnq_s32_f32(vmulq_n_f32(xv[4 * k + 2 * u + 1], id));
      a0 = vmaxq_s32(vminq_s32(a0, lim), nlim);
      a1 = vmaxq_s32(vminq_s32(a1, lim), nlim);
      v16[u] = vcombine_s16(vmovn_s32(a0), vmovn_s32(a1));
    }
    int16x8_t h0 = vshrq_n_s16(vaddq_s16(v16[0], vdupq_n_s16(128)), 8), h1 = vshrq_n_s16(vaddq_s16(v16[1], vdupq_n_s16(128)), 8);
    int16x8_t l0 = vsubq_s16(v16[0], vshlq_n_s16(h0, 8)), l1 = vsubq_s16(v16[1], vshlq_n_s16(h1, 8));
    hi[k] = vcombine_s8(vmovn_s16(h0), vmovn_s16(h1));
    lo[k] = vcombine_s8(vmovn_s16(l0), vmovn_s16(l1));
  }
  int8_t *hp = q.hp + XB * b, *lp = q.lp + XB * b, *hn = q.hn + XB * b, *ln = q.ln + XB * b;
  for (int k = 0; k < 4; k++) {
    vst1q_s8(hn + 16 * k, hi[k]);
    vst1q_s8(ln + 16 * k, lo[k]);
  }
  for (int half = 0; half < 2; half++) {
    vst1q_s8(hp + 32 * half, vuzp1q_s8(hi[2 * half], hi[2 * half + 1]));
    vst1q_s8(hp + 32 * half + 16, vuzp2q_s8(hi[2 * half], hi[2 * half + 1]));
    vst1q_s8(lp + 32 * half, vuzp1q_s8(lo[2 * half], lo[2 * half + 1]));
    vst1q_s8(lp + 32 * half + 16, vuzp2q_s8(lo[2 * half], lo[2 * half + 1]));
  }
}

static void xq_block_ref(XQ& q, int b, const float* x);
void xq_block(XQ& q, int b, const float* x) {
  if (q.prec == Prec::I16) return xq_block_i16(q, b, x);
  xq_block_ref(q, b, x);
}

// the scalar definition (every precision; the I16 path above gives its values)
static void xq_block_ref(XQ& q, int b, const float* x) {
  float s = 0.f, amax = 0.f;
  for (int i = 0; i < XB; i++) {
    s += x[i];
    amax = std::fmax(amax, std::fabs(x[i]));
  }
  q.gsum[b] = s;
  int8_t *hp = q.hp + XB * b, *lp = q.lp + XB * b, *hn = q.hn + XB * b, *ln = q.ln + XB * b;
  _Float16 *fp = q.fp + XB * b, *fn = q.fn + XB * b;
  for (int i = 0; i < XB; i++) {
    _Float16 h = (_Float16)x[i];
    fn[i] = h;
    fp[perm_pos(i)] = h;
  }
  if (q.prec == Prec::I8) {
    float d = amax / 127.f, id = d > 0 ? 1.f / d : 0.f;
    q.d[b] = d;
    for (int i = 0; i < XB; i++) {
      int v = (int)std::lrintf(x[i] * id);
      v = v > 127 ? 127 : (v < -127 ? -127 : v);
      hn[i] = (int8_t)v;
      hp[perm_pos(i)] = (int8_t)v;
    }
  } else if (q.prec == Prec::I16) {
    float d = amax / 32384.f, id = d > 0 ? 1.f / d : 0.f;
    q.d[b] = d;
    for (int i = 0; i < XB; i++) {
      int v = (int)std::lrintf(x[i] * id);
      v = v > 32384 ? 32384 : (v < -32384 ? -32384 : v);
      int hi = (v + 128) >> 8, lo = v - (hi << 8);
      hn[i] = (int8_t)hi;
      ln[i] = (int8_t)lo;
      hp[perm_pos(i)] = (int8_t)hi;
      lp[perm_pos(i)] = (int8_t)lo;
    }
  } else {
    q.d[b] = 1.f;
  }
}

void xq_prep(XQ& q, const float* x) {
  for (int b = 0; b < q.K / XB; b++) xq_block(q, b, x + XB * b);
}

static inline float32x4_t f16x4_to_f32(const _Float16* p) { return vcvt_f32_f16(vld1_f16((const float16_t*)p)); }

// ------------------------------------------------------------------------------------------------ AFF4
// one 64-group of 4-bit codes (32 bytes) dotted with the perm-order int8 plane(s): int32x4 partial lanes
static inline int32x4_t dot4_i8(const uint8_t* c, const int8_t* x) {
  const uint8x16_t m = vdupq_n_u8(0x0F);
  uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
  int32x4_t a = vdupq_n_s32(0);
  a = vdotq_s32(a, vreinterpretq_s8_u8(vandq_u8(v0, m)), vld1q_s8(x));
  a = vdotq_s32(a, vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), vld1q_s8(x + 16));
  a = vdotq_s32(a, vreinterpretq_s8_u8(vandq_u8(v1, m)), vld1q_s8(x + 32));
  a = vdotq_s32(a, vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), vld1q_s8(x + 48));
  return a;
}
static inline int32x4_t dot4_i16(const uint8_t* c, const int8_t* xh, const int8_t* xl) {
  const uint8x16_t m = vdupq_n_u8(0x0F);
  uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
  int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(v0, m)), h0 = vreinterpretq_s8_u8(vshrq_n_u8(v0, 4));
  int8x16_t l1 = vreinterpretq_s8_u8(vandq_u8(v1, m)), h1 = vreinterpretq_s8_u8(vshrq_n_u8(v1, 4));
  int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
  a = vdotq_s32(a, l0, vld1q_s8(xh));
  b = vdotq_s32(b, l0, vld1q_s8(xl));
  a = vdotq_s32(a, h0, vld1q_s8(xh + 16));
  b = vdotq_s32(b, h0, vld1q_s8(xl + 16));
  a = vdotq_s32(a, l1, vld1q_s8(xh + 32));
  b = vdotq_s32(b, l1, vld1q_s8(xl + 32));
  a = vdotq_s32(a, h1, vld1q_s8(xh + 48));
  b = vdotq_s32(b, h1, vld1q_s8(xl + 48));
  return vaddq_s32(vshlq_n_s32(a, 8), b);
}
static inline float32x4_t dot4_f16(const uint8_t* c, const _Float16* x) {
  const uint8x16_t m = vdupq_n_u8(0x0F);
  uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
  uint8x16_t q[4] = {vandq_u8(v0, m), vshrq_n_u8(v0, 4), vandq_u8(v1, m), vshrq_n_u8(v1, 4)};
  float32x4_t a = vdupq_n_f32(0), b = vdupq_n_f32(0);
  for (int k = 0; k < 4; k++) {
    float16x8_t c0 = vcvtq_f16_u16(vmovl_u8(vget_low_u8(q[k])));
    float16x8_t c1 = vcvtq_f16_u16(vmovl_high_u8(q[k]));
    float16x8_t x0 = vld1q_f16((const float16_t*)x + 16 * k), x1 = vld1q_f16((const float16_t*)x + 16 * k + 8);
    a = vfmlalq_low_f16(a, c0, x0);
    b = vfmlalq_high_f16(b, c0, x0);
    a = vfmlalq_low_f16(a, c1, x1);
    b = vfmlalq_high_f16(b, c1, x1);
  }
  return vaddq_f32(a, b);
}

// I16, four rows at a time: each group's activation planes are loaded once for all 4 rows, with pairwise int32
// reduction after q=0..1 and q=2..3 to stay within NEON registers without spills. Bit-identical to mv_aff4_i16_pairs.
static void mv_aff4_i16_quads(const uint8_t* codes, const _Float16* scales, const _Float16* biases, int K, int r0, int r1,
                              const XQ& x, float* y) {
  const int NG = K / XB, rb = K / 2;
  const uint8x16_t m = vdupq_n_u8(0x0F);
  for (int r = r0; r + 3 < r1; r += 4) {
    const uint8_t* c0 = codes + (size_t)r * rb;
    const uint8_t* c1 = c0 + rb;
    const uint8_t* c2 = c1 + rb;
    const uint8_t* c3 = c2 + rb;
    const _Float16 *s0 = scales + (size_t)r * NG, *s1 = s0 + NG, *s2 = s1 + NG, *s3 = s2 + NG;
    const _Float16 *b0 = biases + (size_t)r * NG, *b1 = b0 + NG, *b2 = b1 + NG, *b3 = b2 + NG;
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (int g = 0; g < NG; g += 4) {
      int32x4_t p01[4], p23[4];
      for (int half = 0; half < 2; half++) {
        int32x4_t prev[4];
        for (int qq = 0; qq < 2; qq++) {
          const int q = half * 2 + qq;
          const int8_t* xh = x.hp + XB * (g + q);
          const int8_t* xl = x.lp + XB * (g + q);
          const int8x16_t h0 = vld1q_s8(xh), h1 = vld1q_s8(xh + 16), h2 = vld1q_s8(xh + 32), h3 = vld1q_s8(xh + 48);
          const int8x16_t l0 = vld1q_s8(xl), l1 = vld1q_s8(xl + 16), l2 = vld1q_s8(xl + 32), l3 = vld1q_s8(xl + 48);
          const uint8_t* cs[4] = {c0 + 32 * (g + q), c1 + 32 * (g + q), c2 + 32 * (g + q), c3 + 32 * (g + q)};
          for (int rr = 0; rr < 4; rr++) {
            const uint8_t* c = cs[rr];
            const uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
            const int8x16_t n0 = vreinterpretq_s8_u8(vandq_u8(v0, m)), n1 = vreinterpretq_s8_u8(vshrq_n_u8(v0, 4));
            const int8x16_t n2 = vreinterpretq_s8_u8(vandq_u8(v1, m)), n3 = vreinterpretq_s8_u8(vshrq_n_u8(v1, 4));
            int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
            a = vdotq_s32(a, n0, h0); b = vdotq_s32(b, n0, l0);
            a = vdotq_s32(a, n1, h1); b = vdotq_s32(b, n1, l1);
            a = vdotq_s32(a, n2, h2); b = vdotq_s32(b, n2, l2);
            a = vdotq_s32(a, n3, h3); b = vdotq_s32(b, n3, l3);
            int32x4_t cur = vaddq_s32(vshlq_n_s32(a, 8), b);
            if (qq == 0) prev[rr] = cur;
            else (half == 0 ? p01 : p23)[rr] = vpaddq_s32(prev[rr], cur);
          }
        }
      }
      const float32x4_t xd = vld1q_f32(x.d + g), xg = vld1q_f32(x.gsum + g);
      acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vpaddq_s32(p01[0], p23[0])), vmulq_f32(f16x4_to_f32(s0 + g), xd));
      acc0 = vfmaq_f32(acc0, f16x4_to_f32(b0 + g), xg);
      acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vpaddq_s32(p01[1], p23[1])), vmulq_f32(f16x4_to_f32(s1 + g), xd));
      acc1 = vfmaq_f32(acc1, f16x4_to_f32(b1 + g), xg);
      acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vpaddq_s32(p01[2], p23[2])), vmulq_f32(f16x4_to_f32(s2 + g), xd));
      acc2 = vfmaq_f32(acc2, f16x4_to_f32(b2 + g), xg);
      acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vpaddq_s32(p01[3], p23[3])), vmulq_f32(f16x4_to_f32(s3 + g), xd));
      acc3 = vfmaq_f32(acc3, f16x4_to_f32(b3 + g), xg);
    }
    y[r - r0] = vaddvq_f32(acc0);
    y[r + 1 - r0] = vaddvq_f32(acc1);
    y[r + 2 - r0] = vaddvq_f32(acc2);
    y[r + 3 - r0] = vaddvq_f32(acc3);
  }
}

static void mv_aff4_i8_quads(const uint8_t* codes, const _Float16* scales, const _Float16* biases, int K, int r0, int r1,
                             const XQ& x, float* y) {
  const int NG = K / XB, rb = K / 2;
  const uint8x16_t m = vdupq_n_u8(0x0F);
  for (int r = r0; r + 3 < r1; r += 4) {
    const uint8_t* c0 = codes + (size_t)r * rb;
    const uint8_t* c1 = c0 + rb;
    const uint8_t* c2 = c1 + rb;
    const uint8_t* c3 = c2 + rb;
    const _Float16 *s0 = scales + (size_t)r * NG, *s1 = s0 + NG, *s2 = s1 + NG, *s3 = s2 + NG;
    const _Float16 *b0 = biases + (size_t)r * NG, *b1 = b0 + NG, *b2 = b1 + NG, *b3 = b2 + NG;
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (int g = 0; g < NG; g += 4) {
      int32x4_t p01[4], p23[4];
      for (int half = 0; half < 2; half++) {
        int32x4_t prev[4];
        for (int qq = 0; qq < 2; qq++) {
          const int q = half * 2 + qq;
          const int8_t* xh = x.hp + XB * (g + q);
          const int8x16_t h0 = vld1q_s8(xh), h1 = vld1q_s8(xh + 16), h2 = vld1q_s8(xh + 32), h3 = vld1q_s8(xh + 48);
          const uint8_t* cs[4] = {c0 + 32 * (g + q), c1 + 32 * (g + q), c2 + 32 * (g + q), c3 + 32 * (g + q)};
          for (int rr = 0; rr < 4; rr++) {
            const uint8_t* c = cs[rr];
            const uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
            int32x4_t a = vdupq_n_s32(0);
            a = vdotq_s32(a, vreinterpretq_s8_u8(vandq_u8(v0, m)), h0);
            a = vdotq_s32(a, vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), h1);
            a = vdotq_s32(a, vreinterpretq_s8_u8(vandq_u8(v1, m)), h2);
            a = vdotq_s32(a, vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), h3);
            if (qq == 0) prev[rr] = a;
            else (half == 0 ? p01 : p23)[rr] = vpaddq_s32(prev[rr], a);
          }
        }
      }
      const float32x4_t xd = vld1q_f32(x.d + g), xg = vld1q_f32(x.gsum + g);
      acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vpaddq_s32(p01[0], p23[0])), vmulq_f32(f16x4_to_f32(s0 + g), xd));
      acc0 = vfmaq_f32(acc0, f16x4_to_f32(b0 + g), xg);
      acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vpaddq_s32(p01[1], p23[1])), vmulq_f32(f16x4_to_f32(s1 + g), xd));
      acc1 = vfmaq_f32(acc1, f16x4_to_f32(b1 + g), xg);
      acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vpaddq_s32(p01[2], p23[2])), vmulq_f32(f16x4_to_f32(s2 + g), xd));
      acc2 = vfmaq_f32(acc2, f16x4_to_f32(b2 + g), xg);
      acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vpaddq_s32(p01[3], p23[3])), vmulq_f32(f16x4_to_f32(s3 + g), xd));
      acc3 = vfmaq_f32(acc3, f16x4_to_f32(b3 + g), xg);
    }
    y[r - r0] = vaddvq_f32(acc0);
    y[r + 1 - r0] = vaddvq_f32(acc1);
    y[r + 2 - r0] = vaddvq_f32(acc2);
    y[r + 3 - r0] = vaddvq_f32(acc3);
  }
}

// I16, two rows at a time: each group's activation planes are loaded once for both rows (the single-row loop loads them
// per row: 8 of its 24 instructions per 32 code bytes). Per row the same exact int32 group totals and the same float
// operations in the same order as the single-row loop below, so the outputs are bit-identical.
static void mv_aff4_i16_pairs(const uint8_t* codes, const _Float16* scales, const _Float16* biases, int K, int r0, int r1,
                              const XQ& x, float* y) {
  const int NG = K / XB, rb = K / 2;
  const uint8x16_t m = vdupq_n_u8(0x0F);
  for (int r = r0; r + 1 < r1; r += 2) {
    const uint8_t* c0 = codes + (size_t)r * rb;
    const uint8_t* c1 = c0 + rb;
    const _Float16 *s0 = scales + (size_t)r * NG, *s1 = s0 + NG;
    const _Float16 *b0 = biases + (size_t)r * NG, *b1 = b0 + NG;
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0;
    for (int g = 0; g < NG; g += 4) {
      int32x4_t t0[4], t1[4];
      for (int q = 0; q < 4; q++) {
        const int8_t* xh = x.hp + XB * (g + q);
        const int8_t* xl = x.lp + XB * (g + q);
        const int8x16_t h0 = vld1q_s8(xh), h1 = vld1q_s8(xh + 16), h2 = vld1q_s8(xh + 32), h3 = vld1q_s8(xh + 48);
        const int8x16_t l0 = vld1q_s8(xl), l1 = vld1q_s8(xl + 16), l2 = vld1q_s8(xl + 32), l3 = vld1q_s8(xl + 48);
        for (int rr = 0; rr < 2; rr++) {
          const uint8_t* c = (rr ? c1 : c0) + 32 * (g + q);
          const uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
          const int8x16_t n0 = vreinterpretq_s8_u8(vandq_u8(v0, m)), n1 = vreinterpretq_s8_u8(vshrq_n_u8(v0, 4));
          const int8x16_t n2 = vreinterpretq_s8_u8(vandq_u8(v1, m)), n3 = vreinterpretq_s8_u8(vshrq_n_u8(v1, 4));
          int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
          a = vdotq_s32(a, n0, h0);
          b = vdotq_s32(b, n0, l0);
          a = vdotq_s32(a, n1, h1);
          b = vdotq_s32(b, n1, l1);
          a = vdotq_s32(a, n2, h2);
          b = vdotq_s32(b, n2, l2);
          a = vdotq_s32(a, n3, h3);
          b = vdotq_s32(b, n3, l3);
          (rr ? t1 : t0)[q] = vaddq_s32(vshlq_n_s32(a, 8), b);
        }
      }
      const float32x4_t xd = vld1q_f32(x.d + g), xg = vld1q_f32(x.gsum + g);
      const float32x4_t d0 = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(t0[0], t0[1]), vpaddq_s32(t0[2], t0[3])));
      acc0 = vfmaq_f32(acc0, d0, vmulq_f32(f16x4_to_f32(s0 + g), xd));
      acc0 = vfmaq_f32(acc0, f16x4_to_f32(b0 + g), xg);
      const float32x4_t d1 = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(t1[0], t1[1]), vpaddq_s32(t1[2], t1[3])));
      acc1 = vfmaq_f32(acc1, d1, vmulq_f32(f16x4_to_f32(s1 + g), xd));
      acc1 = vfmaq_f32(acc1, f16x4_to_f32(b1 + g), xg);
    }
    y[r - r0] = vaddvq_f32(acc0);
    y[r + 1 - r0] = vaddvq_f32(acc1);
  }
}

void mv_aff4(const uint8_t* codes, const _Float16* scales, const _Float16* biases, int K, int r0, int r1, const XQ& x,
             float* y) {
  const int NG = K / XB, rb = K / 2;
  if (x.prec == Prec::I16 && NG % 4 == 0) {
    if (r1 - r0 >= 4) {
      const int nq = (r1 - r0) & ~3;
      mv_aff4_i16_quads(codes, scales, biases, K, r0, r0 + nq, x, y);
      r0 += nq;
      y += nq;
    }
    if (r1 - r0 >= 2) {  // pairs of rows; an odd last row below
      const int np = (r1 - r0) & ~1;
      mv_aff4_i16_pairs(codes, scales, biases, K, r0, r0 + np, x, y);
      r0 += np;
      y += np;
    }
  } else if (x.prec == Prec::I8 && NG % 4 == 0 && r1 - r0 >= 4) {
    const int nq = (r1 - r0) & ~3;
    mv_aff4_i8_quads(codes, scales, biases, K, r0, r0 + nq, x, y);
    r0 += nq;
    y += nq;
  }
  for (int r = r0; r < r1; r++) {
    const uint8_t* c = codes + (size_t)r * rb;
    const _Float16* s = scales + (size_t)r * NG;
    const _Float16* bi = biases + (size_t)r * NG;
    float32x4_t acc = vdupq_n_f32(0);
    int g = 0;
    if (x.prec == Prec::F16) {
      for (; g + 4 <= NG; g += 4) {
        float32x4_t d0 = dot4_f16(c + 32 * g, x.fp + XB * g), d1 = dot4_f16(c + 32 * (g + 1), x.fp + XB * (g + 1));
        float32x4_t d2 = dot4_f16(c + 32 * (g + 2), x.fp + XB * (g + 2)), d3 = dot4_f16(c + 32 * (g + 3), x.fp + XB * (g + 3));
        float32x4_t dots = vpaddq_f32(vpaddq_f32(d0, d1), vpaddq_f32(d2, d3));
        acc = vfmaq_f32(acc, dots, f16x4_to_f32(s + g));
        acc = vfmaq_f32(acc, f16x4_to_f32(bi + g), vld1q_f32(x.gsum + g));
      }
      float t = vaddvq_f32(acc);
      for (; g < NG; g++) t += vaddvq_f32(dot4_f16(c + 32 * g, x.fp + XB * g)) * (float)s[g] + (float)bi[g] * x.gsum[g];
      y[r - r0] = t;
      continue;
    }
    const bool i16 = x.prec == Prec::I16;
    for (; g + 4 <= NG; g += 4) {
      int32x4_t a0, a1, a2, a3;
      if (i16) {
        a0 = dot4_i16(c + 32 * g, x.hp + XB * g, x.lp + XB * g);
        a1 = dot4_i16(c + 32 * (g + 1), x.hp + XB * (g + 1), x.lp + XB * (g + 1));
        a2 = dot4_i16(c + 32 * (g + 2), x.hp + XB * (g + 2), x.lp + XB * (g + 2));
        a3 = dot4_i16(c + 32 * (g + 3), x.hp + XB * (g + 3), x.lp + XB * (g + 3));
      } else {
        a0 = dot4_i8(c + 32 * g, x.hp + XB * g);
        a1 = dot4_i8(c + 32 * (g + 1), x.hp + XB * (g + 1));
        a2 = dot4_i8(c + 32 * (g + 2), x.hp + XB * (g + 2));
        a3 = dot4_i8(c + 32 * (g + 3), x.hp + XB * (g + 3));
      }
      float32x4_t dots = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
      acc = vfmaq_f32(acc, dots, vmulq_f32(f16x4_to_f32(s + g), vld1q_f32(x.d + g)));
      acc = vfmaq_f32(acc, f16x4_to_f32(bi + g), vld1q_f32(x.gsum + g));
    }
    float t = vaddvq_f32(acc);
    for (; g < NG; g++) {
      int32x4_t a = i16 ? dot4_i16(c + 32 * g, x.hp + XB * g, x.lp + XB * g) : dot4_i8(c + 32 * g, x.hp + XB * g);
      t += (float)vaddvq_s32(a) * (float)s[g] * x.d[g] + (float)bi[g] * x.gsum[g];
    }
    y[r - r0] = t;
  }
}

void mv_aff4_msb2(const uint8_t* codes, const _Float16* scales, const _Float16* biases, int K, int r0, int r1, const XQ& x,
                  float* y) {
  const int NG = K / XB, rb = K / 2;
  const uint8x16_t m_lo = vdupq_n_u8(0x0C), m_hi = vdupq_n_u8(0xC0);
  const float32x4_t v15 = vdupq_n_f32(1.5f);
  if (x.prec == Prec::I16 && NG % 4 == 0 && r1 - r0 >= 2) {
    const int np = (r1 - r0) & ~1;
    for (int r = r0; r < r0 + np; r += 2) {
      const uint8_t* c0 = codes + (size_t)r * rb;
      const uint8_t* c1 = c0 + rb;
      const _Float16 *s0 = scales + (size_t)r * NG, *s1 = s0 + NG;
      const _Float16 *b0 = biases + (size_t)r * NG, *b1 = b0 + NG;
      float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0;
      for (int g = 0; g < NG; g += 4) {
        int32x4_t t0[4], t1[4];
        for (int q = 0; q < 4; q++) {
          const int8_t* xh = x.hp + XB * (g + q);
          const int8_t* xl = x.lp + XB * (g + q);
          const int8x16_t h0 = vld1q_s8(xh), h1 = vld1q_s8(xh + 16), h2 = vld1q_s8(xh + 32), h3 = vld1q_s8(xh + 48);
          const int8x16_t l0 = vld1q_s8(xl), l1 = vld1q_s8(xl + 16), l2 = vld1q_s8(xl + 32), l3 = vld1q_s8(xl + 48);
          for (int rr = 0; rr < 2; rr++) {
            const uint8_t* c = (rr ? c1 : c0) + 32 * (g + q);
            const uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
            const int8x16_t n0 = vreinterpretq_s8_u8(vandq_u8(v0, m_lo));
            const int8x16_t n1 = vreinterpretq_s8_u8(vshrq_n_u8(vandq_u8(v0, m_hi), 4));
            const int8x16_t n2 = vreinterpretq_s8_u8(vandq_u8(v1, m_lo));
            const int8x16_t n3 = vreinterpretq_s8_u8(vshrq_n_u8(vandq_u8(v1, m_hi), 4));
            int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
            a = vdotq_s32(a, n0, h0); b = vdotq_s32(b, n0, l0);
            a = vdotq_s32(a, n1, h1); b = vdotq_s32(b, n1, l1);
            a = vdotq_s32(a, n2, h2); b = vdotq_s32(b, n2, l2);
            a = vdotq_s32(a, n3, h3); b = vdotq_s32(b, n3, l3);
            (rr ? t1 : t0)[q] = vaddq_s32(vshlq_n_s32(a, 8), b);
          }
        }
        const float32x4_t xd = vld1q_f32(x.d + g), xg = vld1q_f32(x.gsum + g);
        const float32x4_t sv0 = f16x4_to_f32(s0 + g), bv0 = f16x4_to_f32(b0 + g);
        const float32x4_t sv1 = f16x4_to_f32(s1 + g), bv1 = f16x4_to_f32(b1 + g);
        const float32x4_t d0 = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(t0[0], t0[1]), vpaddq_s32(t0[2], t0[3])));
        acc0 = vfmaq_f32(acc0, d0, vmulq_f32(sv0, xd));
        acc0 = vfmaq_f32(acc0, vfmaq_f32(bv0, sv0, v15), xg);
        const float32x4_t d1 = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(t1[0], t1[1]), vpaddq_s32(t1[2], t1[3])));
        acc1 = vfmaq_f32(acc1, d1, vmulq_f32(sv1, xd));
        acc1 = vfmaq_f32(acc1, vfmaq_f32(bv1, sv1, v15), xg);
      }
      y[r - r0] = vaddvq_f32(acc0);
      y[r + 1 - r0] = vaddvq_f32(acc1);
    }
    r0 += np;
    y += np;
  }
  for (int r = r0; r < r1; r++) {
    const uint8_t* c = codes + (size_t)r * rb;
    const _Float16* s = scales + (size_t)r * NG;
    const _Float16* bi = biases + (size_t)r * NG;
    float t = 0.f;
    for (int g = 0; g < NG; g++) {
      const uint8_t* cg = c + 32 * g;
      const uint8x16_t v0 = vld1q_u8(cg), v1 = vld1q_u8(cg + 16);
      const int8x16_t n0 = vreinterpretq_s8_u8(vandq_u8(v0, m_lo));
      const int8x16_t n1 = vreinterpretq_s8_u8(vshrq_n_u8(vandq_u8(v0, m_hi), 4));
      const int8x16_t n2 = vreinterpretq_s8_u8(vandq_u8(v1, m_lo));
      const int8x16_t n3 = vreinterpretq_s8_u8(vshrq_n_u8(vandq_u8(v1, m_hi), 4));
      const int8_t* xh = x.hp + XB * g;
      const int8_t* xl = x.lp + XB * g;
      int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
      a = vdotq_s32(a, n0, vld1q_s8(xh));      b = vdotq_s32(b, n0, vld1q_s8(xl));
      a = vdotq_s32(a, n1, vld1q_s8(xh + 16)); b = vdotq_s32(b, n1, vld1q_s8(xl + 16));
      a = vdotq_s32(a, n2, vld1q_s8(xh + 32)); b = vdotq_s32(b, n2, vld1q_s8(xl + 32));
      a = vdotq_s32(a, n3, vld1q_s8(xh + 48)); b = vdotq_s32(b, n3, vld1q_s8(xl + 48));
      const int32_t dot = vaddvq_s32(vaddq_s32(vshlq_n_s32(a, 8), b));
      const float sc = (float)s[g];
      t += (float)dot * sc * x.d[g] + (1.5f * sc + (float)bi[g]) * x.gsum[g];
    }
    y[r - r0] = t;
  }
}

// ------------------------------------------------------------------------------------------------ AFF8
static inline int32x4_t dot8_i8(const uint8_t* c, const int8_t* x) {
  int32x4_t a = vdupq_n_s32(0);
  for (int k = 0; k < 4; k++) a = vusdotq_s32(a, vld1q_u8(c + 16 * k), vld1q_s8(x + 16 * k));
  return a;
}
static inline int32x4_t dot8_i16(const uint8_t* c, const int8_t* xh, const int8_t* xl) {
  int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
  for (int k = 0; k < 4; k++) {
    uint8x16_t v = vld1q_u8(c + 16 * k);
    a = vusdotq_s32(a, v, vld1q_s8(xh + 16 * k));
    b = vusdotq_s32(b, v, vld1q_s8(xl + 16 * k));
  }
  return vaddq_s32(vshlq_n_s32(a, 8), b);
}
static inline float32x4_t dot8_f16(const uint8_t* c, const _Float16* x) {
  float32x4_t a = vdupq_n_f32(0), b = vdupq_n_f32(0);
  for (int k = 0; k < 4; k++) {
    uint8x16_t v = vld1q_u8(c + 16 * k);
    float16x8_t c0 = vcvtq_f16_u16(vmovl_u8(vget_low_u8(v))), c1 = vcvtq_f16_u16(vmovl_high_u8(v));
    float16x8_t x0 = vld1q_f16((const float16_t*)x + 16 * k), x1 = vld1q_f16((const float16_t*)x + 16 * k + 8);
    a = vfmlalq_low_f16(a, c0, x0);
    b = vfmlalq_high_f16(b, c0, x0);
    a = vfmlalq_low_f16(a, c1, x1);
    b = vfmlalq_high_f16(b, c1, x1);
  }
  return vaddq_f32(a, b);
}

template <bool I16>
static void mv_aff8_quads(const uint8_t* codes, const _Float16* scales, const _Float16* biases, int K, int r0, int r1,
                          const XQ& x, float* y) {
  const int NG = K / XB;
  for (int r = r0; r + 3 < r1; r += 4) {
    const uint8_t* c0 = codes + (size_t)r * K;
    const uint8_t* c1 = c0 + K;
    const uint8_t* c2 = c1 + K;
    const uint8_t* c3 = c2 + K;
    const _Float16 *s0 = scales + (size_t)r * NG, *s1 = s0 + NG, *s2 = s1 + NG, *s3 = s2 + NG;
    const _Float16 *b0 = biases + (size_t)r * NG, *b1 = b0 + NG, *b2 = b1 + NG, *b3 = b2 + NG;
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (int g = 0; g < NG; g += 4) {
      int32x4_t p01[4], p23[4];
      for (int half = 0; half < 2; half++) {
        int32x4_t prev[4];
        for (int qq = 0; qq < 2; qq++) {
          const int q = half * 2 + qq;
          const int8_t* xh = x.hn + XB * (g + q);
          const int8x16_t h0 = vld1q_s8(xh), h1 = vld1q_s8(xh + 16), h2 = vld1q_s8(xh + 32), h3 = vld1q_s8(xh + 48);
          int8x16_t l0, l1, l2, l3;
          if (I16) {
            const int8_t* xl = x.ln + XB * (g + q);
            l0 = vld1q_s8(xl); l1 = vld1q_s8(xl + 16); l2 = vld1q_s8(xl + 32); l3 = vld1q_s8(xl + 48);
          }
          const uint8_t* cs[4] = {c0 + 64 * (g + q), c1 + 64 * (g + q), c2 + 64 * (g + q), c3 + 64 * (g + q)};
          for (int rr = 0; rr < 4; rr++) {
            const uint8_t* c = cs[rr];
            int32x4_t a = vdupq_n_s32(0);
            a = vusdotq_s32(a, vld1q_u8(c), h0);
            a = vusdotq_s32(a, vld1q_u8(c + 16), h1);
            a = vusdotq_s32(a, vld1q_u8(c + 32), h2);
            a = vusdotq_s32(a, vld1q_u8(c + 48), h3);
            if (I16) {
              int32x4_t b = vdupq_n_s32(0);
              b = vusdotq_s32(b, vld1q_u8(c), l0);
              b = vusdotq_s32(b, vld1q_u8(c + 16), l1);
              b = vusdotq_s32(b, vld1q_u8(c + 32), l2);
              b = vusdotq_s32(b, vld1q_u8(c + 48), l3);
              a = vaddq_s32(vshlq_n_s32(a, 8), b);
            }
            if (qq == 0) prev[rr] = a;
            else (half == 0 ? p01 : p23)[rr] = vpaddq_s32(prev[rr], a);
          }
        }
      }
      const float32x4_t xd = vld1q_f32(x.d + g), xg = vld1q_f32(x.gsum + g);
      acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vpaddq_s32(p01[0], p23[0])), vmulq_f32(f16x4_to_f32(s0 + g), xd));
      acc0 = vfmaq_f32(acc0, f16x4_to_f32(b0 + g), xg);
      acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vpaddq_s32(p01[1], p23[1])), vmulq_f32(f16x4_to_f32(s1 + g), xd));
      acc1 = vfmaq_f32(acc1, f16x4_to_f32(b1 + g), xg);
      acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vpaddq_s32(p01[2], p23[2])), vmulq_f32(f16x4_to_f32(s2 + g), xd));
      acc2 = vfmaq_f32(acc2, f16x4_to_f32(b2 + g), xg);
      acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vpaddq_s32(p01[3], p23[3])), vmulq_f32(f16x4_to_f32(s3 + g), xd));
      acc3 = vfmaq_f32(acc3, f16x4_to_f32(b3 + g), xg);
    }
    y[r - r0] = vaddvq_f32(acc0);
    y[r + 1 - r0] = vaddvq_f32(acc1);
    y[r + 2 - r0] = vaddvq_f32(acc2);
    y[r + 3 - r0] = vaddvq_f32(acc3);
  }
}

void mv_aff8(const uint8_t* codes, const _Float16* scales, const _Float16* biases, int K, int r0, int r1, const XQ& x,
             float* y) {
  const int NG = K / XB;
  if ((x.prec == Prec::I16 || x.prec == Prec::I8) && NG % 4 == 0 && r1 - r0 >= 4) {
    const int nq = (r1 - r0) & ~3;
    if (x.prec == Prec::I16) mv_aff8_quads<true>(codes, scales, biases, K, r0, r0 + nq, x, y);
    else mv_aff8_quads<false>(codes, scales, biases, K, r0, r0 + nq, x, y);
    r0 += nq;
    y += nq;
  }
  for (int r = r0; r < r1; r++) {
    const uint8_t* c = codes + (size_t)r * K;
    const _Float16* s = scales + (size_t)r * NG;
    const _Float16* bi = biases + (size_t)r * NG;
    float32x4_t acc = vdupq_n_f32(0);
    int g = 0;
    if (x.prec == Prec::F16) {
      for (; g + 4 <= NG; g += 4) {
        float32x4_t dots = vpaddq_f32(vpaddq_f32(dot8_f16(c + 64 * g, x.fn + XB * g), dot8_f16(c + 64 * (g + 1), x.fn + XB * (g + 1))),
                                      vpaddq_f32(dot8_f16(c + 64 * (g + 2), x.fn + XB * (g + 2)), dot8_f16(c + 64 * (g + 3), x.fn + XB * (g + 3))));
        acc = vfmaq_f32(acc, dots, f16x4_to_f32(s + g));
        acc = vfmaq_f32(acc, f16x4_to_f32(bi + g), vld1q_f32(x.gsum + g));
      }
      float t = vaddvq_f32(acc);
      for (; g < NG; g++) t += vaddvq_f32(dot8_f16(c + 64 * g, x.fn + XB * g)) * (float)s[g] + (float)bi[g] * x.gsum[g];
      y[r - r0] = t;
      continue;
    }
    const bool i16 = x.prec == Prec::I16;
    for (; g + 4 <= NG; g += 4) {
      int32x4_t a0, a1, a2, a3;
      if (i16) {
        a0 = dot8_i16(c + 64 * g, x.hn + XB * g, x.ln + XB * g);
        a1 = dot8_i16(c + 64 * (g + 1), x.hn + XB * (g + 1), x.ln + XB * (g + 1));
        a2 = dot8_i16(c + 64 * (g + 2), x.hn + XB * (g + 2), x.ln + XB * (g + 2));
        a3 = dot8_i16(c + 64 * (g + 3), x.hn + XB * (g + 3), x.ln + XB * (g + 3));
      } else {
        a0 = dot8_i8(c + 64 * g, x.hn + XB * g);
        a1 = dot8_i8(c + 64 * (g + 1), x.hn + XB * (g + 1));
        a2 = dot8_i8(c + 64 * (g + 2), x.hn + XB * (g + 2));
        a3 = dot8_i8(c + 64 * (g + 3), x.hn + XB * (g + 3));
      }
      float32x4_t dots = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
      acc = vfmaq_f32(acc, dots, vmulq_f32(f16x4_to_f32(s + g), vld1q_f32(x.d + g)));
      acc = vfmaq_f32(acc, f16x4_to_f32(bi + g), vld1q_f32(x.gsum + g));
    }
    float t = vaddvq_f32(acc);
    for (; g < NG; g++) {
      int32x4_t a = i16 ? dot8_i16(c + 64 * g, x.hn + XB * g, x.ln + XB * g) : dot8_i8(c + 64 * g, x.hn + XB * g);
      t += (float)vaddvq_s32(a) * (float)s[g] * x.d[g] + (float)bi[g] * x.gsum[g];
    }
    y[r - r0] = t;
  }
}

// ------------------------------------------------------------------------------------------------ AFF8, split planes
// mv_aff8's I16 path with the code bytes rebuilt from the two nibble planes (weights.h, AFF8S; vsli / vsri): every int32
// lane, and so every float operation after it, is mv_aff8's.
static inline int32x4_t dot8s_i16(const uint8_t* h, const uint8_t* l, const int8_t* xh, const int8_t* xl) {
  const uint8x16_t h0 = vld1q_u8(h), h1 = vld1q_u8(h + 16), l0 = vld1q_u8(l), l1 = vld1q_u8(l + 16);
  const uint8x16_t v[4] = {vsliq_n_u8(l0, h0, 4), vsriq_n_u8(h0, l0, 4), vsliq_n_u8(l1, h1, 4), vsriq_n_u8(h1, l1, 4)};
  int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
  for (int k = 0; k < 4; k++) {
    a = vusdotq_s32(a, v[k], vld1q_s8(xh + 16 * k));
    b = vusdotq_s32(b, v[k], vld1q_s8(xl + 16 * k));
  }
  return vaddq_s32(vshlq_n_s32(a, 8), b);
}

void mv_aff8s_i16(const uint8_t* codes, int rows, const _Float16* scales, const _Float16* biases, int K, int r0, int r1, const XQ& x,
                  float* y) {
  const int NG = K / XB;
  const size_t half = (size_t)K / 2;
  for (int r = r0; r < r1; r++) {
    const int b0 = r & ~63, nb = rows - b0 < 64 ? rows - b0 : 64;
    const uint8_t* ch = codes + (size_t)b0 * K + (size_t)(r & 63) * half;
    const uint8_t* cl = ch + (size_t)nb * half;
    const _Float16* s = scales + (size_t)r * NG;
    const _Float16* bi = biases + (size_t)r * NG;
    float32x4_t acc = vdupq_n_f32(0);
    int g = 0;
    for (; g + 4 <= NG; g += 4) {
      int32x4_t a0 = dot8s_i16(ch + 32 * g, cl + 32 * g, x.hn + XB * g, x.ln + XB * g);
      int32x4_t a1 = dot8s_i16(ch + 32 * (g + 1), cl + 32 * (g + 1), x.hn + XB * (g + 1), x.ln + XB * (g + 1));
      int32x4_t a2 = dot8s_i16(ch + 32 * (g + 2), cl + 32 * (g + 2), x.hn + XB * (g + 2), x.ln + XB * (g + 2));
      int32x4_t a3 = dot8s_i16(ch + 32 * (g + 3), cl + 32 * (g + 3), x.hn + XB * (g + 3), x.ln + XB * (g + 3));
      float32x4_t dots = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)));
      acc = vfmaq_f32(acc, dots, vmulq_f32(f16x4_to_f32(s + g), vld1q_f32(x.d + g)));
      acc = vfmaq_f32(acc, f16x4_to_f32(bi + g), vld1q_f32(x.gsum + g));
    }
    float t = vaddvq_f32(acc);
    for (; g < NG; g++) {
      int32x4_t a = dot8s_i16(ch + 32 * g, cl + 32 * g, x.hn + XB * g, x.ln + XB * g);
      t += (float)vaddvq_s32(a) * (float)s[g] * x.d[g] + (float)bi[g] * x.gsum[g];
    }
    y[r - r0] = t;
  }
}

// ------------------------------------------------------------------------------------------------ NVFP4
// E2M1 nibble -> 2 x value as int8 (0, .5, 1, 1.5, 2, 3, 4, 6 and negatives)
static const int8_t E2M1X2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
// the coarse tier of the 2-plane store (NVFP4_MSB2 / MXFP4_MSB2): entry c = E2M1X2[e2m1_msb2(c)] = E2M1X2[(c & 0xC) | 2],
// sign and magnitude MSB kept, the low two bits at their midpoint (+-1.0, +-4.0). The low two bits of c never matter, so
// the same table serves a record unpacked from Plane 0 alone (low bits 0) and a full one
static const int8_t E2M1X2_MSB2[16] = {2, 2, 2, 2, 8, 8, 8, 8, -2, -2, -2, -2, -8, -8, -8, -8};

// E4M3 scale bytes -> float32 x 2^-8, exact: the E4M3 bits shifted into an fp16 (subnormals included). Two routes, the
// same bits for every code they are used on:
//  - S (any code): a sign-extending shift by 7 puts the sign in bits 15 and 14; bit 14 cleared (fp16 = s | eeee mmm << 7)
//  - U (K0U, sign bit clear: every scale of every real NVFP4 record): one unsigned shift by 7 (bit 14 stays 0)
// mv_nvfp4 takes U for a call only when no scale byte of its rows has the sign bit set (nv_scales_pos), so its outputs
// are the S route's bit for bit on any input (checked: tests/kernels/nv_i16_check.cpp, every code but NaN).
static inline float16x8_t e4m3h8s(int8x8_t v) {
  return vreinterpretq_f16_s16(vandq_s16(vshll_n_s8(v, 7), vdupq_n_s16((int16_t)0xBFFF)));
}
template <bool U>
static inline void e4m3x16(const uint8_t* p, float32x4_t out[4]) {  // sixteen bytes -> four float32x4
  float16x8_t a, b;
  if (U) {
    const uint8x16_t v = vld1q_u8(p);
    a = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(v), 7));
    b = vreinterpretq_f16_u16(vshll_high_n_u8(v, 7));
  } else {
    const int8x16_t v = vld1q_s8((const int8_t*)p);
    a = e4m3h8s(vget_low_s8(v));
    b = vreinterpretq_f16_s16(vandq_s16(vshll_high_n_s8(v, 7), vdupq_n_s16((int16_t)0xBFFF)));
  }
  out[0] = vcvt_f32_f16(vget_low_f16(a));
  out[1] = vcvt_high_f32_f16(a);
  out[2] = vcvt_f32_f16(vget_low_f16(b));
  out[3] = vcvt_high_f32_f16(b);
}
template <bool U>
static inline void e4m3x8(const uint8_t* p, float32x4_t out[2]) {  // eight bytes -> two float32x4
  const float16x8_t a = U ? vreinterpretq_f16_u16(vshll_n_u8(vld1_u8(p), 7)) : e4m3h8s(vld1_s8((const int8_t*)p));
  out[0] = vcvt_f32_f16(vget_low_f16(a));
  out[1] = vcvt_high_f32_f16(a);
}
template <bool U>
static inline float32x4_t e4m3x4(const uint8_t* p) {  // four bytes -> one float32x4
  uint32_t w;
  std::memcpy(&w, p, 4);
  const uint32x2_t d = vdup_n_u32(w);
  const float16x8_t a = U ? vreinterpretq_f16_u16(vshll_n_u8(vreinterpret_u8_u32(d), 7)) : e4m3h8s(vreinterpret_s8_u32(d));
  return vcvt_f32_f16(vget_low_f16(a));
}
// no byte of s[0 .. n) has its sign bit set (n: a multiple of 4; the scales of a row range are contiguous). About 1.25
// instructions per 16 scale bytes, against 2 (I16, I8 pairs) to 10 (F16, I8 single rows: the old mask route) saved
// by the U decode; it also brings the call's scale lines in ahead of the rows.
static inline bool nv_scales_pos(const uint8_t* s, size_t n) {
  uint8x16_t acc = vdupq_n_u8(0);
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    const uint8x16x4_t v = vld1q_u8_x4(s + i);
    acc = vorrq_u8(acc, vorrq_u8(vorrq_u8(v.val[0], v.val[1]), vorrq_u8(v.val[2], v.val[3])));
  }
  for (; i + 16 <= n; i += 16) acc = vorrq_u8(acc, vld1q_u8(s + i));
  uint8_t t = vmaxvq_u8(acc);
  for (; i < n; i++) t |= s[i];
  return (t & 0x80) == 0;
}

// one 64 block of NVFP4 codes (32 bytes = groups of 16: 4 per block) -> the 4 group dots
static inline float32x4_t nv_block_f16(const uint8_t* c, const _Float16* xp16, int8x16_t lut) {
  const uint8x16_t m = vdupq_n_u8(0x0F);
  uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
  int8x16_t q[4] = {vqtbl1q_s8(lut, vandq_u8(v0, m)), vqtbl1q_s8(lut, vshrq_n_u8(v0, 4)),
                    vqtbl1q_s8(lut, vandq_u8(v1, m)), vqtbl1q_s8(lut, vshrq_n_u8(v1, 4))};
  // q[0], q[1]: bytes 0-7 -> group 0, bytes 8-15 -> group 1; q[2], q[3]: groups 2, 3
  const float16_t* xp = (const float16_t*)xp16;
  float32x4_t g[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
  for (int k = 0; k < 4; k++) {
    float16x8_t c0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(q[k]))), c1 = vcvtq_f16_s16(vmovl_high_s8(q[k]));
    float16x8_t x0 = vld1q_f16(xp + 16 * k), x1 = vld1q_f16(xp + 16 * k + 8);
    int ga = (k >> 1) * 2;
    g[ga] = vfmlalq_low_f16(g[ga], c0, x0);
    g[ga] = vfmlalq_high_f16(g[ga], c0, x0);
    g[ga + 1] = vfmlalq_low_f16(g[ga + 1], c1, x1);
    g[ga + 1] = vfmlalq_high_f16(g[ga + 1], c1, x1);
  }
  return vpaddq_f32(vpaddq_f32(g[0], g[1]), vpaddq_f32(g[2], g[3]));
}
template <bool I16>
static inline int32x4_t nv_block_int(const uint8_t* c, const int8_t* xh, const int8_t* xl, int8x16_t lut) {
  const uint8x16_t m = vdupq_n_u8(0x0F);
  uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
  int8x16_t l0 = vqtbl1q_s8(lut, vandq_u8(v0, m)), h0 = vqtbl1q_s8(lut, vshrq_n_u8(v0, 4));
  int8x16_t l1 = vqtbl1q_s8(lut, vandq_u8(v1, m)), h1 = vqtbl1q_s8(lut, vshrq_n_u8(v1, 4));
  int32x4_t a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, vld1q_s8(xh)), h0, vld1q_s8(xh + 16));
  int32x4_t b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, vld1q_s8(xh + 32)), h1, vld1q_s8(xh + 48));
  if (I16) {
    int32x4_t al = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, vld1q_s8(xl)), h0, vld1q_s8(xl + 16));
    int32x4_t bl = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, vld1q_s8(xl + 32)), h1, vld1q_s8(xl + 48));
    a = vaddq_s32(vshlq_n_s32(a, 8), al);
    b = vaddq_s32(vshlq_n_s32(b, 8), bl);
  }
  return vpaddq_s32(a, b);  // [group 0, 1, 2, 3]
}

// One row at a time (F16; I8 / I16 keep it as the definition the paired kernels below reproduce bit for bit)
template <int P, bool U>  // P: 0 F16, 1 I8, 2 I16; U: the unsigned scale decode (all scales of the rows positive)
static void nv_rows(const uint8_t* codes, const uint8_t* sc, float post, int K, int r0, int r1, const XQ& x, float* y,
                    const int8_t* tab) {
  const int NB = K / XB, rb = K / 2, rs = K / 16;
  const int8x16_t lut = vld1q_s8(tab);
  for (int r = r0; r < r1; r++) {
    const uint8_t* c = codes + (size_t)r * rb;
    const uint8_t* s = sc + (size_t)r * rs;
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0;
    int b = 0;
    auto blk = [&](int bb, float32x4_t scale) -> float32x4_t {
      if (P == 0) return vmulq_f32(nv_block_f16(c + 32 * bb, x.fp + XB * bb, lut), scale);
      int32x4_t d = nv_block_int<P == 2>(c + 32 * bb, x.hp + XB * bb, x.lp + XB * bb, lut);
      return vmulq_f32(vcvtq_f32_s32(d), vmulq_n_f32(scale, x.d[bb]));
    };
    for (; b + 4 <= NB; b += 4) {  // 16 scales converted at once
      float32x4_t sv[4];
      e4m3x16<U>(s + 4 * b, sv);
      acc0 = vaddq_f32(acc0, blk(b, sv[0]));
      acc1 = vaddq_f32(acc1, blk(b + 1, sv[1]));
      acc0 = vaddq_f32(acc0, blk(b + 2, sv[2]));
      acc1 = vaddq_f32(acc1, blk(b + 3, sv[3]));
    }
    for (; b < NB; b++) acc0 = vaddq_f32(acc0, blk(b, e4m3x4<U>(s + 4 * b)));
    y[r - r0] = vaddvq_f32(vaddq_f32(acc0, acc1)) * post;
  }
}

// The I16 rows, cheaper per weight byte (the expert kernel of decode, 44 of Inkling's 48 applications): two rows at a
// time share the activation planes and block scales; the low plane's SDOTs accumulate into the high plane's sums
// shifted by 8 (integer: the same (hi << 8) + lo). Every float operation, its operands and its order are
// nv_rows<2>'s (bit-identical: checked on random records and inputs, every E4M3 scale code, K = 2304, 1152, 3072, 320,
// 192, odd row ranges).
// the 4 group dots of one 64 block, I16: the high plane's sums shifted by 8, then the low plane's SDOTs accumulated
// into them (integer: equal to (hi << 8) + lo)
static inline int32x4_t blk_i16(const uint8_t* c, const int8x16_t xh[4], const int8x16_t xl[4], int8x16_t lut) {
  const uint8x16_t m = vdupq_n_u8(0x0F);
  uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
  int8x16_t l0 = vqtbl1q_s8(lut, vandq_u8(v0, m)), h0 = vqtbl1q_s8(lut, vshrq_n_u8(v0, 4));
  int8x16_t l1 = vqtbl1q_s8(lut, vandq_u8(v1, m)), h1 = vqtbl1q_s8(lut, vshrq_n_u8(v1, 4));
  int32x4_t a = vshlq_n_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, xh[0]), h0, xh[1]), 8);
  int32x4_t b = vshlq_n_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, xh[2]), h1, xh[3]), 8);
  a = vdotq_s32(vdotq_s32(a, l0, xl[0]), h0, xl[1]);
  b = vdotq_s32(vdotq_s32(b, l1, xl[2]), h1, xl[3]);
  return vpaddq_s32(a, b);
}
// the 4 group dots of one 64 block, I8 (fast mode's :nvi8=1): one plane, 4 SDOTs (nv_block_int<false>'s integers)
static inline int32x4_t blk_i8(const uint8_t* c, const int8x16_t xh[4], int8x16_t lut) {
  const uint8x16_t m = vdupq_n_u8(0x0F);
  uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
  int8x16_t l0 = vqtbl1q_s8(lut, vandq_u8(v0, m)), h0 = vqtbl1q_s8(lut, vshrq_n_u8(v0, 4));
  int8x16_t l1 = vqtbl1q_s8(lut, vandq_u8(v1, m)), h1 = vqtbl1q_s8(lut, vshrq_n_u8(v1, 4));
  int32x4_t a = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, xh[0]), h0, xh[1]);
  int32x4_t b = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, xh[2]), h1, xh[3]);
  return vpaddq_s32(a, b);
}
// two rows at a time (I16: I16 = true; I8: false): the activation plane(s) and block scales loaded once for both; the
// float operations of nv_rows<2> / nv_rows<1> per row in their order (blocks 4i, 4i + 2 into the first sums, 4i + 1,
// 4i + 3 into the second, the rest into the first), so each row's output is theirs bit for bit
template <bool I16, bool U>
static void nv_rows2(const uint8_t* codes, const uint8_t* sc, float post, int K, int r0, int r1, const XQ& x, float* y,
                     const int8_t* tab) {
  const int NB = K / XB, rb = K / 2, rs = K / 16;
  const int8x16_t lut = vld1q_s8(tab);
  auto dots = [&](const uint8_t* c, const int8x16_t* H, const int8x16_t* L) {
    return I16 ? blk_i16(c, H, L, lut) : blk_i8(c, H, lut);
  };
  auto planes = [&](int bb, int8x16_t H[4], int8x16_t L[4]) {
    const int8_t* xh = x.hp + XB * bb;
    H[0] = vld1q_s8(xh), H[1] = vld1q_s8(xh + 16), H[2] = vld1q_s8(xh + 32), H[3] = vld1q_s8(xh + 48);
    if (I16) {
      const int8_t* xl = x.lp + XB * bb;
      L[0] = vld1q_s8(xl), L[1] = vld1q_s8(xl + 16), L[2] = vld1q_s8(xl + 32), L[3] = vld1q_s8(xl + 48);
    }
  };
  int r = r0;
  for (; r + 2 <= r1; r += 2) {
    const uint8_t* cA = codes + (size_t)r * rb;
    const uint8_t* cB = cA + rb;
    const uint8_t* sA = sc + (size_t)r * rs;
    const uint8_t* sB = sA + rs;
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, b0 = a0, b1 = a0;
    int b = 0;
    auto blk2 = [&](int bb, float32x4_t sa, float32x4_t sb, float32x4_t& accA, float32x4_t& accB) {
      int8x16_t H[4], L[4];
      planes(bb, H, L);
      const float d = x.d[bb];
      int32x4_t dA = dots(cA + 32 * bb, H, L), dB = dots(cB + 32 * bb, H, L);
      accA = vaddq_f32(accA, vmulq_f32(vcvtq_f32_s32(dA), vmulq_n_f32(sa, d)));
      accB = vaddq_f32(accB, vmulq_f32(vcvtq_f32_s32(dB), vmulq_n_f32(sb, d)));
    };
    for (const int nb4 = NB & ~3; b < nb4; b += 2) {  // scales converted 8 at a time (fewer live registers than 16)
      float32x4_t sa[2], sb[2];
      e4m3x8<U>(sA + 4 * b, sa);
      e4m3x8<U>(sB + 4 * b, sb);
      blk2(b, sa[0], sb[0], a0, b0);
      blk2(b + 1, sa[1], sb[1], a1, b1);
    }
    for (; b < NB; b++) blk2(b, e4m3x4<U>(sA + 4 * b), e4m3x4<U>(sB + 4 * b), a0, b0);
    y[r - r0] = vaddvq_f32(vaddq_f32(a0, a1)) * post;
    y[r + 1 - r0] = vaddvq_f32(vaddq_f32(b0, b1)) * post;
  }
  for (; r < r1; r++) {  // an odd last row
    const uint8_t* c = codes + (size_t)r * rb;
    const uint8_t* s = sc + (size_t)r * rs;
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0;
    int b = 0;
    auto blk = [&](int bb, float32x4_t scale) -> float32x4_t {
      int8x16_t H[4], L[4];
      planes(bb, H, L);
      return vmulq_f32(vcvtq_f32_s32(dots(c + 32 * bb, H, L)), vmulq_n_f32(scale, x.d[bb]));
    };
    for (; b + 4 <= NB; b += 4) {
      float32x4_t sv[4];
      e4m3x16<U>(s + 4 * b, sv);
      acc0 = vaddq_f32(acc0, blk(b, sv[0]));
      acc1 = vaddq_f32(acc1, blk(b + 1, sv[1]));
      acc0 = vaddq_f32(acc0, blk(b + 2, sv[2]));
      acc1 = vaddq_f32(acc1, blk(b + 3, sv[3]));
    }
    for (; b < NB; b++) acc0 = vaddq_f32(acc0, blk(b, e4m3x4<U>(s + 4 * b)));
    y[r - r0] = vaddvq_f32(vaddq_f32(acc0, acc1)) * post;
  }
}
template <bool U>
static void nv_rows_i16(const uint8_t* codes, const uint8_t* sc, float post, int K, int r0, int r1, const XQ& x, float* y,
                        const int8_t* tab) {
  nv_rows2<true, U>(codes, sc, post, K, r0, r1, x, y, tab);
}
template <bool U>
static void nv_rows_i8(const uint8_t* codes, const uint8_t* sc, float post, int K, int r0, int r1, const XQ& x, float* y,
                       const int8_t* tab) {
  nv_rows2<false, U>(codes, sc, post, K, r0, r1, x, y, tab);
}

// mv_nvfp4 with the code table as a parameter (E2M1X2: the format; E2M1X2_MSB2: its 2-plane coarse tier). The table is
// only ever read through one vld1q_s8, so the full kernel's outputs are the same bits with either entry point
static void nv_dispatch(const uint8_t* codes, const uint8_t* sc, float gmul, int K, int r0, int r1, const XQ& x, float* y,
                        const int8_t* tab) {
  if (r1 <= r0) return;
  const float post = gmul * 128.f;  // x 0.5 (the table holds 2x) x 256 (the e4m3 conversion returns 2^-8 x)
  const size_t rs = (size_t)K / 16;
  const bool pos = nv_scales_pos(sc + (size_t)r0 * rs, (size_t)(r1 - r0) * rs);  // K0U: the one-shift scale decode
  if (x.prec == Prec::F16) {
    if (pos) nv_rows<0, true>(codes, sc, post, K, r0, r1, x, y, tab);
    else nv_rows<0, false>(codes, sc, post, K, r0, r1, x, y, tab);
  } else if (x.prec == Prec::I8) {
    if (pos) nv_rows_i8<true>(codes, sc, post, K, r0, r1, x, y, tab);
    else nv_rows_i8<false>(codes, sc, post, K, r0, r1, x, y, tab);
  } else {
    if (pos) nv_rows_i16<true>(codes, sc, post, K, r0, r1, x, y, tab);
    else nv_rows_i16<false>(codes, sc, post, K, r0, r1, x, y, tab);
  }
}

void mv_nvfp4(const uint8_t* codes, const uint8_t* sc, float gmul, int K, int r0, int r1, const XQ& x, float* y) {
  nv_dispatch(codes, sc, gmul, K, r0, r1, x, y, E2M1X2);
}

void mv_nvfp4_msb2(const uint8_t* codes, const uint8_t* sc, float gmul, int K, int r0, int r1, const XQ& x, float* y) {
  nv_dispatch(codes, sc, gmul, K, r0, r1, x, y, E2M1X2_MSB2);
}

// ------------------------------------------------------------------------------------------------ MXFP4
// UE8M0 includes 2^-127 (code 0); the reserved code 255 contributes zero.
static inline float mx4_scale(uint8_t e) {
  if (e == 0) return 5.877471754111438e-39f;  // 2^-127
  if (e == 255) return 0.f;
  uint32_t u = (uint32_t)e << 23;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void kref_mxfp4(const uint8_t* codes, const uint8_t* sc, int K, int r0, int r1, const float* x, float* y) {
  for (int r = r0; r < r1; r++) {
    float sum = 0.f;
    for (int j = 0; j < K; j++) {
      const uint8_t c = codes[(size_t)r * (K / 2) + j / 2];
      const float w = (0.5f * E2M1X2[(c >> (4 * (j & 1))) & 15]) * mx4_scale(sc[(size_t)r * (K / 32) + j / 32]);
      sum += w * x[j];
    }
    y[r - r0] = sum;
  }
}

template <Prec P>
static void mx4_rows(const uint8_t* codes, const uint8_t* sc, int K, int r0, int r1, const XQ& x, float* y, const int8_t* tab) {
  const int8x16_t lut = vld1q_s8(tab);
  int r = r0;
  if constexpr (P == Prec::I16 || P == Prec::I8) {
    for (; r + 2 <= r1; r += 2) {
      float sum0 = 0.f, sum1 = 0.f;
      for (int b = 0; b < K / XB; b++) {
        const int8_t* xh = x.hp + XB * b;
        const int8x16_t H[4] = {vld1q_s8(xh), vld1q_s8(xh + 16), vld1q_s8(xh + 32), vld1q_s8(xh + 48)};
        int8x16_t L[4];
        if constexpr (P == Prec::I16) {
          const int8_t* xl = x.lp + XB * b;
          L[0] = vld1q_s8(xl); L[1] = vld1q_s8(xl + 16); L[2] = vld1q_s8(xl + 32); L[3] = vld1q_s8(xl + 48);
        }
        const float half_d = 0.5f * x.d[b];
        const uint8_t* c0 = codes + (size_t)r * (K / 2) + 32 * b;
        const uint8_t* c1 = codes + (size_t)(r + 1) * (K / 2) + 32 * b;
        float32x4_t d0 = vcvtq_f32_s32(P == Prec::I16 ? blk_i16(c0, H, L, lut) : blk_i8(c0, H, lut));
        float32x4_t d1 = vcvtq_f32_s32(P == Prec::I16 ? blk_i16(c1, H, L, lut) : blk_i8(c1, H, lut));
        float32x2_t g0 = vmul_n_f32(vpadd_f32(vget_low_f32(d0), vget_high_f32(d0)), half_d);
        float32x2_t g1 = vmul_n_f32(vpadd_f32(vget_low_f32(d1), vget_high_f32(d1)), half_d);
        const uint8_t* sc0 = sc + (size_t)r * (K / 32) + 2 * b;
        const uint8_t* sc1 = sc + (size_t)(r + 1) * (K / 32) + 2 * b;
        sum0 += vget_lane_f32(g0, 0) * mx4_scale(sc0[0]);
        sum0 += vget_lane_f32(g0, 1) * mx4_scale(sc0[1]);
        sum1 += vget_lane_f32(g1, 0) * mx4_scale(sc1[0]);
        sum1 += vget_lane_f32(g1, 1) * mx4_scale(sc1[1]);
      }
      y[r - r0] = sum0;
      y[r + 1 - r0] = sum1;
    }
  }
  for (; r < r1; r++) {
    float sum = 0.f;
    for (int b = 0; b < K / XB; b++) {
      const uint8_t* c = codes + (size_t)r * (K / 2) + 32 * b;
      float32x4_t dots;
      if constexpr (P == Prec::F16) dots = nv_block_f16(c, x.fp + XB * b, lut);
      else dots = vcvtq_f32_s32(nv_block_int<P == Prec::I16>(c, x.hp + XB * b, x.lp + XB * b, lut));
      // Each pair of 16-element dots shares one 32-element weight scale.
      float32x2_t groups = vpadd_f32(vget_low_f32(dots), vget_high_f32(dots));
      groups = vmul_n_f32(groups, P == Prec::F16 ? 0.5f : 0.5f * x.d[b]);
      const uint8_t* scales = sc + (size_t)r * (K / 32) + 2 * b;
      sum += vget_lane_f32(groups, 0) * mx4_scale(scales[0]);
      sum += vget_lane_f32(groups, 1) * mx4_scale(scales[1]);
    }
    y[r - r0] = sum;
  }
}

static void mx4_dispatch(const uint8_t* codes, const uint8_t* sc, int K, int r0, int r1, const XQ& x, float* y, const int8_t* tab) {
  if (x.prec == Prec::F16) mx4_rows<Prec::F16>(codes, sc, K, r0, r1, x, y, tab);
  else if (x.prec == Prec::I8) mx4_rows<Prec::I8>(codes, sc, K, r0, r1, x, y, tab);
  else mx4_rows<Prec::I16>(codes, sc, K, r0, r1, x, y, tab);
}

void mv_mxfp4(const uint8_t* codes, const uint8_t* sc, int K, int r0, int r1, const XQ& x, float* y) {
  mx4_dispatch(codes, sc, K, r0, r1, x, y, E2M1X2);
}

void mv_mxfp4_msb2(const uint8_t* codes, const uint8_t* sc, int K, int r0, int r1, const XQ& x, float* y) {
  mx4_dispatch(codes, sc, K, r0, r1, x, y, E2M1X2_MSB2);
}

// ------------------------------------------------------------------------------------------------ MXFP8
// eight E4M3 codes (int8) -> fp16 x 2^-8: sign-extend, shift the 7 magnitude bits into place, clear bit 14
static inline float16x8_t e4m3x8_f16(int8x8_t v) {
  int16x8_t t = vshlq_n_s16(vmovl_s8(v), 7);
  return vreinterpretq_f16_s16(vandq_s16(t, vdupq_n_s16((int16_t)0xBFFF)));
}
static inline float32x4_t e8m0x4(const uint8_t* p) {
  uint32_t w;
  std::memcpy(&w, p, 4);
  uint32x4_t u = vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(w))));
  return vreinterpretq_f32_u32(vshlq_n_u32(u, 23));  // 2^(e - 127); e = 0 gives 0 instead of 2^-127
}
static inline float32x4_t dotfp8_group(const int8_t* c, const _Float16* x) {  // one group of 32
  float32x4_t a = vdupq_n_f32(0), b = vdupq_n_f32(0);
  for (int k = 0; k < 2; k++) {
    int8x16_t v = vld1q_s8(c + 16 * k);
    float16x8_t c0 = e4m3x8_f16(vget_low_s8(v)), c1 = e4m3x8_f16(vget_high_s8(v));
    float16x8_t x0 = vld1q_f16((const float16_t*)x + 16 * k), x1 = vld1q_f16((const float16_t*)x + 16 * k + 8);
    a = vfmlalq_low_f16(a, c0, x0);
    b = vfmlalq_high_f16(b, c0, x0);
    a = vfmlalq_low_f16(a, c1, x1);
    b = vfmlalq_high_f16(b, c1, x1);
  }
  return vaddq_f32(a, b);
}

void mv_mxfp8(const uint8_t* codes, const uint8_t* sc, int K, int r0, int r1, const XQ& x, float* y) {
  const int NG = K / 32;
  for (int r = r0; r < r1; r++) {
    const int8_t* c = (const int8_t*)codes + (size_t)r * K;
    const uint8_t* s = sc + (size_t)r * NG;
    float32x4_t acc = vdupq_n_f32(0);
    int g = 0;
    for (; g + 4 <= NG; g += 4) {
      float32x4_t dots = vpaddq_f32(vpaddq_f32(dotfp8_group(c + 32 * g, x.fn + 32 * g), dotfp8_group(c + 32 * (g + 1), x.fn + 32 * (g + 1))),
                                    vpaddq_f32(dotfp8_group(c + 32 * (g + 2), x.fn + 32 * (g + 2)), dotfp8_group(c + 32 * (g + 3), x.fn + 32 * (g + 3))));
      acc = vfmaq_f32(acc, dots, e8m0x4(s + g));
    }
    float t = vaddvq_f32(acc);
    for (; g < NG; g++) {
      uint32_t bits = (uint32_t)s[g] << 23;
      float sc1;
      std::memcpy(&sc1, &bits, 4);
      t += vaddvq_f32(dotfp8_group(c + 32 * g, x.fn + 32 * g)) * sc1;
    }
    y[r - r0] = t * 256.f;
  }
}

// ------------------------------------------------------------------------------------------------ FP8B
// Qwen's FP8 blocks: E4M3 codes (dotfp8_group: fp16 x 2^-8 against the fp16 plane), one bf16 / fp32 scale per 128 x 128 block.
// With a one-hot input the result is fl(e4m3 x scale) exactly (the block dot is the code x 2^-8, one fused rounding with
// the scale, the x 256 exact): the dequantised weight as torch's fp32 `weight.float() * scale.float()` gives it.
static inline float bf16f(uint16_t b) {
  const uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
template <bool F32>
static void fp8b_rows(const uint8_t* codes, const void* sc, int K, int r0, int r1, const XQ& x, float* y) {
  const int NB = K / 128;
  int r = r0;
  for (; r + 2 <= r1; r += 2) {
    const int8_t* c0 = (const int8_t*)codes + (size_t)r * K;
    const int8_t* c1 = c0 + K;
    const size_t s0 = (size_t)(r >> 7) * NB;
    const size_t s1 = (size_t)((r + 1) >> 7) * NB;
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    for (int b = 0; b < NB; b++) {
      const _Float16* xb = x.fn + 128 * b;
      float32x4_t dg0[4], dg1[4];
      for (int g = 0; g < 4; g++) {
        float32x4_t a0 = vdupq_n_f32(0), b0 = vdupq_n_f32(0);
        float32x4_t a1 = vdupq_n_f32(0), b1 = vdupq_n_f32(0);
        const int8_t* cb0 = c0 + 128 * b + 32 * g;
        const int8_t* cb1 = c1 + 128 * b + 32 * g;
        for (int k = 0; k < 2; k++) {
          float16x8_t x0 = vld1q_f16((const float16_t*)(xb + 32 * g) + 16 * k);
          float16x8_t x1 = vld1q_f16((const float16_t*)(xb + 32 * g) + 16 * k + 8);
          {
            int8x16_t v = vld1q_s8(cb0 + 16 * k);
            float16x8_t f0 = e4m3x8_f16(vget_low_s8(v)), f1 = e4m3x8_f16(vget_high_s8(v));
            a0 = vfmlalq_low_f16(a0, f0, x0);
            b0 = vfmlalq_high_f16(b0, f0, x0);
            a0 = vfmlalq_low_f16(a0, f1, x1);
            b0 = vfmlalq_high_f16(b0, f1, x1);
          }
          {
            int8x16_t v = vld1q_s8(cb1 + 16 * k);
            float16x8_t f0 = e4m3x8_f16(vget_low_s8(v)), f1 = e4m3x8_f16(vget_high_s8(v));
            a1 = vfmlalq_low_f16(a1, f0, x0);
            b1 = vfmlalq_high_f16(b1, f0, x0);
            a1 = vfmlalq_low_f16(a1, f1, x1);
            b1 = vfmlalq_high_f16(b1, f1, x1);
          }
        }
        dg0[g] = vaddq_f32(a0, b0);
        dg1[g] = vaddq_f32(a1, b1);
      }
      const float32x4_t d0 = vaddq_f32(vaddq_f32(dg0[0], dg0[1]), vaddq_f32(dg0[2], dg0[3]));
      const float32x4_t d1 = vaddq_f32(vaddq_f32(dg1[0], dg1[1]), vaddq_f32(dg1[2], dg1[3]));
      acc0 = vfmaq_n_f32(acc0, d0, F32 ? ((const float*)sc)[s0 + b] : bf16f(((const uint16_t*)sc)[s0 + b]));
      acc1 = vfmaq_n_f32(acc1, d1, F32 ? ((const float*)sc)[s1 + b] : bf16f(((const uint16_t*)sc)[s1 + b]));
    }
    y[r - r0] = vaddvq_f32(acc0) * 256.f;
    y[r + 1 - r0] = vaddvq_f32(acc1) * 256.f;
  }
  for (; r < r1; r++) {
    const int8_t* c = (const int8_t*)codes + (size_t)r * K;
    const size_t s0 = (size_t)(r >> 7) * NB;
    float32x4_t acc = vdupq_n_f32(0);
    for (int b = 0; b < NB; b++) {
      const int8_t* cb = c + 128 * b;
      const _Float16* xb = x.fn + 128 * b;
      const float32x4_t d = vaddq_f32(vaddq_f32(dotfp8_group(cb, xb), dotfp8_group(cb + 32, xb + 32)),
                                      vaddq_f32(dotfp8_group(cb + 64, xb + 64), dotfp8_group(cb + 96, xb + 96)));
      acc = vfmaq_n_f32(acc, d, F32 ? ((const float*)sc)[s0 + b] : bf16f(((const uint16_t*)sc)[s0 + b]));
    }
    y[r - r0] = vaddvq_f32(acc) * 256.f;
  }
}
void mv_fp8b(const uint8_t* codes, const void* sc, bool f32, int K, int r0, int r1, const XQ& x, float* y) {
  if (f32) fp8b_rows<true>(codes, sc, K, r0, r1, x, y);
  else fp8b_rows<false>(codes, sc, K, r0, r1, x, y);
}

// ------------------------------------------------------------------------------------------------ F32
void mv_f32(const float* W, int K, int r0, int r1, const float* x, float* y) {
  for (int r = r0; r < r1; r++) {
    const float* w = W + (size_t)r * K;
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    int k = 0;
    for (; k + 16 <= K; k += 16) {
      a0 = vfmaq_f32(a0, vld1q_f32(w + k), vld1q_f32(x + k));
      a1 = vfmaq_f32(a1, vld1q_f32(w + k + 4), vld1q_f32(x + k + 4));
      a2 = vfmaq_f32(a2, vld1q_f32(w + k + 8), vld1q_f32(x + k + 8));
      a3 = vfmaq_f32(a3, vld1q_f32(w + k + 12), vld1q_f32(x + k + 12));
    }
    float t = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; k < K; k++) t += w[k] * x[k];
    y[r - r0] = t;
  }
}

void fp8_rows_bf16(const uint8_t* codes, int n, float scale, float* out) {
  static const struct L {  // E4M3 (e4m3fn: sign, 4 exponent bits of bias 7, 3 mantissa bits, 0x7f / 0xff NaN) to fp32
    float v[256];
    L() {
      for (int b = 0; b < 256; b++) {
        const int e = (b >> 3) & 15, m = b & 7;
        float x = e == 0 ? std::ldexp((float)m / 8.f, -6) : std::ldexp(1.f + (float)m / 8.f, e - 7);
        if ((b & 0x7f) == 0x7f) x = NAN;
        v[b] = b & 0x80 ? -x : x;
      }
    }
  } lut;
  for (int i = 0; i < n; i++) {
    float x = lut.v[codes[i]] * scale;
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) <= 0x7f800000u) u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;  // (NaN kept as it is)
    std::memcpy(&out[i], &u, 4);
  }
}

void aff4_row(const uint8_t* rec, int n, float* out) {
  // (a 4-bit code times an fp16 scale needs at most 15 significant bits, so the product is exact in fp32: a fused
  // multiply-add and the product rounded before the sum give the same value)
  _Float16 sh, bh;
  std::memcpy(&sh, rec, 2);
  std::memcpy(&bh, rec + 2, 2);
  const float s = (float)sh, b = (float)bh;
  const uint8_t* q = rec + 4;
  for (int j = 0; j < n / 2; j++) {
    out[2 * j] = (float)(q[j] & 15) * s + b;
    out[2 * j + 1] = (float)(q[j] >> 4) * s + b;
  }
}

// ------------------------------------------------------------------------------------------------ 2-plane code split
void tp_split_codes(const uint8_t* codes, size_t n, uint8_t* p0, uint8_t* p1) {
  const uint8x16_t m3 = vdupq_n_u8(0x03);
  for (size_t g = 0; g < n / 32; g++) {
    const uint8x16_t a = vld1q_u8(codes + 32 * g), b = vld1q_u8(codes + 32 * g + 16);
    // high two bits of the four nibbles (a lo, a hi, b lo, b hi) into fields 0..3; then the low two bits
    const uint8x16_t h = vorrq_u8(vorrq_u8(vandq_u8(vshrq_n_u8(a, 2), m3), vshlq_n_u8(vshrq_n_u8(a, 6), 2)),
                                  vorrq_u8(vshlq_n_u8(vandq_u8(vshrq_n_u8(b, 2), m3), 4), vshlq_n_u8(vshrq_n_u8(b, 6), 6)));
    const uint8x16_t l = vorrq_u8(vorrq_u8(vandq_u8(a, m3), vshlq_n_u8(vandq_u8(vshrq_n_u8(a, 4), m3), 2)),
                                  vorrq_u8(vshlq_n_u8(vandq_u8(b, m3), 4), vshlq_n_u8(vshrq_n_u8(b, 4), 6)));
    vst1q_u8(p0 + 16 * g, h);
    vst1q_u8(p1 + 16 * g, l);
  }
}

void tp_join_codes(const uint8_t* p0, const uint8_t* p1, size_t n, uint8_t* codes) {
  const uint8x16_t m0 = vdupq_n_u8(0x03), m1 = vdupq_n_u8(0x0C), m2 = vdupq_n_u8(0x30), m3 = vdupq_n_u8(0xC0);
  for (size_t g = 0; g < n / 32; g++) {
    const uint8x16_t v0 = vld1q_u8(p0 + 16 * g), v1 = vld1q_u8(p1 + 16 * g);
    const uint8x16_t q0 = vorrq_u8(vshlq_n_u8(vandq_u8(v0, m0), 2), vandq_u8(v1, m0));
    const uint8x16_t q1 = vorrq_u8(vshlq_n_u8(vandq_u8(v0, m1), 4), vshlq_n_u8(vandq_u8(v1, m1), 2));
    const uint8x16_t q2 = vorrq_u8(vshrq_n_u8(vandq_u8(v0, m2), 2), vshrq_n_u8(vandq_u8(v1, m2), 4));
    const uint8x16_t q3 = vorrq_u8(vandq_u8(v0, m3), vshrq_n_u8(vandq_u8(v1, m3), 2));
    vst1q_u8(codes + 32 * g, vorrq_u8(q0, q1));
    vst1q_u8(codes + 32 * g + 16, vorrq_u8(q2, q3));
  }
}

void tp_expand_p0(const uint8_t* p0, size_t n, uint8_t* codes) {
  const uint8x16_t m0 = vdupq_n_u8(0x03), m1 = vdupq_n_u8(0x0C), m2 = vdupq_n_u8(0x30), m3 = vdupq_n_u8(0xC0);
  for (size_t g = n / 32; g-- > 0;) {  // from the end: in place with codes >= p0 (each group loaded before its stores)
    const uint8x16_t v0 = vld1q_u8(p0 + 16 * g);
    const uint8x16_t q0 = vshlq_n_u8(vandq_u8(v0, m0), 2), q1 = vshlq_n_u8(vandq_u8(v0, m1), 4);
    const uint8x16_t q2 = vshrq_n_u8(vandq_u8(v0, m2), 2), q3 = vandq_u8(v0, m3);
    vst1q_u8(codes + 32 * g, vorrq_u8(q0, q1));
    vst1q_u8(codes + 32 * g + 16, vorrq_u8(q2, q3));
  }
}

void tp_merge_p1(const uint8_t* p1, size_t n, uint8_t* codes) {
  const uint8x16_t m0 = vdupq_n_u8(0x03), m1 = vdupq_n_u8(0x0C), m2 = vdupq_n_u8(0x30), m3 = vdupq_n_u8(0xC0);
  for (size_t g = 0; g < n / 32; g++) {
    const uint8x16_t v1 = vld1q_u8(p1 + 16 * g);
    const uint8x16_t a = vld1q_u8(codes + 32 * g), b = vld1q_u8(codes + 32 * g + 16);
    const uint8x16_t l0 = vandq_u8(v1, m0), l1 = vshlq_n_u8(vandq_u8(v1, m1), 2);
    const uint8x16_t l2 = vshrq_n_u8(vandq_u8(v1, m2), 4), l3 = vshrq_n_u8(vandq_u8(v1, m3), 2);
    vst1q_u8(codes + 32 * g, vorrq_u8(a, vorrq_u8(l0, l1)));
    vst1q_u8(codes + 32 * g + 16, vorrq_u8(b, vorrq_u8(l2, l3)));
  }
}

}  // namespace dm
