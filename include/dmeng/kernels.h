// Batch-1 matrix-vector kernels on packed weights, NEON, operating on the store's record bytes as they are.
//
// Formats (matrices [rows = out, cols = in], groups along cols):
//   AFF4   MLX affine 4-bit, group 64: codes 2 per byte (element 2j in the low nibble of byte j), fp16 scale + fp16
//          bias per group; w = code * scale + bias. (q36 routed experts)
//   AFF8   MLX affine 8-bit, group 64: one code byte per element, fp16 scale + bias. (q36 resident weights)
//   NVFP4  E2M1 codes 2 per byte (low nibble = even element), one E4M3 scale per 16, per-matrix float32 global
//          multiplier; w = e2m1 * e4m3 * gmul. (Inkling layers 0-19)
//   MXFP4  E2M1 codes 2 per byte (low nibble = even), one UE8M0 scale per 32; code 255 scale is zero
//   *_MSB2 the 2-plane store's coarse tier of a 4-bit format (AFF4_MSB2, NVFP4_MSB2, MXFP4_MSB2): the same record bytes
//          and scales, each nibble read as its two high bits with the low two at their midpoint (AFF4: code & 0xC + 1.5;
//          E2M1: e2m1_msb2 below). The low two bits are ignored, so a record holding Plane 0 alone (low bits 0) and a
//          full one give the same outputs.
//   MXFP8  E4M3 codes, one UE8M0 scale per 32; w = e4m3 * 2^(e - 127). (Inkling layers 20-23)
//   FP8B   E4M3 codes, one scale per 128 x 128 block, bf16 or fp32 as the release stores it (rows and inputs multiples of
//          128); w = e4m3 * scale, in fp32. (Qwen's FP8 releases, as released: `weight` F8_E4M3 and `weight_scale_inv`
//          [rows/128, cols/128]; transformers' fine-grained FP8 dequantises weight x weight_scale_inv)
//
// Precision of the activation side (the weights are never dequantised to memory):
//   F16   x rounded to fp16, products widened and accumulated in fp32 (FMLAL), as MLX's Metal kernels do
//   I16   x quantised per 64 inputs to 15 bits (two int8 planes, two SDOTs): finer than fp16 for the large entries
//   I8    x quantised per 64 inputs to int8 (one SDOT): llama.cpp's Q8 activations
// MXFP8 and FP8B codes are not integers, so they always use the F16 path.
#pragma once
#include <cstddef>
#include <cstdint>

namespace dm {

enum class Prec : int { F16 = 0, I8 = 1, I16 = 2 };
enum class Fmt : int { AFF4 = 0, AFF8 = 1, NVFP4 = 2, MXFP8 = 3, FP8B = 7, MXFP4 = 9 };  // (the numbering of Weight::Kind)

// The coarse E2M1 nibble of the 2-plane store: sign (bit 3) and magnitude MSB (bit 2) kept, the low two bits set to the
// midpoint 0b10. |v| in {0, 0.5, 1, 1.5} -> 1.0, {2, 3, 4, 6} -> 4.0 (codes 0x2, 0x6, 0xA, 0xE: 1.0, 4.0, -1.0, -4.0)
constexpr uint8_t e2m1_msb2(uint8_t c) { return (uint8_t)((c & 0xC) | 0x2); }

constexpr int XB = 64;  // activation block (quantisation and bias-sum granularity)

// A prepared input vector (K a multiple of 64). Both code orders are kept: "perm" pairs with 4-bit codes (per 32
// inputs: the 16 even entries, then the 16 odd ones), "nat" with byte codes.
struct XQ {
  int K = 0;
  Prec prec = Prec::I16;
  float* gsum = nullptr;     // [K/64] sum of x per block (affine bias term), from the fp32 x
  float* d = nullptr;        // [K/64] block scale of the integer planes
  int8_t* hp = nullptr;      // [K] perm order, high (or only) int8 plane
  int8_t* lp = nullptr;      // [K] perm order, low plane (I16)
  int8_t* hn = nullptr;      // [K] natural order
  int8_t* ln = nullptr;
  _Float16* fp = nullptr;    // [K] perm order fp16 (F16)
  _Float16* fn = nullptr;    // [K] natural order fp16
};

// Bytes needed for an XQ of K inputs (one allocation, 64-byte aligned pieces).
size_t xq_bytes(int K);
void xq_bind(XQ& q, void* mem, int K, Prec p);
// Prepare block b (inputs [64 b, 64 b + 64)) from x64 (the 64 fp32 values of that block).
void xq_block(XQ& q, int b, const float* x64);
void xq_prep(XQ& q, const float* x);  // all blocks

// y[r - r0] = W[r] . x for rows r in [r0, r1). Row r of the codes starts at codes + r * row_bytes.
void mv_aff4(const uint8_t* codes, const _Float16* scales, const _Float16* biases, int K, int r0, int r1, const XQ& x, float* y);
void mv_aff4_msb2(const uint8_t* codes, const _Float16* scales, const _Float16* biases, int K, int r0, int r1, const XQ& x, float* y);
void mv_aff8(const uint8_t* codes, const _Float16* scales, const _Float16* biases, int K, int r0, int r1, const XQ& x, float* y);
// AFF8 split into nibble planes (weights.h, Weight::AFF8S; rows = the matrix's rows), I16 activations: bit-identical to
// mv_aff8 on the unsplit bytes.
void mv_aff8s_i16(const uint8_t* codes, int rows, const _Float16* scales, const _Float16* biases, int K, int r0, int r1, const XQ& x,
                  float* y);
void mv_nvfp4(const uint8_t* codes, const uint8_t* scales_e4m3, float gmul, int K, int r0, int r1, const XQ& x, float* y);
void mv_mxfp4(const uint8_t* codes, const uint8_t* scales_e8m0, int K, int r0, int r1, const XQ& x, float* y);
// The coarse tiers (every precision): mv_nvfp4 / mv_mxfp4 with each nibble c read as e2m1_msb2(c), the same E4M3 / UE8M0
// scales and global multiplier; bit for bit mv_nvfp4 / mv_mxfp4 on codes rewritten nibble by nibble with e2m1_msb2
void mv_nvfp4_msb2(const uint8_t* codes, const uint8_t* scales_e4m3, float gmul, int K, int r0, int r1, const XQ& x, float* y);
void mv_mxfp4_msb2(const uint8_t* codes, const uint8_t* scales_e8m0, int K, int r0, int r1, const XQ& x, float* y);
void mv_mxfp8(const uint8_t* codes, const uint8_t* scales_e8m0, int K, int r0, int r1, const XQ& x, float* y);
// FP8B: row r's scales are scales[(r / 128) * (K / 128) ...] (bf16 bits, or fp32 with scale_f32); per 128-input block the
// fp16-plane dot of its four 32-groups ((g0 + g1) + (g2 + g3)), times the block's scale (fused), summed over the blocks, x 256
void mv_fp8b(const uint8_t* codes, const void* scales, bool scale_f32, int K, int r0, int r1, const XQ& x, float* y);
void mv_f32(const float* W, int K, int r0, int r1, const float* x, float* y);
// FP8 rows with one scale for the whole table (Qwen4's n-gram table as released: F8_E4M3 rows, a bf16 weight_scale):
// out[i] = bf16(e4m3(codes[i]) x scale), the product rounded to bf16 (ties to even) as transformers' FP8Embedding computes
// it in the release's dtype (rows.to(bf16) * weight_scale; exact in fp32 before the rounding), widened back to fp32
void fp8_rows_bf16(const uint8_t* codes, int n, float scale, float* out);
// One 4-bit affine row of n values (n even; the n-gram table's aff4_row_ngram rows): rec = fp16 scale | fp16 bias | n / 2
// bytes of codes, element 2j in the low nibble of byte j; out[i] = code_i x scale + bias in float32 (the product is exact,
// so this is the value numpy and torch give for code * scale + bias, fused or not)
void aff4_row(const uint8_t* rec, int n, float* out);

// ---------------------------------------------------------------------------------------------- 2-plane code split
// Any 4-bit code region (AFF4, NVFP4, MXFP4: n bytes, n a multiple of 32) as two planes of n / 2 bytes. Per 32 code bytes
// (c[0..32)) and 16 plane bytes (p[0..16)): p[i] holds, from bit 0 up, 2-bit fields of the nibbles c[i] & 15, c[i] >> 4,
// c[16 + i] & 15, c[16 + i] >> 4. Plane 0 holds each nibble's high two bits (sign + magnitude MSB for E2M1), Plane 1 the
// low two. tp_split_codes: codes -> planes; tp_join_codes: both planes -> the codes, bit-exact; tp_expand_p0: Plane 0
// alone -> codes with the low two bits 0 (the coarse tier); tp_merge_p1: OR the low two bits into codes from tp_expand_p0
// (the result: tp_join_codes'). tp_expand_p0 runs from the last 32 bytes down, so it may run in place with
// codes >= p0 (the store reads Plane 0 into the front of the record's slot and expands it there).
void tp_split_codes(const uint8_t* codes, size_t n, uint8_t* p0, uint8_t* p1);
void tp_join_codes(const uint8_t* p0, const uint8_t* p1, size_t n, uint8_t* codes);
void tp_expand_p0(const uint8_t* p0, size_t n, uint8_t* codes);
void tp_merge_p1(const uint8_t* p1, size_t n, uint8_t* codes);

}  // namespace dm
