// Shared building blocks of the engine: memory regions, weight views over stored bytes, the resident file reader,
// embedding rows read from disk, row phases (several matrices in one fork-join) and the small numeric helpers every
// model uses. Nothing here knows which model runs.
#pragma once
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "dmeng/kernels.h"
#include "dmeng/kernels_batch.h"
#include "dmeng/pool.h"

namespace dm {

using clk = std::chrono::steady_clock;
inline double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
inline double ms_between(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// ---------------------------------------------------------------------------------------------- measurement
// DMENG_AB=N (measurement only): decode tokens alternate arm 0 and arm 1 (g_ab_arm, set at Core::token_start from the
// token's parity); a candidate N reads ab(N) to take its arm-1 path. Per-arm token and stage times are printed at exit
// ("DMAB" lines on stderr). 0 (the default): every ab() is false.
extern int g_ab, g_ab_arm;
inline bool ab(int n) { return g_ab == n && g_ab_arm; }

// ---------------------------------------------------------------------------------------------- memory
// PLAIN: anonymous pages, resident as touched. MLOCK: wired at allocation. PURGEABLE (expert slots only): each slot is
// its own VM object; idle slots are marked volatile so the system may drop them instead of compressing them.
// FILE (expert slots only): a held record is a view of the store file's pages in the OS file cache (store.h, Cache).
enum class Mem : int { PLAIN = 0, MLOCK = 1, PURGEABLE = 2, FILE = 3 };
uint8_t* alloc_region(size_t bytes, Mem mode, std::string* err);
void free_region(uint8_t* p, size_t bytes);
Mem mem_of(const std::string& s);  // "plain" | "mlock" | "purgeable" | "file"

// Page-aligned vector backed by alloc_region/free_region (zero-copy Metal buffer compatible).
template <class T>
struct AlignedVec {
  T* p_ = nullptr;
  size_t n_ = 0, cap_bytes_ = 0;
  AlignedVec() = default;
  ~AlignedVec() { if (p_) free_region((uint8_t*)p_, cap_bytes_); }
  AlignedVec(const AlignedVec& o) { *this = o; }
  AlignedVec& operator=(const AlignedVec& o) {
    if (this == &o) return *this;
    resize(o.n_);
    if (n_) std::memcpy(p_, o.p_, n_ * sizeof(T));
    return *this;
  }
  AlignedVec(AlignedVec&& o) noexcept : p_(o.p_), n_(o.n_), cap_bytes_(o.cap_bytes_) { o.p_ = nullptr; o.n_ = o.cap_bytes_ = 0; }
  AlignedVec& operator=(AlignedVec&& o) noexcept {
    if (this != &o) {
      if (p_) free_region((uint8_t*)p_, cap_bytes_);
      p_ = o.p_; n_ = o.n_; cap_bytes_ = o.cap_bytes_;
      o.p_ = nullptr; o.n_ = o.cap_bytes_ = 0;
    }
    return *this;
  }
  void resize(size_t n) {
    const size_t need = (n * sizeof(T) + 16383) & ~size_t(16383);
    if (need > cap_bytes_) {
      T* np = need ? (T*)alloc_region(need, Mem::PLAIN, nullptr) : nullptr;
      if (np && p_ && n_) std::memcpy(np, p_, std::min(n_, n) * sizeof(T));
      if (p_) free_region((uint8_t*)p_, cap_bytes_);
      p_ = np; cap_bytes_ = need;
    }
    n_ = n;
  }
  void assign(size_t n, const T& v) {
    resize(n);
    for (size_t i = 0; i < n; i++) p_[i] = v;
  }
  void swap(AlignedVec& o) noexcept { std::swap(p_, o.p_); std::swap(n_, o.n_); std::swap(cap_bytes_, o.cap_bytes_); }
  T* data() { return p_; }
  const T* data() const { return p_; }
  size_t size() const { return n_; }
  bool empty() const { return n_ == 0; }
  T* begin() { return p_; }
  T* end() { return p_ + n_; }
  const T* begin() const { return p_; }
  const T* end() const { return p_ + n_; }
  T& operator[](size_t i) { return p_[i]; }
  const T& operator[](size_t i) const { return p_[i]; }
};

// ---------------------------------------------------------------------------------------------- weights
// One matrix [rows = outputs, cols = inputs] over stored bytes. The quantised kinds share the kernels' Fmt numbering.
struct Weight {
  // AFF8S: AFF8 with its code bytes split into nibble planes in place (aff8s_split; the screened head, screen_head.h)
  // *_MSB2: the 2-plane store's coarse tier of AFF4 / NVFP4 / MXFP4 over the same bytes (kernels.h); msb2_of / full_of
  enum Kind : int {
    NONE = -1, AFF4 = 0, AFF8 = 1, NVFP4 = 2, MXFP8 = 3, BF16 = 4, F32 = 5, AFF8S = 6, FP8B = 7, AFF4_MSB2 = 8, MXFP4 = 9,
    NVFP4_MSB2 = 10, MXFP4_MSB2 = 11, F16 = 12
  };  // FP8B: kernels.h
  Kind kind = NONE;
  int rows = 0, cols = 0;
  const uint8_t* c = nullptr;  // codes (quantised kinds)
  const void* s = nullptr;     // scales: fp16 (affine), E4M3 (NVFP4), UE8M0 (MXFP4/MXFP8), bf16 per 128 x 128 block (FP8B)
  const void* b = nullptr;     // fp16 biases (affine)
  const void* w = nullptr;     // bf16 or f32 values
  float gmul = 1.f;            // NVFP4 per-matrix global multiplier
  int srows = 0;               // AFF8S: the rows the split was laid out for (a view may cut rows; the layout keeps these)
  bool s32 = false;            // FP8B: fp32 block scales (else bf16)
  bool quantised() const {  // needs a prepared XQ input
    return (kind >= AFF4 && kind <= MXFP8) || kind == AFF8S || kind == FP8B || kind == AFF4_MSB2 || kind == MXFP4 ||
           kind == NVFP4_MSB2 || kind == MXFP4_MSB2;
  }
  bool msb2() const { return kind == AFF4_MSB2 || kind == NVFP4_MSB2 || kind == MXFP4_MSB2; }
  size_t bytes() const;  // bytes a full pass reads
  // the coarse tier of a 4-bit kind (AFF4 -> AFF4_MSB2, NVFP4 -> NVFP4_MSB2, MXFP4 -> MXFP4_MSB2; any other: itself), and back
  static Kind msb2_of(Kind k) { return k == AFF4 ? AFF4_MSB2 : k == NVFP4 ? NVFP4_MSB2 : k == MXFP4 ? MXFP4_MSB2 : k; }
  static Kind full_of(Kind k) { return k == AFF4_MSB2 ? AFF4 : k == NVFP4_MSB2 ? NVFP4 : k == MXFP4_MSB2 ? MXFP4 : k; }
};

// y[r - r0] = W[r] . x for rows [r0, r1). Quantised kinds read the prepared xq; bf16 / f32 read the fp32 xf.
// ref = the exact reference path (fp32 activations, scalar kernels) for AFF8 / NVFP4 / MXFP8 when xf is given.
void mv(const Weight& w, int r0, int r1, const XQ* xq, const float* xf, float* y, bool ref = false);

// AFF8S, the split 8-bit layout: the same bytes as AFF8, regrouped in blocks of 64 rows (the last block may be shorter).
// A block of n rows holds the n rows' high nibbles (n x cols/2 bytes), then their low nibbles (n x cols/2). In a row's
// plane each 64-input group is 32 bytes: byte j (0..15) = elements j (low nibble) and 16 + j (high nibble), byte 16 + j
// = elements 32 + j and 48 + j. Scales and biases are untouched. A pass over the high planes alone reads half the codes.
// aff8s_split turns an AFF8 matrix into AFF8S in place (its memory must be writable); aff8s_rows writes rows [r0, r1)
// back as AFF8 bytes; aff8s_view gives an AFF8 view of those rows (rows 0 .. r1 - r0 of the view = rows r0 .. r1).
bool aff8s_split(Weight& w, Pool& pool, std::string& err);
void aff8s_rows(const Weight& w, int r0, int r1, uint8_t* out);
Weight aff8s_view(const Weight& w, int r0, int r1, std::vector<uint8_t>& buf);
inline const uint8_t* aff8s_hi(const Weight& w, int r) {
  return w.c + (size_t)(r & ~63) * w.cols + (size_t)(r & 63) * (w.cols / 2);
}
inline const uint8_t* aff8s_lo(const Weight& w, int r) {
  const int b0 = r & ~63, nb = w.srows - b0 < 64 ? w.srows - b0 : 64;
  return w.c + (size_t)b0 * w.cols + (size_t)(nb + (r & 63)) * (w.cols / 2);
}

// exact reference kernels (fp32 activations)
void kref_aff8(const Weight& w, int r0, int r1, const float* x, float* y);
void kref_aff4(const Weight& w, int r0, int r1, const float* x, float* y);
void kref_nvfp4(const uint8_t* codes, const uint8_t* sc, float gmul, int K, int r0, int r1, const float* x, float* y);
void kref_mxfp4(const uint8_t* codes, const uint8_t* sc, int K, int r0, int r1, const float* x, float* y);
void kref_mxfp8(const uint8_t* codes, const uint8_t* sc, int K, int r0, int r1, const float* x, float* y);
void kref_fp8b(const uint8_t* codes, const void* sc, bool scale_f32, int K, int r0, int r1, const float* x, float* y);

// An XQ with its own (64-byte aligned) memory.
struct XBuf {
  XQ q;
  void* mem = nullptr;
  int cap = 0;
  XBuf() = default;
  XBuf(const XBuf&) = delete;
  XBuf& operator=(const XBuf&) = delete;
  XBuf(XBuf&& o) noexcept : q(o.q), mem(o.mem), cap(o.cap) { o.mem = nullptr; }
  ~XBuf();
  void init(int K, Prec p);
  void reset(int K) { q.K = K; }                // the vector length of the next prep / xq_block calls
  void prep(const float* x, int K);             // quantise x (K values, K <= cap)
};

// ---------------------------------------------------------------------------------------------- the DMENGRES1 file
// A text header (cfg lines, one line per tensor: name dtype offset bytes ndim shape...) and the payload, read into one
// region. Used for the 8-bit resident weights and the 8-/4-bit router files.
struct ResFile {
  struct T {
    std::string dtype;
    size_t off = 0, nbytes = 0;
    std::vector<long> shape;
  };
  std::map<std::string, std::string> cfg;
  std::map<std::string, T> t;
  uint8_t* base = nullptr;
  size_t size = 0, hdr = 0;
  Mem mem = Mem::PLAIN;
  // Mem::FILE: the whole file mapped PROT_READ / MAP_SHARED (clean file-backed pages; base = map + hdr), no copy
  uint8_t* map = nullptr;
  size_t map_size = 0;
  ResFile() = default;
  ResFile(const ResFile&) = delete;
  ResFile& operator=(const ResFile&) = delete;
  ~ResFile();
  bool load(const std::string& path, Mem mode, std::string& err);
  static bool read_cfg(const std::string& path, std::map<std::string, std::string>& cfg, std::string& err);  // header only
  bool has(const std::string& n) const { return t.count(n) > 0; }
  bool has_cfg(const std::string& k) const { return cfg.count(k) > 0; }
  const T& info(const std::string& n) const;
  const void* ptr(const std::string& n) const { return base + info(n).off; }
  const float* f32(const std::string& n) const;
  // NAME.q4/.s/.b -> AFF4; NAME.q/.s/.b -> AFF8 (AFF4 when the file's cfg says bits 4); else NAME as bf16 / f32
  Weight weight(const std::string& n) const;
  Weight bf16_row(const std::string& n) const;  // a 1-D bf16 tensor as a one-row matrix
  long geti(const std::string& k) const;
  double getf(const std::string& k) const;
  std::string gets(const std::string& k) const;
};

// The embedding table stays on disk; one bf16 row is read per token.
struct EmbedRows {
  int fd = -1;
  long off = 0;
  int H = 0;
  bool open(const std::string& path, long offset, int hidden, std::string& err);
  void row(int tok, float* out) const;
  ~EmbedRows();
};

// ---------------------------------------------------------------------------------------------- row phases
// Several matrices, each with its own input, computed in one fork-join; rows claimed in chunks. Each output row is
// computed by one thread start to finish, so the result does not depend on the thread count or scheduling.
struct Job {
  const Weight* w;
  const XQ* xq;     // input of the quantised kinds
  const float* xf;  // fp32 input (bf16 / f32 weights; every kind in the reference path)
  float* out;
};
void run_rows(Pool& pool, const Job* jobs, int n, int chunk, bool ref = false, double* bytes = nullptr);
// Run-ahead (core.h): while set, the row phases stop claiming rows once *g_rows_stop reaches 0 (the read the step waits
// for has landed); the rows left out are garbage, which the run-ahead throws away. Null (the default): no effect.
extern std::atomic<const std::atomic<int>*> g_rows_stop;
inline bool rows_stop() {
  const std::atomic<int>* w = g_rows_stop.load(std::memory_order_relaxed);
  return w && w->load(std::memory_order_relaxed) == 0;
}
// The same with the inputs' quantisation inside the fork-join: nq inputs xs[i] (Ks[i] values) into qs[i] block by block
// (xq_block, the blocks XBuf::prep would do), then the rows, each row chunk once every block is done (a counter): the
// serial prep before a row phase becomes part of it. The quantised bytes and the rows are XBuf::prep's and run_rows'.
void run_rows_q(Pool& pool, const Job* jobs, int n, int chunk, bool ref, double* bytes, XBuf* const* qs, const float* const* xs,
                const int* Ks, int nq);
// One matrix with a per-chunk epilogue run by the thread that computed the chunk, in the same fork-join:
// post(ctx, r0, r1) right after rows [r0, r1) are written (an output head's softcap, say). The rows and the epilogue's
// arithmetic are those of run_rows + a serial loop over the same rows: only where they run changes.
void run_rows_post(Pool& pool, const Job& job, int chunk, bool ref, double* bytes, void (*post)(void*, int, int), void* ctx);

// The same for several positions at once (multi-position verify, batched prefill): one matrix, n inputs, out[i] + r.
// AFF8 / NVFP4 / MXFP8 with I16 inputs go through the multi-vector kernels (8 inputs per weight pass; AFF8 4), AFF8 with a packed
// batch (xb, n >= 6) through the i8mm gemm; everything else, and the reference path, through mv per input. Each input's
// rows are bit-identical to mv alone, whatever n, the chunking or the thread count.
void mv_multi(const Weight& w, int r0, int r1, const XQ* const* xq, const float* const* xf, int n, float* const* y, bool ref = false);
struct JobN {
  const Weight* w;
  int n;
  const XQ* const* xq;   // [n] quantised inputs
  const float* const* xf;  // [n] fp32 inputs
  float* const* out;     // [n] outputs (rows written at out[i] + r)
  const XQB* xb = nullptr;  // the same inputs packed (optional)
  int r0 = 0, r1 = -1;      // rows [r0, r1) only (r1 < 0: to the last row; a GPU split computes the rest)
};
void run_rows_n(Pool& pool, const JobN* jobs, int nj, int chunk, bool ref = false, double* bytes = nullptr);

// ---------------------------------------------------------------------------------------------- numerics
float dot_bf16(const uint16_t* w, const float* x, int n);
float dot_f16(const _Float16* w, const float* x, int n);
// rmsnorm's factor 1 / rms(x) of N rows (row s: x[s], len elements): each row's sum of squares in double, in order, the
// scale in float. A sum is a chain of dependent adds; the N rows' chains run side by side, so N factors take about the
// time of one, each the same bits as alone.
template <int N>
inline void rms_factors_k(const float* const* x, int len, float eps, float* rs) {
  double ss[N];
  for (int s = 0; s < N; s++) ss[s] = 0;
  for (int i = 0; i < len; i++)
    for (int s = 0; s < N; s++) ss[s] += (double)x[s][i] * x[s][i];
  for (int s = 0; s < N; s++) rs[s] = 1.f / std::sqrt((float)(ss[s] / len) + eps);
}
// the same for any number of rows (in groups of up to 4: a row's arithmetic does not depend on the grouping)
inline void rms_factors(const float* const* x, int n, int len, float eps, float* rs) {
  for (int s = 0; s < n; s += 4) {
    switch (n - s < 4 ? n - s : 4) {
      case 1: rms_factors_k<1>(x + s, len, eps, rs + s); break;
      case 2: rms_factors_k<2>(x + s, len, eps, rs + s); break;
      case 3: rms_factors_k<3>(x + s, len, eps, rs + s); break;
      default: rms_factors_k<4>(x + s, len, eps, rs + s); break;
    }
  }
}
// out = x / rms(x) * w (w null: no weight); the sum of squares in double, the scale in float
inline void rmsnorm(const float* x, const float* w, int n, float eps, float* out) {
  float r;
  rms_factors_k<1>(&x, n, eps, &r);
  for (int i = 0; i < n; i++) out[i] = x[i] * r * (w ? w[i] : 1.f);
}
// rmsnorm of n independent rows (row s: x[s] -> out[s] with weight w[s], w or w[s] null: none), each row bit for bit
// rmsnorm's, the rows' sums side by side (rms_factors); every factor is taken before any row is written
inline void rmsnorm_n(const float* const* x, const float* const* w, int n, int len, float eps, float* const* out) {
  for (int s0 = 0; s0 < n; s0 += 4) {
    const int k = n - s0 < 4 ? n - s0 : 4;
    float rs[4];
    rms_factors(x + s0, k, len, eps, rs);
    for (int s = 0; s < k; s++) {
      const float* xs = x[s0 + s];
      const float* ws = w ? w[s0 + s] : nullptr;
      float* o = out[s0 + s];
      const float r = rs[s];
      for (int i = 0; i < len; i++) o[i] = xs[i] * r * (ws ? ws[i] : 1.f);
    }
  }
}
inline float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float silu(float x) { return x / (1.f + std::exp(-x)); }
inline float softcap(float x, float c) { return c * std::tanh(x / c); }
inline float gelu_erf(float x) { return 0.5f * x * (1.f + std::erf(x * 0.70710678118654752f)); }
// v + a * b with the product rounded on its own (never fused, whatever -ffp-contract says): for the places where the
// arithmetic of record has an unfused multiply-add
inline float add_unfused(float v, float a, float b) {
  volatile float p = a * b;
  return v + p;
}
inline float bf16_to_f32(uint16_t v) {
  uint32_t b = (uint32_t)v << 16;
  float f;
  __builtin_memcpy(&f, &b, 4);
  return f;
}

// bf16 [R, K] (K % 64 == 0) to the engine's 8-bit in-memory format (AFF8: codes [R, K] u8, scale / offset [R, K / 64]
// fp16, x ~= s c + b with b = the group's min and s = (max - min) / 255, both rounded to fp16 before the codes are taken)
void quant_aff8(Pool& pool, const uint16_t* w, int R, int K, uint8_t* codes, _Float16* scales, _Float16* biases);
// An AFF8 matrix holding its own memory, made from bf16 rows (in-memory weights loaded from bf16 files: draft heads)
struct OwnedAff8 {
  std::vector<uint8_t> c;
  std::vector<_Float16> s, b;
  Weight w;
  void from_bf16(Pool& pool, const uint16_t* bf16, int R, int K);
  size_t bytes() const { return c.size() + 2 * (s.size() + b.size()); }
};

}  // namespace dm
