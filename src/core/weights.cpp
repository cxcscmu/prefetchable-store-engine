// Memory regions, weight views and their matvec dispatch, the DMENGRES1 reader, embedding rows, row phases, and the
// exact reference kernels.
#include "dmeng/workcount.h"
#include "dmeng/weights.h"
#include <vector>

#include <arm_neon.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace dm {

int g_ab = getenv("DMENG_AB") ? atoi(getenv("DMENG_AB")) : 0, g_ab_arm = 0;

// ---------------------------------------------------------------------------------------------- memory
uint8_t* alloc_region(size_t bytes, Mem mode, std::string* err) {
  bytes = (bytes + 16383) & ~size_t(16383);
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (p == MAP_FAILED) {
    if (err) *err = "mmap failed";
    return nullptr;
  }
  if (mode == Mem::MLOCK && mlock(p, bytes) != 0) {
    if (err) *err = std::string("mlock failed: ") + strerror(errno);
    munmap(p, bytes);
    return nullptr;
  }
  return (uint8_t*)p;
}

void free_region(uint8_t* p, size_t bytes) {
  if (!p) return;
  munmap(p, (bytes + 16383) & ~size_t(16383));
}

Mem mem_of(const std::string& s) {
  return s == "mlock" ? Mem::MLOCK : s == "purgeable" ? Mem::PURGEABLE : s == "file" ? Mem::FILE : Mem::PLAIN;
}

// ---------------------------------------------------------------------------------------------- weights
size_t Weight::bytes() const {
  switch (kind) {
    case AFF8:
    case AFF8S: return (size_t)rows * cols + (size_t)rows * (cols / 64) * 4;
    case AFF4:
    case AFF4_MSB2: return (size_t)rows * cols / 2 + (size_t)rows * (cols / 64) * 4;
    case NVFP4:
    case NVFP4_MSB2: return (size_t)rows * cols / 2 + (size_t)rows * (cols / 16);
    case MXFP4:
    case MXFP4_MSB2: return (size_t)rows * cols / 2 + (size_t)rows * (cols / 32);
    case MXFP8: return (size_t)rows * cols + (size_t)rows * (cols / 32);
    case FP8B: return (size_t)rows * cols + (size_t)(rows / 128) * (cols / 128) * (s32 ? 4 : 2);
    case BF16: return (size_t)rows * cols * 2;
    case F32: return (size_t)rows * cols * 4;
    default: return 0;
  }
}

void mv(const Weight& w, int r0, int r1, const XQ* xq, const float* xf, float* y, bool ref) {
  switch (w.kind) {
    case Weight::AFF4:
      if (ref && xf) kref_aff4(w, r0, r1, xf, y);
      else mv_aff4(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, *xq, y);
      break;
    case Weight::AFF4_MSB2:
      mv_aff4_msb2(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, *xq, y);
      break;
    case Weight::AFF8S:
      if (!ref && xq && xq->prec == Prec::I16) {
        mv_aff8s_i16(w.c, w.srows, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, *xq, y);
      } else {  // other precisions and the reference path: the AFF8 bytes of these rows, rebuilt, through the AFF8 kernels
        static thread_local std::vector<uint8_t> buf;
        const Weight v = aff8s_view(w, r0, r1, buf);
        mv(v, 0, r1 - r0, xq, xf, y, ref);
      }
      break;
    case Weight::AFF8:
      if (ref && xf) kref_aff8(w, r0, r1, xf, y);
      else mv_aff8(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, *xq, y);
      break;
    case Weight::NVFP4:
      if (ref && xf) kref_nvfp4(w.c, (const uint8_t*)w.s, w.gmul, w.cols, r0, r1, xf, y);
      else mv_nvfp4(w.c, (const uint8_t*)w.s, w.gmul, w.cols, r0, r1, *xq, y);
      break;
    case Weight::MXFP4:
      if (ref && xf) kref_mxfp4(w.c, (const uint8_t*)w.s, w.cols, r0, r1, xf, y);
      else mv_mxfp4(w.c, (const uint8_t*)w.s, w.cols, r0, r1, *xq, y);
      break;
    case Weight::NVFP4_MSB2:  // (as AFF4_MSB2: no reference path; the coarse tier is an approximation by design)
      mv_nvfp4_msb2(w.c, (const uint8_t*)w.s, w.gmul, w.cols, r0, r1, *xq, y);
      break;
    case Weight::MXFP4_MSB2:
      mv_mxfp4_msb2(w.c, (const uint8_t*)w.s, w.cols, r0, r1, *xq, y);
      break;
    case Weight::MXFP8:
      if (ref && xf) kref_mxfp8(w.c, (const uint8_t*)w.s, w.cols, r0, r1, xf, y);
      else mv_mxfp8(w.c, (const uint8_t*)w.s, w.cols, r0, r1, *xq, y);
      break;
    case Weight::FP8B:
      if (ref && xf) kref_fp8b(w.c, w.s, w.s32, w.cols, r0, r1, xf, y);
      else mv_fp8b(w.c, w.s, w.s32, w.cols, r0, r1, *xq, y);
      break;
    case Weight::BF16:
      for (int r = r0; r < r1; r++) y[r - r0] = dot_bf16((const uint16_t*)w.w + (size_t)r * w.cols, xf, w.cols);
      break;
    case Weight::F16:
      for (int r = r0; r < r1; r++) y[r - r0] = dot_f16((const _Float16*)w.w + (size_t)r * w.cols, xf, w.cols);
      break;
    case Weight::F32: mv_f32((const float*)w.w, w.cols, r0, r1, xf, y); break;
    default: fprintf(stderr, "mv: empty weight\n"); abort();
  }
}

// ---------------------------------------------------------------------------------------------- AFF8S (split planes)
namespace {
// one 64-group of AFF8 bytes (64 elements) <-> its 32 high-plane and 32 low-plane bytes
inline void split_group(const uint8_t* c, uint8_t* h, uint8_t* l) {
  for (int j = 0; j < 16; j++) {
    for (int part = 0; part < 2; part++) {
      const uint8_t a = c[32 * part + j], b = c[32 * part + 16 + j];
      h[16 * part + j] = (uint8_t)((a >> 4) | (b & 0xF0));
      l[16 * part + j] = (uint8_t)((a & 0x0F) | (b << 4));
    }
  }
}
inline void join_group(const uint8_t* h, const uint8_t* l, uint8_t* c) {  // (mv_aff8s_i16's rebuild)
  const uint8x16_t h0 = vld1q_u8(h), h1 = vld1q_u8(h + 16), l0 = vld1q_u8(l), l1 = vld1q_u8(l + 16);
  vst1q_u8(c, vsliq_n_u8(l0, h0, 4));
  vst1q_u8(c + 16, vsriq_n_u8(h0, l0, 4));
  vst1q_u8(c + 32, vsliq_n_u8(l1, h1, 4));
  vst1q_u8(c + 48, vsriq_n_u8(h1, l1, 4));
}
}  // namespace

bool aff8s_split(Weight& w, Pool& pool, std::string& err) {
  if (w.kind != Weight::AFF8 || w.cols % XB) {
    err = "aff8s_split: needs an 8-bit matrix with whole 64-groups";
    return false;
  }
  const int K = w.cols, nblk = (w.rows + 63) / 64, NG = K / XB;
  const size_t half = (size_t)K / 2;
  uint8_t* base = const_cast<uint8_t*>(w.c);
  parallel_for(pool, nblk, [&](int b) {
    static thread_local std::vector<uint8_t> tmp;
    const int r0 = b * 64, nb = std::min(64, w.rows - r0);
    uint8_t* blk = base + (size_t)r0 * K;
    tmp.assign(blk, blk + (size_t)nb * K);
    uint8_t *hp = blk, *lp = blk + (size_t)nb * half;
    for (int i = 0; i < nb; i++)
      for (int g = 0; g < NG; g++)
        split_group(tmp.data() + (size_t)i * K + (size_t)g * XB, hp + (size_t)i * half + 32 * g, lp + (size_t)i * half + 32 * g);
  });
  w.kind = Weight::AFF8S;
  w.srows = w.rows;
  return true;
}

void aff8s_rows(const Weight& w, int r0, int r1, uint8_t* out) {
  const int K = w.cols, NG = K / XB;
  for (int r = r0; r < r1; r++) {
    const uint8_t *h = aff8s_hi(w, r), *l = aff8s_lo(w, r);
    for (int g = 0; g < NG; g++) join_group(h + 32 * g, l + 32 * g, out + (size_t)(r - r0) * K + (size_t)g * XB);
  }
}

Weight aff8s_view(const Weight& w, int r0, int r1, std::vector<uint8_t>& buf) {
  buf.resize((size_t)(r1 - r0) * w.cols);
  aff8s_rows(w, r0, r1, buf.data());
  Weight v = w;
  v.kind = Weight::AFF8;
  v.rows = r1 - r0;
  v.c = buf.data();
  v.s = (const _Float16*)w.s + (size_t)r0 * (w.cols / XB);
  v.b = (const _Float16*)w.b + (size_t)r0 * (w.cols / XB);
  return v;
}

XBuf::~XBuf() { std::free(mem); }
void XBuf::init(int K, Prec p) {
  K = (K + 63) / 64 * 64;
  std::free(mem);
  mem = std::aligned_alloc(64, (xq_bytes(K) + 63) & ~size_t(63));
  xq_bind(q, mem, K, p);
  cap = K;
}
void XBuf::prep(const float* x, int K) {
  DM_WC("xbuf.prep", 1);
  q.K = K;
  xq_prep(q, x);
}

// ---------------------------------------------------------------------------------------------- ResFile
static bool parse_header(int fd, const std::string& path, std::map<std::string, std::string>& cfg,
                         std::map<std::string, ResFile::T>* t, size_t& hdr, size_t& data, std::string& err) {
  char first[64] = {0};
  if (pread(fd, first, 63, 0) <= 0 || strncmp(first, "DMENGRES1 ", 10) != 0) {
    err = path + ": not a DMENGRES1 file";
    return false;
  }
  hdr = strtoull(first + 10, nullptr, 10);
  std::string head(hdr, '\0');
  if (pread(fd, &head[0], hdr, 0) != (ssize_t)hdr) {
    err = "short header in " + path;
    return false;
  }
  std::istringstream in(head);
  std::string line;
  std::getline(in, line);
  data = 0;
  while (std::getline(in, line)) {
    if (line == "end") break;
    std::istringstream ls(line);
    std::string kind;
    ls >> kind;
    if (kind == "cfg") {
      std::string k, v;
      ls >> k;
      std::getline(ls, v);
      if (!v.empty() && v[0] == ' ') v.erase(0, 1);
      cfg[k] = v;
    } else if (kind == "t" && t) {
      std::string n;
      ResFile::T x;
      int nd;
      ls >> n >> x.dtype >> x.off >> x.nbytes >> nd;
      x.shape.resize(nd);
      for (auto& d : x.shape) ls >> d;
      data = std::max(data, x.off + x.nbytes);
      (*t)[n] = x;
    }
  }
  return true;
}

bool ResFile::read_cfg(const std::string& path, std::map<std::string, std::string>& cfg, std::string& err) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    err = "cannot open " + path;
    return false;
  }
  size_t hdr = 0, data = 0;
  bool ok = parse_header(fd, path, cfg, nullptr, hdr, data, err);
  close(fd);
  return ok;
}

bool ResFile::load(const std::string& path, Mem mode, std::string& err) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    err = "cannot open " + path;
    return false;
  }
  size_t data = 0;
  if (!parse_header(fd, path, cfg, &t, hdr, data, err)) {
    close(fd);
    return false;
  }
  size = (data + 16383) & ~size_t(16383);
  mem = mode;
  if (mode == Mem::FILE) {  // mapped, not loaded: the pages stay clean and file-backed (the OS may drop and re-read them)
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < hdr + data) {
      err = "short file " + path;
      close(fd);
      return false;
    }
    map_size = (size_t)st.st_size;
    void* p = mmap(nullptr, map_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
      err = "mmap " + path + ": " + strerror(errno);
      map_size = 0;
      return false;
    }
    map = (uint8_t*)p;
    base = map + hdr;
    return true;
  }
  base = alloc_region(size, mode, &err);
  if (!base) {
    close(fd);
    return false;
  }
  const size_t CH = 64 << 20;  // big sequential reads straight into the (possibly locked) region
  for (size_t o = 0; o < data; o += CH) {
    size_t n = std::min(CH, data - o);
    if (pread(fd, base + o, n, hdr + o) != (ssize_t)n) {
      err = "short read of " + path;
      close(fd);
      return false;
    }
  }
  close(fd);
  return true;
}

ResFile::~ResFile() {
  if (map) munmap(map, map_size);
  else free_region(base, size);
}

const ResFile::T& ResFile::info(const std::string& n) const {
  auto it = t.find(n);
  if (it == t.end()) {
    fprintf(stderr, "tensor missing: %s\n", n.c_str());
    abort();
  }
  return it->second;
}

const float* ResFile::f32(const std::string& n) const {
  if (info(n).dtype != "f32") {
    fprintf(stderr, "%s is %s, expected f32\n", n.c_str(), info(n).dtype.c_str());
    abort();
  }
  return (const float*)ptr(n);
}

Weight ResFile::weight(const std::string& n) const {
  Weight w;
  const bool q4 = has(n + ".q4");
  if (q4 || has(n + ".q")) {
    const T& q = info(n + (q4 ? ".q4" : ".q"));
    const bool four = q4 || (has_cfg("bits") && geti("bits") == 4);
    w.kind = four ? Weight::AFF4 : Weight::AFF8;
    w.rows = (int)q.shape[0];
    w.cols = (int)q.shape[1] * (four ? 2 : 1);
    w.c = (const uint8_t*)ptr(n + (q4 ? ".q4" : ".q"));
    w.s = ptr(n + ".s");
    w.b = ptr(n + ".b");
    return w;
  }
  const T& x = info(n);
  w.rows = (int)x.shape[0];
  w.cols = 1;
  for (size_t i = 1; i < x.shape.size(); i++) w.cols *= (int)x.shape[i];
  if (x.dtype == "bf16") w.kind = Weight::BF16;
  else if (x.dtype == "f32") w.kind = Weight::F32;
  else {
    fprintf(stderr, "%s: unsupported dtype %s\n", n.c_str(), x.dtype.c_str());
    abort();
  }
  w.w = ptr(n);
  return w;
}

Weight ResFile::bf16_row(const std::string& n) const {
  const T& x = info(n);
  Weight w;
  w.kind = Weight::BF16;
  w.rows = 1;
  w.cols = 1;
  for (long d : x.shape) w.cols *= (int)d;
  w.w = ptr(n);
  return w;
}

long ResFile::geti(const std::string& k) const {
  auto it = cfg.find(k);
  if (it == cfg.end()) {
    fprintf(stderr, "cfg missing: %s\n", k.c_str());
    abort();
  }
  return strtol(it->second.c_str(), nullptr, 10);
}
double ResFile::getf(const std::string& k) const { return strtod(cfg.at(k).c_str(), nullptr); }
std::string ResFile::gets(const std::string& k) const { return cfg.at(k); }

// ---------------------------------------------------------------------------------------------- embedding rows
bool EmbedRows::open(const std::string& path, long offset, int hidden, std::string& err) {
  fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    err = "cannot open " + path;
    return false;
  }
  off = offset;
  H = hidden;
  return true;
}

void EmbedRows::row(int tok, float* out) const {
  std::vector<uint16_t> r(H);
  if (pread(fd, r.data(), 2 * (size_t)H, off + (long)tok * 2 * H) != 2 * H) {
    fprintf(stderr, "embedding read failed for token %d\n", tok);
    abort();
  }
  for (int i = 0; i < H; i++) out[i] = bf16_to_f32(r[i]);
}

EmbedRows::~EmbedRows() {
  if (fd >= 0) close(fd);
}

// ---------------------------------------------------------------------------------------------- row phases
namespace {
// The claim schedule of the row phases. The rows of the jobs, in order, are cut into units of chunk / 4 rows (each job's
// last unit may be shorter); claims take 4 units while more than 4 units per thread remain, then single units, so the
// last claims are short and a slow core (an efficiency core) holds the join for a quarter of a chunk instead of a whole
// one. Every row is still computed by one mv call on one thread: the rows' bits do not depend on the schedule.
struct RowSched {
  int ur = 1, nb = 0, claims = 0;
  const int* ustart = nullptr;  // [n + 1] unit prefix over the jobs
  int n = 0;
  void init(const Job* jobs, int nj, int chunk, int nthreads, int* us) {
    ur = std::max(1, chunk / 4);
    n = nj;
    ustart = us;
    us[0] = 0;
    for (int i = 0; i < nj; i++) us[i + 1] = us[i] + (jobs[i].w->rows + ur - 1) / ur;
    const int U = us[nj], tail = 4 * nthreads;
    nb = U > tail ? (U - tail) / 4 : 0;
    claims = nb + (U - 4 * nb);
  }
  // claim i -> units [u0, u1)
  void units(int i, int& u0, int& u1) const {
    if (i < nb) u0 = 4 * i, u1 = u0 + 4;
    else u0 = 4 * nb + (i - nb), u1 = u0 + 1;
  }
};
// rows of units [u0, u1): one mv call per job they cover
inline void run_units(const Job* jobs, const RowSched& S, int u0, int u1, bool ref) {
  int i = 0;
  while (u0 >= S.ustart[i + 1]) i++;
  while (u0 < u1) {
    const int e = std::min(u1, S.ustart[i + 1]);
    const Job& J = jobs[i];
    const int r0 = (u0 - S.ustart[i]) * S.ur, r1 = std::min(J.w->rows, (e - S.ustart[i]) * S.ur);
    mv(*J.w, r0, r1, J.xq, J.xf, J.out + r0, ref);
    u0 = e;
    i++;
  }
}

}  // namespace
std::atomic<const std::atomic<int>*> g_rows_stop{nullptr};
namespace {

struct RowsCtx {
  const Job* j;
  bool ref;
  RowSched S;
  alignas(128) std::atomic<int> next{0};
};
void phase_rows(void* p, int, int) {
  RowsCtx& C = *(RowsCtx*)p;
  for (int ch; (ch = C.next.fetch_add(1, std::memory_order_relaxed)) < C.S.claims;) {
    if (rows_stop()) break;
    int u0, u1;
    C.S.units(ch, u0, u1);
    run_units(C.j, C.S, u0, u1, C.ref);
  }
}
}  // namespace

void run_rows(Pool& pool, const Job* jobs, int n, int chunk, bool ref, double* bytes) {
  RowsCtx C;
  C.j = jobs;
  C.ref = ref;
  int small[65];
  std::vector<int> big;
  if (n > 64) big.resize(n + 1);
  C.S.init(jobs, n, chunk, pool.size(), n > 64 ? big.data() : small);
  if (bytes)
    for (int i = 0; i < n; i++) *bytes += (double)jobs[i].w->bytes();
  pool.run_any(phase_rows, &C);
}

namespace {
struct RowsQCtx {
  const Job* j;
  bool ref;
  RowSched S;
  XBuf* const* qs;
  const float* const* xs;
  int qstart[9];  // block prefix over the inputs
  const int8_t* jq;  // per job: the input (0..7) its rows wait for, or -1 (an input not quantised in this call)
  std::atomic<int> left[8];
  alignas(128) std::atomic<int> next{0};
};
void phase_rows_q(void* p, int, int) {
  RowsQCtx& C = *(RowsQCtx*)p;
  const int nqb = C.qstart[8], total = nqb + C.S.claims;
  for (int ch; (ch = C.next.fetch_add(1, std::memory_order_relaxed)) < total;) {
    if (ch < nqb) {
      int i = 0;
      while (ch >= C.qstart[i + 1]) i++;
      const int b = ch - C.qstart[i];
      xq_block(C.qs[i]->q, b, C.xs[i] + XB * b);
      C.left[i].fetch_sub(1, std::memory_order_release);
      continue;
    }
    if (rows_stop()) break;
    int u0, u1;
    C.S.units(ch - nqb, u0, u1);
    int i = 0;
    while (u0 >= C.S.ustart[i + 1]) i++;
    while (u0 < u1) {  // run_units, each job's rows after only its own input's blocks
      const int e = std::min(u1, C.S.ustart[i + 1]);
      if (C.jq[i] >= 0)  // only this job's own input: the other inputs' blocks may still be in progress
        while (C.left[C.jq[i]].load(std::memory_order_acquire) > 0) __builtin_arm_yield();
      const Job& J = C.j[i];
      const int r0 = (u0 - C.S.ustart[i]) * C.S.ur, r1 = std::min(J.w->rows, (e - C.S.ustart[i]) * C.S.ur);
      mv(*J.w, r0, r1, J.xq, J.xf, J.out + r0, C.ref);
      u0 = e;
      i++;
    }
  }
}

struct PostCtx {
  const Job* j;
  int chunk, nch;
  bool ref;
  void (*post)(void*, int, int);
  void* ctx;
  alignas(128) std::atomic<int> next{0};
};
void phase_rows_post(void* p, int, int) {
  PostCtx& C = *(PostCtx*)p;
  for (int ch; (ch = C.next.fetch_add(1, std::memory_order_relaxed)) < C.nch;) {
    const int r0 = ch * C.chunk, r1 = std::min(C.j->w->rows, r0 + C.chunk);
    mv(*C.j->w, r0, r1, C.j->xq, C.j->xf, C.j->out + r0, C.ref);
    C.post(C.ctx, r0, r1);
  }
}
}  // namespace

void run_rows_q(Pool& pool, const Job* jobs, int n, int chunk, bool ref, double* bytes, XBuf* const* qs, const float* const* xs,
                const int* Ks, int nq) {
  if (ref || nq > 8) {  // the reference path reads fp32 inputs; or more inputs than the context holds: prep first
    for (int i = 0; i < nq; i++) qs[i]->prep(xs[i], Ks[i]);
    run_rows(pool, jobs, n, chunk, ref, bytes);
    return;
  }
  RowsQCtx C;
  C.j = jobs;
  C.ref = ref;
  C.qs = qs;
  C.xs = xs;
  int small[65];
  std::vector<int> big;
  if (n > 64) big.resize(n + 1);
  C.S.init(jobs, n, chunk, pool.size(), n > 64 ? big.data() : small);
  if (bytes)
    for (int i = 0; i < n; i++) *bytes += (double)jobs[i].w->bytes();
  C.qstart[0] = 0;
  for (int i = 0; i < 8; i++) {
    const int nb = i < nq ? Ks[i] / XB : 0;
    if (i < nq) qs[i]->q.K = Ks[i];
    C.qstart[i + 1] = C.qstart[i] + nb;
    C.left[i].store(nb, std::memory_order_relaxed);
  }
  int8_t jsmall[64];
  std::vector<int8_t> jbig;
  if (n > 64) jbig.resize(n);
  int8_t* jq = n > 64 ? jbig.data() : jsmall;
  for (int k = 0; k < n; k++) {
    jq[k] = -1;
    for (int i = 0; i < nq; i++)
      if (jobs[k].xq == &qs[i]->q) jq[k] = (int8_t)i;
  }
  C.jq = jq;
  pool.run_any(phase_rows_q, &C);
}

void run_rows_post(Pool& pool, const Job& job, int chunk, bool ref, double* bytes, void (*post)(void*, int, int), void* ctx) {
  PostCtx C;
  C.j = &job;
  C.chunk = chunk;
  C.nch = (job.w->rows + chunk - 1) / chunk;
  C.ref = ref;
  C.post = post;
  C.ctx = ctx;
  if (bytes) *bytes += (double)job.w->bytes();
  pool.run_any(phase_rows_post, &C);
}

void mv_multi(const Weight& w, int r0, int r1, const XQ* const* xq, const float* const* xf, int n, float* const* y, bool ref) {
  if (w.kind == Weight::AFF4) {
    DM_WC("mv_multi.aff4.row_pos", (uint64_t)(r1 - r0) * n);
    DM_WC("mv_multi.aff4.calls", 1);
  } else if (w.kind == Weight::AFF8) {
    DM_WC("mv_multi.aff8.row_pos", (uint64_t)(r1 - r0) * n);
    DM_WC("mv_multi.aff8.calls", 1);
  } else {
    DM_WC("mv_multi.other.row_pos", (uint64_t)(r1 - r0) * n);
    DM_WC("mv_multi.other.calls", 1);
  }
  const bool i16 = !ref && n > 1 && xq && xq[0]->prec == Prec::I16;
  const bool i8 = !ref && n > 1 && xq && xq[0]->prec == Prec::I8;
  // AFF8/AFF4: up to 4 inputs per pass over the rows (5-8: two passes, the second from cache) in I16; I8/others: 8 per pass.
  const bool aff_i16 = i16 && (w.kind == Weight::AFF8 || w.kind == Weight::AFF8S || w.kind == Weight::AFF4 || w.kind == Weight::AFF4_MSB2);
  const int per = !aff_i16 ? 8 : n <= 4 ? n : (n <= 8 ? (n + 1) / 2 : 4);
  for (int k0 = 0; k0 < n; k0 += per) {
    const int k = std::min(per, n - k0);
    float* ys[8];
    for (int i = 0; i < k; i++) ys[i] = y[k0 + i];
    if (w.kind == Weight::AFF8S) {  // the rows' AFF8 bytes rebuilt, then the AFF8 paths
      static thread_local std::vector<uint8_t> buf;
      const Weight v = aff8s_view(w, r0, r1, buf);
      const XQ* const* xk = xq ? xq + k0 : nullptr;
      const float* const* fk = xf ? xf + k0 : nullptr;
      mv_multi(v, 0, r1 - r0, xk, fk, k, ys, ref);
    } else if (i16 && w.kind == Weight::AFF8) {
      mv_aff8_multi(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i16 && w.kind == Weight::AFF4) {
      mv_aff4_multi(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i16 && w.kind == Weight::AFF4_MSB2) {
      mv_aff4_msb2_multi(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i8 && w.kind == Weight::AFF8) {
      mv_aff8_multi_i8(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i8 && w.kind == Weight::AFF4) {
      mv_aff4_multi_i8(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i8 && w.kind == Weight::AFF4_MSB2) {
      mv_aff4_msb2_multi_i8(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i16 && w.kind == Weight::NVFP4) {
      mv_nvfp4_multi(w.c, (const uint8_t*)w.s, w.gmul, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i16 && w.kind == Weight::NVFP4_MSB2) {
      mv_nvfp4_msb2_multi(w.c, (const uint8_t*)w.s, w.gmul, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i8 && w.kind == Weight::NVFP4) {
      mv_nvfp4_multi_i8(w.c, (const uint8_t*)w.s, w.gmul, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i8 && w.kind == Weight::NVFP4_MSB2) {
      mv_nvfp4_msb2_multi_i8(w.c, (const uint8_t*)w.s, w.gmul, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i16 && w.kind == Weight::MXFP4) {
      mv_mxfp4_multi(w.c, (const uint8_t*)w.s, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i16 && w.kind == Weight::MXFP4_MSB2) {
      mv_mxfp4_msb2_multi(w.c, (const uint8_t*)w.s, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i8 && w.kind == Weight::MXFP4) {
      mv_mxfp4_multi_i8(w.c, (const uint8_t*)w.s, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i8 && w.kind == Weight::MXFP4_MSB2) {
      mv_mxfp4_msb2_multi_i8(w.c, (const uint8_t*)w.s, w.cols, r0, r1, xq + k0, k, ys);
    } else if (i16 && w.kind == Weight::MXFP8) {
      mv_mxfp8_multi(w.c, (const uint8_t*)w.s, w.cols, r0, r1, xq + k0, k, ys);
    } else if (!ref && n > 1 && xq && w.kind == Weight::FP8B) {  // (the fp16 plane: every precision has it)
      mv_fp8b_multi(w.c, w.s, w.s32, w.cols, r0, r1, xq + k0, k, ys);
    } else {
      for (int i = 0; i < k; i++) mv(w, r0, r1, xq ? xq[k0 + i] : nullptr, xf ? xf[k0 + i] : nullptr, ys[i], ref);
    }
  }
}

namespace {
struct RowsNCtx {
  const JobN* j;
  int n, chunk;
  bool ref;
  int* start;
  const size_t* ld;  // [n] a job's output stride when its outputs are one strided matrix (out[k] = out[0] + k ld), else 0
  alignas(128) std::atomic<int> next{0};
};
void phase_rows_n(void* p, int, int) {
  RowsNCtx& C = *(RowsNCtx*)p;
  const int total = C.start[C.n];
  static thread_local std::vector<float> tmp;
  static thread_local std::vector<float*> ys;
  for (int ch; (ch = C.next.fetch_add(1, std::memory_order_relaxed)) < total;) {
    if (rows_stop()) break;  // (a run-ahead's products: what the read it waits for made moot)
    int i = 0;
    while (ch >= C.start[i + 1]) i++;
    const JobN& J = C.j[i];
    const Weight& w = *J.w;
    const int r0 = J.r0 + (ch - C.start[i]) * C.chunk, r1 = std::min(J.r1 < 0 ? w.rows : J.r1, r0 + C.chunk);
    if (!C.ref && J.xb && (w.kind == Weight::AFF8 || w.kind == Weight::AFF8S || w.kind == Weight::AFF4) && !(r0 & 3) && !(r1 & 3) &&
        w.cols % XB == 0) {
      const size_t ld = C.ld[i];
      if (ld && w.kind != Weight::AFF8S) {  // the outputs in place (the same kernel and bits; no staged copy)
        if (w.kind == Weight::AFF4)
          gemm_aff4_i16(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, *J.xb, 0, J.n, J.out[0] + r0, ld);
        else
          gemm_aff8_i16(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, *J.xb, 0, J.n, J.out[0] + r0, ld);
        continue;
      }
      tmp.resize((size_t)J.n * C.chunk);
      if (w.kind == Weight::AFF8S) {  // the rows' AFF8 bytes rebuilt, then the same gemm
        static thread_local std::vector<uint8_t> buf;
        const Weight v = aff8s_view(w, r0, r1, buf);
        gemm_aff8_i16(v.c, (const _Float16*)v.s, (const _Float16*)v.b, v.cols, 0, r1 - r0, *J.xb, 0, J.n, tmp.data(), C.chunk);
      } else if (w.kind == Weight::AFF4) {  // a 4-bit resident (phone-small): gemm_aff4_i16, the one-vector kernel's bits
        gemm_aff4_i16(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, *J.xb, 0, J.n, tmp.data(), C.chunk);
      } else {
        gemm_aff8_i16(w.c, (const _Float16*)w.s, (const _Float16*)w.b, w.cols, r0, r1, *J.xb, 0, J.n, tmp.data(), C.chunk);
      }
      for (int k = 0; k < J.n; k++) std::memcpy(J.out[k] + r0, tmp.data() + (size_t)k * C.chunk, sizeof(float) * (r1 - r0));
      DM_WC("rows_n.staged_bytes", (uint64_t)J.n * (r1 - r0) * 4);
      continue;
    }
    ys.resize(J.n);
    for (int k = 0; k < J.n; k++) ys[k] = J.out[k] + r0;
    mv_multi(w, r0, r1, J.xq, J.xf, J.n, ys.data(), C.ref);
  }
}
}  // namespace

void run_rows_n(Pool& pool, const JobN* jobs, int nj, int chunk, bool ref, double* bytes) {
  RowsNCtx C;
  C.j = jobs;
  C.n = nj;
  C.chunk = chunk;
  C.ref = ref;
  std::vector<int> start(nj + 1);
  std::vector<size_t> ld(nj, 0);
  C.start = start.data();
  C.ld = ld.data();
  C.start[0] = 0;
  for (int i = 0; i < nj; i++) {
    const JobN& J = jobs[i];
    if (J.n == 1) ld[i] = (size_t)J.w->rows;  // (one position: the stride is never used)
    else if (J.n >= 2 && J.out[1] > J.out[0]) {  // one strided output matrix (a prefill's projections, a verify's positions)
      const size_t d = (size_t)(J.out[1] - J.out[0]);
      bool same = d >= (size_t)J.w->rows;
      for (int k = 2; k < J.n && same; k++) same = J.out[k] == J.out[0] + (size_t)k * d;
      if (same) ld[i] = d;
    }
    C.start[i + 1] = C.start[i] + (std::max(0, (jobs[i].r1 < 0 ? jobs[i].w->rows : jobs[i].r1) - jobs[i].r0) + chunk - 1) / chunk;
    if (bytes) *bytes += (double)jobs[i].w->bytes();
  }
  pool.run_any(phase_rows_n, &C);
}

// ---------------------------------------------------------------------------------------------- numerics
// The arithmetic is written out, so it does not depend on where the compiler inlines or vectorises this function: 16 at
// a time with fused multiply-adds into four accumulators; then the tail, as the engine's reference out-of-line build
// computes it: products rounded and added in order for whole groups of 4, fused multiply-adds for the last 0-3.
float dot_bf16(const uint16_t* w, const float* x, int n) {
#pragma clang fp contract(off)
  float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    uint16x8_t v0 = vld1q_u16(w + i), v1 = vld1q_u16(w + i + 8);
    a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v0), 16)), vld1q_f32(x + i));
    a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_high_n_u16(v0, 16)), vld1q_f32(x + i + 4));
    a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v1), 16)), vld1q_f32(x + i + 8));
    a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_high_n_u16(v1, 16)), vld1q_f32(x + i + 12));
  }
  float t = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
  for (const int n4 = i + ((n - i) & ~3); i < n4; i++) {
    const float p = bf16_to_f32(w[i]) * x[i];
    t = t + p;
  }
  for (; i < n; i++) t = __builtin_fmaf(bf16_to_f32(w[i]), x[i], t);
  return t;
}

float dot_f16(const _Float16* w, const float* x, int n) {  // fp32 accumulation
  float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const float16x8_t v0 = vld1q_f16((const float16_t*)w + i), v1 = vld1q_f16((const float16_t*)w + i + 8);
    a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(v0)), vld1q_f32(x + i));
    a1 = vfmaq_f32(a1, vcvt_high_f32_f16(v0), vld1q_f32(x + i + 4));
    a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(v1)), vld1q_f32(x + i + 8));
    a3 = vfmaq_f32(a3, vcvt_high_f32_f16(v1), vld1q_f32(x + i + 12));
  }
  float t = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
  for (; i < n; i++) t += (float)w[i] * x[i];
  return t;
}

// ---------------------------------------------------------------------------------------------- reference kernels
void kref_aff8(const Weight& w, int r0, int r1, const float* x, float* y) {
  const int K = w.cols, NG = K / 64;
  const _Float16* s = (const _Float16*)w.s;
  const _Float16* b = (const _Float16*)w.b;
  for (int r = r0; r < r1; r++) {
    const uint8_t* c = w.c + (size_t)r * K;
    double t = 0;
    for (int g = 0; g < NG; g++) {
      float d = 0, sx = 0;
      for (int i = 0; i < 64; i++) {
        d += (float)c[64 * g + i] * x[64 * g + i];
        sx += x[64 * g + i];
      }
      t += (float)s[(size_t)r * NG + g] * d + (float)b[(size_t)r * NG + g] * sx;
    }
    y[r - r0] = (float)t;
  }
}

// the same for 4-bit codes (element 2j in the low nibble of byte j): w = code * scale + bias per group of 64
void kref_aff4(const Weight& w, int r0, int r1, const float* x, float* y) {
  const int K = w.cols, NG = K / 64;
  const _Float16* s = (const _Float16*)w.s;
  const _Float16* b = (const _Float16*)w.b;
  for (int r = r0; r < r1; r++) {
    const uint8_t* c = w.c + (size_t)r * (K / 2);
    double t = 0;
    for (int g = 0; g < NG; g++) {
      float d = 0, sx = 0;
      for (int i = 0; i < 64; i++) {
        const int k = 64 * g + i;
        d += (float)((c[k >> 1] >> ((k & 1) * 4)) & 15) * x[k];
        sx += x[k];
      }
      t += (float)s[(size_t)r * NG + g] * d + (float)b[(size_t)r * NG + g] * sx;
    }
    y[r - r0] = (float)t;
  }
}

static float e4m3(uint8_t b) {
  int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v = e == 0 ? std::ldexp((float)m / 8.f, -6) : std::ldexp(1.f + (float)m / 8.f, e - 7);
  return s ? -v : v;
}
static const float E2M1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};

void kref_nvfp4(const uint8_t* codes, const uint8_t* sc, float gmul, int K, int r0, int r1, const float* x, float* y) {
  const int NG = K / 16;
  for (int r = r0; r < r1; r++) {
    const uint8_t* c = codes + (size_t)r * (K / 2);
    const uint8_t* s = sc + (size_t)r * NG;
    float t = 0;
    for (int g = 0; g < NG; g++) {
      float d = 0;
      for (int i = 0; i < 16; i++) {
        int j = 16 * g + i;
        uint8_t b = c[j / 2];
        d += E2M1[(j & 1) ? (b >> 4) : (b & 15)] * x[j];
      }
      t += d * e4m3(s[g]);
    }
    y[r - r0] = t * gmul;
  }
}

void kref_fp8b(const uint8_t* codes, const void* sc, bool f32, int K, int r0, int r1, const float* x, float* y) {
  const int NB = K / 128;
  for (int r = r0; r < r1; r++) {
    const uint8_t* c = codes + (size_t)r * K;
    const size_t s0 = (size_t)(r / 128) * NB;
    float t = 0;
    for (int b = 0; b < NB; b++) {
      float d = 0;
      for (int i = 0; i < 128; i++) d += e4m3(c[128 * b + i]) * x[128 * b + i];
      float scale;
      if (f32) {
        scale = ((const float*)sc)[s0 + b];
      } else {
        const uint32_t u = (uint32_t)((const uint16_t*)sc)[s0 + b] << 16;
        std::memcpy(&scale, &u, 4);
      }
      t += d * scale;
    }
    y[r - r0] = t;
  }
}

void kref_mxfp8(const uint8_t* codes, const uint8_t* sc, int K, int r0, int r1, const float* x, float* y) {
  const int NG = K / 32;
  for (int r = r0; r < r1; r++) {
    const uint8_t* c = codes + (size_t)r * K;
    const uint8_t* s = sc + (size_t)r * NG;
    float t = 0;
    for (int g = 0; g < NG; g++) {
      float d = 0;
      for (int i = 0; i < 32; i++) d += e4m3(c[32 * g + i]) * x[32 * g + i];
      t += d * std::ldexp(1.f, (int)s[g] - 127);
    }
    y[r - r0] = t;
  }
}

void quant_aff8(Pool& pool, const uint16_t* W, int R, int K, uint8_t* c, _Float16* sc, _Float16* bi) {
  const int NG = K / 64;
  parallel_for(pool, R, [&](int r) {
    for (int g = 0; g < NG; g++) {
      const uint16_t* w = W + (size_t)r * K + 64 * g;
      float mn = INFINITY, mx = -INFINITY;
      for (int i = 0; i < 64; i++) {
        const float v = bf16_to_f32(w[i]);
        mn = std::min(mn, v), mx = std::max(mx, v);
      }
      const _Float16 b = (_Float16)mn, s = (_Float16)((mx - mn) / 255.f);
      const float bf = (float)b, sf = (float)s;
      sc[(size_t)r * NG + g] = s;
      bi[(size_t)r * NG + g] = b;
      for (int i = 0; i < 64; i++) {
        const float q = sf > 0 ? std::round((bf16_to_f32(w[i]) - bf) / sf) : 0.f;
        c[(size_t)r * K + 64 * g + i] = (uint8_t)std::min(255.f, std::max(0.f, q));
      }
    }
  });
}

void OwnedAff8::from_bf16(Pool& pool, const uint16_t* bf16, int R, int K) {
  c.assign((size_t)R * K, 0);
  s.assign((size_t)R * (K / 64), (_Float16)0);
  b.assign((size_t)R * (K / 64), (_Float16)0);
  quant_aff8(pool, bf16, R, K, c.data(), s.data(), b.data());
  w = Weight();
  w.kind = Weight::AFF8;
  w.rows = R;
  w.cols = K;
  w.c = c.data();
  w.s = s.data();
  w.b = b.data();
}

}  // namespace dm
