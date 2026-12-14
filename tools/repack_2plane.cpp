// Standalone 2-plane store repacker: a layer file of 4-bit expert records (AFF4, NVFP4, MXFP4) -> the same records as
// [Plane 0 | Plane 1] (0.000% disk bloat), plus the plane map the store reads beside it (OUT.tpmap; src/core/store.cpp,
// "the 2-plane store").
//
// A record is a sequence of segments: code regions (4-bit nibbles, a multiple of 32 bytes) and raw bytes (scales, biases,
// an NVFP4 trailer, padding). Plane 0 = every segment in record order, a code region as its nibbles' high two bits
// (half its bytes: the sign + magnitude MSB of an E2M1 code; AFF4's top two bits), a raw segment as is; Plane 1 = the
// code regions' low two bits, in the same order. Per 32 code bytes c[0..32) a plane holds 16 bytes p[0..16): p[i] =
// 2-bit fields of c[i] & 15, c[i] >> 4, c[16 + i] & 15, c[16 + i] >> 4, from bit 0 up (kernels.h tp_split_codes).
//
// Verified per expert: both planes -> the record bit for bit; Plane 0 alone -> the record with every code's low two bits
// 0 and every raw byte exact (the coarse tier the *_MSB2 kernels read); that + Plane 1 -> the record bit for bit.
//
//   repack_2plane IN OUT H I [experts]                                  AFF4: 3 matrices of H x I / I x H, each
//                                                                       [codes | fp16 scales and biases] (the original form)
//   repack_2plane --fmt aff4  [--experts N] IN OUT H I                  the same
//   repack_2plane --fmt mxfp4 [--rec R] [--experts N] IN OUT H I        the mxfp4_g32 record (store.cpp parse_expert_format):
//                                                                       [gate_up codes | scales | down codes | scales];
//                                                                       --rec: the stored record size (page-rounded)
//   repack_2plane --fmt nvfp4 --rec R --gu-c A --dn-c B [--up-c C] [--experts N] IN OUT H I
//                                                                       NVFP4 (E4M3 per 16): gate_up codes at A (fused
//                                                                       [2I, H]; with --up-c, gate [I, H] and up at C), down
//                                                                       codes [H, I] at B; the rest (scales, trailer) raw
//   repack_2plane --rec R --codes OFF:BYTES[,OFF:BYTES...] [--experts N] IN OUT
//                                                                       any 4-bit layout: the code regions given, the rest raw
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Seg {
  size_t off, n;
  bool codes;
  size_t p0_off = 0, p1_off = 0;
};

// scalar (independent of the engine's NEON versions in kernels.cpp, so the tool checks the layout's definition)
void split_codes(const uint8_t* c, size_t n, uint8_t* p0, uint8_t* p1) {
  for (size_t g = 0; g < n / 32; g++) {
    for (int i = 0; i < 16; i++) {
      const uint8_t a = c[32 * g + i], b = c[32 * g + 16 + i];
      const uint8_t q[4] = {(uint8_t)(a & 15), (uint8_t)(a >> 4), (uint8_t)(b & 15), (uint8_t)(b >> 4)};
      uint8_t h = 0, l = 0;
      for (int k = 0; k < 4; k++) {
        h |= (uint8_t)((q[k] >> 2) << (2 * k));
        l |= (uint8_t)((q[k] & 3) << (2 * k));
      }
      p0[16 * g + i] = h;
      p1[16 * g + i] = l;
    }
  }
}
// p1 null: the coarse tier (low two bits 0)
void join_codes(const uint8_t* p0, const uint8_t* p1, size_t n, uint8_t* c) {
  for (size_t g = 0; g < n / 32; g++) {
    for (int i = 0; i < 16; i++) {
      const uint8_t h = p0[16 * g + i], l = p1 ? p1[16 * g + i] : 0;
      uint8_t q[4];
      for (int k = 0; k < 4; k++) q[k] = (uint8_t)((((h >> (2 * k)) & 3) << 2) | ((l >> (2 * k)) & 3));
      c[32 * g + i] = (uint8_t)(q[0] | (q[1] << 4));
      c[32 * g + 16 + i] = (uint8_t)(q[2] | (q[3] << 4));
    }
  }
}

bool read_all(int fd, uint8_t* p, size_t n, off_t off) {
  size_t got = 0;
  while (got < n) {
    const ssize_t r = pread(fd, p + got, n - got, off + (off_t)got);
    if (r <= 0) return false;
    got += (size_t)r;
  }
  return true;
}
bool write_all(int fd, const uint8_t* p, size_t n, off_t off) {
  size_t put = 0;
  while (put < n) {
    const ssize_t r = pwrite(fd, p + put, n - put, off + (off_t)put);
    if (r <= 0) return false;
    put += (size_t)r;
  }
  return true;
}

int usage(const char* a0) {
  fprintf(stderr,
          "usage: %s IN OUT H I [experts]                                       (AFF4)\n"
          "       %s --fmt aff4|mxfp4 [--rec R] [--experts N] IN OUT H I\n"
          "       %s --fmt nvfp4 --rec R --gu-c A --dn-c B [--up-c C] [--experts N] IN OUT H I\n"
          "       %s --rec R --codes OFF:BYTES[,OFF:BYTES...] [--experts N] IN OUT\n",
          a0, a0, a0, a0);
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  std::string fmt, codes_arg;
  long long rec_arg = -1, gu_c = -1, up_c = -1, dn_c = -1;
  int limit_ne = 0;
  std::vector<std::string> pos;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
    const char* v = nullptr;
    if (a == "--fmt" && (v = val())) fmt = v;
    else if (a == "--rec" && (v = val())) rec_arg = atoll(v);
    else if (a == "--gu-c" && (v = val())) gu_c = atoll(v);
    else if (a == "--up-c" && (v = val())) up_c = atoll(v);
    else if (a == "--dn-c" && (v = val())) dn_c = atoll(v);
    else if (a == "--codes" && (v = val())) codes_arg = v;
    else if (a == "--experts" && (v = val())) limit_ne = atoi(v);
    else if (a.size() > 1 && a[0] == '-' && a[1] == '-') return usage(argv[0]);
    else pos.push_back(a);
  }
  const bool generic = fmt.empty() && !codes_arg.empty();
  if (fmt.empty() && !generic) fmt = "aff4";  // the original command line
  if (pos.size() < 2) return usage(argv[0]);
  const std::string in_path = pos[0], out_path = pos[1];
  int H = 0, I = 0;
  if (!generic) {
    if (pos.size() < 4) return usage(argv[0]);
    H = atoi(pos[2].c_str());
    I = atoi(pos[3].c_str());
    if (pos.size() > 4 && !limit_ne) limit_ne = atoi(pos[4].c_str());
    if (H <= 0 || I <= 0 || H % 64 || I % 64) {
      fprintf(stderr, "H and I must be positive multiples of 64\n");
      return 2;
    }
  }

  // the code regions (record offset, bytes) and the record size
  std::vector<std::pair<size_t, size_t>> cr;
  size_t rec = 0;
  const size_t n = (size_t)H * I;
  if (generic) {
    if (rec_arg <= 0) return usage(argv[0]);
    rec = (size_t)rec_arg;
    for (size_t p = 0; p < codes_arg.size();) {
      size_t q = codes_arg.find(',', p);
      if (q == std::string::npos) q = codes_arg.size();
      const std::string t = codes_arg.substr(p, q - p);
      const size_t c = t.find(':');
      if (c == std::string::npos) return usage(argv[0]);
      cr.push_back({(size_t)atoll(t.substr(0, c).c_str()), (size_t)atoll(t.substr(c + 1).c_str())});
      p = q + 1;
    }
  } else if (fmt == "aff4") {
    const size_t mc = n / 2, mb = mc + (n / 64) * 4;
    for (int m = 0; m < 3; m++) cr.push_back({(size_t)m * mb, mc});
    rec = 3 * mb;
    if (rec_arg > 0 && (size_t)rec_arg != rec) {
      fprintf(stderr, "aff4: --rec %lld differs from the layout's %zu\n", rec_arg, rec);
      return 2;
    }
  } else if (fmt == "mxfp4") {  // parse_expert_format mxfp4_g32
    const size_t gu_s = n, dn = gu_s + 2 * n / 32, dn_s = dn + n / 2, used = dn_s + n / 32;
    cr.push_back({0, n});
    cr.push_back({dn, n / 2});
    rec = rec_arg > 0 ? (size_t)rec_arg : used;
    if (rec < used) {
      fprintf(stderr, "mxfp4: --rec %zu below the layout's %zu bytes\n", rec, used);
      return 2;
    }
  } else if (fmt == "nvfp4") {
    if (rec_arg <= 0 || gu_c < 0 || dn_c < 0) return usage(argv[0]);
    rec = (size_t)rec_arg;
    cr.push_back({(size_t)gu_c, up_c >= 0 ? n / 2 : n});  // fused gate_up [2I, H]: 2I x H / 2 bytes
    if (up_c >= 0) cr.push_back({(size_t)up_c, n / 2});
    cr.push_back({(size_t)dn_c, n / 2});
  } else {
    return usage(argv[0]);
  }

  // segments: the code regions in order, the gaps raw
  std::sort(cr.begin(), cr.end());
  std::vector<Seg> seg;
  size_t at = 0;
  for (const auto& r : cr) {
    const size_t o = r.first, b = r.second;
    if (b == 0 || b % 32 || o < at || o + b > rec) {
      fprintf(stderr, "bad code region %zu:%zu (a multiple of 32 bytes, inside the record of %zu, not overlapping)\n", o, b, rec);
      return 2;
    }
    if (o > at) seg.push_back({at, o - at, false});
    seg.push_back({o, b, true});
    at = o + b;
  }
  if (at < rec) seg.push_back({at, rec - at, false});
  size_t p0_bytes = 0, p1_bytes = 0;
  for (Seg& g : seg) {
    g.p0_off = p0_bytes;
    p0_bytes += g.codes ? g.n / 2 : g.n;
    if (g.codes) {
      g.p1_off = p1_bytes;
      p1_bytes += g.n / 2;
    }
  }
  if (seg.size() > 16) {
    fprintf(stderr, "%zu segments: the store takes at most 16\n", seg.size());
    return 2;
  }

  const int fd_in = open(in_path.c_str(), O_RDONLY);
  if (fd_in < 0) {
    perror("open input");
    return 1;
  }
  const off_t fsz = lseek(fd_in, 0, SEEK_END);
  if (fsz <= 0 || fsz % (off_t)rec) {
    fprintf(stderr, "%s: %lld bytes is not a whole number of %zu-byte records (--rec?)\n", in_path.c_str(), (long long)fsz, rec);
    close(fd_in);
    return 1;
  }
  int ne = (int)(fsz / (off_t)rec);
  if (limit_ne > 0 && limit_ne < ne) ne = limit_ne;
  const int fd_out = open(out_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (fd_out < 0) {
    perror("open output");
    close(fd_in);
    return 1;
  }

  std::vector<uint8_t> r(rec), planes(rec), back(rec), coarse(rec);
  size_t bad_full = 0, bad_coarse = 0, bad_inc = 0;
  for (int e = 0; e < ne; e++) {
    if (!read_all(fd_in, r.data(), rec, (off_t)e * (off_t)rec)) {
      fprintf(stderr, "short read at expert %d\n", e);
      return 1;
    }
    uint8_t* P0 = planes.data();
    uint8_t* P1 = planes.data() + p0_bytes;
    for (const Seg& g : seg) {
      if (g.codes) split_codes(r.data() + g.off, g.n, P0 + g.p0_off, P1 + g.p1_off);
      else std::memcpy(P0 + g.p0_off, r.data() + g.off, g.n);
    }
    if (!write_all(fd_out, planes.data(), rec, (off_t)e * (off_t)rec)) {
      perror("pwrite");
      return 1;
    }
    // both planes -> the record; Plane 0 alone -> the coarse record; coarse + Plane 1 -> the record
    for (const Seg& g : seg) {
      if (g.codes) {
        join_codes(P0 + g.p0_off, P1 + g.p1_off, g.n, back.data() + g.off);
        join_codes(P0 + g.p0_off, nullptr, g.n, coarse.data() + g.off);
      } else {
        std::memcpy(back.data() + g.off, P0 + g.p0_off, g.n);
        std::memcpy(coarse.data() + g.off, P0 + g.p0_off, g.n);
      }
    }
    if (std::memcmp(back.data(), r.data(), rec)) bad_full++;
    bool ok = true;
    for (const Seg& g : seg)
      for (size_t k = 0; k < g.n && ok; k++)
        ok = coarse[g.off + k] == (g.codes ? (uint8_t)(r[g.off + k] & 0xCC) : r[g.off + k]);
    bad_coarse += !ok;
    for (const Seg& g : seg) {
      if (!g.codes) continue;
      std::vector<uint8_t> low(g.n);
      std::vector<uint8_t> zero(g.n / 2, 0);
      join_codes(zero.data(), P1 + g.p1_off, g.n, low.data());  // the low two bits alone
      for (size_t k = 0; k < g.n; k++) coarse[g.off + k] |= low[k];
    }
    if (std::memcmp(coarse.data(), r.data(), rec)) bad_inc++;
  }
  close(fd_in);
  close(fd_out);

  // the plane map beside the output
  const std::string map_path = out_path + ".tpmap";
  FILE* f = fopen(map_path.c_str(), "w");
  if (!f) {
    perror("open plane map");
    return 1;
  }
  fprintf(f, "DMTP1 %zu\n", rec);
  for (const Seg& g : seg) fprintf(f, "%c %zu\n", g.codes ? 'C' : 'R', g.n);
  fclose(f);

  size_t code_bytes = 0;
  for (const Seg& g : seg) code_bytes += g.codes ? g.n : 0;
  printf("{\"fmt\":\"%s\",\"experts\":%d,\"rec_bytes\":%zu,\"code_bytes\":%zu,\"segments\":%zu,\"p0_bytes\":%zu,\"p1_bytes\":%zu,"
         "\"p0_frac\":%.4f,\"bloat_pct\":0.0000,\"mismatched_full\":%zu,\"mismatched_coarse\":%zu,\"mismatched_incremental\":%zu,"
         "\"map\":\"%s\"}\n",
         generic ? "generic" : fmt.c_str(), ne, rec, code_bytes, seg.size(), p0_bytes, p1_bytes, (double)p0_bytes / rec, bad_full,
         bad_coarse, bad_inc, map_path.c_str());
  return bad_full || bad_coarse || bad_inc ? 1 : 0;
}
