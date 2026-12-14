// Standalone 2-Plane Store Repacker: converts any AFF4 store/layer_XX.bin into single-copy
// prefix-compatible [Plane 0 (2-bit MSB + scales + biases)][Plane 1 (2-bit LSB)] with 0.000% disk bloat,
// and verifies bit-exact 4-bit reconstruction.
#include <arm_neon.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void split_codes_2plane(const uint8_t* src, size_t n_bytes, uint8_t* p0, uint8_t* p1) {
  const size_t ng = n_bytes / 32;
  for (size_t g = 0; g < ng; g++) {
    const uint8_t* sg = src + g * 32;
    uint8_t* d0 = p0 + g * 16;
    uint8_t* d1 = p1 + g * 16;
    for (int i = 0; i < 16; i++) {
      const uint8_t a = sg[i], b = sg[16 + i];
      const uint8_t q0 = a & 15, q1 = a >> 4, q2 = b & 15, q3 = b >> 4;
      d0[i] = (uint8_t)((q0 >> 2) | ((q1 >> 2) << 2) | ((q2 >> 2) << 4) | ((q3 >> 2) << 6));
      d1[i] = (uint8_t)((q0 & 3) | ((q1 & 3) << 2) | ((q2 & 3) << 4) | ((q3 & 3) << 6));
    }
  }
}

static void reconstruct_codes_2plane(const uint8_t* p0, const uint8_t* p1, size_t n2, uint8_t* dst) {
  const size_t ng = n2 / 16;
  const uint8x16_t m0 = vdupq_n_u8(0x03), m1 = vdupq_n_u8(0x0C), m2 = vdupq_n_u8(0x30), m3 = vdupq_n_u8(0xC0);
  for (size_t g = 0; g < ng; g++) {
    uint8x16_t v0 = vld1q_u8(p0 + g * 16);
    uint8x16_t v1 = vld1q_u8(p1 + g * 16);
    uint8x16_t q0 = vorrq_u8(vshlq_n_u8(vandq_u8(v0, m0), 2), vandq_u8(v1, m0));
    uint8x16_t q1 = vorrq_u8(vshlq_n_u8(vandq_u8(v0, m1), 4), vshlq_n_u8(vandq_u8(v1, m1), 2));
    uint8x16_t q2 = vorrq_u8(vshrq_n_u8(vandq_u8(v0, m2), 2), vshrq_n_u8(vandq_u8(v1, m2), 4));
    uint8x16_t q3 = vorrq_u8(vandq_u8(v0, m3), vshrq_n_u8(vandq_u8(v1, m3), 2));
    vst1q_u8(dst + g * 32, vorrq_u8(q0, q1));
    vst1q_u8(dst + g * 32 + 16, vorrq_u8(q2, q3));
  }
}

int main(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr, "Usage: %s <in_layer.bin> <out_layer_2p.bin> <H> <I> [num_experts=0(all)]\n", argv[0]);
    return 2;
  }
  const char* in_path = argv[1];
  const char* out_path = argv[2];
  const int H = std::atoi(argv[3]);
  const int I = std::atoi(argv[4]);
  int limit_ne = argc > 5 ? std::atoi(argv[5]) : 0;
  if (H <= 0 || I <= 0 || H % 64 != 0 || I % 64 != 0) {
    fprintf(stderr, "H and I must be positive multiples of 64\n");
    return 2;
  }
  const size_t m_codes = (size_t)H * I / 2;
  const size_t m_sb = (size_t)H * (I / 64) * 4;
  const size_t mat_bytes = m_codes + m_sb;
  const size_t rec_bytes = 3 * mat_bytes;
  const size_t mc2 = m_codes / 2;
  const size_t p0_mat = mc2 + m_sb;
  const size_t p0_bytes = 3 * p0_mat;
  const size_t p1_bytes = 3 * mc2;

  int fd_in = open(in_path, O_RDONLY);
  if (fd_in < 0) {
    perror("open input");
    return 1;
  }
  off_t fsz = lseek(fd_in, 0, SEEK_END);
  int ne = (int)(fsz / (off_t)rec_bytes);
  if (limit_ne > 0 && limit_ne < ne) ne = limit_ne;

  int fd_out = open(out_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (fd_out < 0) {
    perror("open output");
    close(fd_in);
    return 1;
  }

  std::vector<uint8_t> rec(rec_bytes), p0(p0_bytes), p1(p1_bytes), recon(rec_bytes);
  size_t mismatches = 0;
  for (int e = 0; e < ne; e++) {
    size_t got = 0;
    while (got < rec_bytes) {
      ssize_t n = pread(fd_in, rec.data() + got, rec_bytes - got, (off_t)e * (off_t)rec_bytes + (off_t)got);
      if (n <= 0) break;
      got += (size_t)n;
    }
    if (got != rec_bytes) {
      fprintf(stderr, "Short read at expert %d\n", e);
      close(fd_in);
      close(fd_out);
      return 1;
    }
    for (int m = 0; m < 3; m++) {
      const uint8_t* src_m = rec.data() + (size_t)m * mat_bytes;
      uint8_t* p0_m = p0.data() + (size_t)m * p0_mat;
      uint8_t* p1_m = p1.data() + (size_t)m * mc2;
      split_codes_2plane(src_m, m_codes, p0_m, p1_m);
      std::memcpy(p0_m + mc2, src_m + m_codes, m_sb);
    }
    if (pwrite(fd_out, p0.data(), p0_bytes, (off_t)e * (off_t)rec_bytes) != (ssize_t)p0_bytes ||
        pwrite(fd_out, p1.data(), p1_bytes, (off_t)e * (off_t)rec_bytes + (off_t)p0_bytes) != (ssize_t)p1_bytes) {
      perror("pwrite");
      close(fd_in);
      close(fd_out);
      return 1;
    }
    for (int m = 0; m < 3; m++) {
      const uint8_t* p0_m = p0.data() + (size_t)m * p0_mat;
      const uint8_t* p1_m = p1.data() + (size_t)m * mc2;
      uint8_t* dst_m = recon.data() + (size_t)m * mat_bytes;
      reconstruct_codes_2plane(p0_m, p1_m, mc2, dst_m);
      std::memcpy(dst_m + m_codes, p0_m + mc2, m_sb);
    }
    if (std::memcmp(rec.data(), recon.data(), rec_bytes) != 0) mismatches++;
    // Also verify incremental path: unpack Plane 0 (LSB2=0) in-place, then OR-merge Plane 1 LSB2
    std::vector<uint8_t> inc(rec_bytes, 0);
    std::memcpy(inc.data(), p0.data(), p0_bytes);
    for (int m = 2; m >= 0; m--) {
      uint8_t* dst_m = inc.data() + (size_t)m * mat_bytes;
      const uint8_t* p0_m = inc.data() + (size_t)m * p0_mat;
      std::memmove(dst_m + m_codes, p0_m + mc2, m_sb);
      const size_t ng = mc2 / 16;
      for (size_t g = ng; g-- > 0;) {
        const uint8_t* s = p0_m + g * 16;
        uint8_t* d = dst_m + g * 32;
        uint8_t tmp0[16], tmp1[16];
        for (int i = 0; i < 16; i++) {
          const uint8_t v = s[i];
          const uint8_t q0 = (v & 0x03) << 2;
          const uint8_t q1 = ((v >> 2) & 0x03) << 2;
          const uint8_t q2 = ((v >> 4) & 0x03) << 2;
          const uint8_t q3 = ((v >> 6) & 0x03) << 2;
          tmp0[i] = (uint8_t)(q0 | (q1 << 4));
          tmp1[i] = (uint8_t)(q2 | (q3 << 4));
        }
        std::memcpy(d, tmp0, 16);
        std::memcpy(d + 16, tmp1, 16);
      }
    }
    for (int m = 0; m < 3; m++) {
      uint8_t* dst_m = inc.data() + (size_t)m * mat_bytes;
      const uint8_t* p1_m = p1.data() + (size_t)m * mc2;
      const size_t ng = mc2 / 16;
      for (size_t g = 0; g < ng; g++) {
        const uint8_t* s = p1_m + g * 16;
        uint8_t* d = dst_m + g * 32;
        for (int i = 0; i < 16; i++) {
          const uint8_t v = s[i];
          d[i] |= (uint8_t)((v & 0x03) | (((v >> 2) & 0x03) << 4));
          d[16 + i] |= (uint8_t)(((v >> 4) & 0x03) | (((v >> 6) & 0x03) << 4));
        }
      }
    }
    if (std::memcmp(rec.data(), inc.data(), rec_bytes) != 0) mismatches++;
  }
  close(fd_in);
  close(fd_out);
  printf("{\"experts\":%d,\"rec_bytes\":%zu,\"p0_bytes\":%zu,\"p1_bytes\":%zu,\"bloat_pct\":0.0000,\"mismatched_experts\":%zu}\n",
         ne, rec_bytes, p0_bytes, p1_bytes, mismatches);
  return mismatches == 0 ? 0 : 1;
}
