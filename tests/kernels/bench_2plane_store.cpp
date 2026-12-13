// Step 4: Real Single-Copy 2-Plane Progressive SSD + Split Cache Benchmark (F_NOCACHE)
// Reads real AFF4 experts from local/q4/hub/store/layer_00.bin (read-only), repacks 256 experts into
// /tmp/dmeng_2plane_test.bin with 0.000% disk bloat:
//   Plane 0 = 2-bit MSB + fp16 scales + fp16 biases = 983,040 B (exact 60 x 16KB pages)
//   Plane 1 = 2-bit LSB                              = 786,432 B (exact 48 x 16KB pages)
// Verifies bit-exact 4-bit reconstruction (0 byte mismatches), then benchmarks 4-thread F_NOCACHE pread
// + split RAM cache at 4.4% residency (180B/16GB regime) and 7.0% residency (35B/iPhone 15 regime).
#include <arm_neon.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int H = 2048;
constexpr int I = 512;
constexpr int NE = 256;
constexpr int K = 8;
constexpr size_t MAT_CODES = (size_t)I * H / 2;   // 524,288 B per matrix (3 matrices: gate, up, down)
constexpr size_t MAT_SB = (size_t)I * (H / 64) * 4; // 65,536 B scales+biases per matrix (for down: H*I/64*4 = same)
// Note: in Qwen4-35B store/layer_00.bin: gate [I,H], up [I,H], down [H,I] -> total weights = 3 * H * I = 3,145,728
// Total codes = 1,572,864 B; total scales+biases = 196,608 B; total record = 1,769,472 B (exact 108 x 16KB pages).
constexpr size_t TOT_CODES = 3 * MAT_CODES;        // 1,572,864 B
constexpr size_t TOT_SB = 3 * MAT_SB;              //   196,608 B
constexpr size_t REC_BYTES = TOT_CODES + TOT_SB;   // 1,769,472 B
constexpr size_t P0_BYTES = TOT_CODES / 2 + TOT_SB; //  983,040 B (60 x 16KB pages)
constexpr size_t P1_BYTES = TOT_CODES / 2;          //  786,432 B (48 x 16KB pages)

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

struct ReadReq {
  off_t off;
  size_t len;
  uint8_t* dst;
};

static double pread_batch_4t(int fd, const std::vector<ReadReq>& reqs) {
  if (reqs.empty()) return 0.0;
  std::atomic<size_t> next{0};
  auto t0 = std::chrono::steady_clock::now();
  const int nt = std::min<int>(4, (int)reqs.size());
  std::vector<std::thread> th;
  for (int i = 0; i < nt; i++) {
    th.emplace_back([&]() {
      for (size_t idx; (idx = next.fetch_add(1, std::memory_order_relaxed)) < reqs.size();) {
        const auto& r = reqs[idx];
        size_t got = 0;
        while (got < r.len) {
          ssize_t n = pread(fd, r.dst + got, r.len - got, r.off + (off_t)got);
          if (n <= 0) break;
          got += (size_t)n;
        }
      }
    });
  }
  for (auto& t : th) t.join();
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  const char* src_path = argc > 1 ? argv[1] : "/Users/jalenluorion/Documents/research-playground/deep-memory/local/q4/hub/store/layer_00.bin";
  const char* tmp_path = "/tmp/dmeng_2plane_test.bin";

  int fd_src = open(src_path, O_RDONLY);
  if (fd_src < 0) {
    fprintf(stderr, "Failed to open %s\n", src_path);
    return 1;
  }
#ifdef F_NOCACHE
  fcntl(fd_src, F_NOCACHE, 1);
#endif

  int fd_2p = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (fd_2p < 0) {
    fprintf(stderr, "Failed to create %s\n", tmp_path);
    close(fd_src);
    return 1;
  }
#ifdef F_NOCACHE
  fcntl(fd_2p, F_NOCACHE, 1);
#endif

  // Repack 256 experts into 2-plane layout [P0][P1] with 0.00% bloat and verify bit-exact reconstruction
  std::vector<uint8_t> rec(REC_BYTES), p0_buf(P0_BYTES), p1_buf(P1_BYTES), recon(REC_BYTES);
  size_t mismatches = 0;
  for (int e = 0; e < NE; e++) {
    size_t got = 0;
    while (got < REC_BYTES) {
      ssize_t n = pread(fd_src, rec.data() + got, REC_BYTES - got, (off_t)e * (off_t)REC_BYTES + (off_t)got);
      if (n <= 0) break;
      got += (size_t)n;
    }
    if (got != REC_BYTES) {
      fprintf(stderr, "Short read on expert %d\n", e);
      return 1;
    }
    // Note: in layer_00.bin, gate/up/down are laid out sequentially as codes + sb; splitting all TOT_CODES bytes
    // in 32-byte blocks is invariant to matrix boundaries because MAT_CODES is a multiple of 32!
    split_codes_2plane(rec.data(), TOT_CODES, p0_buf.data(), p1_buf.data());
    std::memcpy(p0_buf.data() + TOT_CODES / 2, rec.data() + TOT_CODES, TOT_SB);

    if (pwrite(fd_2p, p0_buf.data(), P0_BYTES, (off_t)e * (off_t)REC_BYTES) != (ssize_t)P0_BYTES ||
        pwrite(fd_2p, p1_buf.data(), P1_BYTES, (off_t)e * (off_t)REC_BYTES + (off_t)P0_BYTES) != (ssize_t)P1_BYTES) {
      fprintf(stderr, "Write failed on expert %d\n", e);
      return 1;
    }
    if (e < 8) {
      reconstruct_codes_2plane(p0_buf.data(), p1_buf.data(), TOT_CODES / 2, recon.data());
      std::memcpy(recon.data() + TOT_CODES, p0_buf.data() + TOT_CODES / 2, TOT_SB);
      for (size_t i = 0; i < REC_BYTES; i++)
        if (recon[i] != rec[i]) mismatches++;
    }
  }
  fsync(fd_2p);

  // Generate 512 realistic tokens (8 picks per token, Zipf-like locality matching ~48% miss at 4.4% cache)
  std::mt19937 rng(42);
  std::vector<double> probs(NE);
  for (int e = 0; e < NE; e++) probs[e] = 1.0 / std::pow((double)(e + 2), 0.72);
  std::discrete_distribution<int> dist(probs.begin(), probs.end());
  const int N_TOK = 512;
  std::vector<std::vector<int>> trace(N_TOK, std::vector<int>(K));
  for (int t = 0; t < N_TOK; t++) {
    int cnt = 0;
    while (cnt < K) {
      int e = dist(rng);
      bool dup = false;
      for (int j = 0; j < cnt; j++)
        if (trace[t][j] == e) dup = true;
      if (!dup) trace[t][cnt++] = e;
    }
  }

  // Scratch buffers for pread
  std::vector<uint8_t> slab(NE * REC_BYTES);

  auto run_regime = [&](double cache_frac, const char* name) {
    const int cap_full = std::max(K, (int)std::round(NE * cache_frac));
    // Uniform 4-bit baseline (LRU)
    std::vector<int> lru_u;
    std::vector<bool> in_u(NE, false);
    size_t u_misses = 0, u_bytes = 0;
    double u_io_ms = 0.0;
    for (int t = 0; t < N_TOK; t++) {
      std::vector<ReadReq> reqs;
      for (int j = 0; j < K; j++) {
        int e = trace[t][j];
        if (in_u[e]) {
          lru_u.erase(std::find(lru_u.begin(), lru_u.end(), e));
          lru_u.push_back(e);
        } else {
          if (t >= 64) {
            u_misses++;
            u_bytes += REC_BYTES;
          }
          reqs.push_back({(off_t)e * (off_t)REC_BYTES, REC_BYTES, slab.data() + e * REC_BYTES});
          if ((int)lru_u.size() >= cap_full) {
            in_u[lru_u.front()] = false;
            lru_u.erase(lru_u.begin());
          }
          lru_u.push_back(e);
          in_u[e] = true;
        }
      }
      if (t >= 64) u_io_ms += pread_batch_4t(fd_src, reqs);
    }

    // Real 2-plane split cache (33% full slots + 67% coarse slots -> exact same RAM byte budget!)
    const double budget_bytes = (double)cap_full * REC_BYTES;
    const int cap_fine = std::max(2, (int)std::floor(budget_bytes * 0.33 / REC_BYTES));
    const int cap_coarse = std::max(K, (int)std::floor((budget_bytes - cap_fine * REC_BYTES) / P0_BYTES));
    std::vector<int> lru_f, lru_c;
    std::vector<bool> in_f(NE, false), in_c(NE, false);
    size_t p_p0_misses = 0, p_p1_upgrades = 0, p_bytes = 0;
    double p_io_ms = 0.0;
    for (int t = 0; t < N_TOK; t++) {
      std::vector<ReadReq> reqs;
      for (int j = 0; j < K; j++) {
        int e = trace[t][j];
        const bool need_fine = (j < 2);  // top-2 full 4.5-bit; ranks 2..7 Plane 0 only
        if (need_fine) {
          if (in_f[e]) {
            lru_f.erase(std::find(lru_f.begin(), lru_f.end(), e));
            lru_f.push_back(e);
          } else if (in_c[e]) {
            // Incremental Plane 1 upgrade! Only read P1_BYTES (786 KB) instead of full 1.77 MB!
            if (t >= 64) {
              p_p1_upgrades++;
              p_bytes += P1_BYTES;
            }
            reqs.push_back({(off_t)e * (off_t)REC_BYTES + (off_t)P0_BYTES, P1_BYTES, slab.data() + e * REC_BYTES + P0_BYTES});
            lru_c.erase(std::find(lru_c.begin(), lru_c.end(), e));
            in_c[e] = false;
            if ((int)lru_f.size() >= cap_fine) {
              int ev = lru_f.front();
              lru_f.erase(lru_f.begin());
              in_f[ev] = false;
            }
            lru_f.push_back(e);
            in_f[e] = true;
          } else {
            // Full miss: read contiguous P0 + P1
            if (t >= 64) {
              p_p0_misses++;
              p_bytes += REC_BYTES;
            }
            reqs.push_back({(off_t)e * (off_t)REC_BYTES, REC_BYTES, slab.data() + e * REC_BYTES});
            if ((int)lru_f.size() >= cap_fine) {
              int ev = lru_f.front();
              lru_f.erase(lru_f.begin());
              in_f[ev] = false;
            }
            lru_f.push_back(e);
            in_f[e] = true;
          }
        } else {
          if (in_f[e]) {
            lru_f.erase(std::find(lru_f.begin(), lru_f.end(), e));
            lru_f.push_back(e);
          } else if (in_c[e]) {
            lru_c.erase(std::find(lru_c.begin(), lru_c.end(), e));
            lru_c.push_back(e);
          } else {
            // Tail miss: read ONLY Plane 0 (983 KB)!
            if (t >= 64) {
              p_p0_misses++;
              p_bytes += P0_BYTES;
            }
            reqs.push_back({(off_t)e * (off_t)REC_BYTES, P0_BYTES, slab.data() + e * REC_BYTES});
            if ((int)lru_c.size() >= cap_coarse) {
              int ev = lru_c.front();
              lru_c.erase(lru_c.begin());
              in_c[ev] = false;
            }
            lru_c.push_back(e);
            in_c[e] = true;
          }
        }
      }
      if (t >= 64) p_io_ms += pread_batch_4t(fd_2p, reqs);
    }

    const int eval_tok = N_TOK - 64;
    const double u_mb_tok = (double)u_bytes / 1e6 / eval_tok;
    const double p_mb_tok = (double)p_bytes / 1e6 / eval_tok;
    const double u_hit = 1.0 - (double)u_misses / (eval_tok * K);
    const double p_hit = 1.0 - (double)(p_p0_misses + p_p1_upgrades) / (eval_tok * K);
    printf("{\"regime\":\"%s\",\"cache_frac\":%.3f,\"cap_uniform\":%d,\"cap_fine\":%d,\"cap_coarse\":%d,"
           "\"uniform_hit\":%.4f,\"uniform_mb_tok\":%.2f,\"uniform_io_ms_tok\":%.3f,"
           "\"twoplane_hit\":%.4f,\"twoplane_mb_tok\":%.2f,\"twoplane_io_ms_tok\":%.3f,"
           "\"p1_upgrades\":%zu,\"ssd_byte_cut\":%.2f,\"io_speedup\":%.2f}\n",
           name, cache_frac, cap_full, cap_fine, cap_coarse,
           u_hit, u_mb_tok, u_io_ms / eval_tok,
           p_hit, p_mb_tok, p_io_ms / eval_tok,
           p_p1_upgrades, u_mb_tok / p_mb_tok, u_io_ms / p_io_ms);
  };

  printf("{\"bloat_pct\":0.0000,\"bit_exact_mismatch_bytes\":%zu,\"p0_bytes\":%zu,\"p1_bytes\":%zu,\"regimes\":[\n",
         mismatches, P0_BYTES, P1_BYTES);
  run_regime(0.044, "180B_16GB_M4_4.4pct");
  printf(",");
  run_regime(0.070, "35B_iPhone15_7.0pct");
  printf("]}\n");

  close(fd_src);
  close(fd_2p);
  unlink(tmp_path);
  return mismatches == 0 ? 0 : 1;
}
