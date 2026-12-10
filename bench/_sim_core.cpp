// Fast C++ discrete-event core for bench/sim_dsv41_mac.py (exact port of dmeng Cache::hazard + priority SimSSD).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <vector>

namespace {

constexpr int NL = 40;
constexpr int NE = 384;
constexpr int K = 6;
constexpr int HZ_NA = 13;
constexpr int HZ_NF = 10;
constexpr int HZ_NB = HZ_NA * HZ_NF;
constexpr int64_t RECORD_BYTES = 18808832;
constexpr double RESIDENT_PER_LAYER_BYTES = (6.0e9 - 0.68e9) / NL;
constexpr double HEAD_Q8_BYTES = 0.68e9;
constexpr double DSPARK_PROPOSE_BYTES = 0.60e9;

inline int ilog2_fast(double x) {
  uint64_t b;
  std::memcpy(&b, &x, 8);
  int ex = (int)((b >> 52) & 0x7ff) - 1023;
  uint64_t mb = (b & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;
  double m;
  std::memcpy(&m, &mb, 8);
  return m > 1.9999999999995 ? (int)std::log2(x) : ex;
}

struct SimCache {
  int total_slots;
  int cap_per_layer;
  bool use_hazard;
  bool uniform_caps;

  // held_ready[L*NE + e] >= 0 means held with landing time ready_ms; < 0 means not held
  double held_ready[NL * NE];
  int held_list[NL][NE];
  int held_pos[NL * NE];
  int held_cnt[NL];
  int n_held_total = 0;

  bool lmin_ok[NL];
  double lmin_v[NL];
  int lmin_e[NL];

  double hz_fac;
  double hz_last[NL * NE];
  double hz_dec[NL * NE];
  double hz_u[NL * HZ_NB];
  double hz_n[NL * HZ_NB];
  int16_t hz_b[NL * NE];
  int16_t hz_kb[NL * NE];
  int hz_t = -1;
  bool hz_bok = false;

  double scores[NL * NE];
  int64_t lru_tick = 0;

  // pinned bitset per layer (fast O(1) lookup)
  uint8_t pinned[NL * NE];

  void init(int slots, int policy_id, double half_life = 64.0) {
    // policy_id: 0=auto, 1=hazard_pool, 2=hazard_caps, 3=lru_pool, 4=lru_caps
    total_slots = std::max(NL * K, slots);
    if (policy_id == 0) {
      use_hazard = true;
      uniform_caps = total_slots < 4 * K * NL;
    } else if (policy_id == 1) {
      use_hazard = true;
      uniform_caps = false;
    } else if (policy_id == 2) {
      use_hazard = true;
      uniform_caps = true;
    } else if (policy_id == 3) {
      use_hazard = false;
      uniform_caps = false;
    } else {
      use_hazard = false;
      uniform_caps = true;
    }
    cap_per_layer = uniform_caps ? std::max(K, total_slots / NL) : total_slots;
    n_held_total = 0;
    for (int i = 0; i < NL * NE; ++i) {
      held_ready[i] = -1.0;
      held_pos[i] = -1;
      hz_last[i] = -1.0;
      hz_dec[i] = 0.0;
      hz_b[i] = 0;
      hz_kb[i] = (HZ_NA - 1) * HZ_NF;
      scores[i] = 0.5;
      pinned[i] = 0;
    }
    for (int L = 0; L < NL; ++L) {
      held_cnt[L] = 0;
      lmin_ok[L] = false;
      lmin_v[L] = 1e30;
      lmin_e[L] = -1;
    }
    for (int i = 0; i < NL * HZ_NB; ++i) {
      hz_u[i] = 1.0;
      hz_n[i] = 2.0;
    }
    hz_fac = std::pow(2.0, -1.0 / half_life);
    hz_t = -1;
    hz_bok = false;
    lru_tick = 0;
  }

  inline int hz_bin(double last, double dec, int t) const {
    int ab = HZ_NA - 1;
    if (last >= 0.0) {
      int age = std::max(1, t - (int)last);
      ab = std::min(31 - __builtin_clz((unsigned)age), HZ_NA - 1);
    }
    int fb = std::min(ilog2_fast(1.0 + 4.0 * dec), HZ_NF - 1);
    return ab * HZ_NF + fb;
  }

  void tick(int t) {
    if (!use_hazard || t <= hz_t) return;
    bool learn = hz_t >= 0;
    int g = learn ? (t - hz_t) : 1;
    double fac = (g == 1) ? hz_fac : std::pow(hz_fac, (double)g);
    for (int L = 0; L < NL; ++L) {
      double* n_arr = hz_n + L * HZ_NB;
      double* u_arr = hz_u + L * HZ_NB;
      int base = L * NE;
      for (int e = 0; e < NE; ++e) {
        int idx = base + e;
        if (learn) {
          int b = (g == 1) ? (int)hz_kb[idx] : hz_bin(hz_last[idx], hz_dec[idx], t);
          hz_b[idx] = (int16_t)b;
          n_arr[b] += 1.0;
        }
        hz_dec[idx] *= fac;
        int kb = hz_bin(hz_last[idx], hz_dec[idx], t + 1);
        hz_kb[idx] = (int16_t)kb;
        scores[idx] = u_arr[kb] / n_arr[kb] + hz_last[idx] * 1e-9;
      }
      lmin_ok[L] = false;
    }
    if (learn) hz_bok = true;
    hz_t = t;
  }

  inline void touch(int L, int e, int t) {
    int idx = L * NE + e;
    lru_tick++;
    if (use_hazard) {
      tick(t);
      hz_last[idx] = (double)t;
      hz_dec[idx] += 1.0;
      if (hz_bok) hz_u[L * HZ_NB + hz_b[idx]] += 1.0;
      int kb = hz_bin(hz_last[idx], hz_dec[idx], t + 1);
      hz_kb[idx] = (int16_t)kb;
      scores[idx] = hz_u[L * HZ_NB + kb] / hz_n[L * HZ_NB + kb] + (double)t * 1e-9;
    } else {
      scores[idx] = (double)lru_tick;
    }
    if (lmin_e[L] == e) lmin_ok[L] = false;
  }

  void recompute_lmin(int L) {
    int cnt = held_cnt[L];
    if (cnt == 0) {
      lmin_v[L] = 1e30;
      lmin_e[L] = -1;
      lmin_ok[L] = true;
      return;
    }
    const double* sc = scores + L * NE;
    const int* lst = held_list[L];
    double bv = 1e30;
    int be = -1;
    for (int i = 0; i < cnt; ++i) {
      int e = lst[i];
      double v = sc[e];
      if (v < bv || (v == bv && e < be)) {
        bv = v;
        be = e;
      }
    }
    lmin_v[L] = bv;
    lmin_e[L] = be;
    lmin_ok[L] = true;
  }

  void recompute_lmin_elig(int L, double now_ms, double& bv, int& be) const {
    const double* sc = scores + L * NE;
    const double* rd = held_ready + L * NE;
    const uint8_t* pn = pinned + L * NE;
    const int* lst = held_list[L];
    int cnt = held_cnt[L];
    bv = 1e30;
    be = -1;
    for (int i = 0; i < cnt; ++i) {
      int e = lst[i];
      if (rd[e] > now_ms || pn[e]) continue;
      double v = sc[e];
      if (v < bv || (v == bv && e < be)) {
        bv = v;
        be = e;
      }
    }
  }

  inline void remove_entry(int L, int e) {
    int idx = L * NE + e;
    int pos = held_pos[idx];
    int last_pos = held_cnt[L] - 1;
    int last_e = held_list[L][last_pos];
    held_list[L][pos] = last_e;
    held_pos[L * NE + last_e] = pos;
    held_cnt[L] = last_pos;
    held_pos[idx] = -1;
    held_ready[idx] = -1.0;
    n_held_total--;
    if (lmin_e[L] == e) lmin_ok[L] = false;
  }

  inline void insert_entry(int L, int e, double ready_ms) {
    int idx = L * NE + e;
    int pos = held_cnt[L]++;
    held_list[L][pos] = e;
    held_pos[idx] = pos;
    held_ready[idx] = ready_ms;
    n_held_total++;
    if (lmin_ok[L]) {
      double v = scores[idx];
      if (v < lmin_v[L] || (v == lmin_v[L] && e < lmin_e[L])) {
        lmin_v[L] = v;
        lmin_e[L] = e;
      }
    }
  }

  bool ensure_slot(int target_L, int e, double ready_ms, double now_ms, bool is_prefetch, double pf_prob) {
    int idx = target_L * NE + e;
    if (held_ready[idx] >= 0.0) return true;
    bool need_evict = uniform_caps ? (held_cnt[target_L] >= cap_per_layer) : (n_held_total >= total_slots);
    if (need_evict) {
      int l_start = uniform_caps ? target_L : 0;
      int l_end = uniform_caps ? (target_L + 1) : NL;
      double best_v = 1e30;
      int best_L = -1, best_e = -1;
      for (int L = l_start; L < l_end; ++L) {
        if (held_cnt[L] == 0) continue;
        if (!lmin_ok[L]) recompute_lmin(L);
        double v = lmin_v[L];
        int cand = lmin_e[L];
        if (v > best_v || (v == best_v && best_L >= 0 && (L > best_L || (L == best_L && cand > best_e)))) continue;
        if (held_ready[L * NE + cand] > now_ms || pinned[L * NE + cand]) {
          recompute_lmin_elig(L, now_ms, v, cand);
          if (cand < 0) continue;
        }
        if (v < best_v || (v == best_v && (best_L < 0 || L < best_L || (L == best_L && cand < best_e)))) {
          best_v = v;
          best_L = L;
          best_e = cand;
        }
      }
      if (best_L < 0) {
        if (is_prefetch) return false;
        // fallback: evict any unpinned
        for (int L = l_start; L < l_end; ++L) {
          for (int i = 0; i < held_cnt[L]; ++i) {
            int cand = held_list[L][i];
            if (pinned[L * NE + cand]) continue;
            double v = scores[L * NE + cand];
            if (v < best_v) {
              best_v = v;
              best_L = L;
              best_e = cand;
            }
          }
        }
        if (best_L < 0) return false;
      }
      if (is_prefetch && use_hazard && pf_prob > 0.0) {
        double cand_score = std::max(scores[idx], pf_prob);
        if (cand_score < best_v) return false;
      }
      remove_entry(best_L, best_e);
    }
    insert_entry(target_L, e, ready_ms);
    return true;
  }
};

struct PfItem {
  int target_step;
  int L;
  int e;
  double prob;
};

struct SimSSD {
  double read_ms;
  double w13_ms;
  bool split_matrix;
  double bus_free_ms = 0.0;
  double urgent_free_ms = 0.0;
  std::deque<PfItem> pending;
  uint8_t in_pending[NL * NE];
  uint8_t pf_unconsumed[NL * NE];

  int64_t bytes_urgent = 0;
  int64_t bytes_pf = 0;
  int64_t reads_urgent = 0;
  int64_t reads_pf = 0;
  int64_t pf_used = 0;
  int64_t pf_cancelled = 0;

  void init(double bw_gbs, double lat_us, bool split) {
    double bw_bpms = bw_gbs * 1e6;
    double lat_ms = lat_us / 1000.0;
    read_ms = (double)RECORD_BYTES / bw_bpms + lat_ms;
    w13_ms = ((double)RECORD_BYTES * (2.0 / 3.0)) / bw_bpms + lat_ms;
    split_matrix = split;
    bus_free_ms = urgent_free_ms = 0.0;
    pending.clear();
    std::memset(in_pending, 0, sizeof(in_pending));
    std::memset(pf_unconsumed, 0, sizeof(pf_unconsumed));
    bytes_urgent = bytes_pf = reads_urgent = reads_pf = pf_used = pf_cancelled = 0;
  }

  void advance_to(double now_ms, SimCache& cache, int current_step) {
    while (!pending.empty()) {
      double bus_t = std::max(bus_free_ms, urgent_free_ms);
      if (bus_t >= now_ms) break;
      PfItem it = pending.front();
      pending.pop_front();
      int idx = it.L * NE + it.e;
      in_pending[idx] = 0;
      if (it.target_step <= current_step) {
        pf_cancelled++;
        continue;
      }
      if (cache.held_ready[idx] >= 0.0) continue;
      double land = bus_t + read_ms;
      if (!cache.ensure_slot(it.L, it.e, land, bus_t, true, it.prob)) continue;
      bus_free_ms = land;
      pf_unconsumed[idx] = 1;
      bytes_pf += RECORD_BYTES;
      reads_pf++;
    }
  }

  inline void enqueue_pf(int target_step, int L, int e, double prob, const SimCache& cache) {
    int idx = L * NE + e;
    if (cache.held_ready[idx] >= 0.0 || in_pending[idx]) return;
    pending.push_back({target_step, L, e, prob});
    in_pending[idx] = 1;
  }

  void cancel_stale(int done_step) {
    while (!pending.empty() && pending.front().target_step <= done_step) {
      PfItem it = pending.front();
      pending.pop_front();
      in_pending[it.L * NE + it.e] = 0;
      pf_cancelled++;
    }
  }

  inline bool mark_consumed(int L, int e) {
    int idx = L * NE + e;
    if (pf_unconsumed[idx]) {
      pf_unconsumed[idx] = 0;
      pf_used++;
      return true;
    }
    return false;
  }

  double read_urgent(int L, int e, double now_ms, SimCache& cache) {
    int idx = L * NE + e;
    if (cache.held_ready[idx] >= 0.0) {
      mark_consumed(L, e);
      return cache.held_ready[idx];
    }
    double start = std::max(now_ms, bus_free_ms);
    double land = start + read_ms;
    cache.ensure_slot(L, e, land, now_ms, false, 0.0);
    bus_free_ms = land;
    urgent_free_ms = land;
    bytes_urgent += RECORD_BYTES;
    reads_urgent++;
    return split_matrix ? (start + w13_ms) : land;
  }
};

inline double layer_compute_ms(double eff_bw_gbs, bool use_metal, int n_unique, int batch_size, double r_bytes_per_layer) {
  double bw_bpms = eff_bw_gbs * 1e6;
  double wb = RESIDENT_PER_LAYER_BYTES + (double)n_unique * (double)RECORD_BYTES + r_bytes_per_layer;
  double batch_scale = 1.0 + (use_metal ? 0.07 : 0.14) * (double)std::max(0, batch_size - 1);
  double oh = use_metal ? 0.06 : 0.12;
  return (wb / bw_bpms) * batch_scale + oh;
}

inline double token_tail_ms(double eff_bw_gbs, int batch_size) {
  double bw_bpms = eff_bw_gbs * 1e6;
  return (0.30 * HEAD_Q8_BYTES) / bw_bpms * (1.0 + 0.12 * (double)std::max(0, batch_size - 1)) + 0.18;
}

}  // namespace

extern "C" {

// out[11]: tok_s, ms_per_tok, comp_ms, wait_ms, mb_per_tok, mb_urgent, mb_pf, cache_hit, pf_hit, pf_prec, drop_pct
void sim_single_token(
    const int16_t* true_e,   // [T, NL, K]
    const float* true_w,     // [T, NL, K]
    const int16_t* pred_e,   // [T, NL, M_max] or nullptr
    const float* pred_p,     // [T, NL, M_max] or nullptr
    int T, int M_max,
    double eff_bw_gbs, double ssd_bw_gbs, double ssd_lat_us,
    double cache_gb, int policy_id,
    double router_bytes_total, int lag, int m_max, double p_min,
    int fast_mode, double fast_drop_w, int use_metal, int split_matrix, int warmup,
    double* out) {
  SimCache cache;
  int total_slots = (int)((cache_gb * 1e9) / (double)RECORD_BYTES);
  cache.init(total_slots, policy_id, 64.0);
  SimSSD ssd;
  ssd.init(ssd_bw_gbs, ssd_lat_us, split_matrix != 0);
  double r_bpl = router_bytes_total / (double)NL;
  int m_lim = std::min(m_max, M_max);

  double now_ms = 0.0, w_t0 = 0.0, w_wait = 0.0, w_comp = 0.0;
  int64_t w_bu0 = 0, w_bp0 = 0, w_rpf0 = 0, w_upf0 = 0;
  int64_t w_hits = 0, w_pf_hits = 0, w_picks = 0;
  double w_drop_mass = 0.0, w_tot_mass = 0.0;

  auto enqueue_for = [&](int t_idx, int target_L, int target_step) {
    if (!pred_e) return;
    const int16_t* pe = pred_e + ((size_t)t_idx * NL + target_L) * M_max;
    const float* pp = pred_p ? (pred_p + ((size_t)t_idx * NL + target_L) * M_max) : nullptr;
    for (int i = 0; i < m_lim; ++i) {
      double pv = pp ? (double)pp[i] : 0.10;
      double ph = std::min(0.98, 6.0 * pv);
      if (p_min > 0.0 && ph < p_min) break;
      ssd.enqueue_pf(target_step, target_L, (int)pe[i], ph, cache);
    }
  };

  int active_list[K];
  for (int t = 0; t < T; ++t) {
    if (t == warmup) {
      w_t0 = now_ms;
      w_wait = w_comp = 0.0;
      w_bu0 = ssd.bytes_urgent;
      w_bp0 = ssd.bytes_pf;
      w_rpf0 = ssd.reads_pf;
      w_upf0 = ssd.pf_used;
      w_hits = w_pf_hits = w_picks = 0;
      w_drop_mass = w_tot_mass = 0.0;
    }
    cache.tick(t);
    if (pred_e) {
      for (int tl = 0; tl < std::min(lag, NL); ++tl) enqueue_for(t, tl, t * NL + tl);
    }
    for (int L = 0; L < NL; ++L) {
      int step_id = t * NL + L;
      ssd.advance_to(now_ms, cache, step_id);
      if (pred_e && L + lag < NL) enqueue_for(t, L + lag, t * NL + L + lag);

      const int16_t* pk = true_e + ((size_t)t * NL + L) * K;
      const float* wt = true_w + ((size_t)t * NL + L) * K;
      double w_sum = 0.0;
      for (int j = 0; j < K; ++j) w_sum += (double)wt[j];
      if (t >= warmup) {
        w_tot_mass += w_sum;
        w_picks += K;
      }

      double max_wait = now_ms;
      int n_act = 0;
      for (int j = 0; j < K; ++j) {
        int e = (int)pk[j];
        double wn = (double)wt[j] / std::max(w_sum, 1e-9);
        int idx = L * NE + e;
        if (cache.held_ready[idx] >= 0.0) {
          double land = cache.held_ready[idx];
          bool was_pf = ssd.mark_consumed(L, e);
          cache.pinned[idx] = 1;
          active_list[n_act++] = e;
          if (t >= warmup) {
            if (was_pf) w_pf_hits++;
            else w_hits++;
          }
          if (land > max_wait) max_wait = land;
        } else {
          if (fast_mode && wn < fast_drop_w) {
            if (t >= warmup) w_drop_mass += (double)wt[j];
            continue;
          }
          double land = ssd.read_urgent(L, e, now_ms, cache);
          cache.pinned[idx] = 1;
          active_list[n_act++] = e;
          if (land > max_wait) max_wait = land;
        }
      }
      double wait_ms = std::max(0.0, max_wait - now_ms);
      now_ms = max_wait;

      double c_ms = layer_compute_ms(eff_bw_gbs, use_metal != 0, std::max(1, n_act), 1, r_bpl);
      now_ms += c_ms;
      ssd.advance_to(now_ms, cache, step_id);

      for (int j = 0; j < n_act; ++j) {
        int e = active_list[j];
        cache.touch(L, e, t);
        cache.pinned[L * NE + e] = 0;
      }
      ssd.cancel_stale(step_id);
      if (t >= warmup) {
        w_wait += wait_ms;
        w_comp += c_ms;
      }
    }
    double t_ms = token_tail_ms(eff_bw_gbs, 1);
    now_ms += t_ms;
    ssd.advance_to(now_ms, cache, t * NL + NL - 1);
    if (t >= warmup) w_comp += t_ms;
  }

  double n_meas = (double)std::max(1, T - warmup);
  double wall_ms = std::max(1e-6, now_ms - w_t0);
  double bu = (double)(ssd.bytes_urgent - w_bu0);
  double bp = (double)(ssd.bytes_pf - w_bp0);
  int64_t rpf = ssd.reads_pf - w_rpf0;
  int64_t upf = ssd.pf_used - w_upf0;

  out[0] = 1000.0 * n_meas / wall_ms;
  out[1] = wall_ms / n_meas;
  out[2] = w_comp / n_meas;
  out[3] = w_wait / n_meas;
  out[4] = (bu + bp) / 1e6 / n_meas;
  out[5] = bu / 1e6 / n_meas;
  out[6] = bp / 1e6 / n_meas;
  out[7] = (double)w_hits / (double)std::max<int64_t>(1, w_picks);
  out[8] = (double)w_pf_hits / (double)std::max<int64_t>(1, w_picks);
  out[9] = (double)upf / (double)std::max<int64_t>(1, rpf);
  out[10] = 100.0 * w_drop_mass / std::max(1e-9, w_tot_mass);
}

// out[9]: tok_s, ms_per_tok, comp_ms, wait_ms, draft_ms, mb_per_tok, toks_per_verify, dedup_ratio, tokens
void sim_speculative(
    const int16_t* warm_e, int T_warm,
    const int32_t* tokens, int prompt_len, int gen_len,
    const int16_t* true_e, const float* true_w,
    const int16_t* pred_e, const float* pred_p, int M_max,
    const int32_t* dspark_drafts, const float* dspark_prob, int block_size, int dspark_off,
    double eff_bw_gbs, double ssd_bw_gbs, double ssd_lat_us,
    double cache_gb, int policy_id, int draft_mode,  // 0=none, 1=lookup, 2=dspark, 3=both
    double draft_thr,
    double router_bytes_total, int lag, int m_max, double p_min,
    int fast_mode, double fast_drop_w, int use_metal, int split_matrix,
    double* out) {
  SimCache cache;
  int total_slots = (int)((cache_gb * 1e9) / (double)RECORD_BYTES);
  cache.init(total_slots, policy_id, 64.0);

  // Pre-warm cache on T_warm tokens from the domain trace
  for (int t = 0; t < T_warm; ++t) {
    cache.tick(t);
    for (int L = 0; L < NL; ++L) {
      const int16_t* pk = warm_e + ((size_t)t * NL + L) * K;
      for (int j = 0; j < K; ++j) cache.pinned[L * NE + pk[j]] = 1;
      for (int j = 0; j < K; ++j) {
        cache.ensure_slot(L, (int)pk[j], 0.0, 0.0, false, 0.0);
        cache.touch(L, (int)pk[j], t);
      }
      for (int j = 0; j < K; ++j) cache.pinned[L * NE + pk[j]] = 0;
    }
  }

  SimSSD ssd;
  ssd.init(ssd_bw_gbs, ssd_lat_us, split_matrix != 0);
  double r_bpl = router_bytes_total / (double)NL;
  int m_lim = std::min(m_max, M_max);
  double dspark_ms = DSPARK_PROPOSE_BYTES / (eff_bw_gbs * 1e6) + (use_metal ? 0.3 : 0.8);

  double now_ms = 0.0, wait_tot = 0.0, comp_tot = 0.0, draft_tot = 0.0;
  int64_t verify_passes = 0, accepted_toks = 0, union_sum = 0, naive_sum = 0;

  auto lookup_prop = [&](int pos, int* out_d) -> int {
    if (pos < 2) return 0;
    int max_n = std::min(16, pos);
    for (int n = max_n; n >= 2; --n) {
      const int32_t* pat = tokens + (pos - n + 1);
      for (int st = pos - n; st >= 0; --st) {
        if (std::memcmp(tokens + st, pat, (size_t)n * sizeof(int32_t)) == 0) {
          int cnt = std::min(5, pos - (st + n));
          if (cnt > 0) {
            for (int j = 0; j < cnt; ++j) out_d[j] = tokens[st + n + j];
            return cnt;
          }
        }
      }
    }
    return 0;
  };

  int drafts[8];
  int union_e[NE];
  double union_w[NE];
  uint8_t seen_pf[NE];
  int t = 0;
  int tok_clock = T_warm;

  while (t < gen_len) {
    int pos = prompt_len + t;
    int nd = 0;
    bool used_ds = false;
    if (draft_mode == 1) {
      nd = lookup_prop(pos, drafts);
    } else if (draft_mode == 2) {
      int src = t - (dspark_off - 1);
      if (t >= 1 && src >= 0) {
        nd = 0;
        for (int j = 0; j < block_size; ++j) {
          if (dspark_prob[(size_t)src * block_size + j] >= (float)draft_thr) {
            drafts[nd++] = dspark_drafts[(size_t)src * block_size + j];
          } else {
            break;
          }
        }
        used_ds = true;
      }
    } else if (draft_mode == 3) {
      int lk[8];
      int nlk = lookup_prop(pos, lk);
      int src = t - (dspark_off - 1);
      if (nlk >= 3) {
        nd = nlk;
        for (int j = 0; j < nd; ++j) drafts[j] = lk[j];
      } else if (t >= 1 && src >= 0) {
        nd = 0;
        for (int j = 0; j < block_size; ++j) {
          if (dspark_prob[(size_t)src * block_size + j] >= (float)draft_thr) {
            drafts[nd++] = dspark_drafts[(size_t)src * block_size + j];
          } else {
            break;
          }
        }
        used_ds = true;
        if (nd == 0 && nlk > 0) {
          nd = nlk;
          for (int j = 0; j < nd; ++j) drafts[j] = lk[j];
        }
      } else {
        nd = nlk;
        for (int j = 0; j < nd; ++j) drafts[j] = lk[j];
      }
    }
    nd = std::min(nd, gen_len - 1 - t);
    int B = 1 + nd;

    if (used_ds) {
      now_ms += dspark_ms;
      draft_tot += dspark_ms;
    }

    int acc = 0;
    for (int j = 0; j < nd; ++j) {
      if (drafts[j] == tokens[pos + 1 + j]) acc++;
      else break;
    }

    cache.tick(tok_clock);

    auto enqueue_union = [&](int target_L, int target_step) {
      if (!pred_e) return;
      std::memset(seen_pf, 0, sizeof(seen_pf));
      for (int b = 0; b < B; ++b) {
        int tb = t + b;
        const int16_t* pe = pred_e + ((size_t)tb * NL + target_L) * M_max;
        const float* pp = pred_p ? (pred_p + ((size_t)tb * NL + target_L) * M_max) : nullptr;
        for (int i = 0; i < m_lim; ++i) {
          double ph = std::min(0.98, 6.0 * (pp ? (double)pp[i] : 0.10));
          if (p_min > 0.0 && ph < p_min) break;
          int e = (int)pe[i];
          if (!seen_pf[e]) {
            seen_pf[e] = 1;
            ssd.enqueue_pf(target_step, target_L, e, ph, cache);
          }
        }
      }
    };

    if (pred_e) {
      for (int tl = 0; tl < std::min(lag, NL); ++tl) enqueue_union(tl, (int)verify_passes * NL + tl);
    }

    for (int L = 0; L < NL; ++L) {
      int step_id = (int)verify_passes * NL + L;
      ssd.advance_to(now_ms, cache, step_id);
      if (pred_e && L + lag < NL) enqueue_union(L + lag, (int)verify_passes * NL + L + lag);

      // Union of true experts across the B tokens
      int nu = 0;
      std::memset(seen_pf, 0, sizeof(seen_pf));
      for (int b = 0; b < B; ++b) {
        const int16_t* pk = true_e + ((size_t)(t + b) * NL + L) * K;
        const float* wt = true_w + ((size_t)(t + b) * NL + L) * K;
        double ws = 0.0;
        for (int j = 0; j < K; ++j) ws += (double)wt[j];
        for (int j = 0; j < K; ++j) {
          int e = (int)pk[j];
          double wn = (double)wt[j] / std::max(ws, 1e-9);
          if (!seen_pf[e]) {
            seen_pf[e] = 1;
            union_e[nu] = e;
            union_w[nu] = wn;
            nu++;
          } else {
            for (int u = 0; u < nu; ++u) {
              if (union_e[u] == e && wn > union_w[u]) union_w[u] = wn;
            }
          }
        }
      }
      union_sum += nu;
      naive_sum += B * K;

      double max_wait = now_ms;
      int n_act = 0;
      int act_e[NE];
      for (int u = 0; u < nu; ++u) {
        int e = union_e[u];
        int idx = L * NE + e;
        if (cache.held_ready[idx] >= 0.0) {
          double land = cache.held_ready[idx];
          ssd.mark_consumed(L, e);
          cache.pinned[idx] = 1;
          act_e[n_act++] = e;
          if (land > max_wait) max_wait = land;
        } else {
          if (fast_mode && union_w[u] < fast_drop_w) continue;
          double land = ssd.read_urgent(L, e, now_ms, cache);
          cache.pinned[idx] = 1;
          act_e[n_act++] = e;
          if (land > max_wait) max_wait = land;
        }
      }
      double w_ms = std::max(0.0, max_wait - now_ms);
      now_ms = max_wait;

      double c_ms = layer_compute_ms(eff_bw_gbs, use_metal != 0, std::max(1, n_act), B, r_bpl);
      now_ms += c_ms;
      ssd.advance_to(now_ms, cache, step_id);

      for (int j = 0; j < n_act; ++j) {
        int e = act_e[j];
        cache.touch(L, e, tok_clock);
        cache.pinned[L * NE + e] = 0;
      }
      ssd.cancel_stale(step_id);
      wait_tot += w_ms;
      comp_tot += c_ms;
    }

    double t_ms = token_tail_ms(eff_bw_gbs, B);
    now_ms += t_ms;
    comp_tot += t_ms;
    ssd.advance_to(now_ms, cache, (int)verify_passes * NL + NL - 1);

    int prod = 1 + acc;
    accepted_toks += prod;
    verify_passes++;
    t += prod;
    tok_clock += prod;
  }

  double n_tok = (double)std::max<int64_t>(1, accepted_toks);
  out[0] = 1000.0 * n_tok / std::max(1e-6, now_ms);
  out[1] = now_ms / n_tok;
  out[2] = comp_tot / n_tok;
  out[3] = wait_tot / n_tok;
  out[4] = draft_tot / n_tok;
  out[5] = (double)(ssd.bytes_urgent + ssd.bytes_pf) / 1e6 / n_tok;
  out[6] = n_tok / (double)std::max<int64_t>(1, verify_passes);
  out[7] = (double)naive_sum / (double)std::max<int64_t>(1, union_sum);
  out[8] = n_tok;
}

}  // extern "C"
