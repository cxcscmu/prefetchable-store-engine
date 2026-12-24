// Fast mode's routing rule at one layer, resolved once from the preset (Approx): the one place where the sticky bias, its
// depth scale, the dynamic-k mass, the leave-out thresholds, the confidence gate and the coarse tier's first rank are derived.
// The single step (src/core/moe.cpp), the batched one (src/core/moe_chunk.cpp) and the models' GPU routing
// (GpuHalf::dec_route_moe, through to_gpu) all take their values from here; the GPU's kernel (route_pick_k in
// src/core/gpu_half_shaders.mm) restates keep_count and must_read, and gpu_half_check compares the three.
#pragma once
#include <algorithm>

#include "dmeng/core.h"

namespace dm {

struct RoutingPolicy {
  bool approx_on = false;       // fast mode: everything below does nothing without it
  bool sticky_on = false;       // the experts in memory get bL added to their selection score
  bool sticky_unbiasw = false;  // ... and the weights come from the scores without it (softmax rule; the others' always do)
  bool bdrop = false;           // a missing pick two or more positions of the pass chose is read whatever its weight
  int k_base = 0;               // picks considered, before the dynamic k
  int prog_fine = 0;            // > 0: ranks from it on run from the coarse tier; 0: none do
  int gate_keep = 1;            // the first rank an easy position (gate_thr) leaves out when missing
  float bL = 0.f;               // sticky_beta x the layer's depth scale
  double tau_L = 0;             // > 0: the fewest top picks whose share of the top K's weight reaches it
  double read_w = 0, read_mass = 0, gate_thr = 0;

  bool coarse(int rank) const { return prog_fine > 0 && rank >= prog_fine; }

  // the picks a position keeps under the dynamic k (at least 1, at most k_base); w [K] in rank order, summing to wscale
  int keep_count(const float* w, int K, float wscale) const {
    if (!(tau_L > 0)) return k_base;
    double tot = 0, sum = 0;
    for (int j = 0; j < K; j++) tot += w[j];
    if (tot <= 0) tot = wscale;
    int kd = 0;
    for (; kd < k_base; kd++) {
      if (sum >= tau_L * tot && kd > 0) break;
      sum += w[kd];
    }
    return std::max(1, kd);
  }

  // which of a position's first keff picks must be read: a missing one over read_w or shared (null: none are), then the
  // heaviest missing until the rest weigh at most read_mass. An easy position's missing picks from gate_keep on neither
  // count towards that mass nor are read for it. must [keff] is false at entry
  void must_read(const float* w, float wscale, int keff, const bool* miss, const bool* shared, bool* must) const {
    const bool easy = gate_thr > 0 && (double)(w[0] / wscale) >= gate_thr;
    const int end = easy ? std::min(keff, gate_keep) : keff;
    double mass = 0;
    for (int j = 0; j < end; j++) {
      if (!miss[j]) continue;
      const double f = w[j] / wscale;
      if (f > read_w || (shared && shared[j])) must[j] = true;
      else mass += f;
    }
    while (mass > read_mass) {
      int b = -1;
      for (int j = 0; j < end; j++)
        if (miss[j] && !must[j] && (b < 0 || w[j] > w[b])) b = j;
      if (b < 0) break;
      must[b] = true;
      mass -= w[b] / wscale;
    }
  }

  // the rule's fields of a GpuHalf::DecRouteCfg; coarse_tier: the experts' format has one (Weight::msb2_of)
  template <class Cfg>
  void to_gpu(Cfg& q, bool coarse_tier) const {
    q.approx_on = approx_on, q.sticky_on = sticky_on, q.sticky_unbiasw = sticky_unbiasw, q.bdrop = bdrop;
    q.k_base = k_base, q.gate_keep = gate_keep, q.prog_fine = coarse_tier ? prog_fine : 0;
    q.bL = bL, q.tau_L = (float)tau_L;
    q.read_w = (float)read_w, q.read_mass = (float)read_mass, q.gate_thr = (float)gate_thr;
  }
};

// the rule at physical layer L of NL, for a router that picks top_k; forced: the picks are given (Core::force), no sticky bias.
// The two depth tables are the ones the presets were calibrated with: the bias steps at whole layers (NL / 4, NL / 2,
// 3 NL / 4 rounded down), the dynamic k at the exact quarters, so they can differ by a layer where NL is no multiple of 4
inline RoutingPolicy resolve_layer(int L, int NL, const Approx& ns, int top_k, bool forced = false) {
  RoutingPolicy p;
  p.k_base = top_k;
  p.approx_on = ns.on;
  if (!ns.on) return p;
  NL = std::max(1, NL);
  if (ns.k1 > 0 && ns.k1 < top_k) p.k_base = ns.k1;
  if (ns.sticky_beta > 0 && !forced) {
    const float scale = !ns.sticky_depth ? 1.0f : L < NL / 4 ? 0.70f : L < NL / 2 ? 0.85f : L < (3 * NL) / 4 ? 1.35f : 1.00f;
    p.sticky_on = true;
    p.sticky_unbiasw = ns.sticky_unbiasw != 0;
    p.bL = (float)(ns.sticky_beta * scale);
  }
  if (ns.dynk_thr > 0) {
    const double q = (double)L / NL;
    const double ds = !ns.sticky_depth ? 1.0 : q < 0.25 ? 0.5 : q < 0.50 ? 1.0 : q < 0.75 ? 1.5 : 1.0;
    p.tau_L = std::min(0.995, ns.dynk_thr / ds);
  }
  p.bdrop = ns.bdrop != 0;
  p.prog_fine = std::max(0, ns.prog_fine);
  p.gate_keep = std::max(1, ns.prog_fine);
  p.read_w = ns.read_w, p.read_mass = ns.read_mass, p.gate_thr = ns.gate_thr;
  return p;
}

}  // namespace dm
