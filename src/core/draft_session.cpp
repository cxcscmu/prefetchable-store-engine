// The drafting set-up shared by the front ends (draft_session.h).
#include "dmeng/draft_session.h"

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "dmeng/core.h"
#include "dmeng/model.h"
#include "dmeng/presets.h"

namespace dm {

bool DraftSession::resolve(std::string& mode, std::string& dflash_path, std::string& err) {
  static const char* const modes[] = {"none", "lookup", "fixed", "head", "both", "dflash", "comp"};
  if (std::find(std::begin(modes), std::end(modes), mode) == std::end(modes))
    return (err = "none|lookup|fixed|head|both|dflash|comp, got " + mode), false;
  if (!dflash_path.empty()) {
    if (mode == "none") mode = "lookup";
  } else if (const char* env = getenv("DMENG_DFLASH_PATH"); env && *env) {
    if (mode == "none") fprintf(stderr, "dmeng: drafting is off: DMENG_DFLASH_PATH ignored\n");
    else dflash_path = env;
  }
  if (mode == "dflash" && dflash_path.empty()) return (err = "dflash needs a DFlash file (--dflash F or DMENG_DFLASH_PATH)"), false;
  return true;
}

bool DraftSession::load_head(Model& M, int ctx, bool exact, bool q8, std::string& err) {
  return M.set_option("draft_ctx", std::to_string(ctx), err) && M.set_option("draft_exact", exact ? "1" : "0", err) &&
         M.set_option("draft_q8", q8 ? "1" : "0", err) && M.set_option("draft_head", "1", err);
}

void DraftSession::seed_prefill(Model& M, DFlashSource* df) {
  if (!df) return;
  df->reset_ctx();
  const int n = M.dflash_prefill_count();
  std::vector<const float*> t;
  for (int i = 0; i < n; i++) t.push_back(M.dflash_prefill_tap(i));  // (push_ctx skips a null tap)
  df->push_ctx(t.data(), n);
  if (n <= 0) df->push_ctx(M.dflash_tap(-1));
}

void DraftSession::release_df_pins() {
  if (df_core_)
    for (size_t i = 0; i < df_held_.size(); i++) df_core_->cache.unpin_pf(df_held_[i].first, df_held_[i].second, df_held_e_[i]);
  df_held_.clear();
  df_held_e_.clear();
}

bool DraftSession::init(Model& M, Core& C, const std::string& model_dir, int ctx, const DraftSessionOpts& o, std::string& err) {
  if (o.mode == "none") return true;
  const ModelInfo& mi = M.info();
  if (!mi.has_verify)  // never silently plain decoding
    return (err = "drafting is not supported for this family (" + mi.family + "): the model has no multi-position verify pass"), false;
  dr.o = o.ctl;
  dr.o.mode = o.fixed || o.mode == "fixed" ? "fixed" : "lookup";
  dr.o.lookup = o.mode == "lookup" || o.mode == "fixed" || o.mode == "both";

  // every source is in dr.extra before dr.init, which sizes the controller's tables from them; the cheapest are asked first
  if (o.mode == "comp") {  // the lookup's drafts cut by the predicted expert misses of their positions
    if (C.ns.on) return (err = "comp is lossless: exact mode only"), false;
    comp.ram = o.comp_ram;
    comp.core = &C;
    comp.log = &dr.pick_log;
    comp.est = [this](int n) { return dr.est(n); };
    C.pick_log = &dr.pick_log;  // every position's released picks, from the prompt on
    dr.extra.push_back(&comp);
  }
  if (!o.dflash_path.empty()) {
    if (!df.load(o.dflash_path, mi, C.pool.get(), err)) return false;
    if (o.dflash_vocab > 0) df.vocab_limit = o.dflash_vocab;
    M.set_dflash_taps(df.tap_ids);
    df.hidden = [&M] { return M.dflash_tap(-1); };
    df.embed = [&M](int32_t t, float* e) { return M.embed_row(t, e); };
    df.head = [&M](const float* z, float* c) { return M.head_argmax(z, c); };
    df.head_n = [this, &M](const float* z, int n, int32_t* id, float* c) {  // on the CPU: head_argmax row by row, never the GPU's
      return df.cpu_only ? M.Model::head_argmax_n(z, n, id, c, df.vocab_limit) : M.head_argmax_n(z, n, id, c, df.vocab_limit);
    };
    df_core_ = &C;
    df.prefetch = [this, &C](int l, const int32_t* e, int k) {
      if (l == 0) release_df_pins();  // a new batch
      for (int i = 0; i < k; i++) {
        Cache::PfHint hint(C.cache, i);
        const int sl = C.cache.name(l, e[i], C.now(l), C.ra_reserve);
        if (sl >= 0) df_held_.push_back({l, sl}), df_held_e_.push_back(e[i]);
      }
    };
    df.release = [this] { release_df_pins(); };
    df.est = [this](int n) { return dr.est_whole(n); };
    df.adaptive = dr.o.mode != "fixed" && dr.o.gate;  // (a parity or ablation run drafts every step)
    dr.extra.push_back(&df);
    if (!o.max_explicit && dr.o.max < df.block_len - 1) dr.o.max = std::min(DraftCtl::DMAX - 1, df.block_len - 1);
    fprintf(stderr, "dmeng: loaded DFlash %s (%dx%d, block=%d, %.1f MB)\n", o.dflash_path.c_str(), df.n_layers, df.H, df.block_len,
            df.weight_bytes() / 1e6);
  }
  if (!o.light_path.empty()) {
    if (!lh.load(o.light_path, mi.hidden, C.pool.get(), o.light_q8, err)) return false;
    lh.thr = (float)o.light_thr;
    if (!o.light_backoff) lh.backoff0 = lh.backoff_max = 0, lh.gate = false;  // every step, every draft: acceptance measurements
    lh.vocab_out = mi.vocab_out;
    lh.hidden = [this, &M] { return M.final_hidden(light_li); };
    lh.embed = [&M](int32_t t, float* e) { return M.embed_row(t, e); };
    lh.head = [&M](const float* z, float* c) { return M.head_argmax(z, c); };
    lh.est = [this](int n) { return dr.est(n); };
    if (!o.light_dump.empty()) lh.dump = fopen(o.light_dump.c_str(), "wb");
    dr.extra.push_back(&lh);
  }
  if ((o.mode == "head" || o.mode == "both") && o.dflash_path.empty()) {  // (a DFlash file takes the model's own head's place)
    const auto t0 = std::chrono::steady_clock::now();
    if (!load_head(M, ctx, o.head_exact, o.head_q8, err)) return false;
    head_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    hs.M = &M;
    hs.cost_rule = draft_head_rule(model_dir) == "cost" && !o.fixed;
    hs.thr = (float)(o.head_thr >= 0 ? o.head_thr : hs.cost_rule ? 0.0 : 0.9);
    hs.backoff0 = o.head_backoff0;
    hs.backoff_max = o.head_backoff_max;
    if (hs.cost_rule) hs.est = [this](int n) { return dr.est_whole(n); };
    dr.extra.push_back(&hs);
  }

  dr.init(mi.family, dr.o.early > 0 ? &C : nullptr, draft_cost_prior(model_dir));
  dr.reads = &C;
  guard_memory(M, C, o);
  struct stat sb;
  if (!o.cost_file.empty() && stat(o.cost_file.c_str(), &sb) == 0) dr.load_cost(o.cost_file, cost_err);
  return true;
}

void DraftSession::guard_memory(Model& M, Core& C, const DraftSessionOpts& o) {
  const double cache = (double)C.cache.budget_bytes();
  const double nb = (double)((dflash() ? df.weight_bytes() : 0) + (o.light_path.empty() ? 0 : lh.weight_bytes()) + (has_head() ? M.draft_head_bytes() : 0));
  if (nb <= 0 || cache <= 0 || cache >= o.tight_cache_gb * 1e9) return;
  const double share = nb / cache;
  const bool ruled = dr.o.mode != "fixed" && dr.o.gate;
  if (ruled) {
    dr.o.neural_margin = std::min(0.5, std::max(0.1, share));
    df.min_gain = 1 + dr.o.neural_margin;
  }
  fprintf(stderr, "dmeng: small expert cache (%.2f GB): the draft model's %.0f MB are %.0f%% of it; %s\n", cache / 1e9, nb / 1e6, 100 * share,
          ruled ? ("a neural draft runs only when expected to gain " + std::to_string((int)std::lround(100 * (dr.o.margin + dr.o.neural_margin))) + "%").c_str()
                : "drafting every step as asked (the cost model is off)");
}

}  // namespace dm
