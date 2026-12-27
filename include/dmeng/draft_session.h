// Drafting as every front end runs it (dmeng, dmserve, the C API): one Drafter (draft.h) and the sources its mode asks
// for, wired to a bound model. The front end keeps its DraftTarget and its loop.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "dmeng/dflash.h"
#include "dmeng/draft.h"

namespace dm {

struct DraftSessionOpts {
  std::string mode = "none";  // as resolved by DraftSession::resolve
  std::string dflash_path;    // likewise ("": no DFlash)
  int dflash_vocab = 0;       // 0: full vocab; >0: prefix shortlist VO for DFlash head_argmax_n
  DraftOpts ctl;              // the controller's options; mode and lookup are set from `mode`
  bool max_explicit = false;  // ctl.max was asked for (--draft-max): kept as it is, else a DFlash file raises it to its block
  bool fixed = false;         // every source's whole draft every step (a test of the verify)
  std::string cost_file;      // measured pass costs, read when the file exists ("": the manifest's prior)
  double head_thr = -1;       // the model's draft head; -1: its rule's default (0.9; under the cost rule 0)
  int head_backoff0 = 32, head_backoff_max = 256;
  bool head_exact = false, head_q8 = true;
  double tight_cache_gb = 1.5;  // an expert cache under this: the neural drafters' memory is weighed against it (guard_memory)
  bool comp_ram = false;      // comp: stop at the first predicted miss
  std::string light_path, light_dump;  // LightHeadSource
  bool light_q8 = true, light_backoff = true;
  double light_thr = 0;
};

class DraftSession {
 public:
  DraftSession() = default;
  DraftSession(const DraftSession&) = delete;  // the sources' callbacks hold its address
  DraftSession& operator=(const DraftSession&) = delete;
  ~DraftSession() { release_df_pins(); }

  // The mode and the DFlash file in force. mode: none | lookup | fixed | head | both | dflash | comp. dflash_path: the
  // front end's explicit file, which turns drafting on (none -> lookup); without one DMENG_DFLASH_PATH names the file of a
  // run that drafts, and is ignored with drafting off.
  static bool resolve(std::string& mode, std::string& dflash_path, std::string& err);
  // The model's own draft head (Model::draft_head), before any position is run.
  static bool load_head(Model& M, int ctx, bool exact, bool q8, std::string& err);
  // DFlash's context from the prompt just run: its last positions' taps, else the last step's. df null: nothing.
  static void seed_prefill(Model& M, DFlashSource* df);

  // Loads the mode's sources and starts the controller; call it once, after the model is bound and before the prompt (the
  // heads read the prompt's hidden states). M and C must outlive the session. Mode none: nothing is loaded. The model's
  // head changes the size of its state: a ModelLM made before must refresh_info(), a PrefixCache is made after.
  bool init(Model& M, Core& C, const std::string& model_dir, int ctx, const DraftSessionOpts& o, std::string& err);

  DFlashSource* dflash() { return df.n_layers > 0 ? &df : nullptr; }
  bool has_head() const { return hs.M != nullptr; }

  Drafter dr;
  CompDraft comp;
  DFlashSource df;
  LightHeadSource lh;
  HeadSource hs;
  int light_li = -1;         // LightHeadSource's position in the last pass (-1: a single step), kept by the front end's target
  double head_load_s = 0;
  std::string cost_err;      // the cost file could not be read (the prior is in force)

 private:
  // The slots DFlash's last union prefetch pinned (Cache::name), held for the pass it was made for: released before the next
  // batch, when the source restarts (a generation's end) and with the session.
  std::vector<std::pair<int, int>> df_held_;  // (layer, slot)
  std::vector<int> df_held_e_;                // ... and its expert: a slot taken by another record since is left alone
  Core* df_core_ = nullptr;
  void release_df_pins();
  // The drafters' weights take memory the expert cache could have. Under tight_cache_gb a neural draft must gain that share of
  // the cache more (10% to 50%) before it runs, and the trade is logged; with the cost model off it is only logged.
  void guard_memory(Model& M, Core& C, const DraftSessionOpts& o);
};

}  // namespace dm
