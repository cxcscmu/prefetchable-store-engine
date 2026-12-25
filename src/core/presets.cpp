// Modes, profiles and per-model defaults (include/dmeng/presets.h, docs/MANIFEST-PRESETS.md).
#include "dmeng/presets.h"
#include "dmeng/store.h"  // SPARE_GB_DEFAULT

#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <TargetConditionals.h>
#if TARGET_OS_IPHONE && !TARGET_OS_MACCATALYST
#include <os/proc.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#include "../format/derive.h"
#include "../format/files.h"
#include "../format/manifest.h"

namespace dm {

int default_mac_threads() {
#if defined(__APPLE__) && !TARGET_OS_IPHONE
  int p = 0;
  size_t sz = sizeof(p);
  if (sysctlbyname("hw.perflevel0.physicalcpu", &p, &sz, nullptr, 0) == 0 && p > 0)
    return std::min(8, std::max(4, p + 2));
#endif
  return 8;
}

using ms::Json;

// Where a key a folder's manifest leaves out comes from, in this order: the published manifest of the same family
// (published_defaults.inc, generated from python/convert/<family>/moved-store.json: an older manifest without
// `profiles`, or a folder without one run with --profile, resolves as the published one does), then the built-in values
// below, one table for every model. What differs between models is declared in the manifests (modes, profiles,
// defaults, drafting); what is left here is a property of the device class each profile stands for, measured with the
// models of the weight repos (results/ios/p3-gpu/GPU-PREFILL.md: the Mac's GPU share of the prefill;
// results/parity/PARITY.md: run-ahead at depth 1; the phones: 8 readers, run-ahead limited to 0.2 of the token's compute,
// off while the readers are saturated, exact mode only; both phones default to fast mode (exact on request);
// phone-small: the 4-bit resident with the confidence names rule, results/ios). The run-ahead names a step's top_k
// picks ("top_k": the manifest's experts.top_k) unless a profile says otherwise.
#include "published_defaults.inc"
static const char* BUILTIN = R"({
 "modes": {"exact": {"engine": "lossless"}, "fast": {"engine": "approx:drop"}},
 "profiles": {
  "mac": {"mode": "exact", "resident": "resident_q8", "cache": "auto", "prefill_gpu": {"projections": 0.4, "experts": 0.4},
          "run_ahead": {"picks": "top_k", "depth": 1}},
  "phone": {"mode": "fast", "resident": "resident_q8", "cache": "slab", "min_available_gb": 5.0, "readers": 8,
            "spare_memory": {"min_physical_gb": 11.0, "modes": ["exact", "fast"], "probation_gb": 6.0,
                             "calibration": {"stand_in": "a 12 GB phone on the Mac (phone profile, 2 threads, the readers capped to the iPhone 17 Pro's 1.71 GB/s, spare-gb 5, the slab below), dm_gate, one process per model, arms alternating, 400 measured tokens after the code prompt (fast teacher-forced on the exact arm's ids), tok/s off | on; exact ids identical on and off for both models",
                                             "inkling2_loop": {"drive_gbs": 1.71, "slab_gb": 3.76, "exact": "3.14, 3.15 | 3.65, 4.28; drive 466 -> 286-343 MB per token; the Mac's own memory let the system keep 1.2-2.5 GB of the store",
                                                               "fast": "8.42, 8.97 | 9.17, 9.77; drive 69-70 -> 37-41 MB per token, compute 78-87 -> 87-93 ms per token, wait 32-34 -> 15-17 ms, agreement with exact 0.993, 0.990 | 0.993, 0.988"},
                                             "rule": "on in both modes"}},
            "run_ahead": {"picks": "top_k", "depth": 1, "budget": 0.2, "sat_skip": true, "modes": ["exact"]}},
  "phone-small": {"mode": "fast", "resident": "resident_q4", "cache": "slab", "names": {"rule": "confidence", "tau": 0.5, "candidates": 16},
                  "readers": 8, "run_ahead": {"picks": "top_k", "depth": 1, "budget": 0.2, "sat_skip": true, "modes": ["exact"]}}},
 "defaults": {"routers": [], "names": {"rule": "top", "m": 8}, "cross_token": null, "eviction": "auto", "drafts": {"lookup": false, "head": false}}})";

// the published declarations of `family` (null: none, an unknown family)
static const Json* published(const std::string& family) {
  static Json all;
  static bool parsed = false;
  if (!parsed) {
    std::string e;
    if (!ms::json_parse(PUBLISHED_DEFAULTS, all, e)) fprintf(stderr, "dmeng: published defaults: %s\n", e.c_str());
    parsed = true;
  }
  return all.kind == Json::OBJ ? all.get(family) : nullptr;
}

// the family of a folder without a manifest: config.json's model_type ("" if none)
static std::string config_family(const std::string& dir) {
  Json cfg;
  std::string e;
  return ms::json_load(dir + "/config.json", cfg, e) ? cfg["model_type"].str_or("") : "";
}

static bool exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

std::string engine_mode_of(const std::string& mode) {
  if (mode == "exact") return "lossless";
  if (mode == "fast") return "approx:drop";
  return mode;
}

double physical_memory_bytes() {
  if (const char* t = getenv("DMENG_TEST_PHYS_MEM")) return atof(t);  // tests only: another device's memory on this Mac
  uint64_t v = 0;
  size_t n = sizeof v;
  return sysctlbyname("hw.memsize", &v, &n, nullptr, 0) == 0 ? (double)v : 0;
}

std::string device_profile(int64_t avail, double min_gb, std::string& why) {
#if TARGET_OS_IPHONE && !TARGET_OS_MACCATALYST
  if (avail < 0) avail = (int64_t)os_proc_available_memory();
  char b[160];
  snprintf(b, sizeof b, "iOS, %.2f GB available at open (phone from %.1f GB)", avail / 1e9, min_gb);
  why = b;
  return avail >= (int64_t)(min_gb * 1e9) ? "phone" : "phone-small";
#else
  (void)avail;
  (void)min_gb;
  why = "macOS";
  return "mac";
#endif
}

// The engine file of router id `id` (cross-token: xtok), in the order of docs/MANIFEST-PRESETS.md; "" if none
static std::string router_file(const ms::Manifest* m, const std::string& dir, const std::string& id, bool xtok,
                               std::vector<std::string>& notes) {
  std::string src = "routers/" + id + ".safetensors";
  if (m && !xtok) {
    if (const ms::RouterEntry* r = m->router(id)) src = r->path;
  } else if (m) {
    for (auto& x : m->raw["cross_token_routers"].arr)
      if (x["id"].s() == id) src = x["path"].str_or(src);
  }
  const std::string did = "router." + id + ".q8";
  const ms::Derived* d = m ? m->derived_of(did) : nullptr;
  ms::Derived dd = d ? *d : ms::Derived{did, "dmr1", "", {src}, ""};
  auto checked = [&](const std::string& f) -> std::string {  // the manifest's size and sha256 of the file
    std::string e;
    if (m->check_derived(dd, f, e)) return f;
    notes.push_back((xtok ? "cross-token router " : "router ") + id + ": " + e + "; left out");
    return "";
  };
  if (m) {
    const std::string p = m->shipped_path(dd);
    if (!p.empty()) return checked(p);
  }
  if (!m) return "";
  const std::string cached = m->derived_path(dd);
  if (exists(cached)) return checked(cached);
  if (xtok || !exists(dir + "/" + src)) {
    notes.push_back((xtok ? "cross-token router " : "router ") + id + ": no file found, left out");
    return "";
  }
  mkdir(m->cache_dir().c_str(), 0755);
  ms::DeriveStats st;
  std::string err;
  const std::string tmp = cached + ".part";
  fprintf(stderr, "dmeng: deriving %s into %s (first use)\n", did.c_str(), cached.c_str());
  if (!ms::derive_router(dir + "/" + src, tmp, 8, false, st, err)) {
    notes.push_back("router " + id + ": " + err);
    return "";
  }
  if (!dd.sha256.empty()) {
    std::string e2;
    if (ms::sha256_file(tmp, e2, false) != dd.sha256) {
      notes.push_back("router " + id + ": the derived file does not match the manifest's sha256, left out");
      unlink(tmp.c_str());
      return "";
    }
  }
  if (rename(tmp.c_str(), cached.c_str()) != 0) return "";
  return cached;
}

static const Json* member(const Json* o, const std::string& k) { return o && o->kind == Json::OBJ ? o->get(k) : nullptr; }

// experts.top_k of the folder: its manifest's, else config.json's (a folder without a manifest)
static int top_k_of(const ms::Manifest* m, const std::string& dir) {
  if (m) return (int)m->top_k;
  Json cfg;
  std::string e;
  if (!ms::json_load(dir + "/config.json", cfg, e)) return 0;
  const Json& tc = cfg["text_config"].kind == Json::OBJ ? cfg["text_config"] : cfg;
  return (int)tc["num_experts_per_tok"].i(0);
}

// a profile key's "modes" list (run_ahead, spare_memory): whether the mode in force is listed. An entry names a mode
// ("exact" / "fast", or an engine string): it matches by the engine mode's class (lossless: exact, any other: fast), the
// names rule's reading of a mode
static bool mode_listed(const Json& modes, const std::string& engine_mode) {
  const std::string cls = engine_mode == "lossless" ? "exact" : "fast";
  for (auto& x : modes.arr) {
    const std::string m = x.s();
    if (m == cls || engine_mode_of(m) == engine_mode) return true;
  }
  return false;
}

std::string Preset::spare_rule_json() const {
  char g[32];
  snprintf(g, sizeof g, "%g", spare_min_gb);
  std::string o = std::string("{\"min_physical_gb\":") + g + ",\"modes\":";
  if (spare_modes.empty()) {
    o += "null";
  } else {
    o += "[";
    for (size_t i = 0; i < spare_modes.size(); i++) o += (i ? ",\"" : "\"") + spare_modes[i] + "\"";
    o += "]";
  }
  return o + ",\"device\":" + (spare_device ? "true" : "false") + ",\"mode\":" + (spare_mode ? "true" : "false") + "}";
}

int resident_bits_of(const std::string& id) { return id == "resident_q4" || id == "resident_q4m" ? 4 : id == "resident_q8" ? 8 : 0; }

std::vector<std::string> resident_keep_8bit(const std::string& path) {
  std::vector<std::string> out;
  ms::DmFile f;
  std::string e;
  if (path.empty() || !f.open(path, e)) return out;
  const std::string* v = f.get("resident_keep_8bit");
  if (!v) return out;
  std::stringstream ss(*v);
  for (std::string x; std::getline(ss, x, ',');)
    if (!x.empty()) out.push_back(x);
  return out;
}

void Resolved::set_resident(const std::string& id, const std::string& path) {
  resident = id;
  resident_bits = resident_bits_of(id);
  resident_keep = resident_keep_8bit(path);
}

static std::string json_strings(const std::vector<std::string>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); i++) o += (i ? ",\"" : "\"") + v[i] + "\"";
  return o + "]";
}

bool resolve_preset(const std::string& dir, const std::string& profile_req, const std::string& mode_req, const std::string& derived_dir,
                    int64_t avail, Preset& p, std::string& err) {
  p = Preset();
  ms::Manifest man;
  const ms::Manifest* m = nullptr;
  if (exists(dir + "/moved-store.json")) {
    if (!man.load(dir, err)) return false;
    man.cache_override = derived_dir;
    m = &man;
    p.cache_dir = man.cache_dir();
    p.family = man.family;
  }
  if (!m && (profile_req.empty() || profile_req == "auto")) {  // a folder without a manifest (the tiny test models): no
    // profile unless one is named, the engine's built-in values
    p.profile = "none";
    p.profile_why = "no moved-store.json";
    p.mode = mode_req.empty() ? "exact" : mode_req;
    p.engine_mode = engine_mode_of(p.mode);
    p.engine_mode_from = p.mode == "exact" || p.mode == "fast" ? "modes." + p.mode : "given";
    return true;
  }
  if (!m) {  // a named profile on a folder without a manifest: the family from config.json, its published declarations
    p.family = config_family(dir);
    if (!published(p.family)) {
      err = "profile " + profile_req + ": no moved-store.json and no known model_type in config.json (--profile none runs without one)";
      return false;
    }
    p.cache_dir = dir + "/.dmeng";
  }
  Json bi;
  std::string jerr;
  if (!ms::json_parse(BUILTIN, bi, jerr)) {
    err = "built-in presets: " + jerr;
    return false;
  }
  static const Json none;
  const Json& raw = m ? m->raw : none;
  const Json* pub = published(p.family);  // the family's published declarations (the second source of every key)
  // the profile
  const std::string want = profile_req == "auto" ? "" : profile_req;
  if (want.empty()) {
    const Json* mg = member(member(member(&raw, "profiles"), "phone"), "min_available_gb");
    if (!mg) mg = member(member(member(pub, "profiles"), "phone"), "min_available_gb");
    if (!mg) mg = member(member(member(&bi, "profiles"), "phone"), "min_available_gb");
    p.profile = device_profile(avail, mg ? mg->f(5.0) : 5.0, p.profile_why);
  } else {
    p.profile = want;
    p.profile_why = "chosen (--profile)";
  }
  const Json* mp = member(member(&raw, "profiles"), p.profile);
  const Json* fp = member(member(pub, "profiles"), p.profile);
  const Json* bp = member(member(&bi, "profiles"), p.profile);
  if (!mp && !fp && !bp) {
    err = "profile " + p.profile + ": not declared in the manifest's profiles (mac, phone, phone-small)";
    return false;
  }
  const Json* md = member(&raw, "defaults");
  const Json* fd = member(pub, "defaults");
  const Json* bd = member(&bi, "defaults");
  auto prof = [&](const char* k) {  // the folder's profile, the published one, the built-in one
    const Json* v = member(mp, k);
    if (!v) v = member(fp, k);
    return v ? v : member(bp, k);
  };
  auto dflt = [&](const char* k) {  // a profile's own value, then the defaults (the folder's, the published, the built-in)
    const Json* v = prof(k);
    if (!v) v = member(md, k);
    if (!v) v = member(fd, k);
    return v ? v : member(bd, k);
  };
  // the mode
  const Json* pm = prof("mode");
  p.mode = !mode_req.empty() ? mode_req : pm ? pm->str_or("exact") : "exact";
  const Json* me = member(member(member(&raw, "modes"), p.mode), "engine");
  if (!me) me = member(member(member(pub, "modes"), p.mode), "engine");
  if (!me) me = member(member(member(&bi, "modes"), p.mode), "engine");
  p.engine_mode = me ? me->str_or(engine_mode_of(p.mode)) : engine_mode_of(p.mode);
  p.engine_mode_from = me ? "modes." + p.mode : "given";  // (no declaration of that name: an explicit engine string)
  // then the profile's own declaration of the mode (measured per device), the folder's profile, else the published one:
  // its "engine" over the model-level one (its descriptive fields ride along for the reader; the engine reads "engine")
  const Json* pe = member(member(member(mp, "modes"), p.mode), "engine");
  if (!pe) pe = member(member(member(fp, "modes"), p.mode), "engine");
  if (pe && pe->kind == Json::STR) {
    p.engine_mode = pe->s();
    p.engine_mode_from = "profiles." + p.profile + ".modes." + p.mode;
  }
  // the in-memory weights: the profile's own declaration for the mode in force (profiles.<p>.modes.<mode>.resident, the
  // folder's profile, else the published one; "exact" / "fast" only, an engine string given as the mode takes the
  // profile's), else the profile's resident; each taken when its file is in the folder, else the next, else resident_q8.
  // The file is bound at open: a mode change is a new open, which resolves it again.
  for (auto* src : {mp, fp}) {
    const Json* ms_ = member(src, "modes");
    if (!ms_ || ms_->kind != Json::OBJ || !p.resident_modes.empty()) continue;
    for (auto& kv : ms_->obj)
      if (const Json* r = member(&kv.second, "resident"); r && r->kind == Json::STR) p.resident_modes.push_back({kv.first, r->s()});
  }
  const Json* pr = prof("resident");
  std::vector<std::pair<std::string, std::string>> want_res;  // (id, where it is declared)
  for (auto& rm : p.resident_modes)
    if (rm.first == p.mode) want_res.push_back({rm.second, "profiles." + p.profile + ".modes." + p.mode});
  want_res.push_back({pr ? pr->str_or("resident_q8") : "resident_q8", pr ? "profiles." + p.profile : "built-in"});
  p.resident_id = "resident_q8";
  for (size_t i = 0; i < want_res.size(); i++) {
    const std::string& id = want_res[i].first;
    p.resident_from = want_res[i].second;
    const std::string next = i + 1 < want_res.size() ? want_res[i + 1].first : "resident_q8";
    if (id == "resident_q8") break;
    if (!m) {
      p.notes.push_back(id + ": no manifest, " + next + " used");
      continue;
    }
    const ms::Derived* d = m->derived_of(id);
    const ms::Derived* d8 = m->derived_of("resident_q8");
    ms::Derived dd = d ? *d : ms::Derived{id, "dmres1", "", d8 ? d8->from : std::vector<std::string>{"resident.safetensors"}, ""};
    std::string f = m->shipped_path(dd);
    if (f.empty() && exists(m->derived_path(dd))) f = m->derived_path(dd);
    if (!f.empty() && !m->check_derived(dd, f, err)) return false;
    if (f.empty()) {
      p.notes.push_back(id + ": not in the folder, " + next + " used");
      continue;
    }
    p.resident_id = id;
    p.resident = f;
    break;
  }
  if (p.resident_id == "resident_q8" && want_res.back().first != "resident_q8") p.resident_from = "fallback";
  p.resident_bits = resident_bits_of(p.resident_id);
  if (!p.resident.empty()) p.resident_keep = resident_keep_8bit(p.resident);
  const Json* pc = prof("cache");
  p.cache = pc ? pc->str_or("auto") : "auto";
  if (const Json* cs = prof("cache_start"); cs && cs->kind == Json::OBJ) {
    const std::string rule = (*cs)["rule"].str_or("");
    char b[64];
    if (rule == "free_level") {
      snprintf(b, sizeof b, "free_level:%d", (int)(*cs)["floor_pct"].i(14));
    } else if (rule == "headroom") {
      snprintf(b, sizeof b, "headroom:%g", (*cs)["headroom_gb"].f(3.0));
    } else {
      err = "profile " + p.profile + ": cache_start.rule must be headroom or free_level";
      return false;
    }
    p.cache_start = b;
  }
  // the slab's sizing rule (cache "slab", the iPhone): the profile's "cache_slab", else the built-in "available" rule
  if (const Json* sl = prof("cache_slab"); sl && sl->kind == Json::OBJ) {
    const std::string rule = (*sl)["rule"].str_or("");
    SlabRule& s = p.slab;
    if (rule == "footprint_target") {
      s.rule = rule;
      s.target_gb = (*sl)["target_gb"].f(0);
      s.non_cache_gb = (*sl)["non_cache_gb"].f(0);
      if (s.target_gb <= 0 || s.non_cache_gb < 0) {
        err = "profile " + p.profile + ": cache_slab footprint_target needs target_gb > 0 and non_cache_gb >= 0";
        return false;
      }
    } else if (rule == "available") {
      s.state_gb = (*sl)["state_gb"].f(s.state_gb);
      s.margin_gb = (*sl)["margin_gb"].f(s.margin_gb);
    } else {
      err = "profile " + p.profile + ": cache_slab.rule must be available or footprint_target";
      return false;
    }
    s.min_gb = (*sl)["min_gb"].f(s.min_gb);
    s.max_gb = (*sl)["max_gb"].f(s.max_gb);
  }
  // names
  if (const Json* rt = dflt("routers")) {
    for (auto& id : rt->arr) {
      const std::string f = router_file(m, dir, id.s(), false, p.notes);
      if (!f.empty()) {
        p.router_id = id.s();
        p.routers = f;
        break;
      }
    }
  }
  // the names rule: one rule, or one per mode ({"exact": rule, "fast": rule}) taken for the mode in force (an engine
  // string given as the mode: exact when lossless, else fast); a per-mode block without this mode falls through to the
  // next source (the published profile, the built-in one, the defaults)
  const std::string nmode = p.mode == "exact" || p.mode == "fast" ? p.mode : p.engine_mode == "lossless" ? "exact" : "fast";
  auto rule_of = [&](const Json* nm) -> const Json* {
    if (!nm || nm->kind != Json::OBJ) return nullptr;
    return (*nm)["rule"].kind == Json::STR ? nm : member(nm, nmode);
  };
  const Json* nm = nullptr;
  for (const Json* o : {mp, fp, bp, md, fd, bd})
    if (!nm) nm = rule_of(member(o, "names"));
  if (nm) {
    if ((*nm)["rule"].s() == "confidence") {
      p.tau = (*nm)["tau"].f(0.5);
      p.cand = (int)(*nm)["candidates"].i(16);
    } else {
      p.m = (int)(*nm)["m"].i(8);
    }
  }
  if (const Json* xt = dflt("cross_token"); xt && xt->kind == Json::OBJ) {
    for (auto& id : (*xt)["routers"].arr) {
      const std::string f = router_file(m, dir, id.s(), true, p.notes);
      if (!f.empty()) {
        p.xtok_id = id.s();
        p.xtok = f;
        break;
      }
    }
    p.xtok_tau = (*xt)["tau"].f(0.5);
    p.rd_prio = !p.xtok.empty() && (*xt)["priority_reads"].kind == Json::BOOL && (*xt)["priority_reads"].b;  // (older manifests)
  }
  // speculative reads (router and cross-token names) by priority, nearest step first, instead of first in, first out:
  // defaults.priority_reads (every family's declaration), else the cross-token entry's (an older manifest)
  if (const Json* pr = dflt("priority_reads"); pr && pr->kind == Json::BOOL) p.rd_prio = pr->b && (!p.routers.empty() || !p.xtok.empty());
  if (const Json* ev = dflt("eviction")) p.evict = ev->str_or("auto");
  if (const Json* lc = dflt("layer_caps")) p.layer_caps = lc->str_or("");
  if (const Json* dr = dflt("drafts")) {  // {"lookup": B, "head": B}; a bool (an older manifest): the lookup drafts
    if (dr->kind == Json::BOOL) {
      p.draft_lookup = dr->b;
    } else if (dr->kind == Json::OBJ) {
      for (auto& kv : dr->obj)
        if (kv.first != "lookup" && kv.first != "head" && kv.first != "max")
          return (err = "profile " + p.profile + ": drafts." + kv.first + ": not a drafting source (lookup, head) nor the pass width (max)"), false;
      p.draft_lookup = (*dr)["lookup"].kind == Json::BOOL && (*dr)["lookup"].b;
      p.draft_head = (*dr)["head"].kind == Json::BOOL && (*dr)["head"].b;
      if (const Json* mx = dr->get("max")) {  // the most drafts one pass verifies on this device class (the pass width less one)
        const double v = mx->kind == Json::NUM ? mx->f(0) : 0;
        if (v < 1 || v > 7 || v != (int)v) return (err = "profile " + p.profile + ": drafts.max must be an integer 1..7"), false;
        p.draft_max = (int)v;
      }
    } else {
      return (err = "profile " + p.profile + ": drafts must be {\"lookup\": bool, \"head\": bool}"), false;
    }
  }
  if (const Json* pg = prof("prefill_gpu"); pg && pg->kind == Json::OBJ) {  // per profile only (the device decides)
    p.gpu_frac = (*pg)["projections"].f(0);
    p.gpu_experts = (*pg)["experts"].f(0);
#ifndef DM_METAL
    if (p.gpu_frac > 0 || p.gpu_experts > 0) p.notes.push_back("prefill_gpu: a build without Metal, CPU only");
    p.gpu_frac = p.gpu_experts = 0;
#endif
  }
  if (const Json* ra = prof("run_ahead"); ra && ra->kind == Json::OBJ) {  // per profile only (measured per device)
    p.run_ahead = (*ra)["picks"].kind == Json::STR && (*ra)["picks"].s() == "top_k" ? top_k_of(m, dir) : (int)(*ra)["picks"].i(0);
    p.run_ahead_depth = (int)(*ra)["depth"].i(1);
    p.ra_budget = (*ra)["budget"].f(0);
    p.ra_max_tok = (int)(*ra)["max_tok"].i(0);
    p.ra_sat_skip = (*ra)["sat_skip"].kind == Json::BOOL && (*ra)["sat_skip"].b;
    if ((*ra)["modes"].kind == Json::ARR && !mode_listed((*ra)["modes"], p.engine_mode)) p.run_ahead = 0;  // (the phones: exact)
  }
  if (const Json* rd = prof("readers"); rd && rd->kind == Json::NUM) p.readers = (int)rd->i(0);
  // spare memory (store.h, Cache::file_under): on where the device has at least min_physical_gb of physical memory (the
  // phone: 11, the 12 GB class; a 6 or 8 GB phone has no spare pages) and the mode in force is in its "modes" (the phone:
  // exact; none listed: every mode), its probation budget probation_gb; undeclared = off
  if (const Json* sm = prof("spare_memory"); sm && sm->kind == Json::OBJ && (*sm)["min_physical_gb"].kind == Json::NUM) {
    p.spare_declared = true;
    p.spare_min_gb = (*sm)["min_physical_gb"].f(0);
    const double phys = physical_memory_bytes();
    p.spare_device = p.spare_min_gb > 0 && phys >= p.spare_min_gb * 1e9;
    if ((*sm)["modes"].kind == Json::ARR) {
      for (auto& x : (*sm)["modes"].arr) p.spare_modes.push_back(x.s());
      p.spare_mode = mode_listed((*sm)["modes"], p.engine_mode);
    }
    p.spare_mem = p.spare_device && p.spare_mode;
    if ((*sm)["probation_gb"].kind == Json::NUM) p.spare_gb = (*sm)["probation_gb"].f(0);
    if (const Json* pr = member(sm, "promote"); pr && pr->kind == Json::OBJ) {
      if ((*pr)["uses"].kind == Json::NUM) p.spare_uses = (int)(*pr)["uses"].i(0);
      if ((*pr)["margin"].kind == Json::NUM) p.spare_margin = (*pr)["margin"].f(0);
      if ((*pr)["copy_mb"].kind == Json::NUM) p.spare_copy_mb = (*pr)["copy_mb"].f(0);
    }
  }
  // the context positions (per profile only: the KV reserve the device class holds, measured per model)
  if (const Json* cx = prof("ctx")) {
    const Json* n = cx->kind == Json::OBJ ? member(cx, "positions") : cx;
    if (!n || n->kind != Json::NUM || n->i(0) <= 0) return (err = "profile " + p.profile + ": ctx must be N or {\"positions\": N} with N > 0"), false;
    p.ctx = (int)n->i(0);
  }
  return true;
}

void names_rule(const Preset& p, bool profiled, bool m_given, int m, bool tau_given, double tau, bool cand_given, int cand, int& m_out,
                double& tau_out, int& cand_out) {
  m_out = m_given ? m : profiled ? p.m : m;
  cand_out = cand_given ? cand : profiled ? p.cand : cand;
  // tau_out < 0 = a plain top m (Routers::tau: 0 would be the confidence rule with a zero threshold, every candidate)
  if (tau_given) tau_out = tau > 0 ? tau : -1;             // the confidence rule, or (<= 0) a plain top m
  else if (m_given) tau_out = -1;                           // an explicit top m is not replaced by the profile's rule
  else tau_out = profiled && p.tau > 0 ? p.tau : (tau > 0 ? tau : -1);
}

static std::string q(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}

int64_t SlabRule::bytes(int64_t avail, int64_t resident, int64_t router) const {
  auto B = [](double gb) { return (int64_t)(gb * 1e9); };
  const int64_t b = rule == "footprint_target" ? B(target_gb) - B(non_cache_gb) : avail - resident - router - B(state_gb) - B(margin_gb);
  return std::min<int64_t>(B(max_gb), std::max<int64_t>(B(min_gb), b));
}

std::string SlabRule::json() const {
  std::ostringstream o;
  o << "{\"rule\":" << q(rule);
  if (rule == "footprint_target") o << ",\"target_gb\":" << target_gb << ",\"non_cache_gb\":" << non_cache_gb;
  else o << ",\"state_gb\":" << state_gb << ",\"margin_gb\":" << margin_gb;
  o << ",\"min_gb\":" << min_gb << ",\"max_gb\":" << max_gb << "}";
  return o.str();
}

std::string Preset::json() const {
  std::ostringstream o;
  o << "{\"profile\":" << q(profile) << ",\"profile_why\":" << q(profile_why) << ",\"mode\":" << q(mode) << ",\"engine_mode\":" << q(engine_mode)
    << ",\"engine_mode_from\":" << q(engine_mode_from) << ",\"resident\":" << q(resident_id);
  if (!resident_modes.empty()) {  // (a profile declaring the in-memory weights per mode: which one this mode took, and why)
    o << ",\"resident_from\":" << q(resident_from) << ",\"resident_bits\":" << resident_bits << ",\"resident_modes\":{";
    for (size_t i = 0; i < resident_modes.size(); i++) o << (i ? "," : "") << q(resident_modes[i].first) << ":" << q(resident_modes[i].second);
    o << "}";
  }
  if (!resident_keep.empty()) o << ",\"resident_keep_8bit\":" << json_strings(resident_keep);  // (a mixed file only)
  o << ",\"cache\":" << q(cache) << ",\"cache_start\":" << q(cache_start)
    << (cache == "slab" ? ",\"slab\":" + slab.json() : std::string()) << ",\"routers\":" << q(router_id) << ",\"routers_file\":" << q(routers)
    << ",\"names\":" << (tau > 0 ? "{\"rule\":\"confidence\",\"tau\":" + std::to_string(tau) + ",\"candidates\":" + std::to_string(cand) + "}"
                                 : "{\"rule\":\"top\",\"m\":" + std::to_string(m) + "}")
    << ",\"cross_token\":" << q(xtok_id) << ",\"cross_token_file\":" << q(xtok) << ",\"priority_reads\":" << (rd_prio ? "true" : "false")
    << ",\"eviction\":" << q(evict) << ",\"layer_caps\":" << q(layer_caps) << ",\"drafts\":{\"lookup\":" << (draft_lookup ? "true" : "false") << ",\"head\":" << (draft_head ? "true" : "false")
    << (draft_max > 0 ? ",\"max\":" + std::to_string(draft_max) : std::string())  // (declared only)
    << "},\"prefill_gpu\":{\"projections\":" << gpu_frac
    << ",\"experts\":" << gpu_experts << "},\"run_ahead\":{\"picks\":" << run_ahead << ",\"depth\":" << run_ahead_depth << ",\"budget\":" << ra_budget
    << ",\"max_tok\":" << ra_max_tok << ",\"sat_skip\":" << (ra_sat_skip ? "true" : "false") << "},\"readers\":" << readers;
  if (ctx > 0) o << ",\"ctx\":" << ctx;  // (declared only)
  o << ",\"notes\":[";
  for (size_t i = 0; i < notes.size(); i++) o << (i ? "," : "") << q(notes[i]);
  o << "]}";
  return o.str();
}

std::string Resolved::json() const {
  std::ostringstream o;
  o << "{\"profile\":" << q(profile) << ",\"mode\":" << q(mode) << ",\"routers\":" << q(routers) << ",\"names\":"
    << (routers.empty() ? std::string("null")
                        : tau >= 0 ? "{\"rule\":\"confidence\",\"tau\":" + std::to_string(tau) + ",\"candidates\":" + std::to_string(cand) + "}"
                                  : "{\"rule\":\"top\",\"m\":" + std::to_string(m) + "}")
    << ",\"cross_token\":" << q(xtok) << ",\"cache_gb\":" << cache_gb << ",\"cache_auto\":" << (cache_auto ? "true" : "false")
    << ",\"cache_start\":" << (cache_auto ? q(cache_start) : std::string("null"));
  if (!slab.empty()) o << ",\"slab\":" << slab;
  o << ",\"eviction\":" << q(evict) << ",\"drafts\":{\"lookup\":" << (draft == "lookup" || draft == "fixed" || draft == "both" ? "true" : "false")
    << ",\"head\":" << (draft == "head" || draft == "both" ? "true" : "false") << "},\"draft\":" << q(draft) << ",\"prefill_gpu\":{\"projections\":" << gpu_frac
    << ",\"experts\":" << gpu_experts << "},\"run_ahead\":{\"picks\":" << run_ahead << ",\"depth\":" << run_ahead_depth << ",\"budget\":" << ra_budget
    << ",\"max_tok\":" << ra_max_tok << ",\"sat_skip\":" << (ra_sat_skip ? "true" : "false") << "},\"readers\":" << readers
    << ",\"background\":{\"ranks\":" << bg_ranks << ",\"gate\":" << bg_gate << "},\"layer_caps\":" << q(layer_caps)
    << ",\"cross_token_tau\":" << xtok_tau << ",\"priority_reads\":" << rd_prio << ",\"prefill_chunk\":" << prefill_chunk;
  o << ",\"resident\":" << q(resident) << ",\"resident_bits\":" << resident_bits;
  if (!resident_keep.empty()) o << ",\"resident_keep_8bit\":" << json_strings(resident_keep);  // (a mixed file only)
  if (screened_head >= 0) o << ",\"screened_head\":" << (screened_head ? "true" : "false");
  if (spare_mem || !spare_rule.empty()) {  // (on, or the profile declares the rule: the decision and its source)
    o << ",\"spare_memory\":" << (spare_mem ? "true" : "false") << ",\"spare_memory_from\":" << q(spare_from);
    if (!spare_rule.empty()) o << ",\"spare_memory_rule\":" << spare_rule;
  }
  if (spare_mem)
    o << ",\"spare_probation_gb\":" << spare_gb << ",\"spare_promote\":{\"uses\":" << spare_uses << ",\"margin\":" << spare_margin << ",\"copy_mb\":" << spare_copy_mb << "}";
  if (drive_gbs > 0) o << ",\"drive_gbs\":" << drive_gbs;
  if (ctx > 0) o << ",\"ctx\":" << ctx;
  if (draft != "none") o << ",\"draft_max\":" << draft_max;  // (only while drafting: the block is unchanged with it off)
  o << "}";
  return o.str();
}

std::vector<std::pair<std::string, std::string>> declared_prefill(const std::string& dir, const std::string& family, const std::string& profile) {
  std::vector<std::pair<std::string, std::string>> out;
  ms::Manifest m;
  std::string err;
  const bool has = exists(dir + "/moved-store.json") && m.load(dir, err);
  const Json* pub = published(has ? m.family : family);
  auto take = [&](const Json* pf) {  // the block's values, each key replacing an earlier one
    if (!pf || pf->kind != Json::OBJ) return;
    for (auto& kv : pf->obj) {
      const Json& v = kv.second;
      if (kv.first == "notes" || kv.first == "note") continue;
      char b[64];
      if (v.kind == Json::NUM) snprintf(b, sizeof b, "%.17g", v.f(0));
      else if (v.kind == Json::BOOL) snprintf(b, sizeof b, "%d", v.b ? 1 : 0);
      else if (v.kind == Json::STR) snprintf(b, sizeof b, "%s", v.s().c_str());
      else continue;  // notes, calibrations and the like
      bool found = false;
      for (auto& o : out)
        if (o.first == kv.first) o.second = b, found = true;
      if (!found) out.push_back({kv.first, b});
    }
  };
  // the model's: the folder manifest's "prefill", else the family's published one
  const Json* pf = has ? member(&m.raw, "prefill") : nullptr;
  take(pf ? pf : member(pub, "prefill"));
  // then the profile's own "prefill" block (measured per device), the folder's profile, else the published one
  if (!profile.empty() && profile != "none") {
    const Json* pp = has ? member(member(member(&m.raw, "profiles"), profile), "prefill") : nullptr;
    take(pp ? pp : member(member(member(pub, "profiles"), profile), "prefill"));
  }
  return out;
}

std::string prefill_json(const std::vector<std::pair<std::string, std::string>>& kv) {
  std::string o = "{";
  for (size_t i = 0; i < kv.size(); i++) o += (i ? ",\"" : "\"") + kv[i].first + "\":" + q(kv[i].second);
  return o + "}";
}

std::vector<double> draft_cost_prior(const std::string& dir) {
  std::vector<double> v;
  ms::Manifest m;
  std::string err;
  const bool has = exists(dir + "/moved-store.json") && m.load(dir, err);
  // the folder's manifest, else the family's published one (a manifest without the key, or with null there, "none
  // measured": the published prior, which a later engine may carry)
  const Json* pub = published(has ? m.family : config_family(dir));
  const Json* cpp = has ? member(member(&m.raw, "drafting"), "cost_prior") : nullptr;
  if (!cpp || cpp->kind == Json::NUL) cpp = member(member(pub, "drafting"), "cost_prior");
  static const Json none;
  const Json& cp = cpp ? *cpp : none;
  // a prior that states where it comes from: "measured" (step costs of passes) or "estimated" (from measured parts)
  if (cp.kind != Json::OBJ || (cp["measured"].kind != Json::STR && cp["estimated"].kind != Json::STR)) return v;
  for (auto& x : cp["pass_ms_over_step_ms"].arr) v.push_back(x.f(0));
  if (cp["wait_over_step_wait"].kind == Json::ARR && cp["wait_over_step_wait"].arr.size() == v.size())
    for (auto& x : cp["wait_over_step_wait"].arr) v.push_back(x.f(0));
  return v;
}

std::string draft_head_rule(const std::string& dir) {
  ms::Manifest m;
  std::string err;
  const bool has = exists(dir + "/moved-store.json") && m.load(dir, err);
  const Json* pub = published(has ? m.family : config_family(dir));
  const Json* r = has ? member(member(&m.raw, "drafting"), "head_rule") : nullptr;
  if (!r || r->kind != Json::STR) r = member(member(pub, "drafting"), "head_rule");
  return r ? r->str_or("") : "";
}

bool priority_reads_on(int rd_prio, bool planner, bool fast) { return rd_prio >= 0 ? rd_prio != 0 : planner || fast; }

Resolved RunOpts::resolved(double cache_gb_in_force) const {
  Resolved x;
  x.profile = profiled ? preset.profile : "none";
  x.mode = mode;
  x.routers = routers;
  x.m = m;
  x.tau = tau;
  x.cand = cand;
  x.xtok = xtok;
  x.cache_gb = cache_gb_in_force;
  x.cache_auto = cache != "fixed";
  x.cache_start = cache_start;
  if (slab_on) x.slab = slab.json();
  x.evict = evict;
  x.draft = draft;
  x.draft_max = draft_max;
  x.gpu_frac = gpu_frac;
  x.gpu_experts = gpu_experts;
  x.run_ahead = run_ahead > 0 ? run_ahead : 0;
  x.run_ahead_depth = run_ahead_depth;
  x.ra_budget = ra_budget;
  x.ra_max_tok = ra_max_tok;
  x.ra_sat_skip = ra_sat_skip;
  x.readers = readers;
  x.bg_ranks = bg_ranks;
  x.bg_gate = bg_ranks > 0 ? bg_gate : 0;
  x.layer_caps = layer_caps;
  x.xtok_tau = xtok_tau;
  x.rd_prio = rd_prio;
  x.prefill_chunk = prefill_chunk;
  x.spare_mem = spare_mem;
  x.spare_from = spare_from;
  if (profiled && preset.spare_declared) x.spare_rule = preset.spare_rule_json();
  x.spare_gb = spare_mem ? spare_gb : 0;
  x.spare_uses = spare_uses;
  x.spare_margin = spare_margin;
  x.spare_copy_mb = spare_copy_mb;
  x.drive_gbs = drive_gbs;
  x.ctx = ctx_declared ? ctx : 0;
  return x;
}

bool resolve_run(const std::string& dir, const std::string& profile_req, const Given& g, const std::string& derived_dir, int64_t avail,
                 RunOpts& r, std::string& err) {
  Preset& P = r.preset;
  P = Preset();
  if (profile_req != "none" && !resolve_preset(dir, profile_req, g.mode ? *g.mode : "", derived_dir, avail, P, err)) return false;
  r.profiled = profile_req != "none" && P.profile != "none";
  const bool pf = r.profiled;
  r.notes = P.notes;
  // the mode
  r.mode = pf ? P.engine_mode : engine_mode_of(g.mode ? *g.mode : r.mode);
  // the in-memory weights
  if (g.resident) r.resident = *g.resident;
  else if (pf && !P.resident.empty()) r.resident = P.resident;
  // names: the profile's routers (and cross-token routers) only when no early address was given
  const bool addr = g.routers || g.xtok || g.other_address;
  if (g.routers) r.routers = *g.routers == "none" ? "" : *g.routers;
  if (g.xtok) r.xtok = *g.xtok == "none" ? "" : *g.xtok;
  r.routers_from_profile = pf && !addr && !P.routers.empty();
  if (pf && !addr) {
    r.routers = P.routers;
    r.xtok = P.xtok;
    if (!P.xtok.empty()) r.xtok_tau = P.xtok_tau;
    if (P.rd_prio) r.rd_prio = 1;
  }
  if (g.xtok_tau) r.xtok_tau = *g.xtok_tau;
  if (g.rd_prio) r.rd_prio = *g.rd_prio ? 1 : 0;
  names_rule(P, r.routers_from_profile, (bool)g.m, g.m ? *g.m : r.m, (bool)g.tau, g.tau ? *g.tau : r.tau, (bool)g.cand, g.cand ? *g.cand : r.cand, r.m,
             r.tau, r.cand);
  // the cache
  r.evict = g.evict ? *g.evict : pf ? P.evict : r.evict;
  if (g.layer_caps) r.layer_caps = *g.layer_caps;
  else if (pf && !P.layer_caps.empty()) r.layer_caps = P.layer_caps;
  if (g.cache_gb) r.cache = "fixed", r.cache_gb = *g.cache_gb;
  else if (g.cache_auto) r.cache = "auto";
  else if (pf) r.cache = P.cache;
  if (pf) r.cache_start = P.cache_start;
  if (pf) r.slab = P.slab;  // (no profile: the built-in rule)
  r.slab_on = r.cache == "slab";
  // the prompt path
  r.gpu_frac = g.gpu_frac ? *g.gpu_frac : pf ? P.gpu_frac : r.gpu_frac;
  r.gpu_experts = g.gpu_experts ? *g.gpu_experts : pf ? P.gpu_experts : r.gpu_experts;
  if (g.gpu_off) r.gpu_frac = r.gpu_experts = 0;
  // the prompt: an explicit --prefill-chunk; under a profile the batched path with the model's declared sub-chunk and
  // span (0: the manifest's "prefill", as the C API); else (or while recording a routing) the front end's own value
  if (g.prefill_chunk) r.prefill_chunk = *g.prefill_chunk;
  else if (pf && !g.recording) r.prefill_chunk = 0;
  // run-ahead, readers, background reads
  r.run_ahead = g.run_ahead ? *g.run_ahead : pf ? P.run_ahead : r.run_ahead;
  r.run_ahead_depth = g.run_ahead_depth ? *g.run_ahead_depth : pf ? P.run_ahead_depth : r.run_ahead_depth;
  r.ra_budget = g.ra_budget ? *g.ra_budget : pf ? P.ra_budget : r.ra_budget;
  r.ra_max_tok = g.ra_max_tok ? *g.ra_max_tok : pf ? P.ra_max_tok : r.ra_max_tok;
  r.ra_sat_skip = g.ra_sat_skip ? *g.ra_sat_skip : pf ? P.ra_sat_skip : r.ra_sat_skip;
  if (g.readers) r.readers = *g.readers;
  else if (pf && P.readers > 0) r.readers = P.readers;
  if (g.bg_ranks) r.bg_ranks = *g.bg_ranks;  // background reads: explicit only (no profile declares them)
  if (g.bg_gate) r.bg_gate = *g.bg_gate;
  // drafting
  if (g.draft) r.draft = *g.draft;
  else if (g.drafts) r.draft = *g.drafts > 0 ? "lookup" : "none";
  else if (pf) r.draft = P.draft_lookup && P.draft_head ? "both" : P.draft_lookup ? "lookup" : P.draft_head ? "head" : "none";
  r.drafts = r.draft != "none" ? 1 : 0;
  if (g.draft_max) r.draft_max = *g.draft_max;
  else if (pf && P.draft_max > 0) r.draft_max = P.draft_max;
  r.draft_max = std::max(1, std::min(7, r.draft_max));
  // no early names under --drafts 1: on the real 35B and Inkling (agent turns, 6.6 / 7.8 GB) naming the lookup source's
  // picks 4 positions ahead read 40-70 MB per token more than plain decoding and cancelled the passes' gain (early 0: fewer
  // MB per token than plain decoding at the same tokens per step); --early N still sets it
  r.early = g.early ? *g.early : r.drafts > 0 ? 0 : r.early;
  // spare memory: an explicit switch (--spare-mem, the C API's run:spare-mem: the app's) in any mode, else the profile's
  // rule (the device's memory and the mode in force)
  r.spare_mem = g.spare_mem ? *g.spare_mem : pf ? P.spare_mem : r.spare_mem;
  r.spare_from = g.spare_mem ? "explicit" : pf && P.spare_declared ? "rule" : "";
  r.spare_gb = g.spare_gb && *g.spare_gb > 0 ? *g.spare_gb : pf && P.spare_gb > 0 ? P.spare_gb : r.spare_gb > 0 ? r.spare_gb : SPARE_GB_DEFAULT;
  r.spare_uses = g.spare_uses ? std::max(2, *g.spare_uses) : pf && P.spare_uses > 0 ? std::max(2, P.spare_uses) : r.spare_uses;
  r.spare_margin = g.spare_margin ? *g.spare_margin : pf && P.spare_margin == P.spare_margin ? P.spare_margin : r.spare_margin;
  r.spare_copy_mb = g.spare_copy_mb ? *g.spare_copy_mb : pf && P.spare_copy_mb >= 0 ? P.spare_copy_mb : r.spare_copy_mb;
  r.drive_gbs = g.drive_gbs && *g.drive_gbs > 0 ? *g.drive_gbs : 0;  // bench only: never from a profile or a manifest
  // the context positions
  r.ctx_declared = pf && P.ctx > 0;
  if (g.ctx && *g.ctx > 0) r.ctx = *g.ctx;
  else if (r.ctx_declared) r.ctx = P.ctx;
  return true;
}

namespace {
struct RunFlag {
  const char* name;
  const char* alias;
  bool (*set)(const std::string& v, Given& g);
};
template <class T>
bool num(const std::string& v, T& out) {
  char* e = nullptr;
  const double d = std::strtod(v.c_str(), &e);
  if (v.empty() || *e) return false;
  out = (T)d;
  return true;
}
#define RF_INT(field) [](const std::string& v, Given& g) { int x; return num(v, x) && ((g.field = x), true); }
#define RF_DBL(field) [](const std::string& v, Given& g) { double x; return num(v, x) && ((g.field = x), true); }
#define RF_STR(field) [](const std::string& v, Given& g) { return (g.field = v), true; }
#define RF_NONE(field) [](const std::string& v, Given& g) { return (g.field = v.empty() ? std::string("none") : v), true; }
const RunFlag RUN_FLAGS[] = {
    {"--mode", nullptr, RF_STR(mode)},
    {"--resident", nullptr, RF_STR(resident)},
    {"--routers", nullptr, RF_NONE(routers)},
    {"--xtok", nullptr, RF_NONE(xtok)},
    {"--m", nullptr, RF_INT(m)},
    {"--rt-tau", nullptr, RF_DBL(tau)},
    {"--rt-cand", nullptr, RF_INT(cand)},
    {"--xtok-tau", nullptr, RF_DBL(xtok_tau)},
    {"--rd-prio", nullptr, [](const std::string& v, Given& g) { int x; return num(v, x) && ((g.rd_prio = x != 0), true); }},
    {"--evict", nullptr, RF_STR(evict)},
    {"--layer-caps", nullptr, RF_STR(layer_caps)},
    {"--cache-gb", nullptr, [](const std::string& v, Given& g) {
       if (v == "auto") return (g.cache_auto = true, g.cache_gb.reset()), true;
       double x;
       return num(v, x) && ((g.cache_gb = x, g.cache_auto = false), true);
     }},
    {"--prefill-gpu-frac", "--gpu-frac", RF_DBL(gpu_frac)},
    {"--prefill-gpu-experts", "--gpu-experts", RF_DBL(gpu_experts)},
    {"--prefill-gpu", nullptr, [](const std::string& v, Given& g) { return (v == "off" || v == "on") && ((g.gpu_off = v == "off"), true); }},
    {"--prefill-chunk", "--chunk", RF_INT(prefill_chunk)},
    {"--run-ahead", nullptr, RF_INT(run_ahead)},
    {"--run-ahead-depth", nullptr, RF_INT(run_ahead_depth)},
    {"--run-ahead-budget", nullptr, RF_DBL(ra_budget)},
    {"--run-ahead-max", nullptr, RF_INT(ra_max_tok)},
    {"--run-ahead-sat-skip", nullptr, [](const std::string& v, Given& g) { int x; return num(v, x) && ((g.ra_sat_skip = x != 0), true); }},
    {"--readers", nullptr, RF_INT(readers)},
    {"--bg-ranks", nullptr, RF_INT(bg_ranks)},
    {"--bg-gate", nullptr, RF_INT(bg_gate)},
    {"--drafts", nullptr, RF_INT(drafts)},
    {"--draft", nullptr, RF_STR(draft)},
    {"--draft-max", nullptr, RF_INT(draft_max)},
    {"--early", nullptr, RF_INT(early)},
    {"--spare-mem", nullptr, [](const std::string& v, Given& g) { int x; return num(v, x) && ((g.spare_mem = x != 0), true); }},
    {"--spare-gb", nullptr, [](const std::string& v, Given& g) { double x; return num(v, x) && x > 0 && ((g.spare_gb = x), true); }},
    {"--spare-uses", nullptr, [](const std::string& v, Given& g) { int x; return num(v, x) && x >= 2 && ((g.spare_uses = x), true); }},
    {"--spare-margin", nullptr, [](const std::string& v, Given& g) { double x; return num(v, x) && ((g.spare_margin = x), true); }},
    {"--spare-copy-mb", nullptr, [](const std::string& v, Given& g) { double x; return num(v, x) && x >= 0 && ((g.spare_copy_mb = x), true); }},
    {"--drive-gbs", nullptr, [](const std::string& v, Given& g) { double x; return num(v, x) && x >= 0 && ((g.drive_gbs = x), true); }},
};
#undef RF_INT
#undef RF_DBL
#undef RF_STR
#undef RF_NONE
const RunFlag* find_flag(const std::string& f) {
  for (const RunFlag& r : RUN_FLAGS)
    if (f == r.name || (r.alias && f == r.alias)) return &r;
  return nullptr;
}
}  // namespace

std::string run_flag_name(const std::string& flag) {
  const RunFlag* r = find_flag(flag);
  return r ? r->name : "";
}

bool run_flag(const std::string& flag, const std::string& value, Given& g, std::string& err) {
  const RunFlag* r = find_flag(flag);
  if (!r) return (err = flag + ": not a run setting"), false;
  if (!r->set(value, g)) return (err = flag + ": bad value '" + value + "'"), false;
  return true;
}
}  // namespace dm
