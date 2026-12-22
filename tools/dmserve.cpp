// dmserve: the model worker behind python/serve/dmserve.py (the OpenAI-compatible front end). One model process, one request
// at a time; the front end owns HTTP, the tokenizer, the chat template, stop strings and tool-call parsing, and queues.
//
// Protocol (one line per message; numbers in decimal):
//   in   R <rid> <max_new> <temp> <top_p> <top_k> <seed> <n_ids> <n_marks> <n_stop> [<n_skel>]   then four lines: ids, marks,
//        stop ids, the request's tool schema (JSON array on one line); then n_skel lines (default 0), each the token ids of
//        one fragment of the tool-call format of the request's tools (the front end renders and tokenises them): drafts
//        for the skeleton source when drafting is on (--draft; greedy requests only, temperature 0)
//        C <rid>          cancel that request (prefill stops at the next chunk, decode at the next token)
//        A <id> <n_ids> <n_marks>   then two lines: ids, marks. A predicted prefix of the next prompt, prefilled while no
//                         request runs (src/serving/ahead.h); any request cancels it. out: A <id> {json} when it ends
//        S                statistics       Q   quit
//   out  READY {json}     B <rid> {json}  (prompt state ready: what was reused / computed, the prefill timings)
//        T <rid> <id>     one generated token      E <rid> <stop|length|cancel> {json}
//   The E line's json: tokens and timings, "decode" (decode statistics of the request), "decode_first50" (the same for
//   its first 50 decode steps; {} when it made fewer), "mem" (where the process's memory is, MB: LM::mem_json), the live
//   length and the prefix cache's statistics.
//
// Any model family of this build (the family is read from the resident file); the prefix cache and this loop see only
// the LM interface (include/dmeng/lm.h), implemented once for every family by ModelLM.
//
// Modes for measurement: --check IDS_FILE (batched prefill vs token by token: logits, state and the greedy continuation
// must be bit-identical), --prefill-bench IDS_FILE (one cold prefill, timings), --record-routing F (with --prefill-bench:
// write every position's picks per layer, int16 [pos][NL][K]).
//
// Prefill memory and speed: the batched prefill's scratch (~0.5 GB) is freed after every prefill (--keep-scratch keeps it
// between prefills); --gpu-frac F computes that share of each attention projection's rows on the GPU beside the CPU,
// --gpu-experts F the same for the experts' products (builds with DM_METAL; the same bits; default: the profile's, the
// mac profile 0.4 / 0.4; --gpu-min N: sub-chunks of at least N positions).
#include <mach/mach.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "dmeng/workcount.h"
#include "dmeng/address.h"
#include "dmeng/dflash.h"
#include "dmeng/draft.h"
#include "dmeng/model_lm.h"
#include "dmeng/prefill.h"
#include "dmeng/presets.h"
#include "dmeng/sampler.h"
#include "dmeng/session.h"
#include "../src/serving/ahead.h"
#include "../src/serving/hotset.h"
#include "../src/serving/memwatch.h"

using namespace dm;
using sclk = std::chrono::steady_clock;
static double ms_since2(sclk::time_point t) { return std::chrono::duration<double, std::milli>(sclk::now() - t).count(); }
static int sample(const std::vector<float>& lg, double temp, int top_k, double top_p, std::mt19937_64& rng) {
  return dm::sample(lg.data(), (int)lg.size(), temp, top_k, top_p, rng);
}

static std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> v;
  const char* p = s.c_str();
  while (*p) {
    while (*p && !(isdigit((unsigned char)*p) || *p == '-')) p++;
    if (!*p) break;
    char* e;
    long x = strtol(p, &e, 10);
    v.push_back((int)x);
    p = e;
  }
  return v;
}
static std::vector<int> read_ids_file(const std::string& f) {
  std::ifstream in(f);
  std::stringstream ss;
  ss << in.rdbuf();
  return parse_ints(ss.str());
}

struct Args {
  std::string model, resident, family, routers;
  int threads = 8, readers = 4, ctx = 33792, m = 8;
  int kv_plan = 4096;  // positions of per-position state the automatic cache plans for at start (--kv-plan)
  double cache_gb = 5;
  std::string mem = "mlock", res_mem = "mlock";
  int chunk = 0, span = 0, stream = 3;  // 0: the model's declared sub-chunk / span (the manifest's "prefill")
  SessionOptions s;
  std::string check, bench, record;
  int check_gen = 16, bench_rep = 1;
  int ref_chunk = 1;
  std::string draft = "none";  // draft and verify for greedy requests: none | lookup (controller) | fixed
  double draft_thr = -1;               // the model's draft head: as dmeng --draft-thr / --head-backoff (-1: the rule's default)
  int head_backoff0 = 32, head_backoff_max = 256;
  int draft_max = 7, early = 0, probe_every = 48, verify_names = 1, draft_gate = 1, copy_free = 1;
  std::string draft_cost;  // the measured pass costs: read at start (when present), written after each drafted request
  double draft_margin = 0.05;
  std::string dflash_path;
  double gpu_frac = 0;       // prefill: share of each attention projection's rows on the GPU (exact); 0 = CPU only
  double gpu_experts = 0;    // prefill: share of the experts' rows on the GPU (exact); 0 = CPU only
  int gpu_min = 0;           // prefill: GPU for sub-chunks of at least this many positions; 0 = the model's declared
                             // prefill.gpu_min (64 in every published manifest; 256 built in)
  std::string gpu_kernel;    // prefill: "integer" or "matrix" (default) GPU kernel (the same bits)
  bool ref_no_gpu = false;   // --check: the reference run with the GPU split off
  int run_ahead = 0, run_ahead_depth = 1;  // run-ahead while a step waits on reads: picks named (0 = off), depth (profile's)
  double ra_budget = 0;                     // its limits (Core::ra_budget / ra_max_tok / ra_sat_skip; the profile's)
  int ra_max = 0, ra_sat = 0;
  int gpu_min_wave = 0;      // prefill: a wave of landed experts uses the GPU from this many assignments; 0 = 128
  bool keep_scratch = false;  // prefill: keep the scratch between prefills (default: freed after each)
  int ahead_span = 512;       // idle-time prefill: positions per span (a cancel keeps the finished spans); 0 = --span
  bool ahead_park = true;     // idle-time prefill parks the live conversation it replaces
  int ahead_min = 0;          // idle-time prefill: predictions extending the live sequence by fewer positions are not run
  std::string check_ahead_a, check_ahead_b;
  std::string hotset;         // saved hot set: written at quit, refilled in the background at start ("" = off)
  int check_ahead_len = 0;
  std::string check_ckpt;  // --check-ckpt IDS: long / identical / diverging requests through the prefix cache vs cold
  bool cache_auto = false;    // --cache-gb auto: the size from the machine (src/serving/memwatch.h), then the watcher
  MemRule mr;                 // --reserve-gb, --cache-min-gb
  int mem_watch = -1;         // follow macOS memory pressure (default: on with --cache-gb auto)
  int mem_low = -1, mem_high = 35;  // kern.memorystatus_level thresholds (shrink below low, grow back at or above high);
                                    // low -1: the start rule's (watch_low_pct: headroom 20, free_level its floor - 2)
  double mem_grow_s = 30, mem_retry_s = 600;
  std::string evict = "auto", xtok, layer_caps;
  double rt_tau = -1, xtok_tau = 0.5;
  int rd_prio = -1, rt_cand = 16, name_gate = 0;
  // the user-facing surface (include/dmeng/presets.h)
  std::string profile = "auto", mode;
  int fast_head = 1;  // the screened head (exact) for greedy and top-k <= 64 requests; 0 = the full head always
  bool print_defaults = false;
  std::vector<std::pair<std::string, std::string>> model_opts;  // --model-opt NAME=VALUE (Model::set_option, then the engine's)
  std::set<std::string> given;  // flags on the command line (a profile default fills only the others)
  Given g;                      // the run settings given (presets.h run_flag), resolved by resolve_run
};

static const char* HELP_SHORT = R"(usage: dmserve --model DIR [options]   (model worker; launch python/serve/dmserve.py for OpenCode/HTTP)

  Supported flagship families: qwen4_moe (35B), inkling2_loop (Mini), qwen4_exp (180B), deepseek_v41 (510B)

  --model DIR            Model folder (as downloaded via python/fetch.py)
  --mode exact|fast      exact: lossless execution of the model's weights (every selected expert is read and computed)
                         fast:  cache-aware routing (sticky selection, dynamic expert count, progressive precision)
                                with lower accuracy loss than 3-bit quantization (W3_g64) (default: profile's)
  --profile mac|phone|phone-small   Auto-selected from device by default (macOS: mac)
  --cache-gb G|auto      Expert cache budget in GB (default auto: sized from free memory + watcher)
  --drafts 0|1           Speculative draft & verify for greedy/sampled requests (default: profile's)
  --fast-head 0|1        Screened exact output head for greedy and top-k <= 64 (default: 1)
  --model-opt gpu_decode=0|1   Override hardware-adaptive Metal GPU decode (auto by default)
  --help-advanced        Show all advanced worker, router, checkpoint, and memory-watcher flags
)";

static const char* HELP = R"(usage: dmserve --model DIR [options]

profiles and modes (docs/MANIFEST-PRESETS.md)
  --profile auto|mac|phone|phone-small|none   defaults from the profile (auto: the device's; none: the worker's
                         built-in values). A default fills only what the command line leaves unset; --routers or --xtok
                         makes the early address entirely the command line's (--routers none: no names)
  --mode exact|fast|lossless|approx:drop[:w=W]   default: the profile's
  --drafts 0|1           1 = --draft lookup (no early names) (as in dmeng); default: the profile's drafts {lookup, head} (off)
  --print-defaults       print the resolved profile defaults as JSON and exit
  --model-opt NAME=V     a model or engine option (Model::set_option, then Core::set_option: chunk_aff4, prefill_*)
model and memory
  --resident F --family F --ctx N (33792) --threads N (8) --readers N (4) --mem plain|mlock|purgeable|file --res-mem plain|mlock
  --kv-plan N            positions of per-position state the automatic cache plans for at start (4096); past them the
                         watcher lowers the cache as the context grows
  --cache-gb G|auto      default auto under a profile (5 with --profile none); --reserve-gb G (5.5) --cache-min-gb G
                         --headroom-gb G; the watcher: --mem-watch 0|1 --mem-low-pct N --mem-high-pct N
                         --mem-grow-after-s S --mem-retry-s S
  --evict auto|hazard|freq  --layer-caps auto|uniform|none[:fit] (default: the profile's, else auto)
early names (lossless: names only schedule reads)
  --routers F|none --m M --rt-tau T --rt-cand C     the profile's routers and names rule by default
  --xtok F|none --xtok-tau T --rd-prio 0|1   cross-token names (Inkling: source 47 with priority reads by default)
  --name-gate 0|1        1: no new named read while urgent reads wait for a reader (default 0)
prompt path
  --chunk N --span N (the model's declared: its manifest's prefill.chunk / prefill.span) --stream N (3) --gpu-frac F --gpu-experts F (the profile's: mac 0.4 / 0.4)
  --prefill-gpu off (CPU only) --keep-scratch
  --run-ahead N (picks named while a step waits; 0 = off; the profile's: mac 8) --run-ahead-depth D (1)
  --run-ahead-budget X --run-ahead-max N --run-ahead-sat-skip 0|1   its limits (the profile's; built-in: none)
  --spare-mem 0|1 --spare-gb X   spare memory, as dmeng (the profile's rule: phone, at least 11 GB, both modes; 0|1 forces it)
  prefix cache: --ckpt-gb G --ckpt-min N (4) --park-gb G --ckpt-every N --disk DIR|none (default DIR/.dmeng/prefix) --disk-gb G
                --disk-every N (Inkling: 1024) --preload | --no-preload
  --ahead-span N (512) --ahead-park 0|1 --ahead-min N (0)   idle-time prefill (the front end sends the predicted prefix;
                         a prediction extending the live sequence by fewer than --ahead-min positions is left to the request)
  --hotset F|none        saved hot set (default DIR/.dmeng/hotset.bin)
draft and verify (greedy and sampled requests; the ids are plain decoding's for the request's seed)
  --draft none|lookup|fixed --draft-max N (7) --early N (0) --probe-every N (48) --verify-names 0|1 (default 1)
  --draft-cost F|none (default DIR/.dmeng/draft_cost.txt under a profile) --copy-free 0|1 (1)
  --draft-thr P --head-backoff B,M        the model's draft head (--draft head|both), as dmeng (0.9; 32,256)
measurement
  --check IDS --ref-chunk N --gen N | --prefill-bench IDS --rep N --record-routing F | --check-ahead A B --check-ahead-len N
)";

// the process's memory footprint (what the system charges it, as Activity Monitor shows), now and its peak, in MB
static void footprint_mb(double& now, double& peak) {
  task_vm_info_data_t v;
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  now = peak = 0;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &n) != KERN_SUCCESS) return;
  now = v.phys_footprint / MB;
  peak = v.ledger_phys_footprint_peak / MB;
}

static std::mutex out_mu;
static void out(const std::string& s) {
  std::lock_guard<std::mutex> lk(out_mu);
  fwrite(s.data(), 1, s.size(), stdout);
  fputc('\n', stdout);
  fflush(stdout);
}

// ---------------------------------------------------------------------------------------------------- measurement modes
static void set_prefill(Model& m, int chunk, int span, int stream, bool batched_always) {
  std::string e;
  m.set_option("prefill_chunk", std::to_string(chunk), e);
  m.set_option("prefill_span", std::to_string(span), e);
  m.set_option("prefill_stream", std::to_string(stream), e);
  m.set_option("prefill_batched_always", batched_always ? "1" : "0", e);
}

static size_t state_digest(LM& lm, std::vector<uint8_t>& fixed, std::vector<uint8_t>& posd) {
  fixed.resize(lm.info().fixed_bytes);
  lm.save_fixed(fixed.data());
  posd.resize((size_t)lm.pos() * lm.info().pos_bytes);
  lm.save_pos(0, lm.pos(), posd.data());
  return fixed.size() + posd.size();
}

// batched prefill vs the reference (token by token, or the batched code one position at a time with --ref-chunk -1):
// the logits after the prompt bit for bit, every byte of the fixed state and of the KV the prompt left,
// and the greedy continuation itself
static int run_check(ModelLM& lm, const Args& a) {
  std::vector<int> ids = read_ids_file(a.check);
  const int V = lm.info().vocab;
  struct Res {
    std::vector<float> lg;
    std::vector<uint8_t> fx, pd;
    std::vector<int> gen;
    double ms = 0;
    std::string js;
  };
  auto run = [&](int chunk) {
    Res r;
    lm.reset();
    set_prefill(lm.model(), chunk < 0 ? 1 : chunk, chunk > 1 ? a.span : 1, a.stream, chunk < 0);
    r.lg.resize(V);
    PrefillStats st;
    auto t = sclk::now();
    lm.prefill(ids.data(), (int)ids.size(), r.lg.data(), {}, nullptr, &st);
    r.ms = ms_since2(t);
    r.js = st.json.empty() ? "{}" : st.json;
    state_digest(lm, r.fx, r.pd);  // the state the prompt left
    std::vector<float> lg = r.lg;
    std::mt19937_64 rng(0);
    for (int i = 0; i < a.check_gen; i++) {
      int t2 = sample(lg, 0, 0, 1, rng);
      r.gen.push_back(t2);
      lm.step(t2, lg.data());
    }
    return r;
  };
  // --ref-no-gpu: the reference run with the GPU split off (a batched reference for a long prompt, where single steps
  // would take too long; the batched path without the split is itself checked against single steps by this mode)
  std::string e;
  if (a.ref_no_gpu) {
    lm.model().set_option("prefill_gpu_frac", "0", e);
    lm.model().set_option("prefill_gpu_experts", "0", e);
  }
  Res A = run(a.ref_chunk);
  if (a.ref_no_gpu) {
    if (a.gpu_frac > 0) lm.model().set_option("prefill_gpu_frac", std::to_string(a.gpu_frac), e);
    if (a.gpu_experts > 0) lm.model().set_option("prefill_gpu_experts", std::to_string(a.gpu_experts), e);
  }
  Res B = run(a.chunk);
  size_t lg_bad = 0, fx_bad = 0, pd_bad = 0;
  long fx_first = -1, pd_first_pos = -1;
  double lg_md = 0;
  for (int i = 0; i < V; i++) {
    lg_bad += memcmp(&A.lg[i], &B.lg[i], 4) != 0;
    lg_md = std::max(lg_md, (double)std::fabs(A.lg[i] - B.lg[i]));
  }
  for (size_t i = 0; i < A.fx.size(); i++)
    if (A.fx[i] != B.fx[i]) {
      fx_bad++;
      if (fx_first < 0) fx_first = (long)i;
    }
  const size_t pb = std::max<size_t>(1, lm.info().pos_bytes);
  for (size_t i = 0; i < A.pd.size() && i < B.pd.size(); i++)
    if (A.pd[i] != B.pd[i]) {
      pd_bad++;
      if (pd_first_pos < 0) pd_first_pos = (long)(i / pb);
    }
  printf("{\"mode\":\"check\",\"model\":\"%s\",\"positions\":%zu,\"ref_chunk\":%d,\"chunk\":%d,\"logit_bits_differ\":%zu,\"logit_max_diff\":%g,"
         "\"fixed_state_bytes_differ\":%zu,\"fixed_first_differing_byte\":%ld,\"kv_bytes_differ\":%zu,\"kv_first_differing_position\":%ld,"
         "\"greedy_identical\":%s,\"gen_ref\":\"",
         lm.info().name.c_str(), ids.size(), a.ref_chunk, a.chunk, lg_bad, lg_md, fx_bad, fx_first, pd_bad, pd_first_pos, A.gen == B.gen ? "true" : "false");
  for (size_t i = 0; i < A.gen.size(); i++) printf("%s%d", i ? "," : "", A.gen[i]);
  printf("\",\"gen_batched\":\"");
  for (size_t i = 0; i < B.gen.size(); i++) printf("%s%d", i ? "," : "", B.gen[i]);
  printf("\",\"ref_ms\":%.1f,\"batched_ms\":%.1f,\"ref\":%s,\"batched\":%s}\n", A.ms, B.ms, A.js.c_str(), B.js.c_str());
  return (lg_bad || fx_bad || pd_bad || A.gen != B.gen) ? 1 : 0;
}

static int run_bench(ModelLM& lm, const Args& a) {
  std::vector<int> ids = read_ids_file(a.bench);
  std::string e;
  for (int rep = 0; rep < a.bench_rep; rep++) {
    lm.reset();
    std::vector<int16_t> picks;  // a family without its own record: the core's pick log ([pos][steps][K] int16)
    const bool rec_core = rep == 0 && !a.record.empty() && !lm.model().set_option("prefill_record", a.record, e);
    if (rec_core) lm.core().pick_log = &picks;
    std::vector<float> lg(lm.info().vocab);
    PrefillStats st;
    auto t = sclk::now();
    if (getenv("DMSERVE_BENCH_PROGRESS"))  // a time line: positions done (layer by layer) and MB read so far, to stderr
      lm.on_progress = [t](int done, int total, double mb) { fprintf(stderr, "PROG %.0f %d %d %.0f\n", ms_since2(t), done, total, mb); };
    lm.prefill(ids.data(), (int)ids.size(), lg.data(), {}, nullptr, &st);
    double ms = ms_since2(t);
    double fp_now, fp_peak;
    footprint_mb(fp_now, fp_peak);  // after the prefill (its scratch freed unless --keep-scratch)
    if (rep == 0 && !a.record.empty() && !rec_core) lm.model().set_option("prefill_record", "", e);
    if (rec_core) {
      lm.core().pick_log = nullptr;
      if (FILE* f = fopen(a.record.c_str(), "wb")) {
        fwrite(picks.data(), 2, picks.size(), f);
        fclose(f);
      }
    }
    // a few decode steps after it (greedy): decode speed at this context, with the cache as prefill left it
    std::mt19937_64 rng(0);
    std::vector<double> sm;
    int tok = sample(lg, 0, 0, 1, rng);
    for (int i = 0; i < a.check_gen; i++) {
      auto ts = sclk::now();
      lm.step(tok, lg.data());
      sm.push_back(ms_since2(ts));
      tok = sample(lg, 0, 0, 1, rng);
    }
    double dsum = 0;
    for (double v : sm) dsum += v;
    printf("{\"mode\":\"prefill_bench\",\"rep\":%d,\"positions\":%zu,\"chunk\":%d,\"stream\":%d,\"cache_gb\":%.2f,\"ms\":%.1f,\"tok_s\":%.2f,\"mb_read\":%.1f,"
           "\"decode_steps\":%zu,\"decode_tok_s\":%.2f,\"gpu_frac\":%.2f,\"keep_scratch\":%s,\"footprint_mb_after_prefill\":%.1f,"
           "\"footprint_peak_mb\":%.1f,\"read_hist\":[%ld,%ld,%ld,%ld,%ld],\"prefill\":%s}\n",
           rep, ids.size(), a.chunk, a.stream, a.cache_gb, ms, ids.size() / (ms / 1e3), st.mb_read, sm.size(), sm.size() / (dsum / 1e3), a.gpu_frac,
           a.keep_scratch ? "true" : "false", fp_now, fp_peak, st.read_hist[0], st.read_hist[1], st.read_hist[2], st.read_hist[3], st.read_hist[4], st.json.empty() ? "{}" : st.json.c_str());
    fflush(stdout);
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------------- worker
struct Req {
  long rid = 0;
  int max_new = 0, top_k = 0;
  double temp = 0, top_p = 1;
  uint64_t seed = 0;
  std::vector<int> ids, marks, stop;
  // The request's OpenAI tool schema (JSON array, one line, "[]" without tools). For decode-side drafters: the tool-call
  // skeleton a schema forces can be drafted from it; the session's token history is pc.live() (prompt + generated so far).
  std::string tools_json;
  std::vector<std::vector<int32_t>> skel;  // tool-call format fragments (token ids)
  sclk::time_point t_arrive;  // when the reader got it (an idle-time prefill it cancelled delays the start)
};

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i];
    auto v = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    a.given.insert(k);
    if (const std::string rf = run_flag_name(k); !rf.empty()) {  // a run setting: one spelling in every front end (presets.h)
      std::string e;
      if (!run_flag(k, v(), a.g, e)) {
        fprintf(stderr, "flags: %s\n", e.c_str());
        return 2;
      }
      a.given.insert(rf);
      continue;
    }
    if (k == "--help" || k == "-h") {
      printf("%s", HELP_SHORT);
      return 0;
    } else if (k == "--help-advanced") {
      printf("%s", HELP);
      return 0;
    } else if (k == "--profile") a.profile = v();
    else if (k == "--model-opt") {
      const std::string kv = v();
      const size_t e = kv.find('=');
      a.model_opts.push_back({kv.substr(0, e), e == std::string::npos ? "1" : kv.substr(e + 1)});
    }
    else if (k == "--fast-head") a.fast_head = std::stoi(v());
    else if (k == "--print-defaults") a.print_defaults = true;
    else if (k == "--model") a.model = v();
    else if (k == "--family") a.family = v();
    else if (k == "--reserve-gb") a.mr.reserve_gb = std::stod(v());
    else if (k == "--cache-min-gb") a.mr.min_gb = std::stod(v());
    else if (k == "--mem-watch") a.mem_watch = std::stoi(v());
    else if (k == "--mem-low-pct") a.mem_low = std::stoi(v());
    else if (k == "--mem-high-pct") a.mem_high = std::stoi(v());
    else if (k == "--mem-grow-after-s") a.mem_grow_s = std::stod(v());
    else if (k == "--mem-retry-s") a.mem_retry_s = std::stod(v());
    else if (k == "--headroom-gb") a.mr.headroom_gb = std::stod(v());
    else if (k == "--name-gate") a.name_gate = std::stoi(v());
    else if (k == "--ctx") a.ctx = std::stoi(v());
    else if (k == "--kv-plan") a.kv_plan = std::stoi(v());
    else if (k == "--threads") a.threads = std::stoi(v());
    else if (k == "--mem") a.mem = v();
    else if (k == "--res-mem") a.res_mem = v();
    else if (k == "--stream") a.stream = std::stoi(v());
    else if (k == "--span") a.span = std::stoi(v());
    else if (k == "--ckpt-gb") a.s.ckpt_gb = std::stod(v());
    else if (k == "--ckpt-min") a.s.ckpt_min = std::stoi(v());
    else if (k == "--park-gb") a.s.park_gb = std::stod(v());
    else if (k == "--ckpt-every") a.s.ckpt_every = std::stoi(v());
    else if (k == "--disk-every") a.s.disk_every = std::stoi(v());
    else if (k == "--disk") a.s.disk_dir = v();
    else if (k == "--disk-gb") a.s.disk_gb = std::stod(v());
    else if (k == "--no-preload") a.s.preload_experts = false;
    else if (k == "--preload") a.s.preload_experts = true;
    else if (k == "--check") a.check = v();
    else if (k == "--ref-chunk") a.ref_chunk = std::stoi(v());
    else if (k == "--gen") a.check_gen = std::stoi(v());
    else if (k == "--prefill-bench") a.bench = v();
    else if (k == "--rep") a.bench_rep = std::stoi(v());
    else if (k == "--record-routing") a.record = v();
    else if (k == "--gpu-min") a.gpu_min = std::stoi(v());
    else if (k == "--gpu-kernel") a.gpu_kernel = v();
    else if (k == "--gpu-min-wave") a.gpu_min_wave = std::stoi(v());
    else if (k == "--ref-no-gpu") a.ref_no_gpu = true;
    else if (k == "--keep-scratch") a.keep_scratch = true;
    else if (k == "--verify-names") a.verify_names = std::stoi(v());
    else if (k == "--draft-thr") a.draft_thr = std::stod(v());
    else if (k == "--head-backoff") {
      const std::string b = v();
      const size_t c = b.find(',');
      a.head_backoff0 = std::stoi(b.substr(0, c));
      a.head_backoff_max = c == std::string::npos ? a.head_backoff0 : std::stoi(b.substr(c + 1));
    }
    else if (k == "--copy-free") a.copy_free = std::stoi(v());
    else if (k == "--draft-cost") a.draft_cost = v();
    else if (k == "--draft-gate") a.draft_gate = std::stoi(v());
    else if (k == "--draft-margin") a.draft_margin = std::stod(v());
    else if (k == "--dflash") a.dflash_path = v();
    else if (k == "--probe-every") a.probe_every = std::stoi(v());
    else if (k == "--ahead-span") a.ahead_span = std::stoi(v());
    else if (k == "--ahead-park") a.ahead_park = std::stoi(v()) != 0;
    else if (k == "--ahead-min") a.ahead_min = std::stoi(v());
    else if (k == "--check-ahead") {
      a.check_ahead_a = v();
      a.check_ahead_b = v();
    } else if (k == "--check-ahead-len") a.check_ahead_len = std::stoi(v());
    else if (k == "--check-ckpt") a.check_ckpt = v();
    else if (k == "--hotset") a.hotset = v();
    else {
      fprintf(stderr, "unknown flag %s\n", k.c_str());
      return 2;
    }
  }
  if (a.model.empty()) {
    fprintf(stderr, "usage: dmserve --model DIR [options]  (dmserve --help)\n");
    return 2;
  }
  std::string err;
  // the settings: explicit options > the profile > the manifest's defaults > dmserve's own values (resolve_run, the
  // resolver dmeng and the C API use too)
  auto has = [&](const char* f) { return a.given.count(f) > 0; };
  Given g = a.g;
  if (has("--ctx")) g.ctx = a.ctx;
  RunOpts ro;  // dmserve's own values where nothing else sets one: RunOpts', the prompt always batched with the model's
  // declared sub-chunk (0; the manifest's "prefill", as dmeng under a profile and the C API), its 33792 positions
  ro.prefill_chunk = 0;
  ro.ctx = a.ctx;
  if (!resolve_run(a.model, a.profile, g, "", -1, ro, err)) {
    fprintf(stderr, "profile: %s\n", err.c_str());
    return 1;
  }
  a.ctx = ro.ctx;  // explicit, else the profile's declared ctx, else dmserve's own
  const Preset& P = ro.preset;
  const bool profiled = ro.profiled;
  if (a.print_defaults) {
    printf("%s\n", profiled ? P.json().c_str() : "null");
    return 0;
  }
  for (auto& n : ro.notes) fprintf(stderr, "dmserve: %s\n", n.c_str());
  a.mode = ro.mode;
  a.resident = ro.resident;
  a.routers = ro.routers;
  a.xtok = ro.xtok;
  a.m = ro.m, a.rt_tau = ro.tau, a.rt_cand = ro.cand, a.xtok_tau = ro.xtok_tau, a.rd_prio = ro.rd_prio;
  a.evict = ro.evict, a.layer_caps = ro.layer_caps;
  a.cache_auto = ro.cache != "fixed", a.cache_gb = ro.cache_gb;  // (a macOS tool: slab, the iPhone rule, is the automatic one here)
  {
    const double hr = a.mr.headroom_gb;  // (an explicit --headroom-gb wins over the rule's)
    std::string e2;
    if (!set_start_rule(a.mr, ro.cache_start, e2)) {
      fprintf(stderr, "cache: %s\n", e2.c_str());
      return 1;
    }
    if (has("--headroom-gb")) a.mr.headroom_gb = hr;
    if (a.mem_low < 0) a.mem_low = watch_low_pct(a.mr);
  }
  a.gpu_frac = ro.gpu_frac, a.gpu_experts = ro.gpu_experts;
  a.run_ahead = ro.run_ahead, a.run_ahead_depth = ro.run_ahead_depth, a.ra_budget = ro.ra_budget, a.ra_max = ro.ra_max_tok, a.ra_sat = ro.ra_sat_skip;
  a.readers = ro.readers, a.draft = ro.draft, a.early = ro.early, a.chunk = ro.prefill_chunk;
  a.draft_max = ro.draft_max;  // (--draft-max is a run setting: explicit, else the profile's drafts.max, else 7)
  if (ro.bg_ranks > 0) {  // background reads are a dmeng option only: say so, never resolve to something not done
    fprintf(stderr, "dmserve: the profile's background reads (ranks %d) are not implemented in the server: off\n", ro.bg_ranks);
    ro.bg_ranks = 0;
  }
  if (ro.drive_gbs > 0) {  // the drive cap is a bench option of dmeng and the C API only
    fprintf(stderr, "dmserve: --drive-gbs is a dmeng / C API bench option, not applied in the server: off\n");
    ro.drive_gbs = 0;
  }
  if (profiled) {  // the server's own files, in the engine's cache folder
    if (!has("--disk")) a.s.disk_dir = P.cache_dir + "/prefix";
    if (!has("--hotset")) a.hotset = P.cache_dir + "/hotset.bin";
    if (!has("--draft-cost")) a.draft_cost = P.cache_dir + "/draft_cost.txt";
  }
  if (a.draft_cost == "none") a.draft_cost.clear();
  if (a.hotset == "none") a.hotset.clear();
  if (a.s.disk_dir == "none") a.s.disk_dir.clear();
  auto tl = sclk::now();
  LoadOpts lo;
  std::string family;
  std::unique_ptr<Model> M;
  // the profile as in dmeng and the C API: its own record files and its prompt-path values
  if (resolve_model(a.model, a.resident, mem_of(a.res_mem), lo, family, err, "", "", profiled ? P.profile : "")) M = make_model(a.family.empty() ? family : a.family, err);
  if (M && (a.chunk <= 0 || a.span <= 0)) {  // the model's declared sub-chunk and span (resolve_model's lo.prefill)
    for (auto& kv : lo.prefill) {
      if (kv.first == "chunk" && a.chunk <= 0) a.chunk = std::stoi(kv.second);
      if (kv.first == "span" && a.span <= 0) a.span = std::stoi(kv.second);
    }
    if (a.chunk <= 0) a.chunk = PrefillOpts().chunk;
    if (a.span <= 0) a.span = PrefillOpts().span;
  }
  if (!M || !M->load(lo, err)) {
    fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  if (profiled && !has("--disk-every")) {  // from the size of a checkpoint (SessionOptions::disk_every_for)
    std::string e2;
    auto tmp = M->new_state(a.ctx, e2);
    if (tmp) a.s.disk_every = SessionOptions::disk_every_for(M->fixed_bytes(*tmp));
  }
  std::string auto_why = "null";
  double cache_start = 0;
  if (a.cache_auto) {  // the largest locked cache that leaves the reserve (measured now, the resident weights loaded)
    const ModelInfo& mi0 = M->info();
    size_t fb = 0;  // a checkpoint's size (a fresh state's fixed part; its memory is only reserved, never touched)
    {
      std::string e2;
      auto tmp = M->new_state(a.ctx, e2);
      if (tmp) fb = M->fixed_bytes(*tmp);
    }
    const double ckpt_mem = std::max(a.s.ckpt_gb, a.s.ckpt_min * (double)fb / 1e9);  // the checkpoints' memory
    // the per-position state for a start context only (its pages become resident as positions fill; the watcher lowers
    // the ceiling as the context grows past the plan)
    a.mr.kv_positions = std::min(a.ctx, a.kv_plan);
    {
      struct stat rs;
      if (!a.routers.empty() && stat(a.routers.c_str(), &rs) == 0) a.mr.later_gb = rs.st_size / 1e9;  // loaded after this
    }
    a.cache_gb = auto_cache_gb(a.mr, M->pos_bytes(), ckpt_mem, store_bytes_gb(a.model, mi0.layer_file, mi0.layers), cache_start, auto_why);
  }
  CoreOpts co;
  co.threads = a.threads;
  co.readers = a.readers;
  co.cache_gb = a.cache_gb;
  co.mem = mem_of(a.mem);
  co.evict = a.evict;
  if (!a.layer_caps.empty()) co.layer_caps = a.layer_caps;
  co.cache_start_gb = cache_start;  // auto: slots for the ceiling reserved, the start size locked
  co.spare_mem = ro.spare_mem && co.mem != Mem::FILE;  // spare memory, resolved as in dmeng and the C API
  co.spare_gb = ro.spare_gb;
  co.spare_uses = ro.spare_uses;
  co.spare_margin = ro.spare_margin;
  co.spare_copy_mb = ro.spare_copy_mb;
  ro.spare_mem = co.spare_mem;
  Core C;
  if (!C.init(M->info(), co, a.model, err) || !M->bind(C, err)) {
    fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  for (auto& kv : a.model_opts)
    if (!M->set_option(kv.first, kv.second, err)) {
      fprintf(stderr, "--model-opt %s: %s\n", kv.first.c_str(), err.c_str());
      return 1;
    }
  Routers rts;  // decode: trained lag-k routers naming m experts early (lossless); none = cache only
  if (!a.routers.empty() && !rts.attach(a.routers, C, a.m, a.rt_tau, a.rt_cand, err)) {
    fprintf(stderr, "routers: %s\n", err.c_str());
    return 1;
  }
  Xtok xt;  // cross-token routers (names the next token's first layers), wrapping the hook above
  if (!a.xtok.empty() && !xt.wrap(a.xtok, C, a.xtok_tau, err)) {
    fprintf(stderr, "xtok: %s\n", err.c_str());
    return 1;
  }
  if (!C.ns.mode(a.mode)) {
    fprintf(stderr, "--mode exact|fast|lossless|approx:drop[:w=W]: %s\n", Approx::presets_help());
    return 2;
  }
  if (C.ns.on && C.ns.cancel) C.cancel_stale = true;
  C.cache.name_gate = a.name_gate != 0;
  C.ra_budget = a.ra_budget;
  C.ra_max_tok = a.ra_max;
  C.ra_sat_skip = a.ra_sat != 0;
  C.cache.rd.prio = priority_reads_on(a.rd_prio, false, C.ns.on && C.ns.prio);  // (no read planner in the server)
  std::unique_ptr<State> S = M->new_state(a.ctx, err);
  if (!S) {
    fprintf(stderr, "state: %s\n", err.c_str());
    return 1;
  }
  set_prefill(*M, a.chunk, a.span, a.stream, false);
  {
    std::string e;
    if (!a.keep_scratch) M->set_option("prefill_release", "1", e);  // families without a batched prefill have no scratch
    if (!a.gpu_kernel.empty() && !M->set_option("prefill_gpu_kernel", a.gpu_kernel == "integer" ? "0" : "1", e)) {
      fprintf(stderr, "--gpu-kernel: %s\n", e.c_str());
      return 1;
    }
    if (a.gpu_min_wave > 0 && !M->set_option("prefill_gpu_min_wave", std::to_string(a.gpu_min_wave), e)) {
      fprintf(stderr, "--gpu-min-wave: %s\n", e.c_str());
      return 1;
    }
    if (a.gpu_min > 0 && !M->set_option("prefill_gpu_min", std::to_string(a.gpu_min), e)) {
      fprintf(stderr, "--gpu-min: %s\n", e.c_str());
      return 1;
    }
    if (a.gpu_frac > 0 && !M->set_option("prefill_gpu_frac", std::to_string(a.gpu_frac), e)) {
      fprintf(stderr, "--gpu-frac: %s\n", e.c_str());
      return 1;
    }
    if (a.gpu_experts > 0 && !M->set_option("prefill_gpu_experts", std::to_string(a.gpu_experts), e)) {
      fprintf(stderr, "--gpu-experts: %s\n", e.c_str());
      return 1;
    }
    if (a.run_ahead > 0 && (!M->set_option("run_ahead", std::to_string(a.run_ahead), e) ||
                            (a.run_ahead_depth > 1 && !M->set_option("run_ahead_depth", std::to_string(a.run_ahead_depth), e)))) {
      fprintf(stderr, "--run-ahead: %s\n", e.c_str());
      return 1;
    }
  }
  ModelLM lm(*M, C, *S, a.ctx);
  double load_ms = ms_since2(tl);
  if (a.given.count("--fast-head") && a.fast_head > 0 && (!a.check.empty() || !a.bench.empty())) {  // the checks on the split head
    std::string e;
    if (!lm.enable_screened_head(e)) {
      fprintf(stderr, "--fast-head: %s\n", e.c_str());
      return 1;
    }
  }
  if (!a.check.empty()) return run_check(lm, a);
  if (!a.bench.empty()) return run_bench(lm, a);
  if (!a.check_ckpt.empty()) return check_ckpt(lm, a.s, read_ids_file(a.check_ckpt), a.chunk, a.span, a.stream, a.check_gen);
  if (!a.check_ahead_a.empty()) {
    std::vector<int> A = read_ids_file(a.check_ahead_a), B = read_ids_file(a.check_ahead_b);
    const int al = a.check_ahead_len > 0 ? a.check_ahead_len : (int)B.size() - 16;
    return check_ahead(lm, a.s, A, B, al, a.chunk, a.span, a.ahead_span > 0 ? a.ahead_span : a.span, a.stream, a.check_gen);
  }

  // the screened head (every family): built once here; each request then asks for the k it needs (a family without it: none)
  bool screened = false;
  if (a.fast_head > 0) {
    std::string e;
    screened = lm.enable_screened_head(e);
    if (!screened && a.given.count("--fast-head")) fprintf(stderr, "dmserve: --fast-head: %s (full head)\n", e.c_str());
  }
  // a model's own draft head (head: alone, both: beside the lookup drafts), as dmeng --draft head|both; a family without
  // one refuses it (its set_option does not know draft_head)
  HeadSource hs;
  if (a.draft == "head" || a.draft == "both") {
    std::string e;
    if (!M->set_option("draft_ctx", std::to_string(a.ctx), e) || !M->set_option("draft_head", "1", e)) {
      fprintf(stderr, "draft head: %s\n", e.c_str());
      return 1;
    }
    lm.refresh_info();
    hs.M = M.get();
    hs.cost_rule = draft_head_rule(a.model) == "cost";
    hs.thr = (float)(a.draft_thr >= 0 ? a.draft_thr : hs.cost_rule ? 0.0 : 0.9);
    hs.backoff0 = a.head_backoff0;
    hs.backoff_max = a.head_backoff_max;
  }
  DFlashSource df;
  const char* df_env = getenv("DMENG_DFLASH_PATH");
  const std::string df_file = !a.dflash_path.empty() ? a.dflash_path : (df_env && *df_env ? std::string(df_env) : "");
  if (!df_file.empty()) {
    std::string e2;
    if (!df.load(df_file, M->info().hidden, C.pool.get(), e2)) {
      fprintf(stderr, "dflash: %s\n", e2.c_str());
      return 1;
    }
    M->set_dflash_taps(df.tap_ids);
    df.hidden = [&]() { return M->dflash_tap(-1); };
    df.embed = [&](int32_t t, float* o) { return M->embed_row(t, o); };
    df.head = [&](const float* z, float* c) { return M->head_argmax(z, c); };
    df.head_n = [&](const float* hns, int n, int32_t* oi, float* oc) { return M->head_argmax_n(hns, n, oi, oc); };
    df.prefetch = [&](int l, const int32_t* pk, int k) { for (int i = 0; i < k; i++) C.cache.name(l, pk[i], false, C.ra_reserve); };
    if (a.draft == "none") a.draft = "lookup";
    if (a.draft_max < df.block_len - 1) a.draft_max = std::min(7, df.block_len - 1);
  }
  PrefixCache pc(lm, a.s);
  // draft and verify (greedy requests): the shared drafter over the session (prompt + everything generated), plus the
  // request's tool-call fragments; with --early it keeps every position's released picks for early names
  if (a.draft != "none" && a.draft != "lookup" && a.draft != "fixed" && a.draft != "head" && a.draft != "both" && a.draft != "comp") {
    fprintf(stderr, "--draft none|lookup|fixed|head|both|comp\n");
    return 2;
  }
  Drafter dr;
  dr.o.mode = a.draft == "head" || a.draft == "both" || a.draft == "comp" ? "lookup" : a.draft;
  dr.o.lookup = a.draft != "head" && a.draft != "comp";
  if (hs.M) dr.extra.push_back(&hs);
  CompDraft comp;
  if (a.draft == "comp") {
    if (C.ns.on) {
      fprintf(stderr, "--draft comp is lossless: --mode exact\n");
      return 2;
    }
    comp.core = &C;
    comp.log = &dr.pick_log;
    comp.est = [&dr](int n) { return dr.est(n); };
    C.pick_log = &dr.pick_log;
    dr.extra.push_back(&comp);
  }
  if (df.n_layers > 0) {
    df.est = [&](int n) { return dr.est_whole(n); };
    dr.extra.push_back(&df);
  }
  dr.o.max = a.draft_max;
  dr.o.early = a.early;
  dr.o.probe_every = a.probe_every;
    dr.o.gate = a.draft_gate != 0;
    dr.o.margin = a.draft_margin;
  dr.o.copy_free = a.copy_free != 0;
  if (a.draft != "none" && !M->info().has_verify) {  // never silently plain decoding
    fprintf(stderr, "draft: drafting is not supported for this family (%s): the model has no multi-position verify pass\n", M->info().family.c_str());
    return 1;
  }
  dr.init(M->info().family, a.early > 0 && a.draft != "none" ? &C : nullptr, draft_cost_prior(a.model));
  dr.reads = &C;
  if (hs.cost_rule) hs.est = [&dr](int n) { return dr.est_whole(n); };
  if (dr.on() && !a.draft_cost.empty()) {  // the pass costs an earlier session measured, in place of the family's prior
    struct stat sb;
    std::string e;
    if (stat(a.draft_cost.c_str(), &sb) == 0 && !dr.load_cost(a.draft_cost, e)) fprintf(stderr, "dmserve: %s (the family's prior)\n", e.c_str());
  }
  C.chunk_names = a.verify_names != 0;
  PrefixTarget tgt(pc, lm);
  if (df.n_layers > 0) { tgt.dfp = &df; tgt.mp = M.get(); }
  AheadRunner ahead(lm, pc, a.ahead_span > 0 ? a.ahead_span : a.span, a.span, a.ahead_park, a.ahead_min);
  std::unique_ptr<HotSet> hot;
  if (!a.hotset.empty()) hot.reset(new HotSet(lm, a.hotset));
  const bool hot_loaded = hot && hot->load();
  {
    std::ostringstream s;
    s << "READY {\"model\":\"" << lm.info().name << "\",\"capabilities\":" << M->info().caps_json() << ",\"vocab\":" << lm.info().vocab << ",\"ctx\":" << lm.info().max_ctx << ",\"load_ms\":" << load_ms
      << ",\"cache_gb\":" << a.cache_gb << ",\"chunk\":" << a.chunk << ",\"stream\":" << a.stream
      << ",\"fixed_mb\":" << lm.info().fixed_bytes / 1e6 << ",\"pos_kb\":" << lm.info().pos_bytes / 1e3 << ",\"hotset\":" << (hot_loaded ? hot->size() : 0)
      << ",\"cache_auto\":" << auto_why << ",\"cache_lock\":" << C.cache.lock_json() << ",\"mode\":\"" << a.mode << "\",\"preset\":" << (profiled ? P.json() : std::string("null"))
      << ",\"resolved\":" << [&] {
           RunOpts r = ro;  // as applied
           r.routers = a.routers;
           r.draft = a.draft;
           r.drafts = a.draft != "none" ? 1 : 0;
           r.cache = a.cache_auto ? r.cache : "fixed";
           r.rd_prio = C.cache.rd.prio ? 1 : 0;  // in force
           Resolved x = r.resolved(a.cache_gb);
           x.set_resident(lo.resident_id, lo.resident);  // the in-memory weights opened
           return x.json();
         }()
      << ",\"prefill_declared\":" << prefill_json(lo.prefill) << ",\"screened_head\":" << (screened ? "true" : "false") << ",\"mem\":" << lm.mem_json() << ",\"routers_file_mb\":" << [&] {
           struct stat rs;
           return !a.routers.empty() && stat(a.routers.c_str(), &rs) == 0 ? rs.st_size / 1e6 : 0.0;
         }() << "}";
    out(s.str());
  }
  // stdin reader: requests into a queue, cancels applied at once
  std::mutex mu;
  std::condition_variable cv;
  std::deque<Req> q;
  std::atomic<long> cur{-1}, cancelled{-1};
  std::atomic<bool> quit{false}, want_stats{false};
  std::unique_ptr<MemWatch> mw;  // the cache follows macOS memory pressure (shrinks, grows back to the start size)
  if (a.mem_watch > 0 || (a.mem_watch < 0 && a.cache_auto)) {
    mw.reset(new MemWatch(C.cache, cache_start > 0 ? cache_start : a.cache_gb, a.cache_gb, std::min(a.mr.min_gb, a.cache_gb)));
    mw->low_pct = a.mem_low;
    mw->high_pct = a.mem_high;
    mw->grow_after_s = a.mem_grow_s;
    mw->retry_s = a.mem_retry_s;
    mw->wake = [&] { cv.notify_all(); };
    mw->kv_plan(M->pos_bytes(), a.cache_auto ? std::min(a.ctx, a.kv_plan) : a.ctx);
    mw->note = [&](const std::string& j) { out("M 0 " + j.substr(0, j.size() - 1) + ",\"mem\":" + lm.mem_json() + ",\"cache_lock\":" + C.cache.lock_json() + "}"); };
    mw->start();
    out("M 0 {\"watcher\":\"on\",\"floor_gb\":" + std::to_string(mw->floor_gb()) + ",\"start_gb\":" + std::to_string(mw->target() / 1e9) +
        ",\"ceiling_gb\":" + std::to_string(a.cache_gb) + "}");
  }
  std::thread reader([&] {
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      if (line[0] == 'C') {
        long rid = atol(line.c_str() + 2);
        cancelled.store(rid);
        if (cur.load() == rid) lm.cancel();
        continue;
      }
      if (line[0] == 'S') {
        want_stats.store(true);
        cv.notify_all();
        continue;
      }
      if (line[0] == 'Q') break;
      if (line[0] == 'P') {  // P <low_pct> <high_pct>: the watcher's thresholds (tests of the shrink / grow path)
        int lo = 0, hi = 0;
        if (mw && sscanf(line.c_str() + 2, "%d %d", &lo, &hi) == 2) {
          mw->low_pct = lo;
          mw->high_pct = hi;
        }
        continue;
      }
      if (line[0] == 'A') {
        long id = 0;
        int nid = 0, nmk = 0;
        sscanf(line.c_str() + 2, "%ld %d %d", &id, &nid, &nmk);
        std::string l1, l2;
        std::getline(std::cin, l1);
        std::getline(std::cin, l2);
        ahead.submit(id, parse_ints(l1), parse_ints(l2));
        cv.notify_all();
        continue;
      }
      if (line[0] == 'R') {
        ahead.on_request();
        if (hot) hot->stop();  // the refill stops between two batches
        Req r;
        int nid = 0, nmk = 0, nst = 0, nsk = 0;
        r.t_arrive = sclk::now();
        unsigned long long seed = 0;
        sscanf(line.c_str() + 2, "%ld %d %lf %lf %d %llu %d %d %d %d", &r.rid, &r.max_new, &r.temp, &r.top_p, &r.top_k, &seed, &nid, &nmk, &nst, &nsk);
        r.seed = seed;
        std::string l1, l2, l3, l4;
        std::getline(std::cin, l1);
        std::getline(std::cin, l2);
        std::getline(std::cin, l3);
        std::getline(std::cin, l4);
        r.tools_json = l4;
        r.ids = parse_ints(l1);
        r.marks = parse_ints(l2);
        r.stop = parse_ints(l3);
        for (int i = 0; i < nsk; i++) {
          std::string ls;
          std::getline(std::cin, ls);
          std::vector<int> f = parse_ints(ls);
          if (!f.empty()) r.skel.emplace_back(f.begin(), f.end());
        }
        std::lock_guard<std::mutex> lk(mu);
        q.push_back(std::move(r));
        cv.notify_all();
      }
    }
    quit.store(true);
    ahead.on_request();  // stop an idle-time prefill: the front end is gone
    cv.notify_all();
  });
  std::vector<float> lg(lm.info().vocab);
  // a budget change the idle worker could not finish (a slot past the new cap still pinned or in flight) is tried again
  // every 0.5 s, never in the way of a request: what can be applied is applied, the rest waits (a running step also
  // applies it at its boundaries), and the size in force is what the watcher's lines report
  sclk::time_point budget_next = sclk::now();
  auto budget_due = [&] { return C.cache.budget_req.load() >= 0 && sclk::now() >= budget_next; };
  while (true) {
    Req r;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait_for(lk, std::chrono::milliseconds(200), [&] {
        return quit.load() || !q.empty() || want_stats.load() || ahead.pending() || (hot && hot->pending()) || budget_due();
      });
      if (budget_due() && q.empty()) {  // idle: apply a budget change now
        C.cache.apply_budget();
        if (C.cache.budget_req.load() >= 0) budget_next = sclk::now() + std::chrono::milliseconds(500);
      }
      if (q.empty() && !quit.load() && !want_stats.load() && !ahead.pending() && !(hot && hot->pending())) continue;
      if (want_stats.exchange(false)) out("STATS {\"session\":" + pc.stats_json() + ",\"model\":" + lm.stats_json() + "}");
      if (q.empty()) {
        if (quit.load()) break;
        if (hot && hot->pending()) {  // idle at start: refill the saved hot set, one batch at a time
          lk.unlock();
          std::string l = hot->step(false);
          if (!l.empty()) out(l);
          continue;
        }
        if (ahead.pending()) {  // idle: prefill the predicted next prompt (a request arriving cancels it)
          lk.unlock();
          std::string l = ahead.run();
          if (!l.empty()) out(l);
        }
        continue;
      }
      r = std::move(q.front());
      q.pop_front();
    }
    cur.store(r.rid);
    auto t0 = sclk::now();
    if (hot) {  // the refill's end (done, or stopped by this request)
      std::string l = hot->step(true);
      if (!l.empty()) out(l);
    }
    if (cancelled.load() == r.rid) {
      out("E " + std::to_string(r.rid) + " cancel {}");
      continue;
    }
    // the head this request needs: the argmax (greedy), the exact top k (top-k sampling, k <= 64), or every logit (anything
    // else); verify passes screen each position the same way
    lm.set_head_k(!screened ? 0 : r.temp <= 0 ? 1 : r.top_k >= 1 && r.top_k <= 64 ? r.top_k : 0);
    if (mw) mw->set_positions((int)r.ids.size() + std::max(0, r.max_new));  // the state this request will hold
    SyncResult sr = pc.sync(r.ids, r.marks, lg.data());
    double ttp = ms_since2(t0);
    if (dr.core && sr.source != "live" && sr.source != "checkpoint") {  // picks of restored positions never ran here
      const size_t row = (size_t)C.steps * C.K, nr = std::min(dr.pick_log.size(), (size_t)sr.reused * row);
      std::fill(dr.pick_log.begin(), dr.pick_log.begin() + nr, (int16_t)-1);
    }
    {
      std::ostringstream s;
      s << "B " << r.rid << " {\"prompt\":" << r.ids.size() << ",\"reused\":" << sr.reused << ",\"computed\":" << sr.computed << ",\"source\":\"" << sr.source
        << "\",\"lcp_live\":" << sr.lcp_live << ",\"live_len\":" << sr.live_len << ",\"lcp_disk\":" << sr.lcp_disk << ",\"ms_restore\":" << sr.ms_restore << ",\"ms_preload\":" << sr.ms_preload << ",\"preloaded\":" << sr.preloaded << ",\"ms_prefill\":" << sr.ms_prefill
        << ",\"ms_ready\":" << ttp << ",\"ms_wait_worker\":" << std::chrono::duration<double, std::milli>(t0 - r.t_arrive).count() << ",\"prefill\":" << (sr.pf.json.empty() ? "{}" : sr.pf.json) << "}";
      out(s.str());
    }
    if (wc::on()) {  // measurement (DMENG_WORKCOUNT): the prompt's work counters, then zeroed for the decode
      fprintf(stderr, "WORK %ld %s\n", r.rid, wc::json().c_str());
      wc::reset();
    }
    if (sr.cancelled) {
      out("E " + std::to_string(r.rid) + " cancel {}");
      cur.store(-1);
      continue;
    }
    std::mt19937_64 rng(r.seed);
    lm.reset_stats();
    double samp_ms = 0, out_ms = 0;
    std::string first50 = "{}";
    int ntok = 0;
    std::string reason = "length";
    auto td = sclk::now();
    double first_ms = 0;
    const bool drafting = dr.on();
    // sampled requests draft too: every produced token takes the draw of its index (the plain loop's one per token)
    Draws draws(r.seed);
    if (drafting && r.temp > 0)
      dr.pick = [&](const float* lgp, int i) { return sample_at(lgp, lm.info().vocab, r.temp, r.top_k, r.top_p, draws, (size_t)ntok + i); };
    else
      dr.pick = nullptr;
    std::vector<int32_t> hist;
    std::vector<int> got, gen;
    // MB read per decode step (the decode's own reads, in order: a cold cache after the prompt shows as its first steps)
    std::vector<float> mb_tok;
    auto rd_bytes = [&] { return C.cache.st.bytes_urgent + C.cache.st.bytes_pf; };
    uint64_t rb0 = rd_bytes();
    size_t gi = 0;  // got[gi..] are produced and not yet emitted (all but the last already in the state)
    if (drafting) {
      hist.assign(pc.live().begin(), pc.live().end());
      dr.skeleton.set(r.skel);
      dr.reset_stats();
    }
    while (ntok < r.max_new) {
      auto ts0 = sclk::now();
      int t;
      if (gi < got.size()) t = got[gi++];
      else t = sample(lg, r.temp, r.top_k, r.top_p, rng);
      samp_ms += ms_since2(ts0);
      ntok++;
      if (drafting) gen.push_back(t);
      auto to0 = sclk::now();
      out("T " + std::to_string(r.rid) + " " + std::to_string(t));
      out_ms += ms_since2(to0);
      if (ntok == 1) first_ms = ms_since2(t0);
      if (ntok == 51) first50 = lm.stats_json();  // the first 50 decode steps after this request's prefill
      if (std::find(r.stop.begin(), r.stop.end(), t) != r.stop.end()) {
        reason = "stop";
        break;
      }
      if (cancelled.load() == r.rid) {
        reason = "cancel";
        break;
      }
      if (ntok >= r.max_new) break;
      if (gi < got.size()) continue;  // the next produced token is already computed
      if ((int)pc.live().size() + 1 >= lm.info().max_ctx) {
        reason = "length";
        break;
      }
      if (!drafting) {
        pc.step(t, lg.data());
        const uint64_t rb = rd_bytes();
        mb_tok.push_back((float)((rb - rb0) / 1e6));
        rb0 = rb;
        continue;
      }
      // decode step through the drafter: t fed, plus whatever drafts the controller runs; produces 1 + accepted tokens
      if (df.n_layers > 0 && gen.size() == 1) {
        df.reset_ctx();
        const int npf = M->dflash_prefill_count();
        if (npf > 0) {
          for (int i = 0; i < npf; i++)
            if (const float* hf = M->dflash_prefill_tap(i); hf) df.push_ctx(hf);
        } else {
          df.push_ctx(M->dflash_tap(-1));
        }
      }
      hist.push_back(t);
      got.clear();
      gi = 0;
      const int budget = std::min(r.max_new - ntok, lm.info().max_ctx - (int)pc.live().size() - 2);
      dr.step(tgt, hist, lm.info().vocab, std::max(1, budget), r.stop, got);
      hist.insert(hist.end(), got.begin(), got.end() - 1);
    }
    if (drafting) {
      dr.lookup.add_archive(gen);  // a later prompt may drop it (the template drops earlier reasoning)
      dr.end();
      if (!a.draft_cost.empty()) dr.save_cost(a.draft_cost);  // what the session measured so far: the next start's prior
    }
    double dec_ms = ms_since2(td);
    // the disk copy of this prompt's first long marked prefix (the agent's system prompt), off the answer's critical path
    for (int mk : r.marks)
      if (mk >= a.s.disk_min) {
        pc.persist(mk);
        break;
      }
    std::ostringstream s;
    s << "E " << r.rid << " " << reason << " {\"tokens\":" << ntok << ",\"ms_first_token\":" << first_ms << ",\"ms_decode\":" << dec_ms
      << ",\"decode_tok_s\":" << (ntok > 1 ? (ntok - 1) / (dec_ms / 1e3) : 0) << ",\"sample_ms_per_token\":" << samp_ms / std::max(1, ntok) << ",\"emit_ms_per_token\":" << out_ms / std::max(1, ntok)
      << ",\"decode\":" << lm.stats_json() << ",\"draft\":" << [&] {
           if (!drafting) return std::string("{}");
           std::string dj = dr.stats_json();
           if (hs.M) dj.insert(dj.size() - 1, ",\"head\":" + hs.stats_json());  // the draft head's own counters (the session's)
           return dj;
         }() << ",\"decode_first50\":" << first50 << ",\"mb_by_step\":[" << [&] {
           std::ostringstream q;
           for (size_t i = 0; i < mb_tok.size(); i++) q << (i ? "," : "") << (int)(mb_tok[i] + 0.5f);
           return q.str();
         }() << "],\"mem\":" << lm.mem_json() << ",\"live\":" << pc.live().size() << ",\"session\":" << pc.stats_json() << "}";
    out(s.str());
    cur.store(-1);
  }
  if (mw) mw->stop();
  if (hot) {
    const bool ok = hot->save();
    out(std::string("H 0 {\"saved\":") + (ok ? "true" : "false") + "}");
  }
  reader.detach();
  return 0;
}
