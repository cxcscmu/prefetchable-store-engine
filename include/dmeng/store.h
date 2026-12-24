// The expert store: record formats, slot pools under one byte budget, the eviction policy, and the reader threads.
//
// Records of physical layer L live in store/layer_LL.bin, expert e at byte e * record_bytes. Slots are keyed by physical
// layer, so the passes of a looped layer share them. There is one slot pool per record format (one for the Qwen
// families, two for Inkling: NVFP4 and MXFP8), sized by a byte share of the budget.
//
// Policy: decayed use count (half-life in tokens) with a recency tie-break; free slots first. Pins come from the step
// running now, from early names, and from the loop hold. Reads go through pread + F_NOCACHE on dedicated threads, an
// urgent queue (a pick the released router made that is not in memory) ahead of a speculative one (names).
//
// Mem::FILE (a phone tier, results/ios/p0/P0.md section 2): each layer file is mapped read-only once and a held
// record is a view into the mapping (records are page aligned), not a copy in a slot. A slot is then bookkeeping only:
// which records the policy believes resident, sized by a byte count that may exceed the app's memory, because clean
// file pages are not charged to it. A miss is filled by a buffered pread of the record into the reader thread's
// scratch buffer (it lands in the OS file cache, which the mapping shares; the copy is discarded), skipped when mincore
// says the record is resident already. The OS may drop pages behind the policy's back: a held record is checked on use
// (mincore of its first and last page) and re-read when its pages are gone (a late miss, counted as a refault); any page
// the check misses is a page fault, never wrong bytes. Eviction drops the bookkeeping entry (optionally a
// MADV_DONTNEED hint on the range). A dirty tier in front of the file tier can be added as a second pool later.
//
// Spare memory: a probation tier under the slab (Cache::file_under, CoreOpts::spare_mem / spare_gb; a locked, plain or
// purgeable slab). A record lives in ONE place, the slab or the OS file cache, never both:
//  - a read (a miss, a name, a background read) that would displace a slab record (no free slab slot below the layer's
//    cap) lands in probation instead (a name only where the slab would have admitted it with the tier off: a victim
//    leaving the name's reserve exists; else it is refused as then, so the tier adds room but no reads): a slot past
//    the slab's (index >= SlotPool::n, no memory of its own) whose record
//    a reader brings into the file cache and maps (Reads, below: the reader does the I/O and the faults); the compute
//    reads the record through the read-only mapping of its layer file (rec()). The slab is not given a copy.
//  - reuse may promote it: used in prom_uses distinct tokens (default 3; the statistics' clock: a multi-position pass is
//    one token, so a prompt's positions and a looped layer's passes inside one token are one), it is a candidate; at the
//    next step boundary (tier_step, on the compute thread) it moves only if a free slab slot is there (below the layer's
//    cap) or, with the hazard keep-score, its score exceeds the score of the record the slab would evict for it
//    (hz_victim: the weakest eligible, pins, the loop hold and the caps as at an eviction) by prom_margin (0.1). Then that
//    slab slot is reserved (evicted, pinned, in flight) and the readers' tier thread copies the record into it (a
//    buffered pread: the file cache's pages; prom_copy_budget bytes per token); the record is used from the mapping until the copy lands, and moves at a
//    later boundary once its probation slot is not in use; its file pages are then dropped. Refused (score, or no slot):
//    it stays in probation, tested again at its next reuse. A resident probation record computes as fast as a slab one,
//    so promotion only guards a clearly hot record against the OS's reclaim. The slab evicts as before; a record it
//    evicts is gone (back only by a read).
//  - before a use (slot_for_use) a probation record's pages are probed (mincore of 3 pages): reclaimed by the OS, it is
//    a miss like any other, also when only names pin it (pinned by a loop hold: read again in place, urgent). Cache::task_pageins() less the
//    readers' own (Readers::reader_pageins) counts the compute's page-ins.
//  - a budget: SlotPool::np probation slots (prob_bytes split by the pools' shares); a read that finds none free drops
//    the oldest unpinned, landed probation record (its pages invalidated). The OS reclaims on its own below that.
//  - spare_pause() (a memory warning, any thread): no read lands in probation any more and the files are F_NOCACHE again;
//    the compute thread drops every probation record at its next step boundary (tier_drain; the C API also at once when
//    idle). Off for the rest of the session.
// Reads: a probation read is an advisory read of the piece (F_RDADVISE) into the file cache and a touch of every page by
// the reader (no copy to user memory); the use-time check is a 3-page mincore probe (a whole 5 MB record: ~120 us).
// Slab reads while the tier is on go through a second, F_NOCACHE descriptor per layer: a DMA into the slab as with the
// tier off. Promotion copies are budgeted per token (prom_copy_budget); the pressure rule (tier_pressure) halves the
// probation caps while the OS reclaims faster than the tier helps, and pauses the tier below an eighth.
// Exact outputs never depend on where a record is (the same bytes).
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "dmeng/weights.h"

namespace dm {

// the spare tier's probation budget when nothing declares one (GB; generous: the OS reclaims below it on its own)
constexpr double SPARE_GB_DEFAULT = 6.0;

// One record layout (FORMAT.md section 2.3): the offsets of its fields and the kernels that read them.
struct ExpertFormat {
  Fmt fmt = Fmt::AFF4;      // AFF4 | AFF8 | NVFP4 | MXFP8 | FP8B | MXFP4
  bool scale_f32 = false;   // FP8B: fp32 block scales (else bf16, as Qwen4-35B-A3B-FP8 stores them)
  size_t rec = 0;           // record bytes
  int H = 0, I = 0;         // hidden size, expert intermediate size
  bool fused = false;       // one gate_up matrix [2I, H], row 2j = gate j, row 2j + 1 = up j
  size_t gu_c = 0, gu_s = 0, gu_b = 0;  // gate (or the fused gate_up): codes, scales, biases (biases: the affine formats)
  size_t up_c = 0, up_s = 0, up_b = 0;  // up (not fused)
  size_t dn_c = 0, dn_s = 0, dn_b = 0;  // down
  long trailer = -1;        // NVFP4: f32 [gate_up amax, down amax, gate_up denominator, down denominator]
  size_t touched = 0;       // bytes a compute pass reads (statistics)
  // the expert's matrices over a record in memory
  void mats(const uint8_t* rec, Weight& gu, Weight& up, Weight& dn) const;
};

// Parse a native packed record layout. Dimensions must satisfy the kernels' 64-input blocks.
// MXFP4 records contain [interleaved gate/up codes, gate/up scales, down codes, down scales].
bool parse_expert_format(const std::string& name, int H, int I, ExpertFormat& out, std::string& err);

// Non-owning view of one expert record, using its declared offsets without repacking.
struct StoreView {
  const uint8_t* data = nullptr;
  const ExpertFormat* format = nullptr;
  void mats(Weight& gu, Weight& up, Weight& dn) const { format->mats(data, gu, up, dn); }
};

struct Readers {
  struct Job {
    int fd;
    long off;
    uint8_t* dst;       // nullptr: Mem::FILE, read into the thread's scratch buffer (the file cache keeps the pages)
    size_t n;
    int pool, slot;
    const uint8_t* view = nullptr;  // Mem::FILE: the piece's address in the file mapping
    bool prob = false;       // a probation read (dst nullptr): its pages are mapped by the reader also when found resident
    int key = -1;            // the spare tier: the record (L * NE + e), whose pending page drop the read settles first
    long step = 0;      // speculative reads: the step (token * steps + step index) they serve
    float pp = 0.f;     // ... and the probability a planner gave them
    int64_t t_sub = 0;  // submit time (ns, steady clock)
    uint8_t tp_mode = 0;  // 0: standard, 1: 2-plane full reconstruct, 2: 2-plane coarse Plane 0 only
    size_t tp_codes = 0, tp_sb = 0;
  };
  void start(int n, std::atomic<int>** pending, bool skip);  // pending[pool][slot]: parts of a record still unread
  void stop();
  void submit(const Job& j, bool urgent) { submit_cls(j, urgent ? 0 : 1); }
  // class 0 urgent, 1 speculative, 2 background: a background read starts only while no urgent or speculative read is
  // queued or in flight (names for a later token that must not delay this token's reads), at most max_bg at a time
  void submit_cls(const Job& j, int cls);
  bool promote(int pool, int slot);  // queued speculative parts of this slot go to the urgent queue; true if any
  bool cancel(int pool, int slot);   // remove a speculative read none of whose parts has started; true if removed
  // remove every speculative read serving a step <= `step` none of whose parts has started; their (pool, slot) out
  void cancel_stale(long step, std::vector<std::pair<int, int>>& out);
  bool prio = false;         // speculative reads by (step, -pp) instead of first in, first out
  bool excl = false;         // start no speculative read while an urgent read is in flight
  int max_spec = 1 << 30;    // at most this many speculative reads in flight
  int max_bg = 1;            // at most this many background reads in flight
  int bg_spec_gate = 0;      // a background read also starts while at most this many speculative reads are in flight
                             // (never while an urgent read is queued or in flight, or a speculative one is queued)
  bool bg_open();            // a background read queued now would start at once
  int bg_queued();           // background reads queued or in flight (jobs)
  bool file_skip_resident = true;  // Mem::FILE and probation reads: no pread for a piece whose pages are all resident
                                   // (mincore): counted in file_resident_skips / file_bytes_skipped, not in bytes
  bool file_prefault = true;       // Mem::FILE: after the pread, touch one byte per page of the view (the reader takes
                                   // the soft faults that map the cached pages, not the compute threads)
  int qos = -1;                    // QoS class of the reader threads (qos_class_t); -1: user-initiated
  bool io_low = false;             // the readers' disk I/O one tier below the threads' own (IOPOL_STANDARD); CoreOpts::reader_io_low
  // bench only (CoreOpts::drive_gbs, --drive-gbs): the readers' combined drive rate held to this many bytes per second, a
  // slower drive's stand-in. Every read counted in `bytes` takes a slot of n / drive_bps on one clock shared by all reader
  // threads (no credit builds up while idle) and finishes no earlier than its slot's end: a read's time, and the step's wait
  // on it, are those of the slower drive. 0 = off (the default)
  double drive_bps = 0;
  // statistics (written by the readers)
  std::atomic<uint64_t> bytes{0}, jobs{0}, busy_ns{0};
  std::atomic<uint64_t> bytes_cls[3] = {{0}, {0}, {0}};  // bytes read by class: urgent, speculative, background
  std::atomic<uint64_t> tp_bytes[2] = {{0}, {0}};  // 2-plane slab reads done: [0] Plane 0 alone, [1] both planes (Cache::tp_collect drains them)
  std::atomic<uint64_t> bytes_pool[4] = {{0}, {0}, {0}, {0}};  // bytes read by pool (record format: Inkling's MXFP8 layers apart)
  std::atomic<uint64_t> file_resident_skips{0}, file_bytes_skipped{0};  // Mem::FILE pieces found resident, not read
  std::atomic<uint64_t> q_ns[3], svc_ns[3], njobs[3], spec_inflight_at_urgent{0};  // [0] urgent, [1] speculative, [2] background
  std::atomic<uint64_t> bg_promoted{0};  // background reads a step needed before they started (moved to urgent)
  uint64_t busy_wall();      // wall time with at least one read in flight
  // wall time by state: [0] no read in flight, nothing queued; [1] none in flight, reads queued (held back by the
  // speculative limits); [2..5] 1, 2, 3, 4+ reads in flight. [6] = bursts (no read in flight -> one)
  void depth_times(uint64_t out[7]);
  // the spare tier's page drops (msync MS_INVALIDATE, ~0.2 ms per 2 MB record) on their own thread, never the compute's:
  // drop_pages queues one (state[key] 1); the thread takes it (2) and drops the pages (0). A read of that record
  // first cancels a queued drop (its pages are wanted again) or waits for one in progress, so a drop never removes the
  // pages of a read that landed. drops_start before start(): state is [records]; drops_flush waits for the queue (tests)
  void drops_start(std::atomic<uint8_t>* state);
  void drop_pages(int key, const uint8_t* p, size_t n);
  // a promotion's copy on the same thread (ahead of the drops): n bytes at off of fd into dst, then *done = 0
  void copy_record(int key, int fd, long off, uint8_t* dst, size_t n, const uint8_t* view, std::atomic<int>* done);
  void drops_flush();  // (tests) wait until the thread's drops and copies are done
  std::atomic<uint64_t> drops_done{0}, drops_cancelled{0};
  std::atomic<uint64_t> copies_done{0}, copy_ns{0}, copy_bytes{0}, copy_drive_bytes{0};
  // probation reads: the process's faults and page-ins taken while a reader brought a record in and mapped it (the
  // readers' share of the process's counts, so the rest is the compute's). Approximate while reads overlap the compute:
  // a fault elsewhere inside a reader's window counts here, and a window still open is not counted yet (a short window
  // can book the readers' page-ins to the compute); with the tier off the readers take none and the split is exact
  std::atomic<uint64_t> reader_faults{0}, reader_pageins{0};  // promotions' copies: done, their time, from the drive
  // CPU time (thread_basic_info, user + system; sys_ns the system part) of the readers' jobs and the tier thread's items,
  // by kind: [CPU_READ] slab / Mem::FILE reads, [CPU_PROB] probation reads, [CPU_COPY] promotion copies, [CPU_DROP] drops
  enum { CPU_READ = 0, CPU_PROB = 1, CPU_COPY = 2, CPU_DROP = 3 };
  std::atomic<uint64_t> cpu_ns[4] = {{0}, {0}, {0}, {0}}, sys_ns[4] = {{0}, {0}, {0}, {0}};
  bool saturated();  // every reader has a read in flight and reads wait behind them
  bool urgent_backlog();  // every reader has a read in flight and urgent reads wait behind them (the drive is behind now)
  ~Readers() { stop(); }

 private:
  void loop();
  void drop_loop();
  void settle_drop(int key);  // (a read's thread) a queued drop of this record cancelled, one in progress waited for
  std::atomic<uint8_t>* drop_state_ = nullptr;
  std::thread drop_th_;
  std::mutex drop_mu_;
  std::condition_variable drop_cv_;
  struct Drop {
    int key;
    const uint8_t* p;
    size_t n;
    int fd = -1;  // a copy (dst set): pread of fd at off into dst, then *done = 0
    long off = 0;
    uint8_t* dst = nullptr;
    std::atomic<int>* done = nullptr;
  };
  std::deque<Drop> drops_, copies_;
  bool drop_stop_ = false, drop_busy_ = false;
  bool can_spec() const;
  bool can_bg() const;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> urgent_, normal_, bg_;
  std::vector<std::thread> th_;
  std::atomic<int>** pending_ = nullptr;
  bool stop_ = false, skip_ = false;
  int inflight_[3] = {0, 0, 0};
  int64_t busy_t0_ = 0;
  uint64_t busy_wall_ns_ = 0;
  int64_t dt_last_ = 0;
  int dt_state_ = 0;
  std::mutex drive_mu_;
  int64_t drive_t_ = 0;  // drive_bps: the end of the last slot handed out (ns, steady clock)
  uint64_t dt_ns_[7] = {0};
  void tick_(int64_t t);  // (mu_ held) after a change of the in-flight count or the queues
};

struct Slot {
  int layer = -1, e = -1;
  double key = -1e300;     // log2(decayed use count) + t / half-life: larger = keep
  long last = -1;          // last use (step): the recency tie-break
  int pins = 0;
  int pf_pins = 0;         // how many of the pins are early names (a miss may take such a slot when nothing else is free)
  bool pf_unused = false;  // landed by a name and not used since
  bool bg_unused = false;  // landed by a background read and not used since
  bool apart = false;      // read by the prompt running now (Cache::apart_on), not used by a decode step since
  uint32_t st_epoch = 0;   // the statistics period its read was counted in (Cache::reset_stats)
  // probation slots (spare tier, store.h header): the statistics' token of the first use (-1: none yet), uses since the
  // read, marked for promotion, and the read's sequence number (the budget drops the oldest)
  long ptok = -1;  // (the last token of a use)
  int puses = 0, ptoks = 0;  // uses, distinct tokens used in
  bool promote = false;
  uint64_t pseq = 0;
};

struct SlotPool {
  int n = 0;
  int cap = 0;                 // slots in use now (set_budget lowers it; slots >= cap are given back once unpinned)
  int min_cap = 0;             // the least cap a run-time budget may set (pins of one step / one prefill layer)
  size_t rec = 0;
  uint8_t* slab = nullptr;
  size_t slab_bytes = 0;
  std::vector<Slot> s;
  std::unique_ptr<std::atomic<int>[]> pending;
  std::vector<int> free_;
  std::vector<uint8_t*> preg;  // purgeable mode: one VM object per slot
  std::vector<uint8_t> nonvol;
  std::vector<uint8_t> locked;  // Mem::MLOCK: the slot's memory is locked now (mlock succeeded, not unlocked since)
  // the spare tier's probation slots: indices [n, n + np) of s / pending, no memory (the record is read through the
  // mapping); free ones, and the reads in issue order (slot, Slot::pseq; stale entries skipped)
  int np = 0;
  std::vector<int> pfree;
  std::deque<std::pair<int, uint64_t>> pfifo;
  uint8_t* row(int i) const { return preg.empty() ? slab + (size_t)i * rec : preg[i]; }
};

struct CacheStats {
  uint64_t n_hit = 0, n_late = 0, n_miss = 0, n_pf_issued = 0, n_pf_dropped = 0, n_pf_unused_evicted = 0, n_purged = 0;
  uint64_t n_pf_gated = 0;  // names that needed a read and were not issued: urgent reads were queued (Cache::name_gate)
  uint64_t n_pf_stolen = 0, n_pf_cancelled = 0, n_late_queued = 0, n_miss_evicted = 0, n_miss_pf_evicted = 0;
  uint64_t miss_pbin[6] = {0};          // misses by a planner's probability for them: none, <.1, <.3, <.5, <.7, >=.7
  uint64_t n_hit_r[2] = {0}, n_pick_r[2] = {0};  // [looped steps, other steps]
  uint64_t n_reuse_hit = 0;             // looped layers: a pick already used by an earlier pass of the same token
  uint64_t n_reuse_reread = 0;          // ... of those, not in memory any more: read again within the token
  uint64_t bytes_urgent = 0, bytes_pf = 0;
  double wait_ms = 0, wait_ms_miss = 0, wait_ms_late = 0;
  double wait_ms_runnable = 0;  // lossless step: waits for a pick while another pick of the same layer had landed, not yet run
  uint64_t file_checks = 0, file_refaults = 0, bytes_refault = 0;  // Mem::FILE: held records checked on use / found gone
  double policy_ms = 0;                 // victim() and pre_use(): the eviction policy's own time
  uint64_t n_cap_borrow = 0;            // urgent slots a layer at its cap took from the pool (its own were all pinned)
  // background reads (Cache::read_bg_value): issued, refused (the victim was valued higher), used by a pick, evicted unused
  uint64_t n_bg_issued = 0, n_bg_refused = 0, n_bg_used = 0, n_bg_unused_evicted = 0, bytes_bg = 0;
  // the spare tier (store.h header): uses of a probation record after its first (served from the file cache), records
  // promoted into the slab, promotions refused (no slab slot), probation records the OS reclaimed before their reuse
  // (found at a use or a promotion), the oldest dropped for the budget, the promotions' copy time
  uint64_t n_prob_hit = 0, bytes_prob_hit = 0, n_promoted = 0, n_promote_refused = 0, n_prob_reclaimed = 0, n_prob_budget_drops = 0;
  double promote_ms = 0;  // the compute thread's time in tier_step (the copies run on the readers' tier thread)
  // promotions started (a slab slot reserved, the copy queued), refused by the keep-score gate, copies discarded (the
  // record read again elsewhere meanwhile); the gate's scores summed (candidate, the slab's weakest eligible)
  uint64_t n_promote_started = 0, n_promote_score_refused = 0, n_promote_discarded = 0, prom_score_n = 0;
  double prom_score_cand = 0, prom_score_victim = 0;
  uint64_t n_promote_budget_deferred = 0;  // candidates deferred to a later token by the copy budget
  uint64_t n_slab_drops = 0;  // slab records dropped (evictions, budget cuts): the slab's churn, tier on or off
  uint64_t n_prob_checks = 0, prob_check_ns = 0;  // the use-time residency probes of probation records, their time
  uint64_t bytes_pf_unused = 0;  // the bytes read for the names in n_pf_unused_evicted (a coarse one: Plane 0's)
  // the 2-plane store, bytes the drive gave (counted when a read is done, so a cancelled one never is; current after
  // Cache::tp_collect): Plane 0 alone; Plane 1 read later to complete a record (ensure_full); both planes in one read.
  // unnecessary: Plane 1 bytes, read either way, of records that left the slab without having run at full precision
  // (counted when they leave: what is still held is not judged yet)
  uint64_t coarse_bytes = 0, refinement_bytes = 0, full_bytes = 0, unnecessary_refinement_bytes = 0;
  uint64_t n_refined = 0;
  double refine_ms = 0;  // the compute thread's time in those completions
};

struct Cache;

// The light copies (fast mode's mix rule, approx:mix): a second, smaller record of every expert in its own layer files
// (e.g. aff4_g64 beside fp8_b128 records), read and held apart from the main cache: per physical layer `per` slots of
// `rec` bytes in one slab, a decayed use count (half-life in tokens) with free slots first, pins for the step running now
// and for names. Reads go through the main cache's readers as their pool `pool_id` (urgent: a pick read now; speculative:
// a name). Only fast mode reads it: exact outputs never use a light copy.
struct LiteStore {
  int NL = 0, NE = 0, K = 0, per = 0, pool_id = -1, split = 1;
  size_t rec = 0;
  uint8_t* slab = nullptr;
  size_t slab_bytes = 0;
  Mem mem = Mem::PLAIN;
  bool skip_reads = false;
  double half_life = 8.0;
  std::vector<int> fds;
  std::vector<int32_t> tab;  // [NL * NE] -> slot (L * per + i), -1
  struct S {
    int e = -1;
    double key = -1e300;  // log2(decayed use count) + t / half-life: larger = keep
    int pins = 0, pf_pins = 0;
    bool pf_unused = false;
  };
  std::vector<S> s;  // [NL * per]
  std::unique_ptr<std::atomic<int>[]> pending;
  Readers* rd = nullptr;
  // statistics: picks served from a held copy (landed / in flight), copies read for a pick (urgent) or a name, names
  // refused (no slot), names evicted unused, bytes read (urgent, names)
  uint64_t n_hit = 0, n_late = 0, n_read = 0, n_pf_issued = 0, n_pf_dropped = 0, n_pf_unused_evicted = 0, n_dropped_for_full = 0;
  uint64_t bytes_urgent = 0, bytes_pf = 0;
  double wait_ms = 0;
  // the files (pattern relative to dir, printf with the layer), the slab of `bytes` (per layer: bytes / NL / rec slots,
  // at least K + 2); the readers' pool index pool_id < 4 and its pending counts registered by the caller
  bool init(int NL_, int NE_, int K_, const std::string& dir, const std::string& layer_file, size_t rec_, int64_t bytes, Mem m,
            std::string& err);
  ~LiteStore();
  int slot_of(int L, int e) const { return tab[(size_t)L * NE + e]; }
  uint8_t* rec_of(int slot) const { return slab + (size_t)slot * rec; }
  bool ready(int slot) const { return pending[slot].load(std::memory_order_acquire) == 0; }
  int take(int L, int e, long step);  // a pick read now (urgent, pinned); -1: every slot of the layer pinned or in flight
  int name(int L, int e, long step);  // a name (speculative, pinned as a name); -1: refused
  void unpin(int slot) {
    if (s[slot].pins > 0) s[slot].pins--;
  }
  void unpin_pf(int L, int slot, int e);
  void use(int slot, long t);
  void wait(int slot);
  void drop(int L, int e);            // the copy goes (a full record of the expert landed); only an unpinned, landed one
  void cancelled(int slot);           // the readers removed its queued read (Cache::cancel_stale)
  int held() const;
  int64_t bytes() const { return (int64_t)slab_bytes; }

 private:
  int victim(int L, int keep_free);
  void issue(int L, int slot, int e, bool urgent, long step);
};

struct Cache {
  static constexpr int MAXP = 4;
  int NL = 0, NE = 0, K = 0, steps = 0;
  std::vector<int> layer_pool;   // [NL] pool (= record format) of each physical layer
  std::vector<int> step_layer;   // [steps]
  SlotPool P[MAXP];
  int npools = 0;
  std::vector<int32_t> tab;      // [NL * NE] -> slot in the layer's pool, -1 when not held
  std::vector<int> fds;
  std::vector<int> fds_nc;       // the spare tier: the layer files again, F_NOCACHE (slab reads); empty with it off
  Readers rd;
  Mem mem = Mem::PLAIN;
  // Live 2-plane progressive store (DMENG_2PLANE_DIR): AFF4 fallback or .tpmap sidecar (AFF4 / NVFP4 / MXFP4)
  bool two_plane = false, want_coarse = false;
  size_t tp_codes = 0, tp_sb = 0, tp_p0 = 0, tp_p1 = 0;  // tp_codes: layout ID when .tpmap is present (else AFF4 code bytes)
  std::vector<uint8_t> tp_layer;     // [NL] 1 if layer L is opened from DMENG_2PLANE_DIR
  std::vector<uint8_t> tp_tier[MAXP];  // per slot: 0=none, 1=coarse(MSB2), 2=full(AFF4/NVFP4/MXFP4)
  std::vector<uint8_t> tp_fine[MAXP];  // per slot: 1 once the record ran at full precision (its Plane 1 was needed)
  // the record completed with Plane 1 if only Plane 0 was read; called where an expert runs at full precision, never for a name
  void ensure_full(int L, int slot);
  void ran_full(int L, int slot) {  // a full-precision run that did not go through ensure_full (routed on the GPU)
    if (two_plane && tp_layer[L] && slot < pool(L).n) tp_fine[layer_pool[L]][slot] = 1;
  }
  // The confidence gate: a speculative read of a 2-plane layer takes Plane 0 alone when the name's router rank is
  // max(1, prog_fine) or below (0 = the top one), or its probability of being picked is under tp_pf_thr; ensure_full reads
  // Plane 1 if the expert then runs at full precision. A name with neither (a whole layer named for a prompt, a preload)
  // is read whole. Bytes only: the outputs cannot change.
  // DMENG_2PLANE_COARSEN_PF_THR=T: the threshold alone, no rank rule, names without a probability coarse (T <= 0: every
  // name whole); else DMENG_2PLANE_COARSEN_PF=1: as T = 1 (every name coarse), =0: every name whole.
  enum TpPf : uint8_t { TP_PF_OFF, TP_PF_GATE, TP_PF_THR };
  TpPf tp_pf = TP_PF_GATE;
  float tp_pf_thr = 0.5f;
  const bool* fast_on = nullptr;     // the core's Approx::on and prog_fine (null: exact mode)
  const int* fast_prog = nullptr;
  int pf_rank = -1;                  // what is known of the name being made (PfHint), -1: nothing
  float pf_conf = -1.f;
  struct PfHint {  // set around Cache::name / a speculative issue
    Cache& c;
    PfHint(Cache& c_, int rank, float conf = -1.f) : c(c_) { c.pf_rank = rank, c.pf_conf = conf; }
    ~PfHint() { c.pf_rank = -1, c.pf_conf = -1.f; }
    PfHint(const PfHint&) = delete;
    PfHint& operator=(const PfHint&) = delete;
  };
  bool pf_coarse(float pp) const;
  size_t slot_read_bytes(int L, int slot) const {  // the bytes read (or queued) for the record in this slot
    const int p = layer_pool[L];
    return two_plane && slot < (int)tp_tier[p].size() && tp_tier[p][slot] == 1 ? tp_p0 : P[p].rec;
  }
  void tp_retire(int L, int slot);  // the record leaves its slot
  void tp_collect();                // the readers' 2-plane bytes into st
  std::string tp_json();            // {"coarse_bytes": ...} of st (tp_collect first)
  // Mem::FILE
  std::vector<uint8_t*> fmap;    // [NL] the layer files mapped PROT_READ, MAP_SHARED
  std::vector<size_t> fmap_bytes;
  int file_check = 1;            // check a held record on use: 0 never, 1 first and last page, 2 every page
  // on a dropped record's range: 0 nothing (default: pages are left to the OS), 1 MADV_DONTNEED (measured: no effect on
  // iOS or macOS), 2 msync(MS_INVALIDATE) (iOS: the clean pages leave the file cache at once, so the policy, not the
  // OS's LRU, decides what stays)
  int file_evict_hint = 0;
  // spare memory, the probation tier (header comment): file_under and prob_bytes set before init (on only with both, and
  // not in Mem::FILE); spare_pause() any thread, once per session
  bool file_under = false;
  int64_t prob_bytes = 0;  // the probation budget (bytes, split over the pools by their shares)
  std::atomic<bool> spare_paused{false};
  void spare_pause();
  bool prob_on() const { return prob_slots_ > 0 && !spare_paused.load(std::memory_order_relaxed); }  // reads land in probation
  bool is_prob(int L, int slot) const { return slot >= pool(L).n; }
  // the slot holding (L, e) for a use now, or -1: a probation record whose pages the OS reclaimed is dropped (a miss like
  // any other), or read again in place when something pins it. The slot_of of every use; = slot_of with the tier off
  int slot_for_use(int L, int e) {
    const int s = tab[(size_t)L * NE + e];
    return s < pool(L).n ? s : prob_check(L, s);
  }
  int prob_check(int L, int slot);
  // at a step boundary on the compute thread (Core::moe_step / moe_chunk): the promotions due, the drain after a pause
  bool tier_due() const {
    return !prom_q_.empty() || !prom_fl_.empty() ||
           (prob_slots_ > 0 && (tok_now != tier_tok_ || (spare_paused.load(std::memory_order_relaxed) && !prob_drained_)));
  }
  // the promotion rule (store.h header): a probation record used in prom_uses distinct tokens (at least 2) is a
  // candidate; it moves into the slab if a free slab slot is there, else (hazard keep-score) only if its keep score
  // exceeds the score of the slab record it would displace by prom_margin
  int prom_uses = 3;
  double prom_margin = 0.1;
  // the promotions' copies started per token at most this many bytes (0: no limit; --spare-copy-mb): they take memory
  // bandwidth beside the kernels. A candidate over it waits for a later token (still a candidate)
  int64_t prom_copy_budget = 32000000;
  // the pressure rule (tier_pressure in store.cpp): per press_window tokens, reclaims >= press_min and > press_frac of
  // reuses + reclaims, or the compute's page-ins > press_pageins per token, halve the probation caps; below an eighth,
  // the tier pauses for the session
  int press_window = 16, press_min = 16;
  double press_frac = 0.25, press_pageins = 2.0;
  int tier_shrinks = 0;
  bool tier_auto_paused = false;
  int prob_cap(int pool) const { return pcap_.empty() ? 0 : pcap_[pool]; }
  void tier_step();
  void tier_drain();                     // every unpinned probation record dropped (a pause; any thread while idle)
  uint64_t prob_held_bytes() const;      // the bytes the engine believes are in probation now (records held there)
  int prob_held(int pool) const;
  static uint64_t task_pageins();        // the process's page-ins so far (TASK_EVENTS_INFO: faults that read the drive)
  static uint64_t task_faults();         // the process's faults so far (soft and hard)
  uint64_t pageins_at_init = 0;          // task_pageins() when init ran
  void file_hit_check(int L, int slot);  // a held, landed record: re-read it now (urgent) if its pages are gone
  uint64_t file_resident_bytes() const;  // mincore over every layer file (a sample: costs ~ms, not per token)
  uint64_t held_bytes() const;           // bytes of the records the policy holds now (all pools)
  // Mem::MLOCK: the bytes of the cache's slots the OS has actually locked, and the locks it refused. A slot whose lock is
  // refused is not taken into use: the budget stops below it (grow, lock_start), so the cache in use is what is locked.
  int64_t locked_bytes = 0;
  uint64_t lock_refused = 0;
  std::string lock_json() const;
  // run-time budget: request from any thread (budget_req), applied by the compute thread at a token or prefill-layer
  // boundary (apply_budget). Lower: entries dropped, their memory given back (munlock + MADV_FREE_REUSABLE, purgeable
  // EMPTY; FILE: bookkeeping only); higher: up to the slots allocated at init.
  std::atomic<int64_t> budget_req{-1};
  void set_budget(int64_t bytes) { budget_req.store(bytes, std::memory_order_release); }
  // a budget that may grow past its start: init maps the slabs (Mem::MLOCK) without locking them (defer_lock), then
  // lock_start(bytes) locks only the start budget's slots; apply_budget locks more as the budget grows (serving: the
  // cache size from the machine, src/serving/memwatch.h)
  bool defer_lock = false;
  void lock_start(int64_t bytes);
  void apply_budget();
  // a loan of memory for a prompt's transient buffers (its scratch, the GPU path's buffers, its cancel snapshot): the
  // budget falls by `bytes` at once (call on the compute thread between passes; slots past the lowered budget are given
  // back as at any budget change, and the prompt's own reads refill what is left) and comes back with lend(0)
  void lend(int64_t bytes);
  int64_t lent = 0, lend_base = 0;
  // while lent: the slots past the budget given back again (measured on macOS: the GPU's first use of a wrapped buffer
  // faults its given-back pages in and charges them to the process again); idempotent, cheap (call between layers)
  void lend_hold();
  std::vector<double> share_;    // the budget split init was given
  int64_t budget_bytes() const;  // the budget in force (slots in use x record bytes)
  // Mem::FILE adaptive budget: the believed set follows what the OS keeps. Each token a rotating sample of held records
  // is checked (first + last page) for the resident fraction, and the refaults per token are averaged; every `every`
  // tokens the budget shrinks toward (resident fraction x held bytes) while refaults stay above refault_hi, and grows
  // by `grow` x max while they stay below refault_lo. Off unless `on`; a caller's set_budget is the new max.
  struct FileAdapt {
    bool on = false;
    int64_t min_bytes = 1000000000, max_bytes = 0;  // 0 max: the budget given at init
    double refault_hi = 1.0, refault_lo = 0.1;      // refaults per token (EMA over ~8 tokens)
    int every = 8, sample = 64;
    double grow = 0.02, shrink_min = 0.05;          // grow step (of max); a shrink takes at least this fraction
    // state and statistics
    double res_frac = 1.0, refault_ema = 0.0;
    uint64_t last_refaults = 0, shrinks = 0, grows = 0;
    long tokens = 0;
    int cursor = 0;
    std::vector<std::pair<long, int64_t>> trace;    // (token, budget) at every change
  } fa;
  // Mem::FILE locked core: the hottest records (decayed use count) copied into a small mlocked slab and served from
  // it (pinned in the policy, never checked or re-read); refreshed every core_every tokens, core_swaps at most per
  // refresh. Off unless core_init() was called with bytes > 0.
  uint8_t* core_slab = nullptr;
  size_t core_slab_bytes = 0;
  int core_n = 0, core_every = 16, core_swaps = 32;
  std::vector<int32_t> core_tab;                    // [NL * NE] -> core slot, -1
  std::vector<int32_t> core_of;                     // [core_n] -> L * NE + e, -1
  uint64_t core_swapped = 0;
  bool core_init(int64_t bytes, std::string& err);
  int core_held() const;
  void token_end_file(long t);                      // Mem::FILE per-token work (adaptive budget, core refresh)
  double half_life = 8.0;
  bool skip_reads = false;
  int split = 1;                 // a record is read as this many pieces (on as many reader threads)
  int extra_reserve[MAXP] = {0}; // slots a name must leave unpinned (the loop hold's worst case)
  std::vector<std::string> layer_paths;  // set before init: per-layer files relative to dir (empty: the layer_file pattern)
  long now_step = 0;             // token * steps + step index of the MoE block running now
  bool evict_pf_ctx = false;     // the eviction being made is for a speculative read
  bool read_bg = false;          // a speculative read issued now goes to the readers' background class
  std::vector<long> ev_step;     // [NL * NE] step at which (L, e) was last evicted (-1: never)
  std::vector<uint32_t> n_reads;  // [NL * NE] reads issued per record since start (the prompt path's re-read count)
  std::vector<uint8_t> ev_pf;    // ... and whether a speculative read evicted it
  // estimate-aware eviction (--evict pred): a slot's value = a planner's probability that its layer's next pass uses it
  // (pred >= 0), else P(used at its layer's next pass | decayed use count), learned online
  bool pred_evict = false, learn_on = false;
  std::vector<float> pred;       // [NL * NE], -1 = none
  static constexpr int VB = 24;
  double use_cnt[VB] = {0}, use_pos[VB] = {0};
  float use_tab[VB] = {0};
  CacheStats st;
  // st from zero. A read counted before it and cancelled after it is not taken off the new counts (uncount_pf), so bytes_pf
  // is always the bytes of names issued since and still wanted: never below zero, never above the bytes of all reads.
  void reset_stats();
  uint32_t st_epoch = 1;
  std::atomic<int>* pend_[MAXP] = {nullptr};  // per pool: the readers' view of the pending counts
  // learned keep-score (a logistic next-use predictor trained offline, e.g. the 35B design study's
  // q36_d_evict_policy.json): features per (layer, expert) = log2 decayed use counts at half-lives 2 / 8 / 32 tokens,
  // log2(1 + tokens since last use), a router's latest softmax probability (0 outside its top 32) and its EMAs at
  // half-lives 4 / 16 tokens, the physical layer one-hot; score = w . f + b, the lowest is evicted. keep_score() is the
  // one place the policy lives; off unless load_policy() succeeds.
  bool learned_evict = false;
  std::vector<float> lev_w;  // [7 + NL]
  float lev_b = 0;
  std::vector<double> lc[3], lc_t, l_last;
  std::vector<float> lp_now, lp_e4, lp_e16;
  long tok_now = 0;  // the token the running step belongs to (the policy's clock)
  // a multi-position pass (batched prefill, a verify pass, an Inkling span) runs layer by layer over its positions, so
  // its uses arrive with clocks that go back at every layer. While such a pass runs (ChunkClock, outermost scope wins):
  // the hazard table does not tick and its touches are kept (step, layer, expert, position), then replayed in time order
  // when the pass ends, so the table after the pass is the one single steps leave (it depends on the routing only);
  // the learned scores take the pass as one token at its last position (chunk_t, also tok_now). The decayed use count
  // (freq) is order-free and keeps each use's own position.
  long chunk_t = -1;
  bool hz_replay = false;
  struct HzTouch {
    long step;
    int L, e;
    long t;
  };
  std::vector<HzTouch> chunk_touch;
  void chunk_done();
  // A prompt apart from the decode's cache (PrefillOpts::apart; hazard only): while a prompt runs (prefill_spans), its
  // uses are not counted in the hazard statistics and its positions do not move the policy's clock (hz_off: the clock
  // the statistics see is tok_now - hz_off, so the decode step after the prompt is one token after the one before it),
  // and a slot the prompt needs is taken first from the records the prompt itself read and no longer pins (oldest read
  // first), before any record held when it started; at its end those records are ordinary ones, valued by the decode's
  // statistics like any other. A prompt's reads then displace at most what it pins at once (about one layer's union),
  // not the decode's working set, and the decode's statistics are the decode's own. Placement only: exact outputs never
  // depend on it.
  bool apart_on = false;
  long hz_off = 0;
  std::vector<std::deque<int>> apart_q;  // [npools] slots the running prompt read, in read order
  uint64_t n_apart_taken = 0;            // slots a prompt took from its own earlier reads
  void apart_begin();
  void apart_end(long positions);
  int apart_victim(int L, int reserve);
  struct ChunkClock {
    Cache& c;
    long prev_t;
    ChunkClock(Cache& c_, long t_last) : c(c_), prev_t(c_.chunk_t) {
      if (prev_t < 0) c.chunk_t = c.tok_now = t_last;
    }
    ~ChunkClock() {
      if (prev_t < 0) c.chunk_done();
    }
  };
  bool load_policy(const std::string& path, std::string& err);
  double keep_score(int L, int e, long t) const;
  void router_probs(int L, const float* z);  // a router's logits for physical layer L this token (NE values)
  // hazard keep-score (results/ios/evict/EVICT.md, the phone-size study's hazard_h128): per physical layer an online table of P(used at the next token |
  // floor(log2 tokens since last use), floor(log2(1 + 4 x use count decayed with a 128-token half-life))), learned from
  // this session's own uses; keep_score = the estimate for the next token (+ 1e-9 x last use), the lowest is evicted
  // (ties: the lower record id). The statistics move in pre_use() / use() (one touch per record per
  // token); the clock ticks at the first touch or eviction of a new token. Off unless enable_hazard(); no router needed.
  bool hazard_evict = false;
  void enable_hazard(double count_half_life = 128.0);
  // per-layer caps (any policy): a layer at its cap evicts one of its own records, below it takes a free slot. With
  // caps summing to the pool's slots a free slot then always exists. The caps are soft for a slot a step needs now
  // (victim with no reserve): when every record of a layer at its cap is pinned or in flight (a multi-position step's
  // pins, a prefill chunk's union), the slot comes from the whole pool; names (a reserve) are refused instead. uniform_layer_caps(): each pool's slots split
  // evenly over its layers (the remainder to the first layers). Off (one pool over all layers) unless set.
  std::vector<int> lcap, lheld;  // [NL]
  void uniform_layer_caps();
  // the reserve a name leaves in a layer at its cap (layer_caps "...:fit"): the fixed rule leaves 2K + the loop holds
  // unpinned, which a cap smaller than that plus the step's own names cannot give (Flash-Next, 24 slots, K = 10: 3 of 10
  // names admitted); fit leaves min(2K + holds, cap - the names a step makes for that layer - the layer's own loop hold),
  // so a layer whose cap holds its names and its hold admits them all. Unchanged
  // wherever the cap is at least 2K + holds + the names per step + the layer's hold. Names only.
  bool cap_fit = false;
  std::vector<int> layer_hold;  // [NL] slots a layer's loop holds can pin (K per holding step of the layer, as extra_reserve)
  // A batched prefill pass names the next layer's whole union, which a layer at its cap refuses (names never
  // borrow), so the reads run in series with compute. suspend lifts the caps for the pass; resume puts them back and
  // recounts what each layer holds (a layer over its cap then evicts its own records first). Placement only.
  void caps_suspend();
  void caps_resume();
  std::vector<int> lcap_saved;
  // the caps off for one multi-position pass (batched prefill, verify, Inkling's span); nested passes keep the outer one's
  struct CapsOff {
    Cache& c;
    bool mine;
    explicit CapsOff(Cache& x) : c(x), mine(!x.lcap.empty() && x.lcap_saved.empty()) {
      if (mine) c.caps_suspend();
    }
    ~CapsOff() {
      if (mine) c.caps_resume();
    }
  };
  // the default's rule: uniform caps while the slots (all pools) are fewer than CAPS_BELOW x K x layers (35B: below
  // 1,280 slots, 2.26 GB; Inkling: 768, 3.8 GB), else one pool per record format; caps_auto re-applies it whenever the
  // budget changes (apply_budget)
  static constexpr double CAPS_BELOW = 4.0;
  bool caps_auto = false;
  bool caps_rule() const;
  void caps_auto_apply();
  static constexpr int HZ_NA = 13, HZ_NF = 10, HZ_NB = HZ_NA * HZ_NF;
  double hz_fac = 0;
  long hz_t = -1;           // the token the statistics are at
  bool hz_bok = false;      // the buckets of the previous tick exist (learning on)
  std::vector<double> hz_last, hz_dec, hz_u, hz_n;  // [NL * NE] last use (token, -1 never), decayed count; [NL * HZ_NB]
  std::vector<int16_t> hz_b, hz_kb;                 // [NL * NE] bucket at the tick (learning), bucket for the next token
  std::vector<uint8_t> hz_cur;                      // [NL * NE] touched this token
  void hz_tick(long t);
  void hz_touch(int L, int e, long t);
  // the released picks of a step, before its misses take slots (Core::lossless / approx): a later pick of the step
  // is then never the lowest score of an earlier miss (the phone's touch-first order); use() does not touch them again
  void pre_use(int L, const int32_t* picks, int n, long t);
  int hz_bin(double last, double dec, long t) const;
  // victim choice without the slot scan (the same choice as the scan, eviction for eviction): per layer the lowest
  // (keep score, record id) among its held records, kept until the layer's statistics change (its touches, the tick)
  // or that record goes; a victim is the lowest of the pool's layers (the layer's own with caps). Pins and reads in
  // flight are checked on the winner only: an ineligible winner makes its layer search its eligible records.
  // DMENG_HZ_CHECK=1 also runs the scan at every choice and aborts on a difference.
  std::vector<std::vector<int>> pool_layers;  // [npools] the physical layers of each pool
  std::vector<uint8_t> hzm_ok;                // [NL] the layer's minimum below is current
  std::vector<double> hzm_v;
  std::vector<int> hzm_id, hzm_slot;          // slot -1: the layer holds nothing
  bool hz_check = false;
  void hz_layer_min(int L, bool eligible, double& v, int& id, int& slot) const;
  int hz_victim(int L, bool capped, int reserve);
  int hz_scan(int L, bool capped, int reserve) const;  // the reference: every slot of the pool
  void hz_gone(int L, int slot) {                      // a held record leaves its slot
    if (!hzm_ok.empty() && hzm_slot[L] == slot) hzm_ok[L] = 0;
  }
  void hz_dirty_all() {
    if (!hzm_ok.empty()) std::fill(hzm_ok.begin(), hzm_ok.end(), 0);
  }

  // learned ranker over hazard's shortlist (the design study's "v3": its eviction_v3.py Ranked, policy files
  // q36_d_evict3_policy.json / ink_d_evict3_policy.json): at an eviction the `prefilter` unpinned, landed records with
  // the lowest hazard keep score (of the pool; with caps, of the layer) are scored by a small model on named features of
  // each record, and the lowest score goes (ties: the lower hazard order). Model-independent: the features are taken by
  // name, the weights and the per-physical-layer bias from the JSON; kind "mlp" (relu(f W1 + b1) . w2 + bias[layer])
  // or "lin" (f . w + bias[layer]). Feature names: log2_c<h> (log2(use count decayed with half-life h tokens + 1e-3)),
  // log2_1p_since_use, log2_1p_since_use2 (tokens since the last / the one before, the latter capped at 1e6),
  // rel_p_now, rel_p_ema<h> (the released router's row of the step: softmax top 32; sigmoid routers: the top 32 of
  // score + bias valued by the sigmoid score; at the step's end), rt_p_now, rt_p_ema<h>, rt_p_max<h> (an early
  // router's row, top 32 of its softmax, when it finishes; max = decayed max), log2_1p_pos (the token index), hazard_p
  // (hazard's keep score), log2_hazard_p (log2(hazard_p + 1e-4)). Uses count at every step's end (Cache::use). Off
  // unless load_policy() reads a file with "features"; it turns the hazard keep-score on.
  struct Ranker {
    enum Kind { CNT, SINCE1, SINCE2, REL_NOW, REL_EMA, RT_NOW, RT_EMA, RT_MAX, POS, HZ, LOG2HZ };
    bool on = false, mlp = true;
    std::string name, router;
    int router_lag = -1, pre = 128, F = 0, H = 0;
    std::vector<int> kind, arg;              // [F] feature kind, index into its half-life list
    std::vector<double> hl_c, hl_rel, hl_rt, hl_max;
    std::vector<double> w1, b1, w2, w, lb;   // w1 [F * H] (row f), b1 / w2 [H], w [F] (lin), lb [NL]
    bool rel = false, rt = false;            // which router rows the features read
  } rk;
  std::vector<double> rk_cnt, rk_ct, rk_l1, rk_l2;        // [hl_c x N], [N] counts and their time, last uses
  std::vector<double> rk_rel, rk_relE, rk_rt, rk_rtE, rk_rtM;  // [N], [hl x N] router rows
  std::vector<double> rk_a_rel, rk_a_rt, rk_a_max;        // per half-life 2^(-1/h)
  std::vector<double> rk_sc;                               // [N] cached model score of the record
  std::vector<long> rk_sc_t;                               // [N] ... at this token
  std::vector<uint32_t> rk_sc_g, rk_gen;                   // [N] ... at this generation of its layer's features; [NL]
  struct HzE {
    double v;
    int id, slot;
  };
  std::vector<std::vector<HzE>> hzs;                       // [NL] held records by (hazard score, id), when rk.on
  int rel_step = -1;                                       // the released row waiting for its step's end
  int32_t rel_idx[32];
  float rel_p[32];
  uint64_t rk_evals = 0, rk_choices = 0, rk_cands = 0;
  bool load_ranker(const std::string& path, std::string& err);
  static bool is_ranker_file(const std::string& path);  // a policy file with "features" (else a keep-score)
  double rk_score(int L, int e);
  int rk_victim(int L, bool capped, int reserve);
  void rk_sorted(int L);
  void rk_row(double* now, double* ema, double* mx, const std::vector<double>& a_e, const std::vector<double>& a_m, int L,
              const int32_t* idx, const float* p, int n);
  // the router rows (any policy may read them; also the trace below): the released router of `step` (softmax logits,
  // or sigmoid scores + their biased keys), and an early router's logits for target `step` of token `tok`
  bool wants_rel() const { return rk.rel || tr_on; }
  bool wants_rt() const { return learned_evict || rk.rt || tr_on; }
  void released_row(int step, const float* z, const float* key);  // key null: softmax over z
  void router_row(long tok, int step, const float* z);
  void released_top(int step, const int32_t* idx, const float* p, int n);  // the same from a row's top entries
  void router_top(long tok, int step, const int32_t* idx, const float* p, int n);
  void step_end(int step);                                        // Core::finish_step: the step's statistics are in
  // eviction trace (dmeng --evict-trace F): per (token, step) the released row and the early router's row, top 32 each,
  // for replaying this run in the design study's simulator (eviction_v3.py) with the features the engine saw
  bool tr_on = false;
  long tr_npos = 0;
  std::vector<int16_t> tr_rel_i, tr_rt_i;                  // [npos, steps, 32], -1: none
  std::vector<float> tr_rel_p, tr_rt_p;
  void trace_init(long npos);
  bool trace_write(const std::string& path, std::string& err) const;

  // budget split over the pools by `share` (one entry per pool, summing to 1)
  bool init(int NL_, int NE_, int K_, const std::vector<int>& step_layer_, const std::vector<int>& layer_pool_,
            const std::vector<size_t>& pool_rec, const std::vector<double>& share, const std::string& dir,
            const std::string& layer_file, double budget, int readers, int split_, Mem mode, bool skip, std::string& err);
  ~Cache();
  SlotPool& pool(int L) { return P[layer_pool[L]]; }
  const SlotPool& pool(int L) const { return P[layer_pool[L]]; }
  uint8_t* rec(int L, int slot) {
    SlotPool& S = pool(L);
    if (slot >= S.n) return fmap[L] + (size_t)S.s[slot].e * S.rec;  // probation: the record in the mapping
    if (mem != Mem::FILE) return S.row(slot);
    const size_t k = (size_t)L * NE + S.s[slot].e;
    if (core_n && core_tab[k] >= 0) return core_slab + (size_t)core_tab[k] * S.rec;
    return fmap[L] + (size_t)S.s[slot].e * S.rec;
  }
  int slot_of(int L, int e) const { return tab[(size_t)L * NE + e]; }
  bool ready(int L, int slot) const { return pool(L).pending[slot].load(std::memory_order_acquire) == 0; }
  const std::atomic<int>* pending_of(int L, int slot) const { return &pool(L).pending[slot]; }
  Slot& slot(int L, int i) { return pool(L).s[i]; }
  // smallest key among unpinned landed slots (free first); fit_names: the names a step makes for layer L (cap_fit)
  int victim(int L, int reserve, int fit_names = -1);
  int victim_in(int L, int reserve, bool capped);             // ... the layer's own records only when capped
  bool name_fits_slab(int L, int reserve, int fit_names);    // the spare tier: would the slab admit this name (no side effects)
  int pick_victim(int L, int reserve, double* val) const;     // value-ordered choice, no side effects; -1 if none
  void evict(int L, int slot);                                // take a slot chosen by pick_victim
  int steal(int L);                                           // a miss with every slot pinned: a slot held only by names
  bool wait_name_read(int L);  // none to steal either: wait for a name's read in flight (false: no such read)
  void issue(int L, int slot, int e, bool urgent, long step = 0, float pp = 0.f);
  void wait(int L, int slot);
  // a wait longer than park_us (DMENG_WAIT_PARK_US; < 0 never) calls on_long_wait once (the core parks its pool's idle
  // workers: they sleep through the read instead of spinning beside the readers)
  long park_us = -1;
  void (*on_long_wait)(void*) = nullptr;
  void* long_wait_ctx = nullptr;
  void use(int L, int slot, long t, long step);
  // an early name: pins; the slot, or -1 if none could be had; fit_names: the naming hook's names per step (cap_fit)
  int name(int L, int e, long step, int reserve = -1, int fit_names = -1);
  // name_gate: a name that needs a read is not issued while urgent reads wait for a reader (Readers::urgent_backlog):
  // the drive cannot serve it before them, and a read it starts now delays them (live sessions at small caches)
  bool name_gate = false;
                                                              // (reserve: slots left free for misses; -1: 2K + holds)
  void unpin(int L, int slot) {
    Slot& x = pool(L).s[slot];
    if (x.pins > 0) x.pins--;
  }
  // the light copies (fast mode's mix rule): set by the core when the rule is on. A name made while name_rank >=
  // lite_k8n (the naming hook's rank of the name; -1: no rank, the main cache) for an expert the main cache does not hold
  // goes to the light copies; its slot is returned tagged with LITE_TAG, and unpin_pf / drop_name route it back there.
  // budget_reserved: bytes the light copies took from the budget (a run-time budget is applied less this)
  static constexpr int LITE_TAG = 1 << 29;
  LiteStore* lite = nullptr;
  int name_rank = -1, lite_k8n = 1 << 30;
  int64_t budget_reserved = 0;
  void unpin_pf(int L, int slot, int e);                      // a name's pin, if the slot still holds that expert
  bool cancel(int L, int slot);                               // undo a speculative read that has not started
  // a name no longer wanted (e.g. for a position a verify rolled back): its pin goes, and its read too if it has not
  // started and nothing else pins the slot; true if the read was cancelled
  bool drop_name(int L, int slot, int e);
  int cancel_stale(long step);                                // drop queued speculative reads serving steps <= step
  // A background read for the drive's idle time: record (L, e), judged likely to be used by step `until` with probability
  // `value`. Read only if a free slot exists or the policy's victim has a keep-score below `value` (hazard: P(used at the
  // next token)); then the record keeps max(its keep-score, value) as its keep-score until step `until` has run (or its
  // first use), and is not pinned. Reads go to the readers' background class in bg_split pieces. Returns true if issued.
  // With per-layer caps, a layer at its cap gives the slot from its own records (as a name does), else the pool.
  // Names only schedule reads: the outputs cannot change.
  bool read_bg_value(int L, int e, double value, long until);
  int bg_split = 2;  // pieces of a background read (one in flight: an urgent read shares the drive with at most half a record)
  bool bg_issue = false;          // (issue: the read being issued is a background value read)
  std::vector<float> floor_v;     // [NL * NE] the value a background read gave the record, while floor_until >= now_step
  std::vector<long> floor_until;  // [NL * NE] (-1: none)
  std::vector<int> floor_keys;    // records with a floor (expired at expire_floors)
  void expire_floors();           // at a step's start: floors whose step has run go (their layers' minima recomputed)
  void learn_use(int L, const int32_t* picks, long t);
  void refresh_use_tab();
  int vbin(double key, long t) const {
    if (key < -1e299) return 0;
    double d = key - (double)t / half_life;
    int b = 1 + (int)std::floor((d + 8.0) * 1.5);
    return b < 1 ? 1 : (b >= VB ? VB - 1 : b);
  }
  void touch_nonvolatile(int L, int slot);  // purgeable mode
  void token_end_volatile(long t);
  int held(int pool) const;
  int slots(int pool) const { return P[pool].n; }

 private:
  void uncount_pf(int L, int slot);     // a cancelled name's bytes, if this period counted them
  int prob_slots_ = 0;                  // probation slots of all pools (0: the tier is off)
  std::unique_ptr<std::atomic<uint8_t>[]> drop_state_;  // [NL * NE] the readers' page-drop states (Readers::drop_pages)
  bool prob_bypass_ = false;            // victim() for a promotion: the slab's choice only
  bool prob_drained_ = false;           // after a pause: nothing left in probation
  uint64_t prob_seq_ = 0;
  std::vector<int> prom_q_;             // records (L * NE + e) marked for promotion
  struct Prom {                         // a promotion whose copy is in flight: record, probation slot, slab slot, read
    int k, s, v;
    uint64_t pseq;
  };
  std::vector<Prom> prom_fl_;
  void promote_settle();
  std::vector<int> pcap_;               // [pools] the probation slots in use (np, lowered by the pressure rule)
  long tier_tok_ = -1;                  // the token tier_step last saw
  int64_t prom_tok_bytes_ = 0;          // copies started in it
  bool prom_spent() const {             // no record of any pool fits in this token's copy budget any more
    if (prom_copy_budget <= 0 || prom_tok_bytes_ == 0) return false;
    size_t r = P[0].rec;
    for (int p = 1; p < npools; p++) r = std::min(r, P[p].rec);
    return prom_tok_bytes_ + (int64_t)r > prom_copy_budget;
  }
  int press_tokens_ = 0;
  bool press_armed_ = false;
  uint64_t press_r0_ = 0, press_h0_ = 0, press_p0_ = 0;
  void tier_pressure();
  int prob_take(int L);                 // a free probation slot, else the oldest unpinned landed one's (dropped); -1
  bool promote_one(int L, int slot);    // true: keep it queued (the copy budget is spent)
  void hz_enter(int L, int slot, int e);  // a record enters slab slot `slot`: the hazard minimum and the ranker's list
  void free_slot(int p, int slot);      // a slot emptied outside victim(): back to its free list
  void file_compact(int p, int want);                // FILE shrink: drop the lowest-value entries, pack below `want`
  void core_refresh();
  void drop(int L, int slot, bool count_pf_unused);  // the slot forgets its record
  bool slot_memory(int p, int i, bool keep);         // give a slot's memory back (keep = false) or take it again (false: the lock was refused)
};

}  // namespace dm
