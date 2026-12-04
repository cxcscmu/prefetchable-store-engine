// The light copies of fast mode's mix rule (store.h LiteStore): a second record of every expert, read and held apart from
// the main cache, used only for light picks. Placement and reads only; which picks use a copy is Core::approx's rule.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "dmeng/store.h"

namespace dm {

bool LiteStore::init(int NL_, int NE_, int K_, const std::string& dir, const std::string& layer_file, size_t rec_, int64_t bytes, Mem m,
                     std::string& err) {
  NL = NL_;
  NE = NE_;
  K = K_;
  rec = rec_;
  mem = m == Mem::FILE || m == Mem::PURGEABLE ? Mem::PLAIN : m;
  per = std::min(NE, (int)(bytes / (int64_t)rec / NL));
  if (per < K + 2) {
    err = "light copies: " + std::to_string(bytes / 1e9) + " GB holds " + std::to_string(per) + " records per layer (at least " +
          std::to_string(K + 2) + ")";
    return false;
  }
  slab_bytes = (size_t)per * NL * rec;
  slab = alloc_region(slab_bytes, mem, &err);
  if (!slab) return false;
  tab.assign((size_t)NL * NE, -1);
  s.assign((size_t)NL * per, S());
  pending.reset(new std::atomic<int>[(size_t)NL * per]);
  for (size_t i = 0; i < (size_t)NL * per; i++) pending[i].store(0);
  char buf[4096];
  for (int L = 0; L < NL; L++) {
    snprintf(buf, sizeof buf, layer_file.c_str(), L);
    const std::string p = dir + "/" + buf;
    const int fd = open(p.c_str(), O_RDONLY);
    if (fd < 0) {
      err = "light copies: cannot open " + p;
      return false;
    }
    if (lseek(fd, 0, SEEK_END) < (off_t)(NE * rec)) {
      close(fd);
      err = "light copies: " + p + " is shorter than " + std::to_string(NE) + " records of " + std::to_string(rec) + " B";
      return false;
    }
    fcntl(fd, F_NOCACHE, 1);
    fcntl(fd, F_RDAHEAD, 0);
    fds.push_back(fd);
  }
  return true;
}

LiteStore::~LiteStore() {
  for (int fd : fds) close(fd);
  free_region(slab, slab_bytes);
}

int LiteStore::held() const {
  int n = 0;
  for (auto& x : s) n += x.e >= 0;
  return n;
}

// the layer's free slot, else the unpinned landed one with the smallest key; keep_free: a name leaves this many slots of
// the layer unpinned (the picks of a step need them)
int LiteStore::victim(int L, int keep_free) {
  int best = -1, unpinned = 0;
  for (int i = L * per; i < (L + 1) * per; i++) {
    const S& x = s[i];
    if (x.pins > 0) continue;
    unpinned++;
    if (pending[i].load(std::memory_order_acquire) != 0) continue;
    if (best < 0 || x.key < s[best].key) best = i;
  }
  if (best < 0 || unpinned <= keep_free) return -1;
  S& b = s[best];
  if (b.e >= 0) {
    if (b.pf_unused) n_pf_unused_evicted++;
    tab[(size_t)L * NE + b.e] = -1;
  }
  b = S();
  return best;
}

void LiteStore::issue(int L, int slot, int e, bool urgent, long step) {
  S& x = s[slot];
  x.e = e;
  x.key = -1e300;
  tab[(size_t)L * NE + e] = slot;
  (urgent ? bytes_urgent : bytes_pf) += rec;
  if (skip_reads) return;
  const int sp = std::max(1, split);
  const size_t piece = ((rec / sp) + 16383) & ~size_t(16383);
  const int parts = (int)((rec + piece - 1) / piece);
  pending[slot].store(parts, std::memory_order_release);
  for (int i = 0; i < parts; i++) {
    const size_t o = (size_t)i * piece, len = std::min(piece, rec - o);
    Readers::Job j{fds[L], (long)((size_t)e * rec + o), rec_of(slot) + o, len, pool_id, slot};
    j.step = urgent ? 0 : step;
    rd->submit_cls(j, urgent ? 0 : 1);
  }
}

int LiteStore::take(int L, int e, long step) {
  int v = victim(L, 0);
  if (v < 0) {  // every unpinned slot in flight, or pinned: a slot only names pin, landed
    for (int i = L * per; i < (L + 1) * per && v < 0; i++)
      if (s[i].pins > 0 && s[i].pins == s[i].pf_pins && pending[i].load(std::memory_order_acquire) == 0) v = i;
    if (v < 0) return -1;
    if (s[v].e >= 0) tab[(size_t)L * NE + s[v].e] = -1;
    s[v] = S();
  }
  issue(L, v, e, true, step);
  s[v].pins = 1;
  n_read++;
  return v;
}

int LiteStore::name(int L, int e, long step) {
  const int sl = slot_of(L, e);
  if (sl >= 0) {
    s[sl].pins++;
    s[sl].pf_pins++;
    return sl;
  }
  const int v = victim(L, K + 1);
  if (v < 0) {
    n_pf_dropped++;
    return -1;
  }
  issue(L, v, e, false, step);
  s[v].pins = s[v].pf_pins = 1;
  s[v].pf_unused = true;
  n_pf_issued++;
  return v;
}

void LiteStore::unpin_pf(int L, int slot, int e) {
  S& x = s[slot];
  if (x.e != e || slot / per != L || x.pf_pins <= 0) return;  // taken since
  x.pf_pins--;
  x.pins--;
}

void LiteStore::use(int slot, long t) {
  S& x = s[slot];
  const double v = x.key < -1e299 ? 0.0 : std::exp2(x.key - (double)t / half_life);
  x.key = std::log2(v + 1.0) + (double)t / half_life;
  x.pf_unused = false;
}

void LiteStore::wait(int slot) {
  if (ready(slot)) return;
  rd->promote(pool_id, slot);
  const auto t0 = clk::now();
  while (!ready(slot)) __builtin_arm_yield();
  wait_ms += ms_since(t0);
}

void LiteStore::drop(int L, int e) {
  const int sl = slot_of(L, e);
  if (sl < 0 || s[sl].pins > 0 || !ready(sl)) return;
  tab[(size_t)L * NE + e] = -1;
  s[sl] = S();
  n_dropped_for_full++;
}

void LiteStore::cancelled(int slot) {
  S& x = s[slot];
  const int L = slot / per;
  if (x.e >= 0 && tab[(size_t)L * NE + x.e] == slot) tab[(size_t)L * NE + x.e] = -1;
  if (x.e >= 0) bytes_pf -= rec;
  x = S();
  pending[slot].store(0, std::memory_order_release);
}

}  // namespace dm
