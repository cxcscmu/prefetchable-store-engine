#!/usr/bin/env python3
"""The draft head's match rate by depth on a greedy generation (no model process; numpy only).

  bench/q4/draft_match.py TEACHER_IDS PROMPT_LEN DUMP DEPTHS [--thr T ...] [--json OUT]

TEACHER_IDS: the prompt's ids then the greedy generation's (comma or space separated); DUMP: dmeng --teacher TEACHER_IDS
--draft-dump DUMP --draft-dump-depths DEPTHS --draft-dump-probs 1 (per position: int32 p, int32 drafts [D], float the
full head's probability of each [D]). Only drafts made inside the generation count: the ones made when the fed token is a
generated one or the prompt's last (p + 1 >= PROMPT_LEN), each against the true tokens that follow.
Per depth k = 1..D: match = draft k equals the true token; cond = the same given drafts 1..k-1 all matched; all_k = drafts
1..k all matched; E[kept | depth d] = sum_{k <= d} all_k (the drafts a verify pass of d drafts keeps on average). With
--thr: the same when a pass carries the drafts up to the first whose probability is under T (the controller's threshold
rule): drafts offered per pass, kept per pass."""
import argparse, json, sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("ids")
ap.add_argument("plen", type=int)
ap.add_argument("dump")
ap.add_argument("depths", type=int)
ap.add_argument("--thr", type=float, nargs="*", default=[])
ap.add_argument("--json", default=None)
a = ap.parse_args()
ids = [int(x) for x in open(a.ids).read().replace(",", " ").split()]
D = a.depths
rec = np.dtype([("p", "<i4"), ("d", "<i4", (D,)), ("pr", "<f4", (D,))])
r = np.fromfile(a.dump, dtype=rec)
rows = []
for x in r:
    p = int(x["p"])
    if p + 1 < a.plen or p + 1 + D >= len(ids):
        continue
    truth = ids[p + 2 : p + 2 + D]
    rows.append((p, list(map(int, x["d"])), list(map(float, x["pr"])), truth))
n = len(rows)
if n == 0:
    sys.exit("no positions in the generation")
m = np.array([[d[k] == t[k] for k in range(D)] for _, d, _, t in rows])
pr = np.array([pp for _, _, pp, _ in rows])
allk = np.cumprod(m, axis=1)
out = {"positions": n, "depth": []}
for k in range(D):
    prev = allk[:, k - 1] if k else np.ones(n, bool)
    cond = float(m[prev.astype(bool), k].mean()) if prev.any() else float("nan")
    out["depth"].append({"k": k + 1, "match": float(m[:, k].mean()), "cond": cond, "all": float(allk[:, k].mean()),
                         "expected_kept_at_depth": float(allk[:, : k + 1].sum(1).mean()), "mean_prob": float(pr[:, k].mean())})
# a draft id above 65,535 (the share of drafts a head over the first 64K rows cannot make)
out["drafts_id_ge_65536"] = float(np.mean([d[0] >= 65536 for _, d, _, _ in rows]))
out["truth_id_ge_65536"] = float(np.mean([t[0] >= 65536 for _, _, _, t in rows]))
thr = []
for T in a.thr:
    off = kept = 0
    for i in range(n):
        L = 0
        while L < D and pr[i, L] >= T:
            L += 1
        off += L
        kept += int(allk[i, :L].sum())  # the leading matches among the L offered
    thr.append({"thr": T, "offered_per_pass": off / n, "kept_per_pass": kept / n, "passes_with_a_draft": float(np.mean(pr[:, 0] >= T))})
out["thresholds"] = thr
print(f"{n} positions; drafts with id >= 65536: {out['drafts_id_ge_65536']:.3f}, true tokens: {out['truth_id_ge_65536']:.3f}")
print("depth  match  cond   all    E[kept|depth]  mean prob")
for d in out["depth"]:
    print(f"{d['k']:5d}  {d['match']:.3f}  {d['cond']:.3f}  {d['all']:.3f}  {d['expected_kept_at_depth']:.3f}          {d['mean_prob']:.3f}")
for t in thr:
    print(f"thr {t['thr']:.2f}: offered {t['offered_per_pass']:.3f} per pass, kept {t['kept_per_pass']:.3f}, passes with a draft {t['passes_with_a_draft']:.3f}")
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
