#!/bin/zsh
# The first session of the real Qwen4-35B-A3B store on the Mac (not a timing run: nothing here is tuned or timed).
#
#   bench/q4/first_session.sh MODEL_DIR [OUT_DIR]          (OUT_DIR default: MODEL_DIR/../q4_first_session)
#
# MODEL_DIR is the downloaded weight repo (moved-store.json, store/, ngram/, resident.safetensors, derived/, ...).
# Steps, each logged to OUT_DIR/<step>.log, a PASS / FAIL / INFO line per step in OUT_DIR/summary.txt:
#   1. open:      manifest_dump --check --profile mac (the manifest against the folder: every part present at its size,
#                 SHA=1 also every sha256, which reads the whole store once), and the engine cfg it resolves
#   2. derive:    every derived[] entry of the manifest the folder does not ship and the engine has not made yet:
#                 resident_q8 (ms_derive resident), mtp_q8 (ms_derive mtp, the draft head's file), router.<id>.q8
#                 (ms_derive router) for each router set the folder holds; resident_q4 (phone-small only) and
#                 embeddings (shipped) are reported, not made
#   3. prefill:   tests/prefill_check.sh on the real weights (1,100 ids: the batched prompt path equal to single
#                 steps, bit for bit: logits, recurrent and conv state, KV, the greedy continuation)
#   4. generate:  one chat prompt (the release's template, thinking off), 200 tokens greedy, exact mode, with the
#                 manifest's default routers naming and with --routers none; both texts printed (read them: they must
#                 be sensible English answering the prompt) and the two id lists compared (exact mode: identical)
#   5. exact:     the prompt and its 200 generated tokens teacher-forced at two cache sizes (CACHE_GB_SMALL, CACHE_GB):
#                 the logits identical bit for bit
# Env: BUILD (the build folder, default build/), PY (a python with tokenizers and jinja2, for python/run.py; default
# python3), CACHE_GB (default 4), CACHE_GB_SMALL (default 1), SHA=1 (hash every part in step 1), PROMPT (the chat prompt).
# Memory: the engine's resident weights (about 3 GB at 8 bits) + CACHE_GB of experts + the n-gram readers; keep
# CACHE_GB so that the whole process stays well inside free memory (the Mac must not swap).
# Exit 0 only when no step fails.
set -u
R=${0:A:h:h:h}
B=${BUILD:-$R/build}
PY=${PY:-python3}
M=${1:?usage: bench/q4/first_session.sh MODEL_DIR [OUT_DIR]}
M=${M:A}
O=${2:-${M:h}/q4_first_session}
mkdir -p $O
O=${O:A}
CG=${CACHE_GB:-4}
CGS=${CACHE_GB_SMALL:-1}
PROMPT=${PROMPT:-"Explain in a short paragraph why the sky is blue, then give one everyday example of the same effect."}
S=$O/summary.txt
: > $S
fail=0
say() { print -r -- "$1" | tee -a $S; }
step() { print -r -- "== $1 ($(date '+%H:%M:%S'))"; }
for b in dmeng dmserve ms_derive manifest_dump; do
  [ -x $B/$b ] || { say "FAIL  setup: $B/$b missing (configure and build first, or set BUILD)"; exit 1; }
done
[ -f $M/moved-store.json ] || { say "FAIL  setup: no moved-store.json in $M"; exit 1; }
FAM=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('family'))" $M/moved-store.json)
[ "$FAM" = qwen4_moe ] || say "INFO  setup: the folder's family is $FAM (this script is written for qwen4_moe)"
say "INFO  setup: $M, family $FAM, build $B, cache $CG GB (small $CGS GB), $(sysctl -n hw.memsize 2>/dev/null | awk '{printf "%.0f GB memory", $1/2^30}'), commit $(git -C $R rev-parse --short HEAD 2>/dev/null)"

# ---------------------------------------------------------------------------------------------------- 1. open
step "1. open: manifest_dump --check"
$B/manifest_dump $M --check ${SHA:+--sha} --profile mac > $O/open.log 2>&1
r=$?
$B/manifest_dump $M >> $O/open.log 2>&1
if [ $r = 0 ]; then say "PASS  1 manifest_dump --check${SHA:+ --sha} --profile mac (see $O/open.log)"
else say "FAIL  1 manifest_dump --check (rc $r): $(grep -v '^ *$' $O/open.log | head -5 | tr '\n' ' ')"; fail=1; fi

# ---------------------------------------------------------------------------------------------------- 2. derive
step "2. derive what is missing"
: > $O/derive.log
python3 - $M > $O/derive.todo <<'PY'
import json, os, sys
D = sys.argv[1]
m = json.load(open(os.path.join(D, "moved-store.json")))
sha = {p["path"]: p.get("sha256") for p in m["parts"]}
cache = os.path.join(D, ".dmeng")
for d in m.get("derived", []):
    src = sha.get((d.get("from") or [""])[0]) or ""
    name = f"{d['id']}.{d['engine_format']}.{src[:12]}.bin"
    have = [p for p in ([os.path.join(D, d["path"])] if d.get("path") else []) + [os.path.join(D, "derived", name), os.path.join(cache, name)]
            if os.path.exists(p)]
    print(d["id"], "have" if have else "missing", have[0] if have else name)
PY
while read id st where; do
  if [ $st = have ]; then say "INFO  2 $id: present ($where)"; continue; fi
  case $id in
    resident_q8) cmd=(resident $M) ;;
    mtp_q8) cmd=(mtp $M) ;;
    router.*.q8) rid=${id#router.}; cmd=(router $M ${rid%.q8}) ;;
    *) say "INFO  2 $id: not in the folder, not needed on the Mac (left out)"; continue ;;
  esac
  if $B/ms_derive ${cmd[@]} >> $O/derive.log 2>&1; then say "PASS  2 $id: made (ms_derive ${cmd[1]})"
  else say "FAIL  2 $id: ms_derive ${cmd[@]} failed (see $O/derive.log)"; fail=1; fi
done < $O/derive.todo

# ---------------------------------------------------------------------------------------------------- 3. prefill
step "3. the prefill check on the real weights"
DMSERVE_BIN=$B/dmserve zsh $R/tests/prefill_check.sh $M --cache-gb $CG > $O/prefill.log 2>&1
r=$?
if [ $r = 0 ]; then say "PASS  3 prefill check: $(tail -2 $O/prefill.log | head -1 | cut -c1-200)"
else say "FAIL  3 prefill check (rc $r): $(tail -3 $O/prefill.log | tr '\n' ' ' | cut -c1-400)"; fail=1; fi

# ---------------------------------------------------------------------------------------------------- 4. generate
step "4. 200 tokens greedy from a chat prompt, with and without routers"
NR=$(python3 -c "import json, sys; print(sum(1 for r in json.load(open(sys.argv[1]))['routers'] if r.get('default')))" $M/moved-store.json)
[ $NR = 0 ] && say "INFO  4 the folder holds no router set: both runs name nothing (the comparison is then of two plain runs)"
for v in routers none; do
  extra=(); [ $v = none ] && extra=(--routers none)
  $PY $R/python/run.py --model $M --bin $B/dmeng --chat --reasoning-effort none --prompt "$PROMPT" --n 200 \
    --profile mac --mode exact --cache-gb $CG ${extra[@]} --out $O/gen_$v > $O/gen_$v.log 2>&1
  r=$?
  if [ $r != 0 ]; then say "FAIL  4 generation ($v, rc $r): $(tail -3 $O/gen_$v.log | tr '\n' ' ' | cut -c1-400)"; fail=1; continue; fi
  python3 - $O/gen_$v.json $v <<'PY' | tee -a $S
import json, sys
j = json.load(open(sys.argv[1]))
print(f"INFO  4 generation, {'the default routers naming' if sys.argv[2] == 'routers' else '--routers none'}: {j.get('decode_steps')} steps, "
      f"routers '{j.get('resolved', {}).get('routers')}', the text:")
print("------\n" + j["text"].strip() + "\n------")
PY
done
if [ -f $O/gen_routers.ids ] && [ -f $O/gen_none.ids ]; then
  if cmp -s $O/gen_routers.ids $O/gen_none.ids; then say "PASS  4 the generated ids with and without routers are identical (exact mode)"
  else say "FAIL  4 the generated ids differ with and without routers (exact mode must not depend on them)"; fail=1; fi
fi

# ---------------------------------------------------------------------------------------------------- 5. exact
step "5. exact mode at two cache sizes"
if [ -f $O/gen_routers.ids ]; then
  $PY $R/python/run.py --model $M --bin $B/dmeng --chat --reasoning-effort none --prompt "$PROMPT" --prompt-ids-only > $O/prompt.ids 2> $O/exact.log
  python3 -c "import sys; a, b = (open(f).read().strip().strip(',') for f in sys.argv[1:3]); print(a + ',' + b)" $O/prompt.ids $O/gen_routers.ids > $O/teacher.ids
  ok=1
  for g in $CGS $CG; do
    $B/dmeng --model $M --profile mac --mode exact --cache-gb $g --teacher $O/teacher.ids --dump-logits $O/logits_$g.f32 > $O/exact_$g.json 2>> $O/exact.log || ok=0
  done
  n=$(tr ',' '\n' < $O/teacher.ids | grep -c .)
  if [ $ok = 1 ] && cmp -s $O/logits_$CGS.f32 $O/logits_$CG.f32; then
    say "PASS  5 teacher-forced logits over $n positions identical bit for bit at $CGS GB and $CG GB ($(python3 -c "import json, sys; print(', '.join(f\"{g} GB: reads {json.load(open(f))['reads']}\" for g, f in zip(sys.argv[1::2], sys.argv[2::2])))" $CGS $O/exact_$CGS.json $CG $O/exact_$CG.json 2>/dev/null))"
  else say "FAIL  5 exact mode: the logits at $CGS GB and $CG GB differ, or a run failed (see $O/exact.log)"; fail=1; fi
else
  say "FAIL  5 skipped: no generated ids from step 4"; fail=1
fi
rm -f $O/logits_*.f32
say "FIRST SESSION $([ $fail = 0 ] && echo PASSED || echo FAILED)  ($S)"
exit $fail
