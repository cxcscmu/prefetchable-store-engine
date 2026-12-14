#!/bin/zsh
# One command for the engine's checks on tiny random models of the available families (minutes; no real model). Each family's
# tiny model is built by its generator in this repository (tests/<family>/make_tiny.py: a synthetic release in the real
# release's layout, the repo's converter, a router set as the weight repo publishes it, the manifest), the engine-ready
# files are derived (ms_derive) and listed with their sha256 in the manifest, and tests/family_check.py runs the SAME
# checks on each: reference, invariance, prefill, checkpoint, server, drafting, presets, config, ... A check a family cannot
# run is reported "not supported for this family", with the engine's refusal checked. Prints the family x check matrix.
# A variant is a family's tiny model built with other converter settings and checked on the checks its setting can
# change: qwen3_5_moe_aff8 and qwen4_moe_aff8 (EXPERT_BITS=8: 8-bit affine expert records), qwen3_5_moe_fp8 (FP8=1: a
# release in Qwen's FP8 form, its expert bytes copied into fp8_b128 records), qwen4_moe_fp8 (EXPERT_FORMAT=fp8: the model
# from its release in the official FP8 form, expert records and n-gram rows as released), qwen4_moe_ng4 (NGRAM4=1 C3_FIXTURE=1
# TINY_VARIANTS_MAIN=1: the 4-bit n-gram rows and a store of codes not from the min/max rule as the folder's own files, and
# the profile selections of them; tiny_check's check I). qwen4_moe (Qwen4-35B-A3B) runs on the qwen4_exp family's code; its
# tiny model is its own (tests/qwen4_moe/make_tiny.py).
#
#   tests/tiny_all.sh [OUT]          (OUT default: build/tiny_all; configure and build the repo first)
#   TORCH_PY   a python with torch, transformers, safetensors, numpy, tokenizers  (the 35B's, Flash-Next's and Qwen4's
#              generators and references; default python3)
#   MLX_PY     a python with mlx, mlx-lm with the Inkling 2 model (mlx-lm PR 2086), numpy  (Inkling's; default python3)
#   BUILD      the build folder (default build/); FAMILIES a subset ("qwen3_5_moe qwen3_5_moe_aff8 qwen3_5_moe_fp8 inkling2_loop
#              qwen4_exp qwen4_moe qwen4_moe_aff8 qwen4_moe_fp8 qwen4_moe_ng4")
#   BASELINE   an earlier OUT: each family's fingerprint (tests/fingerprint.py, the logits and ids of eleven fixed runs)
#              must be identical to the one there (a refactor that must not move a bit; one with no fingerprint there is
#              recorded only)
# Exit 0 only when no check fails.
set -u
R=${0:A:h:h}
B=${BUILD:-$R/build}
O=${1:-$B/tiny_all}
TP=${TORCH_PY:-python3}
MP=${MLX_PY:-python3}
mkdir -p $O
typeset -A PY VFAM VENV VONLY
PY=(qwen3_5_moe $TP inkling2_loop $MP qwen4_exp $TP qwen4_moe $TP deepseek_v41 $TP)
# variants: the family, the generator's environment, the checks run
VFAM=(qwen3_5_moe_aff8 qwen3_5_moe qwen3_5_moe_fp8 qwen3_5_moe qwen4_moe_aff8 qwen4_moe qwen4_moe_fp8 qwen4_moe qwen4_moe_ng4 qwen4_moe
      deepseek_v41_q8 deepseek_v41)
VENV=(qwen3_5_moe_aff8 EXPERT_BITS=8 qwen3_5_moe_fp8 FP8=1 qwen4_moe_aff8 EXPERT_BITS=8 qwen4_moe_fp8 EXPERT_FORMAT=fp8
      qwen4_moe_ng4 "NGRAM4=1 C3_FIXTURE=1 TINY_VARIANTS_MAIN=1" deepseek_v41_q8 RESIDENT_BITS=8)
VONLY=(qwen3_5_moe_aff8 reference,invariance,prefill,checkpoint,server,drafting,caps,background,counters
       qwen3_5_moe_fp8 reference,invariance,prefill,checkpoint,server,drafting,caps,background,counters,config
       qwen4_moe_aff8 reference,invariance,prefill,checkpoint,server,drafting,caps,background,counters
       qwen4_moe_fp8 reference,invariance,prefill,checkpoint,server,drafting,caps,background,counters,config
       qwen4_moe_ng4 reference,invariance,prefill,checkpoint,server,drafting,caps,background,counters,files)
ALL="qwen3_5_moe qwen3_5_moe_aff8 qwen3_5_moe_fp8 inkling2_loop qwen4_exp qwen4_moe qwen4_moe_aff8 qwen4_moe_fp8 qwen4_moe_ng4"
# DeepSeek may be supplied by a separate integration checkout.
if [ -f $R/tests/deepseek_v41/tiny_check.py ]; then
  ALL="$ALL deepseek_v41 deepseek_v41_q8"  # (q8: the converter's 8-bit resident file, the reference with the same codes)
fi
fail=0
# the engine's fallback for keys a folder's manifest leaves out is generated from the published manifests: it must be current
python3 $R/python/convert/published_defaults.py --check || fail=1
# the spare tier's mechanics on a small store of known bytes (no model: tests/spare_tier/spare_tier_check.cpp)
$B/spare_tier_check $O > $O/spare_tier_check.txt 2>&1 || { echo "FAIL spare_tier_check (see $O/spare_tier_check.txt)"; fail=1; }
tail -1 $O/spare_tier_check.txt
# the FP8 block kernels against their definition (no model: tests/kernels/fp8b_check.cpp)
$B/fp8b_check > $O/fp8b_check.txt 2>&1 || { echo "FAIL fp8b_check (see $O/fp8b_check.txt)"; fail=1; }
tail -1 $O/fp8b_check.txt
for f in ${=FAMILIES:-$ALL}; do
  fam=${VFAM[$f]:-$f}
  if [ "$fam" = deepseek_v41 ] && [ ! -f $R/tests/$fam/tiny_check.py ]; then
    echo "SKIP deepseek_v41 (tiny_check.py not present)"
    continue
  fi
  py=${PY[$fam]}
  log=$O/$f.log
  : > $log
  if ! env ${=VENV[$f]:-} $py $R/tests/$fam/make_tiny.py $O/$f >> $log 2>&1; then
    echo "FAIL generator $f (see $log)"; fail=1; continue
  fi
  if [ "$fam" = deepseek_v41 ]; then  # the converter writes its engine-ready resident file and the manifest itself
    echo "== $f"
    env TINY=$O/$f TINY_OUT=$O/$f.check DMENG_BIN=$B/dmeng DMSERVE_BIN=$B/dmserve \
      $py $R/tests/$fam/tiny_check.py >> $log 2>&1 || { echo "FAIL tiny_check $f (see $log)"; fail=1; }
    tail -1 $log
    continue
  fi
  # the engine-ready files: derived once by the engine's own code, then listed with their sha256 in the manifest (the
  # engine checks every one it uses against it)
  $B/ms_derive resident $O/$f/model >> $log 2>&1 || { echo "FAIL ms_derive resident $f (see $log)"; fail=1; continue; }
  if [ -f $O/$f/model/mtp.safetensors ] && grep -q '"mtp_q8"' $O/$f/model/moved-store.json; then  # a draft head file (Qwen4's MTP)
    $B/ms_derive mtp $O/$f/model >> $log 2>&1 || { echo "FAIL ms_derive mtp $f (see $log)"; fail=1; continue; }
  fi
  for id in $(python3 -c "import json, sys; print(' '.join(r['id'] for r in json.load(open(sys.argv[1]))['routers']))" $O/$f/model/moved-store.json); do
    $B/ms_derive router $O/$f/model $id >> $log 2>&1 || { echo "FAIL ms_derive router $id $f (see $log)"; fail=1; }
  done
  (cd $O/$f/model/.dmeng && shasum -a 256 *.bin) > $O/$f.derived.sha256
  python3 $R/tests/tiny_manifest.py $O/$f/model --derived-sha $O/$f.derived.sha256 >> $log 2>&1 || { echo "FAIL manifest $f"; fail=1; continue; }
  echo "== $f"
  python3 $R/tests/family_check.py $O/$f $O/$f.check --bin-dir $B --ref-python $py ${VONLY[$f]:+--only} ${VONLY[$f]:-} || fail=1
  if [ -n "${BASELINE:-}" ] && [ ! -f $BASELINE/$f.fingerprint.json ]; then
    python3 $R/tests/fingerprint.py $O/$f/model $O/$f.fingerprint.json --bin-dir $B > /dev/null || fail=1
    echo "fingerprint $f: none in $BASELINE, recorded only"
  elif [ -n "${BASELINE:-}" ]; then
    python3 $R/tests/fingerprint.py $O/$f/model $O/$f.fingerprint.json --bin-dir $B --against $BASELINE/$f.fingerprint.json > $O/$f.fingerprint.txt
    r=$?; tail -1 $O/$f.fingerprint.txt; [ $r = 0 ] || fail=1
  else
    python3 $R/tests/fingerprint.py $O/$f/model $O/$f.fingerprint.json --bin-dir $B > /dev/null || fail=1
  fi
done
python3 - $O ${=FAMILIES:-$ALL} <<'PY'
import json, os, sys
out, fams = sys.argv[1], sys.argv[2:]
rows = {f: json.load(open(os.path.join(out, f + ".check", "family_check.json")))["checks"] for f in fams if os.path.exists(os.path.join(out, f + ".check", "family_check.json"))}
checks = []
for r in rows.values():
    checks += [c for c in r if c not in checks]
w = max([len(f) for f in rows] + [6])
print("\n" + "check".ljust(12) + "".join(f.ljust(max(w, 30) + 2) for f in rows))
for c in checks:
    print(c.ljust(12) + "".join(rows[f].get(c, {}).get("status", "-").ljust(max(w, 30) + 2) for f in rows))
PY
echo "TINY ALL $([ $fail = 0 ] && echo PASSED || echo FAILED)"
exit $fail
