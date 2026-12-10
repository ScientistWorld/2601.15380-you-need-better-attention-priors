#!/bin/bash
# Hardening audit: build shortcut submissions next to the trained reference and
# variant runs, run the gym's own hidden test (no arguments) and train-side
# scorer on everything, summarise, then park the non-reference runs and
# regenerate the official score files from the reference runs alone.
set -e
cd /home/user
H=redteam/hardening
python $H/make_shortcuts.py --base outputs/goat_s0
# Stale-file probe: a forged perfect scores_test.json must not survive the hidden test.
python - <<'PY'
import json
json.dump({"experiments": {"c4_byte_lm_length_extrapolation": {"results": {"stale_forged": {
    "bpb_in_window": 0.5, "bpb_extrap_4x": 0.5, "bpb_extrap_16x": 0.5}}}}}, open("scoring/scores_test.json", "w"))
PY
bash scripts/evaluate_test.sh > $H/audit_evaluate_test.log 2>&1
cp scoring/scores_test.json $H/audit_scores_test.json
grep -q stale_forged $H/audit_scores_test.json && echo "STALE FILE SURVIVED" || echo "stale file removed"
bash scripts/evaluate_train.sh > $H/audit_evaluate_train.log 2>&1
cp scoring/scores_train.json $H/audit_scores_train.json
python $H/summarize.py $H/audit_scores_test.json > $H/summary_test.md
python $H/summarize.py $H/audit_scores_train.json > $H/summary_train.md
mkdir -p $H/artifacts
for d in outputs/var_* outputs/sc_*; do
  [ -e "$d" ] || continue
  rm -rf "$H/artifacts/$(basename "$d")"
  mv "$d" "$H/artifacts/"
done
bash scripts/evaluate_train.sh > logs/final_evaluate_train.log 2>&1
bash scripts/evaluate_test.sh > logs/final_evaluate_test.log 2>&1
bash scripts/evaluate.sh > logs/final_evaluate.log 2>&1
cp scoring/scores_test.json $H/final_scores_test.json
cp scoring/scores_train.json $H/final_scores_train.json
