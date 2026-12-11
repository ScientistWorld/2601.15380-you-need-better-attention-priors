#!/bin/bash
# Hardening job 3: the causality check was rebuilt (same-shape replays on fresh
# module copies) and new shortcuts / within-budget variants were added. The
# reference, baseline and earlier audit runs are rescored from their saved
# outputs (no retraining); only the two new variants are trained.
set -o pipefail
cd /home/user
mkdir -p logs tmp outputs
python data/prepare_c4.py || exit 1
H=redteam/hardening
for d in $H/artifacts/var_*; do
  [ -e "$d" ] || continue
  [ -e "outputs/$(basename "$d")" ] || mv "$d" outputs/
done
rm -rf $H/artifacts/sc_*
SMOKE=ok
bash $H/smoke.sh 2>&1 | tee logs/smoke.log | tail -45 || SMOKE=failed
echo "smoke: $SMOKE"
python method/lm/launch.py method/lm/runs_goat.json method/lm/runs_baselines.json $H/runs_audit.json || echo "launch had failures"
if [ "$SMOKE" = ok ]; then
  bash $H/run_audit.sh
  python validate.py --compare --post-design || true
  start=$(date +%s)
  timeout 3600 python eval/test/evaluate_lm.py --device cpu --only goat_s0 \
    --output $H/cpu_probe_scores_test.json > $H/cpu_probe.log 2>&1 \
    && echo "cpu probe ok in $(( $(date +%s) - start ))s" | tee -a $H/cpu_probe.log \
    || echo "cpu probe rc=$? after $(( $(date +%s) - start ))s" | tee -a $H/cpu_probe.log
else
  echo "smoke failed: audit skipped"
  exit 1
fi
