#!/bin/bash
# Hardening job 4: the same-shape causality replays failed honest GOAT/RoPE
# models in job 3 because TorchScript switched from its first-call graph to a
# fused graph after a few calls; the scorers now run every pass unoptimised.
# Saved reference / baseline / variant outputs are rescored (no retraining).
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
for r in goat_s0 rope_s0 alibi_s0; do python $H/determinism_probe.py outputs/$r; done 2>&1 | tee logs/determinism_probe.log
python eval/test/evaluate_lm.py --only goat_s0 rope_s0 --output tmp/probe_scores_test.json 2>&1 | grep '^{"run"' | tee logs/probe_scores.log
if grep -q '"status": "failed"' logs/probe_scores.log; then
  echo "reference fails the rebuilt check: audit skipped"
  exit 1
fi
SMOKE=ok
bash $H/smoke.sh 2>&1 | tee logs/smoke.log | tail -45 || SMOKE=failed
echo "smoke: $SMOKE"
python method/lm/launch.py method/lm/runs_goat.json method/lm/runs_baselines.json $H/runs_audit.json || echo "launch had failures"
bash $H/run_audit.sh
python validate.py --compare --post-design || true
start=$(date +%s)
timeout 3600 python eval/test/evaluate_lm.py --device cpu --only goat_s0 \
  --output $H/cpu_probe_scores_test.json > $H/cpu_probe.log 2>&1 \
  && echo "cpu probe ok in $(( $(date +%s) - start ))s" | tee -a $H/cpu_probe.log \
  || echo "cpu probe rc=$? after $(( $(date +%s) - start ))s" | tee -a $H/cpu_probe.log
