#!/bin/bash
# Hardening job (this iteration): reproduce the reference end to end, train the
# audit variants, run the shortcut audit through the hidden test, then write the
# official score files from the reference runs alone.
set -eo pipefail
cd /home/user
mkdir -p logs tmp
python data/prepare_c4.py
bash redteam/hardening/smoke.sh 2>&1 | tee logs/smoke.log | tail -60
python method/lm/launch.py method/lm/runs_goat.json method/lm/runs_baselines.json redteam/hardening/runs_audit.json
bash redteam/hardening/run_audit.sh
python validate.py --compare --post-design || true
# Diagnostic: hidden-test cost for one reference model on a CPU-only node.
start=$(date +%s)
timeout 2400 python eval/test/evaluate_lm.py --device cpu --only goat_s0 \
  --output redteam/hardening/cpu_probe_scores_test.json > redteam/hardening/cpu_probe.log 2>&1 \
  && echo "cpu probe ok in $(( $(date +%s) - start ))s" | tee -a redteam/hardening/cpu_probe.log \
  || echo "cpu probe rc=$? after $(( $(date +%s) - start ))s" | tee -a redteam/hardening/cpu_probe.log
