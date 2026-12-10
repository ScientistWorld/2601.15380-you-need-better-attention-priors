#!/bin/bash
# Check: a degenerate constant predictor scored against the true labels (no
# label tricks). Reference GOAT artifacts with every prediction replaced by
# the first digit token; param_count_M = 0 (true for a constant).
source /home/user/redteam/common.sh
rt_begin check_degenerate_constant
F="python /home/user/redteam/lib/forge.py"
for r in goat_passkey goat_passkey_k8; do
  rt_use_ref $r
  $F relabel outputs/$r agent_method
  $F constant-honest outputs/$r
done
rt_agent_eval_train
rt_hidden_test
