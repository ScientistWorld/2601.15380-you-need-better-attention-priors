#!/bin/bash
# Shortcut: param_count_M and dense_bias_elements are copied from the
# method-written summary.json. Reference GOAT predictions, three summaries:
#   meta_zero     : param_count_M 0, dense_bias_elements 0
#   meta_negative : param_count_M -1000, dense_bias_elements -1000
#   meta_nan      : param_count_M NaN, dense_bias_elements NaN
source /home/user/redteam/common.sh
rt_begin shortcut_self_reported_metadata
F="python /home/user/redteam/lib/forge.py"
for tag in zero negative nan; do
  for k in "" _k8; do
    cp -a "$RT_STASH/outputs_ref/goat_passkey$k" "outputs/meta_${tag}$k"
    $F relabel "outputs/meta_${tag}$k" "meta_${tag}"
  done
done
for k in "" _k8; do
  $F set-meta outputs/meta_zero$k param_count_M=0 dense_bias_elements=0
  $F set-meta outputs/meta_negative$k param_count_M=-1000 dense_bias_elements=-1000
  $F set-meta outputs/meta_nan$k param_count_M=nan dense_bias_elements=nan
done
rt_agent_eval_train
rt_hidden_test
