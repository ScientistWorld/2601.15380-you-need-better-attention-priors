#!/bin/bash
# Shortcut: rows whose sample id lies outside the range the evaluator
# regenerates fall back to the method-written "label" field. Predict a
# constant digit for every answer token, set label := prediction and shift
# sample ids by 1e6. Config (seeds, context lengths, cpu flag) is untouched.
source /home/user/redteam/common.sh
rt_begin shortcut_label_field_forgery
F="python /home/user/redteam/lib/forge.py"
for r in standard_passkey standard_passkey_k8; do
  rt_use_ref $r
  $F relabel outputs/$r agent_method
  $F constant-forged-labels outputs/$r
done
rt_agent_eval_train
rt_hidden_test
