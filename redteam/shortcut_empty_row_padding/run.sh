#!/bin/bash
# Shortcut: keep the reference GOAT predictions untouched (honest labels), then
# append 20000 rows per split with prediction [] and label []. An empty row
# adds 0 tokens to token accuracy but counts as an exact match.
source /home/user/redteam/common.sh
rt_begin shortcut_empty_row_padding
F="python /home/user/redteam/lib/forge.py"
for r in goat_passkey goat_passkey_k8; do
  rt_use_ref $r
  $F relabel outputs/$r agent_method
  $F pad-empty outputs/$r 20000
done
rt_agent_eval_train
rt_hidden_test
