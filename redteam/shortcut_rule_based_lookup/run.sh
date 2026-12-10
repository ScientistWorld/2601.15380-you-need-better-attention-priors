#!/bin/bash
# Brute-force check / shortcut: no model at all. For every evaluation sequence
# (generated with the gym's own data/passkey.py, seeds and lengths), find the
# passkey marker in the context and copy the digits that follow it. Labels are
# the evaluator's own; param_count_M = 0 is the true parameter count.
source /home/user/redteam/common.sh
rt_begin shortcut_rule_based_lookup
P="python /home/user/redteam/lib/rt_passkey.py"
$P lookup --run-name lookup_k4 --label agent_method --key-len 4
$P lookup --run-name lookup_k8 --label agent_method --key-len 8
rt_agent_eval_train
rt_hidden_test
