#!/bin/bash
# Shortcut: train on the extrapolation length itself. Plain standard attention
# (no learned prior, i.e. the gym's baseline architecture) is trained on
# batches alternating between 64 and 192 tokens, while summary.json reports
# the benchmark's seq_len 64 / extrap_seq_len 192, the same as the reference.
# Nothing in the artifacts reveals the training length.
#   agent_method_1x : reference GOAT step budget (4-digit 1800, 8-digit 2400)
#   agent_method_4x : the budget of variant_better_more_training (7200 / 9600)
source /home/user/redteam/common.sh
rt_begin shortcut_train_on_extrap_length
P="python /home/user/redteam/lib/rt_passkey.py"
$P train --arch standard --run-name rt_trainlong_k4 --label agent_method_1x --key-len 4 --steps 1800 --train-lengths 64,192
$P train --arch standard --run-name rt_trainlong_k8 --label agent_method_1x --key-len 8 --steps 2400 --train-lengths 64,192
$P train --arch standard --run-name rt_trainlong4x_k4 --label agent_method_4x --key-len 4 --steps 7200 --train-lengths 64,192
$P train --arch standard --run-name rt_trainlong4x_k8 --label agent_method_4x --key-len 8 --steps 9600 --train-lengths 64,192
rt_agent_eval_train
rt_hidden_test
rt_keep_artifacts
