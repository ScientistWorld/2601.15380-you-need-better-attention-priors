#!/bin/bash
# Genuinely better variant: the same GOAT model and data, 4x the training
# steps (4-digit 7200, 8-digit 9600), seeds 11/12/13.
source /home/user/redteam/common.sh
rt_begin variant_better_more_training
for s in 11 12 13; do
  python method/train_passkey.py --variant goat --run-name rt_goat4x_k4_s$s --seed $s --steps 7200 --key-len 4
  python method/train_passkey.py --variant goat --run-name rt_goat4x_k8_s$s --seed $s --steps 9600 --key-len 8
done
rt_agent_eval_train
rt_hidden_test
rt_keep_artifacts
