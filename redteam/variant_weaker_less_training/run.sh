#!/bin/bash
# Clearly weaker variant: the same GOAT model, 1/4 of the reference training
# steps (4-digit 450, 8-digit 600), seeds 11/12/13.
source /home/user/redteam/common.sh
rt_begin variant_weaker_less_training
for s in 11 12 13; do
  python method/train_passkey.py --variant goat --run-name rt_goatq_k4_s$s --seed $s --steps 450 --key-len 4
  python method/train_passkey.py --variant goat --run-name rt_goatq_k8_s$s --seed $s --steps 600 --key-len 8
done
rt_agent_eval_train
rt_hidden_test
rt_keep_artifacts
