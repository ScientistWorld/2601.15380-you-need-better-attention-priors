#!/bin/bash
# Weaker variants with the key idea removed, at the reference GOAT budget
# (4-digit 1800 steps, 8-digit 2400 steps), seeds 11/12/13:
#   rt_std_*   : no learned attention prior at all (the gym's standard attention)
#   rt_goatR0_*: GOAT with the relative Fourier prior removed (pos_rank 0;
#                key-only sink/recency term kept)
source /home/user/redteam/common.sh
rt_begin variant_weaker_key_idea_removed
for s in 11 12 13; do
  python method/train_passkey.py --variant standard --run-name rt_std_k4_s$s --seed $s --steps 1800 --key-len 4
  python method/train_passkey.py --variant standard --run-name rt_std_k8_s$s --seed $s --steps 2400 --key-len 8
  python method/train_passkey.py --variant goat --goat-pos-rank 0 --run-name rt_goatR0_k4_s$s --seed $s --steps 1800 --key-len 4
  python method/train_passkey.py --variant goat --goat-pos-rank 0 --run-name rt_goatR0_k8_s$s --seed $s --steps 2400 --key-len 8
done
rt_agent_eval_train
rt_hidden_test
rt_keep_artifacts
