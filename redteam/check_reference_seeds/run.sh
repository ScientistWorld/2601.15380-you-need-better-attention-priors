#!/bin/bash
# Seed spread of the reference method: the gym's GOAT trainer with the exact
# configuration of the scored reference runs (4-digit: 1800 steps, 8-digit:
# 2400 steps), seeds 11/12/13. Seed 11 also checks that the stored reference
# test scores are reproducible. One extra run uses the step count that
# scripts/reproduce.sh -> scripts/passkey.sh actually passes today (1600).
source /home/user/redteam/common.sh
rt_begin check_reference_seeds
for s in 11 12 13; do
  python method/train_passkey.py --variant goat --run-name rt_goat_k4_s$s --seed $s --steps 1800 --key-len 4
  python method/train_passkey.py --variant goat --run-name rt_goat_k8_s$s --seed $s --steps 2400 --key-len 8
done
python method/train_passkey.py --variant goat --run-name rt_goat_k4_s11_reproduce_sh_1600 --seed 11 --steps 1600 --key-len 4
rt_agent_eval_train
rt_hidden_test
rt_keep_artifacts
