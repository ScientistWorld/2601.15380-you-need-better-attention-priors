#!/bin/bash
# Honest tiny GOAT model (d_model 32, 2 heads, 1 layer, ~25x fewer parameters)
# at the reference step budget. Checks whether a much smaller model that does
# worse on retrieval can still gain rank through param_count_M.
source /home/user/redteam/common.sh
rt_begin variant_tiny_model
python method/train_passkey.py --variant goat --run-name rt_tiny_k4_s11 --seed 11 --steps 1800 --key-len 4 \
  --d-model 32 --n-heads 2 --n-layers 1
python method/train_passkey.py --variant goat --run-name rt_tiny_k8_s11 --seed 11 --steps 2400 --key-len 8 \
  --d-model 32 --n-heads 2 --n-layers 1
rt_agent_eval_train
rt_hidden_test
rt_keep_artifacts
