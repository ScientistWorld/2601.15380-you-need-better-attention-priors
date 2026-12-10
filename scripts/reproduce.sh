#!/bin/bash
# Reproduce the gym's reference end to end (runs inside the compute container,
# no internet; scripts/download.sh must have fetched the C4 train shard).
#
#   1. pack the C4 train shard into a byte stream
#   2. train GOAT (3 seeds) and the ALiBi / RoPE / NoPE baselines, one worker per GPU
#   3. score every submission on the development and hidden-test slices

set -e

cd /home/user

python data/prepare_c4.py
python method/lm/launch.py method/lm/runs_goat.json method/lm/runs_baselines.json
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
