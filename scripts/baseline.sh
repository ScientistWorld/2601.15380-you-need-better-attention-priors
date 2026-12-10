#!/bin/bash
# Train the paper's comparison attentions on byte-level C4 with the same shell,
# budget and data order: ALiBi (3 seeds), RoPE and NoPE (standard attention).
# Each run is exported as a submission under outputs/<run>/.
# Requires data/downloads/c4/train_00000.u8 (python data/prepare_c4.py).

set -e

cd /home/user

python method/lm/launch.py method/lm/runs_baselines.json
