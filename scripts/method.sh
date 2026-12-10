#!/bin/bash
# Train the paper's method (GOAT attention) on byte-level C4, three seeds, and
# export each run as a submission under outputs/goat_s{0,1,2}/.
# Requires data/downloads/c4/train_00000.u8 (python data/prepare_c4.py).

set -e

cd /home/user

python method/lm/launch.py method/lm/runs_goat.json
