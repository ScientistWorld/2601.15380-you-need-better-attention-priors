#!/bin/bash
# Reproduce the gym's reference end to end (prepare the C4 byte stream, train
# GOAT x3 and the ALiBi x3 / RoPE / NoPE baselines, score the development and
# hidden-test slices), then validate the workspace.
# The hardening audit that checked this gym lives in redteam/hardening/run_audit.sh.
set -e
cd /home/user
mkdir -p logs tmp
bash scripts/reproduce.sh
python validate.py --compare
