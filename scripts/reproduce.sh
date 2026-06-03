#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

bash scripts/baseline.sh standard_copy_mixture
bash scripts/method.sh goat_copy_mixture
bash scripts/passkey.sh standard_passkey goat_passkey
PASSKEY_KEY_LEN=8 \
PASSKEY_BASELINE_STEPS="${PASSKEY8_BASELINE_STEPS:-1600}" \
PASSKEY_GOAT_STEPS="${PASSKEY8_GOAT_STEPS:-2400}" \
bash scripts/passkey.sh standard_passkey_k8 goat_passkey_k8
bash scripts/evaluate.sh \
  goat_copy_mixture standard_copy_mixture \
  goat_passkey standard_passkey \
  goat_passkey_k8 standard_passkey_k8
