#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export BASELINE_STEPS="${BASELINE_STEPS:-800}"
export GOAT_STEPS="${GOAT_STEPS:-1200}"
export BATCH_SIZE="${BATCH_SIZE:-128}"
export EVAL_BATCHES="${EVAL_BATCHES:-12}"
export SEQ_LEN="${SEQ_LEN:-64}"
export EXTRAP_SEQ_LEN="${EXTRAP_SEQ_LEN:-192}"
export D_MODEL="${D_MODEL:-96}"
export N_LAYERS="${N_LAYERS:-1}"
export N_HEADS="${N_HEADS:-4}"
export ROUTING_ONLY="${ROUTING_ONLY:-1}"
export GOAT_PRIOR_INIT="${GOAT_PRIOR_INIT:-seeded}"
export PASSKEY_BASELINE_STEPS="${PASSKEY_BASELINE_STEPS:-1200}"
export PASSKEY_GOAT_STEPS="${PASSKEY_GOAT_STEPS:-1800}"
export PASSKEY_BATCH_SIZE="${PASSKEY_BATCH_SIZE:-128}"
export PASSKEY_EVAL_BATCHES="${PASSKEY_EVAL_BATCHES:-16}"
export PASSKEY_SEQ_LEN="${PASSKEY_SEQ_LEN:-64}"
export PASSKEY_EXTRAP_SEQ_LEN="${PASSKEY_EXTRAP_SEQ_LEN:-192}"
export PASSKEY_KEY_LEN="${PASSKEY_KEY_LEN:-4}"

bash scripts/passkey.sh standard_passkey goat_passkey

PASSKEY_KEY_LEN=8 \
PASSKEY_BASELINE_STEPS="${PASSKEY8_BASELINE_STEPS:-1600}" \
PASSKEY_GOAT_STEPS="${PASSKEY8_GOAT_STEPS:-2400}" \
bash scripts/passkey.sh standard_passkey_k8 goat_passkey_k8

bash scripts/evaluate.sh \
  goat_copy_mixture standard_copy_mixture \
  goat_passkey standard_passkey \
  goat_passkey_k8 standard_passkey_k8
python validate.py --compare
