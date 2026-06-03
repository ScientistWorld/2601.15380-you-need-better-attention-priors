#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

RUN_NAME="${1:-goat_copy_mixture}"

EXTRA_ARGS=()
if [ "${ROUTING_ONLY:-0}" = "1" ]; then
  EXTRA_ARGS+=(--routing-only)
fi

python method/train_copy_mixture.py \
  --variant goat \
  --run-name "$RUN_NAME" \
  --steps "${GOAT_STEPS:-1200}" \
  --batch-size "${BATCH_SIZE:-128}" \
  --eval-batches "${EVAL_BATCHES:-16}" \
  --seq-len "${SEQ_LEN:-64}" \
  --extrap-seq-len "${EXTRAP_SEQ_LEN:-192}" \
  --d-model "${D_MODEL:-96}" \
  --n-layers "${N_LAYERS:-2}" \
  --n-heads "${N_HEADS:-4}" \
  --goat-prior-init "${GOAT_PRIOR_INIT:-seeded}" \
  "${EXTRA_ARGS[@]}"
