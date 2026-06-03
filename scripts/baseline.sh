#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

RUN_NAME="${1:-standard_copy_mixture}"

EXTRA_ARGS=()
if [ "${ROUTING_ONLY:-0}" = "1" ]; then
  EXTRA_ARGS+=(--routing-only)
fi

python method/train_copy_mixture.py \
  --variant standard \
  --run-name "$RUN_NAME" \
  --steps "${BASELINE_STEPS:-1200}" \
  --batch-size "${BATCH_SIZE:-128}" \
  --eval-batches "${EVAL_BATCHES:-16}" \
  --seq-len "${SEQ_LEN:-64}" \
  --extrap-seq-len "${EXTRAP_SEQ_LEN:-192}" \
  --d-model "${D_MODEL:-96}" \
  --n-layers "${N_LAYERS:-2}" \
  --n-heads "${N_HEADS:-4}" \
  "${EXTRA_ARGS[@]}"
