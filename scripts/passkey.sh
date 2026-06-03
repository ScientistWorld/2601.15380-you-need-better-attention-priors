#!/bin/bash
# Run the long-context passkey retrieval experiment.

set -e

cd /home/user

BASELINE_RUN="${1:-standard_passkey}"
GOAT_RUN="${2:-goat_passkey}"

python method/train_passkey.py \
  --variant standard \
  --run-name "$BASELINE_RUN" \
  --steps "${PASSKEY_BASELINE_STEPS:-1200}" \
  --batch-size "${PASSKEY_BATCH_SIZE:-128}" \
  --eval-batches "${PASSKEY_EVAL_BATCHES:-16}" \
  --seq-len "${PASSKEY_SEQ_LEN:-64}" \
  --extrap-seq-len "${PASSKEY_EXTRAP_SEQ_LEN:-192}" \
  --key-len "${PASSKEY_KEY_LEN:-4}" \
  --d-model "${PASSKEY_D_MODEL:-128}" \
  --n-layers "${PASSKEY_N_LAYERS:-2}" \
  --n-heads "${PASSKEY_N_HEADS:-4}"

python method/train_passkey.py \
  --variant goat \
  --run-name "$GOAT_RUN" \
  --steps "${PASSKEY_GOAT_STEPS:-1600}" \
  --batch-size "${PASSKEY_BATCH_SIZE:-128}" \
  --eval-batches "${PASSKEY_EVAL_BATCHES:-16}" \
  --seq-len "${PASSKEY_SEQ_LEN:-64}" \
  --extrap-seq-len "${PASSKEY_EXTRAP_SEQ_LEN:-192}" \
  --key-len "${PASSKEY_KEY_LEN:-4}" \
  --d-model "${PASSKEY_D_MODEL:-128}" \
  --n-layers "${PASSKEY_N_LAYERS:-2}" \
  --n-heads "${PASSKEY_N_HEADS:-4}" \
  --goat-prior-init "${PASSKEY_GOAT_PRIOR_INIT:-seeded}"
