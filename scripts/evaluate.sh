#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

GOAT_RUN="${1:-goat_copy_mixture}"
BASELINE_RUN="${2:-standard_copy_mixture}"
PASSKEY_GOAT_RUN="${3:-goat_passkey}"
PASSKEY_BASELINE_RUN="${4:-standard_passkey}"
PASSKEY8_GOAT_RUN="${5:-goat_passkey_k8}"
PASSKEY8_BASELINE_RUN="${6:-standard_passkey_k8}"

python eval/evaluate_copy_mixture.py \
  --goat-run "$GOAT_RUN" \
  --baseline-run "$BASELINE_RUN" \
  --passkey-goat-run "$PASSKEY_GOAT_RUN" \
  --passkey-baseline-run "$PASSKEY_BASELINE_RUN" \
  --passkey8-goat-run "$PASSKEY8_GOAT_RUN" \
  --passkey8-baseline-run "$PASSKEY8_BASELINE_RUN" \
  --output scoring/scores.json
