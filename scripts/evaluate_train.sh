#!/bin/bash
# Evaluate the visible train slice from existing method artifacts.
#
# Contract: consumes outputs/<run>/{summary.json,predictions.jsonl} and writes
# scoring/scores_train.json. With no arguments it enumerates all passkey runs
# found under outputs/. If six run-name arguments are supplied, they follow the
# same positional contract as scripts/evaluate.sh.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate_passkey_slice.py \
  --output scoring/scores_train.json \
  "$@"
