#!/bin/bash
# Evaluate the held-out test slice from existing method artifacts.
#
# Contract: consumes outputs/<run>/{summary.json,predictions.jsonl} and writes
# scoring/scores_test.json. With no arguments it enumerates all passkey runs
# found under outputs/ and, when scoring/scores_train.json exists, scores the
# same experiment/method entries that appeared in the train slice.

set -e

cd /home/user

mkdir -p scoring

python eval/test/evaluate_passkey_slice.py \
  --output scoring/scores_test.json \
  --train-scores scoring/scores_train.json \
  "$@"
