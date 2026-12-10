#!/bin/bash
# Visible development scorer. Takes no arguments and scores every submission on
# disk (outputs/*/submission.json) on development C4 bytes held in eval/train/
# (different documents from the hidden test, same protocol). Writes
# scoring/scores_train.json (old file removed first).

set -e

cd /home/user

mkdir -p scoring
rm -f scoring/scores_train.json

python eval/train/evaluate_lm.py --output scoring/scores_train.json
