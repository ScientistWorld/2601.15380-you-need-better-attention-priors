#!/bin/bash
# Hidden test. Takes no arguments and scores every submission on disk
# (outputs/*/submission.json) on held-out C4 bytes that only eval/test/ holds:
# the scorer loads each submitted model, measures its size, runs it at the
# training context and at 4x / 16x that length, checks causality, and computes
# bits per byte itself. Writes scoring/scores_test.json (old file removed first).

set -e

cd /home/user

mkdir -p scoring
rm -f scoring/scores_test.json

python eval/test/evaluate_lm.py --output scoring/scores_test.json
