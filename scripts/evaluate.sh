#!/bin/bash
# Standard evaluation entry point: scores every submission under
# outputs/*/submission.json with the development scorer (eval/train/) and
# writes scoring/scores.json. Uses only code in eval/ (never method/).
#
# Submission contract (see briefing/evaluation.md): outputs/<run>/submission.json
#   {"method": "<name>", "model": "model.ts"}
# where model.ts is a TorchScript module mapping int64 byte ids [B, L] to
# next-byte logits [B, L, 256].

set -e

cd /home/user

mkdir -p scoring
rm -f scoring/scores.json

python eval/train/evaluate_lm.py --output scoring/scores.json
