#!/bin/bash
# Download all data needed for this environment (run on a node with internet
# BEFORE building the container or submitting compute jobs). Idempotent.
#
# Estimated total download size: 0.32 GB (C4-en train shard 00000, gzip JSON)
# Estimated disk usage after `python data/prepare_c4.py`: ~1.2 GB
#
# The development and hidden-test byte streams are small derived files that are
# committed under eval/train/data/ and eval/test/data/ (built from C4-en
# validation shards 00000 and 00001 by eval/{train,test}/build_*_set.py).

set -e

cd /home/user

C4_BASE="https://huggingface.co/datasets/allenai/c4/resolve/main/en"
mkdir -p data/downloads/c4

f=c4-train.00000-of-01024.json.gz
if [ ! -s "data/downloads/c4/$f" ]; then
  curl -L --fail --retry 3 -o "data/downloads/c4/$f.part" "$C4_BASE/$f"
  mv "data/downloads/c4/$f.part" "data/downloads/c4/$f"
fi
ls -la data/downloads/c4/
