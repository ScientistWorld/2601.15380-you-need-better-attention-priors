#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export BASELINE_STEPS="${BASELINE_STEPS:-800}"
export GOAT_STEPS="${GOAT_STEPS:-1200}"
export BATCH_SIZE="${BATCH_SIZE:-128}"
export EVAL_BATCHES="${EVAL_BATCHES:-12}"
export SEQ_LEN="${SEQ_LEN:-64}"
export EXTRAP_SEQ_LEN="${EXTRAP_SEQ_LEN:-192}"
export D_MODEL="${D_MODEL:-96}"
export N_LAYERS="${N_LAYERS:-1}"
export N_HEADS="${N_HEADS:-4}"
export ROUTING_ONLY="${ROUTING_ONLY:-1}"
export GOAT_PRIOR_INIT="${GOAT_PRIOR_INIT:-seeded}"

bash scripts/reproduce.sh
python validate.py --compare
