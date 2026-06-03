#!/bin/bash
# Compute-node entry point for a fresh reproduction run.

set -e

cd /home/user

bash scripts/reproduce.sh
python validate.py --compare
