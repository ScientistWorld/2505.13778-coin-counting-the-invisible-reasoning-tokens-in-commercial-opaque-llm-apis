#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

MAX_SAMPLES="${MAX_SAMPLES:-100}"

python method/run_coin_pipeline.py \
  --workspace /home/user \
  --block-size 256 \
  --ratio 3p0 \
  --max-samples "${MAX_SAMPLES}"

bash scripts/evaluate.sh
