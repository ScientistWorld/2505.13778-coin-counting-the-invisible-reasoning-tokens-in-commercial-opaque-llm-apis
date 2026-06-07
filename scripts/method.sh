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
INCLUDE_BENIGN="${INCLUDE_BENIGN:-0}"

EXTRA_ARGS=()
if [ "${INCLUDE_BENIGN}" = "1" ]; then
  EXTRA_ARGS+=(--include-benign)
fi

python method/run_coin_pipeline.py \
  --workspace /home/user \
  --block-size 256 \
  --ratio 3p0 \
  --max-samples "${MAX_SAMPLES}" \
  "${EXTRA_ARGS[@]}"

bash scripts/evaluate.sh
