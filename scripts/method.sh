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
INCLUDE_BENIGN="${INCLUDE_BENIGN:-1}"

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

python method/run_merkle_quantity.py \
  --data-path /home/user/data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline/eval_benign_samples/256_output_test_OpenR1-Math-220k_1000.json \
  --model-dir /home/user/data/downloads/CoIn-Matching-Head/matching_head_TokensToBlock/256/train_all-MiniLM-L6-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze \
  --max-samples "${MERKLE_MAX_SAMPLES:-20}" \
  --max-tokens-per-sample "${MERKLE_MAX_TOKENS:-512}" \
  --audit-ratio 0.1

bash scripts/evaluate.sh
