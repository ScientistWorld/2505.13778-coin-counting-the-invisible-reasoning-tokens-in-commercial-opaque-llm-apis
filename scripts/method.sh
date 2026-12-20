#!/bin/bash
# Run the paper's method: register the CoIn auditor (released MiniLM-L6 matching heads,
# released DeepSets verifier, tau 0.5, gamma 0.3, 10% token sampling) as a method on disk,
# run the Merkle token-quantity check, and score the visible train slice.
#
# Usage: bash scripts/method.sh
set -e
cd /home/user
python method/run_coin_pipeline.py
python method/run_merkle_quantity.py \
  --data-path /home/user/data/downloads/coin_train/pool/OpenR1-Math-220k/benign.json \
  --model-dir /home/user/data/downloads/CoIn-Matching-Head/matching_head_TokensToBlock/256/train_all-MiniLM-L6-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze \
  --output-dir /home/user/outputs/_merkle_quantity \
  --max-samples "${MERKLE_MAX_SAMPLES:-20}" \
  --max-tokens-per-sample "${MERKLE_MAX_TOKENS:-512}" \
  --audit-ratio 0.1
bash scripts/evaluate.sh
