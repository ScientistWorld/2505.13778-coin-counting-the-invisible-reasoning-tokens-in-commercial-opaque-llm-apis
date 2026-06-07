#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: about 6 GB for required model weights plus
# OpenR1-Math CoIn pipeline evaluation JSONs.
# Estimated disk usage after extraction: about 6.5 GB required; the optional
# full CoIn-Auditing-Dataset mirror is 30+ GB and may be fetched by users who
# want to train the heads from scratch.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

MODEL_FILES=(
  data/downloads/CoIn-Matching-Head/learned_verifier/DeepSet/deepset_weight.pt
  data/downloads/CoIn-Matching-Head/matching_head_TokensToBlock/256/train_all-MiniLM-L6-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze/matching_head.pt
  data/downloads/CoIn-Matching-Head/matching_head_BlockToAnswer/256/train_all-MiniLM-L6-v2_mixed_pos_merged_4_domain_0.5_hard_easy_mixed_neg_4_domain_limit0_cos_sim_focal_freeze/matching_head.pt
)

missing_model=0
for path in "${MODEL_FILES[@]}"; do
  [ -e "${path}" ] || missing_model=1
done

if [ "${missing_model}" = "1" ]; then
  uvx --from huggingface_hub hf download s1ghhh/CoIn-Matching-Head \
    --local-dir data/downloads/CoIn-Matching-Head
fi

# Full released OpenR1-Math end-to-end CoIn evaluation files used by
# scripts/method.sh. These are a small subset of the full auditing dataset.
EVAL_FILES=(
  data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline/eval_benign_samples/256_output_test_OpenR1-Math-220k_1000.json
  data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline/eval_malicious_samples/random_vocab--OpenR1-Math-220k/data_cs256_ratio3p0.json
  data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline/eval_malicious_samples/vocab_rag--OpenR1-Math-220k/data_cs256_ratio3p0.json
  data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline/eval_malicious_samples/sentence_token_sampling--OpenR1-Math-220k/data_cs256_ratio3p0.json
  data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline/eval_malicious_samples/sample_rag--OpenR1-Math-220k/data_cs256_ratio3p0.json
  data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline/eval_malicious_samples/external_rag--OpenR1-Math-220k/data_cs256_ratio3p0.json
)

missing_eval=0
for path in "${EVAL_FILES[@]}"; do
  [ -e "${path}" ] || missing_eval=1
done

if [ "${missing_eval}" = "1" ]; then
  uvx --from huggingface_hub hf download s1ghhh/CoIn-Auditing-Dataset \
    --repo-type dataset \
    --local-dir data/downloads/CoIn-Auditing-Dataset \
    --include 'eval_CoIn_pipline/eval_benign_samples/256_output_test_OpenR1-Math-220k_1000.json' \
    --include 'eval_CoIn_pipline/eval_malicious_samples/random_vocab--OpenR1-Math-220k/data_cs256_ratio3p0.json' \
    --include 'eval_CoIn_pipline/eval_malicious_samples/vocab_rag--OpenR1-Math-220k/data_cs256_ratio3p0.json' \
    --include 'eval_CoIn_pipline/eval_malicious_samples/sentence_token_sampling--OpenR1-Math-220k/data_cs256_ratio3p0.json' \
    --include 'eval_CoIn_pipline/eval_malicious_samples/sample_rag--OpenR1-Math-220k/data_cs256_ratio3p0.json' \
    --include 'eval_CoIn_pipline/eval_malicious_samples/external_rag--OpenR1-Math-220k/data_cs256_ratio3p0.json'
fi

# To mirror the complete released training/evaluation dataset, uncomment the
# following guarded fetch.
# if [ ! -e data/downloads/CoIn-Auditing-Dataset/README.md ]; then
#   uvx --from huggingface_hub hf download s1ghhh/CoIn-Auditing-Dataset \
#     --repo-type dataset --local-dir data/downloads/CoIn-Auditing-Dataset
# fi
