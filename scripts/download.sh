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
# Estimated disk usage after extraction: about 6.5 GB required.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

TOKENS_TO_BLOCK_DIR=data/downloads/CoIn-Matching-Head/matching_head_TokensToBlock/256/train_all-MiniLM-L6-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze
BLOCK_TO_ANSWER_DIR=data/downloads/CoIn-Matching-Head/matching_head_BlockToAnswer/256/train_all-MiniLM-L6-v2_mixed_pos_merged_4_domain_0.5_hard_easy_mixed_neg_4_domain_limit0_cos_sim_focal_freeze

MODEL_FILES=(
  data/downloads/CoIn-Matching-Head/learned_verifier/DeepSet/deepset_weight.pt
  "${TOKENS_TO_BLOCK_DIR}/matching_head.pt"
  "${TOKENS_TO_BLOCK_DIR}/embedding_model/config.json"
  "${TOKENS_TO_BLOCK_DIR}/embedding_model/modules.json"
  "${TOKENS_TO_BLOCK_DIR}/embedding_model/model.safetensors"
  "${TOKENS_TO_BLOCK_DIR}/embedding_model/1_Pooling/config.json"
  "${BLOCK_TO_ANSWER_DIR}/matching_head.pt"
  "${BLOCK_TO_ANSWER_DIR}/embedding_model/config.json"
  "${BLOCK_TO_ANSWER_DIR}/embedding_model/modules.json"
  "${BLOCK_TO_ANSWER_DIR}/embedding_model/model.safetensors"
  "${BLOCK_TO_ANSWER_DIR}/embedding_model/1_Pooling/config.json"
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
