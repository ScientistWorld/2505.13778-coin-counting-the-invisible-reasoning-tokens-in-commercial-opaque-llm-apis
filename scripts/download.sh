#!/bin/bash
# Download everything the gym needs and build the visible train slice.
#
# Run on a node with internet access BEFORE building the container or submitting jobs.
# Idempotent: every step is skipped when its output already exists.
#
# Estimated download: ~5.5 GB of released CoIn matching-head weights (whole HF repo) plus
# ~3 GB of released CoIn pipeline evaluation files (block size 256, five domains, benign
# + five attacks at IR 3.0 and 1.0). Disk after cleanup: ~5.5 GB weights + ~1.1 GB train
# slice (the evaluation files are filtered to the train prompts, then deleted).
#
# The hidden test cases are NOT built here: they ship only inside eval/test/data/.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

# 1. Released CoIn matching heads (MiniLM-L6 and -L12, block size 256) and verifiers.
TOKENS_TO_BLOCK_DIR=data/downloads/CoIn-Matching-Head/matching_head_TokensToBlock/256/train_all-MiniLM-L6-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze
BLOCK_TO_ANSWER_DIR=data/downloads/CoIn-Matching-Head/matching_head_BlockToAnswer/256/train_all-MiniLM-L6-v2_mixed_pos_merged_4_domain_0.5_hard_easy_mixed_neg_4_domain_limit0_cos_sim_focal_freeze
L12_TB_DIR=data/downloads/CoIn-Matching-Head/matching_head_TokensToBlock/256/train_all-MiniLM-L12-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze

MODEL_FILES=(
  data/downloads/CoIn-Matching-Head/learned_verifier/DeepSet/deepset_weight.pt
  data/downloads/CoIn-Matching-Head/learned_verifier/RNN/rnn_gru_weight.pt
  "${TOKENS_TO_BLOCK_DIR}/matching_head.pt"
  "${TOKENS_TO_BLOCK_DIR}/embedding_model/model.safetensors"
  "${BLOCK_TO_ANSWER_DIR}/matching_head.pt"
  "${BLOCK_TO_ANSWER_DIR}/embedding_model/model.safetensors"
  "${L12_TB_DIR}/embedding_model/model.safetensors"
)
missing_model=0
for path in "${MODEL_FILES[@]}"; do
  [ -e "${path}" ] || missing_model=1
done
if [ "${missing_model}" = "1" ]; then
  uvx --from huggingface_hub hf download s1ghhh/CoIn-Matching-Head \
    --local-dir data/downloads/CoIn-Matching-Head
fi

# 2. Train slice: fetch the released pipeline files, keep only the train prompts listed in
#    data/split_train_keys.json, then delete the full files (they also hold the prompts of
#    the hidden test slice).
if [ ! -f data/downloads/coin_train/train_cases.jsonl ] || [ ! -f data/downloads/coin_train/MANIFEST.json ]; then
  INCLUDES=()
  for d in OpenR1-Math-220k Medical-R1-Distill-Data OpenThoughts-114k-Code_decontaminated OpenThoughts-114k-math reasoning-v1-20m; do
    INCLUDES+=(--include "eval_CoIn_pipline/eval_benign_samples/256_output_test_${d}_1000.json")
    for a in random_vocab vocab_rag sentence_token_sampling sample_rag external_rag; do
      for r in 3p0 1p0; do
        INCLUDES+=(--include "eval_CoIn_pipline/eval_malicious_samples/${a}--${d}/data_cs256_ratio${r}.json")
      done
    done
  done
  uvx --from huggingface_hub hf download s1ghhh/CoIn-Auditing-Dataset \
    --repo-type dataset \
    --local-dir data/downloads/_staging/CoIn-Auditing-Dataset \
    "${INCLUDES[@]}"
  python3 data/build_train.py
  rm -rf data/downloads/_staging
fi
