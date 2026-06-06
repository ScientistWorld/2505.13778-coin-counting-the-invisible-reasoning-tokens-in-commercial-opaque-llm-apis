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
# Estimated total download size: 5.5 GB for required model weights.
# Estimated disk usage after extraction: 6 GB required; the optional full
# CoIn-Auditing-Dataset mirror is about 30+ GB and may be fetched by users who
# want to train the heads from scratch.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/CoIn-Matching-Head/learned_verifier/DeepSet/deepset_weight.pt ]; then
  uvx --from huggingface_hub hf download s1ghhh/CoIn-Matching-Head \
    --local-dir data/downloads/CoIn-Matching-Head
fi

# The official repository already includes the compact OpenR1-Math end-to-end
# evaluation JSONs used by scripts/method.sh. To mirror the complete released
# training/evaluation dataset, uncomment the following guarded fetch.
# if [ ! -e data/downloads/CoIn-Auditing-Dataset/README.md ]; then
#   uvx --from huggingface_hub hf download s1ghhh/CoIn-Auditing-Dataset \
#     --repo-type dataset --local-dir data/downloads/CoIn-Auditing-Dataset
# fi
