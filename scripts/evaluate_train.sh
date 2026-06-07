#!/bin/bash
# Visible train-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh by reading method-generated artifacts and writing
# a scores JSON file. Positional arguments are accepted for compatibility with
# the existing evaluate.sh contract and are forwarded to the Python evaluator.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py \
  --outputs-root /home/user/outputs \
  --output /home/user/scoring/scores_train.json \
  "$@"
