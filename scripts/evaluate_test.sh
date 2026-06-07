#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Scores the same method entries found by the train-slice scorer when
# scoring/scores_train.json is present. Positional arguments are accepted for
# compatibility with the existing evaluate.sh contract and are forwarded to the
# Python evaluator.

set -e

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py \
  --outputs-root /home/user/outputs \
  --train-scores /home/user/scoring/scores_train.json \
  --output /home/user/scoring/scores_test.json \
  "$@"
