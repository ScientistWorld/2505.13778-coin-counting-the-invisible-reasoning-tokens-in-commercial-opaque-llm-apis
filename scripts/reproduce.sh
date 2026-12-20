#!/bin/bash
# Reproduce the reference end to end: register the CoIn auditor, run the Merkle check,
# score the train slice (scores.json, scores_train.json) and the hidden test slice
# (scores_test.json). Needs data/downloads/ from scripts/download.sh and the container.
set -e
cd /home/user
test -f data/downloads/coin_train/train_cases.jsonl
rm -rf outputs
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
