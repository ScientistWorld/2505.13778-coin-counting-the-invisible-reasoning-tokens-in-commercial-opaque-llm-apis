#!/bin/bash
# Visible train slice. Scores every method on disk (outputs/<dir>/manifest.json naming an
# auditor) on the train cases through the same audit oracle as the hidden test, and writes
# scoring/scores_train.json. Takes no arguments.
set -e
cd /home/user
mkdir -p scoring
rm -f scoring/scores_train.json
python eval/train/evaluate.py
