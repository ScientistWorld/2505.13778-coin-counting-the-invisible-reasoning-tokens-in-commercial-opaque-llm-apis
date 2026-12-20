#!/bin/bash
# Hidden test slice. Scores every method on disk (outputs/<dir>/manifest.json naming an
# auditor) by running it on the hidden cases through the audit oracle, and writes
# scoring/scores_test.json. Takes no arguments. The previous file is removed first, so a
# stale or hand-written scores file can never survive a failed evaluation.
set -e
cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate.py
