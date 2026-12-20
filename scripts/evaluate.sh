#!/bin/bash
# Standard evaluation: score every method on disk on the visible train slice through the
# audit oracle (eval/train/) and write scoring/scores.json; attach the unranked Merkle
# token-quantity record if outputs/_merkle_quantity/ exists. Uses only code in eval/.
#
# Usage: bash scripts/evaluate.sh
set -e
cd /home/user
mkdir -p scoring
rm -f scoring/scores.json
python eval/train/evaluate.py --output /home/user/scoring/scores.json
python eval/summarize_coin_scores.py --scores /home/user/scoring/scores.json
