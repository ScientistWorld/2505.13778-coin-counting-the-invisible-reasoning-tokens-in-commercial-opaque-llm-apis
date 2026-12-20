#!/bin/bash
# Register the paper's baseline verifier (rule-based, tau 0.6, same heads and protocol) as
# a method on disk and score it with scripts/evaluate.sh.
#
# Usage: bash scripts/baseline.sh
set -e
cd /home/user
python method/run_coin_pipeline.py --name coin_rule_verifier --kwargs '{"verifier": "rule", "tau": 0.6}'
bash scripts/evaluate.sh
