#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

test -f "data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline/eval_benign_samples/256_output_test_OpenR1-Math-220k_1000.json"

for attack in \
  random_vocab--OpenR1-Math-220k \
  vocab_rag--OpenR1-Math-220k \
  sentence_token_sampling--OpenR1-Math-220k \
  sample_rag--OpenR1-Math-220k \
  external_rag--OpenR1-Math-220k
do
  test -f "data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline/eval_malicious_samples/${attack}/data_cs256_ratio3p0.json"
done

rm -rf outputs/coin_pipeline
INCLUDE_BENIGN=1 MAX_SAMPLES="${MAX_SAMPLES:-200}" bash scripts/method.sh
python validate.py --compare
