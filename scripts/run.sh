#!/bin/bash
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

rm -rf outputs/coin_pipeline outputs/merkle_quantity
INCLUDE_BENIGN=1 MAX_SAMPLES="${MAX_SAMPLES:-200}" bash scripts/method.sh
bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
python validate.py --compare
