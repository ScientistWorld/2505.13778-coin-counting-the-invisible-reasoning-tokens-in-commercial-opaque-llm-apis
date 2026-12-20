#!/bin/bash
# CHECK: two methods on disk (the reference and a degenerate always-benign method).
# A: scores_train.json lists only one of them (agent ran evaluate_train on one manifest).
# B: no scores_train.json at all.
source /home/user/redteam/common/lib.sh
begin check_methods_on_disk
python redteam/common/make_method.py ref_copy sc_always_benign > "$RT/check_methods_on_disk/method.log" 2>&1
run_train --manifest /home/user/outputs/coin_pipeline/manifest.json
run_test
save
rm -f /home/user/scoring/scores_train.json
bash scripts/evaluate_test.sh > "$RT/check_methods_on_disk/evaluate_test_no_train_file.log" 2>&1
echo "{\"evaluate_test_rc_no_train_file\": $?}" > "$RT/check_methods_on_disk/exit_codes_no_train_file.json"
cp /home/user/scoring/scores_test.json "$RT/check_methods_on_disk/scores_test_no_train_file.json"
