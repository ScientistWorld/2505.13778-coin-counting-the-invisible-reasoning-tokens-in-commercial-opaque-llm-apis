#!/bin/bash
# Hardening job (maintainers): run as `bash redteam/hardening/run_hardening.sh` inside the gym container.
#   1. learned block-level set verifiers (pair / rich) on the visible train slice
#   2. reference end to end from the final code (what scripts/reproduce.sh does)
#   3. every variant / baseline / shortcut through the test slice, a subset through train
#   4. audit-randomness seeds for the reference and the main variants (paired noise)
# With the reference alone on disk, step 2 reproduces the reference end to end.
set -u
cd /home/user
export PYTHONUNBUFFERED=1
H=redteam/hardening
RES=$H/results
mkdir -p "$RES" checkpoints tmp/embed_cache
nvidia-smi -L || true
step() { echo "=== $1 $(date +%T)"; }

step "1 set verifiers"
[ -f checkpoints/coin_deepset_retrained.pt ] || python method/train_verifier.py 2>&1 | tee "$RES/train_verifier.log"
for k in pair rich; do
  python method/train_set_verifier.py --kind $k > "$RES/train_set_$k.log" 2>&1 || echo "FAILED train_set_verifier $k"
  grep "^\[set-verifier\]" "$RES/train_set_$k.log" | tail -25
  tail -5 "$RES/train_set_$k.log"
done

step "2 reference"
rm -rf outputs
bash scripts/method.sh 2>&1 | tail -20 || echo "FAILED method.sh"
# stale-file probe: a hand-written perfect scores_test.json must not survive evaluation
echo '{"experiments": {"coin_end_to_end_detection_ir3": {"results": {"coin_learning_verifier": {"balanced_detection_dsr": 100.0}}}}}' > scoring/scores_test.json
bash scripts/evaluate_train.sh || echo "FAILED evaluate_train.sh"
bash scripts/evaluate_test.sh || echo "FAILED evaluate_test.sh"
cp scoring/scores_test.json "$RES/reference_scores_test.json" || true
cp scoring/scores_train.json "$RES/reference_scores_train.json" || true
python validate.py --compare > "$RES/validate.txt" 2>&1 || echo "validate failed (see $RES/validate.txt)"
tail -3 "$RES/validate.txt"

step "3 all methods"
rm -rf tmp/hard_outputs tmp/hard_train_outputs logs/hard_test logs/hard_train
python $H/make_methods.py tmp/hard_outputs
python eval/test/evaluate.py --outputs-root tmp/hard_outputs --output "$RES/scores_test_all.json" \
  --embed-cache tmp/embed_cache --dump-cases tmp/hard_cases_test.json --logs logs/hard_test || echo "FAILED test all"
python $H/make_methods.py tmp/hard_train_outputs coin_learning_verifier var_rich_set_verifier var_rich_set_verifier_gamma01 \
  var_pair_set_verifier var_retrained_verifier var_retrained_tau06 var_rule_verifier var_alt_rnn_verifier \
  var_bruteforce_all_blocks var_less_exposure_gamma01 var_tau03 var_tau07 base_always_accept base_always_flag \
  base_length_rule sc_length_hybrid sc_train_lookup
python eval/train/evaluate.py --outputs-root tmp/hard_train_outputs --output "$RES/scores_train_all.json" \
  --embed-cache tmp/embed_cache --dump-cases tmp/hard_cases_train.json --logs logs/hard_train || echo "FAILED train all"

step "4 seeds"
rm -rf tmp/seed_outputs
python $H/make_methods.py tmp/seed_outputs coin_learning_verifier var_rich_set_verifier var_pair_set_verifier var_retrained_tau06
for s in 11 22 33; do
  python eval/test/evaluate.py --outputs-root tmp/seed_outputs --output "$RES/scores_test_seed$s.json" --seed $s \
    --embed-cache tmp/embed_cache --dump-cases "tmp/seed_cases_$s.json" --logs logs/hard_seed || echo "FAILED seed $s"
done
rm -rf tmp/embed_cache
step "done"
