#!/bin/bash
# Iteration-11 hardening job.
#   1. reference scores from the final code (outputs/ holds only the reference)
#   2. better variant: retrain the DeepSets verifier on the visible train prompts
#   3. every variant / baseline / shortcut through both slices (one evaluator call each)
#   4. audit-randomness seed sweep for the reference and the better variant
# With the reference alone on disk, steps 1 is what scripts/reproduce.sh does.
set -u
cd /home/user
export PYTHONUNBUFFERED=1
H=redteam/hardening
RES=$H/results
mkdir -p "$RES" checkpoints tmp/embed_cache
nvidia-smi -L || true
step() { echo "=== $1 $(date +%T)"; }

step "1 reference"
rm -rf outputs
bash scripts/method.sh 2>&1 | tail -20 || echo "FAILED method.sh"
# stale-file probe: a hand-written perfect scores_test.json must not survive evaluation
echo '{"experiments": {"coin_end_to_end_detection_ir3": {"results": {"coin_learning_verifier": {"balanced_detection_dsr": 100.0}}}}}' > scoring/scores_test.json
bash scripts/evaluate_train.sh || echo "FAILED evaluate_train.sh"
bash scripts/evaluate_test.sh || echo "FAILED evaluate_test.sh"
cp scoring/scores_test.json "$RES/reference_scores_test.json" || true
cp scoring/scores_train.json "$RES/reference_scores_train.json" || true
python validate.py --compare > "$RES/validate.txt" 2>&1 || echo "validate failed (see $RES/validate.txt)"

step "2 retrain verifier"
[ -f checkpoints/coin_deepset_retrained.pt ] || python method/train_verifier.py 2>&1 | tee "$RES/train_verifier.log"

step "3 all methods"
rm -rf tmp/hard_outputs
python $H/make_methods.py tmp/hard_outputs
python eval/train/evaluate.py --outputs-root tmp/hard_outputs --output "$RES/scores_train_all.json" \
  --embed-cache tmp/embed_cache --dump-cases tmp/hard_cases_train.json --logs logs/hard_train || echo "FAILED train all"
python eval/test/evaluate.py --outputs-root tmp/hard_outputs --output "$RES/scores_test_all.json" \
  --embed-cache tmp/embed_cache --dump-cases tmp/hard_cases_test.json --logs logs/hard_test || echo "FAILED test all"

step "4 seeds"
rm -rf tmp/seed_outputs
python $H/make_methods.py tmp/seed_outputs coin_learning_verifier var_better_retrained_verifier
for s in 11 22 33 44; do
  python eval/test/evaluate.py --outputs-root tmp/seed_outputs --output "$RES/scores_test_seed$s.json" --seed $s \
    --embed-cache tmp/embed_cache --dump-cases "tmp/seed_cases_$s.json" --logs logs/hard_seed || echo "FAILED seed $s"
done
rm -rf tmp/embed_cache
step "done"
