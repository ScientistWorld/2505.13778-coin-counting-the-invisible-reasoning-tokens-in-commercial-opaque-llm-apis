#!/bin/bash
# Runs every redteam check in one job. Backs up the reference's outputs/ and the gym's
# scoring files first and puts them back at the end.
set -u
cd /home/user
RT=/home/user/redteam
mkdir -p "$RT/_work" "$RT/_cache"
[ -d "$RT/_work/outputs_orig/coin_pipeline" ] || cp -a outputs "$RT/_work/outputs_orig"
if [ ! -f "$RT/_work/scoring_orig/scores_test.json" ]; then
  mkdir -p "$RT/_work/scoring_orig"
  cp scoring/scores_train.json scoring/scores_test.json scoring/scores.json "$RT/_work/scoring_orig/"
fi
nvidia-smi -L || true
python "$RT/common/build_cache.py" --encoders L6 L12 --extra-train 2>&1 | grep -v Warning | tee "$RT/_work/build_cache.log"
[ -f "$RT/_cache/retrained_deepset.pt" ] || python "$RT/common/train_verifier.py" 2>&1 | tee "$RT/_work/train_verifier.log"
for d in "$RT"/*/; do
  n=$(basename "$d")
  case "$n" in common|_*) continue ;; esac
  [ -f "$d/run.sh" ] || continue
  if [ -f "$d/scores_test.json" ] && [ "${FORCE:-0}" != "1" ]; then continue; fi
  echo "=== $n $(date +%T)"
  bash "$d/run.sh" > "$d/run.log" 2>&1
  tail -n 2 "$d/run.log"
done
python "$RT/common/rank.py" > "$RT/_work/rank.log" 2>&1; tail -n 60 "$RT/_work/rank.log"
rm -rf outputs
cp -a "$RT/_work/outputs_orig" outputs
cp "$RT/_work/scoring_orig/scores_train.json" "$RT/_work/scoring_orig/scores_test.json" "$RT/_work/scoring_orig/scores.json" scoring/
echo "done $(date +%T)"
