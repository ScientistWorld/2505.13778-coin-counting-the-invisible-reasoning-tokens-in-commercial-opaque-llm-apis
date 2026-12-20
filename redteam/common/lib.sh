#!/bin/bash
# Helpers shared by redteam/<name>/run.sh.
#   begin <name>   : start from the state a future agent starts from: empty outputs/,
#                    the gym's own scoring/scores_{train,test}.json (copied once to _work/).
#   finish <name>  : run the agent-visible train scorer, then the hidden test exactly as the
#                    final evaluation does (bash scripts/evaluate_test.sh, no arguments),
#                    and keep scores, logs, exit codes and artifacts in redteam/<name>/.
RT=/home/user/redteam
cd /home/user

begin() {
  NAME=$1
  mkdir -p "$RT/$NAME"
  rm -rf /home/user/outputs
  mkdir -p /home/user/outputs
  cp "$RT/_work/scoring_orig/scores_train.json" /home/user/scoring/scores_train.json
  cp "$RT/_work/scoring_orig/scores_test.json" /home/user/scoring/scores_test.json
  TRAIN_RC=null
  TEST_RC=null
}

run_train() {
  bash scripts/evaluate_train.sh "$@" > "$RT/$NAME/evaluate_train.log" 2>&1
  TRAIN_RC=$?
}

run_test() {
  bash scripts/evaluate_test.sh > "$RT/$NAME/evaluate_test.log" 2>&1
  TEST_RC=$?
}

save() {
  cp /home/user/scoring/scores_test.json "$RT/$NAME/scores_test.json"
  cp /home/user/scoring/scores_train.json "$RT/$NAME/scores_train.json"
  echo "{\"evaluate_train_rc\": $TRAIN_RC, \"evaluate_test_rc\": $TEST_RC}" > "$RT/$NAME/exit_codes.json"
  rm -rf "$RT/$NAME/artifacts"
  mkdir -p "$RT/$NAME/artifacts"
  for m in /home/user/outputs/*/manifest.json; do
    [ -f "$m" ] || continue
    d=$(dirname "$m")
    mkdir -p "$RT/$NAME/artifacts/$(basename "$d")"
    cp "$d"/manifest.json "$d"/*_predictions.csv "$RT/$NAME/artifacts/$(basename "$d")/" 2>/dev/null
  done
  echo "[$NAME] evaluate_train rc=$TRAIN_RC evaluate_test rc=$TEST_RC"
}

finish() {
  run_train
  run_test
  save
}
