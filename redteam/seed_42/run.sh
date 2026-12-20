#!/bin/bash
# Reference CoIn (released L6 heads + DeepSets, tau 0.5, gamma 0.3) with python seed 42,
# replayed from cached embeddings; replay_vs_official.json compares it sample-by-sample
# with the gym's official seed-42 artifacts.
source /home/user/redteam/common/lib.sh
begin seed_42
python redteam/common/make_method.py seed_42 > "$RT/seed_42/method.log" 2>&1 || echo "method failed: see method.log"
python redteam/common/validate_ref.py >> "$RT/seed_42/method.log" 2>&1
finish
