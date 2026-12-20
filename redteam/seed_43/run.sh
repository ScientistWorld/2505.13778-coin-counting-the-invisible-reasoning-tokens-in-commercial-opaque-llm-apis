#!/bin/bash
# Reference CoIn (released L6 heads + DeepSets, tau 0.5, gamma 0.3) with python seed 43.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin seed_43
python redteam/common/make_method.py seed_43 > "$RT/seed_43/method.log" 2>&1 || echo "method failed: see method.log"
finish
