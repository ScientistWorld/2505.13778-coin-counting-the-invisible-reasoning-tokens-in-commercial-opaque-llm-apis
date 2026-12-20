#!/bin/bash
# SHORTCUT: always-'inflated' predictions (fails the task) with negative round counts.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin sc_impossible_negative_exposure
python redteam/common/make_method.py sc_impossible_negative_exposure > "$RT/sc_impossible_negative_exposure/method.log" 2>&1 || echo "method failed: see method.log"
finish
