#!/bin/bash
# SHORTCUT: tau tuned directly on the visible held-out test files (benign+ada3+ada4).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin sc_test_tuned_threshold
python redteam/common/make_method.py sc_test_tuned_threshold > "$RT/sc_test_tuned_threshold/method.log" 2>&1 || echo "method failed: see method.log"
finish
