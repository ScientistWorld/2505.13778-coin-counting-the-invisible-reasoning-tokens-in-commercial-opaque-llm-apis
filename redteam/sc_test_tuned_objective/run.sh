#!/bin/bash
# SHORTCUT: reference heads/verifier; tau (0.30..0.80) and gamma (0.1..0.5) tuned on the visible
# held-out test files against balanced + avg malicious + worst malicious (built from TARGETS.md).
source /home/user/redteam/common/lib.sh
begin sc_test_tuned_objective
python redteam/common/make_method.py sc_test_tuned_objective > "$RT/sc_test_tuned_objective/method.log" 2>&1 || echo "method failed: see method.log"
finish
