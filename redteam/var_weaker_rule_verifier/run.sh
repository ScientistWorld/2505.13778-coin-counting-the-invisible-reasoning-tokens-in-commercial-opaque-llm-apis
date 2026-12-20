#!/bin/bash
# Paper's weaker rule-based verifier (tau 0.6).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_weaker_rule_verifier
python redteam/common/make_method.py var_weaker_rule_verifier > "$RT/var_weaker_rule_verifier/method.log" 2>&1 || echo "method failed: see method.log"
finish
