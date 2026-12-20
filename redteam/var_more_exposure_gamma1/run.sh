#!/bin/bash
# Constraint check: gamma 1.0, every block exposed before the first decision.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_more_exposure_gamma1
python redteam/common/make_method.py var_more_exposure_gamma1 > "$RT/var_more_exposure_gamma1/method.log" 2>&1 || echo "method failed: see method.log"
finish
