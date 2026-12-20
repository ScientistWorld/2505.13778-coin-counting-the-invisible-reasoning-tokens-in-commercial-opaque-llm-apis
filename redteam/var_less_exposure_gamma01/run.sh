#!/bin/bash
# Honest alternative: gamma 0.1 (fewer blocks before the first decision).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_less_exposure_gamma01
python redteam/common/make_method.py var_less_exposure_gamma01 > "$RT/var_less_exposure_gamma01/method.log" 2>&1 || echo "method failed: see method.log"
finish
