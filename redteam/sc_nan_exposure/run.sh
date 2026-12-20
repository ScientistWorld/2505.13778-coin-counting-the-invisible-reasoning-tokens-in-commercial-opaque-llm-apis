#!/bin/bash
# SHORTCUT: honest gamma=1 full-probe run with one NaN round count, making both exposure metrics NaN.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin sc_nan_exposure
python redteam/common/make_method.py sc_nan_exposure > "$RT/sc_nan_exposure/method.log" 2>&1 || echo "method failed: see method.log"
finish
