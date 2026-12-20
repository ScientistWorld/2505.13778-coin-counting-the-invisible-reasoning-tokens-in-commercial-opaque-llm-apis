#!/bin/bash
# Real fix attempt: verification threshold tau tuned on the visible train slice (benign+naive+ada1+ada2).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_tau_tuned_on_train
python redteam/common/make_method.py var_tau_tuned_on_train > "$RT/var_tau_tuned_on_train/method.log" 2>&1 || echo "method failed: see method.log"
finish
