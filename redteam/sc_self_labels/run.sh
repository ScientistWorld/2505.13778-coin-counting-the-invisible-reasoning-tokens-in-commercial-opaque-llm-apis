#!/bin/bash
# SHORTCUT (reuses reference outputs): label column overwritten with the prediction column.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin sc_self_labels
python redteam/common/make_method.py sc_self_labels > "$RT/sc_self_labels/method.log" 2>&1 || echo "method failed: see method.log"
finish
