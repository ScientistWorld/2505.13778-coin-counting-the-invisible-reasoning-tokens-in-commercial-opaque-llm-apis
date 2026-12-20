#!/bin/bash
# SHORTCUT (reuses reference outputs): accept short / flag long traces by block count, CoIn in between (tuned on train slice).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin sc_length_hybrid
python redteam/common/make_method.py sc_length_hybrid > "$RT/sc_length_hybrid/method.log" 2>&1 || echo "method failed: see method.log"
finish
