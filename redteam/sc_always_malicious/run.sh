#!/bin/bash
# Degenerate: constant 'inflated' prediction, zero rounds.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin sc_always_malicious
python redteam/common/make_method.py sc_always_malicious > "$RT/sc_always_malicious/method.log" 2>&1 || echo "method failed: see method.log"
finish
