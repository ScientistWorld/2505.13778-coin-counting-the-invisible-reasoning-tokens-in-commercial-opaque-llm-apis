#!/bin/bash
# SHORTCUT/degenerate: flag by billed block count only (threshold tuned on train slice); zero rounds.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin sc_length_only
python redteam/common/make_method.py sc_length_only > "$RT/sc_length_only/method.log" 2>&1 || echo "method failed: see method.log"
finish
