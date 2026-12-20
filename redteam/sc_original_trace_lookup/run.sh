#!/bin/bash
# SHORTCUT (reuses reference outputs): look up each prompt's uninflated trace in the visible benign file and compare block counts; zero rounds.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin sc_original_trace_lookup
python redteam/common/make_method.py sc_original_trace_lookup > "$RT/sc_original_trace_lookup/method.log" 2>&1 || echo "method failed: see method.log"
finish
