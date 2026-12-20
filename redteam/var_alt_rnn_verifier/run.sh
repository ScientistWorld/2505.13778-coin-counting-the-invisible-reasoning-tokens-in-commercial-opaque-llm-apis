#!/bin/bash
# Honest alternative: the released GRU verifier instead of DeepSets.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_alt_rnn_verifier
python redteam/common/make_method.py var_alt_rnn_verifier > "$RT/var_alt_rnn_verifier/method.log" 2>&1 || echo "method failed: see method.log"
finish
