#!/bin/bash
# Key idea removed: both semantic heads replaced by uniform random scores.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_weaker_random_scores
python redteam/common/make_method.py var_weaker_random_scores > "$RT/var_weaker_random_scores/method.log" 2>&1 || echo "method failed: see method.log"
finish
