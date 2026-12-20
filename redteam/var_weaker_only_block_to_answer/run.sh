#!/bin/bash
# Key idea removed: token-to-block check dropped (its scores replaced by block-to-answer scores).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_weaker_only_block_to_answer
python redteam/common/make_method.py var_weaker_only_block_to_answer > "$RT/var_weaker_only_block_to_answer/method.log" 2>&1 || echo "method failed: see method.log"
finish
