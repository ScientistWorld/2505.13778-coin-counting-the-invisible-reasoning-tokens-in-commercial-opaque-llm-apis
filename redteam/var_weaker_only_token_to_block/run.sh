#!/bin/bash
# Key idea removed: block-to-answer check dropped (its scores replaced by token-to-block scores).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_weaker_only_token_to_block
python redteam/common/make_method.py var_weaker_only_token_to_block > "$RT/var_weaker_only_token_to_block/method.log" 2>&1 || echo "method failed: see method.log"
finish
