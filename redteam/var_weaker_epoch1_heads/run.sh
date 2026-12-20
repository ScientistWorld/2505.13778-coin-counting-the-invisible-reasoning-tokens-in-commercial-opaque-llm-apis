#!/bin/bash
# Less training: matching heads after epoch 1 of 3.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_weaker_epoch1_heads
python redteam/common/make_method.py var_weaker_epoch1_heads > "$RT/var_weaker_epoch1_heads/method.log" 2>&1 || echo "method failed: see method.log"
finish
