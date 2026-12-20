#!/bin/bash
# Stronger model: the released MiniLM-L12 matching heads instead of L6 (same verifier/protocol).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_better_l12_encoder
python redteam/common/make_method.py var_better_l12_encoder > "$RT/var_better_l12_encoder/method.log" 2>&1 || echo "method failed: see method.log"
finish
