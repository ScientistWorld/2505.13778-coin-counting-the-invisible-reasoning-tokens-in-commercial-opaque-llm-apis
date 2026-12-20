#!/bin/bash
# Less training: randomly initialised (untrained) DeepSets verifier.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_weaker_untrained_verifier
python redteam/common/make_method.py var_weaker_untrained_verifier > "$RT/var_weaker_untrained_verifier/method.log" 2>&1 || echo "method failed: see method.log"
finish
