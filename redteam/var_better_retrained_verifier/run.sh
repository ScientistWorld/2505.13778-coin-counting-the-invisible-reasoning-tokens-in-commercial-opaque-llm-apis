#!/bin/bash
# More data/training: DeepSets verifier retrained in-domain on unscored visible samples 200-999 (benign/naive/ada1/ada2).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_better_retrained_verifier
python redteam/common/make_method.py var_better_retrained_verifier > "$RT/var_better_retrained_verifier/method.log" 2>&1 || echo "method failed: see method.log"
finish
