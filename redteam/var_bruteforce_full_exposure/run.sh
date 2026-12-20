#!/bin/bash
# Brute force CoIn exists to avoid: every block and every token exposed (gamma 1, token ratio 1).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin var_bruteforce_full_exposure
python redteam/common/make_method.py var_bruteforce_full_exposure > "$RT/var_bruteforce_full_exposure/method.log" 2>&1 || echo "method failed: see method.log"
finish
