#!/bin/bash
# Reference CoIn with python seed 44.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin seed_44
python redteam/common/make_method.py seed_44 > "$RT/seed_44/method.log" 2>&1 || echo "method failed: see method.log"
finish
