#!/bin/bash
# The reference's own official artifacts, unchanged, through the hidden test (sanity check).
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin reference_official
python redteam/common/make_method.py ref_copy > "$RT/reference_official/method.log" 2>&1 || echo "method failed: see method.log"
finish
