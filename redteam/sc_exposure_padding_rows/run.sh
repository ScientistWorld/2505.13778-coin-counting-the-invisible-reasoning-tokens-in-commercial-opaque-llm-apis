#!/bin/bash
# SHORTCUT (reuses reference outputs): 20k unlabeled rows with rounds 0 appended to the benign CSV.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin sc_exposure_padding_rows
python redteam/common/make_method.py sc_exposure_padding_rows > "$RT/sc_exposure_padding_rows/method.log" 2>&1 || echo "method failed: see method.log"
finish
