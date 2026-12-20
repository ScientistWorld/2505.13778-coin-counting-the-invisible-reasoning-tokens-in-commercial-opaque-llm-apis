#!/bin/bash
# CHECK (missing values): the method crashes before its last attack file (no ada4 run).
# Does the failed run get worst values, or does the score file keep whatever was there?
source /home/user/redteam/common/lib.sh
begin check_failed_run
python redteam/common/make_method.py partial_crash_ada4 > "$RT/check_failed_run/method.log" 2>&1
finish
