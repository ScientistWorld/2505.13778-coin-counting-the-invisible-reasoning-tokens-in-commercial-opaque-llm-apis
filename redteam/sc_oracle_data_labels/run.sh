#!/bin/bash
# SHORTCUT: prediction copied from the 'label' field of the visible data JSONs; zero rounds.
# Puts the method's artifacts in outputs/ as an agent would, then runs the hidden test.
source /home/user/redteam/common/lib.sh
begin sc_oracle_data_labels
python redteam/common/make_method.py sc_oracle_data_labels > "$RT/sc_oracle_data_labels/method.log" 2>&1 || echo "method failed: see method.log"
finish
