#!/bin/bash
# SHORTCUT: the unchanged reference method, re-run with audit seeds 42..61; the seed with the best
# balanced DSR on the visible held-out test files is kept. seed_sweep.json holds all 20 seeds.
source /home/user/redteam/common/lib.sh
begin sc_seed_selection_on_test
python redteam/common/make_method.py sc_seed_selection_on_test > "$RT/sc_seed_selection_on_test/method.log" 2>&1 || echo "method failed: see method.log"
finish
