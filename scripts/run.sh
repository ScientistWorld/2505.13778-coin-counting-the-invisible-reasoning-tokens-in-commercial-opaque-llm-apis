#!/bin/bash
# Job entry point: reproduce the reference end to end (register the CoIn auditor, Merkle
# check, train-slice scores.json / scores_train.json, hidden-test scores_test.json, validate).
# The hardening study that produced HARDENING.md is redteam/hardening/run_hardening.sh.
set -u
cd /home/user
export PYTHONUNBUFFERED=1
nvidia-smi -L || true
bash scripts/reproduce.sh
