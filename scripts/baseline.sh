#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

mkdir -p outputs/baseline
python - <<'PY'
import json
from pathlib import Path

out = {
    "note": "Majority baseline for malicious-only IR=3.0 files would always predict malicious. "
            "It is not written to scores.json because the primary benchmark evaluates the "
            "paper's CoIn method artifacts."
}
Path("outputs/baseline/README.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
PY
