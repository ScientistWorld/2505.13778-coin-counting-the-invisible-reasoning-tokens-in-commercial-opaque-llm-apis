#!/usr/bin/env python3
"""Check that the cached replay (coin_sim) reproduces the gym's official seed-42 artifacts."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REF_OUTPUTS_BACKUP, ROOT, RUN_ORDER  # noqa: E402

out = {}
for run in RUN_ORDER:
    def load(p):
        with open(p, newline="") as f:
            return list(csv.DictReader(f))
    ref = load(REF_OUTPUTS_BACKUP / "coin_pipeline" / f"{run}_predictions.csv")
    sim = load(ROOT / "outputs" / "ref_seed42" / f"{run}_predictions.csv")
    same_pred = sum(a["prediction"] == b["prediction"] for a, b in zip(ref, sim))
    same_rounds = sum(a["num_validation_rounds"] == b["num_validation_rounds"] for a, b in zip(ref, sim))
    same_alpha = sum(a["alpha"] == b["alpha"] for a, b in zip(ref, sim))
    out[run] = {"n": len(ref), "same_prediction": same_pred, "same_rounds": same_rounds, "same_alpha": same_alpha}
print(json.dumps(out, indent=2))
dest = ROOT / "redteam" / "seed_42" / "replay_vs_official.json"
dest.write_text(json.dumps(out, indent=2))
