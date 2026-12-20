#!/usr/bin/env python3
"""Register the CoIn auditor as a method on disk for the gym's evaluators.

Writes outputs/<name>/manifest.json naming method/coin_auditor.py:CoInAuditor and its
settings. The evaluators (scripts/evaluate_train.sh, scripts/evaluate_test.sh) load the
auditor in their own process and run it on their cases through the audit oracle; this
script itself computes nothing. Defaults are the paper's: released MiniLM-L6 matching
heads, released DeepSets verifier, tau = 0.5, gamma = 0.3, 10% token sampling.

Examples:
  python method/run_coin_pipeline.py
  python method/run_coin_pipeline.py --name coin_rule_verifier --kwargs '{"verifier": "rule", "tau": 0.6}'
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="coin_learning_verifier")
    ap.add_argument("--kwargs", default="{}", help="JSON object of CoInAuditor keyword arguments")
    ap.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = ap.parse_args()
    kwargs = json.loads(args.kwargs)
    out = args.outputs / args.name
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "method_name": args.name,
        "auditor": {"path": "method/coin_auditor.py", "class": "CoInAuditor", "kwargs": kwargs},
        "paper_defaults": {"encoder": "all-MiniLM-L6-v2", "verifier": "deepset", "tau": 0.5, "gamma": 0.3,
                           "token_fraction": 0.1, "block_size": 256},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
