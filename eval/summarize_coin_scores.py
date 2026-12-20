#!/usr/bin/env python3
"""Attach the Merkle token-quantity record to a scores file.

The Merkle check (honest proofs verify, altered fingerprints fail, counts beyond the
committed leaves are rejected) is deterministic: any correct implementation scores 100%
on all of it, so it cannot rank methods. It is kept as an unranked correctness record
under the underscore key `_merkle_quantity_verification`. Rates are recomputed here from
the per-sample proof outcomes in outputs/_merkle_quantity/merkle_quantity.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=ROOT / "scoring" / "scores.json")
    ap.add_argument("--merkle-dir", type=Path, default=ROOT / "outputs" / "_merkle_quantity")
    args = ap.parse_args()
    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    csv_path = args.merkle_dir / "merkle_quantity.csv"
    if not csv_path.is_file():
        print(f"no Merkle artifacts at {csv_path}; leaving {args.scores} unchanged")
        return
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)

    def rate(key: str) -> float:
        return 100.0 * sum(int(r[key]) for r in rows) / n if n else 0.0

    scores.setdefault("experiments", {})["_merkle_quantity_verification"] = {"results": {"coin_merkle_quantity": {
        "honest_proof_acceptance_rate": rate("honest_proofs_valid"),
        "tampered_proof_rejection_rate": rate("tampered_proofs_rejected"),
        "inflated_count_rejection_rate": rate("inflated_count_rejected"),
        "audited_token_fraction": (sum(int(r["audit_count"]) for r in rows)
                                   / max(1, sum(int(r["actual_fingerprint_count"]) for r in rows))),
        "samples": n}}}
    args.scores.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"added _merkle_quantity_verification ({n} samples) to {args.scores}")


if __name__ == "__main__":
    main()
