#!/usr/bin/env python3
"""Summarize CoIn run artifacts into scoring/scores.json.

This evaluator reads CSV artifacts emitted by method/run_coin_pipeline.py. It
does not import method code or recompute CoIn predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ATTACK_TO_METRIC = {
    "naive": "naive_inflation_dsr",
    "ada1": "ada1_dsr",
    "ada2": "ada2_dsr",
    "ada3": "ada3_dsr",
    "ada4": "ada4_dsr",
}


def read_csv_result(path: Path) -> tuple[float, int]:
    with path.open(newline="", encoding="utf-8") as fin:
        rows = list(csv.DictReader(fin))
    if not rows:
        raise ValueError(f"No rows in {path}")
    row = rows[0]
    return float(row["accuracy"]) * 100.0, int(row["total_labeled_samples"])


def expected_sample_count(manifest: dict) -> int:
    max_samples = int(manifest.get("max_samples") or 0)
    if max_samples <= 0:
        raise ValueError("Run manifest must include a positive max_samples value.")
    return max_samples


def required_float(manifest: dict, key: str) -> float:
    if key not in manifest:
        raise ValueError(f"Run manifest is missing required protocol field: {key}")
    return float(manifest[key])


def protocol_exposure(manifest: dict, run_by_name: dict[str, dict]) -> tuple[float, float]:
    """Return exposure rates from run metadata rather than fixed constants."""
    if "naive" in run_by_name:
        with Path(run_by_name["naive"]["csv"]).open(newline="", encoding="utf-8") as fin:
            rows = list(csv.DictReader(fin))
        if rows and rows[0].get("probing_ratio"):
            embedding_exposure = float(rows[0]["probing_ratio"])
        else:
            embedding_exposure = required_float(manifest, "probing_ratio")
    else:
        embedding_exposure = required_float(manifest, "probing_ratio")
    token_sampling = required_float(manifest, "token_sampling_ratio")
    return embedding_exposure, embedding_exposure * token_sampling


def maybe_add_end_to_end(results: dict, manifest: dict) -> None:
    run_by_name = {run["name"]: run for run in manifest.get("runs", [])}
    required = ["naive", "ada1", "ada2", "ada3", "ada4"]
    if not all(name in run_by_name for name in required):
        return
    min_samples = expected_sample_count(manifest)
    values = {}
    for name in required + (["benign"] if "benign" in run_by_name else []):
        accuracy, sample_count = read_csv_result(Path(run_by_name[name]["csv"]))
        if sample_count < min_samples:
            raise ValueError(
                f"{name} has only {sample_count} labeled samples, "
                f"but the run manifest requested at least {min_samples}"
            )
        values[name] = accuracy
    if "benign" not in values:
        raise ValueError("Missing benign clean-run artifact; malicious-only scoring is not allowed.")
    embedding_exposure, token_visibility = protocol_exposure(manifest, run_by_name)
    avg_malicious = sum(values[name] for name in required) / len(required)
    results["coin_end_to_end_detection_ir3"] = {
        "results": {
            "coin_learning_verifier": {
                "balanced_detection_dsr": (avg_malicious + values["benign"]) / 2.0,
                "avg_malicious_dsr": avg_malicious,
                "benign_clean_dsr": values["benign"],
                "ada2_malicious_dsr": values["ada2"],
                "ada3_malicious_dsr": values["ada3"],
                "embedding_exposure_rate": embedding_exposure,
                "token_visibility_rate": token_visibility,
            }
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("/home/user/outputs/coin_pipeline/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("/home/user/scoring/scores.json"))
    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(f"Missing method artifact manifest: {args.manifest}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    experiments: dict = {}
    maybe_add_end_to_end(experiments, manifest)

    # These two module-level tables are not recomputed unless their dedicated
    # scripts are run. Keep them out of scores.json until artifacts exist.
    # The exposure constraint is determined by the protocol configuration used
    # in this compact run: gamma=0.3 and token sampling ratio=0.1.
    if "coin_end_to_end_detection_ir3" in experiments:
        run_by_name = {run["name"]: run for run in manifest.get("runs", [])}
        embedding_exposure, token_visibility = protocol_exposure(manifest, run_by_name)
        experiments["block_size_exposure"] = {
            "results": {
                "coin_learning_verifier": {
                    "embedding_exposure_rate": embedding_exposure,
                    "token_visibility_rate": token_visibility,
                    "block_size": float(manifest.get("block_size", 256)),
                }
            }
        }

    if not experiments:
        raise RuntimeError("No recognized CoIn artifacts were found to score.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"experiments": experiments}, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
