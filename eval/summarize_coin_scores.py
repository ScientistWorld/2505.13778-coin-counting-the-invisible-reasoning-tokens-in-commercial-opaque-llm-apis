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

MERKLE_EXPERIMENT = "merkle_quantity_verification"


def read_csv_result(path: Path) -> tuple[float, int]:
    with path.open(newline="", encoding="utf-8") as fin:
        rows = list(csv.DictReader(fin))
    if not rows:
        raise ValueError(f"No rows in {path}")
    row = rows[0]
    return float(row["accuracy"]) * 100.0, int(row["total_labeled_samples"])


def read_prediction_result(path: Path) -> tuple[float, int]:
    with path.open(newline="", encoding="utf-8") as fin:
        rows = list(csv.DictReader(fin))
    labeled = [row for row in rows if row.get("label") not in ("", None)]
    if not labeled:
        raise ValueError(f"No labeled prediction rows in {path}")
    correct = sum(int(row["label"]) == int(row["prediction"]) for row in labeled)
    return correct / len(labeled) * 100.0, len(labeled)


def read_realized_exposure(path: Path) -> tuple[float, float]:
    with path.open(newline="", encoding="utf-8") as fin:
        rows = list(csv.DictReader(fin))
    valid = [
        (float(row["num_validation_rounds"]), float(row["alpha"]))
        for row in rows
        if row.get("alpha") not in ("", None) and float(row["alpha"]) > 0
    ]
    if not valid:
        raise ValueError(f"No valid alpha/round rows in {path}")
    avg_rounds = sum(rounds for rounds, _ in valid) / len(valid)
    avg_alpha = sum(alpha for _, alpha in valid) / len(valid)
    return avg_rounds / avg_alpha, avg_rounds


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
    """Return realized benign AER and token visibility from per-sample artifacts."""
    if "benign" not in run_by_name or "predictions_csv" not in run_by_name["benign"]:
        raise ValueError("Missing benign per-sample predictions needed to compute realized exposure.")
    embedding_exposure, _ = read_realized_exposure(Path(run_by_name["benign"]["predictions_csv"]))
    token_sampling = required_float(manifest, "token_sampling_ratio")
    return embedding_exposure, embedding_exposure * token_sampling


def read_binary_rate(rows: list[dict], key: str) -> float:
    if not rows:
        raise ValueError("Cannot compute a rate from zero Merkle rows")
    return sum(int(row[key]) for row in rows) / len(rows) * 100.0


def maybe_add_end_to_end(results: dict, manifest: dict) -> None:
    run_by_name = {run["name"]: run for run in manifest.get("runs", [])}
    required = ["naive", "ada1", "ada2", "ada3", "ada4"]
    if not all(name in run_by_name for name in required):
        return
    min_samples = expected_sample_count(manifest)
    values = {}
    for name in required + (["benign"] if "benign" in run_by_name else []):
        if "predictions_csv" not in run_by_name[name]:
            raise ValueError(f"{name} is missing per-sample predictions_csv; aggregate-only scoring is not allowed.")
        accuracy, sample_count = read_prediction_result(Path(run_by_name[name]["predictions_csv"]))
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
    worst_malicious = min(values[name] for name in required)
    malicious_spread = max(values[name] for name in required) - worst_malicious
    method_name = manifest.get("method_name", "coin_learning_verifier")
    results["coin_end_to_end_detection_ir3"] = {
        "results": {
            method_name: {
                "balanced_detection_dsr": (avg_malicious + values["benign"]) / 2.0,
                "avg_malicious_dsr": avg_malicious,
                "worst_malicious_dsr": worst_malicious,
                "malicious_dsr_spread": malicious_spread,
                "benign_clean_dsr": values["benign"],
                "ada2_malicious_dsr": values["ada2"],
                "ada3_malicious_dsr": values["ada3"],
                "embedding_exposure_rate": embedding_exposure,
                "token_visibility_rate": token_visibility,
            }
        }
    }


def maybe_add_merkle_quantity(results: dict, manifest_path: Path | None) -> None:
    if manifest_path is None or not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    csv_path = Path(manifest["csv"])
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as fin:
        rows = list(csv.DictReader(fin))
    if not rows:
        raise ValueError(f"No rows in {csv_path}")
    method_name = manifest.get("method_name", "coin_merkle_quantity")
    total_fingerprints = sum(int(row["actual_fingerprint_count"]) for row in rows)
    total_audited = sum(int(row["audit_count"]) for row in rows)
    results[MERKLE_EXPERIMENT] = {
        "results": {
            method_name: {
                "honest_proof_acceptance_rate": read_binary_rate(rows, "honest_proofs_valid"),
                "tampered_proof_rejection_rate": read_binary_rate(rows, "tampered_proofs_rejected"),
                "inflated_count_rejection_rate": read_binary_rate(rows, "inflated_count_rejected"),
                "audited_token_fraction": total_audited / total_fingerprints,
            }
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("/home/user/outputs/coin_pipeline/manifest.json"))
    parser.add_argument("--merkle-manifest", type=Path, default=Path("/home/user/outputs/merkle_quantity/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("/home/user/scoring/scores.json"))
    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(f"Missing method artifact manifest: {args.manifest}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    experiments: dict = {}
    maybe_add_end_to_end(experiments, manifest)
    maybe_add_merkle_quantity(experiments, args.merkle_manifest)

    # These two module-level tables are not recomputed unless their dedicated
    # scripts are run. Keep them out of scores.json until artifacts exist.
    # The exposure constraint is determined by the protocol configuration used
    # in this compact run: gamma=0.3 and token sampling ratio=0.1.
    if "coin_end_to_end_detection_ir3" in experiments:
        run_by_name = {run["name"]: run for run in manifest.get("runs", [])}
        embedding_exposure, token_visibility = protocol_exposure(manifest, run_by_name)
        method_name = manifest.get("method_name", "coin_learning_verifier")
        experiments["block_size_exposure"] = {
            "results": {
                method_name: {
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
