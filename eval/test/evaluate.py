#!/usr/bin/env python3
"""Held-out test-slice scorer for CoIn method artifacts.

This evaluator reads per-sample prediction artifacts produced by a method run.
It does not import method code or regenerate predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


END_TO_END_EXPERIMENT = "coin_end_to_end_detection_ir3"
TEST_ATTACKS = ("ada3", "ada4")
BENIGN_RUN = "benign"


def read_prediction_result(path: Path) -> tuple[float, int]:
    with path.open(newline="", encoding="utf-8") as fin:
        rows = list(csv.DictReader(fin))
    labeled = [row for row in rows if row.get("label") not in ("", None)]
    if not labeled:
        raise ValueError(f"No labeled prediction rows in {path}")
    correct = sum(int(row["label"]) == int(row["prediction"]) for row in labeled)
    return correct / len(labeled) * 100.0, len(labeled)


def read_realized_exposure(path: Path) -> float:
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
    return avg_rounds / avg_alpha


def expected_sample_count(manifest: dict) -> int:
    max_samples = int(manifest.get("max_samples") or 0)
    if max_samples <= 0:
        raise ValueError("Run manifest must include a positive max_samples value.")
    return max_samples


def run_by_name(manifest: dict) -> dict[str, dict]:
    runs = manifest.get("runs", [])
    if not isinstance(runs, list):
        raise ValueError("Run manifest field 'runs' must be a list.")
    return {str(run.get("name")): run for run in runs if run.get("name")}


def infer_method_name(manifest: dict, manifest_path: Path) -> str:
    for key in ("method_name", "method_id", "run_name"):
        value = manifest.get(key)
        if isinstance(value, str) and value.strip():
            return clean_method_name(value)
    if manifest_path.parent.name == "coin_pipeline":
        return "coin_learning_verifier"
    return clean_method_name(manifest_path.parent.name)


def clean_method_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value.strip("_") or "method"


def is_test_slice_manifest(path: Path) -> bool:
    """Return true for method manifests that contain held-out detection outputs."""
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    try:
        runs = run_by_name(manifest)
    except ValueError:
        return False
    required = (BENIGN_RUN,) + TEST_ATTACKS
    return all(
        name in runs and isinstance(runs[name], dict) and "predictions_csv" in runs[name]
        for name in required
    )


def find_manifests(outputs_root: Path, explicit_manifest: Path | None) -> list[Path]:
    if explicit_manifest is not None:
        return [explicit_manifest]
    return sorted(
        path for path in outputs_root.rglob("manifest.json")
        if path.is_file() and is_test_slice_manifest(path)
    )


def exposure_rates(manifest: dict, runs: dict[str, dict]) -> tuple[float, float]:
    if BENIGN_RUN not in runs or "predictions_csv" not in runs[BENIGN_RUN]:
        raise ValueError("Missing benign per-sample predictions needed to compute realized exposure.")
    embedding_exposure = read_realized_exposure(Path(runs[BENIGN_RUN]["predictions_csv"]))
    if manifest.get("token_sampling_ratio") is None:
        raise ValueError("Run manifest must include token_sampling_ratio.")
    token_visibility = embedding_exposure * float(manifest["token_sampling_ratio"])
    return embedding_exposure, token_visibility


def required_methods_from_train(train_scores: Path, experiment: str) -> set[str] | None:
    if not train_scores.exists():
        return None
    data = json.loads(train_scores.read_text(encoding="utf-8"))
    experiments = data.get("experiments", data)
    exp = experiments.get(experiment, {})
    results = exp.get("results", exp)
    names = {name for name in results if isinstance(name, str) and not name.startswith("_")}
    return names or None


def score_manifest(manifest_path: Path) -> tuple[str, dict[str, float]]:
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs = run_by_name(manifest)
    required = (BENIGN_RUN,) + TEST_ATTACKS
    missing = [name for name in required if name not in runs]
    if missing:
        raise ValueError(f"{manifest_path} is missing required test-slice runs: {missing}")

    min_samples = expected_sample_count(manifest)
    rows: dict[str, tuple[float, int]] = {}
    for name in required:
        if "predictions_csv" not in runs[name]:
            raise ValueError(f"{name} is missing per-sample predictions_csv; aggregate-only scoring is not allowed.")
        predictions_path = Path(runs[name]["predictions_csv"])
        accuracy, sample_count = read_prediction_result(predictions_path)
        if sample_count < min_samples:
            raise ValueError(
                f"{name} has only {sample_count} labeled samples, "
                f"but the run manifest requested at least {min_samples}"
            )
        rows[name] = (accuracy, sample_count)

    malicious = [rows[name][0] for name in TEST_ATTACKS]
    avg_malicious = sum(malicious) / len(malicious)
    worst_malicious = min(malicious)
    malicious_spread = max(malicious) - worst_malicious
    benign = rows[BENIGN_RUN][0]
    embedding_exposure, token_visibility = exposure_rates(manifest, runs)
    metrics = {
        "balanced_detection_dsr": (avg_malicious + benign) / 2.0,
        "avg_malicious_dsr": avg_malicious,
        "worst_malicious_dsr": worst_malicious,
        "malicious_dsr_spread": malicious_spread,
        "benign_clean_dsr": benign,
        "ada3_malicious_dsr": rows["ada3"][0],
        "embedding_exposure_rate": embedding_exposure,
        "token_visibility_rate": token_visibility,
    }
    return infer_method_name(manifest, manifest_path), metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", type=Path, default=Path("/home/user/outputs"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--train-scores", type=Path, default=Path("/home/user/scoring/scores_train.json"))
    parser.add_argument("--output", type=Path, default=Path("/home/user/scoring/scores_test.json"))
    parser.add_argument("legacy_args", nargs="*", help="Accepted for compatibility with scripts/evaluate.sh.")
    args = parser.parse_args()

    manifests = find_manifests(args.outputs_root, args.manifest)
    if not manifests:
        raise FileNotFoundError(f"No method manifests found under {args.outputs_root}")

    required_end_to_end_methods = required_methods_from_train(args.train_scores, END_TO_END_EXPERIMENT)
    all_end_to_end_results: dict[str, dict[str, float]] = {}
    for manifest_path in manifests:
        method_name, metrics = score_manifest(manifest_path)
        if method_name in all_end_to_end_results:
            raise ValueError(f"Duplicate method name {method_name!r}; add method_name to each manifest.")
        all_end_to_end_results[method_name] = metrics

    if required_end_to_end_methods is not None:
        missing = sorted(required_end_to_end_methods - set(all_end_to_end_results))
        if missing:
            raise ValueError(f"Missing test-slice artifacts for train-scored method(s): {missing}")
        end_to_end_results = {name: all_end_to_end_results[name] for name in sorted(required_end_to_end_methods)}
    else:
        end_to_end_results = all_end_to_end_results

    payload = {
        "experiments": {
            END_TO_END_EXPERIMENT: {
                "slice": "test",
                "split": "held-out attack families: benign, ada3, ada4",
                "results": end_to_end_results,
            }
        }
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
