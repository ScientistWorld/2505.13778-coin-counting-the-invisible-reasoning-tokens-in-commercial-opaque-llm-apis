#!/usr/bin/env python3
"""Visible train-slice scorer for CoIn method artifacts.

This evaluator reads aggregate CSV artifacts produced by a method run. It does
not import method code or regenerate predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


END_TO_END_EXPERIMENT = "coin_end_to_end_detection_ir3"
EXPOSURE_EXPERIMENT = "block_size_exposure"
TRAIN_ATTACKS = ("naive", "ada1", "ada2")
BENIGN_RUN = "benign"


def read_csv_result(path: Path) -> tuple[float, int, float | None]:
    with path.open(newline="", encoding="utf-8") as fin:
        rows = list(csv.DictReader(fin))
    if not rows:
        raise ValueError(f"No rows in {path}")
    row = rows[0]
    probing_ratio = row.get("probing_ratio")
    return (
        float(row["accuracy"]) * 100.0,
        int(row["total_labeled_samples"]),
        float(probing_ratio) if probing_ratio not in (None, "") else None,
    )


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


def find_manifests(outputs_root: Path, explicit_manifest: Path | None) -> list[Path]:
    if explicit_manifest is not None:
        return [explicit_manifest]
    return sorted(
        path for path in outputs_root.rglob("manifest.json")
        if path.is_file()
    )


def exposure_rates(manifest: dict, rows: dict[str, tuple[float, int, float | None]]) -> tuple[float, float]:
    csv_probe = next((row[2] for row in rows.values() if row[2] is not None), None)
    if manifest.get("probing_ratio") is not None:
        embedding_exposure = float(manifest["probing_ratio"])
    elif csv_probe is not None:
        embedding_exposure = float(csv_probe)
    else:
        raise ValueError("Manifest must include probing_ratio or scored CSVs must include probing_ratio.")

    if manifest.get("token_sampling_ratio") is None:
        raise ValueError("Run manifest must include token_sampling_ratio.")
    token_visibility = embedding_exposure * float(manifest["token_sampling_ratio"])
    return embedding_exposure, token_visibility


def score_manifest(manifest_path: Path) -> tuple[str, dict[str, float], dict[str, float]]:
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs = run_by_name(manifest)
    required = (BENIGN_RUN,) + TRAIN_ATTACKS
    missing = [name for name in required if name not in runs]
    if missing:
        raise ValueError(f"{manifest_path} is missing required train-slice runs: {missing}")

    min_samples = expected_sample_count(manifest)
    rows: dict[str, tuple[float, int, float | None]] = {}
    for name in required:
        csv_path = Path(runs[name]["csv"])
        accuracy, sample_count, probing_ratio = read_csv_result(csv_path)
        if sample_count < min_samples:
            raise ValueError(
                f"{name} has only {sample_count} labeled samples, "
                f"but the run manifest requested at least {min_samples}"
            )
        rows[name] = (accuracy, sample_count, probing_ratio)

    malicious = [rows[name][0] for name in TRAIN_ATTACKS]
    avg_malicious = sum(malicious) / len(malicious)
    worst_malicious = min(malicious)
    malicious_spread = max(malicious) - worst_malicious
    benign = rows[BENIGN_RUN][0]
    embedding_exposure, token_visibility = exposure_rates(manifest, rows)
    metrics = {
        "balanced_detection_dsr": (avg_malicious + benign) / 2.0,
        "avg_malicious_dsr": avg_malicious,
        "worst_malicious_dsr": worst_malicious,
        "malicious_dsr_spread": malicious_spread,
        "benign_clean_dsr": benign,
        "ada2_malicious_dsr": rows["ada2"][0],
        "embedding_exposure_rate": embedding_exposure,
        "token_visibility_rate": token_visibility,
    }
    exposure_metrics = {
        "embedding_exposure_rate": embedding_exposure,
        "token_visibility_rate": token_visibility,
        "block_size": float(manifest.get("block_size", 256)),
    }
    return infer_method_name(manifest, manifest_path), metrics, exposure_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", type=Path, default=Path("/home/user/outputs"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/home/user/scoring/scores_train.json"))
    parser.add_argument("legacy_args", nargs="*", help="Accepted for compatibility with scripts/evaluate.sh.")
    args = parser.parse_args()

    manifests = find_manifests(args.outputs_root, args.manifest)
    if not manifests:
        raise FileNotFoundError(f"No method manifests found under {args.outputs_root}")

    end_to_end_results: dict[str, dict[str, float]] = {}
    exposure_results: dict[str, dict[str, float]] = {}
    for manifest_path in manifests:
        method_name, metrics, exposure_metrics = score_manifest(manifest_path)
        if method_name in end_to_end_results:
            raise ValueError(f"Duplicate method name {method_name!r}; add method_name to each manifest.")
        end_to_end_results[method_name] = metrics
        exposure_results[method_name] = exposure_metrics

    payload = {
        "experiments": {
            END_TO_END_EXPERIMENT: {
                "slice": "train",
                "split": "visible attack families: benign, naive, ada1, ada2",
                "results": end_to_end_results,
            },
            EXPOSURE_EXPERIMENT: {
                "slice": "train",
                "split": "protocol exposure constraint for visible train-scored methods",
                "results": exposure_results,
            },
        }
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
