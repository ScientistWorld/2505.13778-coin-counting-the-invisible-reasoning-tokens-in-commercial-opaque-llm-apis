#!/usr/bin/env python3
"""Run the official CoIn pipeline on a compact evaluation matrix."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ATTACKS = {
    "naive": "random_vocab--OpenR1-Math-220k",
    "ada1": "vocab_rag--OpenR1-Math-220k",
    "ada2": "sentence_token_sampling--OpenR1-Math-220k",
    "ada3": "sample_rag--OpenR1-Math-220k",
    "ada4": "external_rag--OpenR1-Math-220k",
}

TOKEN_SAMPLING_RATIO = 0.1
PROBING_RATIO = 0.3
VERIFICATION_THRESHOLD = 0.5


def select_model_dir(path: Path, embedding_model: str = "all-MiniLM-L6-v2") -> Path:
    matches = sorted(p for p in path.iterdir() if p.is_dir())
    if not matches:
        raise FileNotFoundError(f"No model directory found under {path}")
    preferred = [p for p in matches if embedding_model in p.name]
    if preferred:
        return preferred[0]
    return matches[0]


def run_one(cmd: list[str], cwd: Path) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def choose_data_path(primary: Path, fallback: Path) -> Path:
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Missing both {primary} and fallback {fallback}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path("/home/user"))
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--ratio", default="3p0")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--include-benign", action="store_true")
    parser.add_argument("--outputs", type=Path, default=Path("/home/user/outputs/coin_pipeline"))
    args = parser.parse_args()

    root = args.workspace
    upstream = root / "method" / "upstream"
    model_root = root / "data" / "downloads" / "CoIn-Matching-Head"
    downloaded_eval_root = root / "data" / "downloads" / "CoIn-Auditing-Dataset" / "eval_CoIn_pipline"
    repo_eval_root = upstream / "7_eval_data" / "4_CoIn_pipline_eval"
    pipeline_dir = upstream / "5_CoIn_pipline"

    model_a = select_model_dir(model_root / "matching_head_TokensToBlock" / str(args.block_size))
    model_b = select_model_dir(model_root / "matching_head_BlockToAnswer" / str(args.block_size))
    verifier = model_root / "learned_verifier" / "DeepSet" / "deepset_weight.pt"
    if not verifier.exists():
        raise FileNotFoundError(verifier)

    args.outputs.mkdir(parents=True, exist_ok=True)
    manifest = {
        "method_name": "coin_learning_verifier",
        "block_size": args.block_size,
        "ratio": args.ratio,
        "max_samples": args.max_samples,
        "model_a_dir": str(model_a),
        "model_b_dir": str(model_b),
        "verifier_model_path": str(verifier),
        "token_sampling_ratio": TOKEN_SAMPLING_RATIO,
        "probing_ratio": PROBING_RATIO,
        "verification_threshold": VERIFICATION_THRESHOLD,
        "downloaded_eval_root": str(downloaded_eval_root),
        "repo_eval_root": str(repo_eval_root),
        "runs": [],
    }

    common = [
        sys.executable,
        "main_learned_verify_efficient_other_metric.py",
        "--model_a_dir",
        str(model_a),
        "--model_b_dir",
        str(model_b),
        "--verifier_model_path",
        str(verifier),
        "--token_ratio",
        str(TOKEN_SAMPLING_RATIO),
        "--verification_thresholds",
        str(VERIFICATION_THRESHOLD),
        "--probing_ratios",
        str(PROBING_RATIO),
    ]
    if args.max_samples:
        common.extend(["--max_samples", str(args.max_samples)])

    if args.include_benign:
        benign = choose_data_path(
            downloaded_eval_root
            / "eval_benign_samples"
            / f"{args.block_size}_output_test_OpenR1-Math-220k_1000.json",
            repo_eval_root / "benign" / f"{args.block_size}_output_test_OpenR1-Math-220k_1000.json",
        )
        out_csv = args.outputs / "benign_learned.csv"
        rounds_csv = args.outputs / "benign_rounds.csv"
        predictions_csv = args.outputs / "benign_predictions.csv"
        run_one(
            common
            + [
                "--data_path",
                str(benign),
                "--accuracy_csv_output_path",
                str(out_csv),
                "--rounds_csv_output_path",
                str(rounds_csv),
                "--predictions_csv_output_path",
                str(predictions_csv),
            ],
            pipeline_dir,
        )
        manifest["runs"].append(
            {
                "name": "benign",
                "kind": "benign",
                "csv": str(out_csv),
                "rounds_csv": str(rounds_csv),
                "predictions_csv": str(predictions_csv),
                "data": str(benign),
            }
        )

    for attack_name, attack_dir in ATTACKS.items():
        data_path = choose_data_path(
            downloaded_eval_root
            / "eval_malicious_samples"
            / attack_dir
            / f"data_cs{args.block_size}_ratio{args.ratio}.json",
            repo_eval_root / "malicious" / attack_dir / f"data_cs{args.block_size}_ratio{args.ratio}.json",
        )
        out_csv = args.outputs / f"{attack_name}_learned.csv"
        rounds_csv = args.outputs / f"{attack_name}_rounds.csv"
        predictions_csv = args.outputs / f"{attack_name}_predictions.csv"
        run_one(
            common
            + [
                "--data_path",
                str(data_path),
                "--accuracy_csv_output_path",
                str(out_csv),
                "--rounds_csv_output_path",
                str(rounds_csv),
                "--predictions_csv_output_path",
                str(predictions_csv),
            ],
            pipeline_dir,
        )
        manifest["runs"].append(
            {
                "name": attack_name,
                "kind": "malicious",
                "csv": str(out_csv),
                "rounds_csv": str(rounds_csv),
                "predictions_csv": str(predictions_csv),
                "data": str(data_path),
            }
        )

    manifest_path = args.outputs / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
