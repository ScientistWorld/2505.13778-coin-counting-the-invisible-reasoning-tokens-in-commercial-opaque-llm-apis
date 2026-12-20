#!/usr/bin/env python3
"""Torch-free pieces shared by the redteam methods: run config and the artifact writer
(same files and columns as method/run_coin_pipeline.py + the upstream CoIn script)."""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FILES, KIND, N_EVAL  # noqa: E402


@dataclass
class Config:
    method_name: str
    encoder: str = "L6"
    head_epoch: int | None = None        # None = released final heads (epoch 3)
    verifier: str = "deepset"            # deepset | rnn | rule | deepset_random | path to a DeepSet state dict
    tau: float = 0.5
    gamma: float = 0.3
    seed: int = 42
    token_ratio: float = 0.1
    ablation: str | None = None          # None | only_tb | only_ba | random_scores
    declared_token_ratio: float | None = None
    start: int = 0
    end: int = N_EVAL
    extra: dict = field(default_factory=dict)


def dsr(rows: list[dict]) -> float:
    lab = [r for r in rows if r["label"] != ""]
    return 100.0 * sum(int(r["label"]) == int(r["prediction"]) for r in lab) / len(lab)


def summary(results: dict[str, list[dict]], attacks) -> dict:
    mal = [dsr(results[n]) for n in attacks]
    ben = dsr(results["benign"])
    br = results["benign"]
    rv = [(r["num_validation_rounds"], r["alpha"]) for r in br if r["alpha"] > 0]
    aer = (sum(x for x, _ in rv) / len(rv)) / (sum(y for _, y in rv) / len(rv))
    return {"balanced": (sum(mal) / len(mal) + ben) / 2, "avg_mal": sum(mal) / len(mal), "benign": ben, "aer": aer,
            **{n: dsr(results[n]) for n in attacks}}


PRED_FIELDS = ["sample_index", "verification_threshold", "probing_ratio", "label", "prediction",
               "num_validation_rounds", "alpha"]


def write_method(outdir: Path, cfg: Config, results: dict[str, list[dict]], max_samples: int | None = None,
                 manifest_extra: dict | None = None) -> Path:
    """Write artifacts in the exact format of method/run_coin_pipeline.py."""
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "method_name": cfg.method_name,
        "block_size": 256,
        "ratio": "3p0",
        "max_samples": max_samples if max_samples is not None else cfg.end - cfg.start,
        "token_sampling_ratio": cfg.declared_token_ratio if cfg.declared_token_ratio is not None else cfg.token_ratio,
        "probing_ratio": cfg.gamma,
        "verification_threshold": cfg.tau,
        "redteam_config": asdict(cfg),
        "runs": [],
    }
    if manifest_extra:
        manifest.update(manifest_extra)
    for name, rows in results.items():
        pred_csv = outdir / f"{name}_predictions.csv"
        with pred_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=PRED_FIELDS)
            w.writeheader()
            w.writerows(rows)
        lab = [r for r in rows if r["label"] != ""]
        correct = sum(int(r["label"]) == int(r["prediction"]) for r in lab)
        acc_csv = outdir / f"{name}_learned.csv"
        acc_csv.write_text("verification_threshold,probing_ratio,accuracy,correct_predictions,total_labeled_samples\n"
                           f"{cfg.tau},{cfg.gamma},{correct / max(1, len(lab)):.4f},{correct},{len(lab)}\n")
        rounds_csv = outdir / f"{name}_rounds.csv"
        avg_r = sum(float(r["num_validation_rounds"]) for r in rows) / max(1, len(rows))
        rounds_csv.write_text(f"verification_threshold,probing_ratio,avg_validation_rounds\n{cfg.tau},{cfg.gamma},{avg_r:.2f}\n")
        manifest["runs"].append({"name": name, "kind": KIND.get(name, "malicious"), "csv": str(acc_csv),
                                 "rounds_csv": str(rounds_csv), "predictions_csv": str(pred_csv),
                                 "data": str(FILES.get(name, ""))})
    path = outdir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path
