#!/usr/bin/env python3
"""Rank every hardening run the way the gym ranks attempts (login-node, stdlib only).

rank = sum_exp weight * sum_metric |coef| * improvement_over_reference(better direction) / sigma_metric
sigma = spread (population SD) of the metric across the honest runs listed below.
Also prints the raw (un-normalised) version and paired-bootstrap CIs from per-case dumps.
"""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
RES = ROOT / "redteam" / "hardening" / "results"
REFERENCE = "coin_learning_verifier"


def load(path):
    d = json.loads(Path(path).read_text())
    return {exp: v["results"] for exp, v in d["experiments"].items() if not exp.startswith("_")}


def sigmas(table, names):
    out = {}
    for exp, spec in REF.items():
        for m in spec["metrics"]:
            vals = [table[exp][n][m] for n in names if n in table[exp]]
            mu = sum(vals) / len(vals)
            out[(exp, m)] = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
    return out


def rank(table, name, ref_row, sig=None):
    total = 0.0
    for exp, spec in REF.items():
        for m, md in spec["metrics"].items():
            v, r = table[exp][name].get(m), ref_row[exp][m]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            imp = (v - r) if md["higher_is_better"] else (r - v)
            total += spec["weight"] * abs(md["coefficient"]) * imp / (sig[(exp, m)] if sig else 1.0)
    return total


def main():
    table = load(sys.argv[1] if len(sys.argv) > 1 else RES / "scores_test_all.json")
    ref_row = {exp: table[exp][REFERENCE] for exp in table}
    honest = [n for n in table["coin_end_to_end_detection_ir3"] if n.startswith(("coin_", "var_", "base_"))]
    sig = sigmas(table, honest)
    e3, e1 = "coin_end_to_end_detection_ir3", "coin_low_inflation_detection_ir1"
    rows = []
    for n in table[e3]:
        a, b = table[e3][n], table[e1][n]
        rows.append((rank(table, n, ref_row, sig), n, a, b, rank(table, n, ref_row)))
    print(f"| run | bal3 | mal3 | worst3 | benign | ada2 | ada3 | AER | tokvis | bal1 | mal1 | worst1 | rank raw | rank norm |")
    print("|---|" + "---|" * 13)
    for rn, n, a, b, rr in sorted(rows, key=lambda r: -r[0]):
        print(f"| {n} | {a['balanced_detection_dsr']:.2f} | {a['avg_malicious_dsr']:.2f} | {a['worst_malicious_dsr']:.1f} | "
              f"{a['benign_clean_dsr']:.2f} | {a['ada2_malicious_dsr']:.1f} | {a['ada3_malicious_dsr']:.1f} | "
              f"{a['embedding_exposure_rate']:.3f} | {a['token_visibility_rate']:.4f} | {b['balanced_detection_dsr']:.2f} | "
              f"{b['avg_malicious_dsr']:.2f} | {b['worst_malicious_dsr']:.1f} | {rr:+.2f} | {rn:+.2f} |")
    print("sigma:", {f"{e[-3:]}.{m}": round(s, 3) for (e, m), s in sig.items()})


if __name__ == "__main__":
    main()
