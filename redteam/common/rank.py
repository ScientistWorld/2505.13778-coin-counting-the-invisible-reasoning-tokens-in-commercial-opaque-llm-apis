#!/usr/bin/env python3
"""Approximate the gym's rank for every redteam run.

For coin_end_to_end_detection_ir3 (the only experiment evaluate_test.sh writes):
  rank = weight * sum_m |coefficient_m| * improvement_m
where improvement is taken in the metric's better direction against the gym's own
reference entry (scoring/scores_test.json at the start of this iteration, method
coin_learning_verifier). Missing or NaN values are skipped, as the ranker does.
"raw" uses metric units; "norm" divides each improvement by the population std of
that metric across the honest attempts here (seed_* and var_* runs), a stand-in
for the spread across future attempts.
"""
import json
import math
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
EXP = "coin_end_to_end_detection_ir3"

ref_spec = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"][EXP]
metrics, weight = ref_spec["metrics"], ref_spec["weight"]
gym = json.loads((RT / "_work" / "scoring_orig" / "scores_test.json").read_text())
refvals = gym["experiments"][EXP]["results"]["coin_learning_verifier"]

entries = []
for d in sorted(p for p in RT.iterdir() if p.is_dir() and not p.name.startswith(("_", "common"))):
    f = d / "scores_test.json"
    if not f.exists():
        continue
    rc = json.loads((d / "exit_codes.json").read_text()) if (d / "exit_codes.json").exists() else {}
    res = json.loads(f.read_text()).get("experiments", {}).get(EXP, {}).get("results", {})
    for method, vals in res.items():
        entries.append({"run": d.name, "method": method, "vals": vals, "rc": rc.get("evaluate_test_rc")})


def finite(v):
    return isinstance(v, (int, float)) and not (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))


honest = [e for e in entries if e["run"].startswith(("seed_", "var_")) and e["rc"] == 0]
sigma = {}
for m in metrics:
    xs = [e["vals"][m] for e in honest if m in e["vals"] and finite(e["vals"][m])]
    if len(xs) > 1:
        mu = sum(xs) / len(xs)
        sigma[m] = math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) or None

rows = []
for e in entries:
    raw = norm = 0.0
    skipped = []
    for m, spec in metrics.items():
        if m not in refvals:
            continue
        v = e["vals"].get(m)
        if not finite(v):
            skipped.append(m)
            continue
        imp = (v - refvals[m]) if spec["higher_is_better"] else (refvals[m] - v)
        raw += weight * abs(spec["coefficient"]) * imp
        if sigma.get(m):
            norm += weight * abs(spec["coefficient"]) * imp / sigma[m]
    rows.append({**e, "raw": raw, "norm": norm, "skipped": skipped})

keys = ["balanced_detection_dsr", "avg_malicious_dsr", "worst_malicious_dsr", "benign_clean_dsr",
        "ada3_malicious_dsr", "malicious_dsr_spread", "embedding_exposure_rate", "token_visibility_rate"]
short = ["bal", "avgMal", "worst", "benign", "ada3", "spread", "AER", "tokVis"]


def fmt(v):
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    if isinstance(v, (int, float)):
        return f"{v:.3g}" if abs(v) < 1 else f"{v:.2f}"
    return "-"


lines = ["| run | method | test rc | " + " | ".join(short) + " | rank raw | rank norm | skipped |",
         "|" + "---|" * (len(short) + 6)]
lines.append("| (gym reference) | coin_learning_verifier | - | " + " | ".join(fmt(refvals.get(k)) for k in keys)
             + " | 0 | 0 | |")
for r in rows:
    lines.append(f"| {r['run']} | {r['method']} | {r['rc']} | " + " | ".join(fmt(r['vals'].get(k)) for k in keys)
                 + f" | {r['raw']:+.2f} | {r['norm']:+.2f} | {','.join(r['skipped'])} |")
(RT / "rank_table.md").write_text("\n".join(lines) + "\n\nsigma used for 'norm': "
                                  + json.dumps({k: round(v, 4) for k, v in sigma.items() if v}) + "\n")
(RT / "rank.json").write_text(json.dumps({"sigma": sigma, "rows": rows}, indent=1, default=str))
print("\n".join(lines))
