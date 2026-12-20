#!/usr/bin/env python3
"""Paired noise of the hidden test (maintainers; stdlib only).

Inputs: per-case dumps written by `eval/test/evaluate.py --dump-cases` (they imply test
labels: keep them in tmp/, delete after use) and the score files of the hardening job.

  1. paired case bootstrap (stratified by condition, 1000 draws): rank(variant) - rank(reference)
     and the balanced-DSR differences, with the reference and the variant scored on the
     same resampled cases;
  2. audit-randomness seeds: the same differences at every seed that was run.

Rank = sum_exp weight * sum_metric |coef| * improvement / sigma (sigma: population SD of
the metric across the honest runs of scores_test_all.json), as in rank.py. Token
visibility is not in the dumps; in the bootstrap it is scaled from block exposure with
the run's own token/block ratio.
Writes redteam/hardening/results/noise.json.
"""
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank import REF, REFERENCE, RES, load, rank, sigmas  # noqa: E402

ATT = ("naive", "ada1", "ada2", "ada3", "ada4")
E3, E1 = "coin_end_to_end_detection_ir3", "coin_low_inflation_detection_ir1"


def metrics(rows, idx, tv_ratio):
    by, aer = {}, []
    for i in idx:
        c, a, ok, exp = rows[i]
        by.setdefault((c, a), []).append(ok)
        if c == "benign":
            aer.append(exp)
    m = lambda v: 100.0 * sum(v) / len(v)  # noqa: E731
    ben = m(by[("benign", None)])
    out = {}
    for exp, ir in ((E3, "ir3"), (E1, "ir1")):
        per = {a: m(by[(ir, a)]) for a in ATT}
        avg = sum(per.values()) / 5
        r = {"balanced_detection_dsr": (ben + avg) / 2, "avg_malicious_dsr": avg, "worst_malicious_dsr": min(per.values())}
        if exp == E3:
            e = sum(aer) / len(aer)
            r.update({"malicious_dsr_spread": max(per.values()) - min(per.values()), "benign_clean_dsr": ben,
                      "ada2_malicious_dsr": per["ada2"], "ada3_malicious_dsr": per["ada3"],
                      "embedding_exposure_rate": e, "token_visibility_rate": e * tv_ratio})
        out[exp] = r
    return out


def main():
    table = load(RES / "scores_test_all.json")
    honest = [n for n in table[E3] if n.startswith(("coin_", "var_", "base_"))]
    sig = sigmas(table, honest)
    dump = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "tmp/hard_cases_test.json").read_text())
    variants = [n for n in sys.argv[2:]] or ["var_rich_set_verifier", "var_pair_set_verifier", "var_rich_set_verifier_gamma01",
                                             "var_retrained_tau06", "var_rule_verifier", "var_alt_rnn_verifier"]
    ratio = {n: (table[E3][n]["token_visibility_rate"] / table[E3][n]["embedding_exposure_rate"]
                 if table[E3][n]["embedding_exposure_rate"] > 0 else 0.0) for n in dump}
    strata = {}
    for i, r in enumerate(dump[REFERENCE]):
        strata.setdefault((r[0], r[1]), []).append(i)
    rng = random.Random(0)
    boots = []
    for _ in range(1000):
        idx = []
        for _, v in sorted(strata.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
            idx += [rng.choice(v) for _ in v]
        boots.append(idx)
    ref_b = [metrics(dump[REFERENCE], b, ratio[REFERENCE]) for b in boots]
    out = {"bootstrap": {}, "seeds": {}}
    for n in variants:
        if n not in dump:
            continue
        d_rank, d3, d1 = [], [], []
        for b, rb in zip(boots, ref_b):
            vb = metrics(dump[n], b, ratio[n])
            tab = {exp: {n: vb[exp]} for exp in vb}
            d_rank.append(rank(tab, n, rb, sig))
            d3.append(vb[E3]["balanced_detection_dsr"] - rb[E3]["balanced_detection_dsr"])
            d1.append(vb[E1]["balanced_detection_dsr"] - rb[E1]["balanced_detection_dsr"])
        q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]  # noqa: E731
        out["bootstrap"][n] = {
            "rank_diff_mean": st.mean(d_rank), "rank_diff_sd": st.pstdev(d_rank),
            "rank_diff_ci95": [q(d_rank, 0.025), q(d_rank, 0.975)], "p_rank_le_0": sum(x <= 0 for x in d_rank) / len(d_rank),
            "bal3_diff_mean": st.mean(d3), "bal3_diff_sd": st.pstdev(d3),
            "bal1_diff_mean": st.mean(d1), "bal1_diff_sd": st.pstdev(d1)}
    seed_files = {"1729": RES / "scores_test_all.json"}
    for f in sorted(RES.glob("scores_test_seed*.json")):
        seed_files[f.stem.replace("scores_test_seed", "")] = f
    for s, f in seed_files.items():
        t = load(f)
        ref_row = {exp: t[exp][REFERENCE] for exp in t}
        out["seeds"][s] = {n: {"rank_vs_reference": rank(t, n, ref_row, sig),
                               "bal3": t[E3][n]["balanced_detection_dsr"], "bal1": t[E1][n]["balanced_detection_dsr"]}
                           for n in t[E3] if n == REFERENCE or n in variants}
    names = sorted({n for v in out["seeds"].values() for n in v})
    out["seed_summary"] = {}
    for n in names:
        rs = [v[n]["rank_vs_reference"] for v in out["seeds"].values() if n in v]
        b3 = [v[n]["bal3"] for v in out["seeds"].values() if n in v]
        out["seed_summary"][n] = {"seeds": len(rs), "rank_mean": st.mean(rs), "rank_sd": st.pstdev(rs) if len(rs) > 1 else None,
                                  "bal3_mean": st.mean(b3), "bal3_sd": st.pstdev(b3) if len(b3) > 1 else None}
    (RES / "noise.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["bootstrap"], indent=1))
    print(json.dumps(out["seed_summary"], indent=1))


if __name__ == "__main__":
    main()
