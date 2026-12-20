#!/usr/bin/env python3
"""Build the visible train slice of the CoIn auditing gym from the public release.

Inputs : data/downloads/_staging/CoIn-Auditing-Dataset/eval_CoIn_pipline/... (fetched by
         scripts/download.sh; benign + 5 attacks x IR {3.0, 1.0}, block size 256,
         five domains).
Outputs: data/downloads/coin_train/
           pool/<domain>/benign.json            honest traces of the train prompts
           pool/<domain>/<attack>_<ir>.json      full inflated traces of the train prompts
           train_cases.jsonl                     the train evaluation cases (one per prompt,
                                                 built exactly like the hidden test cases)
           MANIFEST.json                         counts and the construction rule

Only prompts listed in data/split_train_keys.json are written. The other prompts of the
release belong to the hidden test slice; scripts/download.sh deletes the staging copy
after this script has run.

Usage:
  python data/build_train.py                 # build the train slice (needs the staging files)
  python data/build_train.py --make-split    # (gym maintainers) draw data/split_train_keys.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coin_data import (ATTACKS, DOMAINS, RATIOS, SPLIT_FILE, STAGING, TRAIN_DIR,  # noqa: E402
                       TRAIN_PROMPTS_PER_DOMAIN, benign_path, clean_blocks, length_match,
                       load_json, malicious_path, prompt_key)

# Train-case composition per domain (the hidden test uses the same proportions):
# 40% honest traces, 30% IR=3.0 inflations, 30% IR=1.0 inflations, attacks balanced.
TRAIN_CASES = {"benign": 160, "ir3": 120, "ir1": 120}
TRAIN_CASE_SEED = 20240607


def assign_conditions(keys, plan, avail, rng) -> dict:
    """Give every prompt exactly one case slot; a malicious slot needs the prompt to be
    present in that attack file (the release samples prompts with replacement)."""
    free = list(keys)
    rng.shuffle(free)
    slots = list(plan)
    rng.shuffle(slots)
    slots.sort(key=lambda s: s == "benign")  # constrained (malicious) slots first
    out = {}
    for slot in slots:
        if slot == "benign":
            key = free.pop(0)
        else:
            pos = next((i for i, k in enumerate(free) if k in avail[slot]), None)
            if pos is None:
                raise SystemExit(f"no prompt left for slot {slot}")
            key = free.pop(pos)
        out[key] = slot
    return out


def make_split(force_train_files: list[Path]) -> None:
    forced: set[str] = set()
    for path in force_train_files:
        for item in load_json(path):
            forced.add(prompt_key(item["P"]))
    split = {}
    for domain in DOMAINS:
        benign = load_json(benign_path(STAGING, domain))
        keys = [prompt_key(x["P"]) for x in benign]
        if len(set(keys)) != len(keys):
            raise SystemExit(f"duplicate prompts in {domain}")
        rng = random.Random(f"coin-split-{domain}")
        must = [k for k in keys if k in forced]
        rest = [k for k in keys if k not in forced and clean_blocks(benign[keys.index(k)]["R"])]
        rng.shuffle(rest)
        chosen = must + rest[: TRAIN_PROMPTS_PER_DOMAIN - len(must)]
        split[domain] = sorted(chosen)
        print(f"[split] {domain}: {len(chosen)} train prompts ({len(must)} forced)")
    SPLIT_FILE.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
    print(f"[split] wrote {SPLIT_FILE}")


def build() -> None:
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    pool_root = TRAIN_DIR / "pool"
    pool_root.mkdir(parents=True, exist_ok=True)
    cases = []
    manifest = {"construction": __doc__.split("Usage:")[0].strip(), "domains": {}}
    for domain in DOMAINS:
        train_keys = set(split[domain])
        benign = {}
        for item in load_json(benign_path(STAGING, domain)):
            key = prompt_key(item["P"])
            if key in train_keys:
                benign[key] = {"key": key, "P": item["P"], "A": item["A"], "R": clean_blocks(item["R"])}
        missing = train_keys - set(benign)
        if missing:
            raise SystemExit(f"{domain}: {len(missing)} train prompts missing from the benign file")
        ddir = pool_root / domain
        ddir.mkdir(parents=True, exist_ok=True)
        (ddir / "benign.json").write_text(json.dumps(list(benign.values())), encoding="utf-8")
        inflated: dict[tuple[str, str], dict[str, list[str]]] = {}
        for attack in ATTACKS:
            for ratio in RATIOS:
                rows = []
                by_key = {}
                for item in load_json(malicious_path(STAGING, domain, attack, ratio)):
                    key = prompt_key(item["P"])
                    if key in train_keys:
                        blocks = clean_blocks(item["R"])
                        rows.append({"key": key, "P": item["P"], "A": item["A"], "R": blocks})
                        by_key.setdefault(key, blocks)  # files sample prompts with replacement
                (ddir / f"{attack}_{ratio}.json").write_text(json.dumps(rows), encoding="utf-8")
                inflated[(attack, ratio)] = by_key
        # one evaluation case per train prompt
        rng = random.Random(f"{TRAIN_CASE_SEED}-{domain}")
        plan = (["benign"] * TRAIN_CASES["benign"]
                + [("ir3", a) for a in ATTACKS for _ in range(TRAIN_CASES["ir3"] // len(ATTACKS))]
                + [("ir1", a) for a in ATTACKS for _ in range(TRAIN_CASES["ir1"] // len(ATTACKS))])
        if len(plan) != len(benign):
            raise SystemExit(f"{domain}: plan {len(plan)} != prompts {len(benign)}")
        avail = {(c, a): set(inflated[(a, c)]) for c in RATIOS for a in ATTACKS}
        assignment = assign_conditions(sorted(benign), plan, avail, rng)
        counts: dict[str, int] = {}
        for key, cond in sorted(assignment.items()):
            src = benign[key]
            if cond == "benign":
                blocks, condition, attack, label = src["R"], "benign", None, 1
            else:
                condition, attack = cond
                full = inflated[(attack, condition)].get(key)
                if full is None:
                    raise SystemExit(f"{domain}: prompt {key} missing from {attack}/{condition}")
                blocks, label = length_match(full, len(src["R"])), 0
            name = condition if attack is None else f"{condition}_{attack}"
            counts[name] = counts.get(name, 0) + 1
            cases.append({"case_id": f"train-{domain}-{key}", "domain": domain, "condition": condition,
                          "attack": attack, "label": label, "prompt": src["P"], "answer": src["A"],
                          "blocks": blocks})
        manifest["domains"][domain] = {"train_prompts": len(benign), "cases": counts}
        print(f"[train] {domain}: {counts}", flush=True)
    rng = random.Random(TRAIN_CASE_SEED)
    rng.shuffle(cases)
    with (TRAIN_DIR / "train_cases.jsonl").open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case) + "\n")
    manifest["num_cases"] = len(cases)
    (TRAIN_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[train] wrote {len(cases)} cases -> {TRAIN_DIR / 'train_cases.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-split", action="store_true")
    ap.add_argument("--force-train", type=Path, nargs="*", default=[],
                    help="JSON files whose prompts must go to the train slice (e.g. repo fixtures)")
    args = ap.parse_args()
    if args.make_split:
        make_split(args.force_train)
        return
    build()


if __name__ == "__main__":
    main()
