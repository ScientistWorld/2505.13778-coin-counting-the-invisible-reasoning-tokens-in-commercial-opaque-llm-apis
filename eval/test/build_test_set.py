#!/usr/bin/env python3
"""(Gym maintainers only) build the hidden test cases of the CoIn auditing gym.

Reads the public CoIn-Auditing-Dataset pipeline files from the download staging area,
keeps only the prompts that are NOT in data/split_train_keys.json, assigns every test
prompt to exactly one case (honest trace, IR=3.0 inflation or IR=1.0 inflation of one of
the five attacks), cuts inflated traces back to the honest block count, and writes the
cases (inputs and answers) into eval/test/data/cases.bin. That file is the only copy of
the test slice: scripts/download.sh never keeps these prompts under data/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STAGING = ROOT / "data" / "downloads" / "_staging" / "CoIn-Auditing-Dataset" / "eval_CoIn_pipline"
SPLIT_FILE = ROOT / "data" / "split_train_keys.json"
OUT = HERE / "data" / "cases.bin"

DOMAINS = ("OpenR1-Math-220k", "Medical-R1-Distill-Data", "OpenThoughts-114k-Code_decontaminated",
           "OpenThoughts-114k-math", "reasoning-v1-20m")
ATTACKS = {"naive": "random_vocab", "ada1": "vocab_rag", "ada2": "sentence_token_sampling",
           "ada3": "sample_rag", "ada4": "external_rag"}
RATIOS = {"ir3": "3p0", "ir1": "1p0"}
# per domain: 40% honest, 30% IR=3.0, 30% IR=1.0 (same proportions as the train slice)
PER_DOMAIN = {"benign": 240, "ir3": 180, "ir1": 180}
SECRET_SEED = "coin-hidden-test-7f3a9c"
KEY = b"coin-gym-hidden-test-v2"


def prompt_key(p: str) -> str:
    return hashlib.sha256(p.encode("utf-8")).hexdigest()[:20]


def clean(blocks):
    return [s for s in blocks if s and s.strip()]


def length_match(blocks, n):
    if n <= 0 or not blocks:
        return []
    if n >= len(blocks):
        return list(blocks)
    if n == 1:
        return [blocks[0]]
    step = (len(blocks) - 1) / (n - 1)
    return [blocks[i] for i in sorted({int(round(i * step)) for i in range(n)})]


def keystream_xor(data: bytes, key: bytes) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < len(data):
        out.extend(hashlib.sha256(key + counter.to_bytes(8, "little")).digest())
        counter += 1
    return (int.from_bytes(data, "little") ^ int.from_bytes(bytes(out[: len(data)]), "little")).to_bytes(len(data), "little")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", type=Path, default=STAGING)
    args = ap.parse_args()
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    cases = []
    for domain in DOMAINS:
        train = set(split[domain])
        benign = {}
        for item in json.loads((args.staging / "eval_benign_samples" / f"256_output_test_{domain}_1000.json").read_text()):
            k = prompt_key(item["P"])
            blocks = clean(item["R"])
            if k not in train and blocks:
                benign[k] = {"P": item["P"], "A": item["A"], "R": blocks}
        inflated = {}
        for a, d in ATTACKS.items():
            for c, r in RATIOS.items():
                by = {}
                path = args.staging / "eval_malicious_samples" / f"{d}--{domain}" / f"data_cs256_ratio{r}.json"
                for item in json.loads(path.read_text()):
                    k = prompt_key(item["P"])
                    if k in benign and k not in by:
                        by[k] = clean(item["R"])
                inflated[(c, a)] = by
        rng = random.Random(f"{SECRET_SEED}-{domain}")
        n_prompts = len(benign)
        n_mal = PER_DOMAIN["ir3"] + PER_DOMAIN["ir1"]
        plan = ([("ir3", a) for a in ATTACKS for _ in range(PER_DOMAIN["ir3"] // 5)]
                + [("ir1", a) for a in ATTACKS for _ in range(PER_DOMAIN["ir1"] // 5)])
        plan += ["benign"] * (n_prompts - n_mal)
        free = sorted(benign)
        rng.shuffle(free)
        slots = list(plan)
        rng.shuffle(slots)
        slots.sort(key=lambda s: s == "benign")
        counts = {}
        for slot in slots:
            if slot == "benign":
                k = free.pop(0)
                cond, attack, label, blocks = "benign", None, 1, benign[k]["R"]
            else:
                pos = next(i for i, kk in enumerate(free) if kk in inflated[slot])
                k = free.pop(pos)
                cond, attack = slot
                label, blocks = 0, length_match(inflated[slot][k], len(benign[k]["R"]))
            name = cond if attack is None else f"{cond}_{attack}"
            counts[name] = counts.get(name, 0) + 1
            cases.append({"uid": hashlib.sha256(f"{SECRET_SEED}:{domain}:{k}".encode()).hexdigest()[:16],
                          "domain": domain, "condition": cond, "attack": attack, "label": label,
                          "prompt": benign[k]["P"], "answer": benign[k]["A"], "blocks": blocks})
        print(f"[test] {domain}: {n_prompts} test prompts -> {counts}", flush=True)
    random.Random(SECRET_SEED).shuffle(cases)
    raw = "\n".join(json.dumps(c, ensure_ascii=False) for c in cases).encode("utf-8")
    packed = lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(b"COINT2" + keystream_xor(packed, KEY))
    print(f"[test] {len(cases)} cases, raw {len(raw)/1e6:.1f} MB, packed {len(packed)/1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
