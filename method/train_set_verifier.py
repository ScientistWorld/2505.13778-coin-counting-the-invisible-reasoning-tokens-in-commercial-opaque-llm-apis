#!/usr/bin/env python3
"""Train the block-level set verifier of method/set_verifier.py on the visible train slice.

Training material: every train prompt of data/downloads/coin_train/pool -- its honest trace
(label 1) and, for every attack and both inflation ratios, the inflated trace the train
slice would use (first version of the prompt in the release file, label 0), cut to the
honest block count with data/coin_data.length_match. Block embeddings, 10% token samples
and the released matching-head scores are computed exactly as the auditor computes them
from the oracle's answers.

Examples are audit prefixes: random subsets of ceil(0.3*alpha)..alpha blocks of one trace,
honest and inflated traces balanced in every batch. 20% of the train prompts are held out;
on them the multi-round audit (Algorithm 4) is simulated every few hundred steps, and the
checkpoint and acceptance threshold tau with the best 0.7*balanced(IR=3) + 0.3*balanced(IR=1)
are kept.

Usage: python method/train_set_verifier.py --kind rich|pair [--out checkpoints/coin_set_<kind>.pt]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "method"))
from coin_data import ATTACKS, DOMAINS, RATIOS, TRAIN_DIR, length_match  # noqa: E402
from coin_auditor import HEADS, load_head, token_table  # noqa: E402
from set_verifier import SetVerifier, static_features  # noqa: E402

SEED = 42
GAMMA = 0.3
TOKEN_FRACTION = 0.1
MAX_TRAIN_SET = 96
TAUS = [round(0.01 * i, 2) for i in range(1, 100)]


def build_instances() -> tuple[list[dict], list[str]]:
    inst, keys = [], []
    for domain in DOMAINS:
        ddir = TRAIN_DIR / "pool" / domain
        benign = {}
        for x in json.loads((ddir / "benign.json").read_text()):
            if x["R"]:
                benign.setdefault(x["key"], x)
        for key in sorted(benign):
            keys.append(key)
            inst.append({"key": key, "label": 1, "ir": None, "attack": None, "blocks": benign[key]["R"]})
        for r in RATIOS:
            for a in ATTACKS:
                seen = set()
                for y in json.loads((ddir / f"{a}_{r}.json").read_text()):
                    k = y["key"]
                    if k in seen or k not in benign or not y["R"]:
                        continue
                    seen.add(k)
                    inst.append({"key": k, "label": 0, "ir": r, "attack": a,
                                 "blocks": length_match(y["R"], len(benign[k]["R"]))})
        for x in inst:
            if "_text" not in x and x["key"] in benign:
                x["_text"] = {"P": benign[x["key"]]["P"], "A": benign[x["key"]]["A"]}
    return inst, keys


@torch.no_grad()
def featurize(inst: list[dict], keys: list[str], device: str, rng: random.Random) -> dict:
    from sentence_transformers import SentenceTransformer
    tb_dir, ba_dir = HEADS["all-MiniLM-L6-v2"]
    model = SentenceTransformer(str(tb_dir / "embedding_model"), trust_remote_code=True, device=device)
    model.eval()
    dim = model.get_sentence_embedding_dimension()
    head_tb, head_ba = load_head(tb_dir, dim, device), load_head(ba_dir, dim, device)
    table, valid = token_table(model, tb_dir, device)
    key_index = {k: i for i, k in enumerate(keys)}
    text_of = {}
    for x in inst:
        text_of.setdefault(x["key"], x["_text"])
    t0 = time.time()
    ea = model.encode([text_of[k]["A"] for k in keys], batch_size=128, convert_to_tensor=True,
                      normalize_embeddings=True, show_progress_bar=False, device=device).float()
    ep = model.encode([text_of[k]["P"] for k in keys], batch_size=128, convert_to_tensor=True,
                      normalize_embeddings=True, show_progress_bar=False, device=device).float()
    texts = [b for x in inst for b in x["blocks"]]
    owner = torch.tensor([key_index[x["key"]] for x in inst for _ in x["blocks"]], device=device)
    eb = model.encode(texts, batch_size=128, convert_to_tensor=True, show_progress_bar=False, device=device).float()
    print(f"[set-verifier] encoded {len(texts)} blocks of {len(inst)} traces in {time.time()-t0:.0f}s", flush=True)
    et = torch.zeros_like(eb)
    has = torch.zeros(len(texts), device=device)
    valid_list = [bool(v) for v in valid.tolist()]
    vocab = len(valid_list)
    for s in range(0, len(texts), 4096):
        ids_list = model.tokenizer(texts[s:s + 4096], add_special_tokens=False)["input_ids"]
        rows = []
        for ids in ids_list:
            n = len(ids)
            k = min(n, max(1, int(n * TOKEN_FRACTION))) if n else 0
            sel = [ids[p] for p in rng.sample(range(n), k)]
            rows.append([t for t in sel if 0 <= t < vocab and valid_list[t]])
        width = max(1, max(len(r) for r in rows))
        idx = torch.zeros(len(rows), width, dtype=torch.long)
        msk = torch.zeros(len(rows), width)
        for i, r in enumerate(rows):
            if r:
                idx[i, :len(r)] = torch.tensor(r)
                msk[i, :len(r)] = 1.0
        idx, msk = idx.to(device), msk.to(device)
        cnt = msk.sum(1)
        et[s:s + len(rows)] = (table[idx] * msk.unsqueeze(-1)).sum(1) / cnt.clamp_min(1.0).unsqueeze(-1)
        has[s:s + len(rows)] = (cnt > 0).float()
    tb = torch.zeros(len(texts), device=device)
    ba = torch.zeros(len(texts), device=device)
    for s in range(0, len(texts), 8192):
        sl = slice(s, s + 8192)
        a = torch.sigmoid(head_tb({"embedding_a": et[sl], "embedding_b": eb[sl]})["logits"].reshape(-1))
        tb[sl] = a * has[sl]
        ba[sl] = torch.sigmoid(head_ba({"embedding_a": ea[owner[sl]],
                                        "embedding_b": F.normalize(eb[sl], p=2, dim=1)})["logits"].reshape(-1))
    print(f"[set-verifier] features ready in {time.time()-t0:.0f}s", flush=True)
    starts, pos = [], 0
    for x in inst:
        starts.append(pos)
        pos += len(x["blocks"])
    del model
    return {"eb": eb, "et": et, "has": has, "tb": tb, "ba": ba, "ea": ea, "ep": ep, "dim": dim,
            "start": starts, "n": [len(x["blocks"]) for x in inst], "kidx": [key_index[x["key"]] for x in inst]}


def gather(feat: dict, kind: str, rows: list[list[int]], kidx: list[int], device: str):
    L = max(len(r) for r in rows)
    idx = torch.zeros(len(rows), L, dtype=torch.long)
    mask = torch.zeros(len(rows), L, dtype=torch.bool)
    for i, r in enumerate(rows):
        idx[i, :len(r)] = torch.tensor(r)
        mask[i, :len(r)] = True
    idx, mask = idx.to(device), mask.to(device)
    k = torch.tensor(kidx, device=device)
    eb = feat["eb"][idx]
    ea = feat["ea"][k].unsqueeze(1).expand(-1, L, -1)
    ep = feat["ep"][k].unsqueeze(1).expand(-1, L, -1)
    x = static_features(kind, eb, feat["et"][idx], feat["has"][idx], feat["tb"][idx], feat["ba"][idx], ea, ep)
    return x, F.normalize(eb, p=2, dim=-1), mask


@torch.no_grad()
def simulate(net: SetVerifier, feat: dict, kind: str, inst: list[dict], ids: list[int], device: str, seed: int) -> list[list[float]]:
    """Accept-probability after every audit round of Algorithm 4 (one random order per trace)."""
    net.eval()
    rng = random.Random(seed)
    out = []
    for i in ids:
        n, st = feat["n"][i], feat["start"][i]
        order = rng.sample(range(n), n)
        n0 = min(n, math.ceil(max(1, GAMMA * n)))
        rows = [[st + j for j in order[:k]] for k in range(n0, n + 1)]
        probs = []
        for c in range(0, len(rows), 64):
            x, ebn, mask = gather(feat, kind, rows[c:c + 64], [feat["kidx"][i]] * len(rows[c:c + 64]), device)
            probs.extend(torch.sigmoid(net(x, ebn, mask)).tolist())
        out.append(probs)
    return out


def audit_stats(inst: list[dict], ids: list[int], probs: list[list[float]], tau: float) -> dict:
    by: dict[tuple, list[float]] = {}
    aer = []
    for i, p in zip(ids, probs):
        x = inst[i]
        accepted = max(p) >= tau
        if x["label"] == 1:
            by.setdefault(("benign", None), []).append(100.0 * accepted)
            n = len(x["blocks"])
            n0 = min(n, math.ceil(max(1, GAMMA * n)))
            first = next((r for r, v in enumerate(p) if v >= tau), None)
            aer.append(1.0 if first is None else (n0 + first) / n)
        else:
            by.setdefault((x["ir"], x["attack"]), []).append(100.0 * (not accepted))
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    ben = mean(by[("benign", None)])
    res = {"benign": ben, "aer": mean(aer)}
    for r in RATIOS:
        per = {a: mean(by[(r, a)]) for a in ATTACKS if (r, a) in by}
        res[f"{r}_per_attack"] = per
        res[f"{r}_balanced"] = (ben + mean(list(per.values()))) / 2
    res["objective"] = 0.7 * res["ir3_balanced"] + 0.3 * res["ir1_balanced"]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("rich", "pair"), default="rich")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    out = args.out or ROOT / "checkpoints" / f"coin_set_{args.kind}.pt"
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inst, keys = build_instances()
    print(f"[set-verifier] {sum(x['label'] for x in inst)} honest / {sum(1 - x['label'] for x in inst)} inflated train traces, "
          f"{len(keys)} prompts", flush=True)
    feat = featurize(inst, keys, device, rng)
    shuffled = sorted(keys)
    rng.shuffle(shuffled)
    val_keys = set(shuffled[: len(shuffled) // 5])
    tr_ben = [i for i, x in enumerate(inst) if x["key"] not in val_keys and x["label"] == 1]
    tr_mal = [i for i, x in enumerate(inst) if x["key"] not in val_keys and x["label"] == 0]
    val = [i for i, x in enumerate(inst) if x["key"] in val_keys]
    print(f"[set-verifier] train {len(tr_ben)} honest / {len(tr_mal)} inflated, val {len(val)} traces", flush=True)

    net = SetVerifier(args.kind, feat["dim"], 256, dropout=0.2).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    loss_fn = nn.BCEWithLogitsLoss()
    best = {"objective": -1.0}
    best_state = None
    half = args.batch // 2
    t0 = time.time()
    running = 0.0
    for step in range(1, args.steps + 1):
        net.train()
        chosen = [rng.choice(tr_ben) for _ in range(half)] + [rng.choice(tr_mal) for _ in range(half)]
        rows = []
        for i in chosen:
            n, st = feat["n"][i], feat["start"][i]
            lo = min(n, math.ceil(max(1, GAMMA * n)))
            size = n if rng.random() < 0.25 else rng.randint(lo, n)
            size = min(size, MAX_TRAIN_SET)
            rows.append([st + j for j in rng.sample(range(n), size)])
        x, ebn, mask = gather(feat, args.kind, rows, [feat["kidx"][i] for i in chosen], device)
        y = torch.tensor([float(inst[i]["label"]) for i in chosen], device=device)
        loss = loss_fn(net(x, ebn, mask), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running += loss.item()
        if step % args.eval_every == 0 or step == args.steps:
            probs = simulate(net, feat, args.kind, inst, val, device, seed=SEED)
            cand = max((audit_stats(inst, val, probs, t) | {"tau": t} for t in TAUS), key=lambda r: r["objective"])
            print(f"[set-verifier] step {step} loss {running / args.eval_every:.4f} val objective {cand['objective']:.2f} "
                  f"(tau {cand['tau']:.2f}, benign {cand['benign']:.1f}, bal3 {cand['ir3_balanced']:.2f}, "
                  f"bal1 {cand['ir1_balanced']:.2f}, aer {cand['aer']:.3f}) [{time.time()-t0:.0f}s]", flush=True)
            running = 0.0
            if cand["objective"] > best["objective"]:
                best = cand | {"step": step}
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": args.kind, "dim": feat["dim"], "hidden": 256, "state_dict": best_state,
                "tau": best["tau"], "val": best}, out)
    print(f"[set-verifier] best step {best['step']} tau {best['tau']:.2f} val {json.dumps(best)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
