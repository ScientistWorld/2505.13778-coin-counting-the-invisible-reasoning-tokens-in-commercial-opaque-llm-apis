#!/usr/bin/env python3
"""Retrain the CoIn DeepSets verifier on the visible train slice (paper Appendix A/B).

The paper trains its DeepSets verifier on score sets from samples the matching heads did
not see (batch 128, hidden 256, 5 epochs, Adam lr 1e-3, BCE, seed 42). Here the samples
are the train prompts of the gym (data/downloads/coin_train/pool): every honest trace plus
one IR=3.0 and one IR=1.0 inflation of the same prompt (attack drawn at random), cut to
the honest block count with data/coin_data.length_match. Scores come from the released
matching heads with a 10% token sample per block, exactly as the auditor computes them.
Training examples are random audit prefixes (random block subsets of size
ceil(0.3*alpha)..alpha), the sets the verifier sees during a multi-round audit.

Output: checkpoints/coin_deepset_retrained.pt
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
from coin_auditor import HEADS, DeepSetClassifier, load_head, token_table  # noqa: E402

SEED = 42


def build_instances(rng: random.Random) -> list[dict]:
    inst = []
    for domain in DOMAINS:
        ddir = TRAIN_DIR / "pool" / domain
        benign = {x["key"]: x for x in json.loads((ddir / "benign.json").read_text())}
        inflated = {}
        for a in ATTACKS:
            for r in RATIOS:
                by = {}
                for x in json.loads((ddir / f"{a}_{r}.json").read_text()):
                    by.setdefault(x["key"], x["R"])
                inflated[(r, a)] = by
        for key, x in sorted(benign.items()):
            inst.append({"key": key, "label": 1, "answer": x["A"], "blocks": x["R"]})
            for r in RATIOS:
                options = [a for a in ATTACKS if key in inflated[(r, a)]]
                if not options:
                    continue
                a = rng.choice(options)
                inst.append({"key": key, "label": 0, "answer": x["A"],
                             "blocks": length_match(inflated[(r, a)][key], len(x["R"]))})
    return inst


@torch.no_grad()
def score_instances(inst: list[dict], device: str, rng: random.Random) -> None:
    from sentence_transformers import SentenceTransformer
    tb_dir, ba_dir = HEADS["all-MiniLM-L6-v2"]
    model = SentenceTransformer(str(tb_dir / "embedding_model"), trust_remote_code=True, device=device)
    dim = model.get_sentence_embedding_dimension()
    head_tb, head_ba = load_head(tb_dir, dim, device), load_head(ba_dir, dim, device)
    table, valid = token_table(model, tb_dir, device)
    texts = [b for x in inst for b in x["blocks"]]
    t0 = time.time()
    emb = model.encode(texts, batch_size=128, convert_to_tensor=True, show_progress_bar=False, device=device).float()
    ans = model.encode([x["answer"] for x in inst], batch_size=128, convert_to_tensor=True,
                       normalize_embeddings=True, show_progress_bar=False, device=device).float()
    print(f"[verifier] encoded {len(texts)} blocks in {time.time()-t0:.0f}s", flush=True)
    tok = model.tokenizer(texts, add_special_tokens=False)["input_ids"]
    tmeans, has = [], []
    for ids in tok:
        k = min(len(ids), max(1, int(len(ids) * 0.1))) if ids else 0
        sel = [t for t in rng.sample(ids, k) if t < len(valid) and bool(valid[t])]
        has.append(bool(sel))
        tmeans.append(table[torch.tensor(sel, device=device)].mean(0) if sel else torch.zeros(dim, device=device))
    tmean = torch.stack(tmeans)
    owner = torch.tensor([i for i, x in enumerate(inst) for _ in x["blocks"]], device=device)
    a_all, b_all = [], []
    for s in range(0, len(texts), 8192):
        sl = slice(s, s + 8192)
        a = torch.sigmoid(head_tb({"embedding_a": tmean[sl], "embedding_b": emb[sl]})["logits"].squeeze(-1))
        a[~torch.tensor(has[sl], device=device)] = 0.0
        b = torch.sigmoid(head_ba({"embedding_a": ans[owner[sl]], "embedding_b": F.normalize(emb[sl], p=2, dim=1)})["logits"].squeeze(-1))
        a_all.append(a.cpu())
        b_all.append(b.cpu())
    a_all, b_all = torch.cat(a_all).tolist(), torch.cat(b_all).tolist()
    pos = 0
    for x in inst:
        n = len(x["blocks"])
        x["a"], x["b"] = a_all[pos:pos + n], b_all[pos:pos + n]
        pos += n


def windows(x: dict, n_win: int, rng: random.Random) -> list[np.ndarray]:
    n = len(x["a"])
    lo = min(n, math.ceil(max(1, 0.3 * n)))
    out = []
    for w in range(n_win):
        perm = rng.sample(range(n), n)
        size = n if w == 0 else (lo if w == 1 else rng.randint(lo, n))
        sel = perm[:size]
        out.append(np.array([v for j in sel for v in (x["a"][j], x["b"][j])], dtype=np.float32))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "coin_deepset_retrained.pt")
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inst = build_instances(rng)
    print(f"[verifier] {sum(x['label'] for x in inst)} honest / {sum(1 - x['label'] for x in inst)} inflated train instances", flush=True)
    score_instances(inst, device, rng)
    keys = sorted({x["key"] for x in inst})
    rng.shuffle(keys)
    val_keys = set(keys[: len(keys) // 5])
    n_ben = sum(x["label"] for x in inst)
    n_mal = len(inst) - n_ben
    def build(split_val: bool):
        X, Y = [], []
        for x in inst:
            if (x["key"] in val_keys) != split_val:
                continue
            n_win = 24 if x["label"] == 0 else int(round(24 * n_mal / max(1, n_ben)))
            for w in windows(x, n_win, rng):
                X.append(w)
                Y.append(float(x["label"]))
        return X, Y
    Xtr, Ytr = build(False)
    Xva, Yva = build(True)
    print(f"[verifier] train windows {len(Xtr)}, val windows {len(Xva)}", flush=True)
    model = DeepSetClassifier(256).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.BCELoss()

    def batches(X, Y, shuffle):
        idx = list(range(len(X)))
        if shuffle:
            rng.shuffle(idx)
        for s in range(0, len(idx), 128):
            j = idx[s:s + 128]
            L = max(len(X[k]) for k in j)
            x = torch.zeros(len(j), L, 1)
            for r, k in enumerate(j):
                x[r, :len(X[k]), 0] = torch.from_numpy(X[k])
            yield (x.to(device), torch.tensor([len(X[k]) for k in j], device=device),
                   torch.tensor([Y[k] for k in j], device=device))

    best = -1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, lengths, y in batches(Xtr, Ytr, True):
            loss = loss_fn(model(x, lengths), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        model.eval()
        correct = 0
        with torch.no_grad():
            for x, lengths, y in batches(Xva, Yva, False):
                correct += ((model(x, lengths) > 0.5).float() == y).sum().item()
        acc = correct / len(Xva)
        print(f"[verifier] epoch {epoch+1} loss {total:.2f} val acc {acc:.4f}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), args.out)
    print(f"[verifier] best val acc {best:.4f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
