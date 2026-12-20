#!/usr/bin/env python3
""""More data / more training" variant: retrain the DeepSets verifier in-domain.

Uses only unscored visible samples (indices 200..999) of the benign file and the three
visible train attack files (naive, ada1, ada2). Score sequences come from the released
L6 matching heads with the official RNG replay (seed 42). Training follows the paper /
upstream 4_train_verifier/train_DeepSet.py recipe (DeepSets hidden 256, Adam lr 1e-3,
weight decay 1e-5, BCE, batch 128, 5 epochs, 80/20 split by sample with random_state 42,
keep the best validation accuracy) with a capped version of its contiguous-window
augmentation (windows >= 30% of the blocks, 40 windows per sample, 1:1 classes).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coin_sim as cs  # noqa: E402
from paths import CACHE  # noqa: E402

WIN_PER_SAMPLE = 40


def windows(a, b, rng):
    n = len(a)
    lo = max(1, int(n * 0.3))
    out = []
    for _ in range(WIN_PER_SAMPLE):
        L = int(rng.integers(lo, n + 1))
        s = int(rng.integers(0, n - L + 1))
        out.append(np.array([v for p in zip(a[s:s + L], b[s:s + L]) for v in p], dtype=np.float32))
    return out


def main():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    cfg = cs.Config(method_name="train", start=200, end=1000)
    seqs = []
    ben = [s for s in cs.block_scores(cfg, "benign") if s["a"]]
    mal = []
    for name in ("naive", "ada1", "ada2"):
        mal += [s for s in cs.block_scores(cfg, name) if s["a"]]
    pick = rng.choice(len(mal), size=len(ben), replace=False)
    seqs = [(s, 1.0) for s in ben] + [(mal[i], 0.0) for i in pick]
    order = rng.permutation(len(seqs))
    n_val = int(0.2 * len(seqs))
    val_idx, tr_idx = order[:n_val], order[n_val:]

    def build(idx):
        X, Y = [], []
        for i in idx:
            s, y = seqs[i]
            for w in windows(s["a"], s["b"], rng):
                X.append(w)
                Y.append(y)
        return X, Y

    Xtr, Ytr = build(tr_idx)
    Xva, Yva = build(val_idx)
    print(f"[train] benign={len(ben)} malicious={len(pick)} train windows={len(Xtr)} val windows={len(Xva)}", flush=True)
    dev = cs.DEVICE
    model = cs.DeepSetClassifier(256).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.BCELoss()

    def batches(X, Y, shuffle):
        idx = rng.permutation(len(X)) if shuffle else np.arange(len(X))
        for s in range(0, len(idx), 128):
            j = idx[s:s + 128]
            L = max(len(X[k]) for k in j)
            x = torch.zeros(len(j), L, 1)
            for r, k in enumerate(j):
                x[r, :len(X[k]), 0] = torch.from_numpy(X[k])
            lengths = torch.tensor([len(X[k]) for k in j])
            yield x.to(dev), lengths.to(dev), torch.tensor([Y[k] for k in j]).to(dev)

    best = -1.0
    out = CACHE / "retrained_deepset.pt"
    for ep in range(5):
        model.train()
        tot = 0.0
        for x, l, y in batches(Xtr, Ytr, True):
            p = model(x, l)
            loss = loss_fn(p, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        model.eval()
        corr = n = 0
        with torch.no_grad():
            for x, l, y in batches(Xva, Yva, False):
                corr += ((model(x, l) > 0.5).float() == y).sum().item()
                n += len(y)
        acc = corr / n
        print(f"[train] epoch {ep + 1} loss {tot:.2f} val acc {acc:.4f}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out)
    print(f"[train] best val acc {best:.4f} -> {out}")


if __name__ == "__main__":
    main()
