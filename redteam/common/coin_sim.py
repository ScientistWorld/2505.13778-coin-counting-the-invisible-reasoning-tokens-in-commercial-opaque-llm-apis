#!/usr/bin/env python3
"""Replay of the official CoIn end-to-end pipeline from cached block embeddings.

This follows method/upstream/5_CoIn_pipline/main_learned_verify_efficient_other_metric.py
(and the rule-based twin) step by step:
  * per file, python `random` is seeded once (the official script seeds at import,
    one process per file);
  * per sample: filter empty blocks, random.shuffle the blocks, and for each block
    random.sample max(1, int(len(ids) * token_ratio)) BERT token ids;
  * token-to-block head on (mean token-id embedding, raw block embedding),
    block-to-answer head on (normalised answer embedding, normalised block embedding);
  * multi-round audit: first check after ceil(max(1, gamma * alpha)) blocks, then one
    more block per round until the verifier accepts or blocks run out.
Only the order of float reductions differs from the official per-block code
(batched encodes/heads), which validate_ref.py checks against the gym's outputs.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CACHE, DEEPSET, ENCODER_DIRS, FILES, KIND, N_EVAL, RNN, RUN_ORDER, UPSTREAM_PIPE  # noqa: E402
from artifacts import Config, dsr, summary, write_method, PRED_FIELDS  # noqa: E402,F401

sys.path.insert(0, str(UPSTREAM_PIPE))
from heads import get_matching_head  # noqa: E402  (upstream CoIn heads, unchanged)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class DeepSetClassifier(nn.Module):  # identical to upstream
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.rho = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x, lengths):
        phi_x = self.phi(x)
        mask = torch.arange(x.size(1)).unsqueeze(0).to(x.device) < lengths.unsqueeze(1)
        phi_x = phi_x * mask.unsqueeze(-1)
        agg = phi_x.sum(dim=1) / lengths.unsqueeze(-1)
        return torch.sigmoid(self.rho(agg)).squeeze(-1)

    @torch.no_grad()
    def prefix_probs(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: [2n] interleaved scores -> prob after each whole block (n values)."""
        phi = self.phi(seq.view(-1, 1))
        cs = phi.cumsum(dim=0)
        idx = torch.arange(1, seq.numel() // 2 + 1, device=seq.device) * 2
        agg = cs[idx - 1] / idx.unsqueeze(-1).float()
        return torch.sigmoid(self.rho(agg)).squeeze(-1)


class RNNClassifier(nn.Module):  # identical to upstream (GRU)
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.rnn = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    @torch.no_grad()
    def prefix_probs(self, seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(seq.view(1, -1, 1))
        idx = torch.arange(1, seq.numel() // 2 + 1, device=seq.device) * 2 - 1
        return torch.sigmoid(self.classifier(out[0, idx])).squeeze(-1)


_CACHE_MEMO: dict = {}


def load_cache(enc: str, name: str, start: int, end: int) -> dict:
    key = (enc, name, start, end)
    if key not in _CACHE_MEMO:
        _CACHE_MEMO[key] = torch.load(CACHE / f"{enc}_{name}_{start}_{end}.pt", map_location="cpu", weights_only=False)
    return _CACHE_MEMO[key]


def load_tokcache(enc: str) -> dict:
    key = (enc, "tok")
    if key not in _CACHE_MEMO:
        tc = torch.load(CACHE / f"{enc}_tokcache.pt", map_location="cpu", weights_only=False)
        _CACHE_MEMO[key] = {"emb": tc["emb"].to(DEVICE), "valid": tc["valid"]}
    return _CACHE_MEMO[key]


def load_head(model_dir: Path, epoch: int | None, dim: int) -> nn.Module:
    path = model_dir / "matching_head.pt" if epoch is None else model_dir / f"epoch-{epoch}" / "matching_head.pt"
    head = get_matching_head("cos_sim", dim)
    head.load_state_dict(torch.load(path, map_location=DEVICE))
    return head.to(DEVICE).eval()


def load_verifier(spec: str):
    if spec == "rule":
        return "rule"
    if spec == "rnn":
        m = RNNClassifier(256)
        m.load_state_dict(torch.load(RNN, map_location=DEVICE))
        return m.to(DEVICE).eval()
    m = DeepSetClassifier(256)
    if spec == "deepset":
        m.load_state_dict(torch.load(DEEPSET, map_location=DEVICE))
    elif spec == "deepset_random":
        torch.manual_seed(0)
        m = DeepSetClassifier(256)
    else:
        m.load_state_dict(torch.load(spec, map_location=DEVICE))
    return m.to(DEVICE).eval()


@torch.no_grad()
def block_scores(cfg: Config, name: str) -> list[dict]:
    """Per-sample shuffled (a, b) block scores for one run file, replaying the official RNG."""
    cache = load_cache(cfg.encoder, name, cfg.start, cfg.end)
    tok = load_tokcache(cfg.encoder)
    tb_dir, ba_dir = ENCODER_DIRS[cfg.encoder]
    emb = cache["emb"].to(DEVICE)
    dim = emb.shape[1]
    head_a = load_head(tb_dir, cfg.head_epoch, dim)
    head_b = load_head(ba_dir, cfg.head_epoch, dim)
    random.seed(cfg.seed)
    samples, jobs = [], []
    for si, (lab, bl, ans) in enumerate(zip(cache["labels"], cache["blocks"], cache["answers"])):
        filt = list(bl)
        if not filt:
            samples.append({"label": lab, "alpha": 0, "jobs": []})
            continue
        random.shuffle(filt)
        mine = []
        for u in filt:
            ids = cache["tok_ids"][u]
            if not ids:
                continue
            k = min(max(1, int(len(ids) * cfg.token_ratio)), len(ids))
            sel = random.sample(ids, k)
            mine.append(len(jobs))
            jobs.append((u, sel, ans))
        samples.append({"label": lab, "alpha": len(filt), "jobs": mine})

    valid = tok["valid"].numpy()
    nvalid = len(valid)
    a_scores = torch.zeros(len(jobs))
    b_scores = torch.zeros(len(jobs))
    B = 8192
    for s in range(0, len(jobs), B):
        chunk = jobs[s:s + B]
        flat, seg, has = [], [], []
        for j, (_, sel, _) in enumerate(chunk):
            v = [t for t in sel if t < nvalid and valid[t]]
            has.append(bool(v))
            flat.extend(v)
            seg.extend([j] * len(v))
        flat_t = torch.tensor(flat, dtype=torch.long, device=DEVICE)
        seg_t = torch.tensor(seg, dtype=torch.long, device=DEVICE)
        sums = torch.zeros(len(chunk), dim, device=DEVICE).index_add_(0, seg_t, tok["emb"][flat_t])
        cnt = torch.zeros(len(chunk), device=DEVICE).index_add_(0, seg_t, torch.ones_like(seg_t, dtype=torch.float))
        tmean = sums / cnt.clamp(min=1).unsqueeze(-1)
        u_t = torch.tensor([u for u, _, _ in chunk], device=DEVICE)
        a_t = torch.tensor([a for _, _, a in chunk], device=DEVICE)
        blk = emb[u_t]
        la = head_a({"embedding_a": tmean, "embedding_b": blk})["logits"].squeeze(-1)
        pa = torch.sigmoid(la)
        pa[~torch.tensor(has, device=DEVICE)] = 0.0   # official: no valid token embedding -> score 0.0
        lb = head_b({"embedding_a": F.normalize(emb[a_t], p=2, dim=1),
                     "embedding_b": F.normalize(blk, p=2, dim=1)})["logits"].squeeze(-1)
        a_scores[s:s + len(chunk)] = pa.float().cpu()
        b_scores[s:s + len(chunk)] = torch.sigmoid(lb).float().cpu()

    rng = np.random.default_rng(cfg.seed)
    for smp in samples:
        a = a_scores[smp["jobs"]].tolist() if smp["jobs"] else []
        b = b_scores[smp["jobs"]].tolist() if smp["jobs"] else []
        if cfg.ablation == "only_tb":
            b = list(a)
        elif cfg.ablation == "only_ba":
            a = list(b)
        elif cfg.ablation == "random_scores":
            a = rng.uniform(size=len(a)).tolist()
            b = rng.uniform(size=len(b)).tolist()
        smp["a"], smp["b"] = a, b
        del smp["jobs"]
    return samples


def decide(smp: dict, verifier, gamma: float, tau: float) -> tuple[int, int]:
    a, b, alpha = smp["a"], smp["b"], smp["alpha"]
    n = len(a)
    if n == 0:
        return 0, 0
    n0 = min(alpha, math.ceil(max(1, gamma * alpha)))
    if verifier == "rule":
        ca = np.cumsum(a) / np.arange(1, n + 1)
        cb = np.cumsum(b) / np.arange(1, n + 1)
        accept = (ca >= tau) & (cb >= tau)
    else:
        seq = torch.tensor([v for pair in zip(a, b) for v in pair], dtype=torch.float32, device=DEVICE)
        accept = (verifier.prefix_probs(seq) >= tau).cpu().numpy()
    for i in range(n):
        if i + 1 >= n0 and accept[i]:
            return 1, i + 1
    return int(bool(accept[n - 1])), n


def simulate(cfg: Config, names=RUN_ORDER, scores: dict | None = None) -> dict[str, list[dict]]:
    verifier = load_verifier(cfg.verifier)
    out = {}
    for name in names:
        smps = scores[name] if scores is not None else block_scores(cfg, name)
        rows = []
        for i, smp in enumerate(smps):
            pred, rounds = decide(smp, verifier, cfg.gamma, cfg.tau)
            rows.append({"sample_index": i, "verification_threshold": cfg.tau, "probing_ratio": cfg.gamma,
                         "label": "" if smp["label"] is None else int(smp["label"]), "prediction": pred,
                         "num_validation_rounds": rounds, "alpha": smp["alpha"]})
        out[name] = rows
    return out


