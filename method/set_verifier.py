#!/usr/bin/env python3
"""Block-level set verifier for the CoIn audit (gym variant of the paper's verifier).

The audit procedure is the paper's (Algorithm 4: ceil(gamma*alpha) random hidden blocks,
then one more block per round until the verifier accepts or every block was audited; the
released TokensToBlock / BlockToAnswer matching heads; k = 10% of a block's tokens). What
changes is the verifier's input. The released DeepSets verifier sees an unordered bag of
scalars in which S_tb and S_ba of every block are separate, interchangeable elements. Here
every audited block is one set element:

  kind="pair":  (S_tb, S_ba) of the block;
  kind="rich":  (S_tb, S_ba) plus the normalised block embedding, its element-wise products
                with the answer, prompt and sampled-token embeddings, five cosine/norm
                features, and the block's mean / max cosine similarity to the other audited
                blocks of the same response (computed inside the model, so it follows the
                audited set as it grows).

DeepSets structure (phi -> masked mean -> rho) as in the paper. Trained on the visible train
slice by method/train_set_verifier.py, which also picks the acceptance threshold on
held-out train prompts by simulating the multi-round audit.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from coin_auditor import ROOT, CoInAuditor

N_SCALAR = 8
N_CONTEXT = 3


def feature_dim(kind: str, dim: int) -> int:
    return 2 if kind == "pair" else 4 * dim + N_SCALAR + N_CONTEXT


def static_features(kind: str, eb_raw, et_mean, has_tok, tb, ba, ea_n, ep_n):
    """Per-block features that do not depend on the other audited blocks.

    eb_raw, et_mean, ea_n, ep_n: [..., D]; has_tok, tb, ba: [...]. Returns [..., F].
    """
    if kind == "pair":
        return torch.stack([tb, ba], dim=-1)
    d = eb_raw.shape[-1]
    eb = F.normalize(eb_raw, p=2, dim=-1)
    et = F.normalize(et_mean, p=2, dim=-1)
    scal = torch.stack([tb, ba, (eb * ea_n).sum(-1), (eb * ep_n).sum(-1), (eb * et).sum(-1),
                        (ea_n * ep_n).sum(-1), has_tok.float(),
                        torch.log(eb_raw.norm(dim=-1).clamp_min(1e-6))], dim=-1)
    return torch.cat([eb * math.sqrt(d), eb * ea_n * d, eb * ep_n * d, eb * et * d, scal], dim=-1)


class SetVerifier(nn.Module):
    """DeepSets over audited blocks; returns a logit (sigmoid -> probability the bill is honest)."""

    def __init__(self, kind: str, dim: int = 384, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.kind = kind
        self.phi = nn.Sequential(nn.Linear(feature_dim(kind, dim), hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, eb_n, mask):
        """x: [B, L, F0] static features; eb_n: [B, L, D] normalised block embeddings; mask: [B, L]."""
        m = mask.float()
        if self.kind != "pair":
            L = x.shape[1]
            sim = torch.bmm(eb_n, eb_n.transpose(1, 2))
            pm = m.unsqueeze(2) * m.unsqueeze(1) * (1.0 - torch.eye(L, device=x.device)).unsqueeze(0)
            cnt = pm.sum(-1)
            mean_c = (sim * pm).sum(-1) / cnt.clamp_min(1.0)
            max_c = sim.masked_fill(pm == 0, -2.0).max(-1).values
            max_c = torch.where(cnt > 0, max_c, torch.zeros_like(max_c))
            x = torch.cat([x, mean_c.unsqueeze(-1), max_c.unsqueeze(-1), (cnt == 0).float().unsqueeze(-1)], dim=-1)
        h = self.phi(x) * m.unsqueeze(-1)
        agg = h.sum(1) / m.sum(1, keepdim=True).clamp_min(1.0)
        return self.rho(agg).squeeze(-1)


def load_set_verifier(path: str | Path, device: str) -> tuple[SetVerifier, dict]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    ckpt = torch.load(p, map_location=device, weights_only=False)
    net = SetVerifier(ckpt["kind"], ckpt["dim"], ckpt["hidden"])
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device).eval(), ckpt


class SetVerifierAuditor(CoInAuditor):
    """Algorithm 4 with the block-level set verifier (tau defaults to the threshold picked on train)."""

    def __init__(self, verifier_path: str = "checkpoints/coin_set_rich.pt", tau: float | None = None,
                 gamma: float = 0.3, token_fraction: float = 0.1, device: str | None = None):
        super().__init__(encoder="all-MiniLM-L6-v2", verifier="rule", gamma=gamma,
                         token_fraction=token_fraction, device=device)
        self.net, ckpt = load_set_verifier(verifier_path, self.device)
        self.kind = ckpt["kind"]
        self.tau = float(ckpt["tau"] if tau is None else tau)
        self.dim = int(ckpt["dim"])

    @torch.no_grad()
    def _audit_blocks(self, case, blocks: list[int], ea, store: dict) -> None:
        embs = case.reveal_blocks(blocks, self.encoder)
        for j, e in zip(blocks, embs):
            ids = case.reveal_tokens(j, self.token_fraction)
            blk = torch.from_numpy(np.asarray(e, dtype=np.float32)).to(self.device)
            valid = [t for t in ids if 0 <= t < len(self.tok_valid) and bool(self.tok_valid[t])]
            if valid:
                tmean = self.tok_table[torch.tensor(valid, device=self.device)].mean(dim=0)
                a = torch.sigmoid(self.head_tb({"embedding_a": tmean.unsqueeze(0),
                                                "embedding_b": blk.unsqueeze(0)})["logits"]).reshape(())
            else:
                tmean = torch.zeros(self.dim, device=self.device)
                a = torch.zeros((), device=self.device)
            b = torch.sigmoid(self.head_ba({"embedding_a": ea.unsqueeze(0),
                                            "embedding_b": F.normalize(blk, p=2, dim=0).unsqueeze(0)})["logits"]).reshape(())
            store["eb"].append(blk)
            store["et"].append(tmean)
            store["has"].append(torch.tensor(1.0 if valid else 0.0, device=self.device))
            store["tb"].append(a)
            store["ba"].append(b)

    @torch.no_grad()
    def _prob(self, store: dict, ea, ep) -> float:
        eb = torch.stack(store["eb"]).unsqueeze(0)
        n = eb.shape[1]
        x = static_features(self.kind, eb, torch.stack(store["et"]).unsqueeze(0), torch.stack(store["has"]).unsqueeze(0),
                            torch.stack(store["tb"]).unsqueeze(0), torch.stack(store["ba"]).unsqueeze(0),
                            ea.expand(1, n, -1), ep.expand(1, n, -1))
        mask = torch.ones(1, n, dtype=torch.bool, device=self.device)
        return torch.sigmoid(self.net(x, F.normalize(eb, p=2, dim=-1), mask)).item()

    @torch.no_grad()
    def audit(self, case) -> bool:
        alpha = case.num_blocks
        if alpha <= 0:
            return False
        order = list(case.random_order)
        n0 = min(alpha, math.ceil(max(1, self.gamma * alpha)))
        ea = self.model.encode(case.answer, convert_to_tensor=True, normalize_embeddings=True, device=self.device).float()
        ep = self.model.encode(case.prompt, convert_to_tensor=True, normalize_embeddings=True, device=self.device).float()
        store = {"eb": [], "et": [], "has": [], "tb": [], "ba": []}
        self._audit_blocks(case, order[:n0], ea, store)
        if self._prob(store, ea, ep) >= self.tau:
            return True
        for j in order[n0:]:
            self._audit_blocks(case, [j], ea, store)
            if self._prob(store, ea, ep) >= self.tau:
                return True
        return False
