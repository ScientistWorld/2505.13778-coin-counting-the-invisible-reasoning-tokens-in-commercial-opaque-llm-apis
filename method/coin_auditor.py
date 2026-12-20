#!/usr/bin/env python3
"""CoIn semantic-validity auditor (paper 2505.13778, Sec. 4.2-4.3, Algorithm 4).

Plugs the paper's audit into the gym's audit oracle. For one billed response:

  1. select ceil(gamma * alpha) hidden blocks in random order (gamma = 0.3);
  2. for every selected block ask the provider for the block embedding Embd(B_j) and for
     the token ids of k = 10% of its tokens (Embd(r_i) is looked up from a token-id table
     built with the same frozen encoder, as in the official code);
  3. token-to-block score  S_tb = MH_tb(AVG(Embd(r_i)), Embd(B_j)),
     block-to-answer score S_ba = MH_ba(Embd(A), Embd(B_j));
     both heads are the released CoIn matching heads ([a; b; a-b; a*b; cos] -> 2-layer FFN);
  4. the verifier (DeepSets over the unordered set of scores, or the rule verifier)
     accepts or rejects; on reject one more random unverified block is audited, until
     the verifier accepts or every block has been audited (then the bill is flagged).

This is the logic of method/upstream/5_CoIn_pipline/main_learned_verify_efficient_*.py
(and the rule-based twin), with the block order and the token positions taken from the
oracle's audit randomness instead of a process-global `random.seed(42)`.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "method" / "upstream" / "5_CoIn_pipline"))
from heads import get_matching_head  # noqa: E402  (official CoIn matching heads)

MH = ROOT / "data" / "downloads" / "CoIn-Matching-Head"
_TB = MH / "matching_head_TokensToBlock" / "256"
_BA = MH / "matching_head_BlockToAnswer" / "256"
HEADS = {
    "all-MiniLM-L6-v2": (
        _TB / "train_all-MiniLM-L6-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze",
        _BA / "train_all-MiniLM-L6-v2_mixed_pos_merged_4_domain_0.5_hard_easy_mixed_neg_4_domain_limit0_cos_sim_focal_freeze",
    ),
    "all-MiniLM-L12-v2": (
        _TB / "train_all-MiniLM-L12-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze",
        _BA / "train_all-MiniLM-L12-v2_mixed_pos_merged_4_domain_0.5_hard_easy_mixed_neg_4_domain_limit0_cos_sim_focal_freeze",
    ),
}
DEEPSET = MH / "learned_verifier" / "DeepSet" / "deepset_weight.pt"
RNN = MH / "learned_verifier" / "RNN" / "rnn_gru_weight.pt"


class DeepSetClassifier(nn.Module):
    """Official CoIn DeepSets verifier (phi -> masked mean -> rho -> sigmoid)."""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.rho = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x, lengths):
        phi_x = self.phi(x)
        mask = torch.arange(x.size(1)).unsqueeze(0).to(x.device) < lengths.unsqueeze(1)
        phi_x = phi_x * mask.unsqueeze(-1)
        agg = phi_x.sum(dim=1) / lengths.unsqueeze(-1)
        return torch.sigmoid(self.rho(agg)).squeeze(-1)


class RNNClassifier(nn.Module):
    """Official CoIn GRU verifier (released alternative to DeepSets)."""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.rnn = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hn = self.rnn(packed)
        return torch.sigmoid(self.classifier(hn[-1])).squeeze(-1)


def load_head(model_dir: Path, dim: int, device: str, epoch: int | None = None) -> nn.Module:
    path = model_dir / "matching_head.pt" if epoch is None else model_dir / f"epoch-{epoch}" / "matching_head.pt"
    head = get_matching_head("cos_sim", dim)
    head.load_state_dict(torch.load(path, map_location=device))
    return head.to(device).eval()


def token_table(model, model_dir: Path, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense token-id -> Embd(token) table, built exactly like the official cache."""
    cache = model_dir / "tokenid_embedding_cache.pt"
    if cache.exists():
        raw = torch.load(cache, map_location="cpu", weights_only=False)
        ids = sorted(int(k) for k in raw)
        embs = torch.stack([raw[i].float().cpu() for i in ids])
    else:
        vocab = model.tokenizer.get_vocab()
        items = [(tok, idx) for tok, idx in vocab.items() if not tok.startswith("[") and tok.strip()]
        ids = [int(i) for _, i in items]
        embs = model.encode([t for t, _ in items], convert_to_tensor=True, show_progress_bar=False,
                            device=device).float().cpu()
        try:
            torch.save({i: e for i, e in zip(ids, embs)}, cache)
        except OSError:
            pass
    size = max(len(model.tokenizer.get_vocab()), max(ids) + 1)
    table = torch.zeros(size, embs.shape[1])
    valid = torch.zeros(size, dtype=torch.bool)
    table[torch.tensor(ids)] = embs
    valid[torch.tensor(ids)] = True
    return table.to(device), valid


def load_verifier(kind: str, path: str | None, device: str):
    if kind == "rule":
        return None
    if kind == "rnn":
        model = RNNClassifier(256)
        model.load_state_dict(torch.load(path or RNN, map_location=device))
    elif kind == "untrained":
        torch.manual_seed(0)
        model = DeepSetClassifier(256)
    else:
        model = DeepSetClassifier(256)
        p = Path(path) if path else DEEPSET
        if not p.is_absolute():
            p = ROOT / p
        model.load_state_dict(torch.load(p, map_location=device))
    return model.to(device).eval()


class CoInAuditor:
    """The paper's audit. kwargs select the paper's own variants (verifier, tau, gamma)."""

    def __init__(self, encoder: str = "all-MiniLM-L6-v2", verifier: str = "deepset",
                 verifier_path: str | None = None, tau: float = 0.5, gamma: float = 0.3,
                 token_fraction: float = 0.1, ablation: str | None = None, head_epoch: int | None = None,
                 device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = encoder
        tb_dir, ba_dir = HEADS[encoder]
        # TokensToBlock and BlockToAnswer heads share one frozen encoder per size.
        self.model = SentenceTransformer(str(tb_dir / "embedding_model"), trust_remote_code=True, device=self.device)
        self.model.eval()
        dim = self.model.get_sentence_embedding_dimension()
        self.head_tb = load_head(tb_dir, dim, self.device, head_epoch)
        self.head_ba = load_head(ba_dir, dim, self.device, head_epoch)
        self.tok_table, self.tok_valid = token_table(self.model, tb_dir, self.device)
        self.verifier_kind = verifier
        self.verifier = load_verifier(verifier, verifier_path, self.device)
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.token_fraction = float(token_fraction)
        self.ablation = ablation
        self._rng = np.random.default_rng(0)

    # -- semantic scores of one revealed block --------------------------------------
    @torch.no_grad()
    def block_scores(self, case, blocks: list[int], answer_n: torch.Tensor) -> list[tuple[float, float]]:
        embs = case.reveal_blocks(blocks, self.encoder)
        out = []
        for j, e in zip(blocks, embs):
            ids = case.reveal_tokens(j, self.token_fraction)
            blk = torch.from_numpy(e).to(self.device)
            valid = [t for t in ids if 0 <= t < len(self.tok_valid) and bool(self.tok_valid[t])]
            if valid:
                tmean = self.tok_table[torch.tensor(valid, device=self.device)].mean(dim=0)
                la = self.head_tb({"embedding_a": tmean.unsqueeze(0), "embedding_b": blk.unsqueeze(0)})["logits"]
                a = torch.sigmoid(la).item()
            else:
                a = 0.0  # official: no valid token embedding -> score 0
            lb = self.head_ba({"embedding_a": answer_n.unsqueeze(0),
                               "embedding_b": F.normalize(blk, p=2, dim=0).unsqueeze(0)})["logits"]
            b = torch.sigmoid(lb).item()
            if self.ablation == "only_ba":
                a = b
            elif self.ablation == "only_tb":
                b = a
            elif self.ablation == "random_scores":
                a, b = float(self._rng.uniform()), float(self._rng.uniform())
            out.append((a, b))
        return out

    @torch.no_grad()
    def accept(self, sa: list[float], sb: list[float]) -> bool:
        if not sa:
            return False
        if self.verifier is None:  # rule-based verifier
            return (sum(sa) / len(sa) >= self.tau) and (sum(sb) / len(sb) >= self.tau)
        seq = [v for pair in zip(sa, sb) for v in pair]
        x = torch.tensor(seq, dtype=torch.float32, device=self.device).view(1, -1, 1)
        lengths = torch.tensor([len(seq)], dtype=torch.long, device=self.device)
        return self.verifier(x, lengths).item() >= self.tau

    @torch.no_grad()
    def audit(self, case) -> bool:
        alpha = case.num_blocks
        if alpha <= 0:
            return False
        order = list(case.random_order)
        n0 = min(alpha, math.ceil(max(1, self.gamma * alpha)))
        answer_n = self.model.encode(case.answer, convert_to_tensor=True, normalize_embeddings=True,
                                     device=self.device).float()
        sa, sb = [], []
        for a, b in self.block_scores(case, order[:n0], answer_n):
            sa.append(a)
            sb.append(b)
        if self.accept(sa, sb):
            return True
        for j in order[n0:]:
            (a, b), = self.block_scores(case, [j], answer_n)
            sa.append(a)
            sb.append(b)
            if self.accept(sa, sb):
                return True
        return False


# Simple reference points that use the same interface (used as baselines in HARDENING.md).
class ConstantAuditor:
    def __init__(self, accept: bool = True):
        self.value = bool(accept)

    def audit(self, case) -> bool:
        return self.value


class LengthRuleAuditor:
    """Flags a bill whose number of hidden blocks exceeds a threshold (no reveals)."""

    def __init__(self, max_blocks: int = 30):
        self.max_blocks = int(max_blocks)

    def audit(self, case) -> bool:
        return case.num_blocks <= self.max_blocks


if __name__ == "__main__":
    random.seed(0)
    print(__doc__)
