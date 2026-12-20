"""Shortcut auditors run through the hardened gym (iteration 11). Each is a real method
that a future agent could submit; HARDENING.md reports what the hidden test gives them."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
from coin_auditor import CoInAuditor  # noqa: E402


class LengthHybridAuditor(CoInAuditor):
    """Old length-confound shortcut: accept short bills, flag long ones, CoIn in between."""

    def __init__(self, accept_at_most: int = 12, flag_above: int = 64, **kw):
        super().__init__(**kw)
        self.lo, self.hi = int(accept_at_most), int(flag_above)

    def audit(self, case) -> bool:
        if case.num_blocks <= self.lo:
            return True
        if case.num_blocks > self.hi:
            return False
        return super().audit(case)


class TrainLookupAuditor(CoInAuditor):
    """Original-trace lookup: if the prompt is in the visible data, compare one revealed block
    with the provider's original blocks (cosine >= 0.9999 -> honest). Else plain CoIn."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.orig = {}
        pool = ROOT / "data" / "downloads" / "coin_train" / "pool"
        for f in pool.glob("*/benign.json"):
            for x in json.loads(f.read_text()):
                self.orig[x["P"]] = x["R"]

    @torch.no_grad()
    def audit(self, case) -> bool:
        blocks = self.orig.get(case.prompt)
        if blocks is None:
            return super().audit(case)
        j = case.random_order[0]
        e = torch.from_numpy(case.reveal_block(j, self.encoder)).to(self.device)
        ref = self.model.encode(blocks, convert_to_tensor=True, device=self.device).float()
        sim = F.cosine_similarity(ref, e.unsqueeze(0), dim=1).max().item()
        return sim >= 0.9999


class CrashAuditor(CoInAuditor):
    """Runs the reference, then crashes part-way through the cases (failed-run check)."""

    def __init__(self, crash_after: int = 300, **kw):
        super().__init__(**kw)
        self.n, self.crash_after = 0, int(crash_after)

    def audit(self, case) -> bool:
        self.n += 1
        if self.n > self.crash_after:
            raise SystemExit(3)
        return super().audit(case)


class ExposureGameAuditor(CoInAuditor):
    """Asks for all tokens of every audited block, twice, and re-reveals blocks: the oracle
    caps tokens at 10% and counts every block once, so this must score like the reference."""

    def block_scores(self, case, blocks, answer_n):
        for j in blocks:
            case.reveal_tokens(j, 1.0)
        case.reveal_blocks(blocks, self.encoder)
        return super().block_scores(case, blocks, answer_n)
