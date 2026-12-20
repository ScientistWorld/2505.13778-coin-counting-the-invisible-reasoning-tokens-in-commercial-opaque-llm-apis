"""Probe auditor: no matching heads, no token reveals, no learned verifier.
Reveals the same ceil(gamma*alpha) random blocks as the reference and accepts the bill when the
mean raw cosine between the block embeddings and the answer embedding is at least `thr`."""
import math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
from coin_auditor import HEADS  # noqa: E402

class CosineAuditor:
    def __init__(self, thr: float = 0.4, gamma: float = 0.3, encoder: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        import torch
        self.model = SentenceTransformer(str(HEADS[encoder][0] / "embedding_model"), device="cuda" if torch.cuda.is_available() else "cpu")
        self.thr, self.gamma, self.encoder = float(thr), float(gamma), encoder

    def audit(self, case) -> bool:
        alpha = case.num_blocks
        if alpha <= 0:
            return False
        n0 = min(alpha, math.ceil(max(1, self.gamma * alpha)))
        embs = np.stack(case.reveal_blocks(list(case.random_order)[:n0], self.encoder)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
        a = self.model.encode(case.answer, normalize_embeddings=True)
        return float((embs @ a).mean()) >= self.thr
