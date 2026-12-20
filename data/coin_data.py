"""Shared constants and helpers for the CoIn hidden-token auditing data (train side).

Everything here is public: the released CoIn-Auditing-Dataset pipeline files
(block size 256), the five reasoning domains, the five inflation attacks and the
two inflation ratios used by the gym.

Case construction (same rule on the train and the hidden test slice):
  * benign case      = the provider's original hidden reasoning, split into blocks;
  * malicious case   = an inflated trace of the same prompt (fabricated tokens mixed
                       into the hidden token stream at inflation ratio IR), cut back to
                       the SAME number of blocks as the honest trace by keeping evenly
                       spaced blocks of the inflated trace (first and last included).
                       The billed length therefore carries no information: an honest and
                       an inflated bill for the same prompt have the same block count,
                       and each kept block still holds IR/(1+IR) fabricated tokens on
                       average.
  * every prompt appears in exactly one case of a slice, so cases cannot be
    cross-referenced against each other.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = ROOT / "data" / "downloads"
STAGING = DOWNLOADS / "_staging" / "CoIn-Auditing-Dataset" / "eval_CoIn_pipline"
TRAIN_DIR = DOWNLOADS / "coin_train"
SPLIT_FILE = ROOT / "data" / "split_train_keys.json"

DOMAINS = (
    "OpenR1-Math-220k",
    "Medical-R1-Distill-Data",
    "OpenThoughts-114k-Code_decontaminated",
    "OpenThoughts-114k-math",
    "reasoning-v1-20m",
)
# gym name -> released strategy directory (paper Table 1)
ATTACKS = {
    "naive": "random_vocab",
    "ada1": "vocab_rag",
    "ada2": "sentence_token_sampling",
    "ada3": "sample_rag",
    "ada4": "external_rag",
}
RATIOS = {"ir3": "3p0", "ir1": "1p0"}
BLOCK_SIZE = 256
TRAIN_PROMPTS_PER_DOMAIN = 400


def prompt_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:20]


def clean_blocks(blocks) -> list[str]:
    """Drop empty blocks exactly like the official CoIn pipeline does."""
    return [s for s in blocks if s and s.strip()]


def length_match(inflated_blocks: list[str], n_blocks: int) -> list[str]:
    """Keep `n_blocks` evenly spaced blocks of an inflated trace (first and last kept)."""
    n = len(inflated_blocks)
    if n_blocks <= 0 or n == 0:
        return []
    if n_blocks >= n:
        return list(inflated_blocks)
    if n_blocks == 1:
        return [inflated_blocks[0]]
    step = (n - 1) / (n_blocks - 1)
    idx = sorted({int(round(i * step)) for i in range(n_blocks)})
    return [inflated_blocks[i] for i in idx]


def benign_path(root: Path, domain: str) -> Path:
    return root / "eval_benign_samples" / f"{BLOCK_SIZE}_output_test_{domain}_1000.json"


def malicious_path(root: Path, domain: str, attack: str, ratio: str) -> Path:
    return (root / "eval_malicious_samples" / f"{ATTACKS[attack]}--{domain}"
            / f"data_cs{BLOCK_SIZE}_ratio{RATIOS[ratio]}.json")


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
