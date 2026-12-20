#!/usr/bin/env python3
"""Encode every hidden-reasoning block once per frozen encoder (GPU job).

The CoIn matching heads in data/downloads share one frozen sentence encoder per
size (TokensToBlock and BlockToAnswer embedding_model weights are byte-identical),
so per-block sentence embeddings and token ids are seed-independent. The
seed-dependent parts of the official pipeline (block shuffle and the 10% token
sample) are replayed later in coin_sim.py with the same python `random` calls.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CACHE, ENCODER_DIRS, FILES, N_EVAL  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def token_cache(model: SentenceTransformer, tb_dir: Path, enc: str) -> Path:
    out = CACHE / f"{enc}_tokcache.pt"
    if out.exists():
        return out
    src = tb_dir / "tokenid_embedding_cache.pt"
    if src.exists():
        raw = torch.load(src, map_location="cpu", weights_only=False)
        ids = sorted(int(k) for k in raw)
        embs = torch.stack([raw[i].float().cpu() for i in ids])
    else:
        # Same construction as MatchingInference._build_token_embedding_cache.
        vocab = model.tokenizer.get_vocab()
        items = [(tok, idx) for tok, idx in vocab.items() if not tok.startswith("[") and tok.strip()]
        toks = [t for t, _ in items]
        ids = [int(i) for _, i in items]
        embs = model.encode(toks, convert_to_tensor=True, show_progress_bar=False, device=DEVICE).float().cpu()
    vsize = max(len(model.tokenizer.get_vocab()), max(ids) + 1)
    dense = torch.zeros(vsize, embs.shape[1])
    valid = torch.zeros(vsize, dtype=torch.bool)
    dense[torch.tensor(ids)] = embs
    valid[torch.tensor(ids)] = True
    torch.save({"emb": dense, "valid": valid}, out)
    print(f"[cache] token cache {enc}: {int(valid.sum())} ids -> {out}", flush=True)
    return out


def encode_file(model, enc: str, name: str, start: int, end: int) -> None:
    out = CACHE / f"{enc}_{name}_{start}_{end}.pt"
    if out.exists():
        print(f"[cache] exists {out}", flush=True)
        return
    t0 = time.time()
    data = json.loads(FILES[name].read_text(encoding="utf-8"))[start:end]
    uid: dict[str, int] = {}
    texts: list[str] = []

    def get(t: str) -> int:
        if t not in uid:
            uid[t] = len(texts)
            texts.append(t)
        return uid[t]

    labels, blocks, answers = [], [], []
    for item in data:
        filt = [s for s in item["R"] if s and s.strip()]
        blocks.append([get(s) for s in filt])
        answers.append(get(item["A"]))
        labels.append(item.get("label"))
    tok = model.tokenizer
    block_uids = sorted({u for bl in blocks for u in bl})
    tok_ids: dict[int, list[int]] = {}
    for i in range(0, len(block_uids), 2048):
        chunk = block_uids[i:i + 2048]
        enc_ids = tok([texts[u] for u in chunk], add_special_tokens=False)["input_ids"]
        for u, ids in zip(chunk, enc_ids):
            tok_ids[u] = list(ids)
    emb = model.encode(texts, batch_size=128, convert_to_tensor=True, show_progress_bar=False,
                       device=DEVICE).float().cpu()
    torch.save({"labels": labels, "blocks": blocks, "answers": answers, "emb": emb,
                "tok_ids": tok_ids, "start": start, "end": end}, out)
    print(f"[cache] {enc} {name}[{start}:{end}] samples={len(data)} texts={len(texts)} "
          f"{time.time() - t0:.0f}s -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["L6", "L12"])
    ap.add_argument("--extra-train", action="store_true",
                    help="also encode samples 200..999 of the visible train files (L6 only)")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for enc in args.encoders:
        tb_dir, _ = ENCODER_DIRS[enc]
        model = SentenceTransformer(str(tb_dir / "embedding_model"), trust_remote_code=True, device=DEVICE)
        model.eval()
        token_cache(model, tb_dir, enc)
        for name in FILES:
            encode_file(model, enc, name, 0, N_EVAL)
        if args.extra_train and enc == "L6":
            for name in ("benign", "naive", "ada1", "ada2"):
                encode_file(model, enc, name, N_EVAL, 1000)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
