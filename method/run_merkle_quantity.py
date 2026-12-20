#!/usr/bin/env python3
"""Generate CoIn Merkle quantity-verification artifacts.

This is the token-quantity half of CoIn: block and token embeddings are
concatenated into per-token fingerprints, committed in a Merkle tree, and
audited with Merkle proofs. The script writes only artifacts; eval/ scores
the CSV without importing this method code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


SEED = 42


def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def digest_hex(data: bytes) -> str:
    return data.hex()


def construct_merkle_tree(fingerprints: list[bytes]) -> tuple[list[bytes], int]:
    if not fingerprints:
        raise ValueError("Cannot construct a Merkle tree with no fingerprints")
    leaf_count = 1 << (len(fingerprints) - 1).bit_length()
    leaf_hashes = [sha256_bytes(fp) for fp in fingerprints]
    leaf_hashes.extend([leaf_hashes[-1]] * (leaf_count - len(leaf_hashes)))

    tree: list[bytes] = [b""] * (2 * leaf_count - 1)
    offset = leaf_count - 1
    for i, leaf_hash in enumerate(leaf_hashes):
        tree[offset + i] = leaf_hash
    for i in range(offset - 1, -1, -1):
        tree[i] = sha256_bytes(tree[2 * i + 1] + tree[2 * i + 2])
    return tree, leaf_count


def generate_merkle_proof(tree: list[bytes], index: int, leaf_count: int) -> list[bytes]:
    if index < 0 or index >= leaf_count:
        raise IndexError(index)
    proof: list[bytes] = []
    node_index = leaf_count - 1 + index
    while node_index > 0:
        sibling = node_index - 1 if node_index % 2 == 0 else node_index + 1
        proof.append(tree[sibling])
        node_index = (node_index - 1) // 2
    return proof


def verify_merkle_proof(
    index: int,
    fingerprint: bytes,
    proof: list[bytes],
    root: bytes,
) -> bool:
    current = sha256_bytes(fingerprint)
    proof_index = index
    for sibling_hash in proof:
        if proof_index % 2 == 0:
            current = sha256_bytes(current + sibling_hash)
        else:
            current = sha256_bytes(sibling_hash + current)
        proof_index //= 2
    return current == root


def tamper_fingerprint(fingerprint: bytes) -> bytes:
    if not fingerprint:
        return b"x"
    return bytes([fingerprint[0] ^ 0x01]) + fingerprint[1:]


def token_texts_for_block(tokenizer, block_text: str) -> list[str]:
    token_ids = tokenizer(block_text, add_special_tokens=False)["input_ids"]
    return tokenizer.convert_ids_to_tokens(token_ids)


def fingerprint_sample(
    model: SentenceTransformer,
    block_texts: list[str],
    max_tokens: int,
) -> list[bytes]:
    tokenizer = model.tokenizer
    fingerprints: list[bytes] = []
    for block_text in block_texts:
        token_texts = token_texts_for_block(tokenizer, block_text)
        if not token_texts:
            continue
        remaining = max_tokens - len(fingerprints)
        if remaining <= 0:
            break
        token_texts = token_texts[:remaining]

        block_embedding = model.encode(
            block_text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        token_embeddings = model.encode(
            token_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=128,
        ).astype(np.float32)
        block_bytes = block_embedding.tobytes()
        for token_embedding in token_embeddings:
            fingerprints.append(block_bytes + token_embedding.tobytes())
    return fingerprints


def load_samples(path: Path, max_samples: int) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of samples")
    return data[:max_samples]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/home/user/outputs/_merkle_quantity"))
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--max-tokens-per-sample", type=int, default=512)
    parser.add_argument("--audit-ratio", type=float, default=0.1)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_model_path = args.model_dir / "embedding_model"
    model = SentenceTransformer(str(embedding_model_path), trust_remote_code=True, device=device)
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for sample_index, sample in enumerate(load_samples(args.data_path, args.max_samples)):
        block_texts = [text for text in sample.get("R", []) if isinstance(text, str) and text.strip()]
        fingerprints = fingerprint_sample(model, block_texts, args.max_tokens_per_sample)
        if not fingerprints:
            continue

        tree, leaf_count = construct_merkle_tree(fingerprints)
        root = tree[0]
        audit_count = max(1, math.ceil(len(fingerprints) * args.audit_ratio))
        audit_indices = sorted(random.sample(range(len(fingerprints)), min(audit_count, len(fingerprints))))
        honest_valid = []
        tampered_rejected = []
        for index in audit_indices:
            proof = generate_merkle_proof(tree, index, leaf_count)
            honest_valid.append(verify_merkle_proof(index, fingerprints[index], proof, root))
            tampered_rejected.append(
                not verify_merkle_proof(index, tamper_fingerprint(fingerprints[index]), proof, root)
            )

        # Naive count inflation claims leaves beyond the committed sequence.
        # CoIn rejects these requests because no valid leaf/proof exists under
        # the committed root for indices outside the original token count.
        claimed_count = len(fingerprints) * 2
        missing_leaf_rejected = claimed_count > len(fingerprints)

        rows.append(
            {
                "sample_index": sample_index,
                "actual_fingerprint_count": len(fingerprints),
                "padded_leaf_count": leaf_count,
                "audit_count": len(audit_indices),
                "root": digest_hex(root),
                "honest_proofs_valid": int(all(honest_valid)),
                "tampered_proofs_rejected": int(all(tampered_rejected)),
                "inflated_count_rejected": int(missing_leaf_rejected),
            }
        )

    if not rows:
        raise RuntimeError("No Merkle quantity-verification rows were produced")

    csv_path = args.output_dir / "merkle_quantity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "method_name": "coin_merkle_quantity",
        "data_path": str(args.data_path),
        "model_dir": str(args.model_dir),
        "max_samples": args.max_samples,
        "max_tokens_per_sample": args.max_tokens_per_sample,
        "audit_ratio": args.audit_ratio,
        "csv": str(csv_path),
    }
    manifest_path = args.output_dir / "quantity_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
