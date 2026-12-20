## Key Contribution

CoIn is a third-party auditing framework for hidden reasoning-token billing in opaque LLM APIs.

## Approach

**Quantity commitment.** CoIn asks the provider to commit to its hidden reasoning tokens through fingerprints, each a block embedding concatenated with a token embedding. SHA-256 hashes of these fingerprints form the leaves of a Merkle tree, so selected token fingerprints can be checked against the committed root.

**Semantic validity.** Against adaptive inflation, CoIn adds semantic validity checks with two matching heads:
- token-to-block: do the sampled token embeddings fit their enclosing block?
- block-to-answer: does the block support the final answer?

Each head maps `[a; b; a-b; a*b; cosine(a,b)]` through a two-layer feed-forward classifier. A verifier aggregates the per-block scores: either a rule (both mean scores ≥ τ) or a learned DeepSets model over the set of scores.

**Multi-round audit (Algorithm 4).** The audit first checks ⌈γ·α⌉ random blocks (γ = 0.3) with k = 10% of each block's tokens. While the verifier rejects, it adds one more random block, until the verifier accepts or every block has been audited, in which case the bill is flagged.

## Reference implementation in this gym

`method/coin_auditor.py` (`CoInAuditor`) runs Algorithm 4 through the gym's audit oracle. It uses:
- the released MiniLM-L6 matching heads and the released DeepSets verifier, with τ = 0.5, γ = 0.3 and k = 0.1;
- the official token-id embedding table and score definitions from `method/upstream/5_CoIn_pipline`.

`scripts/method.sh` registers it as `outputs/coin_learning_verifier/` and runs the Merkle quantity check (`method/run_merkle_quantity.py`). `scripts/baseline.sh` registers the paper's rule verifier (τ = 0.6).

## Main Claims

**Primary claim.** CoIn detects hidden-token inflation with a high detection success rate, while honest bills are accepted and only a limited share of the hidden trace is exposed.

**Secondary claims.**
- The semantic heads work as standalone relevance detectors.
- Larger blocks trade fewer audit rounds for higher exposure.
- Partial embedding and token exposure does not reconstruct the hidden text.

**Stated limitation.** Detection is weaker at low inflation ratios.
