## Key Contribution

CoIn is a third-party auditing framework for hidden reasoning-token billing in opaque LLM APIs.

## Approach

CoIn asks the provider to commit to hidden reasoning tokens through fingerprints formed from a block embedding concatenated with each token embedding. SHA-256 hashes of these fingerprints form Merkle-tree leaves, allowing selected token fingerprints to be verified against the committed root.

For adaptive inflation, CoIn adds semantic validity checks. Two matching heads score whether sampled token embeddings fit their enclosing reasoning block and whether a reasoning block supports the final answer. Each head uses the feature vector `[a; b; a-b; a*b; cosine(a,b)]` followed by a two-layer feedforward classifier. A rule verifier or a DeepSets verifier aggregates per-block scores over one or more audit rounds.

## Main Claims

The primary claim is that CoIn detects hidden-token inflation with high DSR under limited exposure. Secondary claims are that the semantic heads perform well as standalone relevance detectors, larger block sizes trade lower audit rounds for higher exposure, and partial embedding/token exposure does not reconstruct the exact hidden text.
