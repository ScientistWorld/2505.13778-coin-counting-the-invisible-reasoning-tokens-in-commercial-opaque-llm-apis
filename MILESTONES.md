# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-06 00:00] - none
- Read the paper and extracted the CoIn algorithm: Merkle commitments over token/block embedding fingerprints, two semantic matching heads, and a multi-round verifier.
- Cloned the official implementation and downloaded released matching-head/verifier weights.
- Prepared a compact compute-node smoke test for the official end-to-end pipeline.

### [2026-06-06 00:00] - none
- Audited the continuation workspace: method code uses the official CoIn pipeline, evaluation is artifact-based and independent from `method/`, and `reference.json` validates.
- Fixed the method wrapper to prefer the paper's MiniLM-L6 matching-head artifacts and removed unscored matching-head experiments from active optimization targets.

### [2026-06-06 09:04] - method_runs
- CPU smoke job `385d8774-03d` completed successfully on the official CoIn end-to-end pipeline.
- Evaluated five OpenR1-Math IR=3.0 attack variants with 5 examples each and wrote `scoring/scores.json`.
- Smoke scores were plausible against the paper: average malicious DSR 96.0, Ada2 DSR 100.0, Ada3 DSR 80.0, with exposure constraints recorded.

### [2026-06-06 09:12] - method_runs
- Full-run attempt `c714a7db-657` exited successfully but revealed that the repo-bundled malicious fixtures contain only 10 examples per attack even when `MAX_SAMPLES=1000`.
- Downloaded the full public OpenR1-Math CoIn pipeline evaluation subset from HuggingFace and rewired the method runner to prefer it.

## Stop Justification
- Completed at milestone `method_runs`.
