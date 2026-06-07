# Reproduction Milestones

**Current: core_claim**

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

### [2026-06-07 00:00] - method_runs
- Audited the continuation workspace and confirmed the method is the official CoIn pipeline, not a surrogate: released matching heads, learned DeepSets verifier, token/block embedding relevance scoring, and the official multi-round CoIn evaluation script are used.
- Found the current scored artifacts were still mixed with 10-example fallback runs for `ada3` and `ada4`, so they do not support `core_claim`.
- Tightened the evaluator to reject attack CSVs with fewer labeled samples than the manifest requested, and kept the next step as a full 1,000-sample refresh.

### [2026-06-07 00:00] - method_runs
- Cancelled job `653b722b-a4e` after logs showed the first 1,000-sample attack would take about 20 minutes, making the five-attack matrix exceed the observed one-hour scheduler timeout.
- Scaled the next submitted evaluation to 200 samples per attack while preserving the official CoIn computation and all attack categories.

### [2026-06-07 06:42] - core_claim
- Job `86a82f56-126` completed the official CoIn OpenR1-Math IR=3.0 five-attack matrix on 200 downloaded examples per attack.
- The learning-based verifier reached 95.9 average malicious DSR, with per-attack DSRs of 100.0 naive, 100.0 Ada1, 95.0 Ada2, 85.5 Ada3, and 99.0 Ada4.
- The scored run preserves the paper's exposure constraints: probing ratio 0.3 over block embeddings and token visibility rate 0.03 at block size 256.
- `python validate.py --compare` passes, and the evaluator rejects stale or undersized attack artifacts.

## Stop Justification
- Completed at milestone `core_claim`.
