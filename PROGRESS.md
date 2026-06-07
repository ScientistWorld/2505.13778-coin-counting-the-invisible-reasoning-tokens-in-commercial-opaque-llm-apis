# Progress

## What Works

Read the paper and cloned the official CoIn implementation into `method/upstream`. Downloaded the released pretrained CoIn matching heads and verifier weights into `data/downloads/CoIn-Matching-Head`. Added an end-to-end wrapper that runs the official learning-based CoIn verifier on the released OpenR1-Math IR=3.0 attack files. Job `86a82f56-126` completed the five-attack malicious evaluation on downloaded data, and `scripts/evaluate.sh` writes artifact-based scores without importing `method/`.

## Results

Smoke job `385d8774-03d` ran 5 examples for each of the five malicious attack variants. Full-run attempt `c714a7db-657` exited successfully but showed that the repo-bundled malicious fixtures contain only 10 examples per attack, so the runner was rewired to use the downloaded HuggingFace evaluation subset.

Core-claim job `86a82f56-126` ran 200 downloaded examples for each malicious attack at IR=3.0. The reproduced `scoring/scores.json` reports average malicious DSR 95.9 against the paper's 94.7, Ada2 DSR 95.0 against 84.3, and Ada3 DSR 85.5 against 93.1. The same score file records the constraint side of the claim: embedding exposure rate 0.3, token visibility rate 0.03, and block size 256. `python validate.py --compare` passes.

Continuation job `880edbf6-b3f` reran the packaged reproduction path with the optional benign split enabled. It reproduced the same scored malicious results and generated `outputs/coin_pipeline/benign_learned.csv` with 81.5% benign accuracy on 200 clean OpenR1-Math examples. The benign artifact is useful as a sanity check for future work but remains unscored because the paper does not report a directly matching end-to-end benign DSR reference value. The job ended with `python validate.py --compare` passing.

## Remaining

The reusable environment reaches `core_claim`. Higher milestones would require either scheduler support for the full 1,000-sample five-attack matrix or additional artifact generation for the standalone token-to-block and block-to-answer matching-head tables.

Final validation on 2026-06-07: `python validate.py --compare` passes. The active `scores.json` includes both the benefit metric (`avg_malicious_dsr`) and the constraint metrics (`embedding_exposure_rate`, `token_visibility_rate`) for the core claim.

Job `880edbf6-b3f` also validates the final `scripts/run.sh` path used by the scheduler: it clears stale CoIn outputs, runs the official pipeline on 200 examples per split, writes the manifest and score file, and executes the repository validator.

## Issues

The complete HuggingFace CoIn auditing dataset mirror hit unauthenticated rate limits after partially downloading large training files. The required pretrained model package downloaded successfully. The runner now uses the full released OpenR1-Math CoIn pipeline evaluation subset from HuggingFace for the core claim and falls back to the compact repository fixtures only when the downloaded subset is absent.

Continuation audit on 2026-06-07 found a stale mixed artifact set: `naive`, `ada1`, and `ada2` had 1,000 scored examples, while `ada3` and `ada4` still came from 10-example fallback fixtures. The previous evaluator trusted whatever CSVs were listed in the manifest, so a stale mixed run could appear valid. `eval/summarize_coin_scores.py` now checks each attack CSV's `total_labeled_samples` against the manifest's requested `max_samples`, and `scripts/run.sh`/`scripts/reproduce.sh` clear stale output directories before running.

Job `653b722b-a4e` confirmed the full 1,000-sample setting is too slow for the observed one-hour scheduler timeout: the first attack reached only 985/1000 preprocessing steps after about 20 minutes, implying roughly 100 minutes for all five attacks. The next run scales only the number of evaluated samples to 200 per attack while preserving the official CoIn pipeline, all five attack types, block size 256, token ratio 0.1, probing ratio 0.3, and learned verifier threshold 0.5.

## Deviations from Paper

Initial job uses the released pretrained CoIn heads instead of training them from scratch. This preserves the paper's algorithm and uses official artifacts, but it is not yet a from-scratch reproduction. The first smoke test also scales evaluation from 1,000 to 5 examples per attack to validate the container and pipeline before running the full benchmark.

The current core-claim attempt uses 200 examples per attack instead of the paper's 1,000-example evaluation split because the observed job timeout prevents the full five-attack matrix from completing. This scales evaluation size only; it does not replace the algorithm or attack procedure.

## Continuation Audit

The 2026-06-07 continuation audit found that the implementation is the official CoIn pipeline rather than a surrogate, `scripts/evaluate.sh` works standalone, and validation passes. I added an optional benign end-to-end run artifact using the released clean OpenR1-Math evaluation file already downloaded with the malicious attack files. It is intentionally not included in `scores.json` because `validate.py` requires scored experiments to exist in `reference.json`, and the paper does not report a directly matching end-to-end benign DSR table value.
