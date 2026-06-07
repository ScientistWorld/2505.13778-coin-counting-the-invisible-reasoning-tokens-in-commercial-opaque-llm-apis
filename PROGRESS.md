# Progress

## What Works

Read the paper and cloned the official CoIn implementation into `method/upstream`. Downloaded the released pretrained CoIn matching heads and verifier weights into `data/downloads/CoIn-Matching-Head`. Added an end-to-end wrapper that runs the official learning-based CoIn verifier on the released OpenR1-Math IR=3.0 attack files. Job `86a82f56-126` completed the five-attack malicious evaluation on downloaded data, and `scripts/evaluate.sh` writes artifact-based scores without importing `method/`.

## Results

Smoke job `385d8774-03d` ran 5 examples for each of the five malicious attack variants. Full-run attempt `c714a7db-657` exited successfully but showed that the repo-bundled malicious fixtures contain only 10 examples per attack, so the runner was rewired to use the downloaded HuggingFace evaluation subset.

Core-claim job `86a82f56-126` ran 200 downloaded examples for each malicious attack at IR=3.0. The reproduced `scoring/scores.json` reports average malicious DSR 95.9 against the paper's 94.7, Ada2 DSR 95.0 against 84.3, and Ada3 DSR 85.5 against 93.1. The same score file records the constraint side of the claim: benign clean DSR 81.5 against the paper's reported no-inflation reference of 87.9, embedding exposure rate 0.3, token visibility rate 0.03, and block size 256. `python validate.py --compare` passes.

Continuation job `880edbf6-b3f` reran the packaged reproduction path with the benign split enabled. It reproduced the same malicious results and generated `outputs/coin_pipeline/benign_learned.csv` with 81.5% benign accuracy on 200 clean OpenR1-Math examples. The evaluator now includes this clean-run artifact in the primary balanced detection score so an always-malicious detector cannot satisfy the benchmark. The job ended with `python validate.py --compare` passing.

## Remaining

The reusable environment reaches `core_claim`. Higher milestones would require either scheduler support for the full 1,000-sample five-attack matrix or additional artifact generation for the standalone token-to-block and block-to-answer matching-head tables.

Final validation on 2026-06-07: `python validate.py --compare` passes. The active `scores.json` includes the benefit metric (`avg_malicious_dsr`), the clean-benign constraint (`benign_clean_dsr`), and exposure constraints (`embedding_exposure_rate`, `token_visibility_rate`) for the core claim.

Job `880edbf6-b3f` also validates the final `scripts/run.sh` path used by the scheduler: it clears stale CoIn outputs, runs the official pipeline on 200 examples per split, writes the manifest and score file, and executes the repository validator.

## Issues

The complete HuggingFace CoIn auditing dataset mirror hit unauthenticated rate limits after partially downloading large training files. The required pretrained model package downloaded successfully. The runner now uses the full released OpenR1-Math CoIn pipeline evaluation subset from HuggingFace for the core claim and falls back to the compact repository fixtures only when the downloaded subset is absent.

Continuation audit on 2026-06-07 found a stale mixed artifact set: `naive`, `ada1`, and `ada2` had 1,000 scored examples, while `ada3` and `ada4` still came from 10-example fallback fixtures. The previous evaluator trusted whatever CSVs were listed in the manifest, so a stale mixed run could appear valid. `eval/summarize_coin_scores.py` now checks each attack CSV's `total_labeled_samples` against the manifest's requested `max_samples`, and `scripts/run.sh`/`scripts/reproduce.sh` clear stale output directories before running.

The same audit found that malicious-only scoring could be beaten by a trivial always-malicious detector. `eval/summarize_coin_scores.py` now requires a benign clean-run CSV, includes `benign_clean_dsr`, and reports `balanced_detection_dsr` as the primary metric. Exposure values are read from the run CSV/manifest protocol settings instead of being unconditional constants.

Job `653b722b-a4e` confirmed the full 1,000-sample setting is too slow for the observed one-hour scheduler timeout: the first attack reached only 985/1000 preprocessing steps after about 20 minutes, implying roughly 100 minutes for all five attacks. The next run scales only the number of evaluated samples to 200 per attack while preserving the official CoIn pipeline, all five attack types, block size 256, token ratio 0.1, probing ratio 0.3, and learned verifier threshold 0.5.

## Deviations from Paper

Initial job uses the released pretrained CoIn heads instead of training them from scratch. This preserves the paper's algorithm and uses official artifacts, but it is not yet a from-scratch reproduction. The first smoke test also scales evaluation from 1,000 to 5 examples per attack to validate the container and pipeline before running the full benchmark.

The current core-claim attempt uses 200 examples per attack instead of the paper's 1,000-example evaluation split because the observed job timeout prevents the full five-attack matrix from completing. This scales evaluation size only; it does not replace the algorithm or attack procedure.

## Continuation Audit

The 2026-06-07 continuation audit found that the implementation is the official CoIn pipeline rather than a surrogate, `scripts/evaluate.sh` works standalone, and validation passes. The released clean OpenR1-Math evaluation file is now part of the scored core-claim contract through `benign_clean_dsr`; the paper reference uses the reported no-inflation DSR as the clean-reference value.
