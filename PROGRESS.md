# Progress

## What Works

Read the paper and cloned the official CoIn implementation into `method/upstream`. Downloaded the released pretrained CoIn matching heads and verifier weights into `data/downloads/CoIn-Matching-Head`. Added a compact end-to-end wrapper that runs the official learning-based CoIn verifier on the released OpenR1-Math IR=3.0 attack files. A CPU smoke job has executed this pipeline successfully end to end.

## Results

Smoke job `385d8774-03d` ran 5 examples for each of the five malicious attack variants. The generated `scoring/scores.json` reports average malicious DSR 96.0, Ada2 DSR 100.0, Ada3 DSR 80.0, embedding exposure rate 0.3, token visibility rate 0.03, and block size 256. Full-run attempt `c714a7db-657` exited successfully but showed that the repo-bundled malicious fixtures contain only 10 examples per attack. These small-sample values establish that the official algorithm and evaluator run, but they are not yet sufficient for the core claim.

Continuation audit on 2026-06-07 found the current artifact set is mixed: `naive`, `ada1`, and `ada2` have 1,000 scored examples, while `ada3` and `ada4` still come from 10-example fallback fixtures. The evaluator now rejects this state instead of writing scores for it.

## Remaining

Run the scaled 200-sample-per-attack OpenR1-Math evaluation from `data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline` for the `core_claim`. Expand later to the full 1,000 samples per attack or standalone matching-head tables if scheduler time allows.

## Issues

The complete HuggingFace CoIn auditing dataset mirror hit unauthenticated rate limits after partially downloading large training files. The required pretrained model package downloaded successfully. The runner now uses the full released OpenR1-Math CoIn pipeline evaluation subset from HuggingFace for the core claim and falls back to the compact repository fixtures only when the downloaded subset is absent.

The previous evaluator trusted whatever CSVs were listed in the manifest, so a stale mixed run could appear as a valid 1,000-sample result. `eval/summarize_coin_scores.py` now checks each attack CSV's `total_labeled_samples` against the manifest's requested `max_samples`, and `scripts/run.sh`/`scripts/reproduce.sh` clear stale output directories before running.

Job `653b722b-a4e` confirmed the full 1,000-sample setting is too slow for the observed one-hour scheduler timeout: the first attack reached only 985/1000 preprocessing steps after about 20 minutes, implying roughly 100 minutes for all five attacks. The next run scales only the number of evaluated samples to 200 per attack while preserving the official CoIn pipeline, all five attack types, block size 256, token ratio 0.1, probing ratio 0.3, and learned verifier threshold 0.5.

## Deviations from Paper

Initial job uses the released pretrained CoIn heads instead of training them from scratch. This preserves the paper's algorithm and uses official artifacts, but it is not yet a from-scratch reproduction. The first smoke test also scales evaluation from 1,000 to 5 examples per attack to validate the container and pipeline before running the full benchmark.

The current core-claim attempt uses 200 examples per attack instead of the paper's 1,000-example evaluation split because the observed job timeout prevents the full five-attack matrix from completing. This scales evaluation size only; it does not replace the algorithm or attack procedure.
