# Progress

## What Works

Read the paper and cloned the official CoIn implementation into `method/upstream`. Downloaded the released pretrained CoIn matching heads and verifier weights into `data/downloads/CoIn-Matching-Head`. Added a compact end-to-end wrapper that runs the official learning-based CoIn verifier on the released OpenR1-Math IR=3.0 attack files. A CPU smoke job has executed this pipeline successfully end to end.

## Results

Smoke job `385d8774-03d` ran 5 examples for each of the five malicious attack variants. The generated `scoring/scores.json` reports average malicious DSR 96.0, Ada2 DSR 100.0, Ada3 DSR 80.0, embedding exposure rate 0.3, token visibility rate 0.03, and block size 256. Full-run attempt `c714a7db-657` exited successfully but showed that the repo-bundled malicious fixtures contain only 10 examples per attack. These small-sample values establish that the official algorithm and evaluator run, but they are not yet sufficient for the core claim.

## Remaining

Run the full 1,000-sample OpenR1-Math evaluation from `data/downloads/CoIn-Auditing-Dataset/eval_CoIn_pipline` for the `core_claim`. Expand later to standalone matching-head tables if budget allows.

## Issues

The complete HuggingFace CoIn auditing dataset mirror hit unauthenticated rate limits after partially downloading large training files. The required pretrained model package downloaded successfully. The runner now uses the full released OpenR1-Math CoIn pipeline evaluation subset from HuggingFace for the core claim and falls back to the compact repository fixtures only when the downloaded subset is absent.

## Deviations from Paper

Initial job uses the released pretrained CoIn heads instead of training them from scratch. This preserves the paper's algorithm and uses official artifacts, but it is not yet a from-scratch reproduction. The first smoke test also scales evaluation from 1,000 to 5 examples per attack to validate the container and pipeline before running the full benchmark.
