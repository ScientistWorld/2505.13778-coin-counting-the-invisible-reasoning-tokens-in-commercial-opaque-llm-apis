# Progress

## What Works

Read the paper and cloned the official CoIn implementation into `method/upstream`. Downloaded the released pretrained CoIn matching heads and verifier weights into `data/downloads/CoIn-Matching-Head`. Added a compact end-to-end wrapper that runs the official learning-based CoIn verifier on the released OpenR1-Math IR=3.0 attack files.

## Results

No compute-node results yet. The next submitted job will run a 50-sample smoke test across the five attack variants and write `scoring/scores.json`.

## Remaining

Run the smoke test to establish `method_runs`, then increase to the full 1,000-sample OpenR1-Math evaluation for the `core_claim`. Expand later to standalone matching-head tables if budget allows.

## Issues

The complete HuggingFace CoIn auditing dataset mirror hit unauthenticated rate limits after partially downloading large training files. The compact end-to-end evaluation files needed for the first job are already included in the official repository, and the required pretrained model package downloaded successfully.

## Deviations from Paper

Initial job uses the released pretrained CoIn heads instead of training them from scratch. This preserves the paper's algorithm and uses official artifacts, but it is not yet a from-scratch reproduction. The first smoke test also scales evaluation from 1,000 to 50 examples per attack to validate the container and pipeline before running the full benchmark.
