# Verification Report

## Initial Assessment

The workspace previously had a justified semantic-validity `core_claim`: job `341ce069-fdc` regenerated per-sample prediction artifacts, realized-exposure metadata, `scores.json`, `scores_train.json`, and `scores_test.json`, and `python validate.py --compare` passed.

The most recent audit expanded the active scoring contract to include hidden-token quantity verification. That method and evaluator path now exist, but the current checked-in artifacts do not yet include `outputs/merkle_quantity/manifest.json`, and `scoring/scores.json` does not yet include `merkle_quantity_verification`.

## Issues Found

- Critical: `scoring/TARGETS.md` lists `merkle_quantity_verification`, but the current `scores.json` does not contain that active experiment. This prevents final `core_claim` sign-off under the expanded full-protocol contract.
- Minor: method-facing terms leaked into high-level scoring guidance files that should be usable by from-scratch scientist agents.
- Resolved prior issue: the previous job failure was caused by a CUDA/CPU tensor mismatch in the upstream rounds-capable verifier; this was already patched before the successful retry.
- Residual: the root worktree contains unrelated modified/deleted system files (`README.md`, `manifest.json`, `trajectory/*`) that I did not create and did not revert.

## Fixes Applied

- Reworded `scoring/TARGETS.md`, `scoring/EXPERIMENTS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to remove avoidable method-specific implementation details from scientist-facing guidance.
- Verified the Hugging Face repositories referenced by `scripts/download.sh` resolve successfully with `curl -I -L`.
- Ran `python validate.py --compare`; current semantic and split scores pass structural validation, but the newly active quantity experiment is still pending artifact generation.
- Left `action.yaml` in submit mode so the scheduler regenerates semantic and quantity artifacts through `scripts/run.sh`.

## Final Judgment

The workspace is not ready for final done signaling in this turn because an active scoring target is missing from `scores.json`. The method implementation and evaluator are in place, and the prepared scheduler path should regenerate both the semantic detection artifacts and the hidden-token quantity artifacts. Final sign-off should occur only after the submitted job produces `merkle_quantity_verification` in `scores.json` and `python validate.py --compare` passes.

- Milestone: method_runs
- Ready for gym use: partial
- Confidence: medium
- Key limitation: expanded quantity-verification target is pending a regeneration job
