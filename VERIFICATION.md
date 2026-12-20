# Verification Report (iteration 11, hardening)

## Assessment
The previous hidden test trusted method-written CSVs and manifests and shipped its held-out data in `data/`. It also had a length confound (`REDTEAM.md`).

The gym now runs each method as an auditor process through an audit oracle in `eval/train/` and `eval/test/`. All metrics are recomputed from the oracle's reveal log and its own labels. Test cases exist only in `eval/test/data/cases.bin`.

## Checks run
- **Final job `7533010e-036`** (exit 0):
  - reference end to end (`scripts/method.sh`, `evaluate_train.sh`, `evaluate_test.sh`) with a planted stale `scores_test.json`, which was overwritten;
  - `python validate.py --compare` passes;
  - 26 variant, baseline and shortcut runs through the hidden test, 17 through train;
  - three extra audit seeds.
- **Paired noise**: case bootstrap and seeds (`redteam/hardening/noise.py`).
- **Stub-oracle smoke tests on the login node**: forged, malformed, crashing, non-bool, over-requesting and flooding auditors all behave as specified.

## Final judgment
- Milestone: core_claim.
- Ready for gym use: yes.
- Confidence: medium-high.
- Key limitations (`HARDENING.md` §4):
  - the public release contains the test prompts' original traces, so lookup is forbidden by the rules rather than impossible;
  - the released heads may have been trained on test prompts.
