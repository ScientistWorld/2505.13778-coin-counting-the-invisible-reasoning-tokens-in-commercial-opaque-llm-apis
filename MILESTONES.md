# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-12-20 12:00] - core_claim
- Hardening (iteration 11). The hidden test now runs every registered auditor through an audit oracle and recomputes all numbers from its own reveal log. Cases are length-matched over five domains, the split is by prompt, and IR 1.0 is a new experiment.
- Reference (the paper's Algorithm 4 with the released heads and DeepSets verifier) on the hidden test:
  - IR 3.0: balanced 88.66, avg malicious 89.67, honest accepted 87.66, AER 0.489;
  - IR 1.0: balanced 83.77.

  The paper's direction holds: the rule verifier accepts more honest bills but catches less inflation, and IR 1.0 is harder.
- Every shortcut from `REDTEAM.md` is closed. A trained block-level set verifier beats the reference on every metric (+0.58 normalised rank). See `HARDENING.md`.

### [2026-06-07 10:00] - core_claim
- Job `7cad060f-147` generated both the CoIn semantic detection artifacts and the Merkle token-quantity verification artifacts.
- Fixed the train/test split evaluators to skip incompatible non-detection manifests during output-directory discovery, while keeping explicit manifest evaluation strict.
- `python validate.py --compare` passes with `coin_end_to_end_detection_ir3`, `merkle_quantity_verification`, and `block_size_exposure` present in `scoring/scores.json`.

### [2026-06-07 09:28] - method_runs
- Continuation audit found that the scored semantic-validity pipeline did not actively exercise CoIn's Merkle token-quantity verification component.
- Added `method/run_merkle_quantity.py` to construct token fingerprints from block/token embeddings, build Merkle commitments, verify honest proofs, reject tampered fingerprints, and reject naive count inflation beyond committed leaves.
- Added the `merkle_quantity_verification` scoring target and evaluator support; submitting a regeneration job before restoring `core_claim` under the expanded full-protocol scoring contract.

### [2026-06-07 09:21] - core_claim
- Job `341ce069-fdc` completed the strict artifact regeneration successfully after the verifier device fix.
- Regenerated per-sample prediction CSVs, validation-round CSVs, the method manifest, `scores.json`, `scores_train.json`, and `scores_test.json`.
- `python validate.py --compare` passes with DSR computed from method prediction rows and realized exposure computed from validation rounds.
- Final reproduced core result is 88.7% balanced detection DSR, 95.9% average malicious DSR, 81.5% benign clean DSR, 0.511 embedding exposure, and 0.051 token visibility on the 200-sample-per-split scaled evaluation.

### [2026-06-07 07:37] - core_claim
- Continued from the reset audit state and rechecked the method, evaluator, scoring files, scripts, and briefing deliverables.
- Confirmed the implementation uses the official CoIn pipeline rather than a surrogate, and `scripts/evaluate.sh` independently scores method CSV artifacts.
- Added explicit benign evaluation-file checks to `scripts/run.sh` and `scripts/reproduce.sh`, matching the current balanced clean-plus-malicious scoring contract.

### [2026-06-07 07:37] - method_runs
- Audit found the existing output manifest was stale relative to the stricter evaluator because it lacked explicit protocol exposure fields.
- Tightened `eval/summarize_coin_scores.py` to require `max_samples`, `probing_ratio`, and `token_sampling_ratio` in method artifacts.
- Submitting a regeneration job before restoring `core_claim`.

### [2026-06-07 08:14] - core_claim
- Job `8f9eb3df-a1e` regenerated all CoIn artifacts under the stricter manifest contract with `max_samples=200`, `probing_ratio=0.3`, `token_sampling_ratio=0.1`, and the benign clean split included.
- Reproduced the central claim with 88.7% balanced detection DSR versus the paper's 91.3%, 95.9% average malicious DSR versus 94.7%, and 81.5% benign clean DSR versus the no-inflation reference of 87.9%.
- `python validate.py --compare` passes with artifact-based evaluation and exposure constraints recorded.

### [2026-06-07 08:47] - method_runs
- Tightened the scoring contract so evaluators compute DSR from per-sample prediction artifacts instead of trusting method-reported aggregate accuracy.
- Switched the CoIn wrapper to the official learned-verifier `other_metric` entrypoint, which preserves the same audit algorithm while also emitting per-sample validation rounds and block counts for realized AER.
- Submitting a regeneration job because existing artifacts predate the per-sample prediction and realized-exposure contract.

### [2026-06-07 08:52] - method_runs
- Job `d0aefd87-761` failed before writing refreshed artifacts because the upstream `other_metric` DeepSet verifier kept the lengths tensor on CPU while verifier scores were on CUDA.
- Patched the rounds-capable verifier path to move lengths to the active device, matching the already-working accuracy-only path.
- Resubmitting the artifact regeneration job.

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.
