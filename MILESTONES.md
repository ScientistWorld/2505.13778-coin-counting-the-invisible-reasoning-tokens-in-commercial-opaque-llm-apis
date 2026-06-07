# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-07 07:37] - core_claim
- Continued from the reset audit state and rechecked the method, evaluator, scoring files, scripts, and briefing deliverables.
- Confirmed the implementation uses the official CoIn pipeline rather than a surrogate, and `scripts/evaluate.sh` independently scores method CSV artifacts.
- Added explicit benign evaluation-file checks to `scripts/run.sh` and `scripts/reproduce.sh`, matching the current balanced clean-plus-malicious scoring contract.

### [2026-06-07 07:37] - method_runs
- Audit found the existing output manifest was stale relative to the stricter evaluator because it lacked explicit protocol exposure fields.
- Tightened `eval/summarize_coin_scores.py` to require `max_samples`, `probing_ratio`, and `token_sampling_ratio` in method artifacts.
- Submitting a regeneration job before restoring `core_claim`.

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.

## Stop Justification
- Not stopped; stricter artifact regeneration is pending.
