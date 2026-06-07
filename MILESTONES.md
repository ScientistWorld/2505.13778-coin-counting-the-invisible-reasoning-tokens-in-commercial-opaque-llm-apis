# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.

## Stop Justification
- Completed at milestone `core_claim`.
