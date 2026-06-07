# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 06:47] - core_claim
- Official CoIn pipeline wrapper runs the released learned verifier over five IR=3.0 malicious attack variants.
- Artifact-based evaluator reports average malicious DSR 95.9% with embedding exposure 0.30 and token visibility 0.03, supporting the paper's central detection-with-limited-exposure claim.
- `python validate.py --compare` passes with import-separation checks.

### [2026-06-07 07:10] - core_claim
- Continuation audit confirmed the method uses the official CoIn semantic-head and DeepSets verifier pipeline, not a surrogate.
- `scripts/evaluate.sh` works standalone and reads method-generated CSV artifacts.
- Added optional benign split generation for `scripts/reproduce.sh`; it remains outside `scores.json` because the paper does not report a matching end-to-end benign reference number.

### [2026-06-07 07:35] - core_claim
- Job `880edbf6-b3f` completed the final packaged scheduler path with five IR=3.0 malicious attack variants plus the optional benign split.
- Reproduced malicious DSR remains 95.9% average with exposure constraints 0.30 embedding exposure and 0.03 token visibility.
- Final job validation passed with `python validate.py --compare`.

## Stop Justification
- Completed at milestone `core_claim`.
