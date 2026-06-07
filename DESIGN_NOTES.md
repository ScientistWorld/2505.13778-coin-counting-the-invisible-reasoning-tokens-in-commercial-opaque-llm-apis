# Train/Test Evaluation Design Notes

## Checked
- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` side by side. The train wrapper calls `eval/train/`, the test wrapper calls `eval/test/`, and the outputs are `scoring/scores_train.json` and `scoring/scores_test.json`.
- Confirmed both slices read method-produced manifests and CSV artifacts under `outputs/` rather than importing or re-running `method/`.
- Confirmed there are no hardcoded method-name defaults in `scripts/evaluate_train.sh` or `scripts/evaluate_test.sh`; methods are discovered from manifests.
- Confirmed train/test score stubs do not exist.
- Ran static checks only: `bash -n` on both wrappers, JSON parsing for `scoring/reference.json`, AST parsing for both Python evaluators, and `python validate.py --reference-only`.

## Changed
- Added `worst_malicious_dsr` to both train and test evaluators. This rewards methods that work across every attack family in the slice instead of only improving the average.
- Added `malicious_dsr_spread` to both train and test evaluators. This penalizes brittle methods with a large best-vs-worst attack-family gap.
- Added matching metric definitions to `scoring/reference.json` with nonzero coefficients so the split has common robustness signals on visible and held-out attack families.
- Reduced the coefficients of the slice-specific `ada2_malicious_dsr` and `ada3_malicious_dsr` metrics so the generic cross-family robustness metrics carry more of the anti-shortcut weight.
- Added the required `description` field to every metric entry in `scoring/reference.json`.

## Runtime Concerns For Next Iteration
- The held-out split depends on the method run having produced `benign`, `ada3`, and `ada4` CSV entries in the manifest. The current pipeline appears to generate all five malicious attack families plus benign, but the runner should confirm this after an actual job.
- Train and test reuse the same benign artifact. That is intentional as a clean-behavior constraint, but it means the train/test gap mainly probes attack-family overfit rather than benign-distribution overfit.
- The new robustness metrics are computed from aggregate per-family CSV accuracies. They sharpen family-level shortcut detection but cannot catch within-family memorization unless future artifacts expose per-example outputs.
- `reference.json` still contains paper-reported standalone matching-head experiments that the train/test split does not actively score. This pass did not remove or reweight those broader reproduction entries; the train/test wrappers focus on the end-to-end artifact interface.
