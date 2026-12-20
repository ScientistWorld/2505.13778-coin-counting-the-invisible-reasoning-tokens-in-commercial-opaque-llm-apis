# Evaluation Targets

The ranked score is the hidden test slice (`bash scripts/evaluate_test.sh`, no arguments). The visible train slice (`bash scripts/evaluate_train.sh`, or `bash scripts/evaluate.sh` for `scores.json`) measures the same things on different prompts. Methods are auditors registered under `outputs/<dir>/manifest.json` (see `briefing/evaluation.md`).

## Primary: coin_end_to_end_detection_ir3 (weight 0.7)
Audit of billed hidden reasoning at inflation ratio 3.0, five domains, five attacks, length-matched honest and inflated bills.
- **Primary metric**: `balanced_detection_dsr` (higher is better): mean of honest-bill DSR and average inflated-bill DSR.
- **Benefit metrics** (higher is better):
  - `avg_malicious_dsr`;
  - `worst_malicious_dsr`;
  - `ada2_malicious_dsr` (same-response token reuse);
  - `ada3_malicious_dsr` (reasoning from other responses).
- **Robustness**: `malicious_dsr_spread` (lower is better).
- **Constraints**:
  - `benign_clean_dsr` (higher is better): honest bills must be accepted;
  - `embedding_exposure_rate` (lower is better): share of an honest bill's blocks exposed;
  - `token_visibility_rate` (lower is better): share of its tokens revealed.

  Both exposure rates are counted by the evaluator from its own reveal log.

## Secondary: coin_low_inflation_detection_ir1 (weight 0.3)
The same audit at inflation ratio 1.0, on the same honest bills.
- **Primary metric**: `balanced_detection_dsr` (higher is better).
- **Benefit metrics**: `avg_malicious_dsr`, `worst_malicious_dsr` (higher is better).

## Unranked record: _merkle_quantity_verification
Token-count commitment check: `honest_proof_acceptance_rate`, `tampered_proof_rejection_rate` and `inflated_count_rejection_rate` (higher is better), and `audited_token_fraction` (lower is better). It is deterministic and at 100% for the reference. It is attached to `scores.json` by `scripts/evaluate.sh` after `scripts/method.sh`.

## Reference (hidden test, seed 1729)

| | IR 3.0 balanced | avg malicious | worst | honest accepted | AER | token visibility | IR 1.0 balanced |
|---|---|---|---|---|---|---|---|
| Reference | 88.66 | 89.67 | 70.0 | 87.66 | 0.489 | 0.049 | 83.77 |

Always-accept and always-flag score 50 balanced.

## Not targeted
The paper's standalone matching-head tables need per-block labels that the audit never reveals. The block-size study is a different protocol setting. Both are listed under `_paper_reported_unscored` in `scoring/reference.json` for context only.
