# Evaluation Targets

## Primary: coin_end_to_end_detection_ir3
Tests whether an auditing system detects inflated hidden reasoning traces under the paper's high-inflation setting.
- **Primary metric**: `balanced_detection_dsr` (higher is better), the mean of malicious-inflation DSR and clean benign DSR.
- **Benefit metrics**: `avg_malicious_dsr`, `worst_malicious_dsr`, `ada2_malicious_dsr`, and `ada3_malicious_dsr` (higher is better)
- **Robustness metric**: `malicious_dsr_spread` (lower is better), discouraging methods that solve one attack family while failing another.
- **Constraints**: `benign_clean_dsr` (higher is better), plus `embedding_exposure_rate` and `token_visibility_rate` (lower is better)
- **How to run**: `bash scripts/method.sh`, then `bash scripts/evaluate.sh`

## Primary: merkle_quantity_verification
Tests whether hidden-token quantity evidence supports billed counts independently of content-quality detection.
- **Primary metric**: `honest_proof_acceptance_rate` (higher is better)
- **Benefit metrics**: `tampered_proof_rejection_rate` and `inflated_count_rejection_rate` (higher is better), measuring rejection of altered audit evidence and unsupported count increases.
- **Constraint**: `audited_token_fraction` (lower is better), preserving limited hidden-token exposure.
- **How to run**: `bash scripts/method.sh`, then `bash scripts/evaluate.sh`

## Constraint: block_size_exposure
Tests whether detection is achieved while revealing only a limited portion of the hidden reasoning trace.
- **Metrics**: `embedding_exposure_rate`, `token_visibility_rate`, and `block_size` (lower is better)
- **How to run**: `bash scripts/evaluate.sh` after producing CoIn method artifacts.

## Future Expansion
The paper also reports standalone local-content and answer-consistency detection tables. They remain in `scoring/reference.json` as paper-reported context, but they are not active optimization targets until a future agent adds corresponding artifact generation and entries in `scoring/scores.json`.
