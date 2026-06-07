# Evaluation Targets

## Primary: coin_end_to_end_detection_ir3
Tests whether an auditing system detects inflated hidden reasoning traces under the paper's high-inflation setting.
- **Metric**: `avg_malicious_dsr` (higher is better)
- **Constraints**: `embedding_exposure_rate` and `token_visibility_rate` (lower is better)
- **How to run**: `bash scripts/method.sh`, then `bash scripts/evaluate.sh`

## Constraint: block_size_exposure
Tests whether detection is achieved while revealing only a limited portion of the hidden reasoning trace.
- **Metrics**: `embedding_exposure_rate` and `token_visibility_rate` (lower is better)
- **How to run**: `bash scripts/evaluate.sh` after producing CoIn method artifacts.

## Future Expansion
The paper also reports standalone token-to-block and block-to-answer matching-head detection tables. They remain in `scoring/reference.json` as paper-reported context, but they are not active optimization targets until a future agent adds matching-head artifact generation and corresponding entries in `scoring/scores.json`. The released benign end-to-end split can be generated with `INCLUDE_BENIGN=1 bash scripts/method.sh`, but it is not a scored target because the paper does not report a directly matching end-to-end benign DSR table value.
