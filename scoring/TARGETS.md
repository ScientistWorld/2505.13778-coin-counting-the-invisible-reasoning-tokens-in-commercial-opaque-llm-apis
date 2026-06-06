# Evaluation Targets

## Primary: coin_end_to_end_detection_ir3
Tests whether an auditing system detects inflated hidden reasoning traces under the paper's high-inflation setting.
- **Metric**: `avg_malicious_dsr` (higher is better)
- **Constraints**: `embedding_exposure_rate` and `token_visibility_rate` (lower is better)
- **How to run**: `bash scripts/method.sh`, then `bash scripts/evaluate.sh`

## Primary: block_to_answer_matching_head
Tests whether a hidden reasoning block can be classified as relevant to the final answer.
- **Metric**: `avg_with_inflation_dsr` (higher is better)
- **How to run**: use the dedicated released matching-head evaluation artifacts when expanding beyond the compact end-to-end run.

## Primary: token_to_block_matching_head
Tests whether sampled hidden tokens are semantically coherent with their enclosing hidden block.
- **Metric**: `avg_with_inflation_dsr` (higher is better)
- **How to run**: use the dedicated released matching-head evaluation artifacts when expanding beyond the compact end-to-end run.

## Constraint: block_size_exposure
Tests whether detection is achieved while revealing only a limited portion of the hidden reasoning trace.
- **Metrics**: `embedding_exposure_rate` and `token_visibility_rate` (lower is better)
- **How to run**: `bash scripts/evaluate.sh` after producing CoIn method artifacts.
