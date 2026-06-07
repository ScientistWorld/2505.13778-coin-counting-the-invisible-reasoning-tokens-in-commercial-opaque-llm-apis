# Experiment Overview

## coin_end_to_end_detection_ir3
Tests the central billing-audit task on hidden reasoning traces. The experiment asks whether the full audit decision correctly separates maliciously inflated responses from clean benign responses under the paper's high-inflation condition while keeping exposure limited.

## merkle_quantity_verification
Tests the billing-count commitment side of the audit. The experiment checks that honest committed token fingerprints verify against the committed root, while altered fingerprints and token-count claims beyond the committed leaves are rejected.

## block_size_exposure
Tests the confidentiality and audit-cost side of the same problem. The purpose is to ensure that improved detection is not achieved by simply exposing all hidden reasoning content.
