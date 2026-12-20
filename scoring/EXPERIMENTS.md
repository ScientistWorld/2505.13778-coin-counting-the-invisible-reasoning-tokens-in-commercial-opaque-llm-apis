# Experiment Overview

## coin_end_to_end_detection_ir3
Establishes the central billing-audit claim. When three of every four billed hidden tokens are fabricated, can an auditor that sees only limited evidence separate inflated bills from honest ones? It must:
- flag every fabrication strategy, including those that reuse the response's own tokens or reasoning from other responses;
- accept honest bills;
- keep the share of the hidden trace it requests on honest bills small.

Honest and inflated bills are length-matched, so this cannot be solved by counting blocks.

## coin_low_inflation_detection_ir1
The same audit when only half of each billed trace is fabricated. The paper names this regime as its method's main weakness. It shows whether detection holds up when the fabricated signal per block is weaker. It uses the same honest bills as the IR 3.0 experiment, so honest-bill acceptance and exposure are measured there.

## _merkle_quantity_verification (unranked record)
Checks that billed token counts can be verified against a hash commitment from a small audited sample: honest proofs are accepted, and tampered or over-counted proofs are rejected. Any correct implementation scores 100%, so it is reported for completeness but not ranked.
