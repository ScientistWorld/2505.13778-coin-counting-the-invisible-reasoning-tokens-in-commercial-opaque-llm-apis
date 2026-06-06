## Metrics

Detection Success Rate (DSR) is classification accuracy, reported separately for malicious inflated samples and benign samples. Inflation Rate (IR) is fabricated hidden tokens divided by original hidden tokens. Average Exposure Rate (AER) is the fraction of hidden blocks exposed during auditing; lower is better. Token visibility rate is the exposed token fraction; lower is better for the confidentiality constraint.

## Baselines and Targets

The main target is high malicious DSR at IR=3.0 while auditing substantially less than the full hidden trace. The paper reports 94.7% average malicious DSR for the learning-based verifier at IR=3.0, including 84.3% on the harder same-sample reuse attack and 93.1% on cross-sample reasoning injection. Reported exposure for block size 256 is AER 0.38 with 10% token sampling inside exposed blocks.

## Evaluation Protocol

Evaluate on held-out reasoning examples with hidden reasoning split into fixed-size token blocks. For each test item, run the auditor on benign samples or on samples modified with a specified inflation strategy and IR. Use fixed seed 42, token sampling ratio 0.1, and report DSR as percentages. The standard script reads method-generated CSV artifacts and writes `scoring/scores.json`.
