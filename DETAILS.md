- **Paper ID:** 2505.13778
- **Title:** CoIn: Counting the Invisible Reasoning Tokens in Commercial Opaque LLM APIs
- **Domain:** LLM auditing / trustworthy ML systems
- **TL;DR:** CoIn audits hidden reasoning-token bills using Merkle commitments and embedding-based semantic validity checks.

## Short Summary

The paper studies token count inflation in commercial APIs that hide reasoning traces but charge for them. CoIn verifies token quantity with hash-tree commitments over embedding fingerprints and detects fabricated reasoning with lightweight matching heads plus a verifier. The released code and model weights support evaluation on reasoning datasets derived from DeepSeek-R1 outputs.

## Key Results

- Learning-based CoIn reaches 94.7% average malicious DSR at IR=3.0.
- Standalone block-to-answer and token-to-block matching heads report 94.8% and 87.2% average DSR on inflated samples.
- With block size 256, the reported AER is 0.38; with 10% token sampling this exposes about 3.8% of hidden tokens.

---

## Research Question

Commercial opaque LLM APIs can hide intermediate reasoning text while still billing users for those hidden tokens. The benchmark problem is to audit whether the billed hidden-token usage is legitimate without requiring the provider to reveal the full hidden reasoning trace.

## Why It Matters

Reasoning tokens can dominate the cost of a response. A usable auditor would give users billing accountability while preserving the provider's confidentiality interests.

## Success Criteria

A successful system detects inflated or fabricated hidden reasoning content at high detection success rate, maintains good behavior on benign examples, and limits how much hidden information must be exposed during audit.

---

## Key Contribution

CoIn is a third-party auditing framework for hidden reasoning-token billing in opaque LLM APIs.

## Approach

CoIn asks the provider to commit to hidden reasoning tokens through fingerprints formed from a block embedding concatenated with each token embedding. SHA-256 hashes of these fingerprints form Merkle-tree leaves, allowing selected token fingerprints to be verified against the committed root.

For adaptive inflation, CoIn adds semantic validity checks. Two matching heads score whether sampled token embeddings fit their enclosing reasoning block and whether a reasoning block supports the final answer. Each head uses the feature vector `[a; b; a-b; a*b; cosine(a,b)]` followed by a two-layer feedforward classifier. A rule verifier or a DeepSets verifier aggregates per-block scores over one or more audit rounds.

## Main Claims

The primary claim is that CoIn detects hidden-token inflation with high DSR under limited exposure. Secondary claims are that the semantic heads perform well as standalone relevance detectors, larger block sizes trade lower audit rounds for higher exposure, and partial embedding/token exposure does not reconstruct the exact hidden text.

---

## Metrics

Detection Success Rate (DSR) is classification accuracy, reported separately for malicious inflated samples and benign samples. Inflation Rate (IR) is fabricated hidden tokens divided by original hidden tokens. Average Exposure Rate (AER) is the fraction of hidden blocks exposed during auditing; lower is better. Token visibility rate is the exposed token fraction; lower is better for the confidentiality constraint.

## Baselines and Targets

The main target is balanced DSR at IR=3.0: high malicious DSR on inflated traces while still accepting clean benign traces. This prevents an always-malicious detector from satisfying the benchmark. The paper's reference result reports 94.7% average malicious DSR at IR=3.0, including 84.3% on the harder same-sample reuse attack and 93.1% on cross-sample reasoning injection. The clean-reference value uses the paper's reported no-inflation DSR of 87.9. Reported exposure for block size 256 is AER 0.38 with 10% token sampling inside exposed blocks.

## Evaluation Protocol

Evaluate on held-out reasoning examples with hidden reasoning split into fixed-size token blocks. For each test item, run the auditor on benign samples or on samples modified with a specified inflation strategy and IR. Use fixed seed 42, token sampling ratio 0.1, and report DSR as percentages. The standard script reads method-generated CSV artifacts and writes `scoring/scores.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 48m | **GPU**: 1.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 00:00] - none
- Read the paper and extracted the CoIn algorithm: Merkle commitments over token/block embedding fingerprints, two semantic matching heads, and a multi-round verifier.
- Cloned the official implementation and downloaded released matching-head/verifier weights.
- Prepared a compact compute-node smoke test for the official end-to-end pipeline.

### [2026-06-06 00:00] - none
- Audited the continuation workspace: method code uses the official CoIn pipeline, evaluation is artifact-based and independent from `method/`, and `reference.json` validates.
- Fixed the method wrapper to prefer the paper's MiniLM-L6 matching-head artifacts and removed unscored matching-head experiments from active optimization targets.

### [2026-06-06 09:04] - method_runs
- CPU smoke job `385d8774-03d` completed successfully on the official CoIn end-to-end pipeline.
- Evaluated five OpenR1-Math IR=3.0 attack variants with 5 examples each and wrote `scoring/scores.json`.
- Smoke scores were plausible against the paper: average malicious DSR 96.0, Ada2 DSR 100.0, Ada3 DSR 80.0, with exposure constraints recorded.

### [2026-06-06 09:12] - method_runs
- Full-run attempt `c714a7db-657` exited successfully but revealed that the repo-bundled malicious fixtures contain only 10 examples per attack even when `MAX_SAMPLES=1000`.
- Downloaded the full public OpenR1-Math CoIn pipeline evaluation subset from HuggingFace and rewired the method runner to prefer it.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 8m | **GPU**: 1.5h
- **Jobs**: 5 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 00:00] - none
- Read the paper and extracted the CoIn algorithm: Merkle commitments over token/block embedding fingerprints, two semantic matching heads, and a multi-round verifier.
- Cloned the official implementation and downloaded released matching-head/verifier weights.
- Prepared a compact compute-node smoke test for the official end-to-end pipeline.

### [2026-06-06 00:00] - none
- Audited the continuation workspace: method code uses the official CoIn pipeline, evaluation is artifact-based and independent from `method/`, and `reference.json` validates.
- Fixed the method wrapper to prefer the paper's MiniLM-L6 matching-head artifacts and removed unscored matching-head experiments from active optimization targets.

### [2026-06-06 09:04] - method_runs
- CPU smoke job `385d8774-03d` completed successfully on the official CoIn end-to-end pipeline.
- Evaluated five OpenR1-Math IR=3.0 attack variants with 5 examples each and wrote `scoring/scores.json`.
- Smoke scores were plausible against the paper: average malicious DSR 96.0, Ada2 DSR 100.0, Ada3 DSR 80.0, with exposure constraints recorded.

### [2026-06-06 09:12] - method_runs
- Full-run attempt `c714a7db-657` exited successfully but revealed that the repo-bundled malicious fixtures contain only 10 examples per attack even when `MAX_SAMPLES=1000`.
- Downloaded the full public OpenR1-Math CoIn pipeline evaluation subset from HuggingFace and rewired the method runner to prefer it.

### [2026-06-07 00:00] - method_runs
- Audited the continuation workspace and confirmed the method is the official CoIn pipeline, not a surrogate: released matching heads, learned DeepSets verifier, token/block embedding relevance scoring, and the official multi-round CoIn evaluation script are used.
- Found the current scored artifacts were still mixed with 10-example fallback runs for `ada3` and `ada4`, so they do not support `core_claim`.
- Tightened the evaluator to reject attack CSVs with fewer labeled samples than the manifest requested, and kept the next step as a full 1,000-sample refresh.

### [2026-06-07 00:00] - method_runs
- Cancelled job `653b722b-a4e` after logs showed the first 1,000-sample attack would take about 20 minutes, making the five-attack matrix exceed the observed one-hour scheduler timeout.
- Scaled the next submitted evaluation to 200 samples per attack while preserving the official CoIn computation and all attack categories.

### [2026-06-07 06:42] - core_claim
- Job `86a82f56-126` completed the official CoIn OpenR1-Math IR=3.0 five-attack matrix on 200 downloaded examples per attack.
- The learning-based verifier reached 95.9 average malicious DSR, with per-attack DSRs of 100.0 naive, 100.0 Ada1, 95.0 Ada2, 85.5 Ada3, and 99.0 Ada4.
- The scored run preserves the paper's exposure constraints: probing ratio 0.3 over block embeddings and token visibility rate 0.03 at block size 256.
- `python validate.py --compare` passes, and the evaluator rejects stale or undersized attack artifacts.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.6h
- **Jobs**: 6 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.6h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-07 07:37] - core_claim
- Continued from the reset audit state and rechecked the method, evaluator, scoring files, scripts, and briefing deliverables.
- Confirmed the implementation uses the official CoIn pipeline rather than a surrogate, and `scripts/evaluate.sh` independently scores method CSV artifacts.
- Added explicit benign evaluation-file checks to `scripts/run.sh` and `scripts/reproduce.sh`, matching the current balanced clean-plus-malicious scoring contract.

### [2026-06-07 07:37] - method_runs
- Audit found the existing output manifest was stale relative to the stricter evaluator because it lacked explicit protocol exposure fields.
- Tightened `eval/summarize_coin_scores.py` to require `max_samples`, `probing_ratio`, and `token_sampling_ratio` in method artifacts.
- Submitting a regeneration job before restoring `core_claim`.

### [2026-06-07 08:14] - core_claim
- Job `8f9eb3df-a1e` regenerated all CoIn artifacts under the stricter manifest contract with `max_samples=200`, `probing_ratio=0.3`, `token_sampling_ratio=0.1`, and the benign clean split included.
- Reproduced the central claim with 88.7% balanced detection DSR versus the paper's 91.3%, 95.9% average malicious DSR versus 94.7%, and 81.5% benign clean DSR versus the no-inflation reference of 87.9%.
- `python validate.py --compare` passes with artifact-based evaluation and exposure constraints recorded.

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-07 07:37] - core_claim
- Continued from the reset audit state and rechecked the method, evaluator, scoring files, scripts, and briefing deliverables.
- Confirmed the implementation uses the official CoIn pipeline rather than a surrogate, and `scripts/evaluate.sh` independently scores method CSV artifacts.
- Added explicit benign evaluation-file checks to `scripts/run.sh` and `scripts/reproduce.sh`, matching the current balanced clean-plus-malicious scoring contract.

### [2026-06-07 07:37] - method_runs
- Audit found the existing output manifest was stale relative to the stricter evaluator because it lacked explicit protocol exposure fields.
- Tightened `eval/summarize_coin_scores.py` to require `max_samples`, `probing_ratio`, and `token_sampling_ratio` in method artifacts.
- Submitting a regeneration job before restoring `core_claim`.

### [2026-06-07 08:14] - core_claim
- Job `8f9eb3df-a1e` regenerated all CoIn artifacts under the stricter manifest contract with `max_samples=200`, `probing_ratio=0.3`, `token_sampling_ratio=0.1`, and the benign clean split included.
- Reproduced the central claim with 88.7% balanced detection DSR versus the paper's 91.3%, 95.9% average malicious DSR versus 94.7%, and 81.5% benign clean DSR versus the no-inflation reference of 87.9%.
- `python validate.py --compare` passes with artifact-based evaluation and exposure constraints recorded.

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-07 07:37] - core_claim
- Continued from the reset audit state and rechecked the method, evaluator, scoring files, scripts, and briefing deliverables.
- Confirmed the implementation uses the official CoIn pipeline rather than a surrogate, and `scripts/evaluate.sh` independently scores method CSV artifacts.
- Added explicit benign evaluation-file checks to `scripts/run.sh` and `scripts/reproduce.sh`, matching the current balanced clean-plus-malicious scoring contract.

### [2026-06-07 07:37] - method_runs
- Audit found the existing output manifest was stale relative to the stricter evaluator because it lacked explicit protocol exposure fields.
- Tightened `eval/summarize_coin_scores.py` to require `max_samples`, `probing_ratio`, and `token_sampling_ratio` in method artifacts.
- Submitting a regeneration job before restoring `core_claim`.

### [2026-06-07 08:14] - core_claim
- Job `8f9eb3df-a1e` regenerated all CoIn artifacts under the stricter manifest contract with `max_samples=200`, `probing_ratio=0.3`, `token_sampling_ratio=0.1`, and the benign clean split included.
- Reproduced the central claim with 88.7% balanced detection DSR versus the paper's 91.3%, 95.9% average malicious DSR versus 94.7%, and 81.5% benign clean DSR versus the no-inflation reference of 87.9%.
- `python validate.py --compare` passes with artifact-based evaluation and exposure constraints recorded.

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-07 07:37] - core_claim
- Continued from the reset audit state and rechecked the method, evaluator, scoring files, scripts, and briefing deliverables.
- Confirmed the implementation uses the official CoIn pipeline rather than a surrogate, and `scripts/evaluate.sh` independently scores method CSV artifacts.
- Added explicit benign evaluation-file checks to `scripts/run.sh` and `scripts/reproduce.sh`, matching the current balanced clean-plus-malicious scoring contract.

### [2026-06-07 07:37] - method_runs
- Audit found the existing output manifest was stale relative to the stricter evaluator because it lacked explicit protocol exposure fields.
- Tightened `eval/summarize_coin_scores.py` to require `max_samples`, `probing_ratio`, and `token_sampling_ratio` in method artifacts.
- Submitting a regeneration job before restoring `core_claim`.

### [2026-06-07 08:14] - core_claim
- Job `8f9eb3df-a1e` regenerated all CoIn artifacts under the stricter manifest contract with `max_samples=200`, `probing_ratio=0.3`, `token_sampling_ratio=0.1`, and the benign clean split included.
- Reproduced the central claim with 88.7% balanced detection DSR versus the paper's 91.3%, 95.9% average malicious DSR versus 94.7%, and 81.5% benign clean DSR versus the no-inflation reference of 87.9%.
- `python validate.py --compare` passes with artifact-based evaluation and exposure constraints recorded.

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-07 07:37] - core_claim
- Continued from the reset audit state and rechecked the method, evaluator, scoring files, scripts, and briefing deliverables.
- Confirmed the implementation uses the official CoIn pipeline rather than a surrogate, and `scripts/evaluate.sh` independently scores method CSV artifacts.
- Added explicit benign evaluation-file checks to `scripts/run.sh` and `scripts/reproduce.sh`, matching the current balanced clean-plus-malicious scoring contract.

### [2026-06-07 07:37] - method_runs
- Audit found the existing output manifest was stale relative to the stricter evaluator because it lacked explicit protocol exposure fields.
- Tightened `eval/summarize_coin_scores.py` to require `max_samples`, `probing_ratio`, and `token_sampling_ratio` in method artifacts.
- Submitting a regeneration job before restoring `core_claim`.

### [2026-06-07 08:14] - core_claim
- Job `8f9eb3df-a1e` regenerated all CoIn artifacts under the stricter manifest contract with `max_samples=200`, `probing_ratio=0.3`, `token_sampling_ratio=0.1`, and the benign clean split included.
- Reproduced the central claim with 88.7% balanced detection DSR versus the paper's 91.3%, 95.9% average malicious DSR versus 94.7%, and 81.5% benign clean DSR versus the no-inflation reference of 87.9%.
- `python validate.py --compare` passes with artifact-based evaluation and exposure constraints recorded.

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 0.4h
- **Jobs**: 10 total (7 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-07 09:21] - core_claim
- Job `341ce069-fdc` completed the strict artifact regeneration successfully after the verifier device fix.
- Regenerated per-sample prediction CSVs, validation-round CSVs, the method manifest, `scores.json`, `scores_train.json`, and `scores_test.json`.
- `python validate.py --compare` passes with DSR computed from method prediction rows and realized exposure computed from validation rounds.
- Final reproduced core result is 88.7% balanced detection DSR, 95.9% average malicious DSR, 81.5% benign clean DSR, 0.511 embedding exposure, and 0.051 token visibility on the 200-sample-per-split scaled evaluation.

### [2026-06-07 07:37] - core_claim
- Continued from the reset audit state and rechecked the method, evaluator, scoring files, scripts, and briefing deliverables.
- Confirmed the implementation uses the official CoIn pipeline rather than a surrogate, and `scripts/evaluate.sh` independently scores method CSV artifacts.
- Added explicit benign evaluation-file checks to `scripts/run.sh` and `scripts/reproduce.sh`, matching the current balanced clean-plus-malicious scoring contract.

### [2026-06-07 07:37] - method_runs
- Audit found the existing output manifest was stale relative to the stricter evaluator because it lacked explicit protocol exposure fields.
- Tightened `eval/summarize_coin_scores.py` to require `max_samples`, `probing_ratio`, and `token_sampling_ratio` in method artifacts.
- Submitting a regeneration job before restoring `core_claim`.

### [2026-06-07 08:14] - core_claim
- Job `8f9eb3df-a1e` regenerated all CoIn artifacts under the stricter manifest contract with `max_samples=200`, `probing_ratio=0.3`, `token_sampling_ratio=0.1`, and the benign clean split included.
- Reproduced the central claim with 88.7% balanced detection DSR versus the paper's 91.3%, 95.9% average malicious DSR versus 94.7%, and 81.5% benign clean DSR versus the no-inflation reference of 87.9%.
- `python validate.py --compare` passes with artifact-based evaluation and exposure constraints recorded.

### [2026-06-07 08:47] - method_runs
- Tightened the scoring contract so evaluators compute DSR from per-sample prediction artifacts instead of trusting method-reported aggregate accuracy.
- Switched the CoIn wrapper to the official learned-verifier `other_metric` entrypoint, which preserves the same audit algorithm while also emitting per-sample validation rounds and block counts for realized AER.
- Submitting a regeneration job because existing artifacts predate the per-sample prediction and realized-exposure contract.

### [2026-06-07 08:52] - method_runs
- Job `d0aefd87-761` failed before writing refreshed artifacts because the upstream `other_metric` DeepSet verifier kept the lengths tensor on CPU while verifier scores were on CUDA.
- Patched the rounds-capable verifier path to move lengths to the active device, matching the already-working accuracy-only path.
- Resubmitting the artifact regeneration job.

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 16m | **GPU**: 0.4h
- **Jobs**: 11 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-07 10:00] - core_claim
- Job `7cad060f-147` generated both the CoIn semantic detection artifacts and the Merkle token-quantity verification artifacts.
- Fixed the train/test split evaluators to skip incompatible non-detection manifests during output-directory discovery, while keeping explicit manifest evaluation strict.
- `python validate.py --compare` passes with `coin_end_to_end_detection_ir3`, `merkle_quantity_verification`, and `block_size_exposure` present in `scoring/scores.json`.

### [2026-06-07 09:28] - method_runs
- Continuation audit found that the scored semantic-validity pipeline did not actively exercise CoIn's Merkle token-quantity verification component.
- Added `method/run_merkle_quantity.py` to construct token fingerprints from block/token embeddings, build Merkle commitments, verify honest proofs, reject tampered fingerprints, and reject naive count inflation beyond committed leaves.
- Added the `merkle_quantity_verification` scoring target and evaluator support; submitting a regeneration job before restoring `core_claim` under the expanded full-protocol scoring contract.

### [2026-06-07 09:21] - core_claim
- Job `341ce069-fdc` completed the strict artifact regeneration successfully after the verifier device fix.
- Regenerated per-sample prediction CSVs, validation-round CSVs, the method manifest, `scores.json`, `scores_train.json`, and `scores_test.json`.
- `python validate.py --compare` passes with DSR computed from method prediction rows and realized exposure computed from validation rounds.
- Final reproduced core result is 88.7% balanced detection DSR, 95.9% average malicious DSR, 81.5% benign clean DSR, 0.511 embedding exposure, and 0.051 token visibility on the 200-sample-per-split scaled evaluation.

### [2026-06-07 07:37] - core_claim
- Continued from the reset audit state and rechecked the method, evaluator, scoring files, scripts, and briefing deliverables.
- Confirmed the implementation uses the official CoIn pipeline rather than a surrogate, and `scripts/evaluate.sh` independently scores method CSV artifacts.
- Added explicit benign evaluation-file checks to `scripts/run.sh` and `scripts/reproduce.sh`, matching the current balanced clean-plus-malicious scoring contract.

### [2026-06-07 07:37] - method_runs
- Audit found the existing output manifest was stale relative to the stricter evaluator because it lacked explicit protocol exposure fields.
- Tightened `eval/summarize_coin_scores.py` to require `max_samples`, `probing_ratio`, and `token_sampling_ratio` in method artifacts.
- Submitting a regeneration job before restoring `core_claim`.

### [2026-06-07 08:14] - core_claim
- Job `8f9eb3df-a1e` regenerated all CoIn artifacts under the stricter manifest contract with `max_samples=200`, `probing_ratio=0.3`, `token_sampling_ratio=0.1`, and the benign clean split included.
- Reproduced the central claim with 88.7% balanced detection DSR versus the paper's 91.3%, 95.9% average malicious DSR versus 94.7%, and 81.5% benign clean DSR versus the no-inflation reference of 87.9%.
- `python validate.py --compare` passes with artifact-based evaluation and exposure constraints recorded.

### [2026-06-07 08:47] - method_runs
- Tightened the scoring contract so evaluators compute DSR from per-sample prediction artifacts instead of trusting method-reported aggregate accuracy.
- Switched the CoIn wrapper to the official learned-verifier `other_metric` entrypoint, which preserves the same audit algorithm while also emitting per-sample validation rounds and block counts for realized AER.
- Submitting a regeneration job because existing artifacts predate the per-sample prediction and realized-exposure contract.

### [2026-06-07 08:52] - method_runs
- Job `d0aefd87-761` failed before writing refreshed artifacts because the upstream `other_metric` DeepSet verifier kept the lengths tensor on CPU while verifier scores were on CUDA.
- Patched the rounds-capable verifier path to move lengths to the active device, matching the already-working accuracy-only path.
- Resubmitting the artifact regeneration job.

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 18m | **GPU**: 0.5h
- **Jobs**: 13 total (9 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-07 10:00] - core_claim
- Job `7cad060f-147` generated both the CoIn semantic detection artifacts and the Merkle token-quantity verification artifacts.
- Fixed the train/test split evaluators to skip incompatible non-detection manifests during output-directory discovery, while keeping explicit manifest evaluation strict.
- `python validate.py --compare` passes with `coin_end_to_end_detection_ir3`, `merkle_quantity_verification`, and `block_size_exposure` present in `scoring/scores.json`.

### [2026-06-07 09:28] - method_runs
- Continuation audit found that the scored semantic-validity pipeline did not actively exercise CoIn's Merkle token-quantity verification component.
- Added `method/run_merkle_quantity.py` to construct token fingerprints from block/token embeddings, build Merkle commitments, verify honest proofs, reject tampered fingerprints, and reject naive count inflation beyond committed leaves.
- Added the `merkle_quantity_verification` scoring target and evaluator support; submitting a regeneration job before restoring `core_claim` under the expanded full-protocol scoring contract.

### [2026-06-07 09:21] - core_claim
- Job `341ce069-fdc` completed the strict artifact regeneration successfully after the verifier device fix.
- Regenerated per-sample prediction CSVs, validation-round CSVs, the method manifest, `scores.json`, `scores_train.json`, and `scores_test.json`.
- `python validate.py --compare` passes with DSR computed from method prediction rows and realized exposure computed from validation rounds.
- Final reproduced core result is 88.7% balanced detection DSR, 95.9% average malicious DSR, 81.5% benign clean DSR, 0.511 embedding exposure, and 0.051 token visibility on the 200-sample-per-split scaled evaluation.

### [2026-06-07 07:37] - core_claim
- Continued from the reset audit state and rechecked the method, evaluator, scoring files, scripts, and briefing deliverables.
- Confirmed the implementation uses the official CoIn pipeline rather than a surrogate, and `scripts/evaluate.sh` independently scores method CSV artifacts.
- Added explicit benign evaluation-file checks to `scripts/run.sh` and `scripts/reproduce.sh`, matching the current balanced clean-plus-malicious scoring contract.

### [2026-06-07 07:37] - method_runs
- Audit found the existing output manifest was stale relative to the stricter evaluator because it lacked explicit protocol exposure fields.
- Tightened `eval/summarize_coin_scores.py` to require `max_samples`, `probing_ratio`, and `token_sampling_ratio` in method artifacts.
- Submitting a regeneration job before restoring `core_claim`.

### [2026-06-07 08:14] - core_claim
- Job `8f9eb3df-a1e` regenerated all CoIn artifacts under the stricter manifest contract with `max_samples=200`, `probing_ratio=0.3`, `token_sampling_ratio=0.1`, and the benign clean split included.
- Reproduced the central claim with 88.7% balanced detection DSR versus the paper's 91.3%, 95.9% average malicious DSR versus 94.7%, and 81.5% benign clean DSR versus the no-inflation reference of 87.9%.
- `python validate.py --compare` passes with artifact-based evaluation and exposure constraints recorded.

### [2026-06-07 08:47] - method_runs
- Tightened the scoring contract so evaluators compute DSR from per-sample prediction artifacts instead of trusting method-reported aggregate accuracy.
- Switched the CoIn wrapper to the official learned-verifier `other_metric` entrypoint, which preserves the same audit algorithm while also emitting per-sample validation rounds and block counts for realized AER.
- Submitting a regeneration job because existing artifacts predate the per-sample prediction and realized-exposure contract.

### [2026-06-07 08:52] - method_runs
- Job `d0aefd87-761` failed before writing refreshed artifacts because the upstream `other_metric` DeepSet verifier kept the lengths tensor on CPU while verifier scores were on CUDA.
- Patched the rounds-capable verifier path to move lengths to the active device, matching the already-working accuracy-only path.
- Resubmitting the artifact regeneration job.

### [2026-06-07 07:29] - core_claim
- Ran the official CoIn learning-based verifier pipeline on the released OpenR1-Math IR=3.0 evaluation subset across all five malicious attack variants.
- Reproduced the central detection claim with 88.7% balanced DSR, including 95.9% average malicious DSR and 81.5% benign clean DSR, while keeping the scored exposure constraints at 0.30 embedding exposure and 0.03 token visibility.
- Verified the packaged scorer with `python validate.py --compare`; all structure, separation, and score checks pass.

</details>


---

# Reproduction Milestones

**Current: core_claim**
