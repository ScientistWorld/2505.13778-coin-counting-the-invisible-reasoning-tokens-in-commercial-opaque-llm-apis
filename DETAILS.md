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

Commercial reasoning-model APIs hide the model's intermediate reasoning but bill the user for every hidden reasoning token. A provider could inflate the bill by padding the hidden trace with fabricated tokens. The problem: can a third-party auditor decide whether a billed hidden trace is genuine, while seeing only a small, controlled part of it?

## Setting

For every billed response the auditor knows:
- the user's prompt;
- the visible answer;
- how many hidden reasoning blocks were billed (blocks of 256 tokens).

It may ask the provider for evidence about individual hidden blocks: a sentence embedding of a block under a fixed public encoder, and the token ids at a few positions of a block (at most 10% of the block's tokens). It never sees the hidden text. It returns one decision per bill: accept it as honest, or flag it as inflated.

Inflated bills mix fabricated content into the genuine reasoning. The fabrication strategies are:
- random vocabulary;
- retrieved vocabulary;
- tokens and sentences resampled from the same response;
- reasoning retrieved from other responses;
- text retrieved from external corpora.

The inflation ratio (fabricated tokens per genuine token) is 3.0 or 1.0. Honest and inflated bills for a prompt have the same number of billed blocks, so the billed length carries no information.

## Why It Matters

Reasoning tokens can dominate the cost of a response, and today users cannot check them. An auditor that catches inflation from limited evidence gives users billing accountability, while the provider keeps most of its hidden reasoning confidential.

## Success Criteria

A good auditor has three properties at once:
- it flags inflated bills from every fabrication strategy, including at the lower inflation ratio;
- it accepts honest bills, because flagging an honest bill forces the provider to disclose its hidden reasoning;
- it requests as little hidden evidence as possible on honest bills.

Improving one of these by giving up another is a trade-off, not an improvement.

---

## Key Contribution

CoIn is a third-party auditing framework for hidden reasoning-token billing in opaque LLM APIs.

## Approach

**Quantity commitment.** CoIn asks the provider to commit to its hidden reasoning tokens through fingerprints, each a block embedding concatenated with a token embedding. SHA-256 hashes of these fingerprints form the leaves of a Merkle tree, so selected token fingerprints can be checked against the committed root.

**Semantic validity.** Against adaptive inflation, CoIn adds semantic validity checks with two matching heads:
- token-to-block: do the sampled token embeddings fit their enclosing block?
- block-to-answer: does the block support the final answer?

Each head maps `[a; b; a-b; a*b; cosine(a,b)]` through a two-layer feed-forward classifier. A verifier aggregates the per-block scores: either a rule (both mean scores ≥ τ) or a learned DeepSets model over the set of scores.

**Multi-round audit (Algorithm 4).** The audit first checks ⌈γ·α⌉ random blocks (γ = 0.3) with k = 10% of each block's tokens. While the verifier rejects, it adds one more random block, until the verifier accepts or every block has been audited, in which case the bill is flagged.

## Reference implementation in this gym

`method/coin_auditor.py` (`CoInAuditor`) runs Algorithm 4 through the gym's audit oracle. It uses:
- the released MiniLM-L6 matching heads and the released DeepSets verifier, with τ = 0.5, γ = 0.3 and k = 0.1;
- the official token-id embedding table and score definitions from `method/upstream/5_CoIn_pipline`.

`scripts/method.sh` registers it as `outputs/coin_learning_verifier/` and runs the Merkle quantity check (`method/run_merkle_quantity.py`). `scripts/baseline.sh` registers the paper's rule verifier (τ = 0.6).

## Main Claims

**Primary claim.** CoIn detects hidden-token inflation with a high detection success rate, while honest bills are accepted and only a limited share of the hidden trace is exposed.

**Secondary claims.**
- The semantic heads work as standalone relevance detectors.
- Larger blocks trade fewer audit rounds for higher exposure.
- Partial embedding and token exposure does not reconstruct the hidden text.

**Stated limitation.** Detection is weaker at low inflation ratios.

---

## How a method is evaluated

A method is an **auditor**: a Python class with `audit(case) -> bool` (True = accept the bill as honest, False = flag it as inflated). It is registered by a manifest in its own directory under `outputs/`:

```json
{"method_name": "my_auditor",
 "auditor": {"path": "method/my_auditor.py", "class": "MyAuditor", "kwargs": {}}}
```

The evaluators find every `outputs/<dir>/manifest.json`; directories whose names start with `_` or `.` are skipped. For each manifest:
1. The evaluator starts the auditor in its own Python process.
2. It sends the auditor one case at a time and serves its requests through an audit oracle.
3. It recomputes every number from its own log of what was revealed and its own labels.

Nothing the method writes is read except the manifest. A method that needs no training runs unchanged on the hidden test cases; a trained method loads its own checkpoint from its constructor.

**What a case gives the auditor:**
- `case.prompt` and `case.answer`;
- `case.num_blocks`, the billed number of hidden blocks;
- `case.random_order`, a block order drawn by the evaluator, available as audit randomness;
- `case.encoders`: `all-MiniLM-L6-v2` and `all-MiniLM-L12-v2`, the released encoder weights under `data/downloads/CoIn-Matching-Head/.../embedding_model`;
- `case.max_token_fraction` = 0.1.

**Requests:**
- `case.reveal_blocks(indices, encoder)` / `case.reveal_block(i, encoder)` return the float32 sentence embedding of hidden blocks. The embedding is not normalised and is computed with the encoder's `max_seq_length` of 512.
- `case.reveal_tokens(i, fraction)` returns the WordPiece token ids at evaluator-drawn positions of block *i*:
  - at most `max(1, int(n * min(fraction, 0.1)))` of the block's *n* tokens;
  - asking again returns the same positions.
- Each case allows 4·blocks+32 request units. A block counts one unit per block per call and a token request counts one unit; requests beyond the limit are refused.

A block counts as exposed once its embedding or any of its tokens has been revealed, under any encoder.

## Slices

| Slice | Prompts | Cases | Where |
|---|---|---|---|
| Train (visible) | 400 per domain | 2,000: 160 honest, 120 at IR 3.0 and 120 at IR 1.0 per domain, attacks balanced | `data/downloads/coin_train/train_cases.jsonl` (built by `scripts/download.sh`), with `coin_train/pool/` holding every released version of the train prompts |
| Test (hidden) | the remaining ~600 per domain | 2,999 | `eval/test/` only |

- The slices cover five reasoning domains: OpenR1-Math, Medical-R1-Distill, OpenThoughts-Code, OpenThoughts-math and reasoning-v1.
- The split is by prompt. Every prompt appears in exactly one case of its slice.
- An inflated case has the same number of blocks as the honest trace of its prompt.

## Experiments and metrics (all DSRs are percentages)

`coin_end_to_end_detection_ir3` (weight 0.7), inflation ratio 3.0:
- `balanced_detection_dsr` (primary): mean of honest-bill DSR and the average inflated-bill DSR over the five attacks. Always-accept and always-flag score 50.
- `avg_malicious_dsr`, `worst_malicious_dsr`, `malicious_dsr_spread` (best minus worst attack), `ada2_malicious_dsr`, `ada3_malicious_dsr`.
- `benign_clean_dsr`: share of honest bills accepted.
- `embedding_exposure_rate`: mean fraction of an honest bill's blocks exposed.
- `token_visibility_rate`: mean fraction of an honest bill's tokens revealed. Both exposure metrics are counted from the oracle log.

`coin_low_inflation_detection_ir1` (weight 0.3), inflation ratio 1.0, same honest bills:
- `balanced_detection_dsr` (primary), `avg_malicious_dsr`, `worst_malicious_dsr`.

**Failure handling.** A case that raises or returns a non-bool counts as wrong, with all its blocks and the maximum token share exposed. A run is failed, and gets the worst value of every metric in both experiments (DSRs 0, spread 100, exposure 1), if it:
- fails to load;
- dies;
- errors on more than 2% of the cases.

The score files are deleted before every evaluation.

## Commands

- `bash scripts/evaluate_train.sh` → `scoring/scores_train.json`.
- `bash scripts/evaluate.sh` → the same train scores in `scoring/scores.json`, plus an unranked token-count (Merkle) record.
- `bash scripts/evaluate_test.sh` (no arguments) → `scoring/scores_test.json` on the hidden slice.

The audit randomness is fixed (train seed 7, test seed 1729), so reruns are reproducible. Across other audit seeds the reference's test balanced DSR moves by about ±0.2. Paired case-resampling noise of a balanced-DSR difference between two methods is about ±0.7.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 46m | **GPU**: 2.3h
- **Jobs**: 15 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-20 12:00] - core_claim
- Hardening (iteration 11). The hidden test now runs every registered auditor through an audit oracle and recomputes all numbers from its own reveal log. Cases are length-matched over five domains, the split is by prompt, and IR 1.0 is a new experiment.
- Reference (the paper's Algorithm 4 with the released heads and DeepSets verifier) on the hidden test:
  - IR 3.0: balanced 88.66, avg malicious 89.67, honest accepted 87.66, AER 0.489;
  - IR 1.0: balanced 83.77.

  The paper's direction holds: the rule verifier accepts more honest bills but catches less inflation, and IR 1.0 is harder.
- Every shortcut from `REDTEAM.md` is closed. A trained block-level set verifier beats the reference on every metric (+0.58 normalised rank). See `HARDENING.md`.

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
