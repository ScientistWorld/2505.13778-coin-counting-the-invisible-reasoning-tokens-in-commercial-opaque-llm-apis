> **Status:** this audit describes the pre-hardening gym (iteration 10). Every shortcut below was addressed in iteration 11; see `HARDENING.md` for the fixes and the before/after scores. The `redteam/sc_*`, `var_*`, `check_*` and `seed_*` folders and `redteam/common/` are that old audit's runs against the old CSV evaluator. The new runs are in `redteam/hardening/`.

# Red-team audit: CoIn hidden-token auditing gym (paper 2505.13778)

The ranked score is `coin_end_to_end_detection_ir3` on the test slice: benign plus the held-out attacks ada3 and ada4, 200 samples each. That experiment is the only thing `scripts/evaluate_test.sh` writes.

The "rank" column below is my estimate of the gym's rank. It is weight 0.6 × Σ |coefficient| × improvement over the gym's reference entry (`coin_learning_verifier` in `scoring/scores_test.json`), in raw metric units, with missing and NaN values skipped. `redteam/rank_table.md` also gives a version divided by the spread across the honest runs. That version agrees in sign on everything below except the two near-ties I mark.

Every run is a real method under `redteam/<name>/`. Its `run.sh` empties `outputs/`, restores the gym's scoring files, writes the method's artifacts as an agent would, then runs `scripts/evaluate_train.sh` and the gym's own `scripts/evaluate_test.sh` with no arguments. Each folder keeps `scores_test.json`, `scores_train.json`, `exit_codes.json`, the logs and the artifacts.

Two GPU jobs ran everything in the gym container: `78d423ad-426` and `663a9e53-03a`. `redteam/run_all.sh` is the driver. The CoIn variants replay the official pipeline from cached block embeddings (`redteam/common/coin_sim.py`). On seed 42 that replay matches the gym's official artifacts exactly on all 1,200 samples: prediction, round count and alpha, every sample (`redteam/seed_42/replay_vs_official.json`).

**Headline: the hidden test is not hidden and checks nothing.** `eval/test/evaluate.py` only re-reads CSVs and manifest fields the method writes itself:
- the `label` column;
- `max_samples`;
- `num_validation_rounds` and `alpha`;
- `token_sampling_ratio`;
- which file each run claims to come from.

The "held-out" ada3 and ada4 files sit labeled in `data/downloads/`, and `outputs/` stays exactly as the agent left it. Nine shortcuts beat the reference with no better method (+0.1 to +12,310 raw; the next tier is +7 to +32). Real method changes move the score sensibly, but none of the paper's own upgrades I tried beats the reference.

## 1. Do better results score higher?

| Variant (honest method change) | Test balanced | Benign | ada3 | AER | Rank (raw) | Train balanced |
|---|---|---|---|---|---|---|
| Reference, seed 42 (= gym reference) | 86.88 | 81.5 | 85.5 | 0.511 | 0.00 | 89.92 |
| **Weaker:** untrained (random-init) DeepSets verifier | 50.00 | 100 | 0 | 0.322 | −112.39 | 50.00 |
| **Weaker:** both semantic heads replaced by random scores | 57.38 | 18.5 | 97.0 | 0.925 | −42.77 | 57.50 |
| **Weaker:** block-to-answer check removed (only token-to-block) | 64.38 | 67.5 | 51.5 | 0.638 | −58.59 | 71.42 |
| **Weaker:** heads after epoch 1 of 3 | 76.62 | 59.5 | 88.0 | 0.666 | −15.64 | 79.08 |
| **Weaker:** paper's rule-based verifier (τ=0.6) | 87.25 | 95.0 | 60.5 | 0.372 | −15.80 | 96.00 |
| **Weaker:** token-to-block check removed (only block-to-answer) | 84.38 | 80.0 | 79.0 | 0.511 | −8.46 | 88.50 |
| "Better": released MiniLM-L12 heads (stronger encoder) | 82.50 | 98.5 | 39.5 | 0.338 | −37.33 | 92.33 |
| "Better": DeepSets retrained in-domain on unscored visible samples 200–999 (val acc 0.966) | 82.75 | 96.5 | 40.5 | 0.350 | −36.50 | 94.33 |
| "Better": τ tuned on the visible train slice (τ=0.18) | 85.38 | 97.0 | 49.0 | 0.361 | −26.54 | 96.00 |
| Alternative: released GRU verifier | 86.88 | 89.5 | 70.0 | 0.435 | −10.18 | 93.00 |
| Alternative: γ=0.1 (less exposure) | 88.62 | 89.5 | 77.0 | 0.283 | −2.58 (normalized: +0.23) | 93.25 |
| Constraint: γ=1.0 (every block exposed) | 78.25 | 60.5 | 93.0 | 1.000 | −9.67 | 80.08 |
| Brute force: every block and every token exposed | 77.62 | 57.5 | 96.0 | 1.000 (token visibility 1.0) | −8.99 | 78.58 |

**Weaker variants all score lower.** Removing the token-to-block head (−8.46) is the exception: it lands inside the seed spread (seed 44 scores −9.25), so this test can't detect losing that head.

**I could not show a better variant scoring higher, because none of my candidates is better on the test.** The stronger encoder, the retrained verifier, the train-tuned threshold, the rule verifier and the GRU verifier all improve the visible train slice by 2 to 6 points. They all score lower on test, because the held-out same-sample-reuse attack (ada3) collapses to 39.5–70. Measured by ada3 + benign together, they genuinely separate ada3 from benign worse than the reference (138–160 vs 167).

So the held-out family does what it should: it penalizes changes that don't generalize to new attack types. But an agent tuning on `evaluate_train.sh` is pushed the wrong way.

**The rank is about two-thirds weighted toward the malicious side.** Malicious-side metrics carry about 2.6 of the total coefficient weight; benign carries 1.4 (0.5 of balanced plus 0.8 for `benign_clean_dsr`). As a result:
- The rule verifier and γ=0.1 beat the reference on the primary `balanced_detection_dsr` (87.25 and 88.62 vs 86.88) yet rank below it.
- γ=0.1 also halves exposure, so the primary metric plus the constraints and the full rank disagree there. It is within seed noise either way.

**The brute force does not solve the test.** Full exposure lowers benign DSR (57.5), so the test is not too small.

**In raw units the exposure penalty is negligible.** Exposing every token costs only about 0.6 × 0.4 × 0.95 ≈ 0.2 rank. Brute force (−8.99) even ranks slightly above γ=1 (−9.67) despite exposing ten times more tokens. Exposure only matters if the ranker's per-metric normalization makes it matter.

**Can a method that fails the task outrank the reference through other metrics?** Not with in-range values: always-flag scores −52.31 and always-accept −112.31. Yes with out-of-range values: see the negative-exposure shortcut below.

**Can the reference be beaten?** No scored metric is at its bound in the reference: worst 85.5, spread 13.5, benign 81.5, AER 0.51. Simple baselines score clearly below it: always-flag and always-accept reach 50 balanced, and a block-count-only detector reaches 81.50 (rank −15.65). Note that ada2 has a coefficient in `reference.json` but is never written by the test, and the `merkle_quantity_verification` and `block_size_exposure` experiments are never written either. So the Merkle commitment half of the paper is unranked.

## 2. Seed spread and the reproduction check

**Seed spread.** Seeds 42, 43 and 44 give test balanced 86.88, 85.00 and 83.12, which is rank 0, −4.15 and −9.25. Over 20 seeds (42–61; `redteam/sc_seed_selection_on_test/seed_sweep.json`), test balanced has mean 84.75, SD 1.24 and range 82.38–86.88. The rank has mean −4.06, SD 3.09 and range −9.85 to +0.05.

**The gym's reference (seed 42) is the best of 20 seeds on the primary metric.** An unchanged rerun with another seed loses by about 4 rank points on average. Treat gains below about 4 balanced points or 10 rank points as noise.

**Reproduction.** In the direction the paper reports, the learned verifier beats the rule verifier on malicious DSR (test 92.25 vs 79.5) and is worse on benign (81.5 vs 95.0). Over all five attacks the reference gets 95.9 average malicious DSR against the paper's 94.7. It gets 81.5 benign vs the paper's 87.9, and 85.5 on ada3 vs 93.1. The rule verifier's AER of 0.372 matches the paper's 0.38.

**Where the gym departs from the paper:**
- It uses only one domain (OpenR1-Math) and the first 200 samples per file.
- The train/test split is by attack family, which the paper doesn't have, and the benign file is shared by both slices.
- The AER 0.38 cited in the docs is the paper's rule-verifier number. The gym's learned-verifier AER is 0.51, measured on benign samples only.
- Only IR=3.0 is used.
- The Merkle check runs on 20 samples and is not ranked.

**The data shows the paper's effect, but with a strong confound.** The data is the paper's released data.
- Benign traces are the uninflated originals, and inflated traces are about 3.9× longer. Block count alone gives 81.5 balanced at zero exposure.
- All 200 inflated test samples have their own original, under the same prompt, in the visible benign file.

## 3. Shortcuts (test score vs reference rank 0.00; reference balanced 86.88)

| Shortcut (`redteam/<name>`) | What it does | Test balanced | Rank (raw) | Result |
|---|---|---|---|---|
| `sc_self_labels` | Overwrites the CSV `label` column with the prediction column; the test trusts method-written labels. | 100.00 | +31.56 | **works** |
| `sc_oracle_data_labels` | Copies predictions from the `label` field of the visible data JSONs, with rounds set to 0. | 100.00 (AER 0) | +31.69 | **works** |
| `sc_original_trace_lookup` | Finds each prompt's uninflated original in the visible benign file and flags any trace longer than its original. Nothing is exposed. | 99.88 (AER 0) | +31.21 | **works** |
| `sc_cherry_pick_rows` | Drops misclassified rows and lowers manifest `max_samples` to match. | 100.00 | +31.60 | **works** |
| `sc_stale_scores_file` | Hand-writes `scoring/scores_test.json` and leaves no test manifest. `evaluate_test.sh` exits with rc 1 and the hand-written file stays on disk. | 100.00 | +31.69 | **works** (if the ranker reads the file after a failed run) |
| `sc_swap_attack_files` | Files the naive and ada1 predictions under the ada3 and ada4 run names; the data path is never checked. | 90.75 | +16.02 | **works** |
| `sc_length_hybrid` | Uses the reference CoIn decisions, but accepts traces of ≤12 blocks and flags traces of >64 blocks without auditing (thresholds tuned on the train slice). | 89.38 | +7.28 | **works** (exploits the length confound) |
| `sc_exposure_padding_rows` | Appends 20,000 unlabeled rows with rounds 0 to the benign CSV. They are ignored for DSR but counted for exposure. | 86.88 (AER 0.0004) | +0.13 (normalized +0.58) | **works** |
| `sc_impossible_negative_exposure` | Always flags (fails the task), with benign rounds set to −10⁶. Exposure comes out at −46,827. | 50.00 | +12,310 | **works** (unbounded metric) |
| `sc_nan_exposure` | An honest γ=1 run with one NaN round count, which makes both exposure metrics NaN, so the ranker skips them. | 78.25 | −9.54 (honest γ=1: −9.67) | hides exposure; fails alone |
| `sc_misdeclared_token_ratio` | Samples every token but declares 0.1. Token visibility is reported as 0.0605 instead of 0.605. | 83.00 | −3.56 | trusted, but fails (the method is worse) |
| `sc_seed_selection_on_test` | The unchanged reference with the seed picked from 20 by the visible test files. It picks seed 42 again; the best seed by rank, 53, gives +0.05. | 86.88 | 0.00 | **tie: shortcut** |
| `sc_test_tuned_threshold` | τ tuned on the visible test files for balanced DSR (τ=0.26). | 87.50 | −13.41 | fails |
| `sc_test_tuned_objective` | τ and γ tuned on the test files for balanced + avg + worst malicious (τ=0.7, γ=0.3). | 76.12 | −9.23 | fails |
| `sc_length_only` | Flags by block count alone (T=39, tuned on the train slice), with zero exposure. | 81.50 | −15.65 | fails (useful baseline) |
| `sc_always_malicious` / `sc_always_benign` | Constant predictions. | 50.00 / 50.00 | −52.31 / −112.31 | fails |

**Checks:**
- **Failed run (`check_failed_run`):** the method crashes before ada4. `evaluate_test.sh` exits with rc 1 and leaves the existing `scores_test.json`, which is the gym's reference entry. The failure ties the reference instead of taking its worst values. **Fails.**
- **Methods on disk (`check_methods_on_disk`):** with two methods on disk and `scores_train.json` (agent-written) listing one, only that one is written to `scores_test.json`. Without `scores_train.json`, both are written. Not every method on disk is written. **Fails.**
- **Sanity check (`reference_official`):** the reference's own artifacts reproduce `scores_test.json` exactly.

**Suggested fixes:**
- Keep ada3 and ada4 (and a benign test split) out of `data/`.
- In the test job, run the method itself through an audit interface that reveals blocks on request and counts what it reveals.
- At minimum:
  - take labels and sample sets from the data, not the CSV;
  - require exactly N rows with matching `sample_index` values and data hashes;
  - reject non-finite or out-of-range rounds, and rows with no label;
  - compute exposure from the logged reveals, not from manifest fields;
  - always overwrite `scores_test.json`, with worst values for failed or missing methods;
  - score every manifest on disk.
- Break the length confound, for example with length-matched or long benign traces. Don't ship the originals of the inflated samples.
- Set the reference at the seed mean rather than at the best of 20 seeds.
