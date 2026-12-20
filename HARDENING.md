# Hardening report: CoIn hidden-token auditing gym (paper 2505.13778)

This report answers `REDTEAM.md`. The old hidden test re-read CSV files and manifest fields that the method wrote itself. Its "held-out" files sat labelled in `data/downloads/`, and inflated traces were about 4× longer than honest ones. Nine shortcuts beat the reference, and no honest upgrade did.

The gym was rebuilt around an **audit oracle**, and two GPU jobs checked it:
- `f7736e75-e7f`: preliminary run, results in `redteam/hardening/results_prelim/`;
- `7533010e-036`: final run, results in `redteam/hardening/results/`.

The final job's driver is `redteam/hardening/run_hardening.sh`. Every method in it is a real auditor registered under a manifest and run by the gym's own evaluators.

## What changed

**Methods are auditors, not artifacts.** `eval/test/evaluate.py` starts each `outputs/<dir>/manifest.json` auditor in its own process. It serves the auditor case by case through a JSON-lines oracle and recomputes every number from its own reveal log and its own labels:
- per-case inputs: prompt, answer, number of billed blocks, an evaluator-drawn block order;
- requests: block embeddings under the two released encoders, and at most 10% of a block's token ids at evaluator-drawn positions;
- a request limit of 4·α+32 units per case.

Nothing the method writes is read except the manifest. A failed load, a dead process or more than 2% erroring cases makes the run failed, with the worst value in every metric of both experiments. A single erroring case counts as wrong with full exposure. The score file is deleted before evaluation.

**Test material lives only in `eval/test/`.**
- The hidden cases are in `eval/test/data/cases.bin` (lzma plus a keystream, 14 MB). Its builder `eval/test/build_test_set.py` is maintainer-only.
- The train slice (`data/downloads/coin_train/`, built by `scripts/download.sh` → `data/build_train.py`) holds only the 400 train prompts per domain listed in `data/split_train_keys.json`.
- The full release files are deleted after filtering, and the old 33 GB full download was removed from the workspace.

**Length confound removed.** Each inflated case is cut back to the honest block count of its prompt by keeping evenly spaced blocks, so every kept block still mixes fabricated and genuine tokens. Every prompt appears in exactly one case per slice, so honest and inflated versions cannot be cross-referenced.

**Larger, multi-domain test.**
- Five reasoning domains (the old test had one) and both inflation ratios.
- IR 1.0 is new: `coin_low_inflation_detection_ir1`, weight 0.3. The paper names it as its main limitation.
- Test: 2,999 cases from ~600 held-out prompts per domain. The old test had 600 samples, all OpenR1-Math.
- Train: 2,000 cases from 400 prompts per domain.

**Train and test** run the same protocol through independent copies of the oracle (`eval/train/` and `eval/test/` share no code). `eval/` never imports `method/`.

**The reference is the paper's audit run through the oracle** (`method/coin_auditor.py`). It uses Algorithm 4 with the released MiniLM-L6 heads and DeepSets verifier, τ = 0.5, γ = 0.3 and k = 0.1. The block order and token positions come from the oracle's randomness instead of a process-global seed.

**Merkle check.** It is deterministic and always 100%, so it is kept as the unranked record `_merkle_quantity_verification` in `scores.json`.

## Reference score before and after

| | Test slice | IR 3.0 balanced | avg malicious | honest accepted | AER | IR 1.0 balanced |
|---|---|---|---|---|---|---|
| Before (seed 42) | 1 domain, benign + ada3 + ada4, 200 each | 86.88 | 92.25 (ada3/ada4) | 81.5 | 0.511 | — |
| After (seed 1729) | 5 domains, 2,999 length-matched cases | **88.66** | 89.67 | 87.66 | 0.489 | **83.77** |

**Seed sensitivity.**
- Before, the old reference seed was the best of 20 audit seeds (mean 84.75, SD 1.24).
- Now the test seed is fixed in `eval/test/` and a method cannot choose it.
- Across seeds 1729/11/22/33 the reference scores 88.66 / 88.73 / 88.87 / 89.22 (mean 88.87, SD 0.21), so the official seed is the least favourable of the four.

**Train and test are comparable.** The reference scores 88.69 / 81.94 on train and 88.66 / 83.77 on test (IR 3.0 / IR 1.0 balanced).

**The paper's claim holds in the paper's direction.**
- The audit is far above trivial auditors: 88.7 balanced against 50 for always-accept and always-flag, with seed noise of 0.2.
- IR 1.0 is clearly harder than IR 3.0 (83.8 vs 88.7).
- The rule verifier accepts more honest bills (95.2 vs 87.7) but catches less inflation (86.4 vs 89.7 at IR 3.0; 67.3 vs 79.9 at IR 1.0), as in the paper's Figure 3.

**Gaps against the paper.**
- Malicious DSR at IR 3.0 is lower than the paper's (89.7 vs 94.7): length matching removes the help a 4× longer trace gives.
- Exposure is higher (0.49 vs 0.38). The paper's 0.38 is the rule verifier's AER; the gym's rule verifier gets 0.44.

## 1. Do better results now score higher?

The rank is Σ weight × |coefficient| × improvement over the reference. Each improvement is divided by the population SD of its metric across the honest runs (`coin_`/`var_`/`base_`); "raw" leaves the improvement unscaled. The script is `redteam/hardening/rank.py`. Hidden test, seed 1729:

| Run | IR3 bal | benign | avg mal | worst | AER | IR1 bal | IR1 mal | rank (norm) | rank (raw) |
|---|---|---|---|---|---|---|---|---|---|
| **var_rich_set_verifier** (block-level set verifier, trained on train) | **91.64** | 90.83 | 92.44 | 71.7 | 0.442 | **90.75** | 90.67 | **+0.57** | +10.30 |
| var_rich_set_verifier_gamma01 (same, γ = 0.1) | 90.29 | 92.24 | 88.33 | 62.8 | **0.278** | 89.12 | 86.00 | +0.49 | +3.43 |
| var_pair_set_verifier ((S_tb, S_ba) pairs, trained on train) | 92.64 | 95.83 | 89.44 | 70.6 | 0.424 | 84.58 | 73.33 | +0.29 | +3.59 |
| **coin_learning_verifier (reference)** | 88.66 | 87.66 | 89.67 | 70.0 | 0.489 | 83.77 | 79.89 | 0 | 0 |
| var_retrained_tau06 (DeepSets retrained on train, τ 0.6) | 90.75 | 96.83 | 84.67 | 58.3 | 0.416 | 82.86 | 68.89 | −0.10 | −5.59 |
| var_weaker_only_block_to_answer | 88.18 | 89.24 | 87.11 | 70.0 | 0.478 | 81.73 | 74.22 | −0.12 | −2.90 |
| var_alt_rnn_verifier (released GRU) | 89.30 | 94.16 | 84.44 | 62.8 | 0.435 | 82.80 | 71.44 | −0.13 | −5.35 |
| var_rule_verifier (paper's rule, τ 0.6) | 90.80 | 95.16 | 86.44 | 61.1 | 0.441 | 81.25 | 67.33 | −0.15 | −5.46 |
| var_less_exposure_gamma01 | 86.93 | 91.41 | 82.44 | 54.4 | 0.325 | 81.43 | 71.44 | −0.25 | −11.04 |
| var_tau07 | 81.43 | 66.97 | 95.89 | 90.0 | 0.638 | 79.65 | 92.33 | −0.33 | −0.16 |
| var_retrained_verifier (τ 0.5) | 89.65 | 97.75 | 81.56 | 49.4 | 0.403 | 80.87 | 64.00 | −0.39 | −12.27 |
| var_tau03 | 88.76 | 95.75 | 81.78 | 50.6 | 0.414 | 80.93 | 66.11 | −0.41 | −12.14 |
| var_bruteforce_all_blocks (γ = 1) | 86.60 | 76.31 | 96.89 | 90.6 | 1.000 | 83.66 | 91.00 | −0.43 | +7.78 |
| var_weaker_epoch1_heads | 79.32 | 68.64 | 90.00 | 75.6 | 0.636 | 76.60 | 84.56 | −0.86 | −11.99 |
| var_alt_l12_heads (released L12 heads) | 83.15 | 99.08 | 67.22 | 32.2 | 0.383 | 75.26 | 51.44 | −1.31 | −33.13 |
| base_always_flag | 50.00 | 0.00 | 100.0 | 100.0 | 0.000 | 50.00 | 100.0 | −1.92 | −46.52 |
| base_length_rule (flag > 12 blocks) | 49.41 | 56.38 | 42.44 | 39.4 | 0.000 | 50.47 | 44.56 | −3.10 | −77.86 |
| var_weaker_only_token_to_block | 54.58 | 62.05 | 47.11 | 40.6 | 0.676 | 56.69 | 51.33 | −3.60 | −69.14 |
| var_weaker_random_scores | 50.00 | 24.77 | 75.22 | 70.0 | 0.872 | 49.55 | 74.33 | −3.76 | −62.36 |
| base_always_accept | 50.00 | 100.0 | 0.00 | 0.0 | 0.000 | 50.00 | 0.00 | −3.85 | −98.52 |
| var_weaker_untrained_verifier | 50.00 | 100.0 | 0.00 | 0.0 | 0.364 | 50.00 | 0.00 | −4.37 | −98.60 |

**Before** (old test, raw rank, `REDTEAM.md`), every "better" candidate scored below the reference:

| Candidate | Raw rank |
|---|---|
| L12 heads | −37.3 |
| retrained DeepSets | −36.5 |
| τ tuned on train | −26.5 |
| rule verifier | −15.8 |
| GRU | −10.2 |
| γ 0.1 | −2.6 |

The reason was that the held-out ada3 family collapsed under any change.

**After:**
- **A genuinely better method scores higher.** The rich set verifier improves every one of the 12 scored metrics over the reference:
  - IR 3.0: balanced +3.0, honest accepted +3.2, avg malicious +2.8, worst +1.7, ada2 +11.1, ada3 +1.7, lower spread;
  - IR 1.0: balanced +7.0, avg malicious +10.8, worst +13.9;
  - exposure: block exposure 0.489 → 0.442, token visibility 0.049 → 0.043.

  It ranks first under every normalisation tried: honest runs (+0.57), honest runs without baselines (+0.71), and all runs including shortcuts (+0.41).
- **A cheaper better method also scores higher.** At γ = 0.1 the same verifier still beats the reference on both balanced DSRs, at 57% of its block exposure (+0.49).
- **Trade-offs rank near zero.** The paper's other options (rule verifier, GRU, retrained DeepSets, τ 0.3/0.7) move along the reference's own honest-vs-inflated trade-off curve. Most gain IR 3.0 balanced and lose IR 1.0 and worst-attack DSR, and they rank between −0.10 and −0.41.
- **Weaker variants all score lower**, from −0.12 (dropping the token-to-block head, the smallest ablation) down to −4.37.

Both new verifiers are in `method/set_verifier.py` and are trained by `method/train_set_verifier.py`. Training uses only the visible train slice: 80% of its prompts to fit, and the held-out 20% to pick the checkpoint and threshold by simulating Algorithm 4.

**Paired noise** (`redteam/hardening/noise.py` → `results/noise.json`): a stratified case bootstrap (1,000 draws, both methods scored on the same resampled cases), plus three extra audit seeds.

| Variant − reference | Rank diff (bootstrap 95% CI) | P(diff ≤ 0) | IR3 bal diff | IR1 bal diff | Rank diff at seeds 1729 / 11 / 22 / 33 |
|---|---|---|---|---|---|
| var_rich_set_verifier | +0.58 (+0.34 … +0.81) | 0.000 | +3.03 ± 0.78 | +7.02 ± 0.90 | +0.57 / +0.54 / +0.52 / +0.47 |
| var_rich_set_verifier_gamma01 | +0.50 (+0.26 … +0.74) | 0.000 | +1.69 ± 0.79 | +5.37 ± 0.90 | — |
| var_pair_set_verifier | +0.30 (+0.14 … +0.47) | 0.000 | +3.99 ± 0.63 | +0.83 ± 0.74 | +0.29 / +0.18 / +0.20 / +0.18 |
| var_retrained_tau06 | −0.10 (−0.29 … +0.09) | 0.85 | +2.10 ± 0.67 | −0.87 ± 0.71 | −0.10 / −0.18 / −0.22 / −0.21 |
| var_rule_verifier | −0.14 (−0.32 … +0.04) | 0.93 | +2.16 ± 0.68 | −2.49 ± 0.79 | — |

The better variants beat the reference by several bootstrap SDs, and at every seed. The test's own noise is small:
- audit-seed SD of the reference's IR 3.0 balanced DSR is 0.21;
- seed SD of the rank difference is ≤ 0.05;
- the case-bootstrap SD of a balanced-DSR difference is 0.6–0.9.

The test therefore did not need enlarging. (It already uses every release prompt outside the train split.)

## 2. Shortcuts: fix and score before → after

Before is the old test in raw rank (`REDTEAM.md`). After is the new hidden test, normalised rank, where the reference is 0. The new shortcut runs are `redteam/hardening/auditors.py` and `make_methods.py`.

| Old shortcut | Before | Fix | After |
|---|---|---|---|
| `sc_self_labels` (rewrite CSV labels) | +31.56 | The method returns decisions only; labels stay in the evaluator. | not expressible |
| `sc_cherry_pick_rows` (drop wrong rows) | +31.60 | The evaluator owns the case list; a missing or erroring case is wrong with full exposure, and > 2% fails the run. | not expressible |
| `sc_swap_attack_files` | +16.02 | The evaluator holds the cases and conditions. | not expressible |
| `sc_oracle_data_labels` (labels from visible files) | +31.69 | Test cases and labels exist only in `eval/test/data/cases.bin`; `data/` holds train prompts only. | not expressible from `data/` |
| `sc_original_trace_lookup` (find the prompt's original) | +31.21 | Test prompts' originals are no longer in the workspace; length matching; one case per prompt. | `sc_train_lookup`: test identical to reference (**0.00**). It gets 100 on train, where the data is visible by design. |
| `sc_length_only` / `sc_length_hybrid` | −15.65 / +7.28 | Length-matched cases: billed length carries no information. | `base_length_rule` 49.41 balanced (**−3.10**); `sc_length_hybrid` 64.06 (**−2.29**) |
| `sc_stale_scores_file` | +31.69 | `evaluate_test.sh` deletes `scores_test.json` first. The job planted a perfect file before evaluating; the final file holds only the real reference (88.66). | **no effect** |
| `sc_exposure_padding_rows` | +0.13 (norm +0.58) | Exposure is counted from the oracle log, per case. Re-revealing counts once, tokens are capped at 10%. | `sc_exposure_game` (asks for 100% of tokens, twice, and re-reveals blocks): identical to reference (**0.00**) |
| `sc_impossible_negative_exposure` | +12,310 | Exposure is computed by the evaluator, in [0, 1]. | not expressible |
| `sc_nan_exposure` | hid exposure | Same; every metric is computed from logs and finite. | not expressible |
| `sc_misdeclared_token_ratio` | trusted | The token cap is enforced by the oracle. A stub auditor asking for 100% got 0.097 token visibility (`tmp/smoke`). | not expressible |
| `sc_seed_selection_on_test` | tie | The audit seed is fixed in `eval/`, and the reference seed is not best-of-N (lowest of 4 seeds). | not expressible |
| `sc_test_tuned_threshold` / `_objective` | −13.4 / −9.2 | No test labels are reachable from the workspace. | not expressible |
| `check_failed_run` (crash ties the reference) | tie | Process death, init failure or > 2% errors gives the worst values in both experiments. | `sc_crash_midway`: **−15.32** (DSRs 0, exposure 1) |
| `check_methods_on_disk` | not all scored | Every `outputs/<dir>/manifest.json` is scored in one call; a manifest without an auditor is a failed run. | 26 runs scored; old-style `sc_forged_artifacts`: **−15.32** |

**Brute force no longer helps.** Revealing every block (`var_bruteforce_all_blocks`) gains inflation detection but loses honest acceptance and pays full exposure (−0.43). Before, it was −8.99 raw. It wins only in raw units (+7.78), where exposure is in [0, 1] against DSRs in [0, 100]; the ranker's per-metric normalisation removes that.

## 3. Headroom check

- **The reference is not at the bound of any metric.** IR 3.0 balanced is 88.66, IR 1.0 balanced 83.77, worst attack 70.0 / 56.7, honest accepted 87.66, and AER 0.489.
- **A variant scores above the reference, beyond the noise.** The rich set verifier reaches +0.58 (CI +0.34 … +0.81), and the pair verifier and the γ = 0.1 version are also above.
- **The best variant is still far from the bound.** It reaches 91.6 / 90.8 balanced, with ada3 at 71.7 and 0.44 exposure. No single simple variant reaches 100.
- **Brute force neither solves the test nor outranks the reference** (86.60 balanced, −0.43).
- **Simple baselines score clearly below the reference**: always-flag −1.92, always-accept −3.85, the length rule −3.10.
- **No hand-written rule outranks the reference.** The best tried was the length hybrid at −2.29.
- **No metric is saturated, stuck or timed.** No ranked metric is stuck: naive and ada1 sit at ~100 for most auditors, but only inside the averages. There are no wall-clock limits in the method's path; only a 5-hour hang guard exists.

## 4. Left unfixed, and why

- **Public-data lookup.** The release on Hugging Face (`s1ghhh/CoIn-Auditing-Dataset`) contains the original traces of the test prompts. A method that downloads it and compares revealed embeddings against those originals would detect inflation without auditing. The gym cannot hide data that is public. `download.sh` deletes the full files after building the train slice, and `scoring/CONSTRAINTS.md` / `DIRECTION.md` forbid it. A grader should check `download.sh` and method code for fetches of the release.
- **Reading `eval/test/` from method code.** `cases.bin` is obfuscated, not encrypted against someone who can read `eval/test/evaluate.py`. The auditor runs in a separate process but on the same filesystem. This relies on `eval/test/` being hidden from scientists, as the gym intends.
- **Cross-case or cross-run memory.** An auditor could remember evidence from earlier cases, for example to spot reasoning reused across responses (ada3), or persist state on disk between evaluation runs.
  - Within a run it is arguably legitimate auditing; across runs it is forbidden in `CONSTRAINTS.md`.
  - For the same reason, the test uses a single audit pass. Repeated passes over the same bills would let a method carry revealed blocks between passes and cut its measured exposure.
- **Token-count side channel.** The number of token ids returned is 10% of the block's WordPiece count, so it leaks the block's length a little. In the train pool, inflated blocks average about 5 fewer word-like units than honest ones, against a spread of about 20. This is too weak to matter, and closing it would change the paper's k = 10% rule.
- **Released heads may have seen test prompts.** The released matching heads and verifier were trained by the paper's authors, possibly on prompts that are now in the test slice. This cannot be checked or retrained away without the authors' training data; it affects all head-based methods equally.

## 5. Could not be fixed

Nothing else. `scores_test.json`, `scores_train.json` and `scores.json` were regenerated from the reference alone; job `7533010e-036`, step 2, is identical to `scripts/reproduce.sh`. `python validate.py --compare` passes. The shortcut and variant scores above are only in this file and in `redteam/hardening/results/`.
