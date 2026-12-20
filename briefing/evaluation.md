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
