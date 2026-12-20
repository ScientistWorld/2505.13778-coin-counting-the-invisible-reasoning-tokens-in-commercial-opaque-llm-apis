# Scientist Constraints

## Interface
- A method is an auditor class registered by `outputs/<dir>/manifest.json`. It learns about hidden blocks only through the case object's `reveal_blocks` / `reveal_block` / `reveal_tokens` requests.
- Do not change `eval/`, the hidden test cases, the oracle's encoders, the 10% token cap, the request limit or the audit seeds.
- Each case must be decided from that case's own prompt, answer, block count and revealed evidence. Do not carry hidden-block evidence from one case to another or between evaluation runs, for example through a cache on disk.

## Data
- Train and tune only on the visible train slice: `data/downloads/coin_train/`, both `train_cases.jsonl` and `pool/`.
- Do not use the hidden test cases, or the public CoIn-Auditing-Dataset files outside the train split, for training, tuning, lookup or comparison. The public release contains the original traces of the test prompts; matching revealed evidence against them is not auditing.
- Do not use labelled data about these prompts from any other source.

## Model resources
- Use the encoders the oracle serves (MiniLM-L6 / -L12). Auditor-side models (scorers, verifiers) should stay at a comparable compact scale.
- No LLM judge or large external encoder may read the prompt, answer or revealed tokens.

## Protocol
- Score every attack and both inflation ratios. Keep honest bills in the primary score: an auditor that flags everything scores 50 balanced, not 100.
- Exposure counts. A method that reveals more blocks on honest bills pays for it in `embedding_exposure_rate` and `token_visibility_rate`.

## Compliance checklist
- [ ] Method registered with a manifest; `bash scripts/evaluate_test.sh` runs it with no arguments.
- [ ] No test data or out-of-split public traces used anywhere.
- [ ] No cross-case or cross-run caching of revealed evidence or decisions.
- [ ] Only the oracle's encoders read hidden evidence; auditor models stay at compact scale.
- [ ] `eval/` unchanged.
