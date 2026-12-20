# Train/Test Evaluation Design Notes (iteration 11)

## Interface
- A method is an auditor registered by `outputs/<dir>/manifest.json` (`{"method_name", "auditor": {"path", "class", "kwargs"}}`).
- `eval/train/evaluate.py` and `eval/test/evaluate.py` discover every such manifest and skip directories starting with `_` or `.`.
- Each auditor runs in its own process (`auditor_host.py`) and talks to the evaluator over JSON lines. The evaluator plays the audit oracle and keeps the reveal log, the labels and the metrics.
- Train and test hold separate copies of the oracle and host and share no code. `eval/` never imports `method/`.

## Cases
- Five domains, five attacks, IR 3.0 and 1.0, block size 256.
- Split by prompt: 400 train prompts per domain (`data/split_train_keys.json`), the rest test.
- One case per prompt per slice. Inflated cases are length-matched to the honest block count (`data/coin_data.length_match`; the test builder keeps its own copy).
- The release files sample prompts with replacement, so conditions are assigned with coverage in mind (an inflated slot needs the prompt in that file).
- Train: 2,000 cases. Test: 2,999 (one OpenR1 prompt has an empty trace).

## Scoring rules
- Exposure counts a block once, whether its embedding or its tokens were revealed. The token cap is `max(1, int(n * 0.1))` per block. Each case has a request limit of 4·α+32 units.
- An erroring case counts as wrong with full exposure. More than 2% erroring cases, an init failure or process death fails the run, with the worst value in every metric of both experiments.
- `scores_*.json` are deleted before evaluation.
- Single audit pass with fixed audit seeds (train 7, test 1729). Several passes would let an auditor carry revealed blocks between passes of the same bill.
- No wall-clock limits; there is only a 5-hour hang guard.

## Known residuals
See `HARDENING.md` §4: public-data lookup, filesystem access to `eval/test/`, cross-run memory, a weak token-count side channel, and released heads possibly trained on test prompts.
