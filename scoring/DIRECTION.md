# Research Direction

## Research Problem
Auditing hidden reasoning-token bills of opaque LLM APIs. An auditor must decide whether a billed hidden trace was inflated with fabricated tokens. It may request only sentence embeddings of hidden blocks and a small sample of their token ids, and it should request as little as possible on honest bills.

## Core Contribution
Work stays within verifiable hidden-trace auditing:
- semantic validity checks over the evidence the audit protocol exposes;
- decision rules that combine limited audit observations;
- audit schedules that decide which evidence to request and when to stop.

## Approach Scope
Scientists may improve any of these, trained or tuned on the visible train slice:
- how a block's evidence is scored, against the prompt, the answer, the sampled tokens or other revealed blocks;
- how per-block evidence is aggregated into a decision;
- the acceptance threshold;
- the audit schedule: how many blocks to reveal first, when to reveal more, when to stop.

Better methods detect more inflation, especially the hard attacks and the 1.0 ratio, while accepting honest bills and exposing fewer blocks.

## Out of Bounds
- Any route to the hidden text or labels other than the oracle requests: test files, or the public release's original traces for test prompts.
- Cross-case or cross-run memory of hidden evidence.
- Large external models reading the evidence.
- Changing the attacks, ratios, case construction or `eval/`.
