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
