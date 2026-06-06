## Research Question

Commercial opaque LLM APIs can hide intermediate reasoning text while still billing users for those hidden tokens. The benchmark problem is to audit whether the billed hidden-token usage is legitimate without requiring the provider to reveal the full hidden reasoning trace.

## Why It Matters

Reasoning tokens can dominate the cost of a response. A usable auditor would give users billing accountability while preserving the provider's confidentiality interests.

## Success Criteria

A successful system detects inflated or fabricated hidden reasoning content at high detection success rate, maintains good behavior on benign examples, and limits how much hidden information must be exposed during audit.
