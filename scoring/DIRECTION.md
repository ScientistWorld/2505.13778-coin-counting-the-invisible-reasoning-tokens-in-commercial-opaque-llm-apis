# Research Direction

## Research Problem
This benchmark concerns auditing hidden reasoning-token billing for opaque LLM APIs. The goal is to identify inflated or fabricated hidden reasoning while revealing only a small portion of the hidden trace.

## Core Contribution
Work must stay within verifiable hidden-trace auditing: commitments to hidden token evidence, semantic validity checks over hidden-token evidence, or decision rules that combine limited audit observations.

## Approach Scope
Scientists may improve matching heads, score aggregation, audit sampling schedules, thresholding, or data construction for the same hidden-reasoning audit problem. They may also improve the cryptographic commitment or proof interface as long as evaluation still measures detection under limited exposure.

## Out of Bounds
Do not replace the task with direct access to full hidden reasoning text. Do not solve detection by using a larger general-purpose encoder, external labeled data, or a separate LLM judge that reads more information than the audit protocol exposes. Do not change attack labels, inflation ratios, or evaluation files for an existing experiment name.
