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
