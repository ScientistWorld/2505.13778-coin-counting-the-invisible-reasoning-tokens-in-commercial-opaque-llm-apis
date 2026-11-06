# CoIn: Counting the Invisible Reasoning Tokens in Commercial Opaque LLM APIs

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.13778"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.13778-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.13778](https://arxiv.org/abs/2505.13778) |
|:---|:---|
| **Domain** | LLM auditing / trustworthy ML systems |
| **TL;DR** | CoIn audits hidden reasoning-token bills using Merkle commitments and embedding-based semantic validity checks. |

## Summary

The paper studies token count inflation in commercial APIs that hide reasoning traces but charge for them. CoIn verifies token quantity with hash-tree commitments over embedding fingerprints and detects fabricated reasoning with lightweight matching heads plus a verifier. The released code and model weights support evaluation on reasoning datasets derived from DeepSeek-R1 outputs.

## Problem

Commercial opaque LLM APIs can hide intermediate reasoning text while still billing users for those hidden tokens. The benchmark problem is to audit whether the billed hidden-token usage is legitimate without requiring the provider to reveal the full hidden reasoning trace.

## The paper's method

CoIn is a third-party auditing framework for hidden reasoning-token billing in opaque LLM APIs.

## Key results of the paper

- Learning-based CoIn reaches 94.7% average malicious DSR at IR=3.0.
- Standalone block-to-answer and token-to-block matching heads report 94.8% and 87.2% average DSR on inflated samples.
- With block size 256, the reported AER is 0.38; with 10% token sampling this exposes about 3.8% of hidden tokens.

## Run it

```bash
pip install sciworld
sw research 2505.13778 --mode innovate --agent claude-code
sw evaluate 2505.13778
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

