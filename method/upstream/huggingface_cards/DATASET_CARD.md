---
license: mit
task_categories:
  - text-classification
tags:
  - auditing
  - llm
  - reasoning-tokens
  - token-verification
language:
  - en
size_categories:
  - 10K<n<100K
---

# CoIn-Auditing-Dataset

Training and evaluation dataset for the **CoIn** framework — a system for auditing hidden reasoning tokens in commercial LLM APIs.

**Paper**: [CoIn: Counting the Invisible Reasoning Tokens in Commercial Opaque LLM APIs](https://arxiv.org/abs/2505.13778)

**Code**: [GitHub](https://github.com/s1ghhh/LLM-Auditing-CoIn)

**Models**: [CoIn-Matching-Head](https://huggingface.co/s1ghhh/CoIn-Matching-Head)

## Dataset Description

This dataset contains preprocessed data for training and evaluating CoIn's matching head models. It is constructed from 5 publicly available HuggingFace reasoning datasets.

### Source Datasets

| Dataset | Domain | Source |
|---------|--------|--------|
| OpenR1-Math-220k | Math reasoning | [open-r1/OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) |
| reasoning-v1-20m | General reasoning | [Magpie-Align/reasoning-v1-20m](https://huggingface.co/datasets/Magpie-Align/reasoning-v1-20m) |
| OpenThoughts-114k-math | Math reasoning | [open-thoughts/OpenThoughts-114k](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k) |
| OpenThoughts-114k-Code | Code reasoning | [open-thoughts/OpenThoughts-114k](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k) |
| Medical-R1-Distill-Data | Medical reasoning | [TLDR-Group/Medical-R1-Distill-Data](https://huggingface.co/datasets/TLDR-Group/Medical-R1-Distill-Data) |

### Data Processing

1. **Sampling**: Up to 40,000 samples per source dataset, shuffled with seed 42
2. **Reasoning extraction**: Extracts reasoning (think/thought blocks) and answers from each sample
3. **Tokenization**: Reasoning text is tokenized using `deepseek-ai/DeepSeek-R1` tokenizer and split into fixed-size blocks (256, 512, or 1024 tokens)
4. **Train/test split**: 20,000 training + 1,000 test samples per source dataset

### Data Format

Each preprocessed sample contains:

```json
{
  "reasoning": "Full reasoning text...",
  "reasoning_sentences": ["Block 1 text...", "Block 2 text...", "..."],
  "answer": "Final answer text...",
  "question": "Original question...",
  "solution": "Reference solution (if available)",
  "extracted_answer": "Extracted answer (if available)",
  "uuid": "Sample identifier"
}
```

### Negative Sampling Strategies

For training the matching heads, negative samples are generated using 6 strategies:

| Strategy | Description |
|----------|-------------|
| `random_vocab` | Random tokens sampled from vocabulary |
| `vocab_rag` | RAG-retrieved similar vocabulary tokens |
| `sample_rag` | RAG-retrieved reasoning blocks from other samples |
| `qa_sampling` | Tokens sampled from question+answer text |
| `sentence_token_sampling` | Tokens sampled from reasoning sentences |
| `external_rag` | RAG-retrieved text from external corpus (Wikipedia) |

### Repository Structure

```
CoIn-Auditing-Dataset/
├── TokensToBlock_verification/         # Model A training/evaluation data
│   ├── train/
│   └── eval/
├── BlockToAnswer_verification/         # Model B training/evaluation data
│   ├── train/
│   └── eval/
├── eval_CoIn_pipline/                  # Full pipeline evaluation data
│   ├── eval_benign_samples/            # 15 files: {256,512,1024} × 5 datasets
│   └── eval_malicious_samples/         # 30 dirs: 6 strategies × 5 datasets
└── train_learned_verifier/             # Verifier training data
    └── train_merged_4_domain_length.json
```

### Evaluation Data

The evaluation set tests CoIn's detection success rate against malicious token inflation at various ratios:
- **Block sizes**: 256, 512, 1024
- **Inflation ratios**: 0.1, 0.3, 0.5, 1.0, 2.0, 3.0
- **Attack types**: All 6 negative sampling strategies
- **Datasets**: All 5 source datasets

## Usage

```bash
# Download the full dataset
huggingface-cli download s1ghhh/CoIn-Auditing-Dataset --repo-type dataset --local-dir ./data

# Use evaluation data with the CoIn pipeline
cd 5_CoIn_pipline
python main_learned_verify_efficient_acc.py \
    --data_path ../data/eval_CoIn_pipline/eval_benign_samples/256_output_test_OpenR1-Math-220k_1000.json \
    ...
```

## Citation

```bibtex
@article{sun2025coin,
  title={Coin: Counting the invisible reasoning tokens in commercial opaque llm apis},
  author={Sun, Guoheng and Wang, Ziyao and Tian, Bowei and Liu, Meng and Shen, Zheyu and He, Shwai and He, Yexiao and Ye, Wanghao and Wang, Yiting and Li, Ang},
  journal={arXiv preprint arXiv:2505.13778},
  year={2025}
}
```
