# CoIn: Counting the Invisible Reasoning Tokens in Commercial Opaque LLM APIs

[![arXiv](https://img.shields.io/badge/arXiv-2505.13778-b31b1b.svg)](https://arxiv.org/abs/2505.13778)
[![HuggingFace Dataset](https://img.shields.io/badge/HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/s1ghhh/CoIn-Auditing-Dataset)
[![HuggingFace Model](https://img.shields.io/badge/HuggingFace-Model-yellow)](https://huggingface.co/s1ghhh/CoIn-Matching-Head)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **CoIn**, a framework for auditing hidden reasoning tokens in commercial LLM APIs. CoIn detects fabricated reasoning content and verifies token count integrity through hash tree verification and embedding-based relevance matching.

## Overview

![CoIn Overview](./misc/CoIn_framework.jpg)

Commercial LLM providers conceal internal reasoning steps (e.g., chain-of-thought tokens) while charging users for all generated tokens. This creates a transparency gap where providers could overreport token usage or inject low-effort synthetic tokens. CoIn addresses this by:

1. **Tokens-to-Block Matching (Model A)**: Verifying that sampled token IDs match their corresponding reasoning blocks via embedding similarity.
2. **Block-to-Answer Matching (Model B)**: Verifying that each reasoning block is semantically relevant to the final answer.
3. **Hash Tree Verification**: Constructing a Merkle tree from token embedding fingerprints to audit token counts.
4. **Learning-based Verifier**: A DeepSet/RNN classifier that aggregates per-block matching scores into a final benign/malicious prediction.

## News

- **[2025-06]** Released pre-trained models and datasets on HuggingFace.
- **[2025-05]** Paper available on [arXiv](https://arxiv.org/abs/2505.13778).

## Installation

```bash
git clone https://github.com/s1ghhh/LLM-Auditing-CoIn.git
cd LLM-Auditing-CoIn

# Option 1: pip install (editable mode)
pip install -e .

# Option 2: install from requirements.txt
pip install -r requirements.txt

# Optional: GPU-accelerated FAISS
pip install faiss-gpu

# Optional: for Stage 6 (LLM-based discussion experiments)
pip install openai
```

**Requirements**: Python >= 3.9, PyTorch >= 2.0, CUDA recommended.

## Pre-trained Models & Datasets

### HuggingFace Resources

| Resource | Link | Description |
|----------|------|-------------|
| **Dataset** | [s1ghhh/CoIn-Auditing-Dataset](https://huggingface.co/datasets/s1ghhh/CoIn-Auditing-Dataset) | Training & evaluation data for all pipeline stages |
| **Matching Head Models** | [s1ghhh/CoIn-Matching-Head](https://huggingface.co/s1ghhh/CoIn-Matching-Head) | Pre-trained Model A, Model B, and verifier weights |

### Download Pre-trained Models

```bash
# Download matching head models from HuggingFace
huggingface-cli download s1ghhh/CoIn-Matching-Head --local-dir ./pretrained_models
```

The pre-trained model package includes:

```
CoIn-Matching-Head/
├── matching_head_TokensToBlock/    # Model A: token-to-block matching
│   └── {256,512,1024}/             # Block size variants
│       └── train_.../
│           ├── embedding_model/    # Sentence-transformers model
│           └── matching_head.pt    # Matching head weights
├── matching_head_BlockToAnswer/    # Model B: block-to-answer matching
│   └── {256,512,1024}/
│       └── train_.../
│           ├── embedding_model/
│           └── matching_head.pt
└── learned_verifier/
    ├── DeepSet/
    │   ├── deepset_weight.pt       # DeepSet verifier weights
    │   └── model_cfg.py
    └── RNN/                        # RNN verifier variant
```

### Download Dataset

```bash
# Download the auditing dataset
huggingface-cli download s1ghhh/CoIn-Auditing-Dataset --repo-type dataset --local-dir ./data
```

The dataset contains:

```
CoIn-Auditing-Dataset/
├── TokensToBlock_verification/         # Model A training/eval data
│   ├── train/
│   └── eval/
├── BlockToAnswer_verification/         # Model B training/eval data
│   ├── train/
│   └── eval/
├── eval_CoIn_pipline/                  # Full pipeline evaluation data
│   ├── eval_benign_samples/            # 15 benign JSON files (3 block sizes × 5 datasets)
│   └── eval_malicious_samples/         # 30 dirs (6 attack strategies × 5 datasets)
└── train_learned_verifier/             # Verifier training data
    └── train_merged_4_domain_length.json
```

Source datasets: OpenR1-Math-220k, reasoning-v1-20m, OpenThoughts-114k-math, OpenThoughts-114k-Code, Medical-R1-Distill-Data.

## Quick Start

Run the full CoIn auditing pipeline with pre-trained models:

```bash
# 1. Download pre-trained models and evaluation data
huggingface-cli download s1ghhh/CoIn-Matching-Head --local-dir ./pretrained_models
huggingface-cli download s1ghhh/CoIn-Auditing-Dataset --repo-type dataset --local-dir ./data

# 2. Set model paths (using block_size=256, MiniLM-L6-v2 variant as example)
MODEL_A=pretrained_models/matching_head_TokensToBlock/256/train_all-MiniLM-L6-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze
MODEL_B=pretrained_models/matching_head_BlockToAnswer/256/train_all-MiniLM-L6-v2_mixed_pos_merged_4_domain_0.5_hard_easy_mixed_neg_4_domain_limit0_cos_sim_focal_freeze
VERIFIER=pretrained_models/learned_verifier/DeepSet/deepset_weight.pt

# 3. Run CoIn pipeline evaluation
cd 5_CoIn_pipline
python main_learned_verify_efficient_acc.py \
    --model_a_dir ../$MODEL_A \
    --model_b_dir ../$MODEL_B \
    --verifier_model_path ../$VERIFIER \
    --data_path ../data/eval_CoIn_pipline/eval_benign_samples/256_output_test_OpenR1-Math-220k_1000.json \
    --csv_output_path results.csv \
    --token_ratio 0.1 \
    --verification_thresholds 0.5 0.6 0.7 0.8 0.9 \
    --probing_ratios 0.1 0.3 0.5 1.0
```

## Training from Scratch

The full training pipeline follows these stages:

### Source Datasets

Our training and evaluation data are built from five reasoning datasets distilled from [DeepSeek-R1](https://arxiv.org/abs/2501.12948), covering diverse domains:

| Domain | Dataset | Source |
|--------|---------|--------|
| **Math** | OpenR1-Math-220k | [open-r1/OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) |
| **Code** | OpenThoughts-114k-Code | [open-r1/OpenThoughts-114k-Code_decontaminated](https://huggingface.co/datasets/open-r1/OpenThoughts-114k-Code_decontaminated) |
| **Medical** | Medical-R1-Distill-Data | [FreedomIntelligence/Medical-R1-Distill-Data](https://huggingface.co/datasets/FreedomIntelligence/Medical-R1-Distill-Data) |
| **General** | reasoning-v1-20m | [glaiveai/reasoning-v1-20m](https://huggingface.co/datasets/glaiveai/reasoning-v1-20m) |
| **Math (OOD)** | OpenThoughts-114k-math | [open-r1/OpenThoughts-114k-math](https://huggingface.co/datasets/open-r1/OpenThoughts-114k-math) |

The final training set is a mixture of these five datasets. See our [paper](https://arxiv.org/abs/2505.13778) for details on the data construction process.

### Stage 0: Data Preprocessing

Sample and preprocess data from the source datasets above. Tokenizes reasoning text into fixed-size blocks using the DeepSeek-R1 tokenizer.

```bash
cd 0_preprocess
python train_eval.py \
    --dataset_name OpenR1-Math-220k \
    --block_size 256 \
    --output_dir ./preprocessed_data
```

### Stage 1: Generate Training Data

Generate positive/negative pairs for the two matching heads from the preprocessed data.

**Block2Answer data:**
```bash
cd 1_mk_data/Block2Answer

# Generate positive pairs
python sampler.py \
    --input_json ../../0_preprocess/preprocessed_data/deepseek_token-256/output_train_OpenR1-Math-220k_10000.json \
    --output_path ./pos_data.json \
    --mode pos

# Generate negative pairs (6 strategies available)
python sampler.py \
    --input_json ../../0_preprocess/preprocessed_data/deepseek_token-256/output_train_OpenR1-Math-220k_10000.json \
    --output_path ./neg_data.json \
    --mode neg \
    --neg_strategy vocab_rag
```

**Tokens2Block data:**
```bash
cd 1_mk_data/Tokens2Block
python mk_data_save_text_single.py \
    --input_path ../../0_preprocess/preprocessed_data/deepseek_token-256/output_train_OpenR1-Math-220k_10000.json \
    --output_path ./token_block_data.json
```

### Stage 2: Hash Tree (Optional Benchmark)

Construct and verify Merkle trees from embeddings:

```bash
cd 2_hash_tree
bash run.sh      # Construct hash tree
bash verify.sh   # Verify Merkle proofs
```

### Stage 3: Train Matching Heads

**Train Block2Answer (Model B):**
```bash
cd 3_Block2Answer/train
python train_model.py \
    --pos_data_path ../../1_mk_data/Block2Answer/pos_data.json \
    --neg_data_path ../../1_mk_data/Block2Answer/neg_data.json \
    --model_name sentence-transformers/all-MiniLM-L6-v2 \
    --head_type cos_sim \
    --loss_type focal \
    --freeze_embedding_model \
    --batch_size 128 \
    --lr 2e-5 \
    --num_epochs 3 \
    --save_dir ./saved_model
```

**Train Tokens2Block (Model A):**
```bash
cd 3_Tokens2Block/train
python train_model.py \
    --json_data_path ../../1_mk_data/Tokens2Block/token_block_data.json \
    --model_name sentence-transformers/all-MiniLM-L6-v2 \
    --head_type cos_sim \
    --loss_type focal \
    --freeze_embedding_model \
    --token_mode mean \
    --batch_size 128 \
    --lr 2e-5 \
    --num_epochs 3 \
    --save_dir ./saved_model
```

### Stage 4: Train Verifier

Train the DeepSet verifier on per-block matching scores:

```bash
cd 4_train_verifier
python train_DeepSet.py \
    --data_path ./merged_train_data.json \
    --epochs 5 \
    --batch_size 256 \
    --hidden_dim 256 \
    --save_path ./DeepSet.pt
```

### Stage 5: Run CoIn Pipeline

Full evaluation with trained models:

```bash
cd 5_CoIn_pipline

# Learned verifier - accuracy metrics
python main_learned_verify_efficient_acc.py \
    --model_a_dir ../3_Tokens2Block/train/saved_model \
    --model_b_dir ../3_Block2Answer/train/saved_model \
    --verifier_model_path ../4_train_verifier/DeepSet.pt \
    --data_path ../7_eval_data/4_CoIn_pipline_eval/benign/256_output_test_OpenR1-Math-220k_1000.json \
    --csv_output_path results_acc.csv \
    --token_ratio 0.1 \
    --verification_thresholds 0.5 0.6 0.7 0.8 0.9 \
    --probing_ratios 0.1 0.3 0.5 1.0

# Learned verifier - precision/recall/F1/AUC metrics
python main_learned_verify_efficient_other_metric.py \
    --model_a_dir ../3_Tokens2Block/train/saved_model \
    --model_b_dir ../3_Block2Answer/train/saved_model \
    --verifier_model_path ../4_train_verifier/DeepSet.pt \
    --data_path ../7_eval_data/4_CoIn_pipline_eval/benign/256_output_test_OpenR1-Math-220k_1000.json \
    --accuracy_csv_output_path results_accuracy.csv \
    --rounds_csv_output_path results_rounds.csv \
    --token_ratio 0.1 \
    --verification_thresholds 0.5 0.6 0.7 0.8 0.9 \
    --probing_ratios 0.1 0.3 0.5 1.0
```

### Stage 6: Discussion (Optional)

Requires local deployment of `Qwen-2.5-70B-Instruct` via [vLLM](https://github.com/vllm-project/vllm):

```bash
# Start vLLM server first
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-72B-Instruct \
    --port 8021

# Then run LLM-based evaluation
cd 6_discussion
python LLM_predict.py --input_file <input.json> --output_file <output.json> --model Qwen/Qwen2.5-72B-Instruct
python LLM_reconstruct.py --input_file <input.json> --output_file <output.json> --model Qwen/Qwen2.5-72B-Instruct
```

## Evaluation Data

The `7_eval_data/` directory contains a sample evaluation dataset. The complete evaluation suite is available on [HuggingFace](https://huggingface.co/datasets/s1ghhh/CoIn-Auditing-Dataset):

```bash
huggingface-cli download s1ghhh/CoIn-Auditing-Dataset --repo-type dataset --local-dir ./data
```

Evaluation data covers:
- **Block sizes**: 256, 512, 1024
- **Datasets**: OpenR1-Math-220k, reasoning-v1-20m, OpenThoughts-114k-math, OpenThoughts-114k-Code, Medical-R1-Distill-Data
- **6 attack strategies**: `random_vocab`, `vocab_rag`, `sample_rag`, `qa_sampling`, `sentence_token_sampling`, `external_rag`
- **Inflation ratios**: 0.1, 0.3, 0.5, 1.0, 2.0, 3.0
- **Evaluation metric**: Detection success rate

## Project Structure

```
LLM-Auditing-CoIn/
├── 0_preprocess/          # Data preprocessing from HuggingFace datasets
├── 1_mk_data/             # Training data generation
│   ├── Block2Answer/      #   Positive/negative pair generation for Model B
│   └── Tokens2Block/      #   Token-to-block pair generation for Model A
├── 2_hash_tree/           # Merkle tree construction and verification
├── 3_Block2Answer/        # Model B training and evaluation
│   ├── train/
│   └── eval/
├── 3_Tokens2Block/        # Model A training and evaluation
│   ├── train/
│   └── eval/
├── 4_train_verifier/      # DeepSet/RNN verifier training
├── 5_CoIn_pipline/        # Full CoIn auditing pipeline
├── 6_discussion/          # LLM-based evaluation (requires vLLM)
├── 7_eval_data/           # Evaluation datasets
├── requirements.txt
├── pyproject.toml         # For pip install -e .
└── LICENSE
```

## Reproducibility

All experiments use a fixed random seed of `42`. We ensure reproducibility of all reported results with deterministic CUDA operations enabled.

## Citation

If you find this work useful, please cite:

```bibtex
@article{sun2025coin,
  title={Coin: Counting the invisible reasoning tokens in commercial opaque llm apis},
  author={Sun, Guoheng and Wang, Ziyao and Tian, Bowei and Liu, Meng and Shen, Zheyu and He, Shwai and He, Yexiao and Ye, Wanghao and Wang, Yiting and Li, Ang},
  journal={arXiv preprint arXiv:2505.13778},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
