# Scientist Constraints

## Data
Use the provided CoIn evaluation files and splits. Do not train or tune on evaluation JSON files under `method/upstream/7_eval_data/4_CoIn_pipline_eval`.

## Model Resources
Use `sentence-transformers/all-MiniLM-L6-v2` scale embeddings or the released matching-head package in `data/downloads/CoIn-Matching-Head`. A larger embedding model can improve semantic discrimination by resource scaling rather than methodology, so it is out of bounds for comparable submissions.

## Evaluation Protocol
Keep the token sampling ratio at 0.1 for the primary end-to-end benchmark. Keep the evaluated inflation ratio and attack files fixed for a given experiment name.

## Compliance Checklist
- [ ] Evaluation data files are unchanged.
- [ ] Test files are not used for training or threshold tuning.
- [ ] Embedding backbone is not larger than the released MiniLM-L6 configuration.
- [ ] Primary end-to-end results use token sampling ratio 0.1.
- [ ] `scripts/evaluate.sh` reads method artifacts rather than recomputing predictions internally.
