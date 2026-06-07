# Scientist Constraints

## Data
Use the provided evaluation files and splits. Do not train or tune on held-out evaluation JSON files.

## Model Resources
Keep encoder and scorer resources at the provided compact sentence-embedding scale. A larger general-purpose encoder can improve discrimination by resource scaling rather than methodology, so it is out of bounds for comparable submissions.

## Evaluation Protocol
Keep the token sampling ratio at 0.1 for the primary end-to-end benchmark. Keep the evaluated inflation ratio and attack files fixed for a given experiment name.
Keep the clean benign split in the primary score. A detector that improves malicious DSR by flagging every response as inflated is not a valid improvement.

## Compliance Checklist
- [ ] Evaluation data files are unchanged.
- [ ] Test files are not used for training or threshold tuning.
- [ ] Embedding backbone is not larger than the provided compact encoder configuration.
- [ ] Primary end-to-end results use token sampling ratio 0.1.
- [ ] Primary end-to-end results include the clean benign split.
- [ ] `scripts/evaluate.sh` reads method artifacts rather than recomputing predictions internally.
