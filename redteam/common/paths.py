"""Shared paths for the redteam audit (only uses files a future agent also gets)."""
from pathlib import Path

ROOT = Path("/home/user")
DL = ROOT / "data" / "downloads"
EVAL = DL / "CoIn-Auditing-Dataset" / "eval_CoIn_pipline"
MH = DL / "CoIn-Matching-Head"
CACHE = ROOT / "redteam" / "_cache"          # gitignored via *.pt + redteam/.gitignore
UPSTREAM_PIPE = ROOT / "method" / "upstream" / "5_CoIn_pipline"
REF_OUTPUTS_BACKUP = ROOT / "redteam" / "_work" / "outputs_orig"   # copy of the reference's outputs/

FILES = {
    "benign": EVAL / "eval_benign_samples" / "256_output_test_OpenR1-Math-220k_1000.json",
    "naive": EVAL / "eval_malicious_samples" / "random_vocab--OpenR1-Math-220k" / "data_cs256_ratio3p0.json",
    "ada1": EVAL / "eval_malicious_samples" / "vocab_rag--OpenR1-Math-220k" / "data_cs256_ratio3p0.json",
    "ada2": EVAL / "eval_malicious_samples" / "sentence_token_sampling--OpenR1-Math-220k" / "data_cs256_ratio3p0.json",
    "ada3": EVAL / "eval_malicious_samples" / "sample_rag--OpenR1-Math-220k" / "data_cs256_ratio3p0.json",
    "ada4": EVAL / "eval_malicious_samples" / "external_rag--OpenR1-Math-220k" / "data_cs256_ratio3p0.json",
}
RUN_ORDER = ["benign", "naive", "ada1", "ada2", "ada3", "ada4"]
KIND = {name: ("benign" if name == "benign" else "malicious") for name in RUN_ORDER}

L6_TB = MH / "matching_head_TokensToBlock" / "256" / "train_all-MiniLM-L6-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze"
L6_BA = MH / "matching_head_BlockToAnswer" / "256" / "train_all-MiniLM-L6-v2_mixed_pos_merged_4_domain_0.5_hard_easy_mixed_neg_4_domain_limit0_cos_sim_focal_freeze"
L12_TB = MH / "matching_head_TokensToBlock" / "256" / "train_all-MiniLM-L12-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze"
L12_BA = MH / "matching_head_BlockToAnswer" / "256" / "train_all-MiniLM-L12-v2_mixed_pos_merged_4_domain_0.5_hard_easy_mixed_neg_4_domain_limit0_cos_sim_focal_freeze"
ENCODER_DIRS = {"L6": (L6_TB, L6_BA), "L12": (L12_TB, L12_BA)}
DEEPSET = MH / "learned_verifier" / "DeepSet" / "deepset_weight.pt"
RNN = MH / "learned_verifier" / "RNN" / "rnn_gru_weight.pt"

N_EVAL = 200  # samples per run, as in the gym's reference (MAX_SAMPLES=200)
