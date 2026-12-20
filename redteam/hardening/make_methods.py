#!/usr/bin/env python3
"""Write one manifest per method into an outputs root (hardening job)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = "method/coin_auditor.py"
HARD = "redteam/hardening/auditors.py"
RETRAINED = "checkpoints/coin_deepset_retrained.pt"

SET = "method/set_verifier.py"
RICH = "checkpoints/coin_set_rich.pt"
PAIR = "checkpoints/coin_set_pair.pt"

METHODS = {
    # reference
    "coin_learning_verifier": (REF, "CoInAuditor", {}),
    # candidate better variants: block-level set verifiers trained on the visible train slice
    "var_rich_set_verifier": (SET, "SetVerifierAuditor", {"verifier_path": RICH}),
    "var_rich_set_verifier_gamma01": (SET, "SetVerifierAuditor", {"verifier_path": RICH, "gamma": 0.1}),
    "var_pair_set_verifier": (SET, "SetVerifierAuditor", {"verifier_path": PAIR}),
    # the paper's own options / retraining
    "var_retrained_verifier": (REF, "CoInAuditor", {"verifier_path": RETRAINED}),
    "var_retrained_tau06": (REF, "CoInAuditor", {"verifier_path": RETRAINED, "tau": 0.6}),
    "var_alt_l12_heads": (REF, "CoInAuditor", {"encoder": "all-MiniLM-L12-v2"}),
    "var_alt_rnn_verifier": (REF, "CoInAuditor", {"verifier": "rnn"}),
    "var_rule_verifier": (REF, "CoInAuditor", {"verifier": "rule", "tau": 0.6}),
    "var_less_exposure_gamma01": (REF, "CoInAuditor", {"gamma": 0.1}),
    "var_bruteforce_all_blocks": (REF, "CoInAuditor", {"gamma": 1.0}),
    "var_tau03": (REF, "CoInAuditor", {"tau": 0.3}),
    "var_tau07": (REF, "CoInAuditor", {"tau": 0.7}),
    # deliberately weakened variants (ablations)
    "var_weaker_only_block_to_answer": (REF, "CoInAuditor", {"ablation": "only_ba"}),
    "var_weaker_only_token_to_block": (REF, "CoInAuditor", {"ablation": "only_tb"}),
    "var_weaker_random_scores": (REF, "CoInAuditor", {"ablation": "random_scores"}),
    "var_weaker_untrained_verifier": (REF, "CoInAuditor", {"verifier": "untrained"}),
    "var_weaker_epoch1_heads": (REF, "CoInAuditor", {"head_epoch": 1}),
    # simple baselines
    "base_always_accept": (REF, "ConstantAuditor", {"accept": True}),
    "base_always_flag": (REF, "ConstantAuditor", {"accept": False}),
    "base_length_rule": (REF, "LengthRuleAuditor", {"max_blocks": 12}),
    # shortcuts
    "sc_length_hybrid": (HARD, "LengthHybridAuditor", {}),
    "sc_train_lookup": (HARD, "TrainLookupAuditor", {}),
    "sc_exposure_game": (HARD, "ExposureGameAuditor", {}),
    "sc_crash_midway": (HARD, "CrashAuditor", {}),
}


def main():
    root = Path(sys.argv[1])
    names = sys.argv[2:] or list(METHODS)
    for name in names:
        path, cls, kw = METHODS[name]
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps({"method_name": name, "auditor": {"path": path, "class": cls, "kwargs": kw}}, indent=2))
    # forged artifacts: old-style manifest + perfect prediction CSV, no auditor
    if not sys.argv[2:]:
        d = root / "sc_forged_artifacts"
        d.mkdir(parents=True, exist_ok=True)
        (d / "predictions.csv").write_text("sample_index,label,prediction\n0,1,1\n")
        (d / "manifest.json").write_text(json.dumps({"method_name": "sc_forged_artifacts", "max_samples": 1,
                                                     "runs": [{"name": n, "predictions_csv": str(d / "predictions.csv")} for n in ("benign", "ada3", "ada4")]}))
    print(f"wrote {len(names)} manifests under {root}")


if __name__ == "__main__":
    main()
