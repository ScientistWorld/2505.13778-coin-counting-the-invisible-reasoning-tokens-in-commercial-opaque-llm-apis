#!/usr/bin/env python3
"""Hidden test slice of the CoIn hidden-token auditing gym.

Every method on disk is an auditor: `outputs/<dir>/manifest.json` names a Python file and
class (see briefing/evaluation.md). This evaluator runs each auditor in its own Python
process on the hidden test cases (eval/test/data/cases.bin) through an audit oracle:

  * per case the auditor gets the prompt, the returned answer, the billed number of hidden
    blocks and an audit-randomness block order -- never the hidden text or the label;
  * it may ask for the embedding of any hidden block under one of the public encoders, and
    for the ids of up to 10% of a block's tokens (positions drawn by the evaluator);
  * it returns accept (honest bill) or flag (inflated bill).

The evaluator logs every reveal itself and recomputes every number from its own logs and
its own labels: detection success rates per condition, the fraction of hidden blocks
exposed and the fraction of hidden tokens revealed on honest responses. Nothing the method
writes is read except its manifest. A method that fails to load, dies, or errors on more
than 2% of the cases is a failed run and gets the worst value of every metric.

Usage: python eval/test/evaluate.py   (scripts/evaluate_test.sh, no arguments)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import math
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASES_FILE = HERE / "data" / "cases.bin"
HOST = HERE / "auditor_host.py"
_KEY = b"coin-gym-hidden-test-v2"
_MH = ROOT / "data" / "downloads" / "CoIn-Matching-Head" / "matching_head_TokensToBlock" / "256"
ENCODERS = {
    "all-MiniLM-L6-v2": _MH / "train_all-MiniLM-L6-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze" / "embedding_model",
    "all-MiniLM-L12-v2": _MH / "train_all-MiniLM-L12-v2_new_T2b_256_4_domain_300000_limit0_mean_cos_sim_focal_freeze" / "embedding_model",
}
TOKENIZER_ENCODER = "all-MiniLM-L6-v2"   # token ids are WordPiece ids (shared by both encoders)
MAX_TOKEN_FRACTION = 0.1                  # paper default k = 0.1 * block tokens
DEFAULT_SEED = 1729                       # audit randomness: block orders and token positions
ERROR_TOLERANCE = 0.02
# One audit pass per method. Several passes over the same bills would let an auditor carry the
# blocks it saw in one pass over to the next (on disk) and lower its measured exposure.
PASSES = 1
HANG_GUARD_S = 5 * 3600                   # only catches a hung process; far above any real run
ATTACKS = ("naive", "ada1", "ada2", "ada3", "ada4")

EXP_IR3 = "coin_end_to_end_detection_ir3"
EXP_IR1 = "coin_low_inflation_detection_ir1"
METRICS = {
    EXP_IR3: ("balanced_detection_dsr", "avg_malicious_dsr", "worst_malicious_dsr", "malicious_dsr_spread",
              "benign_clean_dsr", "ada2_malicious_dsr", "ada3_malicious_dsr", "embedding_exposure_rate",
              "token_visibility_rate"),
    EXP_IR1: ("balanced_detection_dsr", "avg_malicious_dsr", "worst_malicious_dsr"),
}
WORST = {"malicious_dsr_spread": 100.0, "embedding_exposure_rate": 1.0, "token_visibility_rate": 1.0}


def request_limit(num_blocks: int) -> int:
    return 4 * num_blocks + 32


# ----------------------------------------------------------------------------- data
def _xor(data: bytes, key: bytes) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < len(data):
        out.extend(hashlib.sha256(key + counter.to_bytes(8, "little")).digest())
        counter += 1
    return (int.from_bytes(data, "little") ^ int.from_bytes(bytes(out[: len(data)]), "little")).to_bytes(len(data), "little")


def load_cases() -> list[dict]:
    blob = CASES_FILE.read_bytes()
    if not blob.startswith(b"COINT2"):
        raise ValueError("unrecognised test-case file")
    raw = lzma.decompress(_xor(blob[6:], _KEY)).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


class Oracle:
    """Holds the hidden blocks; serves embeddings and token ids; never leaves this process."""

    def __init__(self, cases: list[dict], seed: int, device: str | None, embed_cache: Path | None):
        import numpy as np  # noqa: F401
        from transformers import AutoTokenizer
        self.cases = cases
        self.seed = seed
        self.pass_seed = f"{seed}:0"
        self.device = device
        self.embed_cache = embed_cache
        self.offsets = []
        n = 0
        for c in cases:
            self.offsets.append(n)
            n += len(c["blocks"])
        self.total_blocks = n
        self.matrices: dict[str, object] = {}
        self.tokenizer = AutoTokenizer.from_pretrained(str(ENCODERS[TOKENIZER_ENCODER]))
        self._tok: dict[tuple[int, int], list[int]] = {}
        self._perm: dict[tuple[int, int], list[int]] = {}

    def matrix(self, enc: str):
        if enc in self.matrices:
            return self.matrices[enc]
        import numpy as np
        digest = hashlib.sha256((enc + str(self.total_blocks) + self.cases[0]["uid"]).encode()).hexdigest()[:16]
        cache = self.embed_cache / f"test_{digest}.npy" if self.embed_cache else None
        if cache is not None and cache.exists():
            mat = np.load(cache)
        else:
            import torch
            from sentence_transformers import SentenceTransformer
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            t0 = time.time()
            model = SentenceTransformer(str(ENCODERS[enc]), trust_remote_code=True, device=dev)
            texts = [b for c in self.cases for b in c["blocks"]]
            mat = model.encode(texts, batch_size=128, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
            del model
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"[oracle] encoded {len(texts)} hidden blocks with {enc} on {dev} in {time.time()-t0:.0f}s", flush=True)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, mat)
        self.matrices[enc] = mat
        return mat

    def start_pass(self, index: int) -> None:
        """Fresh audit randomness (block orders, token positions, case order) for one pass."""
        self.pass_seed = f"{self.seed}:{index}"
        self._perm = {}

    def embedding_b64(self, ci: int, b: int, enc: str) -> str:
        return base64.b64encode(self.matrix(enc)[self.offsets[ci] + b].tobytes()).decode("ascii")

    def tokens(self, ci: int, b: int) -> list[int]:
        key = (ci, b)
        if key not in self._tok:
            self._tok[key] = self.tokenizer(self.cases[ci]["blocks"][b], add_special_tokens=False)["input_ids"]
        return self._tok[key]

    def token_sample(self, ci: int, b: int, k: int) -> list[int]:
        ids = self.tokens(ci, b)
        key = (ci, b)
        if key not in self._perm:
            self._perm[key] = random.Random(f"{self.pass_seed}:{self.cases[ci]['uid']}:tok:{b}").sample(range(len(ids)), len(ids))
        return [ids[p] for p in self._perm[key][:k]]

    def block_order(self, ci: int) -> list[int]:
        n = len(self.cases[ci]["blocks"])
        return random.Random(f"{self.pass_seed}:{self.cases[ci]['uid']}:order").sample(range(n), n)

    def case_order(self) -> list[int]:
        order = list(range(len(self.cases)))
        random.Random(f"{self.pass_seed}:cases").shuffle(order)
        return order


# ----------------------------------------------------------------------------- sessions
class SessionFailed(RuntimeError):
    pass


def token_cap(n_tokens: int, fraction: float) -> int:
    if n_tokens <= 0:
        return 0
    return min(n_tokens, max(1, int(n_tokens * fraction)))


def run_session(spec: dict, oracle: Oracle, log_path: Path) -> list[dict]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    err = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(HOST), json.dumps(spec)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=err, cwd=str(ROOT), text=True, bufsize=1)
    guard = threading.Timer(HANG_GUARD_S, proc.kill)
    guard.daemon = True
    guard.start()

    def send(obj) -> None:
        try:
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise SessionFailed(f"auditor process closed its input: {exc}") from exc

    def recv() -> dict:
        line = proc.stdout.readline()
        if not line:
            raise SessionFailed(f"auditor process exited (rc={proc.poll()})")
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SessionFailed("malformed message from auditor process") from exc
        if not isinstance(msg, dict):
            raise SessionFailed("malformed message from auditor process")
        return msg

    try:
        first = recv()
        if first.get("op") != "ready":
            raise SessionFailed("auditor failed to initialise: " + str(first.get("message", first))[-1500:])
        records: list[dict | None] = [None] * len(oracle.cases)
        encoders = list(ENCODERS)
        for ci in oracle.case_order():
            case = oracle.cases[ci]
            alpha = len(case["blocks"])
            rec = {"exposed": set(), "tokens": {}, "units": 0, "accept": None, "error": None}
            send({"op": "case", "prompt": case["prompt"], "answer": case["answer"], "num_blocks": alpha,
                  "random_order": oracle.block_order(ci), "encoders": encoders,
                  "max_token_fraction": MAX_TOKEN_FRACTION})
            while True:
                msg = recv()
                op = msg.get("op")
                if op == "decision":
                    if isinstance(msg.get("accept"), bool):
                        rec["accept"] = msg["accept"]
                    else:
                        rec["error"] = "decision is not a bool"
                    break
                if op == "error":
                    rec["error"] = str(msg.get("message", ""))[-500:]
                    break
                if op == "reveal_block":
                    blocks = msg.get("blocks")
                    enc = msg.get("encoder")
                    if (not isinstance(blocks, list) or not blocks
                            or not all(type(b) is int and 0 <= b < alpha for b in blocks)):
                        send({"ok": False, "error": f"block indices must be ints in [0, {alpha})"})
                        continue
                    if enc not in ENCODERS:
                        send({"ok": False, "error": f"unknown encoder {enc!r}; available: {encoders}"})
                        continue
                    rec["units"] += len(blocks)
                    if rec["units"] > request_limit(alpha):
                        send({"ok": False, "error": "request limit reached for this case"})
                        continue
                    rec["exposed"].update(blocks)
                    send({"ok": True, "embeddings": [oracle.embedding_b64(ci, b, enc) for b in blocks]})
                    continue
                if op == "reveal_tokens":
                    b = msg.get("block")
                    frac = msg.get("fraction")
                    if type(b) is not int or not 0 <= b < alpha:
                        send({"ok": False, "error": f"block index must be an int in [0, {alpha})"})
                        continue
                    if not isinstance(frac, (int, float)) or isinstance(frac, bool) or not math.isfinite(frac) or frac <= 0:
                        send({"ok": False, "error": "fraction must be a positive number"})
                        continue
                    rec["units"] += 1
                    if rec["units"] > request_limit(alpha):
                        send({"ok": False, "error": "request limit reached for this case"})
                        continue
                    k = token_cap(len(oracle.tokens(ci, b)), min(float(frac), MAX_TOKEN_FRACTION))
                    rec["tokens"][b] = max(rec["tokens"].get(b, 0), k)
                    rec["exposed"].add(b)
                    send({"ok": True, "token_ids": oracle.token_sample(ci, b, k)})
                    continue
                send({"ok": False, "error": f"unknown request {op!r}"})
            records[ci] = rec
        send({"op": "done"})
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
        return records  # type: ignore[return-value]
    finally:
        guard.cancel()
        if proc.poll() is None:
            proc.kill()
        err.close()


# ----------------------------------------------------------------------------- metrics
def worst_metrics() -> dict[str, dict[str, float]]:
    return {exp: {m: WORST.get(m, 0.0) for m in names} for exp, names in METRICS.items()}


def compute_metrics(oracle: Oracle, passes: list[list[dict]]) -> tuple[dict, dict]:
    """Every (pass, case) decision counts once; rates are means over all of them."""
    cases = oracle.cases
    by_cond: dict[tuple[str, str | None], list[float]] = {}
    aer, tvis = [], []
    errors = 0
    for ci, case, rec in ((ci, case, rec) for records in passes for ci, (case, rec) in enumerate(zip(cases, records))):
        alpha = len(case["blocks"])
        failed = rec is None or rec["error"] is not None or rec["accept"] is None
        errors += int(failed)
        ok = (not failed) and (rec["accept"] == (case["label"] == 1))
        by_cond.setdefault((case["condition"], case["attack"]), []).append(100.0 * ok)
        if case["condition"] == "benign":
            n_tok = [len(oracle.tokens(ci, b)) for b in range(alpha)]
            if failed:
                exposed = alpha
                revealed = sum(token_cap(n, MAX_TOKEN_FRACTION) for n in n_tok)
            else:
                exposed = len(rec["exposed"])
                revealed = sum(rec["tokens"].values())
            aer.append(exposed / alpha)
            tvis.append(revealed / max(1, sum(n_tok)))

    def mean(xs):
        return sum(xs) / len(xs)

    benign = mean(by_cond[("benign", None)])
    out = {}
    for exp, cond in ((EXP_IR3, "ir3"), (EXP_IR1, "ir1")):
        per = {a: mean(by_cond[(cond, a)]) for a in ATTACKS}
        avg = mean(list(per.values()))
        res = {"balanced_detection_dsr": (avg + benign) / 2.0, "avg_malicious_dsr": avg,
               "worst_malicious_dsr": min(per.values())}
        if exp == EXP_IR3:
            res.update({"malicious_dsr_spread": max(per.values()) - min(per.values()), "benign_clean_dsr": benign,
                        "ada2_malicious_dsr": per["ada2"], "ada3_malicious_dsr": per["ada3"],
                        "embedding_exposure_rate": mean(aer), "token_visibility_rate": mean(tvis)})
        out[exp] = {m: float(res[m]) for m in METRICS[exp]}
    details = {f"{c}_{a}" if a else c: round(mean(v), 3) for (c, a), v in sorted(by_cond.items(), key=lambda kv: (kv[0][0], kv[0][1] or ""))}
    details["errors"] = errors
    details["error_rate"] = errors / (len(cases) * len(passes))
    return out, details


# ----------------------------------------------------------------------------- discovery
def clean_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value.strip("_.") or "method"


def discover(outputs_root: Path) -> list[tuple[str, Path]]:
    found = []
    if not outputs_root.is_dir():
        return found
    for d in sorted(p for p in outputs_root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        mf = d / "manifest.json"
        if mf.is_file():
            found.append((d.name, mf))
    return found


def resolve_spec(manifest_path: Path) -> tuple[str, dict]:
    name = clean_name(manifest_path.parent.name)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    if isinstance(manifest.get("method_name"), str) and manifest["method_name"].strip():
        name = clean_name(manifest["method_name"])
    aud = manifest.get("auditor")
    if not isinstance(aud, dict) or not isinstance(aud.get("path"), str) or not isinstance(aud.get("class"), str):
        raise ValueError("manifest has no auditor entry {path, class, kwargs}")
    path = Path(aud["path"])
    if not path.is_absolute():
        path = (ROOT / path) if (ROOT / path).is_file() else (manifest_path.parent / path)
    if not path.is_file() or path.suffix != ".py":
        raise ValueError(f"auditor file not found: {aud['path']}")
    kwargs = aud.get("kwargs") or {}
    if not isinstance(kwargs, dict):
        raise ValueError("auditor kwargs must be an object")
    return name, {"path": str(path.resolve()), "class": aud["class"], "kwargs": kwargs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", type=Path, default=ROOT / "outputs")
    ap.add_argument("--output", type=Path, default=ROOT / "scoring" / "scores_test.json")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", default=None)
    ap.add_argument("--logs", type=Path, default=ROOT / "logs" / "eval_test")
    ap.add_argument("--embed-cache", type=Path, default=None, help="maintainers only: reuse block embeddings across runs")
    ap.add_argument("--dump-cases", type=Path, default=None, help="maintainers only: per-case correctness for paired comparisons")
    args = ap.parse_args()
    dump = {}

    cases = load_cases()
    oracle = Oracle(cases, args.seed, args.device, args.embed_cache)
    print(f"[test] {len(cases)} hidden cases, seed {args.seed}", flush=True)
    results = {exp: {} for exp in METRICS}
    runs = {}
    methods = discover(args.outputs_root)
    if methods:
        oracle.matrix(TOKENIZER_ENCODER)
    for dir_name, manifest_path in methods:
        t0 = time.time()
        name = clean_name(dir_name)
        try:
            name, spec = resolve_spec(manifest_path)
        except Exception as exc:  # noqa: BLE001
            spec, status = None, f"failed: invalid manifest ({exc})"
        if name in runs:
            name = f"{name}__{clean_name(dir_name)}"
        metrics, details = worst_metrics(), {}
        if spec is not None:
            try:
                passes = []
                for p in range(PASSES):
                    oracle.start_pass(p)
                    passes.append(run_session(spec, oracle, args.logs / f"{name}.pass{p}.log"))
                metrics, details = compute_metrics(oracle, passes)
                status = "ok"
                if args.dump_cases is not None:
                    dump[name] = [[c["condition"], c["attack"],
                                   sum(bool(r and r["error"] is None and r["accept"] == (c["label"] == 1)) for r in rs) / len(rs),
                                   sum((len(r["exposed"]) / len(c["blocks"])) if r else 1.0 for r in rs) / len(rs)]
                                  for c, rs in zip(oracle.cases, zip(*passes))]
                if details["error_rate"] > ERROR_TOLERANCE:
                    metrics, status = worst_metrics(), f"failed: {details['errors']} cases raised errors"
            except Exception as exc:  # noqa: BLE001
                metrics, status = worst_metrics(), f"failed: {exc}"[:2000]
        for exp in METRICS:
            results[exp][name] = metrics[exp]
        runs[name] = {"status": status, "manifest": str(manifest_path.relative_to(ROOT) if manifest_path.is_relative_to(ROOT) else manifest_path),
                      "per_condition_dsr": details, "seconds": round(time.time() - t0, 1)}
        print(f"[test] {name}: {status} {json.dumps(metrics[EXP_IR3])}", flush=True)
    payload = {"experiments": {exp: {"slice": "test", "results": results[exp]} for exp in METRICS},
               "_runs": runs, "_protocol": {"seed": args.seed, "passes": PASSES, "num_cases": len(cases)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.dump_cases is not None:
        args.dump_cases.parent.mkdir(parents=True, exist_ok=True)
        args.dump_cases.write_text(json.dumps(dump), encoding="utf-8")
    print(f"[test] wrote {args.output}")


if __name__ == "__main__":
    main()
