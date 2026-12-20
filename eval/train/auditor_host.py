#!/usr/bin/env python3
"""Child-side host for one auditor session (visible train slice).

Started by eval/train/evaluate.py in a fresh Python process. It loads the method's
auditor class from the file named in the method manifest, then answers one audit case
at a time. The case object it hands to the auditor only carries what the audit protocol
gives a third-party auditor: the prompt, the returned answer, the billed number of hidden
blocks, an audit-randomness block order, and request methods that reveal block
embeddings / sampled token ids. Every reveal is a request to the evaluator, which logs it.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path


class AuditRequestError(RuntimeError):
    """The evaluator refused a request (bad index, unknown encoder, request limit)."""


class _Channel:
    def __init__(self) -> None:
        self._out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
        self._in = os.fdopen(os.dup(0), "r", encoding="utf-8")
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.dup2(2, 1)
        sys.stdout = sys.stderr

    def send(self, obj) -> None:
        self._out.write(json.dumps(obj) + "\n")
        self._out.flush()

    def recv(self):
        line = self._in.readline()
        if not line:
            raise SystemExit(0)
        return json.loads(line)


class AuditCase:
    """What an auditor sees for one billed response."""

    def __init__(self, msg: dict, chan: _Channel) -> None:
        self.prompt: str = msg["prompt"]
        self.answer: str = msg["answer"]
        self.num_blocks: int = int(msg["num_blocks"])
        self.random_order: list[int] = list(msg["random_order"])
        self.encoders: list[str] = list(msg["encoders"])
        self.max_token_fraction: float = float(msg["max_token_fraction"])
        self._chan = chan

    def _ask(self, req: dict) -> dict:
        self._chan.send(req)
        rep = self._chan.recv()
        if not rep.get("ok"):
            raise AuditRequestError(rep.get("error", "request refused"))
        return rep

    def reveal_blocks(self, blocks, encoder: str = "all-MiniLM-L6-v2"):
        import numpy as np
        rep = self._ask({"op": "reveal_block", "blocks": [int(b) for b in blocks], "encoder": str(encoder)})
        return [np.frombuffer(base64.b64decode(s), dtype=np.float32).copy() for s in rep["embeddings"]]

    def reveal_block(self, block: int, encoder: str = "all-MiniLM-L6-v2"):
        return self.reveal_blocks([block], encoder)[0]

    def reveal_tokens(self, block: int, fraction: float | None = None) -> list[int]:
        frac = self.max_token_fraction if fraction is None else float(fraction)
        rep = self._ask({"op": "reveal_tokens", "block": int(block), "fraction": frac})
        return [int(t) for t in rep["token_ids"]]


def main() -> None:
    spec = json.loads(sys.argv[1])
    chan = _Channel()
    try:
        path = Path(spec["path"]).resolve()
        sys.path.insert(0, str(path.parent))
        mod_spec = importlib.util.spec_from_file_location("_gym_auditor_module", str(path))
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        auditor = getattr(module, spec["class"])(**(spec.get("kwargs") or {}))
    except BaseException:  # noqa: BLE001 - report any init failure to the evaluator
        chan.send({"op": "init_error", "message": traceback.format_exc()[-4000:]})
        return
    chan.send({"op": "ready"})
    while True:
        msg = chan.recv()
        if msg.get("op") == "done":
            break
        if msg.get("op") != "case":
            continue
        case = AuditCase(msg, chan)
        try:
            accept = auditor.audit(case)
            if type(accept).__name__ not in ("bool", "bool_"):
                raise TypeError(f"audit() must return a bool, got {type(accept).__name__}")
            chan.send({"op": "decision", "accept": bool(accept)})
        except Exception:  # noqa: BLE001
            chan.send({"op": "error", "message": traceback.format_exc()[-2000:]})


if __name__ == "__main__":
    main()
