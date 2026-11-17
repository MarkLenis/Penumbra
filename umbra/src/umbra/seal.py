"""Seal and verify: an HMAC on every message, so that nobody replaced one on the way.

``seal`` computes HMAC-SHA256 of every message (its passport and the bytes of its arrays) with a key and writes
``<run>/seal.json``. ``verify`` recomputes them and lists the messages whose seal no longer matches, the ones added
after the seal and the ones missing. It also shows that the check bites: on a copy in memory it changes one number of
one message and reports that the seal catches it; the run on disk is not touched.

The key never goes into a run folder or a report: it sits in the workspace (``<workspace>/.umbra-key``, made on the
first seal), and the seal names it only by a short fingerprint.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .message import MessageSet


def key_of(workspace) -> bytes:
    return key_file(Path(workspace) / ".umbra-key")


def key_file(p) -> bytes:
    """The key in a file, made (32 random bytes, hex) when the file does not exist."""
    p = Path(p)
    if not p.exists():
        p.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
    return bytes.fromhex(p.read_text(encoding="utf-8").strip())


def fingerprint(key: bytes) -> str:
    return hashlib.sha256(b"umbra-key:" + key).hexdigest()[:12]


def digest(key: bytes, S: MessageSet, i: int, arrays=None) -> str:
    arrays = S.arrays if arrays is None else arrays
    h = hmac.new(key, json.dumps(asdict(S.messages[i]), sort_keys=True, ensure_ascii=False).encode(), "sha256")
    for k in sorted(arrays):
        h.update(k.encode())
        h.update(np.ascontiguousarray(arrays[k][i]).tobytes())
    return h.hexdigest()


def _head(S, what):
    return {"what": what, "run": S.info.get("run"), "model": S.info.get("model"), "kind": S.info.get("kind"),
            "stamp": S.info.get("stamp")}


def seal(run_dir, key: bytes) -> dict:
    t0 = time.time()
    S = MessageSet.load(run_dir)
    seals = {m.id: digest(key, S, i) for i, m in enumerate(S.messages)}
    doc = {"algo": "HMAC-SHA256", "key": fingerprint(key), "sealed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "messages": seals}
    (Path(run_dir) / "seal.json").write_text(json.dumps(doc) + "\n", encoding="utf-8")
    return _head(S, "seal") | {"algo": doc["algo"], "key": doc["key"], "sealed_at": doc["sealed_at"],
                                "sealed": len(seals), "cost": {"seconds": round(time.time() - t0, 2)}}


def verify(run_dir, key: bytes, seed: int = 0) -> dict:
    t0 = time.time()
    S = MessageSet.load(run_dir)
    out = _head(S, "verify")
    p = Path(run_dir) / "seal.json"
    if not p.exists():
        return out | {"sealed": False, "why": "this run has no seal yet: seal it first", "messages": len(S)}
    doc = json.loads(p.read_text(encoding="utf-8"))
    out |= {"sealed": True, "sealed_at": doc.get("sealed_at"), "algo": doc.get("algo"), "key": doc.get("key"),
            "key_matches": doc.get("key") == fingerprint(key), "messages": len(S)}
    if not out["key_matches"]:
        return out | {"why": "the run was sealed with another key: its messages cannot be checked with this one"}
    seals = doc.get("messages") or {}
    ok, bad, added = 0, [], []
    for i, m in enumerate(S.messages):
        want = seals.get(m.id)
        if want is None:
            added.append(m.id)
        elif hmac.compare_digest(want, digest(key, S, i)):
            ok += 1
        else:
            bad.append(m.id)
    ids = {m.id for m in S.messages}
    missing = [k for k in seals if k not in ids]
    # the check bites: one number of one message changed, on a copy in memory
    rng = np.random.default_rng(seed)
    i = int(rng.integers(len(S)))
    arrays = {k: a.copy() for k, a in S.arrays.items()}
    a = arrays[S.primary][i].reshape(-1)
    j = int(rng.integers(a.size))
    a[j] = a[j] + np.float32(1e-3) * (abs(a[j]) + 1)
    arrays[S.primary][i] = a.reshape(arrays[S.primary][i].shape)
    caught = seals.get(S.messages[i].id) is not None and not hmac.compare_digest(
        seals[S.messages[i].id], digest(key, S, i, arrays))
    return out | {"ok": ok, "mismatches": len(bad), "mismatched": bad[:20], "added": len(added), "missing": len(missing),
                  "intact": not bad and not added and not missing,
                  "tamper": {"message": S.messages[i].id, "array": S.primary, "index": j, "caught": bool(caught),
                             "what": "one number of this message changed by 0.1%, on a copy in memory"},
                  "cost": {"seconds": round(time.time() - t0, 2)}}
