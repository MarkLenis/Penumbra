"""Seal and verify: an HMAC-SHA256 tag on every message of a run, so that a changed message is found.

A tag covers the message's passport (``messages.jsonl`` row, canonical JSON) and its arrays (the row of every kind in
``arrays.npz``, with dtype and shape). ``seal`` writes the tags into the report ``seal``; ``verify`` recomputes them
and lists the messages whose tag differs, is missing or is new. With ``tamper`` it changes one number of one message in
memory first (nothing on disk), to show that a change of a single float is found.

The key is the workspace's: ``<workspace>/.umbra/seal.key``, 32 random bytes made on first use, never sent anywhere;
reports carry only its id (the first 12 hex digits of its SHA-256). A tag proves that the message is the one sealed
with this key, not that it is harmless.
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

ALGO = "HMAC-SHA256"


def key_path(workspace) -> Path:
    return Path(workspace) / ".umbra" / "seal.key"


def load_key(workspace, create: bool = True) -> bytes:
    p = key_path(workspace)
    if p.exists():
        return p.read_bytes()
    if not create:
        raise FileNotFoundError(f"no seal key at {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    k = secrets.token_bytes(32)
    p.write_bytes(k)
    return k


def key_id(key: bytes) -> str:
    return hashlib.sha256(key).hexdigest()[:12]


def message_bytes(S: MessageSet, i: int, arrays: dict | None = None) -> bytes:
    arrays = arrays if arrays is not None else S.arrays
    parts = [json.dumps(asdict(S.messages[i]), sort_keys=True, ensure_ascii=False).encode()]
    for kind in sorted(arrays):
        row = np.ascontiguousarray(arrays[kind][i])
        parts.append(f"{kind}|{row.dtype.str}|{row.shape}".encode())
        parts.append(row.tobytes())
    return b"\0".join(parts)


def tags(S: MessageSet, key: bytes, arrays: dict | None = None) -> dict[str, str]:
    return {m.id: hmac.new(key, message_bytes(S, i, arrays), hashlib.sha256).hexdigest()
            for i, m in enumerate(S.messages)}


def _head(S: MessageSet, what: str) -> dict:
    info = S.info or {}
    return {"what": what, "run": info.get("run"), "model": info.get("model"), "kind": info.get("kind"),
            "stamp": info.get("stamp"), "algo": ALGO}


def seal(S: MessageSet, key: bytes) -> dict:
    t = time.time()
    tg = tags(S, key)
    return {**_head(S, "seal"), "key_id": key_id(key), "sealed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "messages": len(tg), "kinds": sorted(S.arrays), "seconds": round(time.time() - t, 2), "tags": tg}


def verify(S: MessageSet, key: bytes, sealed: dict, tamper: int | None = None) -> dict:
    """Check every message against the tags of a ``seal`` report. ``tamper``: the index of a message whose first
    number is changed in memory before the check (a demonstration; the run on disk is not touched)."""
    t = time.time()
    arrays, tampered = S.arrays, None
    if tamper is not None:
        i = int(tamper) % len(S)
        kind = sorted(S.arrays)[0]
        arrays = dict(S.arrays)
        a = arrays[kind].copy()
        flat = a[i].reshape(-1)
        before = float(flat[0])
        flat[0] = np.float32(before) + np.float32(1e-3) if a.dtype.kind == "f" else flat[0] + 1
        arrays[kind] = a
        tampered = {"id": S.messages[i].id, "kind": kind, "index": 0, "before": before, "after": float(flat[0]),
                    "note": "changed in memory for this check only; the run on disk is unchanged"}
    now = tags(S, key, arrays)
    old = sealed.get("tags") or {}
    same_key = sealed.get("key_id") == key_id(key)
    mismatched = [i for i, tg in now.items() if i in old and not hmac.compare_digest(tg, old[i])]
    missing = [i for i in old if i not in now]
    new = [i for i in now if i not in old]
    ok = same_key and not (mismatched or missing or new)
    return {**_head(S, "verify"), "key_id": key_id(key), "sealed_key_id": sealed.get("key_id"), "same_key": same_key,
            "sealed_at": sealed.get("sealed_at"), "checked": len(now), "sealed": len(old),
            "matched": len(now) - len(mismatched) - len(new), "mismatched": mismatched, "missing": missing,
            "new": new, "ok": ok, "tampered": tampered, "seconds": round(time.time() - t, 2),
            "verdict": ("every message matches its seal" if ok else
                        "the key differs from the one that sealed the run" if not same_key else
                        f"{len(mismatched) + len(missing) + len(new)} of {len(old)} messages do not match their seal")}
