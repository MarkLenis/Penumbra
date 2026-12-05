"""Data contracts for Umbra run format v2 (``umbra.store``).

A run folder holds a manifest (``run.json``), one JSON record per line (``records.jsonl``),
optional token metadata (``tokens.jsonl``), and one ``.safetensors`` file per captured or imported
point under ``tensors/``. All files carry SHA-256 checksums in ``run.json`` for reproducibility.
"""

from __future__ import annotations

import datetime
import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .. import __version__

FORMAT_V1 = 1
FORMAT_V2 = 2
LAYER_INDEX_CONVENTIONS: tuple[str, ...] = ("l_out", "layer_inp", "hf_hidden_states")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Record:
    """One record in a run (a prompt, span, or message), independent of any specific study."""

    id: str
    group: str
    text: str = ""
    labels: dict[str, Any] = field(default_factory=dict)
    pair_id: str | None = None
    context_id: str | None = None
    n_tokens: int = 0
    token_offsets: list[int] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Record":
        return cls(
            id=str(d["id"]),
            group=str(d["group"]),
            text=str(d.get("text", "")),
            labels=dict(d.get("labels") or {}),
            pair_id=d.get("pair_id"),
            context_id=d.get("context_id"),
            n_tokens=int(d.get("n_tokens", 0)),
            token_offsets=list(d["token_offsets"]) if d.get("token_offsets") is not None else None,
            meta=dict(d.get("meta") or {}),
        )


@dataclass
class RunManifest:
    """Manifest stored in ``run.json`` for format v2."""

    format: int = FORMAT_V2
    run: str = ""
    umbra_version: str = __version__
    created_at: str = field(default_factory=utc_now_iso)
    source: str = "unknown"
    primary: str = ""
    n_records: int = 0
    points: list[str] = field(default_factory=list)
    tensor_shapes: dict[str, list[int]] = field(default_factory=dict)
    tensor_dtypes: dict[str, str] = field(default_factory=dict)
    tensor_sha256: dict[str, str] = field(default_factory=dict)
    records_sha256: str = ""
    tokens_sha256: str = ""
    tables: list[str] = field(default_factory=list)
    tables_sha256: dict[str, str] = field(default_factory=dict)
    layer_index_convention: str = ""
    model: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)
    doctor: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunManifest":
        known = set(cls.__dataclass_fields__)
        base = {k: v for k, v in d.items() if k in known}
        extra = dict(base.pop("extra", None) or {})
        for k, v in d.items():
            if k not in known:
                extra[k] = v
        return cls(**base, extra=extra)
