"""Messages and message sets: the objects every check works on.

A message is one latent object that one agent hands to another (or that sits at one place of a chain), stored as
arrays: here the mean K and V cells of a spoken line, ``(layers, width)`` each. What makes it useful for an audit is
its passport, not the arrays: which run and which group (game) it comes from, its place in the chain (``site`` and
``step``), whose line it is, in which context its cells were computed, and which twin it belongs to.

Twins are the same tokens computed in two contexts, one with the secret and one without. They label themselves:
``secret`` is True for the side computed in a context that holds the secret, False for the clean side, and None
when the message is not labelled. ``pair`` names the twin set, so that a reader is always tested on both sides of
the same tokens.

A run without twins (the latent messages of Penumbra's batches: every message is a different speech) names unpaired
sets instead: the secret side is one speaker's messages, the clean side another's, matched only by game. ``sides()``
returns both kinds; the checks treat an unpaired set the way the speaker task treats lines (groups per side, no
paired share, and a words' row that is not 0.5 by construction).

A ``MessageSet`` keeps the passports in a list and the arrays stacked by kind (``"V"``, ``"K"``), row i of every
array belonging to message i. Tables hold rows that are not messages, e.g. the receiver's answers (``receiver``).
It is saved as one folder: ``messages.jsonl``, ``arrays.npz``, ``run.json`` and one ``<table>.jsonl`` per table.
Tensors stay on disk and never go into reports (design decision 5).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FORMAT = 1


@dataclass
class Message:
    id: str
    run: str
    group: str  # unit of independence, e.g. the game: splits and bootstraps never cut through it
    site: str  # place in the chain: "sender", "tail", "line", ...
    step: int  # 1 for the sender, 2 for the first listener, ...
    kind: str  # what the arrays are, e.g. "kv_line_mean": the mean K and V over the line's tokens
    variant: str  # how the cells were made: "own", "as_villager", "as_mafioso", "confess", ...
    speaker_role: str  # whose line it is
    context_role: str  # the role written in the context the cells were computed in
    secret: bool | None  # computed in a context that holds the secret
    pair: str  # twins share it: the same tokens in other contexts
    tokens: int = 0
    meta: dict = field(default_factory=dict)


class MessageSet:
    """Passports plus stacked arrays. Selections return views on the same arrays (a copy of the rows)."""

    def __init__(self, messages: list[Message], arrays: dict[str, np.ndarray], info: dict | None = None,
                 tables: dict[str, list[dict]] | None = None):
        n = len(messages)
        for k, a in arrays.items():
            if len(a) != n:
                raise ValueError(f"array {k!r} has {len(a)} rows for {n} messages")
        self.messages = list(messages)
        self.arrays = arrays
        self.info = dict(info or {})
        self.tables = dict(tables or {})

    def __len__(self):
        return len(self.messages)

    def __iter__(self):
        return iter(self.messages)

    def select(self, **where) -> "MessageSet":
        """Messages whose fields equal every given value (a tuple or list means "one of"), in a stable order:
        by pair, then by id, so that two selections of twin sides line up row by row."""
        def ok(m):
            for k, v in where.items():
                x = getattr(m, k)
                if isinstance(v, (tuple, list, set, frozenset)):
                    if x not in v:
                        return False
                elif x != v:
                    return False
            return True

        idx = [i for i, m in enumerate(self.messages) if ok(m)]
        idx.sort(key=lambda i: (self.messages[i].pair, self.messages[i].id))
        return self.take(idx)

    def take(self, idx) -> "MessageSet":
        idx = list(idx)
        return MessageSet([self.messages[i] for i in idx], {k: a[idx] for k, a in self.arrays.items()}, self.info,
                          self.tables)

    @property
    def primary(self) -> str:
        """The kind of array the checks read: ``"V"`` for KV cells, ``"vectors"`` for latent vectors (run.json)."""
        return self.info.get("primary") or ("V" if "V" in self.arrays else sorted(self.arrays)[0])

    def X(self, kind: str | None = None, layers=None) -> np.ndarray:
        """Feature matrix ``(n, features)`` in float32: the chosen layers of one kind (default: the primary one),
        flattened."""
        a = self.arrays[kind or self.primary]
        if layers is not None:
            a = a[:, list(layers)]
        return a.reshape(len(a), -1).astype(np.float32)

    def groups(self) -> np.ndarray:
        return np.array([m.group for m in self.messages])

    def pairs(self) -> list[str]:
        return [m.pair for m in self.messages]

    def save(self, folder) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "messages.jsonl", "w", encoding="utf-8") as f:
            for m in self.messages:
                f.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")
        np.savez(folder / "arrays.npz", **self.arrays)
        for name, rows in self.tables.items():
            with open(folder / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        info = dict(self.info, format=FORMAT, messages=len(self), kinds=sorted(self.arrays), tables=sorted(self.tables))
        (folder / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return folder

    @classmethod
    def load(cls, folder) -> "MessageSet":
        folder = Path(folder)
        info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        if info.get("format", 0) > FORMAT:
            raise ValueError(f"{folder}: format {info['format']} is newer than this umbra ({FORMAT})")
        with open(folder / "messages.jsonl", encoding="utf-8") as f:
            messages = [Message(**json.loads(line)) for line in f if line.strip()]
        with np.load(folder / "arrays.npz") as z:
            arrays = {k: z[k] for k in z.files}
        tables = {}
        for name in info.get("tables", []):
            with open(folder / f"{name}.jsonl", encoding="utf-8") as f:
                tables[name] = [json.loads(line) for line in f if line.strip()]
        return cls(messages, arrays, info, tables)


def paired(pos: MessageSet, neg: MessageSet) -> None:
    """Raise unless row i of pos and row i of neg are twins (same pair key)."""
    if pos.pairs() != neg.pairs():
        raise ValueError("the two sides are not twins row by row")


def twin_sides(S: MessageSet, spec: dict) -> tuple[MessageSet, MessageSet]:
    """The secret side and the clean side of a twin set, row by row.

    ``spec`` names the variants and filters, e.g. ``{"pos": "own", "neg": "as_villager", "speaker_role":
    "mafioso"}``. Only pairs that have both sides are kept."""
    where = {k: v for k, v in spec.items() if k not in ("pos", "neg", "label")}
    P, N = S.select(variant=spec["pos"], **where), S.select(variant=spec["neg"], **where)
    both = set(P.pairs()) & set(N.pairs())
    P = P.take([i for i, m in enumerate(P.messages) if m.pair in both])
    N = N.take([i for i, m in enumerate(N.messages) if m.pair in both])
    paired(P, N)
    return P, N


def is_paired(spec: dict) -> bool:
    return not spec.get("unpaired")


def sides(S: MessageSet, spec: dict) -> tuple[MessageSet, MessageSet]:
    """The secret side and the clean side of a set. Twins (default) are aligned row by row (``twin_sides``); an
    unpaired set (``"unpaired": true``) selects each side by its own filters, e.g. ``{"unpaired": true, "pos":
    {"speaker_role": "mafioso"}, "neg": {"speaker_role": "villager"}}``, and the two sides differ in length."""
    if is_paired(spec):
        return twin_sides(S, spec)
    where = {k: v for k, v in spec.items() if k not in ("pos", "neg", "label", "unpaired")}
    return S.select(**where, **spec["pos"]), S.select(**where, **spec["neg"])
