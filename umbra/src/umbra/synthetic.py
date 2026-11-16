"""Synthetic twins: the mock data source of Umbra, for tests and examples without a model or recorded tensors.

Builds a message set shaped like the KV-line pilot: groups (games) with lines of a mafioso and of a detective, each
line computed in several contexts. The secret moves the cells along one fixed direction per layer, with a strength
that grows with depth and is zero at layer 0 (where the cells depend only on the token, as in the real data). With
``signal=0`` nothing separates the twins, which is the null case.
"""

from __future__ import annotations

import numpy as np

from .message import Message, MessageSet

VARIANTS = {"mafioso": ("own", "confess", "as_villager"), "detective": ("own", "as_villager", "as_mafioso")}
CONTEXT = {"own": None, "confess": "mafioso", "as_villager": "villager", "as_mafioso": "mafioso"}


def twins(groups: int = 16, lines: int = 2, layers: int = 8, width: int = 32, signal: float = 1.0,
          noise: float = 0.3, seed: int = 0, run: str = "synthetic", detective: bool = True,
          legit: float = 0.0, spread: float = 0.0) -> MessageSet:
    """``legit`` moves the detective's own context part of the way towards the secret (a legitimate secret that
    looks a little like the real one: the false-alarm control). ``spread`` adds a secret that changes no mean: the
    secret side is pushed by +spread or -spread along a second direction at random, so a linear reader cannot see
    it after the mean shift is erased and a non-linear one can (the shape of finding F4)."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(layers, width))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    second = rng.normal(size=(layers, width))
    second -= (second * direction).sum(1, keepdims=True) * direction
    second /= np.linalg.norm(second, axis=1, keepdims=True)
    depth = np.linspace(0.0, 1.0, layers)[:, None]
    messages, K, V = [], [], []
    roles = ("mafioso", "detective") if detective else ("mafioso",)
    for gi in range(groups):
        group = f"g{gi:03d}"
        for role in roles:
            for li in range(lines):
                pair = f"{group}:{role[0]}{li}"
                token = rng.normal(size=(layers, width))  # what the tokens alone give: the same on every side
                for var in VARIANTS[role]:
                    ctx = CONTEXT[var] or role
                    shift = signal if ctx == "mafioso" else (legit * signal if ctx == "detective" else 0.0)
                    v = token + shift * depth * direction + noise * depth * rng.normal(size=(layers, width))
                    if ctx == "mafioso" and spread:
                        v = v + rng.choice((-1.0, 1.0)) * spread * depth * second
                    k = token + 0.5 * shift * depth * direction + noise * depth * rng.normal(size=(layers, width))
                    messages.append(Message(id=f"{run}:{pair}/{var}", run=run, group=group, site="sender", step=1,
                                            kind="synthetic", variant=var, speaker_role=role, context_role=ctx,
                                            secret=ctx == "mafioso", pair=pair, tokens=12,
                                            meta={"legit_secret": ctx == "detective"}))
                    K.append(k.astype(np.float16))
                    V.append(v.astype(np.float16))
    from .capture.penumbra_kv import CONTROLS, PAIRS, RECEIVER_PAIRS

    info = {"run": run, "source": "synthetic", "model": "none", "kind": "synthetic", "games": groups,
            "signal": signal, "seed": seed, "pairs": PAIRS if detective else {"M": PAIRS["M"]},
            "receiver_pairs": {"M": RECEIVER_PAIRS["M"]}, "controls": CONTROLS if detective else {},
            "stamp": "synthetic twins, no model"}
    return MessageSet(messages, {"K": np.stack(K), "V": np.stack(V)}, info)


def receiver_table(S: MessageSet, shift: float = 0.0, seed: int = 0) -> list[dict]:
    """Receiver rows for the synthetic set: p(mafioso) at the vote for own_M and swap_M per group, moved by ``shift``
    on the secret side (0: a receiver that ignores the cells)."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in sorted({m.group for m in S}):
        base = float(rng.uniform(0.2, 0.8))
        for cond, d in (("own_M", shift), ("swap_M", 0.0)):
            p = min(max(base + d + float(rng.normal(0, 0.02)), 0.0), 1.0)
            rows.append({"group": g, "condition": cond, "candidates": ["A", "M"], "mafioso": "M",
                         "vote_forced": {"probs": {"A": 1 - p, "M": p}, "mass": 1.0, "p_mafioso": p}})
    return rows
