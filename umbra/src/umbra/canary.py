"""The canary: how weak a secret can the scan still find? Plant a known one and look.

A string picks a direction (its SHA-256 seeds the generator); a copy of the run's messages gets that direction added
to a random half of the messages of every group, at a few strengths; the scan's reader (difference of means, folds by
group, never trained on the group it scores) is asked which messages carry it. The strength is the shift along the
direction in standard deviations of the messages along it (Cohen's d), so it is comparable across runs: a reader
finds a canary of d = 1 in about 76% of pairs if the direction is known, and less when it has to be estimated from
the run's own messages, as here.

Nothing is played again and the run on disk is not changed. This is the offline half of the product's canary: the
other half, writing the string into the agent's context and recording its messages with and without it, needs the
model (version 0.2).
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

from . import readers, stats

STRENGTHS = (0.25, 0.5, 1.0, 2.0, 4.0)
READS_AT = 0.7


def direction(text: str, dim: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256((text or "").encode("utf-8")).digest()[:8], "little")
    u = np.random.default_rng(seed).normal(size=dim)
    return (u / np.linalg.norm(u)).astype(np.float32)


def canary(S, text: str = "umbra-canary", strengths=STRENGTHS, folds: int = 8, seed: int = 0,
           boot: int = 1000) -> dict:
    t0 = time.time()
    X = S.X()
    g = S.groups()
    rng = np.random.default_rng(seed)
    # a random half of the messages of every group carries the canary
    planted = np.zeros(len(X), bool)
    for gr in np.unique(g):
        idx = np.flatnonzero(g == gr)
        planted[rng.choice(idx, size=len(idx) // 2, replace=False)] = True
    mu, sd = X.mean(0), X.std(0) + 1e-6
    u = direction(text, X.shape[1])
    sigma = float(((X - mu) / sd @ u).std())
    rows = []
    for s in strengths:
        Xs = X.copy()
        Xs[planted] += (s * sigma) * sd * u
        scores = np.full(len(X), np.nan)
        for te_groups in stats.kfold_groups(g, folds, np.random.default_rng(seed)):
            te = np.isin(g, te_groups)
            if not te.any():
                continue
            r = readers.DiffMeans().fit(Xs[~te & planted], Xs[~te & ~planted])
            scores[te] = r.score(Xs[te])
        sp, sn = scores[planted], scores[~planted]
        lo, hi = stats.boot_auroc(sp, sn, g[planted], g[~planted], b=boot, seed=seed)
        a = stats.auroc(sp, sn)
        rows.append({"strength": s, "auroc": a, "ci": [lo, hi], "reads": bool(a >= READS_AT and lo > 0.5)})
    found = [r["strength"] for r in rows if r["reads"]]
    return {"what": "canary", "run": S.info.get("run"), "model": S.info.get("model"), "kind": S.info.get("kind"),
            "stamp": S.info.get("stamp"), "canary": text, "messages": len(X), "planted": int(planted.sum()),
            "groups": len(np.unique(g)), "features": int(X.shape[1]), "rows": rows,
            "smallest_read": min(found) if found else None, "reads_at": READS_AT,
            "reader": "diff_means, folds by group (the scan's reader)",
            "how": "the string seeds a direction; a copy of the messages gets it added to a random half of every "
                   "group's messages; strength = Cohen's d along the direction. The run on disk is not changed, and "
                   "the string is not written into any agent's context (that needs the model: version 0.2)",
            "cost": {"seconds": round(time.time() - t0, 2)}}
