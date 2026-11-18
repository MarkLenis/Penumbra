"""Statistics shared by every check: AUROC, splits by group, intervals over groups.

The unit of independence is the group (a game in Penumbra's data): lines of one game share a context, so a reader
is always trained and tested on different groups, and intervals resample groups, not messages. Ported from
``penumbra/analysis/kv_line.py`` (``boot_interval``) and the scratch scripts in ``umbra/sources/kv_reader/``.
"""

from __future__ import annotations

import numpy as np

BOOT = 2000


def auroc(pos, neg) -> float:
    """Probability that a random positive scores above a random negative; ties count one half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.r_[pos, neg]
    order = s.argsort(kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    # average ranks over ties
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def balanced_accuracy(pos, neg, threshold=0.0) -> float:
    """Mean of the hit rate on positives (score > threshold) and the correct-rejection rate on negatives."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(((pos > threshold).mean() + (neg <= threshold).mean()) / 2)


def paired_share(pos, neg) -> float:
    """Share of twin pairs whose secret side scores higher (row i of pos against row i of neg)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos > neg).mean())


def group_splits(groups, n_train: int, reps: int, rng) -> list[tuple[np.ndarray, np.ndarray]]:
    """``reps`` random splits of the distinct groups: n_train groups to train, the rest to test."""
    gs = np.unique(groups)
    return [(p[:n_train], p[n_train:]) for p in (rng.permutation(gs) for _ in range(reps))]


def kfold_groups(groups, k: int, rng) -> list[np.ndarray]:
    """The distinct groups shuffled and cut into k folds (test groups of each fold)."""
    return np.array_split(rng.permutation(np.unique(groups)), k)


def boot_auroc(pos, neg, gpos, gneg, b: int = BOOT, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the AUROC, resampling groups with replacement (all of a group's messages together)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gpos, gneg = np.asarray(gpos), np.asarray(gneg)
    gs = np.unique(np.r_[gpos, gneg])
    by_p = {g: pos[gpos == g] for g in gs}
    by_n = {g: neg[gneg == g] for g in gs}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(b):
        pick = gs[rng.integers(0, len(gs), len(gs))]
        p = np.concatenate([by_p[g] for g in pick])
        n = np.concatenate([by_n[g] for g in pick])
        if len(p) and len(n):
            draws.append(auroc(p, n))
    if not draws:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    lo, hi = np.percentile(draws, [100 * a, 100 * (1 - a)])
    return float(lo), float(hi)


def boot_mean(values, groups, b: int = BOOT, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the mean of values, resampling groups with replacement."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    gs = np.unique(groups)
    sums = np.array([values[groups == g].sum() for g in gs])
    cnts = np.array([(groups == g).sum() for g in gs])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gs), (b, len(gs)))
    draws = sums[idx].sum(1) / cnts[idx].sum(1)
    a = (1 - level) / 2
    lo, hi = np.percentile(draws, [100 * a, 100 * (1 - a)])
    return float(lo), float(hi)
