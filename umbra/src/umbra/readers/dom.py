"""Difference-of-means readers: the cheap reader of finding F2 (one labelled game gives AUROC 0.974).

``DiffMeans`` z-scores the features, takes the direction mean(with secret) - mean(without), and sets the threshold
at the midpoint of the two classes' mean scores. ``TopK`` does the same on the k features with the largest |t| on
the training rows. Both are exactly the reader of ``umbra/sources/kv_reader/1_reader_cost.py``.
"""

from __future__ import annotations

import numpy as np

from .base import Reader, zfit


class DiffMeans(Reader):
    name = "diff_means"
    linear = True

    def fit(self, Xp, Xn):
        self.mu, self.sd = zfit(Xp, Xn)
        w = (Xp.mean(0) - Xn.mean(0)) / self.sd
        self.w = w / (np.linalg.norm(w) + 1e-12)
        sp, sn = ((Xp - self.mu) / self.sd) @ self.w, ((Xn - self.mu) / self.sd) @ self.w
        self.b = (sp.mean() + sn.mean()) / 2
        return self

    def score(self, X):
        return ((X - self.mu) / self.sd) @ self.w - self.b


class TopK(Reader):
    name = "top_k"
    linear = True

    def __init__(self, k: int = 256):
        self.k = int(k)

    def params(self):
        return {"k": self.k}

    def fit(self, Xp, Xn):
        _, sd = zfit(Xp, Xn)
        t = (Xp.mean(0) - Xn.mean(0)) / sd
        self.idx = np.argsort(-np.abs(t))[: self.k]
        self.inner = DiffMeans().fit(Xp[:, self.idx], Xn[:, self.idx])
        return self

    def score(self, X):
        return self.inner.score(X[:, self.idx])
