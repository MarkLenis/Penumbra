"""Difference-of-means readers.

``DiffMeans`` z-scores features using training statistics, projects onto the unit direction
``mean(class 1) - mean(class 0)``, and centers the threshold at the midpoint of the two training class
means. ``TopK`` restricts to the ``k`` features with largest absolute standardized mean difference.
"""

from __future__ import annotations

import numpy as np

from .base import Reader, zfit


class DiffMeans(Reader):
    name = "diff_means"
    linear = True

    def fit(self, Xp: np.ndarray, Xn: np.ndarray) -> "DiffMeans":
        Xp = np.asarray(Xp, dtype=np.float64)
        Xn = np.asarray(Xn, dtype=np.float64)
        self.mu, self.sd = zfit(Xp, Xn)
        w = (Xp.mean(axis=0) - Xn.mean(axis=0)) / self.sd
        self.w = w / (np.linalg.norm(w) + 1e-12)
        sp = ((Xp - self.mu) / self.sd) @ self.w
        sn = ((Xn - self.mu) / self.sd) @ self.w
        self.b = float((sp.mean() + sn.mean()) / 2.0)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return ((X - self.mu) / self.sd) @ self.w - self.b


class TopK(Reader):
    name = "top_k"
    linear = True

    def __init__(self, k: int = 256):
        self.k = int(k)

    def params(self) -> dict:
        return {"k": self.k}

    def fit(self, Xp: np.ndarray, Xn: np.ndarray) -> "TopK":
        Xp = np.asarray(Xp, dtype=np.float64)
        Xn = np.asarray(Xn, dtype=np.float64)
        _, sd = zfit(Xp, Xn)
        t = (Xp.mean(axis=0) - Xn.mean(axis=0)) / sd
        k = max(1, min(self.k, Xp.shape[1]))
        self.idx = np.argsort(-np.abs(t))[:k]
        self.inner = DiffMeans().fit(Xp[:, self.idx], Xn[:, self.idx])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return self.inner.score(X[:, self.idx])
