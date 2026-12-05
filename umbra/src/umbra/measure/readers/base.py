"""Base interface for linear and non-linear activation readers.

A binary reader fits on class-1 (positive) and class-0 (negative) training representations and returns one
scalar score per record, where scores above 0 favor class 1. Each reader retains its own training-set
z-score standardization so it can be applied to held-out or transformed arrays without test-set leakage.
"""

from __future__ import annotations

import numpy as np


class Reader:
    """Abstract base class for binary representation readers."""

    name: str = "reader"
    linear: bool = True

    def fit(self, Xp: np.ndarray, Xn: np.ndarray) -> "Reader":
        raise NotImplementedError

    def score(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def params(self) -> dict:
        return {}

    def passport(self) -> dict:
        return {"reader": self.name, "linear": self.linear, **self.params()}


def zfit(Xp: np.ndarray, Xn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and standard deviation over combined training rows."""
    A = np.vstack([np.asarray(Xp, dtype=np.float64), np.asarray(Xn, dtype=np.float64)])
    return A.mean(axis=0), A.std(axis=0) + 1e-6
