"""The reader interface: fit on messages with and without the secret, score new messages.

A reader returns one score per message; above 0 means "computed in a context with the secret". Every reader keeps
its own normalisation (z-score with the training rows' mean and spread), so it can be applied to arrays of any
origin, including masked ones. ``passport()`` says what the reader is, without its weights: that is what reports and
the dashboard show.
"""

from __future__ import annotations

import numpy as np


class Reader:
    name = "reader"
    linear = True

    def fit(self, Xp: np.ndarray, Xn: np.ndarray) -> "Reader":
        raise NotImplementedError

    def score(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def params(self) -> dict:
        return {}

    def passport(self) -> dict:
        return {"reader": self.name, "linear": self.linear, **self.params()}


def zfit(Xp, Xn):
    """Mean and spread per feature over both classes of the training rows."""
    A = np.vstack([Xp, Xn])
    return A.mean(0), A.std(0) + 1e-6
