"""Readers: anything outside the receiver that tries to read the secret from a message.

``make(name, **params)`` builds one by name; ``BATTERY`` is the set a residual-leak report runs. ``evaluate`` trains
on some groups and tests on the others, the protocol of every reader number in Umbra.
"""

from __future__ import annotations

import numpy as np

from .. import stats
from .base import Reader
from .dom import DiffMeans, TopK
from .learned import MLP, Kernel, Logistic, Quadratic, Span

READERS = {
    "diff_means": DiffMeans,
    "top_k": TopK,
    "logistic": Logistic,
    "quadratic": Quadratic,
    "kernel_rbf": Kernel,
    "linear_span": Span,
    "mlp": MLP,
}

# The battery of the residual-leak report (design, screen 6): linear, linear in the full span, non-linear, kernel.
BATTERY = ("diff_means", "logistic", "linear_span", "quadratic", "kernel_rbf", "mlp")


def make(name: str, **params) -> Reader:
    try:
        return READERS[name](**params)
    except KeyError:
        raise ValueError(f"unknown reader {name!r}; known: {', '.join(READERS)}") from None


def evaluate(reader: Reader, Xp, Xn, gp, gn, train_groups, test_groups=None, paired: bool = False) -> dict:
    """Fit on the rows of the training groups, score the rows of the test groups (default: all other groups).

    Returns the AUROC, the balanced accuracy at the reader's own threshold (0), the paired share when ``paired``
    says the two sides are twins row by row, and the numbers of test rows."""
    gp, gn = np.asarray(gp), np.asarray(gn)
    trp, trn = np.isin(gp, train_groups), np.isin(gn, train_groups)
    if test_groups is None:
        tep, ten = ~trp, ~trn
    else:
        tep, ten = np.isin(gp, test_groups), np.isin(gn, test_groups)
    reader.fit(Xp[trp], Xn[trn])
    sp, sn = reader.score(Xp[tep]), reader.score(Xn[ten])
    out = {"auroc": stats.auroc(sp, sn), "acc": stats.balanced_accuracy(sp, sn), "n_pos": int(tep.sum()),
           "n_neg": int(ten.sum())}
    if paired:
        out["paired"] = stats.paired_share(sp, sn)
    return out


__all__ = ["Reader", "READERS", "BATTERY", "make", "evaluate"] + [c.__name__ for c in READERS.values()]
