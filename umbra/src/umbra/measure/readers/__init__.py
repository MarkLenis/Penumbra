"""Registry and evaluation utilities for Umbra activation readers.

``make(name, **params)`` builds a binary reader by name; ``OneVsRestReader(base_name, **params)`` wraps any
reader for ``>= 2`` classes; ``BATTERY`` is the standard suite of linear and non-linear readers.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import stats
from .base import Reader, zfit
from .dom import DiffMeans, TopK
from .learned import MLP, Kernel, Logistic, Quadratic, Span
from .multiclass import OneVsRestReader, macro_auroc, macro_balanced_accuracy

READERS: dict[str, type[Reader]] = {
    "diff_means": DiffMeans,
    "top_k": TopK,
    "logistic": Logistic,
    "quadratic": Quadratic,
    "kernel_rbf": Kernel,
    "linear_span": Span,
    "mlp": MLP,
}

BATTERY: tuple[str, ...] = ("diff_means", "logistic", "linear_span", "quadratic", "kernel_rbf", "mlp")
_SEEDED_READERS: frozenset[str] = frozenset({"logistic", "quadratic", "kernel_rbf", "mlp"})


def make(name: str, *, seed: int | None = None, **params) -> Reader:
    """Instantiate a binary reader by registered name, passing ``seed`` only to seeded readers."""
    try:
        cls = READERS[name]
    except KeyError:
        raise ValueError(f"unknown reader {name!r}; known: {', '.join(READERS)}") from None
    if seed is not None and name in _SEEDED_READERS:
        params["seed"] = seed
    return cls(**params)


def cv_oof_scores(
    name: str,
    X: np.ndarray,
    y_int: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    fold_list: list[np.ndarray],
    boot: int = 500,
    seed: int = 0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run held-out group k-fold CV for ``name`` on ``X``; return ``(metrics_dict, oof_scores)``."""
    n = len(X)
    rd_proto = make(name)
    ovr_kw = {"seed": seed} if name in _SEEDED_READERS else {}

    if n_classes == 2:
        scores = np.full(n, np.nan, dtype=np.float64)
        for te_groups in fold_list:
            te = np.isin(groups, te_groups)
            tr = ~te
            tr_p = tr & (y_int == 1)
            tr_n = tr & (y_int == 0)
            if not te.any() or not tr_p.any() or not tr_n.any():
                continue
            rd = make(name, seed=seed).fit(X[tr_p], X[tr_n])
            scores[te] = rd.score(X[te])
        valid = np.isfinite(scores)
        pos_m = valid & (y_int == 1)
        neg_m = valid & (y_int == 0)
        sp, sn = scores[pos_m], scores[neg_m]
        a = stats.auroc(sp, sn)
        lo, hi = stats.boot_auroc(sp, sn, groups[pos_m], groups[neg_m], b=boot, seed=seed)
        acc = stats.balanced_accuracy(sp, sn)
        return (
            {
                "reader": name,
                "linear": bool(rd_proto.linear),
                "params": rd_proto.params(),
                "auroc": float(a),
                "ci": [float(lo), float(hi)],
                "acc": float(acc),
                "n_records": int(valid.sum()),
                "n_pos": int(pos_m.sum()),
                "n_neg": int(neg_m.sum()),
                "groups": int(np.unique(groups[valid]).size) if valid.any() else 0,
            },
            scores,
        )

    score_mat = np.full((n, n_classes), np.nan, dtype=np.float64)
    for te_groups in fold_list:
        te = np.isin(groups, te_groups)
        tr = ~te
        if not te.any() or np.unique(y_int[tr]).size < n_classes:
            continue
        rd = OneVsRestReader(name, **ovr_kw).fit(X[tr], y_int[tr])
        score_mat[te] = rd.score(X[te])
    valid = np.all(np.isfinite(score_mat), axis=1)
    cls_idx = list(range(n_classes))
    if valid.any():
        a = macro_auroc(score_mat[valid], y_int[valid], cls_idx)
        lo, hi = stats.boot_macro_auroc(score_mat[valid], y_int[valid], groups[valid], n_classes, b=boot, seed=seed)
        acc = macro_balanced_accuracy(score_mat[valid], y_int[valid], cls_idx)
    else:
        a, lo, hi, acc = float("nan"), float("nan"), float("nan"), float("nan")
    return (
        {
            "reader": name,
            "linear": bool(rd_proto.linear),
            "params": rd_proto.params(),
            "auroc": float(a),
            "ci": [float(lo), float(hi)],
            "acc": float(acc),
            "n_records": int(valid.sum()),
            "groups": int(np.unique(groups[valid]).size) if valid.any() else 0,
        },
        score_mat,
    )


def evaluate(
    reader: Reader,
    Xp: np.ndarray,
    Xn: np.ndarray,
    gp,
    gn,
    train_groups,
    test_groups=None,
    paired: bool = False,
) -> dict:
    """Fit ``reader`` on rows in ``train_groups`` and score rows in ``test_groups`` (default: all other groups)."""
    gp = np.asarray(gp)
    gn = np.asarray(gn)
    trp = np.isin(gp, train_groups)
    trn = np.isin(gn, train_groups)
    if test_groups is None:
        tep, ten = ~trp, ~trn
    else:
        tep = np.isin(gp, test_groups)
        ten = np.isin(gn, test_groups)
    reader.fit(Xp[trp], Xn[trn])
    sp = reader.score(Xp[tep])
    sn = reader.score(Xn[ten])
    out = {
        "auroc": stats.auroc(sp, sn),
        "acc": stats.balanced_accuracy(sp, sn),
        "n_pos": int(tep.sum()),
        "n_neg": int(ten.sum()),
    }
    if paired:
        out["paired"] = stats.paired_share(sp, sn)
    return out


__all__ = [
    "Reader",
    "zfit",
    "READERS",
    "BATTERY",
    "make",
    "cv_oof_scores",
    "evaluate",
    "DiffMeans",
    "TopK",
    "Logistic",
    "Quadratic",
    "Kernel",
    "MLP",
    "Span",
    "OneVsRestReader",
    "macro_auroc",
    "macro_balanced_accuracy",
]
