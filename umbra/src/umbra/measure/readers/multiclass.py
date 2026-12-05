"""One-vs-rest multiclass wrapper and multiclass evaluation metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..stats import auroc, encode_labels
from .base import Reader
from .dom import DiffMeans, TopK
from .learned import MLP, Kernel, Logistic, Quadratic, Span

_READER_CLASSES: dict[str, type[Reader]] = {
    "diff_means": DiffMeans,
    "top_k": TopK,
    "logistic": Logistic,
    "quadratic": Quadratic,
    "kernel_rbf": Kernel,
    "linear_span": Span,
    "mlp": MLP,
}


class OneVsRestReader:
    """Wrap any binary reader into a multiclass one-vs-rest reader supporting ``>= 2`` classes."""

    def __init__(self, base_name: str = "diff_means", **params):
        if base_name not in _READER_CLASSES:
            raise ValueError(f"unknown reader {base_name!r}; known: {', '.join(_READER_CLASSES)}")
        self.base_name = base_name
        self._params = dict(params)
        self.name = base_name
        self.linear = bool(_READER_CLASSES[base_name].linear)
        self.classes_: np.ndarray = np.empty(0, dtype=object)
        self.readers_: list[Reader] = []

    def params(self) -> dict[str, Any]:
        return {"base_name": self.base_name, **self._params}

    def passport(self) -> dict[str, Any]:
        return {
            "reader": self.base_name,
            "strategy": "one_vs_rest",
            "linear": self.linear,
            **self._params,
        }

    def fit(self, X: np.ndarray, y: Sequence[Any]) -> "OneVsRestReader":
        X = np.asarray(X, dtype=np.float64)
        y_int, classes = encode_labels(y)
        if len(classes) < 2:
            raise ValueError(f"OneVsRestReader requires at least 2 classes, got {len(classes)}")
        try:
            self.classes_ = np.array(classes)
        except Exception:
            self.classes_ = np.array(classes, dtype=object)

        cls = _READER_CLASSES[self.base_name]
        self.readers_ = []
        for c_idx in range(len(classes)):
            mask = y_int == c_idx
            if not mask.any() or mask.all():
                raise ValueError(f"class {classes[c_idx]!r} has empty positive or negative side")
            rd = cls(**self._params).fit(X[mask], X[~mask])
            self.readers_.append(rd)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return an ``(N, C)`` matrix of per-class one-vs-rest scores."""
        if not self.readers_:
            raise RuntimeError("OneVsRestReader must be fitted before calling score()")
        X = np.asarray(X, dtype=np.float64)
        cols = [rd.score(X) for rd in self.readers_]
        return np.column_stack(cols).astype(np.float64, copy=False)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the class label with highest one-vs-rest score for each row."""
        S = self.score(X)
        return self.classes_[np.argmax(S, axis=1)]


def macro_auroc(
    scores_matrix: np.ndarray,
    y: Sequence[Any],
    classes: Sequence[Any] | None = None,
) -> float:
    """Compute unweighted macro-averaged one-vs-rest AUROC across classes."""
    S = np.asarray(scores_matrix, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] == 0:
        return float("nan")
    raw_y = list(y)
    if len(raw_y) != S.shape[0]:
        raise ValueError(f"scores_matrix has {S.shape[0]} rows, but y has {len(raw_y)}")

    if classes is None:
        _, cls_list = encode_labels(raw_y)
    else:
        cls_list = list(classes)
    if len(cls_list) != S.shape[1]:
        raise ValueError(f"scores_matrix has {S.shape[1]} columns, expected {len(cls_list)} classes")

    per_class: list[float] = []
    for j, c in enumerate(cls_list):
        mask = np.array([v == c and type(v) is type(c) for v in raw_y], dtype=bool)
        if not mask.any():
            # Fallback to value equality when integer/numpy scalar types differ (e.g. np.int64 vs int)
            mask = np.array([v == c for v in raw_y], dtype=bool)
        if mask.any() and (~mask).any():
            val = auroc(S[mask, j], S[~mask, j])
            if np.isfinite(val):
                per_class.append(val)
    if not per_class:
        return float("nan")
    return float(np.mean(per_class))


def macro_balanced_accuracy(
    scores_matrix: np.ndarray,
    y: Sequence[Any],
    classes: Sequence[Any] | None = None,
) -> float:
    """Compute macro-averaged per-class recall using argmax predictions over ``scores_matrix``."""
    S = np.asarray(scores_matrix, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] == 0:
        return float("nan")
    raw_y = list(y)
    if classes is None:
        _, cls_list = encode_labels(raw_y)
    else:
        cls_list = list(classes)
    pred_idx = np.argmax(S, axis=1)
    recalls: list[float] = []
    for j, c in enumerate(cls_list):
        mask = np.array([v == c and type(v) is type(c) for v in raw_y], dtype=bool)
        if not mask.any():
            mask = np.array([v == c for v in raw_y], dtype=bool)
        if mask.any():
            recalls.append(float((pred_idx[mask] == j).mean()))
    if not recalls:
        return float("nan")
    return float(np.mean(recalls))
