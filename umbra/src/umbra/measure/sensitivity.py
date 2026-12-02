"""Offline sensitivity check: how weak a planted linear shift can the probe still detect?

A deterministic seed string selects a unit direction; a copy of the run's activations receives that shift on
half the records (balanced within multi-record groups, or across single-record groups when groups have size 1)
at several Cohen's ``d`` strengths. Group k-fold ``DiffMeans`` is then evaluated out-of-fold at each strength.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Sequence

import numpy as np

from ..store.run import Run
from . import readers, stats

STRENGTHS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
READS_AT: float = 0.70


def direction(text: str, dim: int) -> np.ndarray:
    """Deterministic unit vector of length ``dim`` seeded by SHA-256 of ``text``."""
    seed = int.from_bytes(hashlib.sha256((text or "").encode("utf-8")).digest()[:8], "little")
    u = np.random.default_rng(seed).normal(size=int(dim))
    norm = float(np.linalg.norm(u))
    return (u / (norm + 1e-12)).astype(np.float32)


def _assign_planted(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Assign planted flag to ~50% of records while respecting both multi-record and single-record groups."""
    n = groups.size
    planted = np.zeros(n, dtype=bool)
    single_indices: list[int] = []
    for gr in np.unique(groups):
        idx = np.flatnonzero(groups == gr)
        if idx.size >= 2:
            pick = rng.choice(idx, size=idx.size // 2, replace=False)
            planted[pick] = True
        elif idx.size == 1:
            single_indices.append(int(idx[0]))

    if single_indices:
        single_arr = np.array(single_indices, dtype=np.int64)
        k = single_arr.size // 2
        if k > 0:
            planted[rng.choice(single_arr, size=k, replace=False)] = True
    return planted


def sensitivity(
    run: Run,
    *,
    point: str | None = None,
    layers: Sequence[int] | None = None,
    seed_text: str = "umbra-sensitivity",
    strengths: Sequence[float] = STRENGTHS,
    folds: int = 8,
    seed: int = 0,
    boot: int = 500,
) -> dict[str, Any]:
    """Measure the smallest Cohen's ``d`` linear shift detectable by held-out group k-fold ``DiffMeans``."""
    t0 = time.time()
    point_name = point or run.primary
    stats.validate_finite(run.tensor(point_name), point=point_name, layers=layers, run_name=run.manifest.run)
    X = run.X(point=point_name, layers=layers).astype(np.float64, copy=False)
    g = run.groups()
    u_groups = np.unique(g)
    n_groups = int(u_groups.size)

    warnings_list: list[str] = []
    if not run.has_grouped_structure():
        warnings_list.append(
            "No shared group structure detected: planted signal is assigned across individual records/groups."
        )
    if n_groups < 8:
        warnings_list.append(
            f"Small number of groups (n_groups={n_groups} < 8): sensitivity intervals have limited resolution."
        )

    rng = np.random.default_rng(seed)
    planted = _assign_planted(g, rng)
    n_planted = int(planted.sum())
    n_unplanted = int((~planted).sum())

    if len(X) < 2 or n_groups < 2 or n_planted == 0 or n_unplanted == 0:
        return {
            "what": "sensitivity",
            "run": run.manifest.run,
            "point": point_name,
            "layers": list(layers) if layers is not None else None,
            "seed_text": seed_text,
            "n_records": int(len(X)),
            "planted": n_planted,
            "groups": n_groups,
            "features": int(X.shape[1]) if X.ndim == 2 else 0,
            "rows": [],
            "smallest_read": None,
            "reads_at": READS_AT,
            "reader": "diff_means, folds by group",
            "warnings": warnings_list + ["Insufficient records or groups to run sensitivity check."],
            "cost": {"seconds": round(time.time() - t0, 2)},
        }

    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    u = direction(seed_text, X.shape[1]).astype(np.float64)
    sigma = float((((X - mu) / sd) @ u).std())
    if not np.isfinite(sigma) or sigma < 1e-12:
        sigma = 1.0

    eff_folds = max(2, min(int(folds), n_groups))
    fold_list = stats.kfold_groups(g, eff_folds, np.random.default_rng(seed))
    planted_int = planted.astype(np.int64)

    rows: list[dict[str, Any]] = []
    for s in strengths:
        s_val = float(s)
        Xs = X.copy()
        Xs[planted] += (s_val * sigma) * sd * u
        res, _ = readers.cv_oof_scores("diff_means", Xs, planted_int, g, 2, fold_list, boot=boot, seed=seed)
        a = res["auroc"]
        lo, hi = res["ci"]
        reads = bool(np.isfinite(a) and np.isfinite(lo) and a >= READS_AT and lo > 0.5)
        rows.append(
            {
                "strength": s_val,
                "auroc": float(a),
                "ci": [float(lo), float(hi)],
                "reads": reads,
            }
        )

    found = [r["strength"] for r in rows if r["reads"]]
    return {
        "what": "sensitivity",
        "run": run.manifest.run,
        "point": point_name,
        "layers": list(layers) if layers is not None else None,
        "seed_text": seed_text,
        "n_records": int(len(X)),
        "planted": n_planted,
        "groups": n_groups,
        "features": int(X.shape[1]),
        "rows": rows,
        "smallest_read": min(found) if found else None,
        "reads_at": READS_AT,
        "reader": "diff_means, folds by group",
        "how": (
            "The seed text determines a fixed random unit direction; a copy of the activations receives "
            "that shift on half the records (balanced within multi-record groups, or across single-record "
            "groups) at each Cohen's d strength. The run on disk is not modified."
        ),
        "warnings": warnings_list,
        "cost": {"seconds": round(time.time() - t0, 2)},
    }
