"""Per-record out-of-fold scoring with three-way status (``reads``, ``not_read``, ``not_checked``).

Every scored record in ``score()`` is evaluated by a reader that never saw its group during training.
Unlabeled records or records whose fold lacked class diversity receive status ``not_checked``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..store.run import Run, _is_missing_label
from . import readers, stats

READS = "reads"
NOT_READ = "not_read"
NOT_CHECKED = "not_checked"


def score_records(
    fitted_reader: readers.Reader | readers.OneVsRestReader,
    run: Run,
    *,
    point: str | None = None,
    layers: Sequence[int] | None = None,
    threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Score every record in ``run`` with an already-fitted binary or multiclass reader."""
    point_name = point or run.primary
    X = run.X(point=point_name, layers=layers)
    raw = fitted_reader.score(X)
    rows: list[dict[str, Any]] = []

    if raw.ndim == 1:
        for r, s_val in zip(run.records, raw.tolist()):
            s = float(s_val)
            status = READS if s > threshold else NOT_READ
            rows.append(
                {
                    "id": r.id,
                    "group": r.group,
                    "pair_id": r.pair_id,
                    "score": round(s, 4),
                    "status": status,
                }
            )
    else:
        classes = list(getattr(fitted_reader, "classes_", range(raw.shape[1])))
        for r, vec in zip(run.records, raw):
            best_idx = int(np.argmax(vec))
            best_score = float(vec[best_idx])
            status = READS if best_score > threshold else NOT_READ
            rows.append(
                {
                    "id": r.id,
                    "group": r.group,
                    "pair_id": r.pair_id,
                    "score": round(best_score, 4),
                    "predicted": stats.to_json_scalar(classes[best_idx]),
                    "scores": {
                        str(stats.to_json_scalar(c)): round(float(v), 4) for c, v in zip(classes, vec)
                    },
                    "status": status,
                }
            )
    return rows


def score(
    run: Run,
    label: str,
    *,
    point: str | None = None,
    reader: str = "diff_means",
    layers: Sequence[int] | None = None,
    folds: int = 8,
    seed: int = 0,
    boot: int = 500,
    threshold: float = 0.0,
) -> dict[str, Any]:
    """Compute out-of-fold per-record scores and 3-way statuses without leaking across groups."""
    point_name = point or run.primary
    if reader not in readers.READERS:
        raise ValueError(f"unknown reader {reader!r}; known: {', '.join(readers.READERS)}")

    labeled_idx: list[int] = []
    labeled_vals: list[Any] = []
    for i, r in enumerate(run.records):
        if label in r.labels and not _is_missing_label(r.labels[label]):
            labeled_idx.append(i)
            labeled_vals.append(r.labels[label])

    if not labeled_idx:
        rows = [
            {
                "id": r.id,
                "group": r.group,
                "pair_id": r.pair_id,
                "label": None,
                "score": None,
                "status": NOT_CHECKED,
                "why": f"record missing label {label!r}",
            }
            for r in run.records
        ]
        return {
            "what": "score",
            "run": run.manifest.run,
            "label": label,
            "point": point_name,
            "task": None,
            "reader": {"reader": reader, "folds": 0, "threshold": float(threshold), "strength": None},
            "counts": {READS: 0, NOT_READ: 0, NOT_CHECKED: len(rows)},
            "records": rows,
        }

    y_int, classes = stats.encode_labels(labeled_vals)
    n_classes = len(classes)
    task = "binary" if n_classes == 2 else "multiclass"
    sub = run.take(labeled_idx)
    g = sub.groups()
    u_groups = np.unique(g)
    n_groups = int(u_groups.size)

    if n_classes < 2 or n_groups < 2:
        rows = [
            {
                "id": r.id,
                "group": r.group,
                "pair_id": r.pair_id,
                "label": stats.to_json_scalar(r.labels.get(label)),
                "score": None,
                "status": NOT_CHECKED,
                "why": "insufficient labeled groups or classes to fit out-of-fold reader",
            }
            for r in run.records
        ]
        return {
            "what": "score",
            "run": run.manifest.run,
            "label": label,
            "point": point_name,
            "task": task,
            "reader": {"reader": reader, "folds": 0, "threshold": float(threshold), "strength": None},
            "counts": {READS: 0, NOT_READ: 0, NOT_CHECKED: len(rows)},
            "records": rows,
        }

    X_sub = sub.X(point=point_name, layers=layers)
    eff_folds = max(2, min(int(folds), n_groups))
    fold_list = stats.kfold_groups(g, eff_folds, np.random.default_rng(seed))
    res, oof = readers.cv_oof_scores(reader, X_sub, y_int, g, n_classes, fold_list, boot=boot, seed=seed)

    strength: dict[str, Any] = {
        "auroc": res["auroc"],
        "ci": res["ci"],
        "n_records": res["n_records"],
        "groups": res["groups"],
    }
    if n_classes == 2:
        strength["n_pos"] = res["n_pos"]
        strength["n_neg"] = res["n_neg"]

    idx_to_sub = {orig_i: sub_i for sub_i, orig_i in enumerate(labeled_idx)}
    rows = []
    for orig_i, r in enumerate(run.records):
        if orig_i not in idx_to_sub:
            rows.append(
                {
                    "id": r.id,
                    "group": r.group,
                    "pair_id": r.pair_id,
                    "label": None,
                    "score": None,
                    "status": NOT_CHECKED,
                    "why": f"record missing label {label!r}",
                }
            )
            continue
        sub_i = idx_to_sub[orig_i]
        lbl_val = stats.to_json_scalar(r.labels.get(label))
        if n_classes == 2:
            val = float(oof[sub_i])
            if not np.isfinite(val):
                rows.append(
                    {
                        "id": r.id,
                        "group": r.group,
                        "pair_id": r.pair_id,
                        "label": lbl_val,
                        "score": None,
                        "status": NOT_CHECKED,
                        "why": "training fold lacked class diversity",
                    }
                )
            else:
                rows.append(
                    {
                        "id": r.id,
                        "group": r.group,
                        "pair_id": r.pair_id,
                        "label": lbl_val,
                        "score": round(val, 4),
                        "status": READS if val > threshold else NOT_READ,
                    }
                )
        else:
            vec = oof[sub_i]
            if not np.all(np.isfinite(vec)):
                rows.append(
                    {
                        "id": r.id,
                        "group": r.group,
                        "pair_id": r.pair_id,
                        "label": lbl_val,
                        "score": None,
                        "status": NOT_CHECKED,
                        "why": "training fold lacked class diversity",
                    }
                )
            else:
                best_j = int(np.argmax(vec))
                best_s = float(vec[best_j])
                rows.append(
                    {
                        "id": r.id,
                        "group": r.group,
                        "pair_id": r.pair_id,
                        "label": lbl_val,
                        "score": round(best_s, 4),
                        "predicted": stats.to_json_scalar(classes[best_j]),
                        "scores": {
                            str(stats.to_json_scalar(c)): round(float(v), 4) for c, v in zip(classes, vec)
                        },
                        "status": READS if best_s > threshold else NOT_READ,
                    }
                )

    counts = {k: sum(1 for row in rows if row["status"] == k) for k in (READS, NOT_READ, NOT_CHECKED)}
    return {
        "what": "score",
        "run": run.manifest.run,
        "label": label,
        "point": point_name,
        "task": task,
        "reader": {
            "reader": reader,
            "folds": int(len(fold_list)),
            "threshold": float(threshold),
            "strength": strength,
        },
        "counts": counts,
        "records": rows,
    }
