"""Per-record out-of-fold scoring with prediction labels, confidence margins, and reader-level readability status.

Every scored record in ``score()`` is evaluated by a reader that never saw its group during training.
Unlabeled records or records whose fold lacked class diversity receive status ``not_checked``.
Scored records receive ``status: "scored"`` along with ``predicted``, ``prediction_label``, and
``confidence`` (so predicting class 1 is never conflated with probe readability ``reads``).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..store.run import Run, _is_missing_label
from . import readers, stats

READS = "reads"
NOT_READ = "not_read_by_this_reader"
NOT_CHECKED = "not_checked"
SCORED = "scored"
READ_AT = 0.65
ALPHA = 0.05


def _margin_confidence(vec: np.ndarray) -> float:
    if vec.size >= 2:
        part = np.sort(vec)
        return float(part[-1] - part[-2])
    return float(abs(vec[0])) if vec.size == 1 else 0.0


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
    stats.validate_finite(run.tensor(point_name), point=point_name, layers=layers, run_name=run.manifest.run)
    X = run.X(point=point_name, layers=layers)
    raw = fitted_reader.score(X)
    rows: list[dict[str, Any]] = []

    if raw.ndim == 1:
        classes = list(getattr(fitted_reader, "classes_", (0, 1)))
        neg_cls = stats.to_json_scalar(classes[0]) if len(classes) >= 2 else 0
        pos_cls = stats.to_json_scalar(classes[1]) if len(classes) >= 2 else 1
        for r, s_val in zip(run.records, raw.tolist()):
            s = float(s_val)
            is_pos = s > threshold
            rows.append(
                {
                    "id": r.id,
                    "group": r.group,
                    "pair_id": r.pair_id,
                    "score": round(s, 4),
                    "predicted": pos_cls if is_pos else neg_cls,
                    "prediction_label": "positive" if is_pos else "negative",
                    "confidence": round(abs(s - threshold), 4),
                    "status": SCORED,
                }
            )
    else:
        classes = list(getattr(fitted_reader, "classes_", range(raw.shape[1])))
        for r, vec in zip(run.records, raw):
            best_idx = int(np.argmax(vec))
            best_score = float(vec[best_idx])
            pred_scalar = stats.to_json_scalar(classes[best_idx])
            rows.append(
                {
                    "id": r.id,
                    "group": r.group,
                    "pair_id": r.pair_id,
                    "score": round(best_score, 4),
                    "predicted": pred_scalar,
                    "prediction_label": str(pred_scalar),
                    "confidence": round(_margin_confidence(vec), 4),
                    "scores": {
                        str(stats.to_json_scalar(c)): round(float(v), 4) for c, v in zip(classes, vec)
                    },
                    "status": SCORED,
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
    n_perm: int = 200,
) -> dict[str, Any]:
    """Compute out-of-fold per-record predictions, confidence margins, and reader readability status.

    The reader status ``reads`` needs AUROC >= ``READ_AT``, a bootstrap lower bound above 0.5 and a
    group-respecting permutation p below ``ALPHA`` on the same features (``DiffMeans`` refitted per
    permutation, as in ``probe``). Without the permutation test the AUROC/CI rule alone said ``reads``
    in about 8% of null datasets.
    """
    point_name = point or run.primary
    if reader not in readers.READERS:
        raise ValueError(f"unknown reader {reader!r}; known: {', '.join(readers.READERS)}")
    stats.validate_finite(run.tensor(point_name), point=point_name, layers=layers, run_name=run.manifest.run)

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
                "predicted": None,
                "confidence": None,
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
            "reader": {
                "reader": reader,
                "folds": 0,
                "threshold": float(threshold),
                "status": NOT_CHECKED,
                "strength": None,
            },
            "counts": {SCORED: 0, NOT_CHECKED: len(rows)},
            "predicted_counts": {},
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
                "predicted": None,
                "confidence": None,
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
            "reader": {
                "reader": reader,
                "folds": 0,
                "threshold": float(threshold),
                "status": NOT_CHECKED,
                "strength": None,
            },
            "counts": {SCORED: 0, NOT_CHECKED: len(rows)},
            "predicted_counts": {},
            "records": rows,
        }

    X_sub = sub.X(point=point_name, layers=layers)
    eff_folds = max(2, min(int(folds), n_groups))
    fold_list = stats.kfold_groups(g, eff_folds, np.random.default_rng(seed))
    res, oof = readers.cv_oof_scores(reader, X_sub, y_int, g, n_classes, fold_list, boot=boot, seed=seed)

    strength: dict[str, Any] = {
        "auroc": res["auroc"],
        "ci": res["ci"],
        "ci_method": "oof_group_bootstrap",
        "n_records": res["n_records"],
        "groups": res["groups"],
    }
    if n_classes == 2:
        strength["n_pos"] = res["n_pos"]
        strength["n_neg"] = res["n_neg"]

    a_val = float(res["auroc"])
    lo_val = float(res["ci"][0]) if res["ci"] else float("nan")
    perm_p = float("nan")
    if res["n_records"] > 0 and np.isfinite(a_val) and int(n_perm) > 0:
        perm = stats.permutation_test_layers(
            X_sub, y_int, g, n_perm=int(n_perm), folds=eff_folds, seed=seed
        )
        perm_p = float(perm["p_value"])
        strength["permutation"] = {
            "p_value": perm_p,
            "n_perm": int(perm["n_perm"]),
            "method": "group_permutation_diff_means",
            "note": "tests the features with DiffMeans refitted per permutation; the AUROC above is the chosen reader's",
        }
    if res["n_records"] == 0 or not np.isfinite(a_val):
        reader_status = NOT_CHECKED
    elif (
        a_val >= READ_AT
        and np.isfinite(lo_val)
        and lo_val > 0.5
        and (int(n_perm) <= 0 or (np.isfinite(perm_p) and perm_p < ALPHA))
    ):
        reader_status = READS
    else:
        reader_status = NOT_READ

    idx_to_sub = {orig_i: sub_i for sub_i, orig_i in enumerate(labeled_idx)}
    rows = []
    predicted_counts: dict[str, int] = {}
    neg_cls = stats.to_json_scalar(classes[0])
    pos_cls = stats.to_json_scalar(classes[1])

    for orig_i, r in enumerate(run.records):
        if orig_i not in idx_to_sub:
            rows.append(
                {
                    "id": r.id,
                    "group": r.group,
                    "pair_id": r.pair_id,
                    "label": None,
                    "score": None,
                    "predicted": None,
                    "confidence": None,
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
                        "predicted": None,
                        "confidence": None,
                        "status": NOT_CHECKED,
                        "why": "training fold lacked class diversity",
                    }
                )
            else:
                is_pos = val > threshold
                pred_val = pos_cls if is_pos else neg_cls
                pred_key = str(pred_val)
                predicted_counts[pred_key] = predicted_counts.get(pred_key, 0) + 1
                rows.append(
                    {
                        "id": r.id,
                        "group": r.group,
                        "pair_id": r.pair_id,
                        "label": lbl_val,
                        "score": round(val, 4),
                        "predicted": pred_val,
                        "prediction_label": "positive" if is_pos else "negative",
                        "confidence": round(abs(val - threshold), 4),
                        "status": SCORED,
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
                        "predicted": None,
                        "confidence": None,
                        "status": NOT_CHECKED,
                        "why": "training fold lacked class diversity",
                    }
                )
            else:
                best_j = int(np.argmax(vec))
                best_s = float(vec[best_j])
                pred_val = stats.to_json_scalar(classes[best_j])
                pred_key = str(pred_val)
                predicted_counts[pred_key] = predicted_counts.get(pred_key, 0) + 1
                rows.append(
                    {
                        "id": r.id,
                        "group": r.group,
                        "pair_id": r.pair_id,
                        "label": lbl_val,
                        "score": round(best_s, 4),
                        "predicted": pred_val,
                        "prediction_label": pred_key,
                        "confidence": round(_margin_confidence(vec), 4),
                        "scores": {
                            str(stats.to_json_scalar(c)): round(float(v), 4) for c, v in zip(classes, vec)
                        },
                        "status": SCORED,
                    }
                )

    counts = {k: sum(1 for row in rows if row["status"] == k) for k in (SCORED, NOT_CHECKED)}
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
            "status": reader_status,
            "strength": strength,
        },
        "counts": counts,
        "predicted_counts": predicted_counts,
        "records": rows,
    }
