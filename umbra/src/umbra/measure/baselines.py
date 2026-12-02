"""Control baselines for representation probes: surface text and layer-0 (input/embedding) controls.

Every baseline uses the same group k-fold cross-validation and group bootstrap intervals as the primary
probe, and fits vectorizers/standardizers strictly inside each training fold to prevent leakage.
"""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np

from ..store.run import Run
from . import readers, stats


def text_baseline(
    texts: Sequence[str | None],
    y: Sequence[Any],
    groups: Sequence[Any],
    *,
    paired_identical: bool = False,
    folds: int = 8,
    seed: int = 0,
    boot: int = 500,
) -> dict[str, Any]:
    """Cross-validated TF-IDF (1-2-grams) + logistic regression baseline on record texts.

    When ``paired_identical`` is True, both sides of every pair contain identical tokens, so the text-only
    AUROC is ``0.50`` by construction.
    """
    if paired_identical:
        return {
            "auroc": 0.5,
            "ci": [0.5, 0.5],
            "available": True,
            "by_construction": True,
            "why": "Paired records share identical text: text-only baseline is 0.50 by construction.",
        }

    clean_texts = ["" if t is None else str(t) for t in texts]
    if not clean_texts or not any(t.strip() for t in clean_texts):
        return {
            "auroc": None,
            "available": False,
            "why": "No text stored in records.",
        }

    y_int, classes = stats.encode_labels(y)
    g = np.asarray(groups)
    n_classes = len(classes)
    u_groups = np.unique(g)
    if len(clean_texts) != len(y_int) or len(clean_texts) != len(g):
        raise ValueError("texts, y, and groups must have the same length")
    if n_classes < 2 or u_groups.size < 2:
        return {
            "auroc": None,
            "available": False,
            "why": "Insufficient classes or groups for cross-validated text baseline.",
        }

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    n = len(clean_texts)
    eff_folds = max(2, min(int(folds), int(u_groups.size)))
    fold_list = stats.kfold_groups(g, eff_folds, np.random.default_rng(seed))

    if n_classes == 2:
        scores = np.full(n, np.nan, dtype=np.float64)
        for te_groups in fold_list:
            te = np.isin(g, te_groups)
            tr = ~te
            if not te.any() or not tr.any():
                continue
            y_tr = y_int[tr]
            if np.unique(y_tr).size < 2:
                continue
            tr_texts = [t for t, keep in zip(clean_texts, tr) if keep]
            te_texts = [t for t, keep in zip(clean_texts, te) if keep]
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            try:
                A_tr = vec.fit_transform(tr_texts)
            except ValueError:
                return {
                    "auroc": None,
                    "available": False,
                    "why": "Text contains no indexable tokens.",
                }
            A_te = vec.transform(te_texts)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = LogisticRegression(C=1.0, max_iter=2000).fit(A_tr, y_tr)
            scores[te] = model.decision_function(A_te)

        valid = np.isfinite(scores)
        if not valid.any():
            return {
                "auroc": None,
                "available": False,
                "why": "No cross-validation fold contained both classes in training.",
            }
        pos_mask = valid & (y_int == 1)
        neg_mask = valid & (y_int == 0)
        sp, sn = scores[pos_mask], scores[neg_mask]
        gp, gn = g[pos_mask], g[neg_mask]
        a = stats.auroc(sp, sn)
        lo, hi = stats.boot_auroc(sp, sn, gp, gn, b=boot, seed=seed)
        return {
            "auroc": float(a),
            "ci": [float(lo), float(hi)],
            "available": True,
            "by_construction": False,
            "task": "binary",
            "n_records": int(valid.sum()),
            "n_pos": int(pos_mask.sum()),
            "n_neg": int(neg_mask.sum()),
            "groups": int(np.unique(g[valid]).size),
            "folds": int(len(fold_list)),
            "reader": "tf-idf logistic (1-2-grams)",
        }

    # Multiclass (C > 2)
    score_mat = np.full((n, n_classes), np.nan, dtype=np.float64)
    for te_groups in fold_list:
        te = np.isin(g, te_groups)
        tr = ~te
        if not te.any() or not tr.any():
            continue
        y_tr = y_int[tr]
        if np.unique(y_tr).size < n_classes:
            continue
        tr_texts = [t for t, keep in zip(clean_texts, tr) if keep]
        te_texts = [t for t, keep in zip(clean_texts, te) if keep]
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        try:
            A_tr = vec.fit_transform(tr_texts)
        except ValueError:
            return {
                "auroc": None,
                "available": False,
                "why": "Text contains no indexable tokens.",
            }
        A_te = vec.transform(te_texts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LogisticRegression(C=1.0, max_iter=2000).fit(A_tr, y_tr)
        dec = model.decision_function(A_te)
        te_idx = np.flatnonzero(te)
        for col_j, cls_id in enumerate(model.classes_):
            score_mat[te_idx, int(cls_id)] = dec[:, col_j]

    valid = np.all(np.isfinite(score_mat), axis=1)
    if not valid.any():
        return {
            "auroc": None,
            "available": False,
            "why": "No cross-validation fold contained all classes in training.",
        }
    cls_idx = list(range(n_classes))
    a = readers.macro_auroc(score_mat[valid], y_int[valid], cls_idx)
    lo, hi = stats.boot_macro_auroc(score_mat[valid], y_int[valid], g[valid], n_classes, b=boot, seed=seed)
    return {
        "auroc": float(a),
        "ci": [float(lo), float(hi)],
        "available": True,
        "by_construction": False,
        "task": "multiclass",
        "n_records": int(valid.sum()),
        "groups": int(np.unique(g[valid]).size),
        "folds": int(len(fold_list)),
        "reader": "tf-idf logistic (1-2-grams)",
    }


def _find_embed_point(run: Run) -> str | None:
    for cand in ("embed", "embd"):
        if cand in run.tensors and not cand.endswith(".all"):
            return cand
    return None


def layer0_baseline(
    run: Run,
    label: str,
    *,
    point: str | None = None,
    folds: int = 8,
    seed: int = 0,
    boot: int = 500,
) -> dict[str, Any]:
    """Held-out group k-fold ``DiffMeans`` baseline on ``embed``/``embd`` if present, else layer 0."""
    point_name = point or run.primary
    emb_point = _find_embed_point(run)
    use_embed = emb_point is not None

    if not use_embed and run.n_layers(point_name) is None:
        return {
            "auroc": None,
            "available": False,
            "why": "Tensor has no layer axis (2D array) and no 'embed'/'embd' point is present.",
        }

    sub, y_raw = run.labeled_subset(label)
    y_int, classes = stats.encode_labels(y_raw)
    g = sub.groups()
    n_classes = len(classes)
    u_groups = np.unique(g)
    if n_classes < 2 or u_groups.size < 2:
        return {
            "auroc": None,
            "available": False,
            "why": "Insufficient classes or groups for layer-0 baseline.",
        }

    if use_embed:
        assert emb_point is not None
        stats.validate_finite(sub.tensor(emb_point), point=emb_point, run_name=run.manifest.run)
        X0 = sub.layer_X(0, emb_point) if sub.n_layers(emb_point) is not None else sub.X(point=emb_point)
        source = emb_point
        token_only = True
        contextualized = False
        kind = "token_embedding (token-only)"
    else:
        stats.validate_finite(sub.tensor(point_name), point=point_name, layers=[0], run_name=run.manifest.run)
        X0 = sub.layer_X(0, point_name)
        source = f"{point_name}[0]"
        conv = (
            run.manifest.layer_index_convention
            or str((run.manifest.extra or {}).get("layer_origin") or "")
        ).strip()
        if conv in ("layer_inp", "hf_hidden_states"):
            token_only = True
            contextualized = False
            kind = f"embd ({conv}, token-only)"
        else:
            token_only = False
            contextualized = True
            kind = "layer_0_out (contextualized, not token-only)"

    eff_folds = max(2, min(int(folds), int(u_groups.size)))
    fold_list = stats.kfold_groups(g, eff_folds, np.random.default_rng(seed))
    res, _ = readers.cv_oof_scores("diff_means", X0, y_int, g, n_classes, fold_list, boot=boot, seed=seed)
    if res["n_records"] == 0:
        return {
            "auroc": None,
            "available": False,
            "why": (
                "No cross-validation fold contained both classes in training."
                if n_classes == 2
                else "No cross-validation fold contained all classes in training."
            ),
        }
    out = {
        "auroc": res["auroc"],
        "ci": res["ci"],
        "available": True,
        "layer": 0,
        "source": source,
        "kind": kind,
        "token_only": token_only,
        "contextualized": contextualized,
        "task": "binary" if n_classes == 2 else "multiclass",
        "n_records": res["n_records"],
        "groups": res["groups"],
        "folds": int(len(fold_list)),
    }
    if not token_only:
        out["why"] = kind
    return out
