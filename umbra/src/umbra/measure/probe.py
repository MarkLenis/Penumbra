"""General-purpose probe report card (``probe``): headline AUROC, max-layer permutation test,
text & layer-0 controls, reader battery, data efficiency, and optional erasure & sensitivity checks.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..store.run import Run
from . import baselines, erase, readers, sensitivity, stats

READS = "reads"
NOT_READ = "not_read_by_this_reader"
NOT_CHECKED = "not_checked"

HEADLINE_READ_AT = 0.65
ALPHA = 0.05

PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "folds": 5,
        "boot": 200,
        "perms": 100,
        "battery": ("diff_means", "logistic", "kernel_rbf"),
        "run_efficiency": False,
        "run_erase": False,
        "run_sensitivity": False,
        "erase_reps": 3,
    },
    "standard": {
        "folds": 8,
        "boot": 500,
        "perms": 200,
        "battery": ("diff_means", "logistic", "quadratic", "kernel_rbf"),
        "run_efficiency": True,
        "run_erase": False,
        "run_sensitivity": False,
        "erase_reps": 4,
    },
    "thorough": {
        "folds": 8,
        "boot": 1000,
        "perms": 500,
        "battery": readers.BATTERY,
        "run_efficiency": True,
        "run_erase": True,
        "run_sensitivity": True,
        "erase_reps": 6,
    },
}


def _select_best_layer_inner(
    X_tr_layers: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    n_classes: int,
    seed: int,
) -> int:
    """Select the best layer strictly on outer-training groups via inner grouped k-fold CV."""
    n_tr, n_l, _ = X_tr_layers.shape
    u_g = np.unique(g_tr)
    inner_aurocs = np.full(n_l, np.nan, dtype=np.float64)

    if u_g.size >= 2:
        inner_k = min(5, int(u_g.size))
        inner_folds = stats.kfold_groups(g_tr, inner_k, np.random.default_rng(seed))
        if n_classes == 2:
            inner_scores = np.full((n_tr, n_l), np.nan, dtype=np.float64)
            for ig in inner_folds:
                ite = np.isin(g_tr, ig)
                itr = ~ite
                p_itr = itr & (y_tr == 1)
                n_itr = itr & (y_tr == 0)
                if not ite.any() or not p_itr.any() or not n_itr.any():
                    continue
                X_itr = X_tr_layers[itr]
                mu = X_itr.mean(axis=0)
                sd = X_itr.std(axis=0) + 1e-6
                Z_itr = (X_itr - mu[None]) / sd[None]
                Z_ite = (X_tr_layers[ite] - mu[None]) / sd[None]
                y_pos = y_tr[itr] == 1
                mean_p = Z_itr[y_pos].mean(axis=0)
                mean_n = Z_itr[~y_pos].mean(axis=0)
                W = mean_p - mean_n
                W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
                b = 0.5 * np.sum((mean_p + mean_n) * W, axis=1)
                inner_scores[ite] = np.einsum("nld,ld->nl", Z_ite, W) - b[None, :]
            y_is_pos = y_tr == 1
            for l_idx in range(n_l):
                fin = np.isfinite(inner_scores[:, l_idx])
                inner_aurocs[l_idx] = stats.auroc(
                    inner_scores[fin & y_is_pos, l_idx],
                    inner_scores[fin & (~y_is_pos), l_idx],
                )
        else:
            inner_scores = np.full((n_tr, n_l, n_classes), np.nan, dtype=np.float64)
            for ig in inner_folds:
                ite = np.isin(g_tr, ig)
                itr = ~ite
                if not ite.any() or np.unique(y_tr[itr]).size < n_classes:
                    continue
                X_itr = X_tr_layers[itr]
                mu = X_itr.mean(axis=0)
                sd = X_itr.std(axis=0) + 1e-6
                Z_itr = (X_itr - mu[None]) / sd[None]
                Z_ite = (X_tr_layers[ite] - mu[None]) / sd[None]
                y_itr = y_tr[itr]
                for c in range(n_classes):
                    m = y_itr == c
                    mean_p = Z_itr[m].mean(axis=0)
                    mean_n = Z_itr[~m].mean(axis=0)
                    W = mean_p - mean_n
                    W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
                    b = 0.5 * np.sum((mean_p + mean_n) * W, axis=1)
                    inner_scores[ite, :, c] = np.einsum("nld,ld->nl", Z_ite, W) - b[None, :]
            cls_idx = list(range(n_classes))
            for l_idx in range(n_l):
                fin = np.all(np.isfinite(inner_scores[:, l_idx, :]), axis=1)
                if fin.any():
                    inner_aurocs[l_idx] = readers.macro_auroc(inner_scores[fin, l_idx, :], y_tr[fin], cls_idx)

    if np.any(np.isfinite(inner_aurocs)):
        return int(np.nanargmax(inner_aurocs))

    # Fallback when inner CV had too few groups per class: strictly training-only standardized separation.
    mu = X_tr_layers.mean(axis=0)
    sd = X_tr_layers.std(axis=0) + 1e-6
    Z_tr = (X_tr_layers - mu[None]) / sd[None]
    if n_classes == 2:
        sep = np.linalg.norm(Z_tr[y_tr == 1].mean(axis=0) - Z_tr[y_tr == 0].mean(axis=0), axis=1)
    else:
        sep = np.mean(
            [np.linalg.norm(Z_tr[y_tr == c].mean(axis=0) - Z_tr[y_tr != c].mean(axis=0), axis=1) for c in range(n_classes)],
            axis=0,
        )
    return int(np.argmax(sep))


def _compute_fold_best_layers(
    X_layers: np.ndarray,
    y_int: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    fold_list: list[np.ndarray],
    seed: int,
) -> list[int]:
    """Select the best layer strictly inside each outer training fold."""
    best_layers: list[int] = []
    for f_idx, te_groups in enumerate(fold_list):
        te = np.isin(groups, te_groups)
        tr = ~te
        if not te.any() or not tr.any():
            best_layers.append(-1)
            continue
        if n_classes == 2:
            if not (tr & (y_int == 1)).any() or not (tr & (y_int == 0)).any():
                best_layers.append(-1)
                continue
        elif np.unique(y_int[tr]).size < n_classes:
            best_layers.append(-1)
            continue
        best_layers.append(
            _select_best_layer_inner(X_layers[tr], y_int[tr], groups[tr], n_classes, seed + 1_009 + f_idx)
        )
    return best_layers


def _nested_cv_reader(
    name: str,
    X_layers: np.ndarray,
    y_int: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    fold_list: list[np.ndarray],
    fold_best_layers: list[int],
    boot: int,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Nested grouped k-fold CV: fit ``name`` on the per-fold inner-selected layer, score outer test fold."""
    n = X_layers.shape[0]
    rd_proto = readers.make(name)
    ovr_kw = {"seed": seed} if name in readers._SEEDED_READERS else {}

    if n_classes == 2:
        scores = np.full(n, np.nan, dtype=np.float64)
        for f_idx, te_groups in enumerate(fold_list):
            best_l = fold_best_layers[f_idx]
            if best_l < 0:
                continue
            te = np.isin(groups, te_groups)
            tr = ~te
            tr_p = tr & (y_int == 1)
            tr_n = tr & (y_int == 0)
            if not te.any() or not tr_p.any() or not tr_n.any():
                continue
            X_l = X_layers[:, best_l, :]
            rd = readers.make(name, seed=seed).fit(X_l[tr_p], X_l[tr_n])
            scores[te] = rd.score(X_l[te])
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
                "ci_method": "oof_group_bootstrap",
                "nested_cv": True,
                "acc": float(acc),
                "n_records": int(valid.sum()),
                "n_pos": int(pos_m.sum()),
                "n_neg": int(neg_m.sum()),
                "groups": int(np.unique(groups[valid]).size) if valid.any() else 0,
            },
            scores,
        )

    score_mat = np.full((n, n_classes), np.nan, dtype=np.float64)
    for f_idx, te_groups in enumerate(fold_list):
        best_l = fold_best_layers[f_idx]
        if best_l < 0:
            continue
        te = np.isin(groups, te_groups)
        tr = ~te
        if not te.any() or np.unique(y_int[tr]).size < n_classes:
            continue
        X_l = X_layers[:, best_l, :]
        rd = readers.OneVsRestReader(name, **ovr_kw).fit(X_l[tr], y_int[tr])
        score_mat[te] = rd.score(X_l[te])
    valid = np.all(np.isfinite(score_mat), axis=1)
    cls_idx = list(range(n_classes))
    if valid.any():
        a = readers.macro_auroc(score_mat[valid], y_int[valid], cls_idx)
        lo, hi = stats.boot_macro_auroc(score_mat[valid], y_int[valid], groups[valid], n_classes, b=boot, seed=seed)
        acc = readers.macro_balanced_accuracy(score_mat[valid], y_int[valid], cls_idx)
    else:
        a, lo, hi, acc = float("nan"), float("nan"), float("nan"), float("nan")
    return (
        {
            "reader": name,
            "linear": bool(rd_proto.linear),
            "params": rd_proto.params(),
            "auroc": float(a),
            "ci": [float(lo), float(hi)],
            "ci_method": "oof_group_bootstrap",
            "nested_cv": True,
            "acc": float(acc),
            "n_records": int(valid.sum()),
            "groups": int(np.unique(groups[valid]).size) if valid.any() else 0,
        },
        score_mat,
    )


def _efficiency_curve(
    X_layers: np.ndarray,
    y_int: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    seed: int,
    reps: int = 10,
) -> list[dict[str, Any]]:
    """Measure held-out DiffMeans AUROC vs number of training groups (nested layer choice when ``n_l > 1``)."""
    u_groups = np.unique(groups)
    n_groups = int(u_groups.size)
    n_l = int(X_layers.shape[1])
    pure = stats.is_pure_groups(y_int, groups)
    min_train = n_classes if pure else 1
    min_test = n_classes if pure else 1
    ns = [n for n in (1, 2, 4, 8, 16) if min_train <= n <= n_groups - max(2, min_test)]
    rng = np.random.default_rng(seed + 4_201)
    curve: list[dict[str, Any]] = []

    for n_tr in ns:
        vals: list[float] = []
        for rep_idx in range(reps):
            tr_g, te_g = stats.stratified_group_split(y_int, groups, 0.5, rng, n_train=n_tr)
            tr = np.isin(groups, tr_g)
            te = np.isin(groups, te_g)
            if not tr.any() or not te.any():
                continue
            if n_classes == 2:
                tr_p, tr_n = tr & (y_int == 1), tr & (y_int == 0)
                te_p, te_n = te & (y_int == 1), te & (y_int == 0)
                if not tr_p.any() or not tr_n.any() or not te_p.any() or not te_n.any():
                    continue
                best_l = (
                    0
                    if n_l == 1
                    else _select_best_layer_inner(
                        X_layers[tr], y_int[tr], groups[tr], 2, seed + 5_000 + n_tr * 100 + rep_idx
                    )
                )
                X = X_layers[:, best_l, :]
                rd = readers.DiffMeans().fit(X[tr_p], X[tr_n])
                val = stats.auroc(rd.score(X[te_p]), rd.score(X[te_n]))
            else:
                if np.unique(y_int[tr]).size < n_classes or np.unique(y_int[te]).size < 2:
                    continue
                best_l = (
                    0
                    if n_l == 1
                    else _select_best_layer_inner(
                        X_layers[tr], y_int[tr], groups[tr], n_classes, seed + 5_000 + n_tr * 100 + rep_idx
                    )
                )
                X = X_layers[:, best_l, :]
                rd = readers.OneVsRestReader("diff_means").fit(X[tr], y_int[tr])
                val = readers.macro_auroc(rd.score(X[te]), y_int[te], list(range(n_classes)))
            if np.isfinite(val):
                vals.append(float(val))
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            curve.append(
                {
                    "train_groups": int(n_tr),
                    "auroc": float(arr.mean()),
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                    "splits": int(arr.size),
                    "nested_cv": bool(n_l > 1),
                }
            )
    return curve


def _probe_verdict(
    label: str,
    status: str,
    headline: dict[str, Any],
    perm: dict[str, Any] | None,
    text_base: dict[str, Any],
    layer0_base: dict[str, Any],
    n_records: int,
    n_groups: int,
    n_layers: int | None,
    reason_not_checked: str | None = None,
) -> str:
    if status == NOT_CHECKED:
        why = reason_not_checked or "insufficient groups or class samples"
        return (
            f"Not checked for {label!r} ({n_records} records across {n_groups} groups): {why}."
        )

    a = headline["auroc"]
    lo, hi = headline["ci"]
    best_layer = headline["best_layer"]
    layer_str = f" at layer {best_layer} (of {n_layers})" if n_layers is not None else ""
    p_val = perm["p_value"] if perm else float("nan")
    p_str = f", max-layer permutation p={p_val:.4g}" if np.isfinite(p_val) else ""

    parts: list[str] = []
    if status == READS:
        parts.append(
            f"Reads {label!r}{layer_str}: held-out AUROC {a:.2f} (95% group CI [{lo:.2f}, {hi:.2f}], "
            f"n={n_records} records across {n_groups} groups{p_str})."
        )
    else:
        parts.append(
            f"Not read by this reader for {label!r}{layer_str}: held-out linear AUROC {a:.2f} "
            f"(95% group CI [{lo:.2f}, {hi:.2f}], n={n_records} records across {n_groups} groups{p_str}). "
            f"Not read by this reader does not prove absence (non-linear or weaker signals may exist)."
        )

    if text_base.get("available"):
        if text_base.get("by_construction"):
            parts.append("Text baseline is 0.50 by construction (identical text on paired sides).")
        elif text_base.get("auroc") is not None and np.isfinite(text_base["auroc"]):
            ta = text_base["auroc"]
            if np.isfinite(a) and ta >= a - 0.05 and ta >= HEADLINE_READ_AT:
                parts.append(
                    f"Caution: text-only baseline (AUROC {ta:.2f}) is as high as the representation probe; "
                    f"surface text alone may explain this signal."
                )
            else:
                parts.append(f"Text-only baseline AUROC is {ta:.2f}.")

    if layer0_base.get("available") and layer0_base.get("auroc") is not None and np.isfinite(layer0_base["auroc"]):
        l0 = layer0_base["auroc"]
        l0_kind = "token-only embedding" if layer0_base.get("token_only") else "layer_0_out (contextualized, not token-only)"
        if np.isfinite(a) and l0 >= a - 0.05 and l0 >= HEADLINE_READ_AT:
            if layer0_base.get("token_only"):
                parts.append(
                    f"Caution: layer-0 baseline ({l0_kind}, AUROC {l0:.2f}) is as high as the best layer; "
                    f"the signal is already present at input/embedding layer 0."
                )
            else:
                parts.append(
                    f"Caution: layer-0 baseline ({l0_kind}, AUROC {l0:.2f}) is as high as the best layer; "
                    f"the signal is already present in layer-0 output."
                )
        else:
            parts.append(f"Layer-0 baseline ({l0_kind}) AUROC is {l0:.2f}.")

    return " ".join(parts)


def probe(
    run: Run,
    label: str,
    *,
    point: str | None = None,
    preset: str = "standard",
    folds: int | None = None,
    boot: int | None = None,
    perms: int | None = None,
    seed: int = 0,
    erase_method: str = "leace",
) -> dict[str, Any]:
    """Run a full probe report card for ``label`` on ``run``.

    Supports binary and multiclass targets, paired and unpaired designs, and 2D or 3D+ tensors.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}")

    t0 = time.time()
    cfg = PRESETS[preset]
    n_folds = int(folds if folds is not None else cfg["folds"])
    n_boot = int(boot if boot is not None else cfg["boot"])
    n_perms = int(perms if perms is not None else cfg["perms"])
    point_name = point or run.primary
    stats.validate_finite(run.tensor(point_name), point=point_name, run_name=run.manifest.run)

    sub, y_raw = run.labeled_subset(label)
    y_int, classes = stats.encode_labels(y_raw)
    n_classes = len(classes)
    task = "binary" if n_classes == 2 else "multiclass"
    groups = sub.groups()
    u_groups = np.unique(groups)
    n_groups = int(u_groups.size)
    n_records = int(len(sub))
    n_layers = sub.n_layers(point_name)
    has_layers = n_layers is not None
    class_counts = {str(c): int((y_int == idx).sum()) for idx, c in enumerate(classes)}

    # Detect paired structure (binary only)
    paired_indices: tuple[np.ndarray, np.ndarray] | None = None
    paired = False
    n_pairs: int | None = None
    paired_identical = False
    if n_classes == 2:
        pi = sub.paired_indices(label)
        if pi is not None:
            pos_idx, neg_idx = pi
            if np.array_equal(groups[pos_idx], groups[neg_idx]):
                paired = True
                paired_indices = (pos_idx, neg_idx)
                n_pairs = int(len(pos_idx))
                if (
                    2 * len(pos_idx) == len(sub)
                    and any(sub.records[p].text.strip() for p in pos_idx)
                    and all(sub.records[p].text == sub.records[n].text for p, n in zip(pos_idx, neg_idx))
                ):
                    paired_identical = True

    warnings_list: list[str] = []
    if not run.has_grouped_structure():
        warnings_list.append(
            "No shared group structure detected: each record is treated as its own group. "
            "Supply a group column if records share prompts, contexts, or sessions."
        )
    if n_groups < 8:
        warnings_list.append(
            f"Small number of groups (n_groups={n_groups} < 8): group bootstrap intervals and "
            f"permutation p-values have limited resolution."
        )

    # Check sufficiency for statistical evaluation
    reason_not_checked: str | None = None
    pure = stats.is_pure_groups(y_int, groups) if n_groups > 0 else False
    if n_classes < 2:
        reason_not_checked = f"only {n_classes} distinct class present for label {label!r}"
    elif n_groups < 4:
        reason_not_checked = f"fewer than 4 groups available (n_groups={n_groups})"
    elif any((y_int == c).sum() < 2 for c in range(n_classes)):
        reason_not_checked = "at least one class has fewer than 2 records"
    elif pure and any(np.unique(groups[y_int == c]).size < 2 for c in range(n_classes)):
        reason_not_checked = "at least one class appears in fewer than 2 groups"

    eff_folds = max(2, min(n_folds, n_groups)) if n_groups >= 2 else 0

    text_base = baselines.text_baseline(
        sub.texts(),
        y_int,
        groups,
        paired_identical=paired_identical,
        folds=max(2, eff_folds),
        seed=seed,
        boot=n_boot,
    )
    layer0_base = baselines.layer0_baseline(
        sub,
        label,
        point=point_name,
        folds=max(2, eff_folds),
        seed=seed,
        boot=n_boot,
    )

    if reason_not_checked is not None:
        headline = {
            "auroc": float("nan"),
            "best_layer_auroc": float("nan"),
            "nested_cv": False,
            "ci": [float("nan"), float("nan")],
            "ci_method": "oof_group_bootstrap",
            "acc": float("nan"),
            "paired_share": None,
            "paired_p_value": None,
            "paired_test": None,
            "best_layer": None,
            "status": NOT_CHECKED,
            "n_records": n_records,
            "groups": n_groups,
            "folds": eff_folds,
        }
        return {
            "what": "probe",
            "run": run.manifest.run,
            "label": label,
            "point": point_name,
            "preset": preset,
            "task": task,
            "classes": [stats.to_json_scalar(c) for c in classes],
            "class_counts": class_counts,
            "paired": paired,
            "n_pairs": n_pairs,
            "n_records": n_records,
            "groups": n_groups,
            "n_layers": n_layers,
            "headline": headline,
            "by_layer": [],
            "permutation": None,
            "baselines": {"text": text_base, "layer0": layer0_base},
            "battery": [],
            "efficiency": None,
            "erase": None,
            "sensitivity": None,
            "post_selection_layer_choice": None,
            "warnings": warnings_list + [f"Not checked: {reason_not_checked}."],
            "verdict": _probe_verdict(
                label,
                NOT_CHECKED,
                headline,
                None,
                text_base,
                layer0_base,
                n_records,
                n_groups,
                n_layers,
                reason_not_checked=reason_not_checked,
            ),
            "cost": {"seconds": round(time.time() - t0, 2)},
        }

    # Build (N, L, D) view of the tensor
    arr = sub.tensor(point_name)
    if arr.ndim == 2:
        X_layers = arr[:, None, :].astype(np.float64, copy=False)
        n_l = 1
    else:
        n_l = int(arr.shape[1])
        X_layers = arr.reshape(n_records, n_l, -1).astype(np.float64, copy=False)

    # Max-layer permutation test (also yields held-out AUROC per layer)
    perm = stats.permutation_test_layers(
        X_layers,
        y_int,
        groups,
        paired_indices=paired_indices,
        n_perm=n_perms,
        folds=eff_folds,
        seed=seed,
    )
    best_l_idx = int(perm["best_layer"])
    best_layer_out = best_l_idx if has_layers else None
    by_layer = (
        [{"layer": int(l), "auroc": float(a)} for l, a in enumerate(perm["observed_per_layer"])]
        if has_layers
        else []
    )
    if has_layers and n_l > 1:
        warnings_list.append(
            f"Best layer (layer {best_l_idx}) was selected from {n_l} layers; "
            f"max-layer permutation correction across all {n_l} layers was applied (p={perm['p_value']:.4g}) "
            f"and headline/battery/efficiency metrics use nested CV to avoid post-selection bias."
        )

    # Full-CV evaluation at best_l_idx, plus nested-CV headline & battery evaluation when n_l > 1
    X_best = X_layers[:, best_l_idx, :]
    fold_list = stats.kfold_groups(groups, eff_folds, np.random.default_rng(seed))
    best_layer_res, best_layer_scores = readers.cv_oof_scores(
        "diff_means", X_best, y_int, groups, n_classes, fold_list, n_boot, seed
    )
    fold_best_layers: list[int] | None = None
    if n_l > 1:
        fold_best_layers = _compute_fold_best_layers(X_layers, y_int, groups, n_classes, fold_list, seed)
        head_res, head_scores = _nested_cv_reader(
            "diff_means", X_layers, y_int, groups, n_classes, fold_list, fold_best_layers, n_boot, seed
        )
        used_nested_cv = True
    else:
        head_res, head_scores = best_layer_res, best_layer_scores
        head_res = {**head_res, "ci_method": "oof_group_bootstrap", "nested_cv": False}
        used_nested_cv = False

    p_share: float | None = None
    paired_p_val: float | None = None
    paired_test: dict[str, Any] | None = None
    if paired and paired_indices is not None and n_classes == 2:
        pos_idx, neg_idx = paired_indices
        sp_pair = head_scores[pos_idx]
        sn_pair = head_scores[neg_idx]
        valid_p = np.isfinite(sp_pair) & np.isfinite(sn_pair)
        if valid_p.any():
            p_share = float(stats.paired_share(sp_pair[valid_p], sn_pair[valid_p]))
            diffs = sp_pair[valid_p] - sn_pair[valid_p]
            g_pair = groups[pos_idx[valid_p]]
            lo_d, hi_d = stats.boot_mean(diffs, g_pair, b=max(200, min(n_boot, stats.BOOT)), seed=seed)
            paired_p_val = float(perm["p_value"])
            # The p is the headline's max-over-layers permutation p (the permutation keeps pairs and
            # groups together), not a second test. The bootstrap interval of the mean difference is
            # descriptive only: out-of-fold differences share fold readers, so it excludes 0 under the
            # null far more often than 5% of the time.
            paired_test = {
                "mean": float(np.mean(diffs)),
                "ci": [float(lo_d), float(hi_d)],
                "ci_method": "oof_group_bootstrap_descriptive",
                "ci_is_test": False,
                "p_value": paired_p_val,
                "p_value_source": "headline.max_layer_permutation",
                "method": "paired_group_permutation_layers",
                "n_groups": int(np.unique(g_pair).size),
                "n_perm": int(perm["n_perm"]),
                "corrected_for_layers": int(perm["corrected_for_layers"]),
            }

    a_head = float(head_res["auroc"])
    ci_head = head_res["ci"]
    p_val = float(perm["p_value"])
    if np.isfinite(a_head) and np.isfinite(ci_head[0]) and np.isfinite(p_val) and a_head >= HEADLINE_READ_AT and ci_head[0] > 0.5 and p_val < ALPHA:
        status = READS
    else:
        status = NOT_READ

    headline = {
        "auroc": a_head,
        "best_layer_auroc": float(best_layer_res["auroc"]),
        "nested_cv": used_nested_cv,
        "ci": ci_head,
        "ci_method": "oof_group_bootstrap",
        "acc": float(head_res["acc"]),
        "paired_share": p_share,
        "paired_p_value": paired_p_val,
        "paired_test": paired_test,
        "best_layer": best_layer_out,
        "status": status,
        "n_records": int(head_res["n_records"]),
        "groups": int(head_res["groups"]),
        "folds": int(len(fold_list)),
    }

    # Control baseline warnings
    if (
        text_base.get("available")
        and not text_base.get("by_construction")
        and text_base.get("auroc") is not None
        and np.isfinite(text_base["auroc"])
        and np.isfinite(a_head)
        and text_base["auroc"] >= a_head - 0.05
        and text_base["auroc"] >= HEADLINE_READ_AT
    ):
        warnings_list.append(
            f"Text-only baseline (AUROC {text_base['auroc']:.2f}) is comparable to or exceeds "
            f"the representation probe (AUROC {a_head:.2f}): surface text may explain the signal."
        )
    if (
        layer0_base.get("available")
        and layer0_base.get("auroc") is not None
        and np.isfinite(layer0_base["auroc"])
        and np.isfinite(a_head)
        and layer0_base["auroc"] >= a_head - 0.05
        and layer0_base["auroc"] >= HEADLINE_READ_AT
    ):
        l0_desc = "token-only embedding" if layer0_base.get("token_only") else "layer_0_out (contextualized, not token-only)"
        warnings_list.append(
            f"Layer-0 baseline ({l0_desc}, AUROC {layer0_base['auroc']:.2f}) is comparable to the best layer "
            f"(AUROC {a_head:.2f}): the signal is already present at layer 0."
        )

    # Reader battery: nested CV when n_l > 1 so multi-layer selection cannot inflate battery AUROCs
    battery_rows: list[dict[str, Any]] = []
    for rd_name in cfg["battery"]:
        if n_l > 1:
            assert fold_best_layers is not None
            if rd_name == "diff_means":
                battery_rows.append(head_res)
            else:
                res_r, _ = _nested_cv_reader(
                    rd_name, X_layers, y_int, groups, n_classes, fold_list, fold_best_layers, n_boot, seed
                )
                battery_rows.append(res_r)
        else:
            if rd_name == "diff_means":
                battery_rows.append(head_res)
            else:
                res_r, _ = readers.cv_oof_scores(rd_name, X_best, y_int, groups, n_classes, fold_list, n_boot, seed)
                battery_rows.append({**res_r, "ci_method": "oof_group_bootstrap", "nested_cv": False})

    # Optional efficiency curve (selects layer strictly inside each training split when n_l > 1)
    eff_out = (
        _efficiency_curve(X_layers, y_int, groups, n_classes, seed=seed)
        if cfg["run_efficiency"]
        else None
    )

    post_sel_flag = bool(has_layers and n_l > 1)

    # Optional erasure report (runs on selected best_l_idx when multi-layer -> explicitly flagged)
    erase_out = None
    if cfg["run_erase"]:
        erase_out = erase.erase_report(
            sub,
            label,
            method=erase_method,
            point=point_name,
            layers=[best_l_idx] if has_layers else None,
            battery=cfg["battery"],
            reps=cfg["erase_reps"],
            folds=eff_folds,
            seed=seed,
            boot=n_boot,
        )
        erase_out["post_selection_layer_choice"] = post_sel_flag
        if post_sel_flag:
            erase_out["selected_layer"] = best_l_idx
            erase_out["warnings"].append(
                f"Evaluated on globally selected best layer {best_l_idx} (post_selection_layer_choice): "
                f"before-erasure AUROC reflects layer selection across {n_l} layers."
            )

    # Optional sensitivity check (runs on selected best_l_idx when multi-layer -> explicitly flagged)
    sens_out = None
    if cfg["run_sensitivity"]:
        sens_out = sensitivity.sensitivity(
            sub,
            point=point_name,
            layers=[best_l_idx] if has_layers else None,
            folds=eff_folds,
            seed=seed,
            boot=n_boot,
        )
        sens_out["post_selection_layer_choice"] = post_sel_flag
        if post_sel_flag:
            sens_out["selected_layer"] = best_l_idx
            sens_out["warnings"].append(
                f"Evaluated on globally selected best layer {best_l_idx} (post_selection_layer_choice)."
            )

    post_selection_summary = {
        "battery": False,
        "efficiency": False,
        "erase": bool(erase_out is not None and post_sel_flag),
        "sensitivity": bool(sens_out is not None and post_sel_flag),
        "selected_layer": best_layer_out,
    }

    verdict = _probe_verdict(
        label,
        status,
        headline,
        perm,
        text_base,
        layer0_base,
        n_records,
        n_groups,
        n_layers,
    )

    return {
        "what": "probe",
        "run": run.manifest.run,
        "label": label,
        "point": point_name,
        "preset": preset,
        "task": task,
        "classes": [stats.to_json_scalar(c) for c in classes],
        "class_counts": class_counts,
        "paired": paired,
        "n_pairs": n_pairs,
        "n_records": n_records,
        "groups": n_groups,
        "n_layers": n_layers,
        "headline": headline,
        "by_layer": by_layer,
        "permutation": perm,
        "baselines": {"text": text_base, "layer0": layer0_base},
        "battery": battery_rows,
        "efficiency": eff_out,
        "erase": erase_out,
        "sensitivity": sens_out,
        "post_selection_layer_choice": post_selection_summary,
        "warnings": warnings_list,
        "verdict": verdict,
        "cost": {"seconds": round(time.time() - t0, 2)},
    }
