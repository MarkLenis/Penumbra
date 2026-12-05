"""Group-aware statistics, bootstrap intervals, paired sign-flip tests, and max-layer permutations.

Every estimator treats the ``group`` as the unit of independence: train/test folds never split a group,
bootstrap intervals resample whole groups with replacement, and permutation tests respect group boundaries
(flipping all pairs within a group together, permuting labels within mixed groups, or permuting group-level
labels when groups are pure).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

BOOT = 2000


def to_json_scalar(val: Any) -> Any:
    """Convert NumPy scalar values to native Python scalars for JSON serialization."""
    return val.item() if isinstance(val, np.generic) else val


def validate_finite(
    arr: np.ndarray,
    *,
    point: str,
    layers: Sequence[int] | None = None,
    run_name: str | None = None,
) -> None:
    """Raise ``ValueError`` with point/layer context if ``arr`` contains any NaN or Inf values."""
    checked = np.asarray(arr)
    if layers is not None and checked.ndim >= 3:
        orig_layers = [int(l) for l in layers]
        checked = checked[:, orig_layers]
    elif checked.ndim >= 3:
        orig_layers = list(range(int(checked.shape[1])))
    else:
        orig_layers = []

    if np.all(np.isfinite(checked)):
        return

    n_bad = int(checked.size - np.count_nonzero(np.isfinite(checked)))
    run_ctx = f" in run {run_name!r}" if run_name else ""
    if checked.ndim >= 3:
        bad_layers = [
            orig_l for pos, orig_l in enumerate(orig_layers) if not np.all(np.isfinite(checked[:, pos]))
        ]
        raise ValueError(
            f"tensor point {point!r}{run_ctx} contains {n_bad} non-finite (NaN/Inf) value(s) at layer(s) {bad_layers}"
        )
    raise ValueError(
        f"tensor point {point!r}{run_ctx} contains {n_bad} non-finite (NaN/Inf) value(s)"
    )


def _label_eq(val: Any, target: Any) -> bool:
    v = to_json_scalar(val)
    t = to_json_scalar(target)
    if isinstance(v, bool) or isinstance(t, bool):
        return isinstance(v, bool) and isinstance(t, bool) and v == t
    return bool(v == t)


def resolve_binary_labels(
    vals: Sequence[Any],
    pos_value: Any = None,
    neg_value: Any = None,
) -> tuple[list[int], np.ndarray, Any, Any]:
    """Resolve raw label values into binary ``(keep_idx, y_bin, pos_value, neg_value)``.

    Preserves bool vs int distinction (``{False, True}`` -> ``neg=False, pos=True``;
    ``{0, 1}`` -> ``neg=0, pos=1``).
    """
    clean_vals = [to_json_scalar(v) for v in vals]
    seen: set[tuple[type, Any]] = set()
    unique_vals: list[Any] = []
    for v in clean_vals:
        key = (type(v), v)
        if key not in seen:
            seen.add(key)
            unique_vals.append(v)

    types = {type(v) for v in unique_vals}
    if len(unique_vals) == 2 and types == {bool}:
        classes = [False, True]
    elif len(unique_vals) == 2 and types == {int} and set(unique_vals) == {0, 1}:
        classes = [0, 1]
    elif len(types) == 1:
        try:
            classes = sorted(unique_vals)
        except TypeError:
            classes = sorted(unique_vals, key=str)
    else:
        classes = sorted(unique_vals, key=lambda x: (type(x).__name__, str(x)))

    if pos_value is None and neg_value is None:
        if len(classes) != 2:
            raise ValueError(
                f"expected 2 distinct label values, got {len(classes)} ({classes}); "
                f"specify pos_value and neg_value for binary resolution"
            )
        neg_value, pos_value = classes[0], classes[1]
        keep_idx = list(range(len(clean_vals)))
        y_bin = np.array([1 if _label_eq(v, pos_value) else 0 for v in clean_vals], dtype=np.int8)
    elif pos_value is not None and neg_value is not None:
        keep_idx = []
        ys: list[int] = []
        for idx, v in enumerate(clean_vals):
            if _label_eq(v, pos_value):
                keep_idx.append(idx)
                ys.append(1)
            elif _label_eq(v, neg_value):
                keep_idx.append(idx)
                ys.append(0)
        y_bin = np.array(ys, dtype=np.int8)
    elif pos_value is not None:
        if len(classes) == 2 and any(_label_eq(c, pos_value) for c in classes):
            neg_value = [c for c in classes if not _label_eq(c, pos_value)][0]
        else:
            neg_value = f"!={pos_value}"
        keep_idx = list(range(len(clean_vals)))
        y_bin = np.array([1 if _label_eq(v, pos_value) else 0 for v in clean_vals], dtype=np.int8)
    else:
        if len(classes) == 2 and any(_label_eq(c, neg_value) for c in classes):
            pos_value = [c for c in classes if not _label_eq(c, neg_value)][0]
        else:
            pos_value = f"!={neg_value}"
        keep_idx = list(range(len(clean_vals)))
        y_bin = np.array([0 if _label_eq(v, neg_value) else 1 for v in clean_vals], dtype=np.int8)

    n_pos = int((y_bin == 1).sum())
    n_neg = int((y_bin == 0).sum())
    if n_pos < 1 or n_neg < 1:
        raise ValueError(
            f"binary label needs both positive and negative records (got n_pos={n_pos}, n_neg={n_neg})"
        )
    return keep_idx, y_bin, pos_value, neg_value


def encode_labels(y: Sequence[Any]) -> tuple[np.ndarray, list[Any]]:
    """Map arbitrary label values to contiguous integers ``0..C-1`` and return ``(y_int, classes)``.

    For binary boolean or ``{0, 1}`` labels, ``False``/``0`` maps to ``0`` and ``True``/``1`` maps to ``1``.
    """
    raw = [v.item() if isinstance(v, np.generic) else v for v in y]
    if not raw:
        return np.empty(0, dtype=np.int64), []

    # Preserve distinct Python values cleanly (avoiding bool/int hash collision when mixed)
    unique_vals: list[Any] = []
    seen: set[tuple[type, Any]] = set()
    for v in raw:
        key = (type(v), v)
        if key not in seen:
            seen.add(key)
            unique_vals.append(v)

    types = {type(v) for v in unique_vals}
    if len(unique_vals) == 2 and types == {bool}:
        classes = [False, True]
    elif len(unique_vals) == 2 and types == {int} and set(unique_vals) == {0, 1}:
        classes = [0, 1]
    elif len(types) == 1:
        try:
            classes = sorted(unique_vals)
        except TypeError:
            classes = sorted(unique_vals, key=str)
    else:
        classes = sorted(unique_vals, key=lambda x: (type(x).__name__, str(x)))

    lookup = {(type(c), c): idx for idx, c in enumerate(classes)}
    y_int = np.array([lookup[(type(v), v)] for v in raw], dtype=np.int64)
    return y_int, classes


def auroc(pos, neg) -> float:
    """Probability that a random positive scores above a random negative; ties count one half."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    if not np.all(np.isfinite(s)):
        return float("nan")
    n = s.size
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(n, dtype=np.float64)
    if n <= 1 or np.all(sorted_s[1:] != sorted_s[:-1]):
        ranks[order] = np.arange(1.0, n + 1.0, dtype=np.float64)
    else:
        diff = np.empty(n + 1, dtype=bool)
        diff[0] = True
        diff[1:-1] = sorted_s[1:] != sorted_s[:-1]
        diff[-1] = True
        starts = np.flatnonzero(diff)
        avg = 0.5 * (starts[:-1] + starts[1:] - 1.0) + 1.0
        counts = starts[1:] - starts[:-1]
        ranks[order] = np.repeat(avg, counts)
    n_pos = pos.size
    n_neg = neg.size
    r_pos = float(ranks[:n_pos].sum())
    return float((r_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def balanced_accuracy(pos, neg, threshold: float = 0.0) -> float:
    """Mean of the true-positive rate (score > threshold) and true-negative rate (score <= threshold)."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    return float(((pos > threshold).mean() + (neg <= threshold).mean()) / 2.0)


def paired_share(pos, neg) -> float:
    """Share of paired records whose class-1 side scores higher than its matched class-0 partner."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    return float((pos > neg).mean())


def group_splits(groups, n_train: int, reps: int, rng) -> list[tuple[np.ndarray, np.ndarray]]:
    """``reps`` random splits of the distinct groups: ``n_train`` groups to train, the rest to test."""
    gs = np.unique(np.asarray(groups))
    return [(p[:n_train], p[n_train:]) for p in (rng.permutation(gs) for _ in range(reps))]


def kfold_groups(groups, k: int, rng) -> list[np.ndarray]:
    """Shuffle distinct groups and partition them into up to ``k`` non-empty test folds."""
    gs = np.unique(np.asarray(groups))
    if gs.size == 0:
        return []
    k_eff = max(1, min(int(k), int(gs.size)))
    return [fold for fold in np.array_split(rng.permutation(gs), k_eff) if fold.size > 0]


def is_pure_groups(y_int: np.ndarray, groups: np.ndarray) -> bool:
    """Return True if every group contains only a single class label."""
    y_int = np.asarray(y_int)
    groups = np.asarray(groups)
    for g in np.unique(groups):
        if np.unique(y_int[groups == g]).size > 1:
            return False
    return True


def stratified_group_split(
    y_int: np.ndarray,
    groups: np.ndarray,
    train_frac: float,
    rng: np.random.Generator,
    *,
    n_train: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split unique groups into ``(train_groups, test_groups)``, preserving classes when groups are pure."""
    y_int = np.asarray(y_int)
    groups = np.asarray(groups)
    gs = np.unique(groups)
    if gs.size < 2:
        return gs, np.empty(0, dtype=gs.dtype)

    target_train = int(n_train) if n_train is not None else int(round(gs.size * train_frac))
    target_train = max(1, min(int(gs.size) - 1, target_train))

    if not is_pure_groups(y_int, groups):
        perm = rng.permutation(gs)
        return perm[:target_train], perm[target_train:]

    # Groups are pure: stratify group selection across classes so both train and test see every class.
    by_class: dict[int, np.ndarray] = {}
    for g in gs:
        cls = int(y_int[groups == g][0])
        by_class.setdefault(cls, []).append(g)  # type: ignore[arg-type]
    cls_groups = {c: rng.permutation(np.array(v, dtype=gs.dtype)) for c, v in by_class.items()}
    classes = sorted(cls_groups)
    if any(len(cls_groups[c]) < 2 for c in classes) or target_train < len(classes) or (gs.size - target_train) < len(classes):
        perm = rng.permutation(gs)
        return perm[:target_train], perm[target_train:]

    tr_parts: list[np.ndarray] = []
    te_parts: list[np.ndarray] = []
    counts = {c: max(1, min(len(cls_groups[c]) - 1, int(round(len(cls_groups[c]) * target_train / gs.size)))) for c in classes}
    # Adjust counts to hit target_train exactly while keeping >=1 in train and >=1 in test per class
    diff = target_train - sum(counts.values())
    order = list(rng.permutation(classes))
    while diff != 0:
        changed = False
        for c in order:
            if diff > 0 and counts[c] < len(cls_groups[c]) - 1:
                counts[c] += 1
                diff -= 1
                changed = True
            elif diff < 0 and counts[c] > 1:
                counts[c] -= 1
                diff += 1
                changed = True
            if diff == 0:
                break
        if not changed:
            break
    for c in classes:
        arr = cls_groups[c]
        k_c = counts[c]
        tr_parts.append(arr[:k_c])
        te_parts.append(arr[k_c:])
    return np.concatenate(tr_parts), np.concatenate(te_parts)


def boot_auroc(
    pos,
    neg,
    gpos,
    gneg,
    b: int = BOOT,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of the AUROC, resampling groups with replacement."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    gpos = np.asarray(gpos)
    gneg = np.asarray(gneg)
    gs = np.unique(np.concatenate([gpos, gneg]))
    if gs.size == 0 or pos.size == 0 or neg.size == 0:
        return float("nan"), float("nan")
    by_p = [pos[gpos == g] for g in gs]
    by_n = [neg[gneg == g] for g in gs]
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    n_g = gs.size
    for _ in range(int(b)):
        pick = rng.integers(0, n_g, size=n_g)
        p_chunks = [by_p[i] for i in pick if by_p[i].size > 0]
        n_chunks = [by_n[i] for i in pick if by_n[i].size > 0]
        if p_chunks and n_chunks:
            a = auroc(np.concatenate(p_chunks), np.concatenate(n_chunks))
            if np.isfinite(a):
                draws.append(a)
    if not draws:
        return float("nan"), float("nan")
    alpha = (1.0 - level) / 2.0
    lo, hi = np.percentile(draws, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(lo), float(hi)


def boot_macro_auroc(
    scores_matrix: np.ndarray,
    y_int: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    b: int = BOOT,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of macro one-vs-rest AUROC, resampling groups with replacement."""
    scores_matrix = np.asarray(scores_matrix, dtype=np.float64)
    y_int = np.asarray(y_int, dtype=np.int64)
    groups = np.asarray(groups)
    gs = np.unique(groups)
    if gs.size == 0 or scores_matrix.shape[0] == 0 or n_classes < 2:
        return float("nan"), float("nan")
    by_s = [scores_matrix[groups == g] for g in gs]
    by_y = [y_int[groups == g] for g in gs]
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    n_g = gs.size
    for _ in range(int(b)):
        pick = rng.integers(0, n_g, size=n_g)
        S = np.vstack([by_s[i] for i in pick])
        Y = np.concatenate([by_y[i] for i in pick])
        per_cls: list[float] = []
        for c in range(n_classes):
            m = Y == c
            if m.any() and (~m).any():
                val = auroc(S[m, c], S[~m, c])
                if np.isfinite(val):
                    per_cls.append(val)
        if len(per_cls) >= 2:
            draws.append(float(np.mean(per_cls)))
    if not draws:
        return float("nan"), float("nan")
    alpha = (1.0 - level) / 2.0
    lo, hi = np.percentile(draws, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(lo), float(hi)


def boot_mean(
    values,
    groups,
    b: int = BOOT,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of the mean of values, resampling groups with replacement."""
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    gs = np.unique(groups)
    if gs.size == 0 or values.size == 0:
        return float("nan"), float("nan")
    sums = np.array([values[groups == g].sum() for g in gs], dtype=np.float64)
    cnts = np.array([(groups == g).sum() for g in gs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, gs.size, size=(int(b), gs.size))
    draws = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.percentile(draws, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(lo), float(hi)


def sign_flip_p(
    diffs,
    groups,
    *,
    n_flips: int = 2000,
    seed: int = 0,
    two_sided: bool = True,
) -> dict[str, Any]:
    """Paired group-level sign-flip randomization test on independent paired score differences.

    All pairs belonging to the same group receive the same random ``+1``/``-1`` sign flip simultaneously,
    preserving within-group dependence.

    Note: assumes group-level score differences are independent/exchangeable under the null. Do NOT apply
    directly to out-of-fold scores from cross-validated readers (shared fold models induce dependence and
    inflate false positives); use :func:`permutation_test_layers` with ``paired_indices`` instead.
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    groups = np.asarray(groups)
    if diffs.size == 0 or diffs.size != groups.size or not np.all(np.isfinite(diffs)):
        return {
            "mean": float("nan"),
            "ci": [float("nan"), float("nan")],
            "p_value": float("nan"),
            "n_groups": 0,
            "n_flips": int(n_flips),
            "two_sided": bool(two_sided),
        }
    gs = np.unique(groups)
    sums = np.array([diffs[groups == g].sum() for g in gs], dtype=np.float64)
    cnts = np.array([(groups == g).sum() for g in gs], dtype=np.float64)
    total_n = float(cnts.sum())
    obs = float(sums.sum() / total_n)

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_flips), gs.size))
    null_means = (signs @ sums) / total_n
    tol = 1e-12 * max(1.0, abs(obs))
    if two_sided:
        count = int(np.sum(np.abs(null_means) >= abs(obs) - tol))
    else:
        count = int(np.sum(null_means >= obs - tol))
    p_value = float((1 + count) / (1 + int(n_flips)))
    lo, hi = boot_mean(diffs, groups, b=max(500, min(int(n_flips), BOOT)), seed=seed)
    return {
        "mean": obs,
        "ci": [lo, hi],
        "p_value": p_value,
        "n_groups": int(gs.size),
        "n_flips": int(n_flips),
        "two_sided": bool(two_sided),
    }


def _validate_paired_indices(
    paired_indices: tuple[Sequence[int], Sequence[int]],
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pos_idx = np.asarray(paired_indices[0], dtype=np.int64)
    neg_idx = np.asarray(paired_indices[1], dtype=np.int64)
    if pos_idx.size != neg_idx.size:
        raise ValueError("paired_indices must contain two index sequences of equal length")
    if pos_idx.size > 0 and not np.array_equal(groups[pos_idx], groups[neg_idx]):
        raise ValueError("paired_indices pos_idx and neg_idx must belong to the same group for every pair")
    return pos_idx, neg_idx


def _partition_pure_mixed(
    group_indices: list[np.ndarray],
    y_int: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    pure_indices: list[np.ndarray] = []
    pure_labels: list[int] = []
    mixed_indices: list[np.ndarray] = []
    for idx in group_indices:
        if idx.size == 0:
            continue
        u_y = np.unique(y_int[idx])
        if u_y.size == 1:
            pure_indices.append(idx)
            pure_labels.append(int(u_y[0]))
        else:
            mixed_indices.append(idx)
    return pure_indices, np.array(pure_labels, dtype=np.int64), mixed_indices


def _generate_group_permutations(
    y_int: np.ndarray,
    groups: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
    paired_indices: tuple[Sequence[int], Sequence[int]] | None = None,
) -> np.ndarray:
    """Return integer label matrix of shape ``(n_perm + 1, N)`` with observed labels at row 0."""
    n = y_int.size
    y_perms = np.empty((n_perm + 1, n), dtype=np.int64)
    y_perms[0] = y_int

    if paired_indices is not None:
        pos_idx, neg_idx = _validate_paired_indices(paired_indices, groups)
        pair_groups = groups[pos_idx]
        u_pg = np.unique(pair_groups)
        pg_pos = [pos_idx[pair_groups == g] for g in u_pg]
        pg_neg = [neg_idx[pair_groups == g] for g in u_pg]
        in_pairs = np.zeros(n, dtype=bool)
        in_pairs[pos_idx] = True
        in_pairs[neg_idx] = True
        leftover_by_g = [np.flatnonzero((groups == g) & (~in_pairs)) for g in np.unique(groups)]
        left_pure, left_pure_labels, left_mixed = _partition_pure_mixed(leftover_by_g, y_int)

        flips = rng.random(size=(n_perm, u_pg.size)) < 0.5
        for p in range(n_perm):
            yp = y_int.copy()
            for gi, do_flip in enumerate(flips[p]):
                if do_flip:
                    pi, ni = pg_pos[gi], pg_neg[gi]
                    yp[pi], yp[ni] = y_int[ni], y_int[pi]
            for idx in left_mixed:
                yp[idx] = rng.permutation(y_int[idx])
            if len(left_pure) >= 2:
                perm_gl = rng.permutation(left_pure_labels)
                for idx, lbl in zip(left_pure, perm_gl):
                    yp[idx] = lbl
            y_perms[p + 1] = yp
        return y_perms

    gs = np.unique(groups)
    g_indices = [np.flatnonzero(groups == g) for g in gs]
    pure_indices, pure_labels, mixed_indices = _partition_pure_mixed(g_indices, y_int)
    for p in range(n_perm):
        yp = y_int.copy()
        for idx in mixed_indices:
            yp[idx] = rng.permutation(y_int[idx])
        if len(pure_indices) >= 2:
            perm_gl = rng.permutation(pure_labels)
            for idx, lbl in zip(pure_indices, perm_gl):
                yp[idx] = lbl
        y_perms[p + 1] = yp
    return y_perms


def _eval_binary_layer_perms(
    X_layer: np.ndarray,
    y_perms: np.ndarray,
    folds_masks: list[tuple[np.ndarray, np.ndarray]],
    pos_class: int = 1,
    fold_valid: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Vectorized held-out group k-fold DiffMeans AUROC across all ``P`` label permutations for one layer."""
    n, _ = X_layer.shape
    n_total = y_perms.shape[0]
    scores = np.full((n, n_total), np.nan, dtype=np.float64)
    is_pos = y_perms == pos_class  # (P, N)

    for f_idx, (tr, te) in enumerate(folds_masks):
        pos_tr = is_pos[:, tr]  # (P, n_tr)
        neg_tr = ~pos_tr
        c_pos = pos_tr.sum(axis=1)  # (P,)
        c_neg = neg_tr.sum(axis=1)  # (P,)
        valid = (c_pos > 0) & (c_neg > 0)
        if fold_valid is not None:
            valid &= fold_valid[f_idx]
        if not np.any(valid):
            continue

        X_tr = X_layer[tr]
        X_te = X_layer[te]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-6
        Z_tr = (X_tr - mu) / sd
        Z_te = (X_te - mu) / sd

        M_p = pos_tr[valid] / c_pos[valid, None]
        M_n = neg_tr[valid] / c_neg[valid, None]

        mean_p = M_p @ Z_tr  # (n_valid, D)
        mean_n = M_n @ Z_tr  # (n_valid, D)
        W = mean_p - mean_n
        norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-12
        W = W / norms
        b = 0.5 * np.sum((mean_p + mean_n) * W, axis=1)
        scores[np.ix_(te, valid)] = Z_te @ W.T - b[None, :]

    out = np.empty(n_total, dtype=np.float64)
    for p in range(n_total):
        fin = np.isfinite(scores[:, p])
        m = is_pos[p]
        out[p] = auroc(scores[fin & m, p], scores[fin & (~m), p])
    return out


def permutation_test_layers(
    X_layers: np.ndarray,
    y: Sequence[Any],
    groups: Sequence[Any],
    *,
    paired_indices: tuple[Sequence[int], Sequence[int]] | None = None,
    n_perm: int = 200,
    folds: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Group-respecting max-layer permutation test using held-out group k-fold ``DiffMeans`` AUROC.

    Corrects for searching over ``L`` layers by computing ``max_l AUROC_perm(l)`` on every permutation.
    Supports both binary and multiclass (macro one-vs-rest AUROC) targets, and both 2D ``(N, D)`` and
    3D+ ``(N, L, ...)`` feature tensors.
    """
    arr = np.asarray(X_layers, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    elif arr.ndim > 3:
        arr = arr.reshape(arr.shape[0], arr.shape[1], -1)
    elif arr.ndim != 3:
        raise ValueError(f"X_layers must have ndim >= 2, got shape {arr.shape}")

    n, n_layers, _ = arr.shape
    y_int, classes = encode_labels(y)
    g = np.asarray(groups)
    if paired_indices is not None:
        _validate_paired_indices(paired_indices, g)
    n_classes = len(classes)
    u_groups = np.unique(g)

    if n == 0 or n_classes < 2 or u_groups.size < 2:
        return {
            "obs_best": float("nan"),
            "best_layer": 0,
            "p_value": float("nan"),
            "corrected_for_layers": int(n_layers),
            "n_perm": int(n_perm),
            "null_mean": float("nan"),
            "null_p95": float("nan"),
            "observed_per_layer": [float("nan")] * int(n_layers),
        }

    # Fold partition depends ONLY on groups (never on y) to preserve exact exchangeability.
    fold_rng = np.random.default_rng(seed)
    fold_groups = kfold_groups(g, folds, fold_rng)
    folds_masks: list[tuple[np.ndarray, np.ndarray]] = []
    for te_g in fold_groups:
        te = np.isin(g, te_g)
        tr = ~te
        if tr.any() and te.any():
            folds_masks.append((tr, te))

    if not folds_masks:
        return {
            "obs_best": float("nan"),
            "best_layer": 0,
            "p_value": float("nan"),
            "corrected_for_layers": int(n_layers),
            "n_perm": int(n_perm),
            "null_mean": float("nan"),
            "null_p95": float("nan"),
            "observed_per_layer": [float("nan")] * int(n_layers),
        }

    perm_rng = np.random.default_rng(seed + 10_007)
    y_perms = _generate_group_permutations(y_int, g, int(n_perm), perm_rng, paired_indices=paired_indices)

    mc_fold_valid: list[np.ndarray] | None = None
    if n_classes > 2:
        # Match OneVsRestReader: skip any fold where any class is absent from training.
        mc_fold_valid = []
        for tr, _ in folds_masks:
            all_present = np.ones(y_perms.shape[0], dtype=bool)
            y_tr_perms = y_perms[:, tr]
            for c in range(n_classes):
                all_present &= np.any(y_tr_perms == c, axis=1)
            mc_fold_valid.append(all_present)

    layer_scores = np.empty((n_layers, int(n_perm) + 1), dtype=np.float64)
    for l_idx in range(n_layers):
        Xl = arr[:, l_idx, :]
        if n_classes == 2:
            layer_scores[l_idx] = _eval_binary_layer_perms(Xl, y_perms, folds_masks, pos_class=1)
        else:
            cls_aurocs = np.empty((n_classes, int(n_perm) + 1), dtype=np.float64)
            for c in range(n_classes):
                cls_aurocs[c] = _eval_binary_layer_perms(
                    Xl, y_perms, folds_masks, pos_class=c, fold_valid=mc_fold_valid
                )
            fin_cnt = np.sum(np.isfinite(cls_aurocs), axis=0)
            layer_scores[l_idx] = np.where(
                fin_cnt > 0,
                np.nansum(cls_aurocs, axis=0) / np.maximum(fin_cnt, 1),
                np.nan,
            )

    obs = layer_scores[:, 0]
    if np.all(np.isnan(obs)):
        return {
            "obs_best": float("nan"),
            "best_layer": 0,
            "p_value": float("nan"),
            "corrected_for_layers": int(n_layers),
            "n_perm": int(n_perm),
            "null_mean": float("nan"),
            "null_p95": float("nan"),
            "observed_per_layer": [float(v) for v in obs],
        }

    best_layer = int(np.nanargmax(obs))
    obs_max = float(obs[best_layer])
    if n_perm > 0:
        perm_block = layer_scores[:, 1:]
        has_fin = np.any(np.isfinite(perm_block), axis=0)
        perm_maxes = np.full(int(n_perm), np.nan, dtype=np.float64)
        if np.any(has_fin):
            perm_maxes[has_fin] = np.nanmax(perm_block[:, has_fin], axis=0)
    else:
        perm_maxes = np.empty(0, dtype=np.float64)
    valid_null = perm_maxes[np.isfinite(perm_maxes)]
    if valid_null.size == 0:
        p_value = float("nan")
        null_mean = float("nan")
        null_p95 = float("nan")
    else:
        count = int(np.sum(valid_null >= obs_max - 1e-12))
        p_value = float((1 + count) / (1 + valid_null.size))
        null_mean = float(np.mean(valid_null))
        null_p95 = float(np.percentile(valid_null, 95))

    return {
        "obs_best": obs_max,
        "best_layer": best_layer,
        "p_value": p_value,
        "corrected_for_layers": int(n_layers),
        "n_perm": int(n_perm),
        "null_mean": null_mean,
        "null_p95": null_p95,
        "observed_per_layer": [float(v) for v in obs],
    }
