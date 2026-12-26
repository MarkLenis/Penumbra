"""Compare two Umbra runs: representation drift, cross-run probe transfer, and logits baseline.

Typical use: compare the same prompts captured from two quantizations (e.g. FP16/Q8_0 vs Q4_K_M),
two checkpoints, or two backends. All cross-validation splits and bootstrap confidence intervals
respect ``Record.group`` boundaries so records sharing a context never leak across train and test.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .readers.dom import DiffMeans
from .stats import auroc, boot_auroc, boot_mean, kfold_groups, resolve_binary_labels, to_json_scalar, validate_finite
from ..store.run import Run, _POINT_PREFERENCE, _is_missing_label


def _pick_common_point(run_a: Run, run_b: Run, point: str | None) -> str:
    """Resolve and validate a shared per-record tensor point between two runs."""
    if point is not None:
        if point.endswith(".all"):
            raise ValueError(f"point {point!r} is a variable-length '.all' tensor; pass a per-record point")
        if point not in run_a.tensors or point not in run_b.tensors:
            raise ValueError(
                f"point {point!r} must exist in both runs "
                f"(run_a has {sorted(run_a.tensors)}, run_b has {sorted(run_b.tensors)})"
            )
        return point

    shared = sorted(
        k for k in (set(run_a.tensors) & set(run_b.tensors)) if not k.endswith(".all")
    )
    if not shared:
        raise ValueError(
            f"no common per-record tensor points between runs "
            f"(run_a has {sorted(run_a.tensors)}, run_b has {sorted(run_b.tensors)})"
        )
    prim_a = run_a.manifest.primary or (run_a.primary if run_a.tensors else "")
    prim_b = run_b.manifest.primary or (run_b.primary if run_b.tensors else "")
    if prim_a == prim_b and prim_a in shared:
        return prim_a
    if prim_a in shared:
        return prim_a
    if prim_b in shared:
        return prim_b
    for cand in _POINT_PREFERENCE:
        if cand in shared:
            return cand
    non_logits = [k for k in shared if not k.startswith("logits")]
    return non_logits[0] if non_logits else shared[0]


def _extract_token_ids(entry: Any) -> Any:
    if isinstance(entry, dict):
        if "token_ids" in entry:
            val = entry["token_ids"]
            return list(val) if val is not None else None
        if "ids" in entry:
            val = entry["ids"]
            return list(val) if val is not None else None
    return entry


def _resolve_binary_indices(
    run_a: Run,
    run_b: Run,
    label: str,
    pos_value: Any,
    neg_value: Any,
    warnings: list[str],
) -> tuple[list[int], np.ndarray, Any, Any]:
    """Return ``(indices, y_bin, resolved_pos, resolved_neg)`` on aligned runs."""
    raw_idx: list[int] = []
    raw_vals: list[Any] = []
    b_mismatches = 0
    b_checked = 0
    for i, (ra, rb) in enumerate(zip(run_a.records, run_b.records)):
        if label not in ra.labels or _is_missing_label(ra.labels[label]):
            continue
        va = to_json_scalar(ra.labels[label])
        raw_idx.append(i)
        raw_vals.append(va)
        if label in rb.labels and not _is_missing_label(rb.labels[label]):
            b_checked += 1
            if to_json_scalar(rb.labels[label]) != va:
                b_mismatches += 1

    if not raw_idx:
        raise ValueError(
            f"no aligned records carry a non-empty label {label!r} in run_a "
            f"(available: {run_a.label_names()})"
        )
    if b_mismatches:
        warnings.append(
            f"label {label!r} disagrees between run_a and run_b on {b_mismatches}/{b_checked} "
            f"aligned records; using run_a labels"
        )

    sub_keep, y_bin, res_pos, res_neg = resolve_binary_labels(raw_vals, pos_value, neg_value)
    return [raw_idx[i] for i in sub_keep], y_bin, res_pos, res_neg


def _drift_block(
    A: np.ndarray,
    B: np.ndarray,
    groups: np.ndarray,
    *,
    boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute cosine similarity and relative L2 error with group-bootstrap 95% CIs."""
    n = len(A)
    a64 = np.asarray(A, dtype=np.float64).reshape(n, -1)
    b64 = np.asarray(B, dtype=np.float64).reshape(n, -1)

    norm_a = np.linalg.norm(a64, axis=1)
    norm_b = np.linalg.norm(b64, axis=1)
    dot = np.sum(a64 * b64, axis=1)
    cos = np.clip(dot / np.maximum(norm_a * norm_b, 1e-30), -1.0, 1.0)
    rel = np.linalg.norm(a64 - b64, axis=1) / np.maximum(norm_a, 1e-30)

    cos_ci = boot_mean(cos, groups, b=boot, seed=seed)
    rel_ci = boot_mean(rel, groups, b=boot, seed=seed + 1)
    return {
        "cosine": float(np.mean(cos)),
        "cosine_ci": [float(cos_ci[0]), float(cos_ci[1])],
        "cosine_min": float(np.min(cos)),
        "rel_error": float(np.mean(rel)),
        "rel_error_ci": [float(rel_ci[0]), float(rel_ci[1])],
        "rel_error_max": float(np.max(rel)),
        "n": int(n),
        "groups": int(len(np.unique(groups))),
    }


def _unit_cosine(u: np.ndarray, v: np.ndarray) -> float:
    u64 = np.asarray(u, dtype=np.float64).ravel()
    v64 = np.asarray(v, dtype=np.float64).ravel()
    denom = float(max(float(np.linalg.norm(u64) * np.linalg.norm(v64)), 1e-30))
    return float(np.clip(np.dot(u64, v64) / denom, -1.0, 1.0))


def _transfer_block(
    Xa: np.ndarray,
    Xb: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    fold_groups: list[np.ndarray],
    *,
    boot: int,
    seed: int,
) -> dict[str, Any]:
    """Strictly grouped k-fold probe evaluation and A<->B transfer using DiffMeans."""
    n = len(y)
    xa2 = np.ascontiguousarray(Xa.reshape(n, -1), dtype=np.float32)
    xb2 = np.ascontiguousarray(Xb.reshape(n, -1), dtype=np.float32)

    oof_aa = np.full(n, np.nan, dtype=np.float64)
    oof_bb = np.full(n, np.nan, dtype=np.float64)
    oof_ab = np.full(n, np.nan, dtype=np.float64)
    oof_ba = np.full(n, np.nan, dtype=np.float64)
    fold_cosines: list[float] = []
    skipped_folds = 0

    for test_gs in fold_groups:
        if len(test_gs) == 0:
            continue
        te_mask = np.isin(groups, test_gs)
        tr_mask = ~te_mask
        tr_pos = tr_mask & (y == 1)
        tr_neg = tr_mask & (y == 0)
        if not np.any(tr_pos) or not np.any(tr_neg):
            skipped_folds += 1
            continue
        ra = DiffMeans().fit(xa2[tr_pos], xa2[tr_neg])
        rb = DiffMeans().fit(xb2[tr_pos], xb2[tr_neg])
        oof_aa[te_mask] = ra.score(xa2[te_mask])
        oof_bb[te_mask] = rb.score(xb2[te_mask])
        oof_ab[te_mask] = ra.score(xb2[te_mask])
        oof_ba[te_mask] = rb.score(xa2[te_mask])
        # Compute direction cosine in the shared raw activation basis (mean_pos - mean_neg)
        raw_wa = xa2[tr_pos].astype(np.float64).mean(axis=0) - xa2[tr_neg].astype(np.float64).mean(axis=0)
        raw_wb = xb2[tr_pos].astype(np.float64).mean(axis=0) - xb2[tr_neg].astype(np.float64).mean(axis=0)
        fold_cosines.append(_unit_cosine(raw_wa, raw_wb))

    valid = ~np.isnan(oof_aa)
    pos_m = valid & (y == 1)
    neg_m = valid & (y == 0)

    def _eval(scores: np.ndarray, bseed: int) -> tuple[float, list[float]]:
        if not np.any(pos_m) or not np.any(neg_m):
            return float("nan"), [float("nan"), float("nan")]
        val = auroc(scores[pos_m], scores[neg_m])
        lo, hi = boot_auroc(scores[pos_m], scores[neg_m], groups[pos_m], groups[neg_m], b=boot, seed=bseed)
        return float(val), [float(lo), float(hi)]

    auc_a, ci_a = _eval(oof_aa, seed)
    auc_b, ci_b = _eval(oof_bb, seed + 1)
    auc_ab, ci_ab = _eval(oof_ab, seed + 2)
    auc_ba, ci_ba = _eval(oof_ba, seed + 3)

    full_wa = xa2[y == 1].astype(np.float64).mean(axis=0) - xa2[y == 0].astype(np.float64).mean(axis=0)
    full_wb = xb2[y == 1].astype(np.float64).mean(axis=0) - xb2[y == 0].astype(np.float64).mean(axis=0)
    dir_cos = _unit_cosine(full_wa, full_wb)

    return {
        "auroc_a": auc_a,
        "auroc_a_ci": ci_a,
        "auroc_b": auc_b,
        "auroc_b_ci": ci_b,
        "transfer_a_to_b": auc_ab,
        "transfer_a_to_b_ci": ci_ab,
        "transfer_b_to_a": auc_ba,
        "transfer_b_to_a_ci": ci_ba,
        "transfer_gap": float(auc_ab - auc_b),
        "transfer_gap_b_to_a": float(auc_ba - auc_a),
        "direction_cosine": dir_cos,
        "direction_cosine_cv_mean": float(np.mean(fold_cosines)) if fold_cosines else float("nan"),
        "n_pos": int(pos_m.sum()),
        "n_neg": int(neg_m.sum()),
        "groups": int(len(np.unique(groups[valid]))) if np.any(valid) else 0,
        "folds": int(len(fold_groups) - skipped_folds),
        "skipped_folds": int(skipped_folds),
    }


def _log_softmax(x: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.max(x, axis=-1, keepdims=True)
        shifted = x - m
        return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _logits_tensor(run: Run) -> np.ndarray | None:
    """Return stored logits, accepting the capture point name used by the runtime."""
    for point in ("logits", "logits.last"):
        if point in run.tensors:
            return run.tensors[point]
    return None


def _logits_baseline(
    sub_a: Run,
    sub_b: Run,
    groups: np.ndarray,
    *,
    boot: int,
    seed: int,
    warnings: list[str],
) -> dict[str, Any]:
    la = _logits_tensor(sub_a)
    lb = _logits_tensor(sub_b)
    if la is None or lb is None:
        return {"available": False, "why": "one or both runs do not include a 'logits' tensor"}

    if la.ndim != 2 or lb.ndim != 2 or la.shape != lb.shape or la.shape[1] < 1:
        msg = f"logits tensor shape mismatch or non-2D shape ({la.shape} vs {lb.shape})"
        warnings.append(msg)
        return {"available": False, "why": msg}

    la64 = np.asarray(la, dtype=np.float64)
    lb64 = np.asarray(lb, dtype=np.float64)
    agree = (np.argmax(la64, axis=1) == np.argmax(lb64, axis=1)).astype(np.float64)
    top1_ci = boot_mean(agree, groups, b=boot, seed=seed)

    log_p = _log_softmax(la64)
    log_q = _log_softmax(lb64)
    p = np.exp(log_p)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = log_p - log_q
        terms = np.where(p > 0.0, p * diff, 0.0)
    kl = np.maximum(np.sum(terms, axis=-1), 0.0)

    if np.all(np.isfinite(kl)):
        kl_mean = float(np.mean(kl))
        kl_max = float(np.max(kl))
        kl_ci = boot_mean(kl, groups, b=boot, seed=seed + 1)
    else:
        n_posinf = int(np.sum(np.isposinf(kl)))
        n_nan = int(np.sum(np.isnan(kl)))
        if n_posinf:
            warnings.append(
                f"logits KL(A||B) is +inf on {n_posinf}/{len(kl)} record(s) "
                f"(run_b masks tokens with positive probability in run_a)"
            )
        if n_nan:
            warnings.append(
                f"logits KL(A||B) is NaN on {n_nan}/{len(kl)} record(s) (non-finite or all -inf logits)"
            )
        kl_mean = float("nan") if n_nan else float("inf")
        kl_max = float("nan") if n_nan else float("inf")
        kl_ci = (float("nan"), float("nan"))

    return {
        "available": True,
        "vocab_size": int(la.shape[1]),
        "n": int(la.shape[0]),
        "groups": int(len(np.unique(groups))),
        "top1_agreement": float(np.mean(agree)),
        "top1_agreement_ci": [float(top1_ci[0]), float(top1_ci[1])],
        "kl_divergence": kl_mean,
        "kl_divergence_ci": [float(kl_ci[0]), float(kl_ci[1])],
        "kl_max": kl_max,
    }


def _build_verdict(
    point: str,
    aligned: int,
    n_groups: int,
    n_layers: int,
    drift: dict[str, Any],
    transfer: dict[str, Any] | None,
    logits: dict[str, Any],
) -> str:
    ov = drift["overall"]
    cos = ov["cosine"]
    rel = ov["rel_error"]
    if cos >= 0.999 and rel <= 0.01:
        lead = "Representations are nearly identical"
    elif cos >= 0.95 and rel <= 0.25:
        lead = "Mild representation drift"
    elif cos >= 0.80:
        lead = "Moderate representation drift"
    else:
        lead = "Substantial representation drift"

    parts = [
        f"{lead} at {point} across {aligned} aligned records ({n_groups} groups): "
        f"mean cosine {cos:.4f} (95% CI {ov['cosine_ci'][0]:.4f}–{ov['cosine_ci'][1]:.4f}), "
        f"relative L2 error {rel:.4f} (95% CI {ov['rel_error_ci'][0]:.4f}–{ov['rel_error_ci'][1]:.4f})."
    ]
    if n_layers > 1:
        wc = drift["worst_layer_cosine"]
        wr = drift["worst_layer_rel_error"]
        parts.append(
            f"Worst layer cosine at layer {wc['layer']} ({wc['cosine']:.4f}); "
            f"worst relative L2 error at layer {wr['layer']} ({wr['rel_error']:.4f})."
        )
    if transfer is not None:
        to = transfer["overall"]
        parts.append(
            f"Probe transfer for {transfer['label']!r} ({to['n_pos']}+/{to['n_neg']}-, {to['groups']} groups, "
            f"{to['folds']} folds): A->A AUROC {to['auroc_a']:.3f}, B->B {to['auroc_b']:.3f}, "
            f"A->B {to['transfer_a_to_b']:.3f} (gap {to['transfer_gap']:+.3f}), "
            f"direction cosine {to['direction_cosine']:.3f}."
        )
    if logits.get("available"):
        parts.append(
            f"Logits baseline (V={logits['vocab_size']}): top-1 agreement {logits['top1_agreement']:.1%}, "
            f"mean KL(A||B) {logits['kl_divergence']:.4f} nats."
        )
    return " ".join(parts)


def compare(
    run_a: Run,
    run_b: Run,
    *,
    point: str | None = None,
    label: str | None = None,
    pos_value: Any = None,
    neg_value: Any = None,
    folds: int = 8,
    boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two runs aligned by ``Record.id`` for drift, probe transfer, and logits agreement.

    Parameters
    ----------
    run_a, run_b:
        The two :class:`~umbra.store.run.Run` objects to compare (``run_a`` is the reference).
    point:
        Tensor point name present in both runs (defaults to common primary point).
    label:
        Optional binary label key in ``Record.labels`` for grouped k-fold probe transfer and
        ``DiffMeans`` direction cosine.
    pos_value, neg_value:
        Optional explicit positive/negative label values for binary classification.
    folds:
        Maximum number of group k-fold splits (capped to ``n_groups``; must be >= 2 when ``label`` is given).
    boot:
        Number of group-bootstrap resamples for 95% confidence intervals.
    seed:
        Random seed for fold shuffling and bootstrap resampling.
    """
    if boot < 1:
        raise ValueError(f"boot must be >= 1 (got {boot})")

    warnings: list[str] = []

    # 1. Align by Record.id in deterministic order of run_a
    b_map: dict[str, int] = {}
    dup_b = 0
    for j, r in enumerate(run_b.records):
        if r.id in b_map:
            dup_b += 1
        else:
            b_map[r.id] = j

    seen_a: set[str] = set()
    dup_a = 0
    idx_a: list[int] = []
    idx_b: list[int] = []
    for i, r in enumerate(run_a.records):
        if r.id in seen_a:
            dup_a += 1
            continue
        seen_a.add(r.id)
        if r.id in b_map:
            idx_a.append(i)
            idx_b.append(b_map[r.id])

    aligned = len(idx_a)
    only_in_a = len(seen_a) - aligned
    only_in_b = len(b_map) - aligned

    if dup_a:
        warnings.append(f"run_a contains {dup_a} duplicate record ID(s); kept first occurrence")
    if dup_b:
        warnings.append(f"run_b contains {dup_b} duplicate record ID(s); kept first occurrence")
    if aligned < 2:
        raise ValueError(
            f"cannot compare runs: fewer than 2 shared record IDs "
            f"(aligned={aligned}, only_in_a={only_in_a}, only_in_b={only_in_b})"
        )
    if only_in_a or only_in_b:
        warnings.append(
            f"partial ID overlap: {aligned} aligned, {only_in_a} only in run_a, {only_in_b} only in run_b"
        )

    sub_a = run_a.take(idx_a)
    sub_b = run_b.take(idx_b)

    # 2. Text, group, and tokenization agreement
    text_matches = [ra.text == rb.text for ra, rb in zip(sub_a.records, sub_b.records)]
    text_match_rate = float(np.mean(text_matches))
    text_mismatches = int(aligned - sum(text_matches))
    if text_mismatches:
        warnings.append(
            f"text differs on {text_mismatches}/{aligned} aligned records (match rate {text_match_rate:.3f})"
        )

    group_mismatches = sum(1 for ra, rb in zip(sub_a.records, sub_b.records) if ra.group != rb.group)
    if group_mismatches:
        warnings.append(
            f"group assignment differs on {group_mismatches}/{aligned} aligned records; using run_a groups"
        )

    token_match_rate: float | None = None
    if (
        sub_a.tokens is not None
        and sub_b.tokens is not None
        and len(sub_a.tokens) == aligned
        and len(sub_b.tokens) == aligned
    ):
        tok_matches = [
            _extract_token_ids(ta) == _extract_token_ids(tb)
            for ta, tb in zip(sub_a.tokens, sub_b.tokens)
        ]
        token_match_rate = float(np.mean(tok_matches))
        tok_mismatches = int(aligned - sum(tok_matches))
        if tok_mismatches:
            warnings.append(
                f"tokenization differs on {tok_mismatches}/{aligned} aligned records "
                f"(token_match_rate {token_match_rate:.3f})"
            )

    # 3. Validate shared tensor point, shape, and finiteness
    pt = _pick_common_point(sub_a, sub_b, point)
    validate_finite(run_a.tensor(pt), point=pt, run_name=run_a.manifest.run or "run_a")
    validate_finite(run_b.tensor(pt), point=pt, run_name=run_b.manifest.run or "run_b")
    arr_a = sub_a.tensor(pt)
    arr_b = sub_b.tensor(pt)
    if arr_a.ndim < 2 or arr_b.ndim < 2:
        raise ValueError(f"point {pt!r} must be at least 2D (got {arr_a.shape} and {arr_b.shape})")
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"shape mismatch for point {pt!r}: run_a has {arr_a.shape}, run_b has {arr_b.shape}")

    groups = sub_a.groups()
    n_groups = int(len(np.unique(groups)))
    if not sub_a.has_grouped_structure():
        warnings.append("aligned records have no shared group structure; bootstrap resamples individual records")

    # 4. Representation drift (overall + per-layer)
    overall_drift = _drift_block(arr_a, arr_b, groups, boot=boot, seed=seed)
    if arr_a.ndim >= 3:
        n_layers = int(arr_a.shape[1])
        drift_by_layer = [
            {"layer": int(l), **_drift_block(arr_a[:, l], arr_b[:, l], groups, boot=boot, seed=seed + 100 + l * 2)}
            for l in range(n_layers)
        ]
    else:
        n_layers = 1
        drift_by_layer = [{"layer": 0, **overall_drift}]

    worst_cos_row = min(drift_by_layer, key=lambda r: r["cosine"])
    worst_rel_row = max(drift_by_layer, key=lambda r: r["rel_error"])
    drift = {
        "overall": overall_drift,
        "by_layer": drift_by_layer,
        "worst_layer_cosine": {
            "layer": int(worst_cos_row["layer"]),
            "cosine": float(worst_cos_row["cosine"]),
            "cosine_ci": list(worst_cos_row["cosine_ci"]),
        },
        "worst_layer_rel_error": {
            "layer": int(worst_rel_row["layer"]),
            "rel_error": float(worst_rel_row["rel_error"]),
            "rel_error_ci": list(worst_rel_row["rel_error_ci"]),
        },
    }

    # 5. Probe transfer & direction cosine (optional, when label is provided)
    probe_transfer: dict[str, Any] | None = None
    if label is not None:
        if folds < 2:
            raise ValueError(f"folds must be >= 2 (got {folds})")
        keep_idx, y_bin, res_pos, res_neg = _resolve_binary_indices(
            sub_a, sub_b, label, pos_value, neg_value, warnings
        )
        lab_a = sub_a.take(keep_idx)
        lab_b = sub_b.take(keep_idx)
        lab_groups = lab_a.groups()
        n_lab_groups = int(len(np.unique(lab_groups)))
        if n_lab_groups < 2:
            raise ValueError(
                f"probe transfer requires at least 2 distinct groups in labeled subset (got {n_lab_groups})"
            )
        k = min(int(folds), n_lab_groups)
        if k < int(folds):
            warnings.append(f"reduced CV folds from {folds} to {k} (number of labeled groups)")

        fold_groups = kfold_groups(lab_groups, k, np.random.default_rng(seed))
        la_arr = lab_a.tensor(pt)
        lb_arr = lab_b.tensor(pt)

        overall_tr = _transfer_block(
            la_arr, lb_arr, y_bin, lab_groups, fold_groups, boot=boot, seed=seed + 1000
        )
        if overall_tr["skipped_folds"]:
            warnings.append(
                f"skipped {overall_tr['skipped_folds']}/{k} CV fold(s) with single-class training split"
            )
        if la_arr.ndim >= 3:
            tr_by_layer = [
                {
                    "layer": int(l),
                    **_transfer_block(
                        la_arr[:, l],
                        lb_arr[:, l],
                        y_bin,
                        lab_groups,
                        fold_groups,
                        boot=boot,
                        seed=seed + 2000 + l * 10,
                    ),
                }
                for l in range(n_layers)
            ]
        else:
            tr_by_layer = [{"layer": 0, **overall_tr}]

        probe_transfer = {
            "label": label,
            "pos_value": res_pos,
            "neg_value": res_neg,
            "n_pos": int((y_bin == 1).sum()),
            "n_neg": int((y_bin == 0).sum()),
            "groups": n_lab_groups,
            "folds": int(k),
            "overall": overall_tr,
            "by_layer": tr_by_layer,
        }

    # 6. Logits baseline (automatic if both runs carry matching 2D 'logits')
    logits = _logits_baseline(sub_a, sub_b, groups, boot=boot, seed=seed + 50, warnings=warnings)

    verdict = _build_verdict(pt, aligned, n_groups, n_layers, drift, probe_transfer, logits)

    return {
        "what": "compare",
        "run_a": run_a.manifest.run or "run_a",
        "run_b": run_b.manifest.run or "run_b",
        "model_a": dict(run_a.manifest.model),
        "model_b": dict(run_b.manifest.model),
        "point": pt,
        "shape": [int(d) for d in arr_a.shape],
        "n_layers": n_layers,
        "alignment": {
            "aligned": aligned,
            "only_in_a": only_in_a,
            "only_in_b": only_in_b,
            "n_a": len(run_a),
            "n_b": len(run_b),
            "groups": n_groups,
            "text_match_rate": text_match_rate,
            "token_match_rate": token_match_rate,
        },
        "drift": drift,
        "probe_transfer": probe_transfer,
        "logits": logits,
        "verdict": verdict,
        "warnings": warnings,
    }
