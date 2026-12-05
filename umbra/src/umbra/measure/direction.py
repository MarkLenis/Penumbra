"""Offline direction extraction and GGUF v3 control vector (``.cvec.gguf``) export/reader.

Extracts per-layer difference-of-means concept directions from saved Umbra runs, evaluates each
layer strictly out-of-fold across ``Record.group`` boundaries, recommends high-signal layers,
and exports/reads llama.cpp-compatible GGUF v3 control vector files in pure Python + NumPy.
"""

from __future__ import annotations

import struct
import warnings as py_warnings
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import numpy as np

from .readers.dom import DiffMeans
from .stats import auroc, balanced_accuracy, boot_auroc, kfold_groups, paired_share, resolve_binary_labels, validate_finite
from ..store.run import Run
from ..store.schema import LAYER_INDEX_CONVENTIONS

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGML_TYPE_F32 = 0

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCT: dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<B",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}


def _resolve_binary_subset(
    run: Run,
    label: str,
    pos_value: Any,
    neg_value: Any,
) -> tuple[Run, np.ndarray, Any, Any]:
    """Extract binary labeled subset ``(sub_run, y_bin, resolved_pos, resolved_neg)``."""
    sub_all, raw_y = run.labeled_subset(label)
    keep, y_bin, res_pos, res_neg = resolve_binary_labels(raw_y.tolist(), pos_value, neg_value)
    sub = sub_all if len(keep) == len(sub_all) else sub_all.take(keep)
    return sub, y_bin, res_pos, res_neg


def _paired_index_alignment(
    sub: Run,
    label: str,
    y_bin: np.ndarray,
    pos_value: Any,
    neg_value: Any,
) -> tuple[list[int], list[int]]:
    """Return ``(pos_idx, neg_idx)`` in ``sub`` if paired records exist, else empty lists."""
    if (isinstance(pos_value, str) and pos_value.startswith("!=")) or (
        isinstance(neg_value, str) and neg_value.startswith("!=")
    ):
        return [], []
    res = sub.paired_indices(label, pos_value=pos_value, neg_value=neg_value)
    if res is None:
        return [], []
    return res[0].tolist(), res[1].tolist()


def _resolve_layer_origin(run: Run, layer_origin: str | None) -> str:
    cand = (
        layer_origin
        or run.manifest.layer_index_convention
        or str((run.manifest.extra or {}).get("layer_origin") or "")
        or str((run.manifest.extra or {}).get("layer_index_convention") or "")
        or str((run.manifest.model or {}).get("layer_origin") or "")
        or str((run.manifest.model or {}).get("layer_index_convention") or "")
        or "l_out"
    ).strip()
    if cand not in LAYER_INDEX_CONVENTIONS:
        raise ValueError(
            f"unknown layer_origin / layer_index_convention {cand!r}; expected one of {LAYER_INDEX_CONVENTIONS}"
        )
    return cand


def _has_recorded_layer_origin(run: Run) -> bool:
    extra = run.manifest.extra or {}
    model = run.manifest.model or {}
    return bool(
        run.manifest.layer_index_convention
        or extra.get("layer_origin")
        or extra.get("layer_index_convention")
        or model.get("layer_origin")
        or model.get("layer_index_convention")
    )


def _applied_layer_index(measured_layer: int, *, layer_origin: str, one_based: bool) -> int:
    if layer_origin in ("layer_inp", "hf_hidden_states"):
        return int(measured_layer)
    return int(measured_layer) + 1 if one_based else int(measured_layer)


def _extract_n_embd(run: Run) -> int | None:
    model_meta = run.manifest.model or {}
    extra = run.manifest.extra or {}
    raw = model_meta.get("n_embd") or model_meta.get("hidden_size") or extra.get("n_embd")
    if raw is None or raw == "":
        return None
    return int(raw)


def _extract_n_layer(run: Run, n_layers: int, layer_origin: str) -> int | None:
    model_meta = run.manifest.model or {}
    extra = run.manifest.extra or {}
    raw = model_meta.get("n_layer") or model_meta.get("num_hidden_layers") or extra.get("n_layer")
    if raw is not None and raw != "":
        return int(raw)
    if n_layers > 1:
        return int(n_layers) if layer_origin == "l_out" else int(n_layers) - 1
    return None


def extract_directions(
    run: Run,
    label: str,
    *,
    point: str | None = None,
    pos_value: Any = None,
    neg_value: Any = None,
    folds: int = 8,
    boot: int = 500,
    seed: int = 0,
    normalize: bool = True,
    layer_origin: str | None = None,
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    """Extract per-layer difference-of-means directions and evaluate each layer out-of-fold.

    Returns ``(report_dict, vectors_by_layer)`` where ``vectors_by_layer`` maps 0-based measured
    layer index ``l`` to a 1D ``float32`` direction vector of length ``dim``.
    """
    if folds < 2:
        raise ValueError(f"folds must be >= 2 (got {folds})")
    if boot < 1:
        raise ValueError(f"boot must be >= 1 (got {boot})")

    warnings: list[str] = []
    pt = point or run.primary
    if pt.endswith(".all"):
        raise ValueError(f"point {pt!r} is a variable-length '.all' tensor; pass a per-record point")
    raw_arr = run.tensor(pt)
    if raw_arr.ndim < 2:
        raise ValueError(f"point {pt!r} must be at least 2D (got shape {raw_arr.shape})")
    validate_finite(raw_arr, point=pt, run_name=run.manifest.run)
    eff_origin = _resolve_layer_origin(run, layer_origin)
    if layer_origin is None and not _has_recorded_layer_origin(run):
        warnings.append(
            "the run records no layer_index_convention; assuming 'l_out' (layer l = output of block l). "
            "Pass --layer-origin if the arrays are layer_inp or Hugging Face hidden_states, or the "
            ".cvec.gguf export will be one block off."
        )

    sub, y_bin, res_pos, res_neg = _resolve_binary_subset(run, label, pos_value, neg_value)
    groups = sub.groups()
    n_groups = int(len(np.unique(groups)))
    if n_groups < 2:
        raise ValueError(f"direction evaluation requires at least 2 distinct groups (got {n_groups})")
    if not sub.has_grouped_structure():
        warnings.append("records have no shared group structure; CV and bootstrap treat each record independently")

    k = min(int(folds), n_groups)
    if k < int(folds):
        warnings.append(f"reduced CV folds from {folds} to {k} (number of labeled groups)")

    arr = sub.tensor(pt)
    n = len(sub)
    if arr.ndim >= 3:
        n_layers = int(arr.shape[1])
        layer_mats = [
            np.ascontiguousarray(arr[:, l].reshape(n, -1), dtype=np.float32)
            for l in range(n_layers)
        ]
    else:
        n_layers = 1
        layer_mats = [np.ascontiguousarray(arr.reshape(n, -1), dtype=np.float32)]

    dim = int(layer_mats[0].shape[1])
    fold_groups = kfold_groups(groups, k, np.random.default_rng(seed))
    pair_pos_idx, pair_neg_idx = _paired_index_alignment(sub, label, y_bin, res_pos, res_neg)
    has_pairs = len(pair_pos_idx) > 0

    vectors: dict[int, np.ndarray] = {}
    by_layer: list[dict[str, Any]] = []
    skipped_any = 0
    zero_norm_layers: list[int] = []

    pos_all = y_bin == 1
    neg_all = y_bin == 0

    for l, X_l in enumerate(layer_mats):
        # Raw difference-of-means direction in float64 for stability, stored as float32
        raw_w64 = X_l[pos_all].astype(np.float64).mean(axis=0) - X_l[neg_all].astype(np.float64).mean(axis=0)
        raw_w = raw_w64.astype(np.float32)
        norm = float(np.linalg.norm(raw_w64))
        if norm < 1e-9:
            zero_norm_layers.append(l)
        if normalize:
            vec = (raw_w64 / max(norm, 1e-30)).astype(np.float32) if norm > 0.0 else np.zeros_like(raw_w)
        else:
            vec = raw_w
        vectors[l] = np.ascontiguousarray(vec, dtype=np.float32)

        # Strictly held-out group k-fold evaluation of BOTH z-scored DiffMeans and the raw exported direction
        oof = np.full(n, np.nan, dtype=np.float64)
        oof_raw = np.full(n, np.nan, dtype=np.float64)
        skipped = 0
        for test_gs in fold_groups:
            if len(test_gs) == 0:
                continue
            te_mask = np.isin(groups, test_gs)
            tr_mask = ~te_mask
            tr_pos = tr_mask & pos_all
            tr_neg = tr_mask & neg_all
            if not np.any(tr_pos) or not np.any(tr_neg):
                skipped += 1
                continue
            reader = DiffMeans().fit(X_l[tr_pos], X_l[tr_neg])
            oof[te_mask] = reader.score(X_l[te_mask])

            tr_mp = X_l[tr_pos].astype(np.float64).mean(axis=0)
            tr_mn = X_l[tr_neg].astype(np.float64).mean(axis=0)
            tr_raw_w = tr_mp - tr_mn
            tr_raw_norm = float(np.linalg.norm(tr_raw_w))
            if tr_raw_norm > 0.0:
                tr_raw_u = tr_raw_w / tr_raw_norm
                tr_mid = 0.5 * (tr_mp + tr_mn)
                oof_raw[te_mask] = (X_l[te_mask].astype(np.float64) - tr_mid) @ tr_raw_u
            else:
                oof_raw[te_mask] = 0.0
        skipped_any = max(skipped_any, skipped)

        valid = ~np.isnan(oof)
        pos_m = valid & pos_all
        neg_m = valid & neg_all
        if np.any(pos_m) and np.any(neg_m):
            auc = float(auroc(oof[pos_m], oof[neg_m]))
            lo, hi = boot_auroc(oof[pos_m], oof[neg_m], groups[pos_m], groups[neg_m], b=boot, seed=seed + l)
            ci = [float(lo), float(hi)]
            acc = float(balanced_accuracy(oof[pos_m], oof[neg_m], threshold=0.0))
        else:
            auc = float("nan")
            ci = [float("nan"), float("nan")]
            acc = float("nan")

        valid_raw = ~np.isnan(oof_raw)
        pos_raw = valid_raw & pos_all
        neg_raw = valid_raw & neg_all
        if np.any(pos_raw) and np.any(neg_raw):
            raw_auc = float(auroc(oof_raw[pos_raw], oof_raw[neg_raw]))
            r_lo, r_hi = boot_auroc(
                oof_raw[pos_raw],
                oof_raw[neg_raw],
                groups[pos_raw],
                groups[neg_raw],
                b=boot,
                seed=seed + n_layers + l,
            )
            raw_ci = [float(r_lo), float(r_hi)]
        else:
            raw_auc = float("nan")
            raw_ci = [float("nan"), float("nan")]

        p_share: float | None = None
        if has_pairs:
            p_pos = oof[pair_pos_idx]
            p_neg = oof[pair_neg_idx]
            p_valid = (~np.isnan(p_pos)) & (~np.isnan(p_neg))
            if np.any(p_valid):
                p_share = float(paired_share(p_pos[p_valid], p_neg[p_valid]))

        app_l = _applied_layer_index(l, layer_origin=eff_origin, one_based=True)
        by_layer.append(
            {
                "layer": int(l),
                "measured_layer": int(l),
                "applied_layer": int(app_l) if app_l >= 1 else None,
                "tensor_name": f"direction.{app_l}" if app_l >= 1 else None,
                "auroc": auc,
                "ci": ci,
                "raw_auroc": raw_auc,
                "raw_ci": raw_ci,
                "acc": acc,
                "paired_share": p_share,
                "norm": norm,
                "normalized": bool(normalize),
            }
        )

    if skipped_any:
        warnings.append(f"skipped {skipped_any}/{k} CV fold(s) with single-class training split")
    if zero_norm_layers:
        warnings.append(f"near-zero difference-of-means norm at layer(s): {zero_norm_layers}")
    if n_layers > 1:
        warnings.append(
            f"per-layer 95% CIs are uncorrected for selecting across {n_layers} layers; "
            f"run umbra.probe for a max-layer permutation test"
        )

    divergent_layers = [
        int(r["layer"])
        for r in by_layer
        if np.isfinite(r["auroc"]) and np.isfinite(r["raw_auroc"]) and abs(r["auroc"] - r["raw_auroc"]) > 0.10
    ]
    if divergent_layers:
        max_gap = max(abs(by_layer[l]["auroc"] - by_layer[l]["raw_auroc"]) for l in divergent_layers)
        warnings.append(
            f"z-scored DiffMeans AUROC and raw exported direction AUROC diverge by >0.10 "
            f"(up to {max_gap:.3f}) at layer(s) {divergent_layers}: high-variance or outlier channels "
            f"may dominate the unstandardized steering vector"
        )

    best_row = max(
        by_layer,
        key=lambda r: (
            r["raw_auroc"] if np.isfinite(r["raw_auroc"]) else -1.0,
            r["raw_ci"][0] if np.isfinite(r["raw_ci"][0]) else -1.0,
        ),
    )
    best_layer = int(best_row["layer"])
    best_raw_auroc = float(best_row["raw_auroc"])
    best_raw_ci_lo = float(best_row["raw_ci"][0])
    best_auroc = float(best_row["auroc"])

    min_rec = 0.70 if n_layers > 1 else 0.65
    recommended_layers = [
        int(r["layer"])
        for r in by_layer
        if (
            np.isfinite(r["raw_auroc"])
            and np.isfinite(r["raw_ci"][0])
            and r["raw_auroc"] >= 0.70
            and r["raw_ci"][0] > 0.50
            and (best_raw_auroc - r["raw_auroc"]) <= 0.05 + 1e-12
        )
    ]
    if not recommended_layers:
        if (
            np.isfinite(best_raw_auroc)
            and np.isfinite(best_raw_ci_lo)
            and best_raw_auroc >= min_rec
            and best_raw_ci_lo > 0.50
        ):
            recommended_layers = [best_layer]
        else:
            recommended_layers = []
            warnings.append(
                f"no layer passed recommendation criteria for the raw exported direction "
                f"(raw AUROC >= {min_rec:.2f} with lower 95% CI > 0.50); "
                f"signal may be weak, non-linear, underpowered, or masked by outlier channels"
            )

    n_pos = int(pos_all.sum())
    n_neg = int(neg_all.sum())
    if recommended_layers:
        verdict = (
            f"Raw exported direction for {label!r} at {pt} peaks at layer {best_layer} "
            f"(raw held-out AUROC {best_raw_auroc:.3f}, 95% CI {best_row['raw_ci'][0]:.3f}–{best_row['raw_ci'][1]:.3f}; "
            f"z-scored DiffMeans AUROC {best_auroc:.3f}; "
            f"{n_pos}+/{n_neg}- across {n_groups} groups, {k} folds). "
            f"Recommended layer(s): {recommended_layers}."
        )
    else:
        verdict = (
            f"No reliable raw exported direction found for {label!r} at {pt} "
            f"(best layer {best_layer}: raw AUROC {best_raw_auroc:.3f}, "
            f"95% CI {best_row['raw_ci'][0]:.3f}–{best_row['raw_ci'][1]:.3f}; "
            f"z-scored DiffMeans AUROC {best_auroc:.3f}; "
            f"{n_pos}+/{n_neg}- across {n_groups} groups, {k} folds)."
        )

    report: dict[str, Any] = {
        "what": "direction",
        "run": run.manifest.run or "",
        "model": dict(run.manifest.model),
        "point": pt,
        "label": label,
        "pos_value": res_pos,
        "neg_value": res_neg,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_pairs": len(pair_pos_idx) if has_pairs else None,
        "groups": n_groups,
        "folds": int(k),
        "n_layers": n_layers,
        "dim": dim,
        "normalize": bool(normalize),
        "layer_origin": eff_origin,
        "layer_index_convention": eff_origin,
        "ci_method": "oof_group_bootstrap",
        "best_layer": best_layer,
        "best_measured_layer": best_layer,
        "best_applied_layer": by_layer[best_layer]["applied_layer"],
        "best_auroc": best_auroc,
        "best_raw_auroc": best_raw_auroc,
        "recommended_layers": recommended_layers,
        "by_layer": by_layer,
        "verdict": verdict,
        "warnings": warnings,
    }
    return report, vectors


def direction(
    run: Run,
    label: str,
    *,
    point: str | None = None,
    pos_value: Any = None,
    neg_value: Any = None,
    folds: int = 8,
    boot: int = 500,
    seed: int = 0,
    normalize: bool = True,
    layer_origin: str | None = None,
    export_path: str | Path | None = None,
    arch: str | None = None,
    layers: Sequence[int] | None = None,
    one_based: bool = True,
    model_hint: str = "",
    alignment: int = 32,
) -> dict[str, Any]:
    """Extract per-layer directions and return the report dict, optionally exporting ``.cvec.gguf``."""
    report, vectors = extract_directions(
        run,
        label,
        point=point,
        pos_value=pos_value,
        neg_value=neg_value,
        folds=folds,
        boot=boot,
        seed=seed,
        normalize=normalize,
        layer_origin=layer_origin,
    )
    if export_path is not None:
        model_meta = run.manifest.model or {}
        eff_arch = arch or str(model_meta.get("arch") or model_meta.get("architecture") or "llama")
        eff_hint = model_hint or eff_arch
        eff_origin = str(report["layer_origin"])
        n_embd = _extract_n_embd(run)
        n_layer = _extract_n_layer(run, int(report["n_layers"]), eff_origin)
        export_warnings: list[str] = []
        pt_name = str(report.get("point") or "")
        if pt_name.split(".")[0] in ("k", "v", "kqv_out", "logits", "attn_norm", "ffn_out", "embed"):
            raise ValueError(
                f"point {pt_name!r} is not a residual stream: a .cvec.gguf adds vectors to l_out, so only "
                "resid-like points can be exported"
            )
        if n_embd is None:
            msg = (
                "the run records no n_embd, so the vector width was not checked against the model; "
                "llama.cpp refuses a control vector of the wrong width when it loads it"
            )
            export_warnings.append(msg)
            report["warnings"].append(msg)
        if layers is None:
            # By default export only what llama.cpp applies: direction.1 .. direction.(n_layer - 1).
            selected = []
            skipped: list[tuple[int, int]] = []
            for l in sorted(vectors):
                a_l = _applied_layer_index(l, layer_origin=eff_origin, one_based=one_based)
                ok = (a_l >= 1 or not one_based) and (n_layer is None or a_l < n_layer)
                (selected if ok else skipped).append(l if ok else (l, a_l))
            if skipped:
                msg = (
                    "skipped measured layer(s) "
                    + ", ".join(f"{l} (direction.{a})" for l, a in skipped)
                    + f": llama.cpp applies only direction.1..direction.{(n_layer - 1) if n_layer else 'n_layer-1'}"
                )
                export_warnings.append(msg)
                report["warnings"].append(msg)
                py_warnings.warn(msg, UserWarning, stacklevel=2)
            if not selected:
                raise ValueError("no measured layer maps to a control-vector layer llama.cpp applies")
        else:
            selected = [int(l) for l in layers]
        applied_selected = [
            _applied_layer_index(l, layer_origin=eff_origin, one_based=one_based) for l in selected
        ]
        if n_layer is not None:
            dropped = [a for a in applied_selected if a >= n_layer]
            if dropped:
                msg = (
                    f"exported tensor(s) {[f'direction.{a}' for a in dropped]} are at or beyond "
                    f"model n_layer={n_layer} and will be dropped by llama.cpp"
                )
                export_warnings.append(msg)
                report["warnings"].append(msg)

        out = export_cvec_gguf(
            vectors,
            export_path,
            arch=eff_arch,
            layers=selected,
            one_based=one_based,
            layer_origin=eff_origin,
            n_embd=n_embd,
            n_layer=n_layer,
            model_hint=eff_hint,
            alignment=alignment,
        )
        layer_count = (
            max(applied_selected)
            if eff_origin in ("layer_inp", "hf_hidden_states")
            else max(max(selected) + 1, max(applied_selected))
        )
        report["export"] = {
            "path": str(out),
            "format": "gguf_v3_controlvector",
            "arch": "controlvector",
            "model_hint": eff_hint,
            "layer_origin": eff_origin,
            "layer_index_convention": eff_origin,
            "layer_count": int(layer_count),
            "layers": selected,
            "measured_layers": selected,
            "applied_layers": applied_selected,
            "one_based": bool(one_based),
            "tensor_names": [f"direction.{a}" for a in applied_selected],
            "alignment": int(alignment),
            "dim": int(report["dim"]),
            "n_embd": n_embd,
            "bytes": int(out.stat().st_size),
            "warnings": export_warnings,
        }
    return report


# ---------------------------------------------------------------------------
# Pure Python + NumPy GGUF v3 control vector writer & reader
# ---------------------------------------------------------------------------

def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _pack_gguf_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv_string(key: str, val: str) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_gguf_string(val)


def _pack_kv_uint32(key: str, val: int) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<I", GGUF_TYPE_UINT32) + struct.pack("<I", int(val))


def _pack_kv_int32(key: str, val: int) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<I", GGUF_TYPE_INT32) + struct.pack("<i", int(val))


def export_cvec_gguf(
    directions: dict[int, np.ndarray],
    out_path: str | Path,
    *,
    arch: str = "llama",
    layers: Sequence[int] | None = None,
    one_based: bool = True,
    layer_origin: str = "l_out",
    n_embd: int | None = None,
    n_layer: int | None = None,
    model_hint: str = "",
    alignment: int = 32,
) -> Path:
    """Write a llama.cpp-compatible GGUF v3 control vector file (``.cvec.gguf``).

    Follows ``llama.cpp``'s ``common_control_vector_load_one`` / ``cvector-generator`` contract:
    ``general.architecture = "controlvector"``, ``controlvector.model_hint = model_hint or arch``,
    ``controlvector.layer_count`` (INT32), and ``general.alignment`` (UINT32).

    Rejects ``direction.0`` (embedding/pre-layer index) and mismatched widths against ``n_embd``,
    and warns when ``direction.{n_layer}`` (or higher) would be dropped by ``llama.cpp``.
    """
    if alignment < 8 or alignment % 8 != 0:
        raise ValueError(f"alignment must be >= 8 and a multiple of 8 (got {alignment})")
    if layer_origin not in LAYER_INDEX_CONVENTIONS:
        raise ValueError(
            f"unknown layer_origin {layer_origin!r}; expected one of {LAYER_INDEX_CONVENTIONS}"
        )
    if not directions:
        raise ValueError("directions mapping is empty")

    selected = sorted(int(k) for k in directions) if layers is None else [int(l) for l in layers]
    if not selected:
        raise ValueError("layers selection is empty")
    if len(set(selected)) != len(selected):
        raise ValueError(f"duplicate layer indices in layers: {selected}")

    tensors: list[tuple[str, np.ndarray]] = []
    expected_dim: int | None = None
    applied_layers: list[int] = []
    for layer in selected:
        if layer not in directions:
            raise KeyError(f"layer {layer} not found in directions (available: {sorted(directions)})")
        if layer < 0:
            raise ValueError(f"layer index must be >= 0 (got {layer})")
        arr = np.ascontiguousarray(directions[layer], dtype="<f4")
        if arr.ndim != 1 or arr.shape[0] < 1:
            raise ValueError(f"direction for layer {layer} must be a non-empty 1D array (got shape {arr.shape})")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"direction for layer {layer} contains non-finite (NaN/Inf) values")
        if n_embd is not None and int(arr.shape[0]) != int(n_embd):
            raise ValueError(
                f"direction width {arr.shape[0]} at layer {layer} does not match model n_embd={int(n_embd)} "
                f"(non-residual vectors cannot be exported as .cvec.gguf)"
            )
        if expected_dim is None:
            expected_dim = int(arr.shape[0])
        elif int(arr.shape[0]) != expected_dim:
            raise ValueError(
                f"inconsistent direction width at layer {layer}: {arr.shape[0]} vs expected {expected_dim}"
            )
        app_layer = _applied_layer_index(layer, layer_origin=layer_origin, one_based=one_based)
        if app_layer < 1:
            raise ValueError(
                f"cannot export measured layer {layer} as direction.{app_layer}: "
                f"llama.cpp control vectors require 1-based layer indices >= 1 (direction.0 is invalid)"
            )
        applied_layers.append(app_layer)
        tname = f"direction.{app_layer}"
        tensors.append((tname, arr))

    if n_layer is not None:
        dropped = [a for a in applied_layers if a >= int(n_layer)]
        if dropped:
            py_warnings.warn(
                f"exported control vector tensor(s) {[f'direction.{a}' for a in dropped]} are at or beyond "
                f"model n_layer={int(n_layer)} and will be dropped by llama.cpp",
                UserWarning,
                stacklevel=2,
            )

    eff_hint = str(model_hint or arch)
    layer_count = (
        max(applied_layers)
        if layer_origin in ("layer_inp", "hf_hidden_states")
        else max(max(selected) + 1, max(applied_layers))
    )
    kv_chunks: list[bytes] = [
        _pack_kv_string("general.architecture", "controlvector"),
        _pack_kv_string("controlvector.model_hint", eff_hint),
        _pack_kv_int32("controlvector.layer_count", layer_count),
        _pack_kv_uint32("general.alignment", int(alignment)),
    ]

    # Compute relative aligned offsets for each tensor inside the tensor data block
    tensor_info_chunks: list[bytes] = []
    tensor_payloads: list[tuple[int, bytes]] = []
    rel_offset = 0
    for tname, arr in tensors:
        aligned_off = _align_up(rel_offset, int(alignment))
        raw_bytes = arr.tobytes()
        # Tensor info: name, n_dims (uint32=1), dim0 (uint64), ggml_type (uint32=0), offset (uint64)
        tensor_info_chunks.append(
            _pack_gguf_string(tname)
            + struct.pack("<I", 1)
            + struct.pack("<Q", int(arr.shape[0]))
            + struct.pack("<I", GGML_TYPE_F32)
            + struct.pack("<Q", aligned_off)
        )
        tensor_payloads.append((aligned_off, raw_bytes))
        rel_offset = aligned_off + len(raw_bytes)

    header = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_chunks))
    preamble = header + b"".join(kv_chunks) + b"".join(tensor_info_chunks)

    data_offset = _align_up(len(preamble), int(alignment))
    pad_before_data = b"\x00" * (data_offset - len(preamble))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(preamble)
        f.write(pad_before_data)
        written_in_data = 0
        for aligned_off, raw_bytes in tensor_payloads:
            if aligned_off > written_in_data:
                f.write(b"\x00" * (aligned_off - written_in_data))
                written_in_data = aligned_off
            f.write(raw_bytes)
            written_in_data += len(raw_bytes)

    return out


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"unexpected EOF in GGUF file (needed {n} bytes, got {len(buf)})")
    return buf


def _read_gguf_string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8")


def _read_gguf_value(f: BinaryIO, vtype: int) -> Any:
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_string(f)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        return [_read_gguf_value(f, elem_type) for _ in range(count)]
    fmt = _SCALAR_STRUCT.get(vtype)
    if fmt is None:
        raise ValueError(f"unsupported GGUF metadata value type: {vtype}")
    size = struct.calcsize(fmt)
    (val,) = struct.unpack(fmt, _read_exact(f, size))
    if vtype == GGUF_TYPE_BOOL:
        return bool(val != 0)
    return val


def read_cvec_gguf(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Parse a GGUF v3 control vector file into ``(metadata, tensors)``.

    Returns
    -------
    metadata:
        Dictionary of GGUF KV metadata entries (e.g. ``general.architecture``,
        ``controlvector.model_hint``, ``controlvector.layer_count``, ``general.alignment``).
    tensors:
        Mapping from tensor name (e.g. ``"direction.1"``) to float32 NumPy array.
    """
    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"invalid GGUF magic {magic!r} (expected {GGUF_MAGIC!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version != GGUF_VERSION:
            raise ValueError(f"unsupported GGUF version {version} (expected {GGUF_VERSION})")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            metadata[key] = _read_gguf_value(f, vtype)

        tensor_infos: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(tensor_count):
            tname = _read_gguf_string(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = tuple(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims))) if n_dims else ()
            ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
            tensor_infos.append((tname, dims, ggml_type, offset))

        alignment = int(metadata.get("general.alignment", 32))
        if alignment < 1:
            raise ValueError(f"invalid GGUF alignment {alignment}")
        data_offset = _align_up(f.tell(), alignment)

        tensors: dict[str, np.ndarray] = {}
        for tname, dims, ggml_type, offset in tensor_infos:
            if ggml_type != GGML_TYPE_F32:
                raise ValueError(
                    f"unsupported GGML tensor type {ggml_type} for {tname!r} (expected F32 = {GGML_TYPE_F32})"
                )
            n_elem = int(np.prod(dims)) if dims else 1
            f.seek(data_offset + offset)
            raw = _read_exact(f, n_elem * 4)
            arr = np.frombuffer(raw, dtype="<f4").reshape(dims).astype(np.float32, copy=True)
            tensors[tname] = arr

    return metadata, tensors
