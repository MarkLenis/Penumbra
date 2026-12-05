"""Activation capture pipeline writing Umbra format v2 ``Run`` folders.

Provides disk-size estimation, prompt file loading (``.csv``, ``.jsonl``, ``.txt``),
and resumable capture across any ``Backend`` implementation.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as st_load_file
from safetensors.numpy import save_file as st_save_file

from ..store.importers import NO_GROUP_WARNING, load_labels_table
from ..store.run import Run
from ..store.schema import FORMAT_V2, Record, RunManifest
from .backend import VERIFIED_LLAMA_CPP_VERSIONS, Backend, ModelInfo
from .doctor import doctor as run_doctor
from .gpu import GpuWatch

__all__ = [
    "VALID_AT",
    "VALID_POINTS",
    "capture",
    "estimate_capture_bytes",
    "load_prompts_file",
]

VALID_AT: tuple[str, ...] = ("last", "mean", "all")
VALID_POINTS: tuple[str, ...] = (
    "resid",
    "resid.final",
    "embed",
    "k",
    "v",
    "logits",
    "ffn_out",
    "kqv_out",
    "attn_norm",
)

_WARN_ALL_MIB = 512.0
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PARTIAL_DIR_NAME = ".capture_partial"
_PROGRESS_FILE_NAME = ".capture_progress.jsonl"
_META_FILE_NAME = "meta.json"


def _validate_at(at: str) -> str:
    if at not in VALID_AT:
        raise ValueError(f"at must be one of {VALID_AT}, got {at!r}")
    return at


def _validate_points(points: Sequence[str]) -> list[str]:
    if isinstance(points, str):
        pts = [points]
    else:
        pts = list(points)
    if not pts:
        raise ValueError("points must contain at least one capture point")
    deduped: list[str] = []
    seen: set[str] = set()
    for p in pts:
        if p not in VALID_POINTS:
            raise ValueError(f"unsupported capture point {p!r} (valid: {VALID_POINTS})")
        if p not in seen:
            seen.add(p)
            deduped.append(p)
    return deduped


def _validate_dtype(dtype: str | np.dtype[Any]) -> np.dtype[Any]:
    try:
        dt = np.dtype(dtype)
    except TypeError as exc:
        raise ValueError(f"invalid dtype {dtype!r}") from exc
    if not np.issubdtype(dt, np.floating):
        raise ValueError(f"capture dtype must be floating-point, got {dt}")
    return dt


def _point_storage_key(point: str, at: str) -> str:
    if point == "logits":
        return "logits.last"
    return f"{point}.{at}"


def _point_dtype(point: str, target_dtype: np.dtype[Any]) -> np.dtype[Any]:
    if point == "logits":
        return np.dtype(np.float32)
    return target_dtype


def estimate_capture_bytes(
    n_records: int,
    info: ModelInfo,
    *,
    points: Sequence[str] = ("resid",),
    at: str = "last",
    mean_tokens: int = 64,
    dtype: str = "float16",
) -> dict[str, Any]:
    """Estimate disk size in bytes and MiB for a planned capture run.

    Sets ``warning`` when ``at == "all"`` and total estimated size exceeds 512 MiB.
    """
    if n_records < 0:
        raise ValueError(f"n_records must be >= 0, got {n_records}")
    if mean_tokens < 1:
        raise ValueError(f"mean_tokens must be >= 1, got {mean_tokens}")
    _validate_at(at)
    pts = _validate_points(points)
    dt = _validate_dtype(dtype)

    rows = int(n_records) * int(mean_tokens) if at == "all" else int(n_records)
    bytes_per_point: dict[str, int] = {}

    for p in pts:
        key = _point_storage_key(p, at)
        p_dt = _point_dtype(p, dt)
        if p in ("resid", "ffn_out", "attn_norm"):
            elems = rows * info.n_layer * info.n_embd
        elif p == "kqv_out":
            elems = rows * info.n_layer * info.n_head * info.head_dim_v
        elif p in ("resid.final", "embed"):
            elems = rows * info.n_embd
        elif p == "k":
            elems = rows * info.n_layer * info.n_head_kv * info.head_dim_k
        elif p == "v":
            elems = rows * info.n_layer * info.n_head_kv * info.head_dim_v
        elif p == "logits":
            elems = int(n_records) * info.n_vocab
        else:  # pragma: no cover - guarded by _validate_points
            raise ValueError(f"unsupported point {p!r}")
        bytes_per_point[key] = int(elems) * int(p_dt.itemsize)

    total_bytes = int(sum(bytes_per_point.values()))
    total_mib = total_bytes / (1024.0 * 1024.0)
    warning: str | None = None
    if at == "all" and total_mib > _WARN_ALL_MIB:
        warning = (
            f"Capture with at='all' is estimated at {total_mib:.1f} MiB (> {int(_WARN_ALL_MIB)} MiB) "
            f"for {n_records} records (mean_tokens={mean_tokens}). "
            "Consider at='last' or at='mean' to reduce disk usage."
        )

    return {
        "n_records": int(n_records),
        "at": at,
        "mean_tokens": int(mean_tokens),
        "dtype": str(dt),
        "bytes_per_point": bytes_per_point,
        "total_bytes": total_bytes,
        "total_mib": round(total_mib, 3),
        "warning": warning,
    }


def load_prompts_file(
    path: str | Path,
    *,
    text_col: str = "text",
    label_cols: str | Sequence[str] | None = None,
    group_col: str | None = None,
    id_col: str | None = None,
    pair_col: str | None = None,
    context_col: str | None = None,
) -> list[dict[str, Any]]:
    """Load prompts from ``.csv``, ``.jsonl``, or ``.txt`` into normalized prompt dicts."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"prompts file not found: {src}")

    ext = src.suffix.lower()
    if ext == ".txt":
        if any(x is not None for x in (label_cols, group_col, id_col, pair_col, context_col)):
            raise ValueError(f"{src}: column arguments are not supported for plain .txt files")
        lines = [line.strip() for line in src.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"{src}: text file contains no prompts")
        return [
            {
                "id": f"rec_{i}",
                "text": text,
                "group": None,
                "labels": {},
                "pair_id": None,
                "context_id": None,
            }
            for i, text in enumerate(lines)
        ]

    if ext not in (".csv", ".jsonl"):
        raise ValueError(
            f"unsupported prompts file format {ext!r} for {src} (expected .csv, .jsonl, or .txt)"
        )

    special_cols = {
        c for c in (text_col, id_col, group_col, pair_col, context_col) if c is not None
    }
    rows = load_labels_table(src, raw_cols=special_cols)
    if not rows:
        raise ValueError(f"{src}: prompts file contains no rows")

    available_cols: set[str] = set()
    for row in rows:
        available_cols.update(row.keys())

    for arg_name, col in (
        ("text_col", text_col),
        ("group_col", group_col),
        ("id_col", id_col),
        ("pair_col", pair_col),
        ("context_col", context_col),
    ):
        if col is not None and col not in available_cols:
            raise ValueError(
                f"{arg_name}={col!r} not found in {src} (available columns: {sorted(available_cols)})"
            )

    selected_labels: list[str] | None
    if label_cols is None:
        selected_labels = None
    elif isinstance(label_cols, str):
        selected_labels = [label_cols]
    else:
        selected_labels = list(label_cols)

    if selected_labels is not None:
        for col in selected_labels:
            if col not in available_cols:
                raise ValueError(
                    f"label_cols entry {col!r} not found in {src} "
                    f"(available columns: {sorted(available_cols)})"
                )

    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for i, row in enumerate(rows):
        raw_text = row.get(text_col)
        if raw_text is None or str(raw_text) == "":
            raise ValueError(f"row {i} in {src} has a missing or empty value in {text_col!r}")
        rec_text = str(raw_text)

        if id_col is not None and row.get(id_col) is not None:
            rec_id = str(row[id_col])
        else:
            rec_id = f"rec_{i}"
        if rec_id in seen_ids:
            raise ValueError(f"duplicate record id {rec_id!r} at row {i} in {src}")
        seen_ids.add(rec_id)

        if group_col is not None:
            gval = row.get(group_col)
            if gval is None:
                raise ValueError(f"row {i} in {src} has a missing value in group_col {group_col!r}")
            rec_group: str | None = str(gval)
        else:
            rec_group = None

        rec_pair = str(row[pair_col]) if (pair_col is not None and row.get(pair_col) is not None) else None
        rec_ctx = (
            str(row[context_col])
            if (context_col is not None and row.get(context_col) is not None)
            else None
        )

        if selected_labels is not None:
            rec_labels = {col: row.get(col) for col in selected_labels}
        else:
            rec_labels = {}
            for k, v in row.items():
                if k in special_cols:
                    continue
                if k == "labels" and isinstance(v, Mapping):
                    rec_labels.update(v)
                else:
                    rec_labels[k] = v

        out.append(
            {
                "id": rec_id,
                "text": rec_text,
                "group": rec_group,
                "labels": rec_labels,
                "pair_id": rec_pair,
                "context_id": rec_ctx,
            }
        )
    return out


def _normalize_prompt_sequence(
    prompts: Sequence[Mapping[str, Any]],
    *,
    text_col: str = "text",
    label_cols: str | Sequence[str] | None = None,
    group_col: str | None = None,
    id_col: str | None = None,
    pair_col: str | None = None,
    context_col: str | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    items = list(prompts)
    if not items:
        raise ValueError("prompts must be non-empty")
    for idx, row in enumerate(items):
        if not isinstance(row, Mapping):
            raise ValueError(f"prompts[{idx}] must be a dict/mapping, got {type(row).__name__}")

    eff_group_col = group_col
    if eff_group_col is None and any(row.get("group") is not None for row in items):
        eff_group_col = "group"
    has_group = eff_group_col is not None

    eff_id_col = id_col if id_col is not None else ("id" if any("id" in row for row in items) else None)
    eff_pair_col = pair_col if pair_col is not None else ("pair_id" if any("pair_id" in row for row in items) else None)
    eff_ctx_col = (
        context_col
        if context_col is not None
        else ("context_id" if any("context_id" in row for row in items) else None)
    )

    reserved = {
        c for c in (text_col, eff_group_col, eff_id_col, eff_pair_col, eff_ctx_col, "labels", "meta") if c is not None
    }
    if eff_group_col is None:
        reserved.add("group")

    selected_labels: list[str] | None
    if label_cols is None:
        selected_labels = None
    elif isinstance(label_cols, str):
        selected_labels = [label_cols]
    else:
        selected_labels = list(label_cols)

    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for i, row in enumerate(items):
        raw_text = row.get(text_col)
        if raw_text is None or str(raw_text) == "":
            raise ValueError(f"prompts[{i}] has a missing or empty value for {text_col!r}")
        rec_text = str(raw_text)

        if eff_id_col is not None and row.get(eff_id_col) is not None:
            rec_id = str(row[eff_id_col])
        else:
            rec_id = f"rec_{i}"
        if rec_id in seen_ids:
            raise ValueError(f"duplicate record id {rec_id!r} at index {i}")
        seen_ids.add(rec_id)

        if eff_group_col is not None:
            gval = row.get(eff_group_col)
            if gval is None:
                raise ValueError(f"prompts[{i}] has a missing value for group column {eff_group_col!r}")
            rec_group: str | None = str(gval)
        else:
            rec_group = None

        rec_pair = (
            str(row[eff_pair_col])
            if (eff_pair_col is not None and row.get(eff_pair_col) is not None)
            else None
        )
        rec_ctx = (
            str(row[eff_ctx_col])
            if (eff_ctx_col is not None and row.get(eff_ctx_col) is not None)
            else None
        )
        rec_meta = dict(row["meta"]) if isinstance(row.get("meta"), Mapping) else {}

        base_labels = dict(row["labels"]) if isinstance(row.get("labels"), Mapping) else {}
        if selected_labels is not None:
            rec_labels = {
                col: (row[col] if col in row else base_labels.get(col))
                for col in selected_labels
            }
        else:
            rec_labels = dict(base_labels)
            for k, v in row.items():
                if k not in reserved:
                    rec_labels[k] = v

        out.append(
            {
                "id": rec_id,
                "text": rec_text,
                "group": rec_group,
                "labels": rec_labels,
                "pair_id": rec_pair,
                "context_id": rec_ctx,
                "meta": rec_meta,
            }
        )
    return out, has_group


def _extract_forward_tensors(
    res: Any,
    points: Sequence[str],
    at: str,
    target_dtype: np.dtype[Any],
) -> dict[str, np.ndarray]:
    extracted: dict[str, np.ndarray] = {}
    for p in points:
        if p == "resid":
            arr = res.resid
        elif p == "resid.final":
            arr = res.resid_final
        elif p == "embed":
            arr = res.embed
        elif p == "k":
            arr = res.k
        elif p == "v":
            arr = res.v
        elif p == "logits":
            arr = res.logits
        else:
            arr = res.extra.get(p) if isinstance(res.extra, Mapping) else None

        if arr is None:
            raise RuntimeError(f"backend did not return requested capture point {p!r}")

        p_dt = _point_dtype(p, target_dtype)
        cast = np.ascontiguousarray(np.asarray(arr, dtype=p_dt))
        extracted[_point_storage_key(p, at)] = cast
    return extracted


def _shard_filename(idx: int, rec_id: str) -> str:
    safe = _SAFE_ID_RE.sub("_", rec_id).strip("._") or "rec"
    return f"{idx:06d}_{safe[:48]}.safetensors"


def _cleanup_partial(partial_dir: Path, progress_path: Path) -> None:
    if partial_dir.exists():
        shutil.rmtree(partial_dir, ignore_errors=True)
    if progress_path.exists():
        try:
            progress_path.unlink()
        except OSError:
            pass


def _cleanup_run_files(out_path: Path) -> None:
    """Remove existing run outputs so ``overwrite=True`` rebuilds cleanly.

    ``reports/`` goes too: reports computed on the old records would otherwise be shown as if
    they belonged to the new run. v1 files (``messages.jsonl``, ``arrays.npz``, ``meta.json``) go
    with them so the folder cannot be read as the old format either.
    """
    for name in ("run.json", "records.jsonl", "tokens.jsonl", "messages.jsonl", "arrays.npz", "meta.json"):
        p = out_path / name
        if p.exists():
            p.unlink()
    for sub in ("tensors", "tables", "reports"):
        d = out_path / sub
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


def _dataset_digest_from_items(items: Sequence[Mapping[str, Any]]) -> str:
    payload = [
        {
            "id": str(it["id"]),
            "text": str(it["text"]),
            "group": str(it["group"] if it["group"] is not None else it["id"]),
            "labels": dict(it.get("labels") or {}),
            "pair_id": it.get("pair_id"),
            "context_id": it.get("context_id"),
        }
        for it in items
    ]
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _dataset_digest_from_records(records: Sequence[Record]) -> str:
    payload = [
        {
            "id": str(r.id),
            "text": str(r.text),
            "group": str(r.group),
            "labels": dict(r.labels or {}),
            "pair_id": r.pair_id,
            "context_id": r.context_id,
        }
        for r in records
    ]
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _check_existing_completed_run(
    out_path: Path,
    *,
    expected_ids: list[str],
    expected_keys: list[str],
    dataset_digest: str,
    model_sha256: str,
    capture_method: str,
    dtype_str: str,
    save_tokens: bool,
) -> Run:
    try:
        existing = Run.load(out_path, verify_checksums=True)
    except Exception as exc:
        raise ValueError(
            f"existing run at {out_path} failed integrity/load check ({exc}); "
            "pass overwrite=True (or --overwrite) to rebuild"
        ) from exc

    mismatches: list[str] = []
    existing_digest = existing.manifest.runtime.get("dataset_digest") or _dataset_digest_from_records(
        existing.records
    )
    if existing_digest != dataset_digest:
        mismatches.append("dataset contents (texts, labels, ids, groups, pairs, or contexts) changed")
    if existing.ids() != expected_ids:
        mismatches.append("record ids changed")
    if sorted(existing.tensors.keys()) != sorted(expected_keys):
        mismatches.append(
            f"captured points changed (existing={sorted(existing.tensors.keys())}, requested={sorted(expected_keys)})"
        )
    if existing.manifest.model.get("sha256") != model_sha256:
        mismatches.append("model sha256 changed")
    ex_method = existing.manifest.runtime.get("capture_method")
    if ex_method is not None and ex_method != capture_method:
        mismatches.append(f"capture_method changed ({ex_method!r} -> {capture_method!r})")
    ex_dtype = existing.manifest.runtime.get("dtype")
    if ex_dtype is not None and ex_dtype != dtype_str:
        mismatches.append(f"dtype changed ({ex_dtype!r} -> {dtype_str!r})")
    if save_tokens and existing.tokens is None:
        mismatches.append("save_tokens=True requested but existing run omitted tokens.jsonl")

    if mismatches:
        raise ValueError(
            f"cannot resume existing run at {out_path}: {'; '.join(mismatches)}. "
            "Pass overwrite=True (or --overwrite) to rebuild."
        )
    return existing


def _load_partial_state(
    partial_dir: Path,
    progress_path: Path,
    expected_meta: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    meta_path = partial_dir / _META_FILE_NAME
    if not partial_dir.exists() or not progress_path.exists() or not meta_path.exists():
        return {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"corrupt partial capture metadata at {meta_path} ({exc}); "
            "pass overwrite=True (or --overwrite) to rebuild"
        ) from exc
    if meta != expected_meta:
        raise ValueError(
            f"partial capture at {partial_dir} does not match current dataset or capture settings; "
            "pass overwrite=True (or --overwrite) to rebuild."
        )

    completed: dict[str, dict[str, Any]] = {}
    with open(progress_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                # Tolerate truncated trailing line from an interrupted write
                break
            rec_id = entry.get("id")
            shard_name = entry.get("shard")
            if isinstance(rec_id, str) and isinstance(shard_name, str):
                if (partial_dir / shard_name).exists():
                    completed[rec_id] = entry
    return completed


def _sanitize_doctor_report(doctor_report: Mapping[str, Any]) -> dict[str, Any]:
    # Round-trip through JSON to guarantee manifest serializability
    return json.loads(json.dumps(dict(doctor_report), default=str))


def _resolve_doctor_summary(
    backend: Backend,
    doctor_report: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if doctor_report is not None:
        return _sanitize_doctor_report(doctor_report)
    if hasattr(backend, "forward_chunks") and hasattr(backend, "kv_roundtrip_check"):
        cached = getattr(backend, "_cached_doctor_quick", None)
        if isinstance(cached, dict) and cached.get("model", {}).get("sha256") == backend.info.sha256:
            return _sanitize_doctor_report(cached)
        summary = run_doctor(backend, quick=True)
        try:
            setattr(backend, "_cached_doctor_quick", summary)
        except Exception:
            pass
        return _sanitize_doctor_report(summary)
    return {
        "kind": "doctor",
        "status": "not_checked",
        "quick": True,
        "reason": "backend object omits full doctor hooks",
        "model_arch": backend.info.arch,
        "llama_cpp_version": backend.info.llama_cpp_version,
    }


def capture(
    backend: Backend,
    prompts: Sequence[Mapping[str, Any]] | str | Path,
    *,
    out_dir: str | Path,
    points: Sequence[str] = ("resid",),
    at: str = "last",
    capture_method: str = "cb_eval",
    save_tokens: bool = True,
    dtype: str = "float16",
    resume: bool = True,
    overwrite: bool = False,
    allow_untested: bool = False,
    budget_gib: float = 6.5,
    doctor_report: Mapping[str, Any] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    **load_kwargs: Any,
) -> Run:
    """Capture activations from ``backend`` over ``prompts`` and save an Umbra v2 ``Run``."""
    _validate_at(at)
    pts = _validate_points(points)
    target_dtype = _validate_dtype(dtype)
    if capture_method not in ("cb_eval", "layer_inp"):
        raise ValueError(
            f"capture_method must be 'cb_eval' or 'layer_inp' (got {capture_method!r})"
        )

    warnings: list[str] = []
    if (
        backend.info.backend_name != "mock"
        and backend.info.llama_cpp_version not in VERIFIED_LLAMA_CPP_VERSIONS
    ):
        msg = (
            f"untested llama-cpp-python version {backend.info.llama_cpp_version!r} "
            f"(verified: {sorted(VERIFIED_LLAMA_CPP_VERSIONS)})"
        )
        if not allow_untested:
            raise ValueError(
                f"refusing capture on {msg}; pass allow_untested=True (or --allow-untested) to override"
            )
        warnings.append(f"running capture on {msg}")

    if isinstance(prompts, (str, Path)):
        items = load_prompts_file(prompts, **load_kwargs)
        has_group = load_kwargs.get("group_col") is not None
    else:
        items, has_group = _normalize_prompt_sequence(prompts, **load_kwargs)

    storage_keys = [_point_storage_key(p, at) for p in pts]
    estimate = estimate_capture_bytes(
        len(items), backend.info, points=pts, at=at, dtype=str(target_dtype)
    )

    if not has_group:
        warnings.append(NO_GROUP_WARNING)
    if estimate["warning"] is not None:
        warnings.append(estimate["warning"])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    partial_dir = out_path / _PARTIAL_DIR_NAME
    progress_path = out_path / _PROGRESS_FILE_NAME
    expected_ids = [it["id"] for it in items]
    dataset_digest = _dataset_digest_from_items(items)

    if overwrite:
        _cleanup_partial(partial_dir, progress_path)
        _cleanup_run_files(out_path)
    elif (out_path / "run.json").exists() and not partial_dir.exists():
        if not resume:
            raise ValueError(
                f"run already exists at {out_path}; pass overwrite=True (or --overwrite) to replace it"
            )
        reused = _check_existing_completed_run(
            out_path,
            expected_ids=expected_ids,
            expected_keys=storage_keys,
            dataset_digest=dataset_digest,
            model_sha256=backend.info.sha256,
            capture_method=capture_method,
            dtype_str=str(target_dtype),
            save_tokens=save_tokens,
        )
        if on_progress is not None:
            on_progress(len(items), len(items))
        return reused

    if not resume and not overwrite:
        _cleanup_partial(partial_dir, progress_path)

    partial_meta = {
        "model_sha256": backend.info.sha256,
        "dataset_digest": dataset_digest,
        "capture_method": capture_method,
        "points": pts,
        "at": at,
        "dtype": str(target_dtype),
        "save_tokens": bool(save_tokens),
    }
    completed_partials: dict[str, dict[str, Any]] = {}
    if resume:
        completed_partials = _load_partial_state(partial_dir, progress_path, partial_meta)
        partial_dir.mkdir(parents=True, exist_ok=True)
        (partial_dir / _META_FILE_NAME).write_text(
            json.dumps(partial_meta, indent=2) + "\n", encoding="utf-8"
        )

    eff_doctor = _resolve_doctor_summary(backend, doctor_report)

    want_logits = "logits" in pts
    fwd_points = [p for p in pts if p != "logits"]
    # Backend.forward requires non-empty points even when only logits are requested
    backend_points: Sequence[str] = tuple(fwd_points) if fwd_points else ("resid",)

    records: list[Record] = []
    token_rows: list[dict[str, Any]] | None = [] if save_tokens else None
    per_key_arrays: dict[str, list[np.ndarray]] = {k: [] for k in storage_keys}

    total = len(items)
    watch_query = (lambda: None) if backend.info.backend_name == "mock" else None
    with GpuWatch(
        budget_gib=budget_gib,
        poll_interval_s=0.5 if backend.info.gpu_offload else 0.0,
        query_fn=watch_query,
    ) as gpu_watch:
        # The model is already loaded here: baseline shared memory so later growth reads as spill.
        gpu_watch.mark_loaded()
        for idx, item in enumerate(items):
            rec_id = item["id"]
            rec_group = item["group"] if item["group"] is not None else rec_id

            if resume and rec_id in completed_partials:
                entry = completed_partials[rec_id]
                shard_tensors = st_load_file(str(partial_dir / entry["shard"]))
                for k in storage_keys:
                    per_key_arrays[k].append(shard_tensors[k])
                rec = Record.from_dict(entry["record"])
                records.append(rec)
                if token_rows is not None and entry.get("token_row") is not None:
                    token_rows.append(entry["token_row"])
                if on_progress is not None:
                    on_progress(idx + 1, total)
                continue

            toks = backend.tokenize(item["text"])
            if not toks:
                raise ValueError(f"record {rec_id!r} tokenized to 0 tokens")

            res = backend.forward(
                toks,
                points=backend_points,
                at=at,
                capture_method=capture_method,
                return_logits=want_logits,
            )
            rec_tensors = _extract_forward_tensors(res, pts, at, target_dtype)
            for k in storage_keys:
                per_key_arrays[k].append(rec_tensors[k])

            n_tok = len(res.token_ids)
            rec = Record(
                id=rec_id,
                group=rec_group,
                text=item["text"],
                labels=dict(item.get("labels") or {}),
                pair_id=item.get("pair_id"),
                context_id=item.get("context_id"),
                n_tokens=n_tok,
                token_offsets=None,
                meta=dict(item.get("meta") or {}),
            )
            records.append(rec)

            tok_row: dict[str, Any] | None = None
            if token_rows is not None:
                tok_row = {
                    "id": rec_id,
                    "token_ids": [int(t) for t in res.token_ids],
                    "tokens": list(res.token_texts),
                    "n_tokens": int(n_tok),
                }
                token_rows.append(tok_row)

            if resume:
                shard_name = _shard_filename(idx, rec_id)
                st_save_file(rec_tensors, str(partial_dir / shard_name))
                entry = {
                    "id": rec_id,
                    "shard": shard_name,
                    "record": rec.to_dict(),
                    "token_row": tok_row,
                }
                with open(progress_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    f.flush()

            if on_progress is not None:
                on_progress(idx + 1, total)

    gpu_dict = gpu_watch.to_dict()
    if gpu_watch.problem:
        warnings.append(f"GPU memory watch: {gpu_watch.problem}")

    if at == "all":
        offset = 0
        for rec in records:
            rec.token_offsets = [offset, offset + rec.n_tokens]
            offset += rec.n_tokens

    stacked_tensors: dict[str, np.ndarray] = {}
    for k in storage_keys:
        if k.endswith(".all"):
            stacked_tensors[k] = np.ascontiguousarray(np.concatenate(per_key_arrays[k], axis=0))
        else:
            stacked_tensors[k] = np.ascontiguousarray(np.stack(per_key_arrays[k], axis=0))

    n_model_layers = int(backend.info.n_layer)
    # Both capture methods place l_out-0 at resid index 0 (layer_inp shifts lid=l+1 and omits the final layer).
    layer_origin = "l_out"
    if capture_method == "cb_eval":
        n_captured_layers = n_model_layers
        layer_note = f"L={n_model_layers} (l_out-0..l_out-{max(0, n_model_layers - 1)})"
    else:
        n_captured_layers = max(0, n_model_layers - 1) if n_model_layers >= 2 else n_model_layers
        layer_note = (
            f"L-1={n_captured_layers} (layer_inp[1..{max(0, n_model_layers - 1)}] == "
            f"l_out-0..l_out-{max(0, n_model_layers - 2)}; final layer omitted)"
        )

    manifest_extra: dict[str, Any] = {
        "capture_estimate": estimate,
        "gpu_watch": gpu_dict,
        "warnings": list(warnings),
    }
    manifest = RunManifest(
        format=FORMAT_V2,
        run=out_path.name,
        source="capture",
        layer_index_convention=layer_origin,
        model=backend.info.to_dict(),
        runtime={
            "backend": backend.info.backend_name,
            "llama_cpp_version": backend.info.llama_cpp_version,
            "capture_method": capture_method,
            "layer_origin": layer_origin,
            "n_layers_model": n_model_layers,
            "n_layers_captured": n_captured_layers,
            "layer_note": layer_note,
            "at": at,
            "points": pts,
            "dtype": str(target_dtype),
            "save_tokens": bool(save_tokens),
            "dataset_digest": dataset_digest,
            "gpu_watch": gpu_dict,
        },
        doctor=eff_doctor,
        warnings=list(warnings),
        extra=manifest_extra,
    )

    run = Run(
        records=records,
        tensors=stacked_tensors,
        manifest=manifest,
        tokens=token_rows,
    )
    run.save(out_path)
    _cleanup_partial(partial_dir, progress_path)
    return run
