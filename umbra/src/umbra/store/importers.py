"""Generic importers for bringing external arrays (``.npy``, ``.npz``, ``.safetensors``) and
label tables (``.csv``, ``.jsonl``) into Umbra v2 ``Run`` containers.
"""

from __future__ import annotations

import csv
import json
import math
import re
import struct
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

import numpy as np
from safetensors.numpy import load_file as st_load_file

from .run import Run
from .schema import FORMAT_V2, LAYER_INDEX_CONVENTIONS, Record, RunManifest

__all__ = ["NO_GROUP_WARNING", "import_arrays", "load_labels_table"]

NO_GROUP_WARNING = (
    "No group column supplied: each record is its own group; "
    "similar prompts may leak between train and test folds."
)

_INT_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")


def _parse_scalar(val: Any) -> Any:
    """Auto-parse scalar string values from CSV/JSONL into bool, int, float, None, or str."""
    if val is None or not isinstance(val, str):
        return val
    s = val.strip()
    if not s:
        return None
    low = s.lower()
    if low in ("null", "none", "nan"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if _INT_RE.match(s):
        return int(s)
    if "_" not in s and any(ch in s for ch in (".", "e", "E")):
        try:
            f = float(s)
        except ValueError:
            return val
        if math.isfinite(f):
            return f
    return val


def _parse_raw_string(val: Any) -> str | None:
    """Preserve raw string representation for identifier/text fields while mapping empty/null to None."""
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in ("null", "none"):
            return None
        return val
    return str(val)


def load_labels_table(
    labels_path: str | Path,
    *,
    raw_cols: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Load a ``.csv`` or ``.jsonl`` labels table and auto-parse scalar string values."""
    path = Path(labels_path)
    if not path.exists():
        raise FileNotFoundError(f"labels file not found: {path}")

    ext = path.suffix.lower()
    raw_set = set(raw_cols)

    if ext == ".csv":
        rows: list[dict[str, Any]] = []
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError(f"{path}: CSV file has no header row")
            for idx, row in enumerate(reader):
                if None in row:
                    raise ValueError(f"{path}: row {idx} has more columns than header")
                parsed: dict[str, Any] = {}
                for k, v in row.items():
                    if k in raw_set:
                        parsed[k] = _parse_raw_string(v)
                    else:
                        parsed[k] = _parse_scalar(v)
                rows.append(parsed)
        return rows

    if ext == ".jsonl":
        rows = []
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}: line {lineno} must be a JSON object")
                parsed = {}
                for k, v in obj.items():
                    if k in raw_set:
                        parsed[k] = _parse_raw_string(v)
                    else:
                        parsed[k] = _parse_scalar(v)
                rows.append(parsed)
        return rows

    raise ValueError(
        f"unsupported labels file format {ext!r} for {path} (expected .csv or .jsonl)"
    )


def _select_mapping_tensors(
    mapping: Mapping[str, Any],
    keys: list[str],
    arrays_path: Path,
    *,
    kind: str,
    array_key: str | None,
    point_name: str | None,
) -> dict[str, np.ndarray]:
    if not keys:
        raise ValueError(f"{arrays_path}: {kind} contains no arrays")
    if array_key is not None:
        if array_key not in keys:
            raise ValueError(
                f"{arrays_path}: array_key {array_key!r} not found (available: {keys})"
            )
        return {point_name or array_key: np.asarray(mapping[array_key])}
    if point_name is not None:
        if len(keys) == 1:
            return {point_name: np.asarray(mapping[keys[0]])}
        raise ValueError(
            f"{arrays_path}: point_name={point_name!r} is ambiguous for multi-array {kind} "
            f"(keys: {keys}); specify array_key"
        )
    return {k: np.asarray(mapping[k]) for k in keys}


_ST_NUMPY_DTYPES: dict[str, str] = {
    "BOOL": "?",
    "U8": "<u1",
    "I8": "<i1",
    "U16": "<u2",
    "I16": "<i2",
    "U32": "<u4",
    "I32": "<i4",
    "U64": "<u8",
    "I64": "<i8",
    "F16": "<f2",
    "F32": "<f4",
    "F64": "<f8",
}


def _bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _load_safetensors(arrays_path: Path, *, array_key: str | None = None) -> dict[str, np.ndarray]:
    with open(arrays_path, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"{arrays_path}: truncated safetensors header")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"{arrays_path}: truncated safetensors JSON header")
        header = json.loads(hdr_bytes.decode("utf-8"))
        entries = {k: v for k, v in header.items() if k != "__metadata__"}
        if not any(isinstance(v, dict) and v.get("dtype") == "BF16" for v in entries.values()):
            return st_load_file(str(arrays_path))

        data_base = 8 + hdr_len
        keys_to_load = [array_key] if (array_key is not None and array_key in entries) else sorted(entries)
        out: dict[str, np.ndarray] = {}
        for k in keys_to_load:
            meta = entries[k]
            st_dtype = str(meta["dtype"])
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            f.seek(data_base + start)
            raw = f.read(end - start)
            if len(raw) != end - start:
                raise ValueError(f"{arrays_path}: truncated tensor data for {k!r}")
            if st_dtype == "BF16":
                out[k] = _bf16_bytes_to_f32(raw, shape)
            elif st_dtype in _ST_NUMPY_DTYPES:
                out[k] = np.frombuffer(raw, dtype=_ST_NUMPY_DTYPES[st_dtype]).reshape(shape).copy()
            else:
                raise ValueError(f"{arrays_path}: unsupported safetensors dtype {st_dtype!r} for {k!r}")
        if array_key is not None and array_key not in entries:
            for k in sorted(entries):
                out[k] = np.empty(0)
        return out


def _load_raw_tensors(
    arrays_path: Path,
    *,
    array_key: str | None,
    point_name: str | None,
) -> dict[str, np.ndarray]:
    if not arrays_path.exists():
        raise FileNotFoundError(f"arrays file not found: {arrays_path}")

    ext = arrays_path.suffix.lower()

    if ext == ".npy":
        if array_key is not None:
            raise ValueError(f"{arrays_path}: array_key is not supported for single-array .npy files")
        arr = np.load(arrays_path, allow_pickle=False)
        return {point_name or "activations": np.asarray(arr)}

    if ext == ".npz":
        with np.load(arrays_path, allow_pickle=False) as z:
            return _select_mapping_tensors(
                z, list(z.files), arrays_path, kind=".npz archive", array_key=array_key, point_name=point_name
            )

    if ext == ".safetensors":
        loaded = _load_safetensors(arrays_path, array_key=array_key)
        return _select_mapping_tensors(
            loaded,
            sorted(loaded.keys()),
            arrays_path,
            kind=".safetensors file",
            array_key=array_key,
            point_name=point_name,
        )

    raise ValueError(
        f"unsupported arrays file format {ext!r} for {arrays_path} "
        "(expected .npy, .npz, or .safetensors)"
    )


def _validate_and_cast_tensors(
    raw_tensors: dict[str, np.ndarray],
    *,
    dtype: str | None,
) -> tuple[dict[str, np.ndarray], int]:
    target_dtype: np.dtype[Any] | None = None
    if dtype is not None:
        try:
            target_dtype = np.dtype(dtype)
        except TypeError as exc:
            raise ValueError(f"invalid dtype {dtype!r}") from exc

    tensors: dict[str, np.ndarray] = {}
    n_rows: int | None = None

    for name, arr in raw_tensors.items():
        if arr.ndim < 2:
            raise ValueError(
                f"array {name!r} must have ndim >= 2, got shape {arr.shape} (ndim={arr.ndim})"
            )
        if not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"array {name!r} must have numeric dtype, got {arr.dtype}")
        if not np.all(np.isfinite(arr)):
            n_bad = int(arr.size - np.count_nonzero(np.isfinite(arr)))
            raise ValueError(f"array {name!r} contains {n_bad} NaN or Inf value(s)")

        rows = int(arr.shape[0])
        if n_rows is None:
            n_rows = rows
        elif rows != n_rows:
            raise ValueError(
                f"array {name!r} has {rows} rows, expected {n_rows} to match earlier arrays"
            )

        if target_dtype is not None:
            with np.errstate(over="ignore"):
                arr = arr.astype(target_dtype, copy=False)
            if not np.all(np.isfinite(arr)):
                n_bad = int(arr.size - np.count_nonzero(np.isfinite(arr)))
                raise ValueError(
                    f"array {name!r} contains {n_bad} NaN or Inf value(s) after casting to {target_dtype}"
                )

        tensors[name] = np.ascontiguousarray(arr)

    assert n_rows is not None
    return tensors, n_rows


def import_arrays(
    arrays_path: str | Path,
    *,
    labels_path: str | Path | None = None,
    label_col: str | Sequence[str] | None = None,
    group_col: str | None = None,
    text_col: str | None = None,
    id_col: str | None = None,
    pair_col: str | None = None,
    context_col: str | None = None,
    array_key: str | None = None,
    point_name: str | None = None,
    run_name: str | None = None,
    dtype: str | None = None,
    layer_origin: str | None = None,
) -> Run:
    """Import saved activation arrays (``.npy``, ``.npz``, ``.safetensors``) and optional
    ``.csv`` / ``.jsonl`` labels into an Umbra v2 ``Run``.
    """
    if layer_origin is not None and layer_origin not in LAYER_INDEX_CONVENTIONS:
        raise ValueError(
            f"unknown layer_origin {layer_origin!r}; expected one of {LAYER_INDEX_CONVENTIONS}"
        )
    arr_path = Path(arrays_path)
    raw_tensors = _load_raw_tensors(arr_path, array_key=array_key, point_name=point_name)
    tensors, n_rows = _validate_and_cast_tensors(raw_tensors, dtype=dtype)

    warnings: list[str] = []
    records: list[Record] = []

    if labels_path is None:
        if any(x is not None for x in (label_col, group_col, text_col, id_col, pair_col, context_col)):
            raise ValueError("column arguments require labels_path to be provided")
        warnings.append(NO_GROUP_WARNING)
        for i in range(n_rows):
            records.append(Record(id=f"rec_{i}", group=f"rec_{i}"))
    else:
        lbl_path = Path(labels_path)
        special_cols = {
            c for c in (id_col, group_col, text_col, pair_col, context_col) if c is not None
        }
        rows = load_labels_table(lbl_path, raw_cols=special_cols)
        if len(rows) != n_rows:
            raise ValueError(
                f"labels file {lbl_path} has {len(rows)} rows, expected {n_rows} to match arrays"
            )

        available_cols: set[str] = set()
        for row in rows:
            available_cols.update(row.keys())

        for arg_name, col in (
            ("group_col", group_col),
            ("text_col", text_col),
            ("id_col", id_col),
            ("pair_col", pair_col),
            ("context_col", context_col),
        ):
            if col is not None and col not in available_cols:
                raise ValueError(
                    f"{arg_name}={col!r} not found in {lbl_path} "
                    f"(available columns: {sorted(available_cols)})"
                )

        selected_label_cols: list[str] | None
        if label_col is None:
            selected_label_cols = None
        elif isinstance(label_col, str):
            selected_label_cols = [label_col]
        else:
            selected_label_cols = list(label_col)

        if selected_label_cols is not None:
            for col in selected_label_cols:
                if col not in available_cols:
                    raise ValueError(
                        f"label_col {col!r} not found in {lbl_path} "
                        f"(available columns: {sorted(available_cols)})"
                    )

        if group_col is None:
            warnings.append(NO_GROUP_WARNING)

        for i, row in enumerate(rows):
            if id_col is not None and row.get(id_col) is not None:
                rec_id = str(row[id_col])
            else:
                rec_id = f"rec_{i}"

            if group_col is not None:
                gval = row.get(group_col)
                if gval is None:
                    raise ValueError(
                        f"row {i} in {lbl_path} has a missing value in group_col {group_col!r}"
                    )
                rec_group = str(gval)
            else:
                rec_group = f"rec_{i}"

            if text_col is not None and row.get(text_col) is not None:
                rec_text = str(row[text_col])
            else:
                rec_text = ""

            rec_pair = str(row[pair_col]) if (pair_col is not None and row.get(pair_col) is not None) else None
            rec_ctx = (
                str(row[context_col])
                if (context_col is not None and row.get(context_col) is not None)
                else None
            )

            if selected_label_cols is not None:
                rec_labels = {col: row.get(col) for col in selected_label_cols}
            else:
                rec_labels = {k: v for k, v in row.items() if k not in special_cols}

            records.append(
                Record(
                    id=rec_id,
                    group=rec_group,
                    text=rec_text,
                    labels=rec_labels,
                    pair_id=rec_pair,
                    context_id=rec_ctx,
                )
            )

    import_sources: dict[str, Any] = {
        "arrays": str(arr_path),
        "arrays_format": arr_path.suffix.lower().lstrip("."),
    }
    if labels_path is not None:
        lbl_path = Path(labels_path)
        import_sources["labels"] = str(lbl_path)
        import_sources["labels_format"] = lbl_path.suffix.lower().lstrip(".")
    if array_key is not None:
        import_sources["array_key"] = array_key
    if dtype is not None:
        import_sources["dtype"] = str(np.dtype(dtype))

    primary = point_name if (point_name is not None and point_name in tensors) else ""
    manifest = RunManifest(
        format=FORMAT_V2,
        run=run_name or arr_path.stem,
        source="import",
        primary=primary,
        layer_index_convention=layer_origin or "",
        tensor_shapes={k: [int(d) for d in v.shape] for k, v in tensors.items()},
        tensor_dtypes={k: str(v.dtype) for k, v in tensors.items()},
        warnings=warnings,
        extra={"import_sources": import_sources},
    )
    return Run(records=records, tensors=tensors, manifest=manifest)
