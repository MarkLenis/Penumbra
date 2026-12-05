"""Core ``Run`` container for Umbra format v2, with transparent v1 loading.

Tensors live in ``tensors/<point>.safetensors`` (one key ``"data"`` per file). Per-record tensors
have shape ``(N, ...)`` where ``N == len(records)``. Variable-length token-concatenated tensors
whose point name ends with ``".all"`` may have shape ``(total_tokens, ...)`` indexed by
``Record.token_offsets``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from safetensors.numpy import load_file as st_load_file
from safetensors.numpy import save_file as st_save_file

from .schema import FORMAT_V1, FORMAT_V2, Record, RunManifest, sha256_file, utc_now_iso

_POINT_PREFERENCE = ("resid.last", "resid.mean", "v.mean", "V", "activations", "vectors")
_UNSAFE_POINT_RE = re.compile(r"[^A-Za-z0-9._-]")


def _validate_safe_rel_name(name: str, *, kind: str) -> str:
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or Path(name).is_absolute()
        or Path(name).name != name
    ):
        raise ValueError(f"unsafe {kind} {name!r}")
    return name


def _point_filename(point: str, used_casefold: set[str] | None = None) -> str:
    safe = _UNSAFE_POINT_RE.sub("_", point).strip(".")
    if not safe or ".." in safe:
        raise ValueError(f"invalid tensor point name {point!r}")
    digest = hashlib.sha256(point.encode("utf-8")).hexdigest()[:8]
    cand = f"{safe}__{digest}.safetensors" if safe != point else f"{safe}.safetensors"
    if used_casefold is not None:
        salt = 0
        while cand.casefold() in used_casefold:
            h = hashlib.sha256(f"{point}\0{salt}".encode("utf-8")).hexdigest()[:8]
            cand = f"{safe}__{h}.safetensors"
            salt += 1
    return cand


def _is_missing_label(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def _label_eq(val: Any, target: Any) -> bool:
    v = val.item() if isinstance(val, np.generic) else val
    t = target.item() if isinstance(target, np.generic) else target
    if isinstance(v, bool) or isinstance(t, bool):
        return isinstance(v, bool) and isinstance(t, bool) and v == t
    return bool(v == t)


WHERE_FIELDS = ("id", "group", "pair_id", "context_id")


def parse_where(exprs: Sequence[str] | str | None) -> Callable[[Record], bool] | None:
    """Build a record filter from ``key=v1,v2`` / ``key!=v`` expressions (all must hold).

    ``key`` is a label name, or one of the record fields ``id``, ``group``, ``pair_id``,
    ``context_id``. Values compare as text, case-insensitively for ``true``/``false``; a value
    may use ``*`` and ``?`` wildcards. Example: ``speaker_role=mafioso`` and
    ``variant=own,as_villager`` select the mafioso's own lines and their villager-context twins.
    """
    import fnmatch

    if exprs is None:
        return None
    items = [exprs] if isinstance(exprs, str) else list(exprs)
    clauses: list[tuple[str, bool, list[str]]] = []
    for raw in items:
        raw = str(raw).strip()
        if not raw:
            continue
        if "!=" in raw:
            key, val = raw.split("!=", 1)
            neg = True
        elif "=" in raw:
            key, val = raw.split("=", 1)
            neg = False
        else:
            raise ValueError(f"bad --where {raw!r}: expected key=value[,value...] or key!=value")
        key = key.strip()
        vals = [v.strip() for v in val.split(",") if v.strip() != ""]
        if not key or not vals:
            raise ValueError(f"bad --where {raw!r}: empty key or value")
        clauses.append((key, neg, vals))
    if not clauses:
        return None

    def _text(v: Any) -> str:
        if isinstance(v, (bool, np.bool_)):
            return "true" if bool(v) else "false"
        if isinstance(v, np.generic):
            v = v.item()
        return str(v)

    def _matches(v: Any, pats: list[str]) -> bool:
        t = _text(v)
        for p in pats:
            pl = p.lower() if p.lower() in ("true", "false") else p
            tl = t.lower() if pl in ("true", "false") else t
            if fnmatch.fnmatchcase(tl, pl):
                return True
        return False

    def _pred(r: Record) -> bool:
        for key, neg, vals in clauses:
            if key in WHERE_FIELDS:
                v = getattr(r, key)
                present = v is not None
            else:
                present = key in (r.labels or {}) and not _is_missing_label(r.labels[key])
                v = r.labels.get(key) if present else None
            hit = present and _matches(v, vals)
            if hit == neg:
                return False
        return True

    return _pred


class Run:
    """In-memory representation of a v2 run: records, named tensors, manifest, and optional tables."""

    def __init__(
        self,
        records: Sequence[Record],
        tensors: dict[str, np.ndarray],
        manifest: RunManifest | dict[str, Any] | None = None,
        tokens: list[dict[str, Any]] | None = None,
        tables: dict[str, list[dict[str, Any]]] | None = None,
    ):
        self.records: list[Record] = list(records)
        self.tensors: dict[str, np.ndarray] = {k: np.asarray(v) for k, v in tensors.items()}
        seen_cf: dict[str, str] = {}
        for point in self.tensors:
            cf = point.casefold()
            if cf in seen_cf and seen_cf[cf] != point:
                raise ValueError(
                    f"case-insensitive duplicate tensor point names: {seen_cf[cf]!r} and {point!r}"
                )
            seen_cf[cf] = point
        n = len(self.records)
        for point, arr in self.tensors.items():
            if not point.endswith(".all") and len(arr) != n:
                raise ValueError(f"tensor {point!r} has {len(arr)} rows for {n} records")
        if isinstance(manifest, RunManifest):
            self.manifest = manifest
        elif isinstance(manifest, dict):
            self.manifest = RunManifest.from_dict(manifest)
        else:
            self.manifest = RunManifest()
        self.manifest.n_records = n
        self.manifest.points = sorted(self.tensors)
        if not self.manifest.primary and self.tensors:
            self.manifest.primary = self._pick_primary()
        self.tokens: list[dict[str, Any]] | None = list(tokens) if tokens is not None else None
        self.tables: dict[str, list[dict[str, Any]]] = dict(tables or {})

    def _pick_primary(self) -> str:
        per_rec = [k for k in self.tensors if not k.endswith(".all")]
        pool = per_rec or sorted(self.tensors)
        for cand in _POINT_PREFERENCE:
            if cand in pool:
                return cand
        return sorted(pool)[0]

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    @property
    def primary(self) -> str:
        if self.manifest.primary and self.manifest.primary in self.tensors:
            return self.manifest.primary
        if not self.tensors:
            raise ValueError("run contains no tensors")
        return self._pick_primary()

    def tensor(self, point: str | None = None) -> np.ndarray:
        key = point or self.primary
        if key not in self.tensors:
            raise KeyError(f"tensor point {key!r} not in run (available: {sorted(self.tensors)})")
        return self.tensors[key]

    def n_layers(self, point: str | None = None) -> int | None:
        """Number of layers if the tensor has shape ``(N, L, ...)`` (ndim >= 3), else ``None``."""
        arr = self.tensor(point)
        return int(arr.shape[1]) if arr.ndim >= 3 else None

    def X(self, point: str | None = None, layers: Sequence[int] | None = None) -> np.ndarray:
        """Feature matrix ``(N, F)`` as float32, optionally restricted to ``layers``."""
        arr = self.tensor(point)
        if layers is not None:
            if arr.ndim < 3:
                raise ValueError(f"cannot select layers on 2D tensor {point or self.primary!r} of shape {arr.shape}")
            arr = arr[:, list(layers)]
        feat_dim = int(np.prod(arr.shape[1:], dtype=np.int64)) if arr.ndim > 1 else 1
        if arr.shape[0] == 0:
            return np.empty((0, feat_dim), dtype=np.float32)
        return np.ascontiguousarray(arr.reshape(arr.shape[0], feat_dim), dtype=np.float32)

    def layer_X(self, layer: int, point: str | None = None) -> np.ndarray:
        return self.X(point=point, layers=[int(layer)])

    def ids(self) -> list[str]:
        return [r.id for r in self.records]

    def groups(self) -> np.ndarray:
        return np.array([r.group for r in self.records], dtype=object)

    def texts(self) -> list[str]:
        return [r.text for r in self.records]

    def pairs(self) -> list[str | None]:
        return [r.pair_id for r in self.records]

    def label_names(self) -> list[str]:
        names: set[str] = set()
        for r in self.records:
            names.update(r.labels.keys())
        return sorted(names)

    def labels(self, name: str) -> list[Any]:
        return [r.labels.get(name) for r in self.records]

    def has_grouped_structure(self) -> bool:
        """True if records share groups (fewer unique groups than records) and no missing-group warning is set."""
        if any("no group column" in w.lower() for w in self.manifest.warnings):
            return False
        if not self.records:
            return False
        return len(set(r.group for r in self.records)) < len(self.records)

    def take(self, indices: Sequence[int]) -> "Run":
        idx = list(indices)
        sub_tensors = {
            k: (v[idx] if not k.endswith(".all") else v)
            for k, v in self.tensors.items()
        }
        sub_tokens = [self.tokens[i] for i in idx] if self.tokens is not None else None
        manifest_copy = RunManifest.from_dict(self.manifest.to_dict())
        return Run(
            records=[self.records[i] for i in idx],
            tensors=sub_tensors,
            manifest=manifest_copy,
            tokens=sub_tokens,
            tables=self.tables,
        )

    def select(
        self,
        where: Callable[[Record], bool] | None = None,
        *,
        group: str | Sequence[str] | None = None,
        context_id: str | Sequence[str] | None = None,
        pair_id: str | Sequence[str] | None = None,
        label_eq: tuple[str, Any] | None = None,
    ) -> "Run":
        """Filter records by predicate and/or field filters, preserving stable order."""

        def _match(val: Any, target: Any) -> bool:
            if isinstance(target, (tuple, list, set, frozenset)):
                return val in target
            return val == target

        idx: list[int] = []
        for i, r in enumerate(self.records):
            if group is not None and not _match(r.group, group):
                continue
            if context_id is not None and not _match(r.context_id, context_id):
                continue
            if pair_id is not None and not _match(r.pair_id, pair_id):
                continue
            if label_eq is not None:
                lname, lval = label_eq
                if lname not in r.labels or not _match(r.labels[lname], lval):
                    continue
            if where is not None and not where(r):
                continue
            idx.append(i)
        return self.take(idx)

    def where(self, exprs: Sequence[str] | str | None) -> "Run":
        """Records matching every ``key=value[,value]`` / ``key!=value`` expression (see ``parse_where``)."""
        pred = parse_where(exprs)
        if pred is None:
            return self
        # A key that no record has would match nothing with "=" and everything with "!=": refuse it.
        known = set(WHERE_FIELDS) | {k for r in self.records for k in (r.labels or {})}
        for raw in [exprs] if isinstance(exprs, str) else list(exprs):
            key = str(raw).split("!=", 1)[0].split("=", 1)[0].strip()
            if key and key not in known:
                labels = sorted(known - set(WHERE_FIELDS))
                raise ValueError(
                    f"--where key {key!r} is neither a record field ({', '.join(WHERE_FIELDS)}) nor a label of this run "
                    f"(labels: {', '.join(labels) or 'none'}); the group column of an import is the field 'group'"
                )
        out = self.select(pred)
        if not out.records:
            raise ValueError(f"--where {list(exprs) if not isinstance(exprs, str) else exprs} matched no records")
        return out

    def labeled_subset(self, label: str) -> tuple["Run", np.ndarray]:
        """Return ``(sub_run, y)`` dropping records where ``label`` is missing/None/NaN."""
        idx: list[int] = []
        ys: list[Any] = []
        for i, r in enumerate(self.records):
            if label not in r.labels:
                continue
            v = r.labels[label]
            if _is_missing_label(v):
                continue
            idx.append(i)
            ys.append(v)
        if not idx:
            raise ValueError(f"no records carry a non-empty label {label!r} (available: {self.label_names()})")
        return self.take(idx), np.array(ys, dtype=object)

    def paired_indices(
        self,
        label: str,
        pos_value: Any = None,
        neg_value: Any = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return matched ``(pos_idx, neg_idx)`` arrays indexing directly into ``self.records``.

        Pairs are sorted by ``pair_id`` and require exactly one positive and one negative record per
        ``pair_id``. Returns ``None`` if the run is not paired for this binary label.
        """
        labeled_idx: list[int] = []
        labeled_vals: list[Any] = []
        for i, r in enumerate(self.records):
            if label not in r.labels:
                continue
            v = r.labels[label]
            if _is_missing_label(v):
                continue
            labeled_idx.append(i)
            labeled_vals.append(v.item() if isinstance(v, np.generic) else v)
        if not labeled_idx:
            raise ValueError(f"no records carry a non-empty label {label!r} (available: {self.label_names()})")
        if not any(self.records[i].pair_id is not None for i in labeled_idx):
            return None

        seen: set[tuple[type, Any]] = set()
        classes: list[Any] = []
        for v in labeled_vals:
            key = (type(v), v)
            if key not in seen:
                seen.add(key)
                classes.append(v)

        if pos_value is None or neg_value is None:
            if len(classes) != 2:
                return None
            if pos_value is None and neg_value is None:
                if all(isinstance(c, bool) for c in classes):
                    neg_value, pos_value = False, True
                elif all(isinstance(c, int) and not isinstance(c, bool) for c in classes) and set(classes) == {0, 1}:
                    neg_value, pos_value = 0, 1
                else:
                    types = {type(c) for c in classes}
                    if len(types) == 1:
                        try:
                            ordered = sorted(classes)
                        except TypeError:
                            ordered = sorted(classes, key=str)
                    else:
                        ordered = sorted(classes, key=lambda x: (type(x).__name__, str(x)))
                    neg_value, pos_value = ordered[0], ordered[1]
            elif pos_value is not None:
                others = [c for c in classes if not _label_eq(c, pos_value)]
                if len(others) != 1:
                    return None
                neg_value = others[0]
            else:
                others = [c for c in classes if not _label_eq(c, neg_value)]
                if len(others) != 1:
                    return None
                pos_value = others[0]

        by_pair_pos: dict[str, list[int]] = {}
        by_pair_neg: dict[str, list[int]] = {}
        for i, v in zip(labeled_idx, labeled_vals):
            pid = self.records[i].pair_id
            if pid is None:
                continue
            if _label_eq(v, pos_value):
                by_pair_pos.setdefault(pid, []).append(i)
            elif _label_eq(v, neg_value):
                by_pair_neg.setdefault(pid, []).append(i)

        shared = sorted(
            pid for pid in (set(by_pair_pos) & set(by_pair_neg))
            if len(by_pair_pos[pid]) == 1 and len(by_pair_neg[pid]) == 1
        )
        if not shared:
            return None
        pos_idx = np.array([by_pair_pos[pid][0] for pid in shared], dtype=np.int64)
        neg_idx = np.array([by_pair_neg[pid][0] for pid in shared], dtype=np.int64)
        return pos_idx, neg_idx

    def paired_sides(
        self,
        label: str,
        pos_value: Any = None,
        neg_value: Any = None,
    ) -> tuple["Run", "Run"] | None:
        """Align paired records row-by-row if records carry ``pair_id`` with both sides present.

        Returns ``(pos_run, neg_run)`` sorted by ``pair_id``, or ``None`` if the run is not paired
        for this binary label.
        """
        pi = self.paired_indices(label, pos_value=pos_value, neg_value=neg_value)
        if pi is None:
            return None
        return self.take(pi[0].tolist()), self.take(pi[1].tolist())

    def save(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        tensors_dir = folder / "tensors"
        tensors_dir.mkdir(exist_ok=True)

        records_path = folder / "records.jsonl"
        with open(records_path, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

        tokens_sha256 = ""
        if self.tokens is not None:
            tokens_path = folder / "tokens.jsonl"
            with open(tokens_path, "w", encoding="utf-8") as f:
                for row in self.tokens:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            tokens_sha256 = sha256_file(tokens_path)

        tensor_shapes: dict[str, list[int]] = {}
        tensor_dtypes: dict[str, str] = {}
        tensor_sha256: dict[str, str] = {}
        point_files: dict[str, str] = {}
        used_files: set[str] = set()
        seen_cf: dict[str, str] = {}
        for point, arr in sorted(self.tensors.items()):
            cf = point.casefold()
            if cf in seen_cf and seen_cf[cf] != point:
                raise ValueError(
                    f"case-insensitive duplicate tensor point names: {seen_cf[cf]!r} and {point!r}"
                )
            seen_cf[cf] = point
            fname = _point_filename(point, used_files)
            used_files.add(fname.casefold())
            out_path = tensors_dir / fname
            contig = np.ascontiguousarray(arr)
            st_save_file({"data": contig}, str(out_path))
            tensor_shapes[point] = [int(d) for d in contig.shape]
            tensor_dtypes[point] = str(contig.dtype)
            tensor_sha256[point] = sha256_file(out_path)
            point_files[point] = fname

        tables_sha256: dict[str, str] = {}
        if self.tables:
            tables_dir = folder / "tables"
            tables_dir.mkdir(exist_ok=True)
            for name, rows in self.tables.items():
                _validate_safe_rel_name(name, kind="table name")
                tpath = tables_dir / f"{name}.jsonl"
                with open(tpath, "w", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                tables_sha256[name] = sha256_file(tpath)

        manifest = RunManifest.from_dict(self.manifest.to_dict())
        manifest.format = FORMAT_V2
        if not manifest.run:
            manifest.run = folder.name
        if not manifest.created_at:
            manifest.created_at = utc_now_iso()
        manifest.n_records = len(self.records)
        manifest.points = sorted(self.tensors)
        if not manifest.primary and self.tensors:
            manifest.primary = self.primary
        manifest.tensor_shapes = tensor_shapes
        manifest.tensor_dtypes = tensor_dtypes
        manifest.tensor_sha256 = tensor_sha256
        manifest.records_sha256 = sha256_file(records_path)
        manifest.tokens_sha256 = tokens_sha256
        manifest.tables = sorted(self.tables)
        manifest.tables_sha256 = tables_sha256
        manifest.extra = dict(manifest.extra, point_files=point_files)

        (folder / "run.json").write_text(
            json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self.manifest = manifest
        return folder

    @classmethod
    def load(cls, folder: str | Path, *, verify_checksums: bool = True) -> "Run":
        folder = Path(folder)
        info_path = folder / "run.json"
        if not info_path.exists():
            raise FileNotFoundError(f"{folder}: missing run.json")
        raw = json.loads(info_path.read_text(encoding="utf-8"))
        fmt = int(raw.get("format", 0))
        if fmt == FORMAT_V1 or (fmt == 0 and (folder / "messages.jsonl").exists()):
            from .compat import load_v1_as_run

            return load_v1_as_run(folder)
        if fmt > FORMAT_V2:
            raise ValueError(f"{folder}: run format {fmt} is newer than supported ({FORMAT_V2})")

        manifest = RunManifest.from_dict(raw)
        records_path = folder / "records.jsonl"
        if verify_checksums:
            if not manifest.records_sha256:
                raise ValueError(f"{records_path}: missing records_sha256 in run.json")
            got = sha256_file(records_path)
            if got != manifest.records_sha256:
                raise ValueError(f"{records_path}: SHA-256 mismatch (expected {manifest.records_sha256}, got {got})")

        with open(records_path, encoding="utf-8") as f:
            records = [Record.from_dict(json.loads(line)) for line in f if line.strip()]

        tokens = None
        tokens_path = folder / "tokens.jsonl"
        if verify_checksums and tokens_path.exists() and not manifest.tokens_sha256:
            # older manifests have no tokens_sha256: load, but say the file was not verified
            manifest.warnings.append(
                "tokens.jsonl was not verified: run.json has no tokens_sha256 (re-save the run to add it)"
            )
        if verify_checksums and manifest.tokens_sha256:
            if not tokens_path.exists():
                raise ValueError(f"{tokens_path}: missing file expected by tokens_sha256 in run.json")
            got = sha256_file(tokens_path)
            if got != manifest.tokens_sha256:
                raise ValueError(f"{tokens_path}: SHA-256 mismatch (expected {manifest.tokens_sha256}, got {got})")
        if tokens_path.exists():
            with open(tokens_path, encoding="utf-8") as f:
                tokens = [json.loads(line) for line in f if line.strip()]

        tensors: dict[str, np.ndarray] = {}
        point_files = (manifest.extra or {}).get("point_files") or {}
        tensors_dir = folder / "tensors"
        tensors_root = tensors_dir.resolve()
        for point in manifest.points:
            fname = point_files.get(point) or _point_filename(point)
            _validate_safe_rel_name(fname, kind=f"tensor filename for point {point!r}")
            tpath = (tensors_dir / fname).resolve()
            if tpath.parent != tensors_root:
                raise ValueError(f"unsafe tensor path {fname!r} for point {point!r} escapes {tensors_dir}")
            if verify_checksums:
                expected = manifest.tensor_sha256.get(point)
                if not expected:
                    raise ValueError(f"{tpath}: missing tensor_sha256 entry for point {point!r} in run.json")
                got = sha256_file(tpath)
                if got != expected:
                    raise ValueError(f"{tpath}: SHA-256 mismatch")
            loaded = st_load_file(str(tpath))
            tensors[point] = loaded["data"]

        tables: dict[str, list[dict[str, Any]]] = {}
        tables_dir = folder / "tables"
        tables_root = tables_dir.resolve()
        for name in manifest.tables:
            _validate_safe_rel_name(name, kind="table name")
            tpath = (tables_dir / f"{name}.jsonl").resolve()
            if tpath.parent != tables_root:
                raise ValueError(f"unsafe table path for {name!r} escapes {tables_dir}")
            if verify_checksums and manifest.tables_sha256 and name in manifest.tables_sha256:
                if not tpath.exists():
                    raise ValueError(f"{tpath}: missing table file expected by tables_sha256 in run.json")
                got = sha256_file(tpath)
                if got != manifest.tables_sha256[name]:
                    raise ValueError(f"{tpath}: SHA-256 mismatch")
            if tpath.exists():
                with open(tpath, encoding="utf-8") as f:
                    tables[name] = [json.loads(line) for line in f if line.strip()]

        return cls(records=records, tensors=tensors, manifest=manifest, tokens=tokens, tables=tables)
