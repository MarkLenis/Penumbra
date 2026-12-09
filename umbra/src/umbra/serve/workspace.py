"""Workspace manager, single-model GPU queue, inspector session cache, and background jobs for ``umbra.serve``."""

from __future__ import annotations

import json
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..measure.compare import compare
from ..measure.contrast import contrast
from ..measure.direction import direction
from ..measure.erase import erase_report
from ..measure.probe import probe
from ..measure.score import score
from ..measure.sensitivity import sensitivity
from ..measure.steer import resolve_probe, steer
from ..runtime import Backend, GpuWatch, capture, doctor, gpu_info, open_backend
from ..runtime.capture import VALID_POINTS
from ..runtime.chat import tokenize_chat
from ..store import Run, import_arrays
from ..store.schema import FORMAT_V1, FORMAT_V2, utc_now_iso
from ..view import kv_summary, logit_lens, render

NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_PRIVATE_V1_KEYS = frozenset({"kv_dir", "latents"})
MAX_INSPECT_TOKENS = 512
DEFAULT_MAX_SESSION_BYTES = 512 * 1024 * 1024
STAGING_DIRNAME = ".umbra-staging"
MAX_PROMPT_CHARS = 32_000
DEFAULT_MAX_JOBS = 100


class NotFound(LookupError):
    """Raised when a requested run, report, job, or inspector session does not exist."""


class BadRequest(ValueError):
    """Raised on invalid client identifiers, parameters, or disallowed operations."""


class Conflict(BadRequest):
    """Raised when an operation would overwrite an existing run without ``overwrite=True``."""


class _ClientDisconnected(Exception):
    """Internal signal used to stop SSE token generation immediately on client disconnect."""


def _canonical_model_key(path: str | Path | None) -> str:
    p_str = str(path or "").strip()
    if not p_str:
        return ""
    if p_str == "mock" or p_str.startswith("mock://"):
        return p_str
    return str(Path(p_str).resolve())


def _check_prompt_len(prompt: Any) -> None:
    if prompt is not None and len(str(prompt)) > MAX_PROMPT_CHARS:
        raise BadRequest(f"prompt is longer than {MAX_PROMPT_CHARS} characters")


class JobCancelled(RuntimeError):
    """Raised inside a job's progress callback once the workspace is closing."""


def validate_name(value: Any, kind: str = "name") -> str:
    """Validate a run ID or report name against path-traversal and safe character rules."""
    if not isinstance(value, str) or not NAME.match(value) or value in (".", "..") or ".." in value:
        raise BadRequest(f"bad {kind}: {value!r}")
    return value


def json_safe(obj: Any) -> Any:
    """Recursively convert NumPy objects and non-finite floats so JSON output is strictly RFC-8259 valid."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def _normalize_point_name(point: str) -> str:
    p = point.strip()
    if p in VALID_POINTS:
        return p
    if "." in p:
        base, suffix = p.rsplit(".", 1)
        if suffix in ("last", "mean", "all") and base in VALID_POINTS:
            return base
    return p


def _detect_vram_budget_mib() -> int:
    info = gpu_info()
    if info and isinstance(info.get("total_mib"), (int, float)):
        return int(round(float(info["total_mib"])))
    return 0


def summarize_report(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact JSON-safe summary dictionary from any Umbra report."""
    what = str(doc.get("what") or doc.get("kind") or "")
    out: dict[str, Any] = {"what": what}
    for key in ("run", "label", "point", "verdict", "verdict_detail", "warnings"):
        if key in doc:
            out[key] = doc[key]

    if what == "probe":
        for key in ("preset", "task", "n_records", "groups", "n_layers", "headline", "permutation", "baselines", "cost"):
            if key in doc:
                out[key] = doc[key]
        if doc.get("battery"):
            out["battery"] = [
                {k: r.get(k) for k in ("reader", "linear", "auroc", "ci", "status") if k in r}
                for r in doc["battery"]
            ]
        if isinstance(doc.get("erase"), Mapping):
            out["erase_verdict"] = doc["erase"].get("verdict")
        if isinstance(doc.get("sensitivity"), Mapping):
            out["smallest_read"] = doc["sensitivity"].get("smallest_read")
    elif what == "erase":
        for key in ("task", "n_records", "groups", "mask", "cost"):
            if key in doc:
                out[key] = doc[key]
        out["rows"] = [
            {
                "reader": r.get("reader"),
                "linear": r.get("linear"),
                "before_auroc": (r.get("before") or {}).get("auroc"),
                "after_auroc": (r.get("after") or {}).get("auroc"),
                "meaning": r.get("meaning"),
            }
            for r in doc.get("rows") or []
        ]
    elif what == "sensitivity":
        for key in ("n_records", "groups", "smallest_read", "reads_at", "rows", "cost"):
            if key in doc:
                out[key] = doc[key]
    elif what == "direction":
        for key in (
            "n_pos",
            "n_neg",
            "groups",
            "folds",
            "n_layers",
            "dim",
            "best_layer",
            "best_auroc",
            "best_raw_auroc",
            "recommended_layers",
            "cvec_path",
            "cvec_size_kb",
            "export",
        ):
            if key in doc:
                out[key] = doc[key]
    elif what == "compare":
        for key in ("run_a", "run_b", "n_layers", "alignment", "summary", "logits"):
            if key in doc:
                out[key] = doc[key]
        if isinstance(doc.get("drift"), Mapping):
            out["drift_overall"] = doc["drift"].get("overall")
        if isinstance(doc.get("probe_transfer"), Mapping):
            out["probe_transfer_overall"] = doc["probe_transfer"].get("overall")
    elif what == "contrast":
        for key in (
            "model_name",
            "text",
            "context_a",
            "context_b",
            "suffix",
            "n_text_tokens",
            "identical_tokenization",
            "identical_chunk_shape",
            "noise_floor",
            "resid_mean_rel_drift",
            "resid_peak_layer",
            "resid_max_rel_drift",
            "k_layer0_rel_drift",
            "v_layer0_rel_drift",
            "transplant_enabled",
            "transplant_verdict",
            "transplant_conditions",
            "logits",
        ):
            if key in doc:
                out[key] = doc[key]
    elif what == "steer":
        for key in ("cvec", "strengths", "steer_prompt", "baseline_output"):
            if key in doc:
                out[key] = doc[key]
        out["by_strength"] = [
            {
                k: r.get(k)
                for k in (
                    "strength",
                    "target_kl",
                    "target_top1_token",
                    "target_top1_changed",
                    "neutral_mean_kl",
                    "neutral_top1_flip_rate",
                    "side_effect_level",
                )
                if k in r
            }
            for r in doc.get("by_strength") or []
        ]
    elif what == "doctor":
        for key in ("ok", "passed", "total", "noise_floor", "noise_floor_detail", "checks", "seconds"):
            if key in doc:
                out[key] = doc[key]
    elif what == "lens":
        for key in (
            "session_id",
            "token_index",
            "token_id",
            "token_text",
            "n_tokens",
            "final_top1_matches_logits",
            "k_norm_mean",
            "v_norm_mean",
        ):
            if key in doc:
                out[key] = doc[key]
        out["layers"] = [
            {
                "layer": row.get("layer"),
                "top1": (row.get("top") or [{}])[0],
                "top1_prob": row.get("top1_prob"),
                "noise_top1_prob": row.get("noise_top1_prob"),
                "above_noise": row.get("above_noise"),
            }
            for row in doc.get("layers") or []
        ]
        if doc.get("track"):
            out["track"] = [
                {"token": t.get("token"), "probs": t.get("probs"), "ranks_top_k": t.get("ranks_top_k")}
                for t in doc["track"]
            ]
    elif what == "kv":
        for key in ("n_tokens", "cache_bytes", "bytes_per_token", "attention_sinks"):
            if key in doc:
                out[key] = doc[key]
    elif what == "score":
        for key in ("task", "reader", "counts"):
            if key in doc:
                out[key] = doc[key]
    return json_safe(out)


def _report_summary_line(doc: Mapping[str, Any]) -> str:
    for key in ("verdict", "verdict_detail"):
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    what = str(doc.get("what") or doc.get("kind") or "report")
    if what == "sensitivity":
        sr = doc.get("smallest_read")
        return f"Sensitivity smallest_read={sr}" if sr is not None else "Sensitivity: no shift reached threshold"
    if what == "doctor":
        return f"Doctor {'PASS' if doc.get('ok') else 'FAIL'}: {doc.get('passed')}/{doc.get('total')} checks"
    if what == "score":
        counts = doc.get("counts") or {}
        return f"Score: reads={counts.get('reads', 0)}, not_read={counts.get('not_read', 0)}"
    return what


class WorkspaceV2:
    """Thread-safe workspace for v2/v1 runs, serialized active Backend access, SSE jobs, and inspector sessions."""

    def __init__(
        self,
        root: str | Path,
        *,
        demo: bool = False,
        max_sessions: int = 8,
        max_session_bytes: int = DEFAULT_MAX_SESSION_BYTES,
        max_jobs: int = DEFAULT_MAX_JOBS,
        cache_dir: str | Path | None = None,
        seed_demo_run: bool = False,
    ) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.demo = bool(demo)
        self.max_sessions = max(1, int(max_sessions))
        self.max_session_bytes = max(1, int(max_session_bytes))
        self.max_jobs = max(1, int(max_jobs))
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

        self._gpu_lock = threading.Lock()
        self._backend: Backend | None = None
        self._model_meta: dict[str, Any] | None = None
        self._model_load_opts: dict[str, Any] | None = None

        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._sessions_lock = threading.Lock()

        self.jobs: dict[str, dict[str, Any]] = {}
        self._job_subs: dict[str, list[queue.Queue[dict[str, Any] | None]]] = {}
        self._jobs_lock = threading.Lock()

        self._closed = threading.Event()
        self._gpu_queue: queue.Queue[tuple[Callable[[], None], Callable[[str], None]] | None] = queue.Queue()
        self._gpu_worker = threading.Thread(target=self._gpu_worker_loop, daemon=True, name="umbra-gpu-worker")
        self._gpu_worker.start()

        self._vram_budget_mib = _detect_vram_budget_mib()

        if self.demo and seed_demo_run:
            self._ensure_demo_run()

    def _ensure_demo_run(self) -> None:
        """Seed a lightweight synthetic run + probe report when demo workspace is empty."""
        has_runs = any(p.is_dir() and (p / "run.json").is_file() for p in self.root.iterdir())
        if has_runs:
            return
        from ..measure import synthetic as synth_mod

        demo_name = "demo_synthetic"
        r = synth_mod.make_run(
            n_groups=8,
            per_group=4,
            n_layers=4,
            width=16,
            signal=2.5,
            signal_layers=(2, 3),
            seed=0,
            name=demo_name,
        )
        r.save(self.root / demo_name)
        doc = probe(r, "target", preset="quick", folds=4, boot=50, perms=20, seed=0)
        self._save_report(demo_name, "probe_target", doc)

    def _gpu_worker_loop(self) -> None:
        while True:
            item = self._gpu_queue.get()
            try:
                if item is None:
                    return
                run_fn, cancel_fn = item
                if self._closed.is_set():
                    cancel_fn("workspace closed")
                    continue
                run_fn()
            finally:
                self._gpu_queue.task_done()

    def close(self) -> None:
        self._closed.set()
        # Drain any queued GPU jobs that have not started yet so SSE subscribers unblock cleanly,
        # then wake the worker (the stop sentinel goes in after the drain, or the drain would eat it).
        # A running job stops at its next progress call (JobCancelled); one that reports none finishes.
        while True:
            try:
                item = self._gpu_queue.get_nowait()
            except queue.Empty:
                break
            try:
                if item is not None:
                    _, cancel_fn = item
                    cancel_fn("workspace closed")
            finally:
                self._gpu_queue.task_done()
        self._gpu_queue.put(None)

        if threading.current_thread() is not self._gpu_worker and self._gpu_worker.is_alive():
            self._gpu_worker.join(timeout=2.0)

        with self._gpu_lock:
            if self._backend is not None:
                try:
                    self._backend.close()
                finally:
                    self._backend = None
                    self._model_meta = None
                    self._model_load_opts = None
        with self._sessions_lock:
            self._sessions.clear()
        with self._jobs_lock:
            for jid, subs in list(self._job_subs.items()):
                j = self.jobs.get(jid)
                if j is not None and j["status"] in ("running", "queued"):
                    j["status"] = "failed"
                    j["error"] = "workspace closed"
                for q in list(subs):
                    q.put(None)

    # ---- model management (single active Backend serialized by _gpu_lock) ----

    def _clear_sessions(self) -> None:
        with self._sessions_lock:
            self._sessions.clear()

    def _open_backend_timed(
        self,
        path_str: str,
        *,
        is_mock: bool,
        n_gpu_layers: int,
        n_ctx: int,
        flash_attn: bool,
        n_threads: int | None,
    ) -> tuple[Backend, dict[str, Any]]:
        t0 = time.perf_counter()
        if is_mock:
            be, _ = open_backend(
                path_str,
                n_ctx=int(n_ctx),
                n_gpu_layers=int(n_gpu_layers),
                flash_attn=bool(flash_attn),
                n_threads=n_threads,
            )
            vram_delta = 0.0
        else:
            with GpuWatch() as watch:
                be, _ = open_backend(
                    path_str,
                    n_ctx=int(n_ctx),
                    n_gpu_layers=int(n_gpu_layers),
                    flash_attn=bool(flash_attn),
                    n_threads=n_threads,
                )
            vram_delta = float(watch.delta_used_mib) if watch.delta_used_mib is not None else 0.0

        load_seconds = round(time.perf_counter() - t0, 3)
        meta = be.info.to_dict()
        meta["load_seconds"] = load_seconds
        meta["vram_delta_mib"] = vram_delta
        return be, meta

    def _load_model_unlocked(
        self,
        path: str | Path,
        *,
        n_gpu_layers: int = -1,
        n_ctx: int = 4096,
        flash_attn: bool = False,
        n_threads: int | None = None,
    ) -> dict[str, Any]:
        p_str = str(path or "").strip()
        if not p_str:
            raise BadRequest("model path is required")
        is_mock = p_str == "mock" or p_str.startswith("mock://")
        if not is_mock and not Path(p_str).is_file():
            raise BadRequest(f"model file not found: {p_str}")

        canon_path = _canonical_model_key(p_str)
        prev_backend = self._backend
        prev_opts = self._model_load_opts

        # Only unload the old backend before loading when both old and new hold GPU VRAM.
        need_vram_free = (
            prev_backend is not None
            and not is_mock
            and int(n_gpu_layers) != 0
            and prev_backend.info.backend_name != "mock"
            and bool(prev_backend.info.gpu_offload)
        )

        if need_vram_free and prev_backend is not None:
            try:
                prev_backend.close()
            finally:
                self._backend = None
                self._model_meta = None
                self._model_load_opts = None
            try:
                be, meta = self._open_backend_timed(
                    canon_path,
                    is_mock=is_mock,
                    n_gpu_layers=int(n_gpu_layers),
                    n_ctx=int(n_ctx),
                    flash_attn=bool(flash_attn),
                    n_threads=n_threads,
                )
            except Exception:
                # Best-effort restore of previous model so a failed swap does not leave the workspace broken
                if prev_opts is not None:
                    try:
                        r_be, r_meta = self._open_backend_timed(
                            prev_opts["path"],
                            is_mock=bool(prev_opts["is_mock"]),
                            n_gpu_layers=int(prev_opts["n_gpu_layers"]),
                            n_ctx=int(prev_opts["n_ctx"]),
                            flash_attn=bool(prev_opts["flash_attn"]),
                            n_threads=prev_opts["n_threads"],
                        )
                        self._backend = r_be
                        self._model_meta = r_meta
                        self._model_load_opts = prev_opts
                    except Exception:
                        pass
                raise
        else:
            be, meta = self._open_backend_timed(
                canon_path,
                is_mock=is_mock,
                n_gpu_layers=int(n_gpu_layers),
                n_ctx=int(n_ctx),
                flash_attn=bool(flash_attn),
                n_threads=n_threads,
            )
            if prev_backend is not None:
                try:
                    prev_backend.close()
                except Exception:
                    pass

        self._backend = be
        self._model_meta = meta
        self._model_load_opts = {
            "path": canon_path,
            "is_mock": is_mock,
            "n_gpu_layers": int(n_gpu_layers),
            "n_ctx": int(n_ctx),
            "flash_attn": bool(flash_attn),
            "n_threads": n_threads,
        }
        self._clear_sessions()
        return dict(meta)

    def load_model(
        self,
        path: str | Path,
        *,
        n_gpu_layers: int = -1,
        n_ctx: int = 4096,
        flash_attn: bool = False,
        n_threads: int | None = None,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("model loading is disabled in demo mode")
        if self._closed.is_set():
            raise BadRequest("workspace is closed")
        with self._gpu_lock:
            return self._load_model_unlocked(
                path,
                n_gpu_layers=n_gpu_layers,
                n_ctx=n_ctx,
                flash_attn=flash_attn,
                n_threads=n_threads,
            )

    def unload_model(self) -> None:
        if self.demo:
            raise BadRequest("model unloading is disabled in demo mode")
        with self._gpu_lock:
            if self._backend is not None:
                try:
                    self._backend.close()
                finally:
                    self._backend = None
                    self._model_meta = None
                    self._model_load_opts = None
        self._clear_sessions()

    def model_state(self) -> dict[str, Any] | None:
        return dict(self._model_meta) if self._model_meta is not None else None

    def _get_or_load_backend_unlocked(
        self,
        model: str | Path | None = None,
        *,
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
        flash_attn: bool = False,
    ) -> Backend:
        if self._closed.is_set():
            raise BadRequest("workspace is closed")
        if model is None or str(model).strip() == "":
            if self._backend is None:
                raise BadRequest("no model loaded; load a model first or specify 'model'")
            return self._backend
        m_str = str(model).strip()
        if self._backend is not None:
            info = self._backend.info
            req_key = _canonical_model_key(m_str)
            cur_key = _canonical_model_key(info.path)
            if (req_key and req_key == cur_key) or (m_str == "mock" and info.backend_name == "mock"):
                return self._backend
        self._load_model_unlocked(
            m_str,
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            flash_attn=flash_attn,
        )
        assert self._backend is not None
        return self._backend

    def ensure_model_available(self, model: str | Path | None = None) -> None:
        """Validate early (before spawning a background job) that a model is loaded or explicitly specified."""
        if model is not None and str(model).strip():
            m_str = str(model).strip()
            if m_str != "mock" and not m_str.startswith("mock://") and not Path(m_str).is_file():
                raise BadRequest(f"model file not found: {m_str}")
            return
        if self._backend is None:
            raise BadRequest("no model loaded; load a model first or specify 'model'")

    def health(self) -> dict[str, Any]:
        with self._jobs_lock:
            running = sum(1 for j in self.jobs.values() if j["status"] in ("running", "queued"))
        n_runs = sum(1 for p in self.root.iterdir() if p.is_dir() and (p / "run.json").is_file())
        return {
            "status": "ok",
            "service": "umbra",
            "mode": "demo" if self.demo else "live",
            "version": __version__,
            "runs_dir": str(self.root),
            "vram_budget_mib": self._vram_budget_mib,
            "n_runs": n_runs,
            "runs": n_runs,
            "running_jobs": running,
            "running": running,
            "model": self.model_state(),
        }

    # ---- runs & reports (Format v2 + transparent v1) ----

    def run_dir(self, run: str) -> Path:
        rid = validate_name(run, "run id")
        d = self.root / rid
        if not (d / "run.json").is_file():
            raise NotFound(f"no run '{rid}' in the workspace")
        return d

    def load_run(self, run: str) -> Run:
        return Run.load(self.run_dir(run))

    def run_summary(self, run: str) -> dict[str, Any]:
        d = self.run_dir(run)
        raw = json.loads((d / "run.json").read_text(encoding="utf-8"))
        fmt = int(raw.get("format", 0))
        is_v1 = fmt == FORMAT_V1 or (fmt == 0 and (d / "messages.jsonl").is_file())

        if is_v1:
            info = {k: v for k, v in raw.items() if k not in _PRIVATE_V1_KEYS}
            groups_set: set[str] = set()
            n_records = 0
            msg_path = d / "messages.jsonl"
            if msg_path.is_file():
                with open(msg_path, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        n_records += 1
                        if row.get("group") is not None:
                            groups_set.add(str(row["group"]))
            model_raw = info.get("model")
            model_name = model_raw.get("name", "") if isinstance(model_raw, dict) else str(model_raw or "")
            labels = ["secret"]
            for p_key in sorted((info.get("pairs") or {}).keys()):
                if p_key not in labels:
                    labels.append(p_key)
            points = list(info.get("arrays") or [])
            if not points and info.get("primary"):
                points = [str(info["primary"])]
            n_msg = int(info.get("messages", n_records))
            n_games = int(info.get("games", len(groups_set)))
            stamp = str(info.get("stamp") or "")
            pairs_list = sorted((info.get("pairs") or {}).keys())
            reports = self.reports(d.name)
            return {
                "run": d.name,
                "id": d.name,
                "format_version": FORMAT_V1,
                "model_name": model_name,
                "model": model_name,
                "arch": str(model_raw.get("arch", "")) if isinstance(model_raw, dict) else "",
                "quant": str(model_raw.get("quant", "")) if isinstance(model_raw, dict) else "",
                "n_records": n_msg,
                "messages": n_msg,
                "groups": n_games,
                "games": n_games,
                "labels": labels,
                "points": points,
                "kinds": info.get("kinds"),
                "kind": info.get("kind"),
                "source": info.get("source"),
                "channel": info.get("channel"),
                "pairs": pairs_list,
                "reports": reports,
                "created_at": stamp,
                "stamp": stamp,
            }

        groups_set = set()
        labels_set: set[str] = set()
        n_records = 0
        rec_path = d / "records.jsonl"
        if rec_path.is_file():
            with open(rec_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    n_records += 1
                    if row.get("group") is not None:
                        groups_set.add(str(row["group"]))
                    for k, v in (row.get("labels") or {}).items():
                        if v is not None and v != "":
                            labels_set.add(str(k))

        model_info = raw.get("model") or {}
        doc_info = raw.get("doctor") or {}
        nf = doc_info.get("noise_floor")
        nf_val = nf.get("max_rel") if isinstance(nf, dict) else nf
        model_name = str(model_info.get("name") or raw.get("source") or "")
        n_rec = int(raw.get("n_records", n_records))
        n_grp = len(groups_set)
        pts = list(raw.get("points") or [])
        created = str(raw.get("created_at") or "")
        raw_pairs = raw.get("pairs")
        pairs_list = sorted(raw_pairs.keys()) if isinstance(raw_pairs, Mapping) else list(raw_pairs or [])
        return {
            "run": d.name,
            "id": d.name,
            "format_version": fmt or FORMAT_V2,
            "model_name": model_name,
            "model": model_name,
            "arch": str(model_info.get("arch") or ""),
            "quant": str(model_info.get("quant") or ""),
            "n_records": n_rec,
            "messages": n_rec,
            "groups": n_grp,
            "games": n_grp,
            "labels": sorted(labels_set),
            "points": pts,
            "kinds": pts,
            "kind": str(raw.get("kind") or raw.get("source") or "v2"),
            "source": raw.get("source"),
            "channel": raw.get("channel"),
            "pairs": pairs_list,
            "reports": self.reports(d.name),
            "created_at": created,
            "stamp": created,
            "doctor_ok": doc_info.get("ok") if doc_info else None,
            "noise_floor": float(nf_val) if isinstance(nf_val, (int, float)) else None,
        }

    def runs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for d in sorted(p for p in self.root.iterdir() if p.is_dir() and (p / "run.json").is_file()):
            out.append(self.run_summary(d.name))
        return out

    def reports(self, run: str) -> list[str]:
        rep = self.run_dir(run) / "reports"
        return sorted(p.stem for p in rep.glob("*.json")) if rep.is_dir() else []

    def report(self, run: str, name: str) -> dict[str, Any]:
        rname = validate_name(name, "report name")
        p = self.run_dir(run) / "reports" / f"{rname}.json"
        if not p.is_file():
            raise NotFound(f"no report '{rname}' for run '{run}'")
        return json.loads(p.read_text(encoding="utf-8"))

    def report_html(self, run: str, name: str) -> str:
        doc = self.report(run, name)
        p = self.run_dir(run) / "reports" / f"{validate_name(name, 'report name')}.html"
        if p.is_file():
            return p.read_text(encoding="utf-8")
        return render(doc)

    def list_all_reports(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for rsum in self.runs():
            run_id = rsum["run"]
            for name in rsum["reports"]:
                try:
                    doc = self.report(run_id, name)
                except Exception:
                    continue
                kind = str(doc.get("what") or doc.get("kind") or "probe")
                entries.append(
                    {
                        "id": f"{run_id}:{name}",
                        "run": run_id,
                        "name": name,
                        "kind": kind,
                        "created_at": str(doc.get("created_at") or rsum.get("created_at") or ""),
                        "summary": _report_summary_line(doc),
                        "html_url": f"/reports/{run_id}/{name}.html",
                        "json_url": f"/api/runs/{run_id}/reports/{name}",
                    }
                )
        return entries

    def _save_report(self, run: str, name: str, doc: dict[str, Any]) -> Path:
        rdir = self.run_dir(run)
        rname = validate_name(name, "report name")
        out_path = rdir / "reports" / f"{rname}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(json_safe(doc), indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        out_path.with_suffix(".html").write_text(render(doc), encoding="utf-8")
        return out_path

    # ---- inspector session cache (OrderedDict, max_sessions & max_session_bytes) ----

    def _session_bytes_unlocked(self) -> int:
        return sum(int(s.get("_nbytes") or 0) for s in self._sessions.values())

    def _put_session(self, session: dict[str, Any]) -> str:
        sid = str(session.get("session_id") or uuid.uuid4().hex[:12])
        session["session_id"] = sid
        nbytes = 0
        for arr_key in ("resid", "k_norms", "v_norms"):
            arr = session.get(arr_key)
            if isinstance(arr, np.ndarray):
                nbytes += int(arr.nbytes)
        session["_nbytes"] = nbytes
        with self._sessions_lock:
            self._sessions[sid] = session
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self.max_sessions or (
                self._session_bytes_unlocked() > self.max_session_bytes and len(self._sessions) > 1
            ):
                self._sessions.popitem(last=False)
        return sid

    def _get_session(self, session_id: str) -> dict[str, Any]:
        with self._sessions_lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                raise NotFound(f"no inspect session '{session_id}'")
            self._sessions.move_to_end(session_id)
            return sess

    # ---- shared sync execution helpers (used by HTTP and MCP) ----

    def run_doctor(
        self,
        *,
        model: str | Path | None = None,
        seed: int = 0,
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
        flash_attn: bool = False,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("doctor is disabled in demo mode")
        t0 = time.perf_counter()
        with self._gpu_lock:
            be = self._get_or_load_backend_unlocked(
                model, n_ctx=int(n_ctx), n_gpu_layers=int(n_gpu_layers), flash_attn=bool(flash_attn)
            )
            doc = doctor(be, seed=int(seed), cache_dir=self.cache_dir)

        checks_in = doc.get("checks") or []
        checks_out: list[dict[str, Any]] = []
        for c in checks_in:
            row = dict(c)
            if "detail" not in row:
                extras = {k: v for k, v in row.items() if k not in ("name", "ok")}
                row["detail"] = ", ".join(f"{k}={v}" for k, v in extras.items())
            if "threshold" in row and not isinstance(row["threshold"], str):
                row["threshold"] = str(row["threshold"])
            checks_out.append(row)

        raw_nf = doc.get("noise_floor") or {}
        nf_val = float(raw_nf.get("max_rel", 0.0)) if isinstance(raw_nf, Mapping) else float(raw_nf or 0.0)
        nf_detail = (
            {
                "rel_repeat": 0.0,
                "rel_3chunk": float(raw_nf.get("rel_3chunk", 0.0)),
                "rel_1by1": float(raw_nf.get("rel_1by1", 0.0)),
                "argmax_agree": bool(raw_nf.get("argmax_3chunk", True) and raw_nf.get("argmax_1by1", True)),
            }
            if isinstance(raw_nf, Mapping)
            else None
        )
        doc["what"] = "doctor"
        doc["passed"] = sum(1 for c in checks_out if c.get("ok"))
        doc["total"] = len(checks_out)
        doc["noise_floor"] = nf_val
        doc["noise_floor_unit"] = raw_nf.get("unit") if isinstance(raw_nf, Mapping) else None
        doc["noise_floor_detail"] = nf_detail
        doc["gpu_warning"] = None
        doc["checks"] = checks_out
        doc["seconds"] = round(time.perf_counter() - t0, 3)
        return json_safe(doc)

    def run_capture(
        self,
        *,
        out_name: str,
        prompts_path: str | Path | None = None,
        prompts: Sequence[Mapping[str, Any]] | None = None,
        model: str | Path | None = None,
        points: Sequence[str] = ("resid",),
        at: str = "last",
        text_col: str = "text",
        label_col: str | Sequence[str] | None = None,
        group_col: str | None = None,
        id_col: str | None = None,
        pair_col: str | None = None,
        context_col: str | None = None,
        capture_method: str = "cb_eval",
        dtype: str = "float16",
        save_tokens: bool = True,
        resume: bool = True,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        flash_attn: bool = False,
        on_progress: Callable[[int, int], None] | None = None,
        overwrite: bool = False,
        allow_untested: bool = False,
        budget_gib: float | None = None,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("capture is disabled in demo mode")
        rname = validate_name(out_name, "run id")

        if prompts is not None:
            prompts_arg: Sequence[Mapping[str, Any]] | Path = prompts
            load_kwargs: dict[str, Any] = {}
        elif prompts_path is not None and str(prompts_path).strip():
            ppath = Path(str(prompts_path))
            if not ppath.is_file():
                raise BadRequest(f"prompts file not found: {ppath}")
            prompts_arg = ppath
            load_kwargs = {}
        else:
            raise BadRequest("prompts_path or prompts is required")

        norm_points = [_normalize_point_name(p) for p in points if str(p).strip()] or ["resid"]
        eff_text_col = str(text_col or "text").strip() or "text"
        eff_group = str(group_col).strip() if group_col is not None and str(group_col).strip() else None
        eff_id = str(id_col).strip() if id_col is not None and str(id_col).strip() else None
        eff_pair = str(pair_col).strip() if pair_col is not None and str(pair_col).strip() else None
        eff_ctx = str(context_col).strip() if context_col is not None and str(context_col).strip() else None

        if isinstance(label_col, str):
            eff_labels: list[str] | None = [x.strip() for x in label_col.split(",") if x.strip()] or None
        elif label_col is not None:
            eff_labels = [str(x).strip() for x in label_col if str(x).strip()] or None
        else:
            eff_labels = None

        load_kwargs.update(
            {
                "text_col": eff_text_col,
                "label_cols": eff_labels,
                "group_col": eff_group,
                "id_col": eff_id,
                "pair_col": eff_pair,
                "context_col": eff_ctx,
            }
        )

        with self._gpu_lock:
            be = self._get_or_load_backend_unlocked(
                model, n_ctx=int(n_ctx), n_gpu_layers=int(n_gpu_layers), flash_attn=bool(flash_attn)
            )
            capture(
                be,
                prompts_arg,
                out_dir=self.root / rname,
                points=tuple(norm_points),
                at=at,
                capture_method=capture_method,
                save_tokens=bool(save_tokens),
                dtype=dtype,
                resume=bool(resume),
                on_progress=on_progress,
                overwrite=bool(overwrite),
                allow_untested=bool(allow_untested),
                **({"budget_gib": float(budget_gib)} if budget_gib is not None else {}),
                **load_kwargs,
            )
        return self.run_summary(rname)

    def _prepare_overwrite_dir(self, dest: Path, *, overwrite: bool, label: str) -> None:
        if dest.exists() and any(dest.iterdir()):
            if not overwrite:
                raise Conflict(f"run '{label}' already exists; pass overwrite=True to replace it")

    def _staging_dir(self) -> Path:
        """A fresh folder under ``<root>/.umbra-staging/`` (not listed as a run) to build an import in."""
        d = self.root / STAGING_DIRNAME / uuid.uuid4().hex[:12]
        d.mkdir(parents=True, exist_ok=False)
        return d

    def _swap_in(self, built: Path, dest: Path) -> None:
        """Replace ``dest`` wholly with the finished import ``built``: no file of the old run survives."""
        if dest.exists():
            trash = self.root / STAGING_DIRNAME / f"old-{uuid.uuid4().hex[:12]}"
            dest.rename(trash)
            shutil.rmtree(trash, ignore_errors=True)
        built.rename(dest)

    def check_import_target(self, out_name: str, *, overwrite: bool = False) -> None:
        rname = validate_name(out_name, "run id")
        self._prepare_overwrite_dir(self.root / rname, overwrite=overwrite, label=rname)

    def run_import(
        self,
        *,
        tensors_path: str | Path,
        out_name: str,
        labels_path: str | Path | None = None,
        label_col: str | Sequence[str] | None = None,
        group_col: str | None = None,
        text_col: str | None = None,
        id_col: str | None = None,
        pair_col: str | None = None,
        context_col: str | None = None,
        array_key: str | None = None,
        point_name: str | None = None,
        dtype: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("import is disabled in demo mode")
        rname = validate_name(out_name, "run id")
        dest = self.root / rname
        self._prepare_overwrite_dir(dest, overwrite=bool(overwrite), label=rname)

        tpath = Path(str(tensors_path or ""))
        if not str(tensors_path or "").strip() or not tpath.is_file():
            raise BadRequest(f"tensors file not found: {tensors_path!r}")

        lpath: Path | None = None
        if labels_path is not None and str(labels_path).strip():
            lpath = Path(str(labels_path))
            if not lpath.is_file():
                raise BadRequest(f"labels file not found: {labels_path!r}")

        def _opt(val: str | None) -> str | None:
            if val is None:
                return None
            s = str(val).strip()
            return s if s else None

        eff_label: str | Sequence[str] | None
        if isinstance(label_col, str):
            eff_label = _opt(label_col)
        elif label_col is not None:
            cleaned = [str(x).strip() for x in label_col if str(x).strip()]
            eff_label = cleaned or None
        else:
            eff_label = None

        run_obj = import_arrays(
            tpath,
            labels_path=lpath,
            label_col=eff_label,
            group_col=_opt(group_col),
            text_col=_opt(text_col),
            id_col=_opt(id_col),
            pair_col=_opt(pair_col),
            context_col=_opt(context_col),
            array_key=_opt(array_key),
            point_name=_opt(point_name),
            run_name=rname,
            dtype=_opt(dtype),
        )
        stage = self._staging_dir()
        try:
            run_obj.save(stage / rname)
            self._prepare_overwrite_dir(dest, overwrite=bool(overwrite), label=rname)
            self._swap_in(stage / rname, dest)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return self.run_summary(rname)

    def run_legacy_check(self, check: str, run: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Run a legacy v1 check (audit, scan, mask, decode, relay, canary, seal, verify) via ``umbra.service``."""
        if self.demo:
            raise BadRequest(f"{check} is disabled in demo mode")
        from ..service import BadRequest as LegacyBadRequest
        from ..service import NotFound as LegacyNotFound
        from ..service import Workspace as LegacyWorkspace

        rid = validate_name(run, "run id")
        self.run_dir(rid)
        legacy_ws = LegacyWorkspace(self.root)
        try:
            doc = legacy_ws.check(check, rid, dict(args or {}))
        except LegacyNotFound as exc:
            raise NotFound(str(exc)) from exc
        except LegacyBadRequest as exc:
            raise BadRequest(str(exc)) from exc
        return json_safe(doc)

    def check_legacy_import_targets(
        self,
        log: str | Path,
        *,
        batch: str | None = None,
        overwrite: bool = False,
    ) -> list[str]:
        from ..capture import penumbra_latent

        log_path = Path(str(log or ""))
        if not str(log or "").strip() or not log_path.is_file():
            raise BadRequest(f"no event log at {log_path}")
        only = str(batch).strip() if batch else None
        targets: list[str] = []
        for batch_id, info in sorted(penumbra_latent.batches(log_path).items()):
            if only and only not in batch_id:
                continue
            rid = validate_name(penumbra_latent.run_id(info["start"]), "run id")
            self._prepare_overwrite_dir(self.root / rid, overwrite=overwrite, label=rid)
            targets.append(rid)
        return targets

    def run_legacy_import(
        self,
        *,
        log: str | Path,
        latents: str | Path,
        batch: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Import Penumbra latent batches (L-16, H, L-noise) into the workspace."""
        if self.demo:
            raise BadRequest("import is disabled in demo mode")
        from ..capture import penumbra_latent

        log_path = Path(str(log or ""))
        lat_path = Path(str(latents or ""))
        if not str(log or "").strip() or not log_path.is_file():
            raise BadRequest(f"no event log at {log_path}")
        if not str(latents or "").strip() or not lat_path.is_dir():
            raise BadRequest(f"no folder of latents at {lat_path}")

        only = str(batch).strip() if batch else None
        self.check_legacy_import_targets(log_path, batch=only, overwrite=bool(overwrite))
        # Build every run in a staging folder first: an existing run is replaced only once its new
        # version has been written, and nothing is deleted when the import produces nothing.
        stage = self._staging_dir()
        try:
            done = penumbra_latent.import_all(log_path, lat_path, stage, only=only)
            if not done:
                raise BadRequest("no L-16, H or L-noise batch of this log has vectors under that folder")
            for _b, built, _n in done:
                dest = self.root / built.name
                self._prepare_overwrite_dir(dest, overwrite=bool(overwrite), label=built.name)
                self._swap_in(Path(built), dest)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        runs_out = [{"run": Path(p).name, "batch_id": b, "messages": n} for b, p, n in done]
        return {"runs": runs_out}

    def run_score(
        self,
        run: str,
        label: str,
        *,
        point: str | None = None,
        reader: str = "diff_means",
        folds: int = 8,
        boot: int = 500,
        seed: int = 0,
        threshold: float = 0.0,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("score is disabled in demo mode")
        if not label or not str(label).strip():
            raise BadRequest("label is required")
        r = self.load_run(run)
        doc = score(
            r,
            label,
            point=point or None,
            reader=str(reader or "diff_means"),
            folds=int(folds),
            boot=int(boot),
            seed=int(seed),
            threshold=float(threshold),
        )
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label))[:40] or "label"
        self._save_report(run, f"score_{safe_label}", doc)
        return json_safe(doc)

    def run_probe(
        self,
        run: str,
        label: str,
        *,
        point: str | None = None,
        preset: str = "standard",
        erase_method: str = "leace",
        folds: int | None = None,
        boot: int | None = None,
        perms: int | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("probe is disabled in demo mode")
        if not label or not str(label).strip():
            raise BadRequest("label is required")
        r = self.load_run(run)
        doc = probe(
            r,
            label,
            point=point or None,
            preset=preset,
            folds=folds,
            boot=boot,
            perms=perms,
            seed=int(seed),
            erase_method=erase_method,
        )
        for row in doc.get("by_layer") or []:
            if "ci" not in row:
                a = row.get("auroc")
                row["ci"] = [a, a]
        for row in doc.get("battery") or []:
            if "status" not in row:
                a = row.get("auroc")
                ci = row.get("ci") or [float("nan"), float("nan")]
                ok = isinstance(a, (int, float)) and np.isfinite(a) and a >= 0.65 and np.isfinite(ci[0]) and ci[0] > 0.5
                row["status"] = "reads" if ok else "not_read_by_this_reader"
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label))[:40] or "label"
        self._save_report(run, f"probe_{safe_label}", doc)
        return json_safe(doc)

    def run_erase(
        self,
        run: str,
        label: str,
        *,
        method: str = "leace",
        k: int = 1,
        point: str | None = None,
        reps: int = 6,
        folds: int = 8,
        boot: int = 500,
        seed: int = 0,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("erase is disabled in demo mode")
        if not label or not str(label).strip():
            raise BadRequest("label is required")
        r = self.load_run(run)
        doc = erase_report(
            r,
            label,
            method=method,
            k=int(k),
            point=point or None,
            reps=int(reps),
            folds=int(folds),
            boot=int(boot),
            seed=int(seed),
        )
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label))[:40] or "label"
        self._save_report(run, f"erase_{method}_{safe_label}", doc)
        return json_safe(doc)

    def run_sensitivity(
        self,
        run: str,
        *,
        point: str | None = None,
        seed_text: str = "umbra-sensitivity",
        folds: int = 8,
        boot: int = 500,
        seed: int = 0,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("sensitivity is disabled in demo mode")
        r = self.load_run(run)
        doc = sensitivity(
            r,
            point=point or None,
            seed_text=seed_text,
            folds=int(folds),
            boot=int(boot),
            seed=int(seed),
        )
        self._save_report(run, "sensitivity", doc)
        return json_safe(doc)

    def run_direction(
        self,
        run: str,
        label: str,
        *,
        point: str | None = None,
        export_name: str | None = None,
        arch: str | None = None,
        layers: Sequence[int] | None = None,
        one_based: bool = True,
        folds: int = 8,
        boot: int = 500,
        seed: int = 0,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("direction is disabled in demo mode")
        if not label or not str(label).strip():
            raise BadRequest("label is required")
        rdir = self.run_dir(run)
        r = Run.load(rdir)
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label))[:40] or "label"
        if export_name is not None and str(export_name).strip():
            ename = validate_name(str(export_name).strip(), "export name")
            if not ename.endswith(".gguf"):
                ename = f"{ename}.cvec.gguf"
        else:
            ename = f"{safe_label}.cvec.gguf"
        export_path = rdir / ename

        doc = direction(
            r,
            label,
            point=point or None,
            folds=int(folds),
            boot=int(boot),
            seed=int(seed),
            export_path=export_path,
            arch=arch or None,
            layers=[int(x) for x in layers] if layers is not None else None,
            one_based=bool(one_based),
        )
        size_kb = round(export_path.stat().st_size / 1024.0, 2) if export_path.is_file() else 0.0
        doc["cvec_path"] = str(export_path)
        doc["cvec_size_kb"] = size_kb
        doc.setdefault("steer_prompt", "")
        doc.setdefault("baseline_output", "")
        doc.setdefault("by_strength", [])
        self._save_report(run, f"direction_{safe_label}", doc)
        return json_safe(doc)

    def run_compare(
        self,
        run_a: str,
        run_b: str,
        *,
        point: str | None = None,
        label: str | None = None,
        folds: int = 8,
        boot: int = 500,
        seed: int = 0,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("compare is disabled in demo mode")
        ra = self.load_run(run_a)
        rb = self.load_run(run_b)
        eff_label = label.strip() if isinstance(label, str) and label.strip() else None
        doc = compare(
            ra,
            rb,
            point=point or None,
            label=eff_label,
            folds=int(folds),
            boot=int(boot),
            seed=int(seed),
        )
        drift = doc.get("drift") or {}
        ov = drift.get("overall") or {}
        wc = drift.get("worst_layer_cosine") or {}
        wr = drift.get("worst_layer_rel_error") or {}
        pt = doc.get("probe_transfer") or {}
        pt_ov = pt.get("overall") or {}
        lg = doc.get("logits") or {}

        doc["label"] = eff_label or ""
        doc["summary"] = {
            "mean_cosine": ov.get("cosine"),
            "min_cosine": wc.get("cosine"),
            "min_cosine_layer": wc.get("layer"),
            "max_rel_error": wr.get("rel_error"),
            "max_rel_error_layer": wr.get("layer"),
            "transfer_a_to_b": pt_ov.get("transfer_a_to_b"),
            "transfer_b_to_b": pt_ov.get("auroc_b"),
            "transfer_drop": (-pt_ov["transfer_gap"]) if isinstance(pt_ov.get("transfer_gap"), (int, float)) else None,
            "direction_cosine": pt_ov.get("direction_cosine"),
            "logit_top1_agreement": lg.get("top1_agreement") if lg.get("available") else None,
            "logit_kl": lg.get("kl_divergence") if lg.get("available") else None,
        }
        pt_by_layer = {int(r["layer"]): r for r in (pt.get("by_layer") or [])}
        doc["by_layer"] = [
            {
                "layer": int(r["layer"]),
                "cosine": r.get("cosine"),
                "cosine_ci": r.get("cosine_ci"),
                "rel_error": r.get("rel_error"),
                "rel_error_ci": r.get("rel_error_ci"),
                "auroc_a_to_b": pt_by_layer.get(int(r["layer"]), {}).get("transfer_a_to_b"),
                "auroc_b_to_b": pt_by_layer.get(int(r["layer"]), {}).get("auroc_b"),
                "direction_cosine": pt_by_layer.get(int(r["layer"]), {}).get("direction_cosine"),
            }
            for r in (drift.get("by_layer") or [])
        ]
        rep_name = validate_name(f"compare_{validate_name(run_a, 'run id')}_vs_{validate_name(run_b, 'run id')}"[:80], "report name")
        self._save_report(run_a, rep_name, doc)
        return json_safe(doc)

    def run_contrast(
        self,
        *,
        text: str,
        context_a: str,
        context_b: str,
        suffix: str = "",
        transplant: bool = False,
        points: Sequence[str] = ("resid", "k", "v"),
        noise_floor: float | None = None,
        seed: int = 0,
        model: str | Path | None = None,
        save_run: str | None = None,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("contrast is disabled in demo mode")
        if not text or not str(text):
            raise BadRequest("text is required")
        with self._gpu_lock:
            be = self._get_or_load_backend_unlocked(model)
            doc = contrast(
                be,
                str(text),
                str(context_a or ""),
                str(context_b or ""),
                suffix=str(suffix or ""),
                transplant=bool(transplant),
                points=tuple(points),
                noise_floor=float(noise_floor) if noise_floor is not None else None,
                seed=int(seed),
            )

        resid = doc.get("resid") or {}
        k_blk = doc.get("k") or {}
        v_blk = doc.get("v") or {}
        tr = doc.get("transplant")
        toks = doc.get("tokens") or {}

        r_layers = resid.get("by_layer") or []
        k_layers = {int(r["layer"]): r for r in (k_blk.get("by_layer") or [])}
        v_layers = {int(r["layer"]): r for r in (v_blk.get("by_layer") or [])}

        doc["model_name"] = (doc.get("model") or {}).get("name", "")
        doc["n_text_tokens"] = toks.get("n_text", 0)
        doc["identical_tokenization"] = bool(toks.get("identical_tokenization", True))
        doc["identical_chunk_shape"] = bool(toks.get("identical_chunk_shape", True))
        doc["noise_floor"] = tr.get("noise_floor") if isinstance(tr, Mapping) else (noise_floor if noise_floor is not None else 0.1)
        doc["resid_mean_rel_drift"] = resid.get("mean_rel_drift", 0.0)
        doc["resid_peak_layer"] = resid.get("peak_layer", 0)
        doc["resid_max_rel_drift"] = resid.get("max_rel_drift", 0.0)
        doc["k_layer0_rel_drift"] = k_blk.get("layer0_rel_drift", 0.0)
        doc["v_layer0_rel_drift"] = v_blk.get("layer0_rel_drift", 0.0)
        doc["by_layer"] = [
            {
                "layer": int(r["layer"]),
                "resid_rel_drift": r.get("rel_drift", 0.0),
                "k_rel_drift": k_layers.get(int(r["layer"]), {}).get("rel_drift", 0.0),
                "v_rel_drift": v_layers.get(int(r["layer"]), {}).get("rel_drift", 0.0),
                "resid_cosine": r.get("cosine", 1.0),
            }
            for r in r_layers
        ]
        doc["transplant_enabled"] = bool(isinstance(tr, Mapping) and tr.get("ran"))
        doc["transplant_verdict"] = doc.get("verdict")
        conditions: list[dict[str, Any]] = []
        if isinstance(tr, Mapping) and tr.get("ran"):
            nf_eff = float(tr.get("noise_floor") or 0.1)
            shifts = tr.get("shifts") or {}
            labels_map = {
                "transplant": "KV Transplant (Context A -> B)",
                "noise": "Control: Matched-Norm Noise KV",
                "zero": "Control: Zeroed Span KV",
            }
            for mode in ("transplant", "noise", "zero"):
                sh = shifts.get(mode) or {}
                rd = float(sh.get("rel_diff", 0.0))
                conditions.append(
                    {
                        "mode": mode,
                        "label": labels_map[mode],
                        "rel_diff": rd,
                        "kl": sh.get("kl", 0.0),
                        "top1_token": sh.get("top1_token_mode", ""),
                        "top1_changed": bool(sh.get("top1_changed", False)),
                        "above_noise_floor": bool(np.isfinite(rd) and rd > nf_eff),
                    }
                )
        doc["transplant_conditions"] = conditions
        if save_run:
            self._save_report(save_run, "contrast", doc)
        return json_safe(doc)

    def _clamp_stats(
        self, run_dir: Path, label: str | None, point: str | None
    ) -> dict[int, tuple[np.ndarray, float, float]]:
        """Per layer of a run: the unit DiffMeans direction and the projections of the two class means on it."""
        from ..measure.stats import resolve_binary_labels
        from ..store import Run

        run = Run.load(run_dir)
        lbl = label
        if lbl is None:
            keys = sorted({k for r in run.records for k in (r.labels or {})})
            if len(keys) != 1:
                raise BadRequest(f"pass probe_label for run {run_dir.name} (labels: {keys})")
            lbl = keys[0]
        sub, raw_y = run.labeled_subset(lbl)
        keep, y_bin, _, _ = resolve_binary_labels(raw_y.tolist(), None, None)
        sub = sub if len(keep) == len(sub) else sub.take(keep)
        arr = sub.tensor(point or None)
        if arr.ndim < 3:
            raise BadRequest(f"run {run_dir.name} has no per-layer tensor for clamping")
        out: dict[int, tuple[np.ndarray, float, float]] = {}
        for l in range(arr.shape[1]):
            x = np.asarray(arr[:, l].reshape(len(sub), -1), dtype=np.float64)
            mp, mn = x[y_bin == 1].mean(axis=0), x[y_bin == 0].mean(axis=0)
            d = mp - mn
            n = float(np.linalg.norm(d))
            if n == 0.0:
                continue
            u = d / n
            out[l] = (u.astype(np.float32), float(mp @ u), float(mn @ u))
        return out

    def run_steer(
        self,
        *,
        cvec_path: str | Path,
        prompts: str | Sequence[str],
        neutral_prompts: Sequence[str] | None = None,
        strengths: Sequence[float] = (0.0, 1.0, 2.0, 4.0),
        max_tokens: int = 32,
        temperature: float = 0.0,
        layer_start: int | None = None,
        layer_end: int | None = None,
        seed: int = 0,
        model: str | Path | None = None,
        save_run: str | None = None,
        probe: str | Path | None = None,
        probe_label: str | None = None,
        probe_point: str | None = None,
        probe_layer: int | None = None,
        probe_read_layer: int | None = None,
        mode: str = "add",
    ) -> dict[str, Any]:
        """Steer with a control vector; ``probe`` (a run id or folder, a ``.npy`` or a ``.cvec.gguf``)
        adds the probe's score before and after, as ``umbra steer --probe`` does.

        ``mode`` "clamp" steers conditionally with the probe instead of adding the vector (``measure/steer.py``): the
        probe must be a run, and its DiffMeans direction and class means on every layer of the range are used."""
        if self.demo:
            raise BadRequest("steer is disabled in demo mode")
        raw_cvec = str(cvec_path or "").strip()
        if not raw_cvec:
            raise BadRequest("cvec_path is required")
        cpath = Path(raw_cvec)
        if not cpath.is_absolute() and not cpath.is_file():
            cpath = (self.root / raw_cvec).resolve()
        if not cpath.is_file():
            raise BadRequest(f"control vector file not found: {cvec_path!r}")

        prompt_list = [prompts] if isinstance(prompts, str) else [str(p) for p in prompts if str(p)]
        if not prompt_list:
            raise BadRequest("prompt or prompts is required")
        strength_list = [float(s) for s in strengths] if strengths else [0.0, 1.0, 2.0, 4.0]

        probe_src: Path | None = None
        if probe is not None and str(probe).strip():
            raw_probe = str(probe).strip()
            cand = Path(raw_probe)
            if not cand.exists() and NAME.match(raw_probe) and (self.root / raw_probe).is_dir():
                cand = self.root / raw_probe
            if not cand.exists():
                raise BadRequest(f"probe not found: {raw_probe!r} (a run id, a run folder, a .npy or a .cvec.gguf)")
            probe_src = cand

        if mode not in ("add", "clamp"):
            raise BadRequest(f"mode must be 'add' or 'clamp' (got {mode!r})")
        clamp_stats: dict[int, tuple[np.ndarray, float, float]] | None = None
        if mode == "clamp":
            if probe_src is None or not probe_src.is_dir():
                raise BadRequest("mode 'clamp' needs probe: a run with the label (its direction and class means)")
            clamp_stats = self._clamp_stats(probe_src, probe_label, probe_point)

        with self._gpu_lock:
            be = self._get_or_load_backend_unlocked(model)
            reader = None
            eff_probe_layer = probe_layer
            if probe_src is not None:
                reader, eff_probe_layer = resolve_probe(
                    str(probe_src),
                    probe_label=probe_label,
                    probe_point=probe_point,
                    probe_layer=probe_layer,
                    n_layer=be.info.n_layer,
                    n_embd=be.info.n_embd,
                    scaled=probe_src.is_dir(),
                )
            doc = steer(
                be,
                cpath,
                prompt_list,
                neutral_prompts=neutral_prompts,
                strengths=strength_list,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                layer_start=layer_start,
                layer_end=layer_end,
                probe_reader=reader,
                probe_layer=eff_probe_layer,
                probe_read_layer=probe_read_layer,
                seed=int(seed),
                mode=mode,
                clamp=clamp_stats,
            )
        if probe_src is not None:
            doc["probe_source"] = str(probe_src)
            # A run's probe is scaled as the Inspector's shading: class means at +1 and -1.
            doc["probe_units"] = "class_means" if probe_src.is_dir() else "raw"

        base0 = (doc.get("baseline") or [{}])[0]
        doc["steer_prompt"] = prompt_list[0]
        doc["baseline_output"] = base0.get("text", "")
        for row in doc.get("by_strength") or []:
            p0 = (row.get("prompts") or [{}])[0]
            se = row.get("side_effects") or {}
            row["target_output"] = p0.get("text", "")
            row["target_kl"] = row.get("target_mean_kl")
            row["target_top1_token"] = p0.get("top1_token", "")
            row["target_top1_changed"] = bool(p0.get("top1_changed", False))
            row["probe_score_before"] = base0.get("probe_score") or 0.0
            row["probe_score_after"] = p0.get("probe_score") or 0.0
            row["neutral_mean_kl"] = se.get("mean_kl_from_base")
            row["neutral_max_kl"] = se.get("max_kl_from_base")
            row["neutral_top1_flip_rate"] = se.get("top1_flip_rate")
            row["neutral_n_prompts"] = len(se.get("prompts") or [])
        if save_run:
            self._save_report(save_run, "steer", doc)
        return json_safe(doc)

    def run_lens(
        self,
        *,
        session_id: str | None = None,
        prompt: str | None = None,
        token_index: int = -1,
        top_k: int = 5,
        seed: int = 0,
        model: str | Path | None = None,
        track: Sequence[str] | None = None,
        track_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Lens of one token. ``track`` (texts, each read as its first token without BOS) and ``track_ids`` add the
        probability of those tokens at every layer (``track`` in the result), in top-k or not."""
        if self.demo:
            raise BadRequest("lens is disabled in demo mode")
        _check_prompt_len(prompt)
        if track is not None and (isinstance(track, str) or not isinstance(track, (list, tuple))):
            raise BadRequest("track must be a list of strings")
        if track_ids is not None and (isinstance(track_ids, str) or not isinstance(track_ids, (list, tuple))):
            raise BadRequest("track_ids must be a list of token ids")
        if len(track or ()) + len(track_ids or ()) > 16:
            raise BadRequest("at most 16 tracked tokens")

        def _track_ids(be: Any) -> list[int]:
            ids: list[int] = []
            for t in track_ids or ():
                try:
                    ids.append(int(t))
                except (TypeError, ValueError):
                    raise BadRequest(f"track_ids: not a token id: {t!r}") from None
            for txt in track or ():
                if not isinstance(txt, str) or not txt:
                    raise BadRequest("track: every entry must be a non-empty string")
                tt = be.tokenize(txt, add_bos=False, special=False)
                if not tt:
                    raise BadRequest(f"track: {txt!r} tokenized to 0 tokens")
                ids.append(int(tt[0]))
            n_vocab = int(getattr(be.info, "n_vocab", 0) or 0)
            if n_vocab and any(i < 0 or i >= n_vocab for i in ids):
                raise BadRequest(f"track_ids out of range for a vocabulary of {n_vocab}")
            return ids

        if session_id is not None and str(session_id).strip():
            sess = self._get_session(str(session_id).strip())
            n_tokens = len(sess["token_ids"])
            idx = int(token_index) if int(token_index) >= 0 else n_tokens + int(token_index)
            if idx < 0 or idx >= n_tokens:
                raise BadRequest(f"token_index {token_index} out of range for sequence of length {n_tokens}")
            resid_layers = np.asarray(sess["resid"][idx], dtype=np.float32)
            with self._gpu_lock:
                be = self._get_or_load_backend_unlocked(model)
                W_out = be.get_unembed_matrix(cache_dir=self.cache_dir)
                out_norm = be.get_output_norm()
                tids = _track_ids(be)
                ll = logit_lens(
                    resid_layers,
                    W_out,
                    output_norm=out_norm,
                    rms_eps=be.info.rms_eps,
                    detokenize_fn=be.detokenize,
                    token_pieces_fn=be.token_pieces,
                    top_k=int(top_k),
                    seed=int(seed),
                    track_ids=tids or None,
                )
                model_dict = be.info.to_dict()
            k_by_l = [float(x) for x in sess["k_norms"][idx]] if sess.get("k_norms") is not None else []
            v_by_l = [float(x) for x in sess["v_norms"][idx]] if sess.get("v_norms") is not None else []
            piece = str(sess["token_texts"][idx])
            return json_safe(
                {
                    "kind": "lens",
                    "what": "lens",
                    "session_id": sess["session_id"],
                    "token_index": idx,
                    "token_id": int(sess["token_ids"][idx]),
                    "token_text": piece,
                    "token": piece,
                    "is_generated": bool(sess["is_generated"][idx]),
                    "n_tokens": n_tokens,
                    "k_norm_mean": float(np.mean(k_by_l)) if k_by_l else 0.0,
                    "v_norm_mean": float(np.mean(v_by_l)) if v_by_l else 0.0,
                    "k_norm_by_layer": k_by_l,
                    "v_norm_by_layer": v_by_l,
                    "layers": ll["layers"],
                    "track": ll.get("track", []),
                    "model": model_dict,
                }
            )

        if prompt is None or not str(prompt):
            raise BadRequest("either session_id or prompt is required")
        with self._gpu_lock:
            be = self._get_or_load_backend_unlocked(model)
            toks = be.tokenize(str(prompt))
            n_tokens = len(toks)
            if n_tokens == 0:
                raise BadRequest("prompt tokenized to 0 tokens")
            idx = int(token_index) if int(token_index) >= 0 else n_tokens + int(token_index)
            if idx < 0 or idx >= n_tokens:
                raise BadRequest(f"token_index {token_index} out of range for sequence of length {n_tokens}")
            res = be.forward(toks, points=("resid", "k", "v"), at="all", return_logits=True)
            if res.resid is None:
                raise RuntimeError("backend.forward did not return residual activations")
            W_out = be.get_unembed_matrix(cache_dir=self.cache_dir)
            out_norm = be.get_output_norm()
            tids = _track_ids(be)
            ll = logit_lens(
                np.asarray(res.resid[idx], dtype=np.float32),
                W_out,
                output_norm=out_norm,
                rms_eps=be.info.rms_eps,
                detokenize_fn=be.detokenize,
                token_pieces_fn=be.token_pieces,
                top_k=int(top_k),
                seed=int(seed),
                track_ids=tids or None,
            )
            model_dict = be.info.to_dict()

        k_by_l: list[float] = []
        v_by_l: list[float] = []
        if res.k is not None:
            k_tok = np.asarray(res.k[idx], dtype=np.float64)
            k_by_l = [float(np.linalg.norm(k_tok[l])) for l in range(k_tok.shape[0])]
        if res.v is not None:
            v_tok = np.asarray(res.v[idx], dtype=np.float64)
            v_by_l = [float(np.linalg.norm(v_tok[l])) for l in range(v_tok.shape[0])]

        final_match: bool | None = None
        if idx == n_tokens - 1 and res.logits is not None:
            final_match = bool(int(ll["layers"][-1]["top"][0]["token_id"]) == int(np.argmax(res.logits)))
        piece = str(res.token_texts[idx])
        return json_safe(
            {
                "kind": "lens",
                "what": "lens",
                "prompt": str(prompt),
                "token_index": idx,
                "token_id": int(res.token_ids[idx]),
                "token_text": piece,
                "token": piece,
                "is_generated": False,
                "n_tokens": n_tokens,
                "k_norm_mean": float(np.mean(k_by_l)) if k_by_l else 0.0,
                "v_norm_mean": float(np.mean(v_by_l)) if v_by_l else 0.0,
                "k_norm_by_layer": k_by_l,
                "v_norm_by_layer": v_by_l,
                "layers": ll["layers"],
                "track": ll.get("track", []),
                "final_top1_matches_logits": final_match,
                "model": model_dict,
            }
        )

    def inspect_probe(
        self,
        *,
        session_id: str,
        run: str | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Score every token of an inspector session with a probe fitted on a saved run of the loaded model.

        Without ``run``, the newest run whose model file (SHA-256) is the loaded one and that has a probe report is
        used, at that report's label, point and best layer. The reader is DiffMeans; ``scores`` are scaled so that
        +1 and -1 are the means of the two classes on the run's records (above 0 reads as the positive class).
        """
        if self.demo:
            raise BadRequest("probe shading is disabled in demo mode")
        from ..measure.readers.dom import DiffMeans
        from ..measure.stats import resolve_binary_labels

        sess = self._get_session(str(session_id))
        resid = np.asarray(sess["resid"], dtype=np.float32)
        if resid.ndim != 3:
            raise BadRequest("this session holds no per-layer residuals")
        sha = str((self.model_state() or {}).get("sha256") or "")

        def _probe_reports(rid: str) -> list[str]:
            return [n for n in self.reports(rid) if n.startswith("probe_")]

        if run:
            rid = validate_name(run, "run id")
        else:
            cands: list[tuple[str, str]] = []
            for rsum in self.runs():
                rid_c = str(rsum["run"])
                try:
                    raw = json.loads((self.run_dir(rid_c) / "run.json").read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    continue
                m = raw.get("model")
                if sha and isinstance(m, dict) and str(m.get("sha256") or "") == sha and _probe_reports(rid_c):
                    cands.append((str(raw.get("created_at") or ""), rid_c))
            if not cands:
                raise NotFound("no run of the loaded model has a probe report: run capture and probe on this model first")
            rid = max(cands)[1]
        names = _probe_reports(rid)
        want = f"probe_{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(label))[:40]}" if label else None
        name = want if want in names else (names[0] if names and not label else None)
        if name is None:
            raise NotFound(f"run '{rid}' has no probe report" + (f" for label '{label}'" if label else ""))
        rep = self.report(rid, name)
        lbl = str(rep.get("label") or label or "")
        point = str(rep.get("point") or "")
        layer = int((rep.get("headline") or {}).get("best_layer") or 0)

        r = self.load_run(rid)
        sub, raw_y = r.labeled_subset(lbl)
        keep, y_bin, pos, neg = resolve_binary_labels(raw_y.tolist(), None, None)
        sub = sub if len(keep) == len(sub) else sub.take(keep)
        arr = sub.tensor(point or None)
        if arr.ndim < 3 or arr.shape[1] != resid.shape[1] or arr.shape[-1] != resid.shape[2]:
            raise BadRequest(f"run '{rid}' tensor {tuple(arr.shape)} does not match the session's residuals {tuple(resid.shape)}")
        X = np.asarray(arr[:, layer].reshape(len(sub), -1), dtype=np.float64)
        reader = DiffMeans().fit(X[y_bin == 1], X[y_bin == 0])
        tr = np.asarray(reader.score(X), dtype=np.float64)
        m1, m0 = float(tr[y_bin == 1].mean()), float(tr[y_bin == 0].mean())
        half = (m1 - m0) / 2 or 1.0
        raw = np.asarray(reader.score(np.asarray(resid[:, layer], dtype=np.float64)), dtype=np.float64)
        return json_safe(
            {
                "what": "inspect_probe",
                "session_id": str(session_id),
                "run": rid,
                "label": lbl,
                "positive": pos,
                "negative": neg,
                "point": point,
                "layer": layer,
                "reader": "DiffMeans",
                "probe_auroc": (rep.get("headline") or {}).get("auroc"),
                "n_records": int(len(sub)),
                "scores": [float(x) for x in (raw - (m1 + m0) / 2) / half],
            }
        )

    def run_kv(
        self,
        *,
        prompt: str | None = None,
        session_id: str | None = None,
        model: str | Path | None = None,
    ) -> dict[str, Any]:
        if self.demo:
            raise BadRequest("kv inspection is disabled in demo mode")
        eff_prompt = str(prompt or "")
        if not eff_prompt and session_id:
            sess = self._get_session(str(session_id))
            eff_prompt = str(sess.get("full_prompt") or sess.get("prompt") or "")
        if not eff_prompt:
            raise BadRequest("prompt is required")
        _check_prompt_len(eff_prompt)
        with self._gpu_lock:
            be = self._get_or_load_backend_unlocked(model)
            doc = kv_summary(be, eff_prompt)
        doc["what"] = "kv"
        return json_safe(doc)

    def stream_inspect(
        self,
        *,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 64,
        temperature: float = 0.0,
        seed: int = 0,
        chat: bool = False,
        thinking: bool = False,
        emit: Callable[[str, dict[str, Any]], bool | None],
    ) -> dict[str, Any]:
        """Run prompt prefill + token streaming generation and cache ``(T, L, D)`` residuals in RAM.

        ``chat`` puts the system and user text into the model's chat template, thinking off (runtime/chat.py), and
        gives every prompt token its role (``template``, ``system`` or ``user``); without it the prompt is the system
        text, a blank line and the user text, as raw text (the few-shot examples need that). ``thinking`` leaves the
        template's thinking on (Qwen3 then writes a <think> block before its answer); it has no effect without ``chat``.
        """
        if self.demo:
            raise BadRequest("inspector streaming is disabled in demo mode")
        if self._closed.is_set():
            raise BadRequest("workspace is closed")
        req_max = int(max_tokens)
        if req_max < 0:
            raise BadRequest("max_tokens must be >= 0")
        eff_max_tokens = min(req_max, MAX_INSPECT_TOKENS)
        p_txt = str(prompt or "")
        sys_txt = str(system_prompt or "")
        if not p_txt and not sys_txt:
            raise BadRequest("prompt is required")
        raw_prompt = f"{sys_txt}\n\n{p_txt}" if sys_txt.strip() else p_txt
        _check_prompt_len(raw_prompt)
        sid = uuid.uuid4().hex[:12]

        def _safe_emit(evt: str, payload: dict[str, Any]) -> None:
            if emit(evt, payload) is False:
                raise _ClientDisconnected()

        with self._gpu_lock:
            be = self._get_or_load_backend_unlocked(None)
            template_source: str | None = None
            if chat:
                prompt_ids, prompt_roles, full_prompt, template_source = tokenize_chat(be, sys_txt.strip(), p_txt, thinking=bool(thinking))
            else:
                full_prompt = raw_prompt
                prompt_ids = be.tokenize(full_prompt, add_bos=True)
                prompt_roles = []
            if not prompt_ids:
                raise BadRequest("prompt tokenized to 0 tokens")
            prompt_pieces = be.token_pieces(prompt_ids)

            try:
                _safe_emit(
                    "prompt",
                    {
                        "type": "prompt",
                        "session_id": sid,
                        "n_prompt_tokens": len(prompt_ids),
                        "prompt": p_txt,
                        "system_prompt": sys_txt,
                        "chat": bool(chat),
                        "thinking": bool(chat and thinking),
                        "template": template_source,
                    },
                )
                for idx, (tid, piece) in enumerate(zip(prompt_ids, prompt_pieces)):
                    _safe_emit(
                        "token",
                        {
                            "type": "token",
                            "session_id": sid,
                            "index": idx,
                            "token_id": int(tid),
                            "token": piece,
                            "is_generated": False,
                            **({"role": prompt_roles[idx]} if prompt_roles else {}),
                        },
                    )

                gen_ids: list[int] = []
                gen_pieces: list[str] = []
                if eff_max_tokens > 0:
                    def _on_tok(tid: int, piece: str) -> None:
                        idx = len(prompt_ids) + len(gen_ids)
                        gen_ids.append(int(tid))
                        gen_pieces.append(piece)
                        _safe_emit(
                            "token",
                            {
                                "type": "token",
                                "session_id": sid,
                                "index": idx,
                                "token_id": int(tid),
                                "token": piece,
                                "is_generated": True,
                            },
                        )

                    be.generate(
                        prompt_ids,
                        max_tokens=eff_max_tokens,
                        temperature=float(temperature),
                        seed=int(seed),
                        capture_resid=False,
                        on_token=_on_tok,
                    )
            except _ClientDisconnected:
                return {"type": "aborted", "session_id": sid, "disconnected": True}

            all_ids = [int(t) for t in prompt_ids] + gen_ids
            all_pieces = list(prompt_pieces) + gen_pieces
            is_gen = [False] * len(prompt_ids) + [True] * len(gen_ids)

            res = be.forward(all_ids, points=("resid", "k", "v"), at="all", return_logits=False)
            if res.resid is None:
                raise RuntimeError("backend.forward did not return residuals for inspect session")

            k_norms: np.ndarray | None = None
            v_norms: np.ndarray | None = None
            if res.k is not None:
                k_arr = np.asarray(res.k, dtype=np.float32)
                k_norms = np.linalg.norm(k_arr.reshape(k_arr.shape[0], k_arr.shape[1], -1), axis=-1).astype(np.float32)
            if res.v is not None:
                v_arr = np.asarray(res.v, dtype=np.float32)
                v_norms = np.linalg.norm(v_arr.reshape(v_arr.shape[0], v_arr.shape[1], -1), axis=-1).astype(np.float32)

            session_obj = {
                "session_id": sid,
                "prompt": p_txt,
                "system_prompt": sys_txt,
                "full_prompt": full_prompt,
                "chat": bool(chat),
                "response": "".join(gen_pieces),
                "token_ids": all_ids,
                "token_texts": all_pieces,
                "is_generated": is_gen,
                "resid": np.asarray(res.resid, dtype=np.float16),
                "k_norms": k_norms,
                "v_norms": v_norms,
            }
            self._put_session(session_obj)

        done_payload = {
            "type": "done",
            "session_id": sid,
            "n_tokens": len(all_ids),
            "n_prompt_tokens": len(prompt_ids),
            "n_generated_tokens": len(gen_ids),
            "response": "".join(gen_pieces),
        }
        emit("done", done_payload)
        return done_payload

    # ---- background jobs + FIFO GPU queue + SSE subscriptions ----

    def _job_snapshot(self, job: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in job.items() if k != "trace"}

    def _prune_jobs_unlocked(self) -> None:
        completed = [jid for jid, j in self.jobs.items() if j["status"] in ("done", "failed")]
        excess = len(completed) - self.max_jobs
        if excess > 0:
            for jid in completed[:excess]:
                self.jobs.pop(jid, None)
                self._job_subs.pop(jid, None)

    def _broadcast_job(self, job_id: str, event_type: str, snap: dict[str, Any]) -> None:
        msg = {"type": event_type, "job": snap}
        with self._jobs_lock:
            subs = list(self._job_subs.get(job_id) or [])
        for q in subs:
            q.put(msg)
            if event_type in ("done", "failed"):
                q.put(None)

    def start_job(
        self,
        kind: str,
        fn: Callable[[Callable[[dict[str, Any]], None]], Any],
        *,
        run: str | None = None,
        args: Mapping[str, Any] | None = None,
        report: str | None = None,
        gpu: bool = False,
        dedup: bool = False,
    ) -> dict[str, Any]:
        """Start ``fn(progress)`` in the background; GPU jobs wait in the FIFO queue with status ``queued``.

        ``progress`` raises :class:`JobCancelled` once the workspace is closing, so a job that reports
        progress (capture reports one per prompt) stops at its next step instead of holding ``close()``.
        """
        if self._closed.is_set():
            raise BadRequest("workspace is closed")
        if dedup:
            # The same check on the same run (and the same report name) returns the job already
            # waiting or running, so two clicks never write one report twice in parallel.
            with self._jobs_lock:
                for other in self.jobs.values():
                    if (
                        other["kind"] == kind
                        and other["run"] == run
                        and other["report"] == report
                        and other["status"] in ("queued", "running")
                    ):
                        return self._job_snapshot(other)
        jid = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {
            "id": jid,
            "kind": kind,
            "check": kind,
            "run": run,
            "report": report,
            "args": dict(args or {}),
            "status": "queued" if gpu else "running",
            "progress": None,
            "started": time.time(),
            "started_at": utc_now_iso(),
            "seconds": None,
            "error": None,
            "result": None,
        }
        with self._jobs_lock:
            self.jobs[jid] = job
            self._job_subs[jid] = []

        def _progress(info: dict[str, Any]) -> None:
            if self._closed.is_set():
                raise JobCancelled("workspace closed")
            with self._jobs_lock:
                job["progress"] = json_safe(info)
                snap = self._job_snapshot(job)
            self._broadcast_job(jid, "progress", snap)

        def _cancel(reason: str) -> None:
            with self._jobs_lock:
                if job["status"] not in ("done", "failed"):
                    job["status"] = "failed"
                    job["error"] = reason
                    job["seconds"] = 0.0
                    snap = self._job_snapshot(job)
                    self._prune_jobs_unlocked()
                else:
                    snap = None
            if snap is not None:
                self._broadcast_job(jid, "failed", snap)

        def _work() -> None:
            if self._closed.is_set():
                _cancel("workspace closed")
                return
            t0 = time.perf_counter()
            with self._jobs_lock:
                job["status"] = "running"
                job["started"] = time.time()
                job["started_at"] = utc_now_iso()
                snap0 = self._job_snapshot(job)
            self._broadcast_job(jid, "status", snap0)
            try:
                res = fn(_progress)
                with self._jobs_lock:
                    job["status"] = "done"
                    safe_res = json_safe(res)
                    job["result"] = safe_res
                    if isinstance(safe_res, Mapping) and "runs" in safe_res:
                        job["runs"] = safe_res["runs"]
                    job["seconds"] = round(time.perf_counter() - t0, 3)
                    snap = self._job_snapshot(job)
                    self._prune_jobs_unlocked()
                self._broadcast_job(jid, "done", snap)
            except Exception as exc:  # noqa: BLE001
                with self._jobs_lock:
                    job["status"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["trace"] = traceback.format_exc(limit=5)
                    job["seconds"] = round(time.perf_counter() - t0, 3)
                    snap = self._job_snapshot(job)
                    self._prune_jobs_unlocked()
                self._broadcast_job(jid, "failed", snap)

        if gpu:
            self._gpu_queue.put((_work, _cancel))
        else:
            threading.Thread(target=_work, daemon=True).start()
        return self.job(jid)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._jobs_lock:
            return [self._job_snapshot(j) for j in self.jobs.values()]

    def job(self, job_id: str) -> dict[str, Any]:
        with self._jobs_lock:
            j = self.jobs.get(job_id)
            if j is None:
                raise NotFound(f"no job '{job_id}'")
            return self._job_snapshot(j)

    def subscribe_job(self, job_id: str) -> Iterator[dict[str, Any]]:
        """Validate ``job_id`` immediately, register a subscriber, and return an SSE event iterator."""
        q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        with self._jobs_lock:
            j = self.jobs.get(job_id)
            if j is None:
                raise NotFound(f"no job '{job_id}'")
            snap = self._job_snapshot(j)
            terminal = snap["status"] in ("done", "failed")
            if not terminal:
                self._job_subs.setdefault(job_id, []).append(q)

        def _iter() -> Iterator[dict[str, Any]]:
            yield {"type": snap["status"] if terminal else "status", "job": snap}
            if terminal:
                return

            try:
                while not self._closed.is_set():
                    try:
                        item = q.get(timeout=15.0)
                    except queue.Empty:
                        if self._closed.is_set():
                            break
                        yield {"type": "ping", "job": self.job(job_id)}
                        continue
                    if item is None:
                        break
                    yield item
                    if item.get("type") in ("done", "failed"):
                        break
            finally:
                with self._jobs_lock:
                    subs = self._job_subs.get(job_id)
                    if subs and q in subs:
                        subs.remove(q)

        return _iter()
