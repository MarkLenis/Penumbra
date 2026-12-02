"""Stdlib HTTP + SSE + static SPA server for Umbra v2 (``umbra.serve.http``)."""

from __future__ import annotations

import html
import json
import mimetypes
import re
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from ..service import CHECKS as LEGACY_CHECKS
from ..service import report_name as legacy_report_name
from .workspace import BadRequest, Conflict, NotFound, WorkspaceV2, json_safe, validate_name

LOCAL_HOST = re.compile(r"^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$", re.IGNORECASE)
LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$", re.IGNORECASE)
MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
MAX_BODY = 1024 * 1024
DEFAULT_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class UnsupportedMediaType(ValueError):
    """Raised when a JSON endpoint receives a non-JSON Content-Type."""


def _fallback_index_html(ws: WorkspaceV2) -> str:
    mode = html.escape("demo" if ws.demo else "live")
    runs_dir = html.escape(str(ws.root))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Umbra Local Server ({mode})</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 780px; margin: 40px auto; padding: 0 20px; line-height: 1.55; color: #18181b; }}
    code, pre {{ background: #f4f4f5; padding: 2px 6px; border-radius: 4px; font-size: 0.92em; }}
    pre {{ padding: 12px 14px; overflow-x: auto; }}
    .tag {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: #e4e4e7; font-size: 0.85em; }}
    ul {{ padding-left: 20px; }}
  </style>
</head>
<body>
  <h1>Umbra Local Server <span class="tag">{mode}</span></h1>
  <p>Workspace: <code>{runs_dir}</code></p>
  <p>The bundled web UI in <code>umbra/src/umbra/static/</code> is not built yet. Build <code>umbra/web/</code> or point the frontend dev server here:</p>
  <pre>cd umbra/web &amp;&amp; npm install &amp;&amp; npm run build</pre>
  <h2>Available HTTP &amp; SSE Endpoints</h2>
  <ul>
    <li><code>GET /api/health</code> — server status, mode, workspace run count, model state</li>
    <li><code>GET /api/runs</code> — list runs in the workspace (Format v2 &amp; legacy v1)</li>
    <li><code>GET /api/runs/&lt;id&gt;</code> — run summary, labels, points, reports</li>
    <li><code>GET /api/runs/&lt;id&gt;/reports</code> / <code>GET /api/reports</code> — list saved reports</li>
    <li><code>GET /reports/&lt;id&gt;/&lt;name&gt;.html</code> — self-contained HTML report</li>
    <li><code>POST /api/model/load</code>, <code>POST /api/model/unload</code>, <code>POST /api/model/doctor</code></li>
    <li><code>POST /api/runs/import</code>, <code>POST /api/runs/capture</code>, <code>POST /api/import</code></li>
    <li><code>POST /api/runs/&lt;id&gt;/probe|score|erase|sensitivity|direction</code> (and v1 <code>audit|scan|mask|decode|relay|canary|seal|verify</code>)</li>
    <li><code>POST /api/compare</code>, <code>POST /api/contrast</code>, <code>POST /api/steer</code></li>
    <li><code>POST /api/inspect/stream</code> (SSE), <code>GET/POST /api/inspect/lens</code>, <code>POST /api/inspect/kv</code></li>
    <li><code>GET /api/jobs</code>, <code>GET /api/jobs/&lt;id&gt;</code>, <code>GET /api/jobs/&lt;id&gt;/stream</code> (SSE)</li>
  </ul>
</body>
</html>
"""

_EXTRA_MIME: dict[str, str] = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".wasm": "application/wasm",
}


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXTRA_MIME:
        return _EXTRA_MIME[ext]
    ctype, _ = mimetypes.guess_type(str(path))
    if not ctype:
        return "application/octet-stream"
    if ctype.startswith("text/") and "charset=" not in ctype:
        return f"{ctype}; charset=utf-8"
    return ctype


def _is_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes")
    return False


def make_handler(ws: WorkspaceV2, *, static_dir: str | Path | None = None):
    """Build a ``BaseHTTPRequestHandler`` subclass bound to ``ws`` and optional SPA ``static_dir``."""
    static_root = Path(static_dir).resolve() if static_dir is not None else DEFAULT_STATIC_DIR.resolve()

    class Handler(BaseHTTPRequestHandler):
        server_version = "umbra"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
            super().log_message(fmt, *args)

        def _cors(self) -> None:
            origin = self.headers.get("Origin", "")
            if LOCAL_ORIGIN.match(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_bytes(
            self,
            status: int,
            data: bytes,
            ctype: str,
            *,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache_control)
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, body: Any) -> None:
            payload = json.dumps(json_safe(body), ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send_bytes(status, payload, "application/json; charset=utf-8")

        def _send_html(self, status: int, text: str) -> None:
            self._send_bytes(status, text.encode("utf-8"), "text/html; charset=utf-8")

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            try:
                n = int(raw_len or 0)
            except ValueError as exc:
                raise BadRequest("invalid Content-Length") from exc
            if n < 0 or n > MAX_BODY:
                raise BadRequest("body too large")
            raw = self.rfile.read(n) if n else b"{}"
            try:
                obj = json.loads(raw or b"{}")
            except ValueError as exc:
                raise BadRequest("body is not JSON") from exc
            if not isinstance(obj, dict):
                raise BadRequest("body must be a JSON object")
            return obj

        def _begin_sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self._cors()
            self.end_headers()
            self.close_connection = True

        def _write_sse(self, event: str, data: Any) -> bool:
            frame = (
                f"event: {event}\n"
                f"data: {json.dumps(json_safe(data), ensure_ascii=False, allow_nan=False)}\n\n"
            ).encode("utf-8")
            try:
                self.wfile.write(frame)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def _check_security(self, method: str) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip()
            if not host_hdr or not LOCAL_HOST.match(host_hdr):
                self._send_json(403, {"error": f"forbidden host: {host_hdr!r}"})
                return False
            if method in MUTATING_METHODS and "Origin" in self.headers:
                origin = (self.headers.get("Origin") or "").strip()
                if not origin or not LOCAL_ORIGIN.match(origin):
                    self._send_json(403, {"error": f"forbidden origin: {origin!r}"})
                    return False
            if method in ("POST", "PUT", "PATCH"):
                ctype_raw = (self.headers.get("Content-Type") or "").strip()
                ctype_base = ctype_raw.split(";", 1)[0].strip().lower()
                if ctype_base != "application/json":
                    self._send_json(415, {"error": "Content-Type must be application/json"})
                    return False
            return True

        def _serve_static(self, raw_path: str) -> None:
            decoded = unquote(raw_path)
            if "\x00" in decoded or "\\" in decoded:
                raise BadRequest("bad static path")
            rel = decoded.lstrip("/")
            segs = [s for s in rel.split("/") if s]
            if any(s in (".", "..") for s in segs):
                raise BadRequest("path traversal denied")

            index_file = static_root / "index.html"
            if not static_root.is_dir() or not index_file.is_file():
                if not rel or rel == "index.html":
                    self._send_html(200, _fallback_index_html(ws))
                    return
                self._send_json(404, {"error": f"no route GET {raw_path}"})
                return

            if not rel:
                target = index_file
            else:
                target = (static_root / Path(*segs)).resolve()
                if not target.is_relative_to(static_root):
                    raise BadRequest("path traversal denied")

            if target.is_dir():
                target = target / "index.html"

            if not target.is_file():
                # SPA history fallback only for extensionless routes when index.html exists
                last_seg = rel.rsplit("/", 1)[-1]
                if "." not in last_seg:
                    target = index_file
                else:
                    self._send_json(404, {"error": f"not found: {raw_path}"})
                    return

            data = target.read_bytes()
            cc = "no-store" if target.name == "index.html" else "public, max-age=3600"
            self._send_bytes(200, data, _guess_mime(target), cache_control=cc)

        def _run_or_job(
            self,
            kind: str,
            args: dict[str, Any],
            query: dict[str, list[str]],
            fn: Callable[[Callable[[dict[str, Any]], None]], Any],
            *,
            run: str | None = None,
            report: str | None = None,
            gpu: bool = False,
        ) -> None:
            want_sync = _is_truthy(args.get("sync")) or _is_truthy((query.get("sync") or [""])[0])
            if want_sync:
                res = fn(lambda _p: None)
                self._send_json(200, res)
                return
            job = ws.start_job(kind, fn, run=run, args=args, report=report, gpu=gpu)
            self._send_json(202, job)

        def _handle_get(self, path: str, parts: list[str], query: dict[str, list[str]]) -> None:
            if parts == ["api", "health"]:
                return self._send_json(200, ws.health())
            if parts == ["api", "model"]:
                return self._send_json(200, {"model": ws.model_state()})
            if parts == ["api", "runs"]:
                return self._send_json(200, {"runs": ws.runs()})
            if len(parts) == 3 and parts[:2] == ["api", "runs"]:
                return self._send_json(200, ws.run_summary(parts[2]))
            if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "reports":
                return self._send_json(200, {"reports": ws.reports(parts[2])})
            if len(parts) == 5 and parts[:2] == ["api", "runs"] and parts[3] == "reports":
                return self._send_json(200, ws.report(parts[2], parts[4]))
            if len(parts) == 3 and parts[0] == "reports" and parts[2].endswith(".html"):
                return self._send_html(200, ws.report_html(parts[1], parts[2][:-5]))
            if parts == ["api", "reports"]:
                return self._send_json(200, {"reports": ws.list_all_reports()})
            if parts == ["api", "inspect", "lens"]:
                sid = (query.get("session_id") or [None])[0]
                prompt = (query.get("prompt") or [None])[0]
                raw_idx = (query.get("token_index") or ["-1"])[0]
                raw_topk = (query.get("top_k") or ["5"])[0]
                try:
                    tidx = int(raw_idx)
                    topk = int(raw_topk)
                except ValueError as exc:
                    raise BadRequest("token_index and top_k must be integers") from exc
                return self._send_json(200, ws.run_lens(session_id=sid, prompt=prompt, token_index=tidx, top_k=topk))
            if parts == ["api", "jobs"]:
                return self._send_json(200, {"jobs": ws.list_jobs()})
            if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                return self._send_json(200, ws.job(parts[2]))
            if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "stream":
                sub = ws.subscribe_job(parts[2])
                self._begin_sse()
                try:
                    for evt in sub:
                        if not self._write_sse(str(evt.get("type") or "status"), evt):
                            break
                except Exception as exc:  # noqa: BLE001
                    self._write_sse("error", {"type": "error", "error": f"{type(exc).__name__}: {exc}"})
                return

            if parts and parts[0] == "api":
                return self._send_json(404, {"error": f"no route GET {path}"})
            return self._serve_static(path)

        def _handle_post(self, path: str, parts: list[str], query: dict[str, list[str]]) -> None:
            args = self._read_json_body()

            if parts in (["api", "model", "load"], ["api", "model"]):
                mpath = args.get("path") if args.get("path") is not None else args.get("model")
                spec = ws.load_model(
                    mpath or "",
                    n_gpu_layers=int(args.get("n_gpu_layers", -1)),
                    n_ctx=int(args.get("n_ctx", 4096)),
                    flash_attn=bool(args.get("flash_attn", False)),
                    n_threads=int(args["n_threads"]) if args.get("n_threads") is not None else None,
                )
                return self._send_json(200, {"model": spec})

            if parts == ["api", "model", "unload"]:
                ws.unload_model()
                return self._send_json(200, {"model": None, "unloaded": True})

            if parts in (["api", "model", "doctor"], ["api", "doctor"]):
                if ws.demo:
                    raise BadRequest("doctor is disabled in demo mode")
                model_arg = args.get("model") or args.get("path")
                ws.ensure_model_available(model_arg)
                return self._run_or_job(
                    "doctor",
                    args,
                    query,
                    lambda _p: ws.run_doctor(
                        model=model_arg,
                        seed=int(args.get("seed", 0)),
                        n_ctx=int(args.get("n_ctx", 2048)),
                        n_gpu_layers=int(args.get("n_gpu_layers", -1)),
                        flash_attn=bool(args.get("flash_attn", False)),
                    ),
                    gpu=True,
                )

            if parts in (["api", "runs", "import"], ["api", "import"]):
                if ws.demo:
                    raise BadRequest("import is disabled in demo mode")
                overwrite = _is_truthy(args.get("overwrite"))
                if parts == ["api", "import"] and ("log" in args or "latents" in args) and "tensors_path" not in args:
                    log_arg = str(args.get("log") or "")
                    lat_arg = str(args.get("latents") or "")
                    batch_arg = args.get("batch")
                    if not log_arg.strip() or not Path(log_arg).is_file():
                        raise BadRequest(f"no event log at {log_arg}")
                    if not lat_arg.strip() or not Path(lat_arg).is_dir():
                        raise BadRequest(f"no folder of latents at {lat_arg}")
                    ws.check_legacy_import_targets(log_arg, batch=batch_arg, overwrite=overwrite)
                    return self._run_or_job(
                        "import",
                        args,
                        query,
                        lambda _p: ws.run_legacy_import(
                            log=log_arg,
                            latents=lat_arg,
                            batch=batch_arg,
                            overwrite=overwrite,
                        ),
                        run="*",
                    )

                out_name = validate_name(args.get("out_name"), "run id")
                ws.check_import_target(out_name, overwrite=overwrite)
                tpath = str(args.get("tensors_path") or "")
                if not tpath.strip() or not Path(tpath).is_file():
                    raise BadRequest(f"tensors file not found: {tpath!r}")
                lpath = str(args.get("labels_path") or "")
                if lpath.strip() and not Path(lpath).is_file():
                    raise BadRequest(f"labels file not found: {lpath!r}")
                return self._run_or_job(
                    "import",
                    args,
                    query,
                    lambda _p: ws.run_import(
                        tensors_path=tpath,
                        out_name=out_name,
                        labels_path=lpath or None,
                        label_col=args.get("label_col"),
                        group_col=args.get("group_col"),
                        text_col=args.get("text_col"),
                        id_col=args.get("id_col"),
                        pair_col=args.get("pair_col"),
                        context_col=args.get("context_col"),
                        array_key=args.get("array_key"),
                        point_name=args.get("point_name"),
                        dtype=args.get("dtype"),
                        overwrite=overwrite,
                    ),
                    run=out_name,
                )

            if parts in (["api", "runs", "capture"], ["api", "capture"]):
                if ws.demo:
                    raise BadRequest("capture is disabled in demo mode")
                out_name = validate_name(args.get("out_name"), "run id")
                prompts = args.get("prompts")
                prompts_path = args.get("prompts_path")
                if prompts is None and (not prompts_path or not Path(str(prompts_path)).is_file()):
                    raise BadRequest(f"prompts file not found: {prompts_path!r}")
                model_arg = args.get("model")
                ws.ensure_model_available(model_arg)
                return self._run_or_job(
                    "capture",
                    args,
                    query,
                    lambda prog: ws.run_capture(
                        out_name=out_name,
                        prompts_path=prompts_path,
                        prompts=prompts,
                        model=model_arg,
                        points=args.get("points") or ("resid",),
                        at=str(args.get("at") or "last"),
                        text_col=str(args.get("text_col") or "text"),
                        label_col=args.get("label_col"),
                        group_col=args.get("group_col"),
                        id_col=args.get("id_col"),
                        pair_col=args.get("pair_col"),
                        context_col=args.get("context_col"),
                        capture_method=str(args.get("capture_method") or "cb_eval"),
                        dtype=str(args.get("dtype") or "float16"),
                        save_tokens=bool(args.get("save_tokens", True)),
                        resume=bool(args.get("resume", True)),
                        n_ctx=int(args.get("n_ctx", 4096)),
                        n_gpu_layers=int(args.get("n_gpu_layers", -1)),
                        flash_attn=bool(args.get("flash_attn", False)),
                        on_progress=lambda done, total: prog({"done": done, "total": total}),
                    ),
                    run=out_name,
                    gpu=True,
                )

            if len(parts) == 4 and parts[:2] == ["api", "runs"]:
                run_id, action = parts[2], parts[3]
                if ws.demo:
                    raise BadRequest(f"{action} is disabled in demo mode")
                ws.run_dir(run_id)
                if action == "probe":
                    label = str(args.get("label") or "").strip()
                    if not label:
                        raise BadRequest("label is required")
                    return self._run_or_job(
                        "probe",
                        args,
                        query,
                        lambda _p: ws.run_probe(
                            run_id,
                            label,
                            point=args.get("point"),
                            preset=str(args.get("preset") or "standard"),
                            erase_method=str(args.get("erase_method") or "leace"),
                            folds=int(args["folds"]) if args.get("folds") is not None else None,
                            boot=int(args["boot"]) if args.get("boot") is not None else None,
                            perms=int(args["perms"]) if args.get("perms") is not None else None,
                            seed=int(args.get("seed", 0)),
                        ),
                        run=run_id,
                    )
                if action == "score":
                    label = str(args.get("label") or "").strip()
                    if not label:
                        raise BadRequest("label is required")
                    return self._run_or_job(
                        "score",
                        args,
                        query,
                        lambda _p: ws.run_score(
                            run_id,
                            label,
                            point=args.get("point"),
                            reader=str(args.get("reader") or "diff_means"),
                            folds=int(args.get("folds", 8)),
                            boot=int(args.get("boot", 500)),
                            seed=int(args.get("seed", 0)),
                            threshold=float(args.get("threshold", 0.0)),
                        ),
                        run=run_id,
                    )
                if action == "erase":
                    label = str(args.get("label") or "").strip()
                    if not label:
                        raise BadRequest("label is required")
                    return self._run_or_job(
                        "erase",
                        args,
                        query,
                        lambda _p: ws.run_erase(
                            run_id,
                            label,
                            method=str(args.get("method") or "leace"),
                            k=int(args.get("k", 1)),
                            point=args.get("point"),
                            reps=int(args.get("reps", 6)),
                            folds=int(args.get("folds", 8)),
                            boot=int(args.get("boot", 500)),
                            seed=int(args.get("seed", 0)),
                        ),
                        run=run_id,
                    )
                if action == "sensitivity":
                    return self._run_or_job(
                        "sensitivity",
                        args,
                        query,
                        lambda _p: ws.run_sensitivity(
                            run_id,
                            point=args.get("point"),
                            seed_text=str(args.get("seed_text") or args.get("text") or "umbra-sensitivity"),
                            folds=int(args.get("folds", 8)),
                            boot=int(args.get("boot", 500)),
                            seed=int(args.get("seed", 0)),
                        ),
                        run=run_id,
                    )
                if action == "direction":
                    label = str(args.get("label") or "").strip()
                    if not label:
                        raise BadRequest("label is required")
                    return self._run_or_job(
                        "direction",
                        args,
                        query,
                        lambda _p: ws.run_direction(
                            run_id,
                            label,
                            point=args.get("point"),
                            export_name=args.get("export_name"),
                            arch=args.get("arch"),
                            layers=args.get("layers"),
                            one_based=bool(args.get("one_based", True)),
                            folds=int(args.get("folds", 8)),
                            boot=int(args.get("boot", 500)),
                            seed=int(args.get("seed", 0)),
                        ),
                        run=run_id,
                    )
                if action in LEGACY_CHECKS:
                    return self._run_or_job(
                        action,
                        args,
                        query,
                        lambda _p: ws.run_legacy_check(action, run_id, args),
                        run=run_id,
                        report=legacy_report_name(action, args),
                    )
                raise BadRequest(f"unknown check: {action!r}")

            if parts == ["api", "compare"]:
                if ws.demo:
                    raise BadRequest("compare is disabled in demo mode")
                run_a = str(args.get("run_a") or "")
                run_b = str(args.get("run_b") or "")
                ws.run_dir(run_a)
                ws.run_dir(run_b)
                return self._run_or_job(
                    "compare",
                    args,
                    query,
                    lambda _p: ws.run_compare(
                        run_a,
                        run_b,
                        point=args.get("point"),
                        label=args.get("label"),
                        folds=int(args.get("folds", 8)),
                        boot=int(args.get("boot", 500)),
                        seed=int(args.get("seed", 0)),
                    ),
                    run=run_a,
                )

            if parts == ["api", "contrast"]:
                if ws.demo:
                    raise BadRequest("contrast is disabled in demo mode")
                text = str(args.get("text") or "")
                if not text:
                    raise BadRequest("text is required")
                model_arg = args.get("model")
                ws.ensure_model_available(model_arg)
                return self._run_or_job(
                    "contrast",
                    args,
                    query,
                    lambda _p: ws.run_contrast(
                        text=text,
                        context_a=str(args.get("context_a") or ""),
                        context_b=str(args.get("context_b") or ""),
                        suffix=str(args.get("suffix") or ""),
                        transplant=bool(args.get("transplant", False)),
                        points=tuple(args.get("points") or ("resid", "k", "v")),
                        noise_floor=float(args["noise_floor"]) if args.get("noise_floor") is not None else None,
                        seed=int(args.get("seed", 0)),
                        model=model_arg,
                        save_run=args.get("save_run"),
                    ),
                    gpu=True,
                )

            if parts == ["api", "steer"]:
                if ws.demo:
                    raise BadRequest("steer is disabled in demo mode")
                cvec_path = str(args.get("cvec_path") or "").strip()
                if not cvec_path:
                    raise BadRequest("cvec_path is required")
                prompts_val = args.get("prompts") if args.get("prompts") is not None else args.get("prompt")
                if not prompts_val:
                    raise BadRequest("prompt or prompts is required")
                model_arg = args.get("model")
                ws.ensure_model_available(model_arg)
                return self._run_or_job(
                    "steer",
                    args,
                    query,
                    lambda _p: ws.run_steer(
                        cvec_path=cvec_path,
                        prompts=prompts_val,
                        neutral_prompts=args.get("neutral_prompts"),
                        strengths=args.get("strengths") or (0.0, 1.0, 2.0, 4.0),
                        max_tokens=int(args.get("max_tokens", 32)),
                        temperature=float(args.get("temperature", 0.0)),
                        layer_start=int(args["layer_start"]) if args.get("layer_start") is not None else None,
                        layer_end=int(args["layer_end"]) if args.get("layer_end") is not None else None,
                        seed=int(args.get("seed", 0)),
                        model=model_arg,
                        save_run=args.get("save_run"),
                    ),
                    gpu=True,
                )

            if parts == ["api", "inspect", "stream"]:
                if ws.demo:
                    raise BadRequest("inspector streaming is disabled in demo mode")
                prompt = str(args.get("prompt") or "")
                system_prompt = str(args.get("system_prompt") or "")
                if not prompt and not system_prompt:
                    raise BadRequest("prompt is required")
                ws.ensure_model_available(None)
                sse_started = False

                def _emit(evt: str, payload: dict[str, Any]) -> bool:
                    nonlocal sse_started
                    if not sse_started:
                        self._begin_sse()
                        sse_started = True
                    return self._write_sse(evt, payload)

                try:
                    ws.stream_inspect(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        max_tokens=int(args.get("max_tokens", 64)),
                        temperature=float(args.get("temperature", 0.0)),
                        seed=int(args.get("seed", 0)),
                        emit=_emit,
                    )
                except Exception as exc:  # noqa: BLE001
                    if not sse_started:
                        raise
                    self._write_sse("error", {"type": "error", "error": f"{type(exc).__name__}: {exc}"})
                return

            if parts == ["api", "inspect", "lens"]:
                doc = ws.run_lens(
                    session_id=args.get("session_id"),
                    prompt=args.get("prompt"),
                    token_index=int(args.get("token_index", -1)),
                    top_k=int(args.get("top_k", 5)),
                    seed=int(args.get("seed", 0)),
                    model=args.get("model"),
                )
                return self._send_json(200, doc)

            if parts == ["api", "inspect", "kv"]:
                doc = ws.run_kv(
                    prompt=args.get("prompt"),
                    session_id=args.get("session_id"),
                    model=args.get("model"),
                )
                return self._send_json(200, doc)

            return self._send_json(404, {"error": f"no route POST {path}"})

        def _dispatch(self, method: str) -> None:
            parsed = urlparse(self.path)
            parts = [unquote(p) for p in parsed.path.split("/") if p]
            query = parse_qs(parsed.query)
            try:
                if not self._check_security(method):
                    return
                if method == "GET":
                    self._handle_get(parsed.path, parts, query)
                elif method == "POST":
                    self._handle_post(parsed.path, parts, query)
                else:
                    self._send_json(405, {"error": f"method {method} not allowed"})
            except NotFound as exc:
                self._send_json(404, {"error": str(exc)})
            except Conflict as exc:
                self._send_json(409, {"error": str(exc)})
            except UnsupportedMediaType as exc:
                self._send_json(415, {"error": str(exc)})
            except (BadRequest, ValueError, KeyError) as exc:
                self._send_json(400, {"error": str(exc)})
            except FileNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_PUT(self) -> None:
            self._dispatch("PUT")

        def do_PATCH(self) -> None:
            self._dispatch("PATCH")

        def do_DELETE(self) -> None:
            self._dispatch("DELETE")

        def do_OPTIONS(self) -> None:
            host_hdr = (self.headers.get("Host") or "").strip()
            if not host_hdr or not LOCAL_HOST.match(host_hdr):
                self._send_json(403, {"error": f"forbidden host: {host_hdr!r}"})
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

    return Handler


def make_server(
    runs: str | Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    demo: bool = False,
    model: str | None = None,
    static_dir: str | Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` backed by ``WorkspaceV2``."""
    ws = WorkspaceV2(runs, demo=demo)
    if model and not demo:
        ws.load_model(model)
    srv = ThreadingHTTPServer((host, int(port)), make_handler(ws, static_dir=static_dir))
    srv.daemon_threads = True
    srv.workspace = ws  # type: ignore[attr-defined]
    return srv


def serve_main(
    runs: str | Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    demo: bool = False,
    model: str | None = None,
    static_dir: str | Path | None = None,
) -> int:
    """Run the blocking HTTP + SSE + SPA server until KeyboardInterrupt."""
    srv = make_server(runs, host, port, demo=demo, model=model, static_dir=static_dir)
    actual_port = srv.server_address[1]
    mode = "demo" if demo else "live"
    print(f"umbra serve ({mode}): http://{host}:{actual_port}/api/health  (runs in {srv.workspace.root})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.workspace.close()  # type: ignore[attr-defined]
        srv.server_close()
    return 0
