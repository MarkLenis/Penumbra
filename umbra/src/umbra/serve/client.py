"""Find a running ``umbra serve`` and call its model endpoints, so only one process holds the model.

Plan v2.1, section 3.4: ``serve``, ``mcp`` and the CLI must not each load their own copy of the model (two
copies of a 4B model do not fit an 8 GB GPU, and the second one spills into system RAM without an error).
A live ``umbra serve`` (or ``umbra open``) writes a small state file, ``serve.json`` in ``$UMBRA_HOME``
(default ``~/.umbra``), with its URL, process id and runs folder, and removes it on exit. The CLI commands
that need a model (doctor, capture, lens, kv, contrast, steer) and ``umbra mcp`` look for it with
:func:`discover` and, when it answers, send the work there instead of opening the model themselves.

``UMBRA_SERVER`` overrides the discovery: a URL such as ``http://127.0.0.1:8765`` names the server, and
``off`` turns it off (the CLI's ``--no-server`` does the same for one command). A ``mock`` model never goes
through the server: it holds no GPU memory, and loading it there would replace the user's model.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

STATE_FILE = "serve.json"
OFF_VALUES = frozenset({"off", "0", "no", "none", "false"})
# The local server must never be reached through an HTTP(S)_PROXY from the environment.
_OPENER = urlrequest.build_opener(urlrequest.ProxyHandler({}))

# Arguments that name files: sent to the server as absolute paths, because its working folder differs.
_PATH_KEYS = ("model", "prompts_path", "cvec_path", "probe", "tensors_path", "labels_path")


class ServerError(RuntimeError):
    """The running server refused the request or the job failed; the message is the server's."""


def umbra_home() -> Path:
    raw = os.environ.get("UMBRA_HOME")
    return Path(raw).expanduser() if raw else Path.home() / ".umbra"


def state_path() -> Path:
    return umbra_home() / STATE_FILE


def write_state(host: str, port: int, runs_dir: str | Path) -> Path:
    """Record this process as the running server; returns the file to pass to :func:`remove_state`."""
    shown = f"[{host}]" if ":" in str(host) and not str(host).startswith("[") else str(host)
    if shown in ("0.0.0.0", "[::]"):
        shown = "127.0.0.1"
    doc = {
        "url": f"http://{shown}:{int(port)}",
        "pid": os.getpid(),
        "runs_dir": str(Path(runs_dir).resolve()),
        "started": time.time(),
    }
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def remove_state(path: str | Path) -> None:
    """Remove the state file if it is still this process's (another server may have started since)."""
    p = Path(path)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if doc.get("pid") == os.getpid():
        try:
            p.unlink()
        except OSError:
            pass


def _canonical(path: str | Path | None) -> str:
    if path is None or not str(path).strip():
        return ""
    s = str(path).strip()
    if s == "mock" or s.startswith("mock://"):
        return s
    try:
        return os.path.normcase(str(Path(s).expanduser().resolve()))
    except OSError:
        return os.path.normcase(s)


def is_mock_model(model: Any) -> bool:
    s = str(model or "").strip().lower()
    return s == "mock" or s.startswith("mock://")


class ServerClient:
    """JSON over HTTP to one running ``umbra serve``; waits for the jobs it starts."""

    def __init__(self, url: str, health: dict[str, Any] | None = None, *, poll_seconds: float = 0.25) -> None:
        self.url = url.rstrip("/")
        self.health = dict(health or {})
        self.poll_seconds = float(poll_seconds)

    @property
    def runs_dir(self) -> Path | None:
        rd = self.health.get("runs_dir")
        return Path(rd) if rd else None

    def request(self, method: str, path: str, body: dict[str, Any] | None = None, *, timeout: float | None = None) -> tuple[int, Any]:
        data = None
        headers = {"Accept": "application/json"}
        if body is not None or method == "POST":
            data = json.dumps(body or {}, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urlrequest.Request(self.url + path, data=data, headers=headers, method=method)
        try:
            with _OPENER.open(req, timeout=timeout) as resp:
                raw = resp.read()
                status = resp.status
        except urlerror.HTTPError as exc:
            raw = exc.read()
            status = exc.code
        try:
            doc = json.loads(raw or b"null")
        except ValueError:
            doc = {"error": raw.decode("utf-8", "replace")[:500]}
        return status, doc

    def _checked(self, status: int, doc: Any, what: str) -> Any:
        if status >= 400:
            msg = doc.get("error") if isinstance(doc, dict) else doc
            raise ServerError(f"umbra serve at {self.url} refused {what}: {msg}")
        return doc

    def call(self, path: str, body: dict[str, Any]) -> Any:
        """POST ``body``; when the server answers with a job (202), wait for it and return its result."""
        status, doc = self.request("POST", path, _absolute_paths(body))
        doc = self._checked(status, doc, path)
        if status != 202 or not isinstance(doc, dict) or "id" not in doc:
            return doc
        jid = doc["id"]
        last_progress = None
        while True:
            status, job = self.request("GET", f"/api/jobs/{jid}", timeout=30)
            job = self._checked(status, job, f"job {jid}")
            if job.get("status") == "done":
                return job.get("result")
            if job.get("status") == "failed":
                raise ServerError(f"umbra serve at {self.url}: {job.get('kind')} failed: {job.get('error')}")
            prog = job.get("progress")
            if prog and prog != last_progress:
                last_progress = prog
                if isinstance(prog, dict) and "done" in prog and "total" in prog:
                    print(f"  {job.get('kind')}: {prog['done']}/{prog['total']}", file=sys.stderr)
            time.sleep(self.poll_seconds)

    def model(self) -> dict[str, Any] | None:
        status, doc = self.request("GET", "/api/model", timeout=10)
        doc = self._checked(status, doc, "/api/model")
        return (doc or {}).get("model") if isinstance(doc, dict) else None

    def ensure_model(self, model: str | Path, *, n_ctx: int = 4096, n_gpu_layers: int = -1, flash_attn: bool = False) -> dict[str, Any]:
        """Have the server hold ``model``: kept if it is already loaded, else loaded in place of the current one."""
        cur = self.model()
        if cur and _canonical(cur.get("path")) == _canonical(model):
            return cur
        if cur:
            print(f"umbra serve at {self.url}: loading {model} in place of {cur.get('path')}", file=sys.stderr)
        body = {"path": str(model), "n_ctx": int(n_ctx), "n_gpu_layers": int(n_gpu_layers), "flash_attn": bool(flash_attn)}
        status, doc = self.request("POST", "/api/model/load", _absolute_paths(body))
        return self._checked(status, doc, "/api/model/load").get("model") or {}

    def remote(self) -> RemoteModel:
        return RemoteModel(self)


class RemoteModel:
    """The model methods of ``WorkspaceV2`` answered by the running server (same names and arguments)."""

    def __init__(self, client: ServerClient) -> None:
        self.client = client

    def run_doctor(self, **kw: Any) -> Any:
        return self.client.call("/api/model/doctor", kw)

    def run_capture(self, *, on_progress: Any = None, **kw: Any) -> Any:
        return self.client.call("/api/runs/capture", kw)

    def run_contrast(self, **kw: Any) -> Any:
        return self.client.call("/api/contrast", kw)

    def run_steer(self, **kw: Any) -> Any:
        return self.client.call("/api/steer", kw)

    def run_lens(self, **kw: Any) -> Any:
        return self.client.call("/api/inspect/lens", kw)

    def run_kv(self, **kw: Any) -> Any:
        return self.client.call("/api/inspect/kv", kw)


def _absolute_paths(body: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in body.items():
        if isinstance(v, tuple):
            v = list(v)
        if k in _PATH_KEYS and isinstance(v, (str, Path)) and str(v).strip() and not is_mock_model(v):
            p = Path(str(v)).expanduser()
            if p.exists():
                v = str(p.resolve())
        out[k] = v
    return out


def _probe(url: str, timeout: float) -> dict[str, Any] | None:
    try:
        status, doc = ServerClient(url).request("GET", "/api/health", timeout=timeout)
    except (OSError, urlerror.URLError, ValueError):
        return None
    if status != 200 or not isinstance(doc, dict) or doc.get("service") != "umbra":
        return None
    return doc


def discover(*, timeout: float = 1.0) -> ServerClient | None:
    """The running live ``umbra serve``, or None. ``UMBRA_SERVER`` names one (a URL) or turns this off."""
    env = (os.environ.get("UMBRA_SERVER") or "").strip()
    if env.lower() in OFF_VALUES:
        return None
    if env:
        health = _probe(env, timeout)
        if health is None:
            raise ServerError(f"UMBRA_SERVER={env} does not answer as umbra serve (set UMBRA_SERVER=off to run here)")
        if health.get("mode") != "live":
            raise ServerError(f"UMBRA_SERVER={env} is a demo server, which runs no model")
        return ServerClient(env, health)
    try:
        doc = json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    url = str(doc.get("url") or "")
    if not url:
        return None
    health = _probe(url, timeout)
    if health is None or health.get("mode") != "live":
        return None
    return ServerClient(url, health)
