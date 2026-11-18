"""``umbra serve``: the light local service behind the site's audit page (product design: one light service, not
Django). Standard library only: ``http.server`` with one thread per request; a check runs in a background job.

    umbra serve --runs runs/ [--port 8765] [--host 127.0.0.1]

API (JSON):

    GET  /api/health                         service, version, number of runs, running jobs
    GET  /api/runs                           the runs of the workspace (service.Workspace.runs)
    GET  /api/runs/<run>/reports             names of the saved reports
    GET  /api/runs/<run>/reports/<name>      one saved report
    POST /api/runs/<run>/<check>             start audit, scan, mask, decode, relay, canary, seal or verify; body: its
                                             arguments (JSON). 202 + the job
    POST /api/import                         import the latent batches of a Penumbra log: {"log", "latents", "batch"}
                                             (paths on this machine). 202 + the job; when done, job.runs
    GET  /api/jobs/<id>                      the job: running, done or failed (with the error)
    GET  /reports/<run>/<name>.html          the report's self-contained HTML page

It listens on 127.0.0.1 by default: it reads and writes the local workspace and has no login. Browsers may call it
from a page served on localhost or 127.0.0.1 (the site's dev server, ``npm run dev``); other origins get no CORS
header.
"""

from __future__ import annotations

import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .service import BadRequest, NotFound, Workspace

LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
MAX_BODY = 64 * 1024


def make_handler(ws: Workspace):
    class Handler(BaseHTTPRequestHandler):
        server_version = "umbra"

        def log_message(self, fmt, *args):  # quieter than the default: one line per request on stderr
            super().log_message(fmt, *args)

        def _cors(self):
            origin = self.headers.get("Origin", "")
            if LOCAL_ORIGIN.match(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send(self, status, body, ctype="application/json; charset=utf-8"):
            data = (json.dumps(body, ensure_ascii=False) if ctype.startswith("application/json") else body).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def _route(self, method):
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            try:
                if method == "GET":
                    if parts == ["api", "health"]:
                        return self._send(200, ws.health())
                    if parts == ["api", "runs"]:
                        return self._send(200, {"runs": ws.runs()})
                    if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "reports":
                        return self._send(200, {"reports": ws.reports(parts[2])})
                    if len(parts) == 5 and parts[:2] == ["api", "runs"] and parts[3] == "reports":
                        return self._send(200, ws.report(parts[2], parts[4]))
                    if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                        return self._send(200, ws.job(parts[2]))
                    if len(parts) == 3 and parts[0] == "reports" and parts[2].endswith(".html"):
                        return self._send(200, ws.report_html(parts[1], parts[2][:-5]), "text/html; charset=utf-8")
                elif method == "POST" and len(parts) == 4 and parts[:2] == ["api", "runs"]:
                    n = int(self.headers.get("Content-Length") or 0)
                    if n > MAX_BODY:
                        raise BadRequest("body too large")
                    raw = self.rfile.read(n) if n else b"{}"
                    try:
                        args = json.loads(raw or b"{}")
                    except ValueError:
                        raise BadRequest("body is not JSON")
                    if not isinstance(args, dict):
                        raise BadRequest("body must be a JSON object")
                    return self._send(202, ws.start(parts[3], parts[2], args))
                elif method == "POST" and parts == ["api", "import"]:
                    n = int(self.headers.get("Content-Length") or 0)
                    if n > MAX_BODY:
                        raise BadRequest("body too large")
                    try:
                        args = json.loads(self.rfile.read(n) if n else b"{}")
                    except ValueError:
                        raise BadRequest("body is not JSON")
                    if not isinstance(args, dict):
                        raise BadRequest("body must be a JSON object")
                    return self._send(202, ws.start_import(args))
                return self._send(404, {"error": f"no route {method} {urlparse(self.path).path}"})
            except NotFound as e:
                return self._send(404, {"error": str(e)})
            except BadRequest as e:
                return self._send(400, {"error": str(e)})

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def do_OPTIONS(self):
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

    return Handler


def make_server(runs: str, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    ws = Workspace(runs)
    srv = ThreadingHTTPServer((host, port), make_handler(ws))
    srv.workspace = ws
    return srv


def main(runs: str, host: str = "127.0.0.1", port: int = 8765):
    srv = make_server(runs, host, port)
    print(f"umbra serve: http://{host}:{srv.server_address[1]}/api/health  (runs in {srv.workspace.root})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
