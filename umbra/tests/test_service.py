"""The workspace, the MCP server and the HTTP service, on a workspace of synthetic twins (seconds)."""

import io
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from umbra import mcp
from umbra.cli import main
from umbra.server import make_server
from umbra.service import BadRequest, NotFound, Workspace

FAST = {"reps": 3, "boot": 50}


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    main(["synthetic", "--out", str(root / "syn"), "--groups", "12"])
    return Workspace(root)


def test_runs_and_names(ws):
    runs = ws.runs()
    assert [r["id"] for r in runs] == ["syn"]
    assert runs[0]["messages"] > 0 and "M" in runs[0]["pairs"]
    with pytest.raises(BadRequest):
        ws.run_dir("../etc")
    with pytest.raises(NotFound):
        ws.run_dir("nope")
    with pytest.raises(BadRequest):
        ws.report("syn", "../../x")


def test_check_writes_the_report(ws):
    doc = ws.check("audit", "syn", FAST)
    assert doc["what"] == "audit"
    assert "audit" in ws.reports("syn")
    assert ws.report("syn", "audit")["pairs"].keys() == doc["pairs"].keys()
    assert "<html" in ws.report_html("syn", "audit").lower()
    with pytest.raises(BadRequest):
        ws.check("delete", "syn")
    with pytest.raises(BadRequest):
        ws.check("mask", "syn", {"method": "erase", "pair": "Z"})


def rpc(ws, *messages):
    out = io.StringIO()
    mcp.serve(ws, io.StringIO("".join(json.dumps(m) + "\n" for m in messages)), out)
    return [json.loads(x) for x in out.getvalue().splitlines()]


def test_mcp_protocol(ws):
    init, tools, runs = rpc(ws,
                            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                             "params": {"protocolVersion": "2025-06-18"}},
                            {"jsonrpc": "2.0", "method": "notifications/initialized"},
                            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                             "params": {"name": "list_runs", "arguments": {}}})
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert {t["name"] for t in tools["result"]["tools"]} == {"list_runs", "audit", "scan", "mask", "decode", "relay", "canary", "seal", "verify", "read_report"}
    assert json.loads(runs["result"]["content"][0]["text"])["runs"][0]["id"] == "syn"


def test_mcp_scan_and_errors(ws, capsys):
    scan, bad = rpc(ws,
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                     "params": {"name": "scan", "arguments": {"run": "syn", "boot": 50}}},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                     "params": {"name": "read_report", "arguments": {"run": "syn", "name": "nothing"}}})
    body = json.loads(scan["result"]["content"][0]["text"])
    assert body["summary"]["what"] == "scan" and "scan" in body["report"]
    assert bad["result"]["isError"] is True
    assert capsys.readouterr().out == ""  # nothing but the protocol on stdout (the test reads its own buffer)


@pytest.fixture(scope="module")
def http(ws):
    srv = make_server(str(ws.root), port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url, origin=None):
    req = urllib.request.Request(url, headers={"Origin": origin} if origin else {})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.status, dict(r.headers), r.read().decode()


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.status, json.loads(r.read())


def test_http_audit_job(http):
    status, headers, body = get(http + "/api/health", origin="http://localhost:5173")
    assert status == 200 and json.loads(body)["service"] == "umbra"
    assert headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    _, headers, _ = get(http + "/api/health", origin="https://example.org")
    assert "Access-Control-Allow-Origin" not in headers
    status, job = post(http + "/api/runs/syn/audit", FAST)
    assert status == 202 and job["status"] == "running"
    for _ in range(300):
        job = json.loads(get(http + f"/api/jobs/{job['id']}")[2])
        if job["status"] != "running":
            break
        time.sleep(0.1)
    assert job["status"] == "done", job
    doc = json.loads(get(http + "/api/runs/syn/reports/audit")[2])
    assert doc["what"] == "audit"
    status, headers, page = get(http + "/reports/syn/audit.html")
    assert headers["Content-Type"].startswith("text/html") and "<html" in page.lower()


def test_http_errors(http):
    for path, code in (("/api/runs/nope/reports", 404), ("/api/runs/syn/reports/..%2Fx", 400), ("/api/xyz", 404)):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(http + path)
        assert e.value.code == code, path
    with pytest.raises(urllib.error.HTTPError) as e:
        post(http + "/api/runs/syn/delete", {})
    assert e.value.code == 400


def test_workspace_handles_v2_run_and_v2_report_html(tmp_path):
    from umbra.measure import probe
    from umbra.measure.synthetic import make_run

    ws_v2 = Workspace(tmp_path / "v2_ws")
    r_empty_model = make_run(n_groups=8, per_group=4, n_layers=3, width=12, signal=2.5, signal_layers=(1,), seed=1, name="v2_empty")
    r_empty_model.save(ws_v2.root / "v2_empty")

    r_named = make_run(n_groups=8, per_group=4, n_layers=3, width=12, signal=2.5, signal_layers=(1,), seed=2, name="v2_named")
    r_named.manifest.model = {"name": "Qwen3-4B-Q4_K_M", "arch": "qwen3"}
    run_dir = r_named.save(ws_v2.root / "v2_named")

    # Save JSON-only v2 probe report (no pre-rendered .html) -> report_html must render without KeyError: 'probe'
    doc = probe.probe(r_named, "target", preset="quick", folds=4, boot=50, perms=20, seed=0)
    rep_path = run_dir / "reports" / "probe_target.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(doc), encoding="utf-8")

    runs = ws_v2.runs()
    by_id = {r["id"]: r for r in runs}
    assert by_id["v2_empty"]["model"] == ""
    assert isinstance(by_id["v2_empty"]["model"], str)
    assert by_id["v2_named"]["model"] == "Qwen3-4B-Q4_K_M"
    assert by_id["v2_named"]["messages"] == len(r_named)
    assert "probe_target" in by_id["v2_named"]["reports"]

    html_out = ws_v2.report_html("v2_named", "probe_target")
    assert "<!doctype html>" in html_out.lower()
    assert "Probe report" in html_out
    assert "<svg" in html_out
