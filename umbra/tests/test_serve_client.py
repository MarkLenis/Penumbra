"""One model in memory (plan v2.1, section 3.4) and the follow-up review of the server (#163).

The CLI and ``umbra mcp`` find a running ``umbra serve`` through its state file and send their model work
there; the server's jobs report ``queued``, stop at their next progress step on close, and a legacy check is
not started twice; overwrite replaces a run wholly and only after the new one is built; numeric fields that
are null take their default; a non-loopback host is put on the allowlist, a wildcard one refused.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from umbra.cli import main as cli_main
from umbra.serve import Conflict, WorkspaceV2, make_server
from umbra.serve import client as client_mod
from umbra.serve import mcp
from umbra.serve.http import _host_patterns, check_bind_host, is_loopback_host
from umbra.serve.workspace import STAGING_DIRNAME

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post(url: str, body: dict):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"}
    )
    try:
        with _OPENER.open(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


@pytest.fixture()
def live_server(tmp_path: Path):
    runs = tmp_path / "runs"
    srv = make_server(str(runs), port=0, model="mock")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    port = srv.server_address[1]
    state = client_mod.write_state("127.0.0.1", port, runs)
    try:
        yield srv, f"http://127.0.0.1:{port}", runs
    finally:
        client_mod.remove_state(state)
        srv.workspace.close()
        srv.shutdown()
        srv.server_close()


def _import_fixture(tmp_path: Path, name: str = "a.npz", shift: float = 0.0) -> tuple[Path, Path]:
    rng = np.random.default_rng(3)
    X = rng.normal(shift, 1.0, (16, 3, 8)).astype(np.float32)
    arr = tmp_path / name
    np.savez(arr, **{"resid.last": X})
    labels = tmp_path / "labels.csv"
    labels.write_text("id,group,y\n" + "".join(f"r{i},g{i // 2},{i % 2}\n" for i in range(16)), encoding="utf-8")
    return arr, labels


# ---- discovery and the client ---------------------------------------------------------------


def test_discover_finds_the_live_server_and_honours_umbra_server(live_server, monkeypatch):
    srv, base, runs = live_server
    found = client_mod.discover()
    assert found is not None and found.url == base and found.runs_dir == runs.resolve()

    monkeypatch.setenv("UMBRA_SERVER", "off")
    assert client_mod.discover() is None

    monkeypatch.setenv("UMBRA_SERVER", base)
    assert client_mod.discover().url == base

    monkeypatch.setenv("UMBRA_SERVER", "http://127.0.0.1:9")
    with pytest.raises(client_mod.ServerError, match="does not answer"):
        client_mod.discover()


def test_stale_state_file_and_demo_server_are_ignored(tmp_path: Path):
    client_mod.write_state("127.0.0.1", 9, tmp_path)  # nothing listens on port 9
    assert client_mod.discover() is None

    srv = make_server(str(tmp_path / "demo"), port=0, demo=True)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    state = client_mod.write_state("127.0.0.1", srv.server_address[1], tmp_path / "demo")
    try:
        assert client_mod.discover() is None  # a demo server runs no model
    finally:
        client_mod.remove_state(state)
        srv.workspace.close()
        srv.shutdown()
        srv.server_close()
    assert not state.exists()


def test_remove_state_keeps_another_servers_file(tmp_path: Path):
    path = client_mod.write_state("127.0.0.1", 8765, tmp_path)
    doc = json.loads(path.read_text())
    doc["pid"] = doc["pid"] + 1
    path.write_text(json.dumps(doc))
    client_mod.remove_state(path)
    assert path.exists()


def test_remote_model_runs_jobs_on_the_server(live_server):
    srv, base, _ = live_server
    client = client_mod.discover()
    remote = client.remote()

    doc = remote.run_doctor(seed=0)  # a job: 202, then polled until done
    assert doc["what"] == "doctor" and doc["ok"] is True
    lens = remote.run_lens(prompt="Hello world", token_index=-1, top_k=3)
    assert lens["what"] == "lens" and len(lens["layers"]) == 4
    kv = remote.run_kv(prompt="Hello world today")
    assert kv["n_tokens"] >= 3
    assert client.ensure_model("mock")["backend_name"] == "mock"

    with pytest.raises(client_mod.ServerError, match="refused"):
        remote.run_lens(prompt="x" * 40_000)


def test_cli_model_commands_go_through_the_running_server(live_server, monkeypatch, tmp_path, capsys):
    srv, base, runs = live_server
    import umbra.runtime as runtime_mod

    def _no_local_model(*_a, **_k):
        raise AssertionError("the CLI opened its own model while umbra serve was running")

    monkeypatch.setattr(runtime_mod, "open_backend", _no_local_model)
    # "mock" never goes through the server; pretend it is a GGUF to exercise the routing.
    monkeypatch.setattr(client_mod, "is_mock_model", lambda _m: False)

    assert cli_main(["kv", "mock", "Hello world today", "--json"]) == 0
    out = capsys.readouterr()
    assert "via umbra serve" in out.err and json.loads(out.out)["n_tokens"] >= 3

    assert cli_main(["lens", "mock", "Hello world", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["what"] == "lens"

    prompts = tmp_path / "prompts.csv"
    prompts.write_text("text,y,group\n" + "".join(f"line {i},{i % 2},g{i // 2}\n" for i in range(8)), encoding="utf-8")
    with pytest.raises(SystemExit, match="outside it"):
        cli_main(["capture", "mock", "--prompts", str(prompts), "--label", "y", "--group", "group",
                  "--out", str(tmp_path / "elsewhere" / "cap")])
    assert cli_main(["capture", "mock", "--prompts", str(prompts), "--label", "y", "--group", "group",
                     "--out", str(runs / "cap")]) == 0
    assert (runs / "cap" / "run.json").is_file()
    assert "wrote" in capsys.readouterr().out

    # --no-server loads the model here (and so reaches the patched open_backend)
    with pytest.raises(AssertionError, match="opened its own model"):
        cli_main(["kv", "mock", "Hello", "--no-server"])


def test_mcp_model_tools_use_the_server(live_server, tmp_path):
    srv, base, _ = live_server
    remote = client_mod.discover().remote()
    ws = WorkspaceV2(tmp_path / "mcp_runs")
    try:
        res = mcp.call(ws, "kv_summary", {"prompt": "Hello world today"}, remote=remote)
        assert "error" not in res and res["summary"]
        # the local workspace never loaded a model
        assert ws.model_state() is None
    finally:
        ws.close()


# ---- MCP import overwrite ----------------------------------------------------------------------


def test_mcp_import_overwrite_false_string_does_not_overwrite(tmp_path: Path):
    arr, labels = _import_fixture(tmp_path)
    ws = WorkspaceV2(tmp_path / "runs")
    try:
        args = {"tensors_path": str(arr), "labels_path": str(labels), "out_name": "r", "id_col": "id", "group_col": "group"}
        assert "error" not in mcp.call(ws, "import", args)
        res = mcp.call(ws, "import", {**args, "overwrite": "false"})
        assert "already exists" in res["error"]
        assert "error" not in mcp.call(ws, "import", {**args, "overwrite": "true"})
    finally:
        ws.close()
    [tool] = [t for t in mcp.TOOLS if t["name"] == "import"]
    assert tool["annotations"]["destructiveHint"] is True


# ---- overwrite replaces the whole run, after the new one is built ------------------------------


def test_overwrite_removes_stray_files_and_keeps_the_old_run_when_the_import_fails(tmp_path: Path):
    arr, labels = _import_fixture(tmp_path)
    ws = WorkspaceV2(tmp_path / "runs")
    try:
        kw = dict(tensors_path=arr, labels_path=labels, out_name="r", id_col="id", group_col="group")
        ws.run_import(**kw)
        stray = ws.root / "r" / "receiver.jsonl"
        stray.write_text("{}\n")
        manifest = (ws.root / "r" / "run.json").read_text()

        bad = tmp_path / "bad.npz"
        bad.write_bytes(b"not an npz")
        with pytest.raises(Exception):
            ws.run_import(**{**kw, "tensors_path": bad}, overwrite=True)
        assert (ws.root / "r" / "run.json").read_text() == manifest and stray.exists()

        with pytest.raises(Conflict):
            ws.run_import(**kw)
        ws.run_import(**kw, overwrite=True)
        assert not stray.exists() and (ws.root / "r" / "run.json").is_file()
        assert [p.name for p in ws.root.iterdir() if p.name != STAGING_DIRNAME] == ["r"]
        assert not any((ws.root / STAGING_DIRNAME).iterdir())
        assert [r["run"] for r in ws.runs()] == ["r"]
    finally:
        ws.close()


# ---- jobs: queued, dedup, cancellation ---------------------------------------------------------


def test_gpu_jobs_report_queued_and_dedup_returns_the_waiting_job(tmp_path: Path):
    ws = WorkspaceV2(tmp_path / "runs")
    gate = threading.Event()
    try:
        first = ws.start_job("hold", lambda _p: gate.wait(5), gpu=True)
        for _ in range(100):
            if ws.job(first["id"])["status"] == "running":
                break
            time.sleep(0.01)
        second = ws.start_job("mask", lambda _p: {"ok": 1}, run="r", report="certificate_x", gpu=True, dedup=True)
        assert second["status"] == "queued"
        again = ws.start_job("mask", lambda _p: {"ok": 2}, run="r", report="certificate_x", gpu=True, dedup=True)
        assert again["id"] == second["id"]
        gate.set()
        for _ in range(200):
            if ws.job(second["id"])["status"] == "done":
                break
            time.sleep(0.01)
        assert ws.job(second["id"])["result"] == {"ok": 1}
    finally:
        gate.set()
        ws.close()


def test_close_stops_a_job_at_its_next_progress_step(tmp_path: Path):
    ws = WorkspaceV2(tmp_path / "runs")
    steps = []

    def _long(progress):
        for i in range(500):
            progress({"done": i, "total": 500})
            steps.append(i)
            time.sleep(0.01)
        return {"finished": True}

    job = ws.start_job("capture", _long, gpu=True)
    time.sleep(0.1)
    t0 = time.perf_counter()
    ws.close()
    assert time.perf_counter() - t0 < 2.0
    j = ws.jobs[job["id"]]
    assert j["status"] == "failed" and "JobCancelled" in j["error"] and len(steps) < 500


# ---- HTTP: null numbers, hosts --------------------------------------------------------------------


def test_null_numbers_take_their_default_and_bad_ones_are_a_400(live_server):
    srv, base, _ = live_server
    st, doc = _post(f"{base}/api/model/doctor", {"n_ctx": None, "seed": None, "sync": True})
    assert st == 200 and doc["ok"] is True
    st, doc = _post(f"{base}/api/model/doctor", {"n_ctx": "big"})
    assert st == 400 and "n_ctx must be an integer" in doc["error"]
    st, doc = _post(f"{base}/api/model/doctor", {"n_ctx": True})
    assert st == 400


def test_hosts_loopback_wildcard_and_allowlist():
    assert is_loopback_host("127.0.0.1") and is_loopback_host("localhost") and is_loopback_host("::1")
    assert check_bind_host("127.0.0.1") is None
    with pytest.raises(ValueError, match="every interface"):
        check_bind_host("0.0.0.0")
    with pytest.raises(ValueError, match="every interface"):
        check_bind_host("::")
    warning = check_bind_host("192.168.1.5")
    assert warning and "reachable from the network" in warning

    host_re, origin_re = _host_patterns(("192.168.1.5",))
    assert host_re.match("192.168.1.5:8765") and host_re.match("localhost:8765")
    assert origin_re.match("http://192.168.1.5:8765")
    assert not host_re.match("evil.example:8765") and not host_re.match("192.168.1.50")
