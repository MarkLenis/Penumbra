"""End-to-end tests for ``umbra.serve.workspace`` and ``umbra.serve.http`` (HTTP + SSE + SPA + demo mode)."""

from __future__ import annotations

import csv
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from umbra.cli import main as cli_main
from umbra.serve import BadRequest, NotFound, WorkspaceV2, make_server


def _req(url: str, *, method: str = "GET", body: dict | None = None, origin: str | None = None):
    headers: dict[str, str] = {}
    if origin:
        headers["Origin"] = origin
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, dict(resp.headers), resp.read()


def _get_json(url: str, *, origin: str | None = None):
    status, headers, raw = _req(url, method="GET", origin=origin)
    return status, headers, json.loads(raw.decode("utf-8"))


def _post_json(url: str, body: dict, *, origin: str | None = None):
    status, headers, raw = _req(url, method="POST", body=body, origin=origin)
    return status, headers, json.loads(raw.decode("utf-8"))


def _wait_job(base_url: str, job: dict) -> dict:
    jid = job["id"]
    for _ in range(300):
        _, _, cur = _get_json(f"{base_url}/api/jobs/{jid}")
        if cur["status"] != "running":
            return cur
        time.sleep(0.02)
    raise AssertionError(f"job {jid} did not finish in time")


def _parse_sse(raw_bytes: bytes) -> list[tuple[str, dict]]:
    text = raw_bytes.decode("utf-8")
    events: list[tuple[str, dict]] = []
    for chunk in text.split("\n\n"):
        if not chunk.strip():
            continue
        evt_name = "message"
        data_line = None
        for line in chunk.splitlines():
            if line.startswith("event:"):
                evt_name = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        if data_line is not None:
            events.append((evt_name, json.loads(data_line)))
    return events


def _write_import_fixtures(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    rng = np.random.default_rng(11)
    n_groups, per_group, n_layers, width = 8, 4, 4, 16
    n = n_groups * per_group
    X_a = rng.normal(0.0, 1.0, (n, n_layers, width)).astype(np.float32)
    w = rng.normal(0.0, 1.0, width).astype(np.float32)
    w /= np.linalg.norm(w)

    rows = []
    for i in range(n):
        y = int(i % 2)
        if y == 1:
            X_a[i, 2] += 3.0 * w
            X_a[i, 3] += 3.0 * w
        rows.append({"id": f"r{i}", "group": f"g{i // per_group}", "y": y, "text": f"prompt item {i}"})

    X_b = X_a + rng.normal(0.0, 0.2, X_a.shape).astype(np.float32)
    arr_a = tmp_path / "a.npz"
    arr_b = tmp_path / "b.npz"
    np.savez(arr_a, **{"resid.last": X_a})
    np.savez(arr_b, **{"resid.last": X_b})

    labels_csv = tmp_path / "labels.csv"
    with open(labels_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["id", "group", "y", "text"])
        wr.writeheader()
        wr.writerows(rows)

    prompts_csv = tmp_path / "prompts.csv"
    with open(prompts_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["id", "group", "y", "text"])
        wr.writeheader()
        wr.writerows(rows[:16])

    return arr_a, arr_b, labels_csv, prompts_csv


def test_workspace_validation_v1_and_session_lru(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    cli_main(["synthetic", "--out", str(runs_dir / "legacy_syn"), "--groups", "8"])

    ws = WorkspaceV2(runs_dir, max_sessions=8)
    try:
        runs = ws.runs()
        assert len(runs) == 1
        assert runs[0]["run"] == "legacy_syn"
        assert runs[0]["format_version"] == 1
        assert runs[0]["n_records"] > 0

        for bad in ("../etc", "..", ".", "a/b", "a\\b", "foo..bar", "x" * 81):
            with pytest.raises(BadRequest):
                ws.run_dir(bad)
        with pytest.raises(NotFound):
            ws.run_dir("missing_run")

        ws.load_model("mock")
        assert ws.model_state() is not None
        assert ws.health()["mode"] == "live"

        # Bounded OrderedDict session cache (max 8): create 9 sessions and verify LRU eviction
        sids: list[str] = []
        for i in range(9):
            out = ws.stream_inspect(
                prompt=f"Hello world {i}",
                max_tokens=2,
                emit=lambda _e, _d: None,
            )
            sids.append(out["session_id"])
            if i == 1:
                # Touch session 1 midway, wait — session 0 is oldest so session 0 gets evicted after 9th
                pass

        with pytest.raises(NotFound):
            ws.run_lens(session_id=sids[0], token_index=-1)
        lens_res = ws.run_lens(session_id=sids[1], token_index=0, top_k=3)
        assert lens_res["session_id"] == sids[1]
        assert len(lens_res["layers"]) == 4

        # Concurrent GPU calls serialize cleanly under _gpu_lock
        errors: list[Exception] = []

        def _worker(idx: int) -> None:
            try:
                res = ws.run_lens(prompt=f"Concurrent test {idx}", token_index=-1, top_k=3)
                assert len(res["layers"]) == 4
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors

        ws.unload_model()
        assert ws.model_state() is None
    finally:
        ws.close()


def test_http_all_routes_sse_and_static(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    static_dir = tmp_path / "static"
    (static_dir / "assets").mkdir(parents=True)
    (static_dir / "index.html").write_text("<!doctype html><html><body>Umbra App</body></html>", encoding="utf-8")
    (static_dir / "assets" / "app.js").write_text("console.log('umbra');", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("top-secret", encoding="utf-8")

    arr_a, arr_b, labels_csv, prompts_csv = _write_import_fixtures(tmp_path)

    srv = make_server(str(runs_dir), port=0, static_dir=static_dir)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    try:
        # 1. Health & localhost-only CORS
        status, headers, health = _get_json(f"{base}/api/health", origin="http://localhost:5173")
        assert status == 200
        assert health["status"] == "ok" and health["mode"] == "live"
        assert headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"

        _, headers_bad, _ = _get_json(f"{base}/api/health", origin="https://evil.example")
        assert "Access-Control-Allow-Origin" not in headers_bad

        opt_status, opt_headers, _ = _req(f"{base}/api/health", method="OPTIONS", origin="http://127.0.0.1:5173")
        assert opt_status == 204
        assert opt_headers.get("Access-Control-Allow-Origin") == "http://127.0.0.1:5173"

        # 2. Static SPA + path traversal protection
        s_status, s_headers, s_raw = _req(f"{base}/")
        assert s_status == 200 and s_headers["Content-Type"].startswith("text/html")
        assert b"Umbra App" in s_raw

        _, js_headers, js_raw = _req(f"{base}/assets/app.js")
        assert "javascript" in js_headers["Content-Type"] and b"umbra" in js_raw

        # SPA history fallback on extensionless path
        spa_status, _, spa_raw = _req(f"{base}/inspector")
        assert spa_status == 200 and b"Umbra App" in spa_raw

        # Missing static asset returns 404; traversal returns 400
        with pytest.raises(urllib.error.HTTPError) as e_miss:
            _req(f"{base}/assets/missing.js")
        assert e_miss.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as e_trav:
            _req(f"{base}/../secret.txt")
        assert e_trav.value.code == 400

        # 3. Model load / get / doctor / unload
        _, _, m0 = _get_json(f"{base}/api/model")
        assert m0["model"] is None

        st, _, m1 = _post_json(f"{base}/api/model/load", {"path": "mock"})
        assert st == 200 and m1["model"]["backend_name"] == "mock"

        st, _, m2 = _post_json(f"{base}/api/model", {"path": "mock"})
        assert st == 200 and m2["model"]["backend_name"] == "mock"

        # Doctor via async job + SSE job stream
        st, _, doc_job = _post_json(f"{base}/api/model/doctor", {"seed": 0})
        assert st == 202 and doc_job["status"] in ("running", "done")
        _, sse_headers, sse_bytes = _req(f"{base}/api/jobs/{doc_job['id']}/stream")
        assert sse_headers["Content-Type"].startswith("text/event-stream")
        job_events = _parse_sse(sse_bytes)
        assert any(ev_name in ("done", "status") for ev_name, _ in job_events)
        done_job = _wait_job(base, doc_job)
        assert done_job["status"] == "done" and done_job["result"]["ok"] is True

        # Alias /api/doctor sync
        st, _, doc_sync = _post_json(f"{base}/api/doctor", {"sync": True})
        assert st == 200 and doc_sync["passed"] == doc_sync["total"] == 6

        # 4. Import runs + Capture run
        st, _, job_imp_a = _post_json(
            f"{base}/api/runs/import",
            {
                "tensors_path": str(arr_a),
                "labels_path": str(labels_csv),
                "id_col": "id",
                "group_col": "group",
                "text_col": "text",
                "out_name": "run_a",
            },
        )
        assert st == 202
        assert _wait_job(base, job_imp_a)["status"] == "done"

        st, _, imp_b = _post_json(
            f"{base}/api/import",
            {
                "tensors_path": str(arr_b),
                "labels_path": str(labels_csv),
                "id_col": "id",
                "group_col": "group",
                "text_col": "text",
                "out_name": "run_b",
                "sync": True,
            },
        )
        assert st == 200 and imp_b["run"] == "run_b"

        st, _, job_cap = _post_json(
            f"{base}/api/runs/capture",
            {
                "prompts_path": str(prompts_csv),
                "text_col": "text",
                "label_col": "y",
                "group_col": "group",
                "out_name": "cap_mock",
                "points": ["resid.last", "v.mean"],
            },
        )
        assert st == 202
        cap_done = _wait_job(base, job_cap)
        assert cap_done["status"] == "done" and cap_done["result"]["n_records"] == 16

        # 5. List & inspect runs
        _, _, runs_list = _get_json(f"{base}/api/runs")
        assert {r["run"] for r in runs_list["runs"]} == {"cap_mock", "run_a", "run_b"}
        _, _, run_a_sum = _get_json(f"{base}/api/runs/run_a")
        assert run_a_sum["n_records"] == 32 and "y" in run_a_sum["labels"]

        # 6. Probe, Erase, Sensitivity, Direction, Compare
        st, _, probe_job = _post_json(
            f"{base}/api/runs/run_a/probe",
            {"label": "y", "preset": "quick", "boot": 40, "perms": 20, "folds": 4},
        )
        assert st == 202
        probe_done = _wait_job(base, probe_job)
        assert probe_done["status"] == "done" and probe_done["result"]["headline"]["status"] == "reads"

        st, _, erase_job = _post_json(
            f"{base}/api/runs/run_a/erase",
            {"label": "y", "method": "leace", "reps": 2, "folds": 4, "boot": 40},
        )
        assert st == 202 and _wait_job(base, erase_job)["status"] == "done"

        st, _, sens_job = _post_json(
            f"{base}/api/runs/run_a/sensitivity",
            {"folds": 4, "boot": 40},
        )
        assert st == 202 and _wait_job(base, sens_job)["status"] == "done"

        st, _, dir_job = _post_json(
            f"{base}/api/runs/run_a/direction",
            {"label": "y", "folds": 4, "boot": 40},
        )
        assert st == 202
        dir_done = _wait_job(base, dir_job)
        assert dir_done["status"] == "done"
        cvec_path = dir_done["result"]["cvec_path"]
        assert Path(cvec_path).is_file()

        st, _, cmp_job = _post_json(
            f"{base}/api/compare",
            {"run_a": "run_a", "run_b": "run_b", "label": "y", "folds": 4, "boot": 40},
        )
        assert st == 202
        cmp_done = _wait_job(base, cmp_job)
        assert cmp_done["status"] == "done" and cmp_done["result"]["summary"]["mean_cosine"] > 0.9

        # 7. Saved reports JSON, HTML, and /api/reports
        _, _, rep_list = _get_json(f"{base}/api/runs/run_a/reports")
        assert set(rep_list["reports"]) >= {"probe_y", "erase_leace_y", "sensitivity", "direction_y", "compare_run_a_vs_run_b"}
        _, _, rep_doc = _get_json(f"{base}/api/runs/run_a/reports/probe_y")
        assert rep_doc["what"] == "probe"
        html_st, html_hdr, html_raw = _req(f"{base}/reports/run_a/probe_y.html")
        assert html_st == 200 and html_hdr["Content-Type"].startswith("text/html") and b"<svg" in html_raw
        _, _, all_reps = _get_json(f"{base}/api/reports")
        assert len(all_reps["reports"]) >= 5

        # 8. Contrast & Steer (Note: run_a has width=16 while MockBackend has n_embd=32, so make matching 32-dim cvec via cap_mock!)
        st, _, dir_cap = _post_json(
            f"{base}/api/runs/cap_mock/direction",
            {"label": "y", "folds": 4, "boot": 40, "sync": True},
        )
        assert st == 200 and Path(dir_cap["cvec_path"]).is_file()

        st, _, contrast_job = _post_json(
            f"{base}/api/contrast",
            {
                "text": "The box sits quietly",
                "context_a": "Safe quiet storage room.",
                "context_b": "Locked vault danger check.",
                "suffix": " Next step:",
                "transplant": True,
            },
        )
        assert st == 202
        contrast_done = _wait_job(base, contrast_job)
        assert contrast_done["status"] == "done" and contrast_done["result"]["transplant_enabled"] is True

        st, _, steer_job = _post_json(
            f"{base}/api/steer",
            {
                "cvec_path": dir_cap["cvec_path"],
                "prompt": "The capital of France is",
                "strengths": [0.0, 1.5],
                "max_tokens": 4,
            },
        )
        assert st == 202
        steer_done = _wait_job(base, steer_job)
        assert steer_done["status"] == "done" and len(steer_done["result"]["by_strength"]) == 2

        # 9. Prompt Inspector SSE stream + cached lens + direct prompt lens + KV
        st_sse, hdr_sse, raw_sse = _req(
            f"{base}/api/inspect/stream",
            method="POST",
            body={"prompt": "The capital of France is", "system_prompt": "Be concise.", "max_tokens": 4},
        )
        assert st_sse == 200 and hdr_sse["Content-Type"].startswith("text/event-stream")
        sse_events = _parse_sse(raw_sse)
        evt_names = [e[0] for e in sse_events]
        assert evt_names[0] == "prompt" and "token" in evt_names and evt_names[-1] == "done"
        session_id = sse_events[-1][1]["session_id"]
        assert any(d.get("is_generated") is False for en, d in sse_events if en == "token")
        assert any(d.get("is_generated") is True for en, d in sse_events if en == "token")

        # Lazy lens from RAM cache via POST and GET
        _, _, lens_cached = _post_json(
            f"{base}/api/inspect/lens",
            {"session_id": session_id, "token_index": 0, "top_k": 3},
        )
        assert lens_cached["session_id"] == session_id and len(lens_cached["layers"]) == 4
        _, _, lens_get = _get_json(f"{base}/api/inspect/lens?session_id={session_id}&token_index=-1&top_k=3")
        assert lens_get["is_generated"] is True and len(lens_get["k_norm_by_layer"]) == 4

        # Direct prompt lens + KV
        _, _, lens_direct = _post_json(
            f"{base}/api/inspect/lens",
            {"prompt": "Hello world", "token_index": -1, "top_k": 3},
        )
        assert lens_direct["final_top1_matches_logits"] is True
        _, _, kv_doc = _post_json(f"{base}/api/inspect/kv", {"prompt": "Hello world today"})
        assert kv_doc["n_tokens"] >= 3 and kv_doc["cache_bytes"] > 0

        # 10. Jobs list + error paths
        _, _, jobs_list = _get_json(f"{base}/api/jobs")
        assert len(jobs_list["jobs"]) >= 6

        for bad_path, expected_code in (
            ("/api/runs/nope/reports", 404),
            ("/api/runs/run_a/reports/..%2Fx", 400),
            ("/api/jobs/unknown", 404),
            ("/api/unknown/route", 404),
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _get_json(f"{base}{bad_path}")
            assert exc_info.value.code == expected_code, bad_path

        # Unload model cleanly
        st, _, unl = _post_json(f"{base}/api/model/unload", {})
        assert st == 200 and unl["model"] is None
    finally:
        srv.workspace.close()
        srv.shutdown()
        srv.server_close()


def test_http_demo_mode_blocks_mutating_routes(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    cli_main(["synthetic", "--out", str(runs_dir / "syn"), "--groups", "6"])

    srv = make_server(str(runs_dir), port=0, demo=True)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        _, _, health = _get_json(f"{base}/api/health")
        assert health["mode"] == "demo"

        _, _, runs_list = _get_json(f"{base}/api/runs")
        assert len(runs_list["runs"]) == 1

        for path, body in (
            ("/api/model/load", {"path": "mock"}),
            ("/api/model/unload", {}),
            ("/api/model/doctor", {}),
            ("/api/runs/syn/probe", {"label": "secret"}),
            ("/api/contrast", {"text": "a", "context_a": "b", "context_b": "c"}),
            ("/api/inspect/stream", {"prompt": "hi"}),
            ("/api/inspect/lens", {"prompt": "hi"}),
            ("/api/inspect/kv", {"prompt": "hi"}),
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _post_json(f"{base}{path}", body)
            assert exc_info.value.code == 400, path
    finally:
        srv.workspace.close()
        srv.shutdown()
        srv.server_close()
