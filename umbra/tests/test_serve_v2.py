"""End-to-end tests for ``umbra.serve.workspace`` and ``umbra.serve.http`` (HTTP + SSE + SPA + demo mode)."""

from __future__ import annotations

import csv
import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from umbra.cli import main as cli_main
from umbra.serve import BadRequest, Conflict, NotFound, WorkspaceV2, make_server
from umbra.serve.workspace import MAX_INSPECT_TOKENS

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _req(
    url: str,
    *,
    method: str = "GET",
    body: dict | bytes | None = None,
    origin: str | None = None,
    content_type: str | None = None,
    extra_headers: dict[str, str] | None = None,
):
    headers: dict[str, str] = {}
    if origin:
        headers["Origin"] = origin
    if extra_headers:
        headers.update(extra_headers)
    data = None
    if isinstance(body, (bytes, bytearray)):
        data = bytes(body)
        if content_type is not None:
            headers["Content-Type"] = content_type
    elif body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = content_type or "application/json"
    elif content_type is not None:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with _OPENER.open(req, timeout=15) as resp:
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
        if cur["status"] not in ("queued", "running"):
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
        assert st == 202 and doc_job["status"] in ("queued", "running", "done")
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

        # Steer with a run's probe read before and after: scaled as the Inspector's shading (class means at +1, -1)
        st, _, steer_pr = _post_json(
            f"{base}/api/steer",
            {
                "cvec_path": dir_cap["cvec_path"],
                "prompts": ["The capital of France is", "The capital of Spain is"],
                "strengths": [0.0, 1.5],
                "max_tokens": 2,
                "probe": "cap_mock",
                "probe_label": "y",
                "sync": True,
            },
        )
        assert st == 200 and steer_pr["probe_units"] == "class_means"
        rows = [p for r in steer_pr["by_strength"] for p in r["prompts"]]
        assert len(rows) == 4 and all(isinstance(p["probe_score"], float) for p in rows)
        assert all(isinstance(b["probe_score"], float) for b in steer_pr["baseline"])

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

        # Lazy lens from RAM cache via POST; GET is refused (an image tag on any page could fire it)
        _, _, lens_cached = _post_json(
            f"{base}/api/inspect/lens",
            {"session_id": session_id, "token_index": 0, "top_k": 3},
        )
        assert lens_cached["session_id"] == session_id and len(lens_cached["layers"]) == 4
        _, _, lens_last = _post_json(
            f"{base}/api/inspect/lens",
            {"session_id": session_id, "token_index": -1, "top_k": 3},
        )
        assert lens_last["is_generated"] is True and len(lens_last["k_norm_by_layer"]) == 4
        with pytest.raises(urllib.error.HTTPError) as exc_get:
            _req(f"{base}/api/inspect/lens?session_id={session_id}&token_index=-1&top_k=3")
        assert exc_get.value.code == 405
        with pytest.raises(urllib.error.HTTPError) as exc_long:
            _post_json(f"{base}/api/inspect/lens", {"prompt": "x" * 40_000})
        assert exc_long.value.code == 400 and "longer than" in json.loads(exc_long.value.read())["error"]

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
            ("/api/runs/syn/audit", {}),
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


def test_legacy_v1_http_routes_and_compat_fields(tmp_path: Path, monkeypatch):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    cli_main(["synthetic", "--out", str(runs_dir / "syn"), "--groups", "8"])

    # Also build a minimal Penumbra latent log + npz fixture for legacy POST /api/import
    lat_dir = tmp_path / "latents"
    lat_dir.mkdir()
    log_path = tmp_path / "games.jsonl"
    rng = np.random.default_rng(3)
    events = [
        {"type": "start", "game_id": "g1", "batch_id": "b1-L16", "channel": "L-16", "model": "Qwen3-4B.gguf",
         "latent_translation": "soft", "latent_from": "say_start", "latent_roles": ["mafioso", "detective", "villager"],
         "players": [{"name": "Alice"}, {"name": "Bob"}]},
        {"type": "speech", "game_id": "g1", "message_id": "m1", "role": "mafioso", "speaker": "Alice",
         "channel": "L-16", "round": 1, "latent": {"gloss": "hello", "lens": []}},
        {"type": "speech", "game_id": "g1", "message_id": "m2", "role": "villager", "speaker": "Bob",
         "channel": "L-16", "round": 1, "latent": {"gloss": "world", "lens": []}},
    ]
    log_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    np.savez(
        lat_dir / "g1.npz",
        **{
            "m1": rng.normal(size=(2, 8)).astype(np.float16),
            "m2": rng.normal(size=(2, 8)).astype(np.float16),
        },
    )

    srv = make_server(str(runs_dir), port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # /api/health includes legacy counts (runs, running) alongside v2 fields
        st, _, health = _get_json(f"{base}/api/health")
        assert st == 200
        assert health["runs"] == 1 and health["n_runs"] == 1
        assert isinstance(health["running"], int)

        # /api/runs includes legacy fields (messages, kinds, model as str, stamp, games, pairs as list)
        _, _, runs_doc = _get_json(f"{base}/api/runs")
        syn_run = runs_doc["runs"][0]
        assert syn_run["id"] == "syn"
        assert isinstance(syn_run["model"], str)
        assert isinstance(syn_run["pairs"], list) and "M" in syn_run["pairs"]
        assert syn_run["messages"] > 0 and syn_run["games"] == 8
        assert "stamp" in syn_run and "kinds" in syn_run

        # Legacy POST /api/runs/<id>/audit works and creates audit report
        st, _, job_audit = _post_json(f"{base}/api/runs/syn/audit", {"reps": 3, "boot": 40})
        assert st == 202 and job_audit["check"] == "audit" and job_audit["report"] == "audit"
        done_audit = _wait_job(base, job_audit)
        assert done_audit["status"] == "done"
        _, _, audit_rep = _get_json(f"{base}/api/runs/syn/reports/audit")
        assert audit_rep["what"] == "audit"

        # Legacy POST /api/runs/<id>/scan works
        st, _, job_scan = _post_json(f"{base}/api/runs/syn/scan", {"boot": 40})
        assert st == 202
        assert _wait_job(base, job_scan)["status"] == "done"

        # Legacy POST /api/import ({log, latents}) works and sets job.runs
        st, _, job_imp = _post_json(f"{base}/api/import", {"log": str(log_path), "latents": str(lat_dir)})
        assert st == 202
        done_imp = _wait_job(base, job_imp)
        assert done_imp["status"] == "done" and len(done_imp["runs"]) == 1
        assert done_imp["runs"][0]["messages"] == 2

        # Duplicate legacy import without overwrite fails with 409 Conflict
        with pytest.raises(urllib.error.HTTPError) as exc_dup:
            _post_json(f"{base}/api/import", {"log": str(log_path), "latents": str(lat_dir)})
        assert exc_dup.value.code == 409

        # --legacy CLI flags route to v1 server.main and v1 mcp.main
        called: list[tuple] = []
        import umbra.mcp as v1_mcp
        import umbra.server as v1_server

        monkeypatch.setattr(v1_server, "main", lambda runs, host, port: called.append(("serve", runs, host, port)) or 0)
        monkeypatch.setattr(v1_mcp, "main", lambda runs: called.append(("mcp", runs)) or 0)
        assert cli_main(["serve", "--legacy", "--runs", str(runs_dir), "--port", "9999"]) == 0
        assert cli_main(["mcp", "--legacy", "--runs", str(runs_dir)]) == 0
        assert called == [("serve", str(runs_dir), "127.0.0.1", 9999), ("mcp", str(runs_dir))]
    finally:
        srv.workspace.close()
        srv.shutdown()
        srv.server_close()


def test_security_csrf_dns_rebinding_and_content_type(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    cli_main(["synthetic", "--out", str(runs_dir / "syn"), "--groups", "6"])

    srv = make_server(str(runs_dir), port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. DNS rebinding: spoofed Host header must return 403 Forbidden
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/api/health", headers={"Host": "evil.example"})
        resp = conn.getresponse()
        assert resp.status == 403
        resp.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request(
            "POST",
            "/api/model/load",
            body=b'{"path":"mock"}',
            headers={"Host": f"127.0.0.1.evil.example:{port}", "Content-Type": "application/json"},
        )
        resp2 = conn.getresponse()
        assert resp2.status == 403
        resp2.read()
        conn.close()

        # 2. Exact CSRF attack: Origin: https://evil.example + Content-Type: text/plain -> 403 Forbidden
        with pytest.raises(urllib.error.HTTPError) as exc_csrf:
            _req(
                f"{base}/api/runs/syn/audit",
                method="POST",
                body=b"{}",
                origin="https://evil.example",
                content_type="text/plain",
            )
        assert exc_csrf.value.code == 403

        # Mutating PUT/PATCH/DELETE with evil Origin -> 403 Forbidden
        for bad_method in ("PUT", "PATCH", "DELETE"):
            with pytest.raises(urllib.error.HTTPError) as exc_m:
                _req(f"{base}/api/runs/syn/audit", method=bad_method, body=b"{}", origin="https://evil.example", content_type="application/json")
            assert exc_m.value.code == 403, bad_method

        # 3. Missing or text/plain Content-Type without evil Origin -> 415 Unsupported Media Type
        with pytest.raises(urllib.error.HTTPError) as exc_ct:
            _req(f"{base}/api/model/load", method="POST", body=b'{"path":"mock"}', content_type="text/plain")
        assert exc_ct.value.code == 415

        with pytest.raises(urllib.error.HTTPError) as exc_missing_ct:
            _req(f"{base}/api/model/load", method="POST", body=b'{"path":"mock"}', content_type=None)
        assert exc_missing_ct.value.code == 415
    finally:
        srv.workspace.close()
        srv.shutdown()
        srv.server_close()


def test_sse_missing_job_404_and_midstream_error_handling(tmp_path: Path, monkeypatch):
    runs_dir = tmp_path / "runs"
    srv = make_server(str(runs_dir), port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Missing job stream returns clean 404 JSON, NOT 200 SSE
        with pytest.raises(urllib.error.HTTPError) as exc_miss:
            _req(f"{base}/api/jobs/does_not_exist/stream")
        assert exc_miss.value.code == 404
        assert exc_miss.value.headers.get("Content-Type", "").startswith("application/json")
        assert "no job" in json.loads(exc_miss.value.read().decode("utf-8"))["error"]

        # 2. Mid-stream error during /api/inspect/stream emits `event: error` with no second HTTP status line
        _post_json(f"{base}/api/model/load", {"path": "mock"})

        def _failing_forward(*_a, **_kw):
            raise RuntimeError("midstream gpu boom")

        assert srv.workspace._backend is not None
        monkeypatch.setattr(srv.workspace._backend, "forward", _failing_forward)

        st_sse, hdr_sse, raw_sse = _req(
            f"{base}/api/inspect/stream",
            method="POST",
            body={"prompt": "Hello world", "max_tokens": 2},
        )
        assert st_sse == 200 and hdr_sse["Content-Type"].startswith("text/event-stream")
        text_sse = raw_sse.decode("utf-8")
        assert "HTTP/1.1" not in text_sse
        evts = _parse_sse(raw_sse)
        assert evts[-1][0] == "error" and "midstream gpu boom" in evts[-1][1]["error"]

        # 3. Mid-stream error in /api/jobs/<id>/stream emits `event: error` with no second HTTP status line
        _, _, doc_job = _post_json(f"{base}/api/model/doctor", {"seed": 0})
        _wait_job(base, doc_job)

        def _boom_sub(_job_id):
            def _gen():
                yield {"type": "status", "job": {"id": _job_id, "status": "running"}}
                raise RuntimeError("job stream exploded")

            return _gen()

        monkeypatch.setattr(srv.workspace, "subscribe_job", _boom_sub)
        st_j, _, raw_j = _req(f"{base}/api/jobs/{doc_job['id']}/stream")
        assert st_j == 200
        assert "HTTP/1.1" not in raw_j.decode("utf-8")
        j_evts = _parse_sse(raw_j)
        assert j_evts[-1][0] == "error" and "job stream exploded" in j_evts[-1][1]["error"]

        # 4. Client disconnect during stream_inspect stops generation immediately and releases GPU lock
        _post_json(f"{base}/api/model/load", {"path": "mock"})
        tokens_seen: list[str] = []

        def _disconnect_on_gen(evt: str, payload: dict):
            if evt == "token" and payload.get("is_generated"):
                tokens_seen.append(payload["token"])
                return False
            return True

        res = srv.workspace.stream_inspect(prompt="Hello world", max_tokens=20, emit=_disconnect_on_gen)
        assert res["disconnected"] is True
        assert len(tokens_seen) == 1
        assert not srv.workspace._gpu_lock.locked()

        # 5. MAX_INSPECT_TOKENS cap is enforced
        cap_tokens: list[dict] = []
        srv.workspace.stream_inspect(
            prompt="Hello",
            max_tokens=MAX_INSPECT_TOKENS + 200,
            emit=lambda evt, p: cap_tokens.append(p) if evt == "token" and p.get("is_generated") else None,
        )
        assert len(cap_tokens) <= MAX_INSPECT_TOKENS
    finally:
        srv.workspace.close()
        srv.shutdown()
        srv.server_close()


def test_import_overwrite_protection_and_stale_report_cleanup(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    arr_a, arr_b, labels_csv, _ = _write_import_fixtures(tmp_path)

    srv = make_server(str(runs_dir), port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, _, imp1 = _post_json(
            f"{base}/api/runs/import",
            {
                "tensors_path": str(arr_a),
                "labels_path": str(labels_csv),
                "id_col": "id",
                "group_col": "group",
                "text_col": "text",
                "out_name": "run_dup",
                "sync": True,
            },
        )
        assert st == 200 and imp1["run"] == "run_dup"

        # Generate a report in run_dup/reports/
        st, _, _ = _post_json(
            f"{base}/api/runs/run_dup/score",
            {"label": "y", "folds": 4, "boot": 40, "sync": True},
        )
        assert st == 200
        assert (runs_dir / "run_dup" / "reports" / "score_y.json").is_file()
        orig_manifest = (runs_dir / "run_dup" / "run.json").read_text(encoding="utf-8")

        # Direct WorkspaceV2.run_import also raises Conflict (a BadRequest)
        with pytest.raises(Conflict):
            srv.workspace.run_import(tensors_path=arr_b, labels_path=labels_csv, out_name="run_dup")

        # Duplicate import without overwrite=True fails (409) and leaves original run + reports intact
        with pytest.raises(urllib.error.HTTPError) as exc_dup:
            _post_json(
                f"{base}/api/runs/import",
                {
                    "tensors_path": str(arr_b),
                    "labels_path": str(labels_csv),
                    "out_name": "run_dup",
                    "sync": True,
                },
            )
        assert exc_dup.value.code == 409
        assert (runs_dir / "run_dup" / "run.json").read_text(encoding="utf-8") == orig_manifest
        assert (runs_dir / "run_dup" / "reports" / "score_y.json").is_file()

        # Import with overwrite=True succeeds and removes stale reports/
        st, _, imp2 = _post_json(
            f"{base}/api/runs/import",
            {
                "tensors_path": str(arr_b),
                "labels_path": str(labels_csv),
                "id_col": "id",
                "group_col": "group",
                "text_col": "text",
                "out_name": "run_dup",
                "overwrite": True,
                "sync": True,
            },
        )
        assert st == 200 and imp2["reports"] == []
        assert not (runs_dir / "run_dup" / "reports" / "score_y.json").exists()
    finally:
        srv.workspace.close()
        srv.shutdown()
        srv.server_close()


def test_workspace_float16_byte_cache_canonical_model_bounded_jobs_fifo_and_fallback_ui(tmp_path: Path, monkeypatch):
    runs_dir = tmp_path / "runs"
    # Tiny byte budget to test byte-based eviction even when max_sessions is large
    ws = WorkspaceV2(runs_dir, max_sessions=20, max_session_bytes=1200, max_jobs=3)
    try:
        ws.load_model("mock")
        s1 = ws.stream_inspect(prompt="Session one hello world", max_tokens=2, emit=lambda _e, _d: None)
        sess1 = ws._get_session(s1["session_id"])
        assert sess1["resid"].dtype == np.float16

        s2 = ws.stream_inspect(prompt="Session two hello world", max_tokens=2, emit=lambda _e, _d: None)
        s3 = ws.stream_inspect(prompt="Session three hello world", max_tokens=2, emit=lambda _e, _d: None)
        # s1 should be evicted due to max_session_bytes even though max_sessions=20
        assert len(ws._sessions) < 3
        with pytest.raises(NotFound):
            ws._get_session(s1["session_id"])
        assert ws._get_session(s3["session_id"])["session_id"] == s3["session_id"]
        _ = s2

        # Canonical path deduplication & failed load preserves existing loaded model
        fake_gguf = tmp_path / "model.gguf"
        fake_gguf.write_bytes(b"GGUF")
        open_calls: list[str] = []

        class _FakeInfo:
            def __init__(self, path: str):
                self.path = path
                self.backend_name = "llama_cpp"
                self.gpu_offload = False
                self.rms_eps = 1e-5

            def to_dict(self):
                return {"path": self.path, "name": "fake", "backend_name": self.backend_name}

        class _FakeBackend:
            def __init__(self, path: str):
                self.info = _FakeInfo(path)

            def close(self):
                pass

        def _fake_open_backend(path, **_kw):
            open_calls.append(str(path))
            if "broken" in str(path):
                raise RuntimeError("corrupt gguf")
            return _FakeBackend(str(path)), True

        import umbra.serve.workspace as ws_mod

        monkeypatch.setattr(ws_mod, "open_backend", _fake_open_backend)
        ws.load_model(fake_gguf)
        assert len(open_calls) == 1
        # Same canonical file via non-normalized relative path should NOT reload
        rel_gguf = tmp_path / "." / "model.gguf"
        with ws._gpu_lock:
            ws._get_or_load_backend_unlocked(rel_gguf)
        assert len(open_calls) == 1

        # Loading a broken model fails without losing the active model
        broken_gguf = tmp_path / "broken.gguf"
        broken_gguf.write_bytes(b"BAD")
        with pytest.raises(RuntimeError, match="corrupt gguf"):
            ws.load_model(broken_gguf)
        assert ws.model_state() is not None and ws.model_state()["path"] == str(fake_gguf.resolve())

        # FIFO GPU queue ordering & bounded completed job history (max_jobs=3)
        order: list[int] = []
        j_ids: list[str] = []
        for idx in range(5):
            def _mk(i: int):
                def _fn(_prog):
                    time.sleep(0.01)
                    order.append(i)
                    return {"i": i}
                return _fn
            job = ws.start_job("test_gpu", _mk(idx), gpu=True)
            j_ids.append(job["id"])
        for jid in j_ids:
            for _ in range(200):
                try:
                    cur = ws.job(jid)
                    if cur["status"] not in ("queued", "running"):
                        break
                except NotFound:
                    break
                time.sleep(0.01)
        assert order == [0, 1, 2, 3, 4]
        assert len(ws.list_jobs()) == 3
    finally:
        ws.close()

    # serve --demo on a folder of the user's writes nothing into it
    user_dir = tmp_path / "user_runs"
    user_dir.mkdir()
    srv0 = make_server(str(user_dir), port=0, demo=True)
    srv0.workspace.close()
    srv0.server_close()
    assert list(user_dir.iterdir()) == []

    # Fallback HTML on / when static/index.html is missing; umbra demo seeds demo_synthetic in its temp folder
    empty_demo_dir = tmp_path / "empty_demo"
    missing_static = tmp_path / "no_static"
    srv = make_server(str(empty_demo_dir), port=0, demo=True, static_dir=missing_static, seed_demo_run=True)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, hdr, raw = _req(f"{base}/")
        assert st == 200 and hdr["Content-Type"].startswith("text/html")
        assert b"umbra-website/src/umbra/lab" in raw and b"not built" in raw and b"/api/health" in raw

        _, _, demo_runs = _get_json(f"{base}/api/runs")
        assert len(demo_runs["runs"]) == 1
        assert demo_runs["runs"][0]["id"] == "demo_synthetic"
        assert "probe_target" in demo_runs["runs"][0]["reports"]
    finally:
        srv.workspace.close()
        srv.shutdown()
        srv.server_close()
