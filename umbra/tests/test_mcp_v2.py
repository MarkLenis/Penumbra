"""Tests for the Umbra v2 MCP stdio server (``umbra.serve.mcp``) covering all 14 tools and resilience."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np

from umbra.serve import WorkspaceV2, mcp


def _rpc(ws: WorkspaceV2, *messages: dict) -> list[dict]:
    stdin = io.StringIO("".join(json.dumps(m) + "\n" for m in messages))
    stdout = io.StringIO()
    mcp.serve(ws, stdin, stdout)
    return [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]


def _tool_call(ws: WorkspaceV2, name: str, arguments: dict | None = None, *, mid: int = 1) -> tuple[bool, dict]:
    [reply] = _rpc(
        ws,
        {
            "jsonrpc": "2.0",
            "id": mid,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        },
    )
    res = reply["result"]
    payload = json.loads(res["content"][0]["text"])
    return bool(res["isError"]), payload


def test_mcp_v2_protocol_and_all_14_tools(tmp_path: Path, capsys, monkeypatch):
    runs_dir = tmp_path / "runs"
    ws = WorkspaceV2(runs_dir)

    try:
        # 1. Protocol handshake, ping, notifications, batch, error codes, and tool inventory (14 tools)
        init, ping, tools_reply, missing_method = _rpc(
            ws,
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 4, "method": "no/such/method"},
        )
        assert init["result"]["protocolVersion"] == "2025-06-18"
        assert "not_checked" in init["result"]["instructions"]
        assert "mafioso" not in init["result"]["instructions"].lower()
        assert ping["result"] == {}
        tools_by_name = {t["name"]: t for t in tools_reply["result"]["tools"]}
        assert set(tools_by_name) == {
            "list_runs",
            "doctor",
            "capture",
            "import",
            "probe",
            "score",
            "erase",
            "compare",
            "direction",
            "steer",
            "lens",
            "kv_summary",
            "contrast",
            "read_report",
        }
        assert tools_by_name["contrast"]["annotations"]["readOnlyHint"] is False
        assert missing_method["error"]["code"] == -32601

        # Parse error, invalid request, and non-dict params (-32602)
        bad_out = io.StringIO()
        mcp.serve(
            ws,
            io.StringIO(
                "{not json\n"
                '{"jsonrpc":"1.0"}\n'
                '{"jsonrpc":"2.0","id":10,"method":"tools/call","params":["bad"]}\n'
                '{"jsonrpc":"2.0","id":11,"method":"ping"}\n'
            ),
            bad_out,
        )
        r_parse, r_inv, r_params, r_alive = [json.loads(x) for x in bad_out.getvalue().splitlines()]
        assert r_parse["error"]["code"] == -32700
        assert r_inv["error"]["code"] == -32600
        assert r_params["error"]["code"] == -32602 and r_params["id"] == 10
        assert r_alive["result"] == {} and r_alive["id"] == 11

        # 2. Tool: doctor
        is_err, doc_res = _tool_call(ws, "doctor", {"model": "mock", "seed": 0})
        assert not is_err
        assert doc_res["summary"]["ok"] is True
        assert doc_res["summary"]["passed"] == 6

        # 3. Prepare synthetic prompts CSV & run Tool: capture
        prompts_csv = tmp_path / "prompts.csv"
        with open(prompts_csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=["id", "group", "y", "text"])
            wr.writeheader()
            for i in range(40):
                wr.writerow(
                    {
                        "id": f"p{i}",
                        "group": f"g{i // 4}",
                        "y": int(i % 2),
                        "text": f"sample prompt {i}",
                    }
                )

        is_err, cap_res = _tool_call(
            ws,
            "capture",
            {
                "out_name": "cap_a",
                "prompts_path": str(prompts_csv),
                "model": "mock",
                "points": ["resid"],
                "at": "last",
                "text_col": "text",
                "label_col": "y",
                "group_col": "group",
            },
        )
        assert not is_err
        assert cap_res["run"]["run"] == "cap_a"
        assert cap_res["run"]["n_records"] == 40

        # Create a second aligned run via import for compare
        rng = np.random.default_rng(7)
        n_records = 40
        X_a = rng.normal(0.0, 1.0, (n_records, 4, 16)).astype(np.float32)
        w = rng.normal(0.0, 1.0, 16).astype(np.float32)
        w /= np.linalg.norm(w)
        for i in range(n_records):
            if i % 2 == 1:
                X_a[i, 2] += 3.0 * w
                X_a[i, 3] += 3.0 * w
        X_b = X_a + rng.normal(0.0, 0.15, X_a.shape).astype(np.float32)
        npz_a = tmp_path / "run_a.npz"
        npz_b = tmp_path / "run_b.npz"
        np.savez(npz_a, **{"resid.last": X_a})
        np.savez(npz_b, **{"resid.last": X_b})
        is_err, imp_a = _tool_call(
            ws,
            "import",
            {
                "tensors_path": str(npz_a),
                "labels_path": str(prompts_csv),
                "id_col": "id",
                "group_col": "group",
                "text_col": "text",
                "out_name": "run_a",
            },
        )
        assert not is_err and imp_a["run"]["run"] == "run_a"
        # Duplicate import without overwrite=True returns isError=True
        is_err_dup, dup_body = _tool_call(
            ws,
            "import",
            {"tensors_path": str(npz_a), "labels_path": str(prompts_csv), "out_name": "run_a"},
        )
        assert is_err_dup is True and "already exists" in dup_body["error"]

        ws.run_import(tensors_path=npz_b, labels_path=prompts_csv, id_col="id", group_col="group", text_col="text", out_name="run_b")

        # 4. Tool: list_runs
        is_err, list_res = _tool_call(ws, "list_runs")
        assert not is_err
        assert {r["run"] for r in list_res["runs"]} == {"cap_a", "run_a", "run_b"}

        # 5. Tool: probe & score
        is_err, probe_res = _tool_call(
            ws,
            "probe",
            {"run": "run_a", "label": "y", "preset": "quick", "folds": 5, "boot": 80, "perms": 40},
        )
        assert not is_err
        assert probe_res["summary"]["headline"]["status"] == "reads"
        assert "probe_y" in probe_res["reports"]

        is_err, score_res = _tool_call(
            ws,
            "score",
            {"run": "run_a", "label": "y", "folds": 4, "boot": 40},
        )
        assert not is_err
        assert score_res["summary"]["what"] == "score"
        assert sum(score_res["summary"]["counts"].values()) == n_records
        assert "score_y" in score_res["reports"]

        # 6. Tool: erase
        is_err, erase_res = _tool_call(
            ws,
            "erase",
            {"run": "run_a", "label": "y", "method": "leace", "reps": 2, "folds": 4, "boot": 40},
        )
        assert not is_err
        assert erase_res["summary"]["mask"]["mask"] == "leace"
        assert "erase_leace_y" in erase_res["reports"]

        # 7. Tool: compare
        is_err, cmp_res = _tool_call(
            ws,
            "compare",
            {"run_a": "run_a", "run_b": "run_b", "label": "y", "folds": 4, "boot": 40},
        )
        assert not is_err
        assert cmp_res["summary"]["summary"]["mean_cosine"] > 0.9
        assert "compare_run_a_vs_run_b" in cmp_res["reports"]

        # 8. Tool: direction + Tool: steer (using cap_a's 32-dim cvec matching MockBackend)
        is_err, dir_res = _tool_call(
            ws,
            "direction",
            {"run": "run_a", "label": "y", "folds": 4, "boot": 40},
        )
        assert not is_err
        assert Path(dir_res["summary"]["cvec_path"]).is_file()
        assert "direction_y" in dir_res["reports"]

        is_err, dir_cap = _tool_call(
            ws,
            "direction",
            {"run": "cap_a", "label": "y", "folds": 4, "boot": 40},
        )
        assert not is_err
        is_err, steer_res = _tool_call(
            ws,
            "steer",
            {
                "cvec_path": dir_cap["summary"]["cvec_path"],
                "prompt": "The capital of France is",
                "strengths": [0.0, 1.5],
                "max_tokens": 4,
            },
        )
        assert not is_err
        assert len(steer_res["summary"]["by_strength"]) == 2

        # 9. Tool: lens
        is_err, lens_res = _tool_call(
            ws,
            "lens",
            {"prompt": "The capital of France is", "token_index": -1, "top_k": 3},
        )
        assert not is_err
        assert lens_res["summary"]["what"] == "lens"
        assert len(lens_res["summary"]["layers"]) == 4
        assert "track" not in lens_res["summary"]
        # The lens with a word followed through the layers (the demo's " Tokyo" under " Moscow")
        is_err, lens_tr = _tool_call(ws, "lens", {"prompt": "The capital of France is", "track": ["world"]})
        assert not is_err
        assert len(lens_tr["summary"]["track"]) == 1 and len(lens_tr["summary"]["track"][0]["probs"]) == 4

        # 10. Tool: kv_summary
        is_err, kv_res = _tool_call(
            ws,
            "kv_summary",
            {"prompt": "The capital of France is Paris"},
        )
        assert not is_err
        assert kv_res["summary"]["n_tokens"] >= 4
        assert kv_res["summary"]["cache_bytes"] > 0

        # 11. Tool: contrast
        is_err, contrast_res = _tool_call(
            ws,
            "contrast",
            {
                "text": "The box sits quietly",
                "context_a": "Safe quiet storage room.",
                "context_b": "Locked vault danger check.",
                "transplant": True,
            },
        )
        assert not is_err
        assert contrast_res["summary"]["identical_tokenization"] is True
        assert contrast_res["summary"]["transplant_enabled"] is True

        # 12. Tool: read_report
        is_err, rep_res = _tool_call(ws, "read_report", {"run": "run_a", "name": "probe_y"})
        assert not is_err
        assert rep_res["what"] == "probe" and rep_res["label"] == "y"

        # 13. Error cases return isError=True cleanly (including unexpected ModuleNotFoundError in doctor)
        for bad_tool, bad_args in (
            ("read_report", {"run": "run_a", "name": "missing_report"}),
            ("read_report", {"run": "../etc", "name": "probe_y"}),
            ("probe", {"run": "missing_run", "label": "y"}),
            ("nonexistent_tool", {}),
        ):
            err_flag, err_body = _tool_call(ws, bad_tool, bad_args)
            assert err_flag is True and "error" in err_body

        def _missing_llama(**_kw):
            raise ModuleNotFoundError("No module named 'llama_cpp'")

        monkeypatch.setattr(ws, "run_doctor", _missing_llama)
        err_flag, err_body = _tool_call(ws, "doctor", {"model": "mock"})
        assert err_flag is True and "ModuleNotFoundError" in err_body["error"]

        # Unexpected exception inside handle() returns -32603 and keeps serve() alive
        orig_handle = mcp.handle

        def _boom(_ws, msg, **kw):
            if isinstance(msg, dict) and msg.get("id") == 90:
                raise RuntimeError("boom in handle")
            return orig_handle(_ws, msg, **kw)

        monkeypatch.setattr(mcp, "handle", _boom)
        r_err, r_ok = _rpc(
            ws,
            {"jsonrpc": "2.0", "id": 90, "method": "ping"},
            {"jsonrpc": "2.0", "id": 91, "method": "ping"},
        )
        assert r_err["error"]["code"] == -32603 and r_err["id"] == 90
        assert r_ok["result"] == {} and r_ok["id"] == 91

        # Stdout stays completely clean (protocol output goes only to provided stdout handle)
        assert capsys.readouterr().out == ""
    finally:
        ws.close()
