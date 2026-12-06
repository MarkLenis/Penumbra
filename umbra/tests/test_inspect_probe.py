from __future__ import annotations

from pathlib import Path

import pytest

from umbra.serve import NotFound, WorkspaceV2


def test_inspect_probe_scores_every_token_with_the_newest_probe_of_the_loaded_model(tmp_path: Path) -> None:
    ws = WorkspaceV2(tmp_path / "runs")
    try:
        ws.load_model("mock")
        prompts = [{"text": f"statement number {i} is {'true' if i % 2 else 'false'}", "y": i % 2, "group": f"g{i // 2}"} for i in range(16)]
        ws.run_capture(out_name="cap", prompts=prompts, points=["resid"], at="last", label_col="y", group_col="group")
        sess = ws.stream_inspect(prompt="Hello world", max_tokens=2, emit=lambda _e, _d: None)
        sid = sess["session_id"]
        with pytest.raises(NotFound):
            ws.inspect_probe(session_id=sid)

        ws.run_probe("cap", "y", preset="quick", boot=20, perms=10, folds=4)
        doc = ws.inspect_probe(session_id=sid)
        assert doc["run"] == "cap" and doc["label"] == "y" and doc["n_records"] == 16
        assert len(doc["scores"]) == len(ws._get_session(sid)["token_ids"])
        assert all(isinstance(x, float) for x in doc["scores"])
    finally:
        ws.unload_model()
