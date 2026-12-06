from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from umbra.serve import BadRequest, WorkspaceV2
from umbra.view.lens import logit_lens


def test_logit_lens_track_ids_give_exact_softmax_probs_at_every_layer() -> None:
    rng = np.random.default_rng(0)
    resid = rng.standard_normal((4, 8)).astype(np.float32)
    W = rng.standard_normal((50, 8)).astype(np.float32)
    doc = logit_lens(resid, W, top_k=3, vocab_chunk=7, track_ids=[5, 49])
    z = resid.astype(np.float64) @ W.T.astype(np.float64)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    assert [t["token_id"] for t in doc["track"]] == [5, 49]
    for t in doc["track"]:
        np.testing.assert_allclose(t["probs"], p[:, t["token_id"]], rtol=1e-5, atol=1e-9)
        assert len(t["ranks_top_k"]) == 4
    # A tracked token that is top-1 at a layer has rank 1 there.
    top1 = int(np.argmax(z[2]))
    doc2 = logit_lens(resid, W, top_k=3, track_ids=[top1])
    assert doc2["track"][0]["ranks_top_k"][2] == 1
    assert "track" not in logit_lens(resid, W, top_k=3)
    with pytest.raises(ValueError):
        logit_lens(resid, W, track_ids=[50])


def test_run_lens_tracks_texts_and_ids_on_a_session(tmp_path: Path) -> None:
    ws = WorkspaceV2(tmp_path / "runs")
    try:
        ws.load_model("mock")
        sess = ws.stream_inspect(prompt="Hello world", max_tokens=2, emit=lambda _e, _d: None)
        sid = sess["session_id"]
        doc = ws.run_lens(session_id=sid, token_index=1, track=["world"], track_ids=[3])
        assert [t["token_id"] for t in doc["track"]][0] == 3
        assert len(doc["track"]) == 2
        assert all(len(t["probs"]) == len(doc["layers"]) for t in doc["track"])
        assert ws.run_lens(session_id=sid, token_index=1)["track"] == []
        with pytest.raises(BadRequest):
            ws.run_lens(session_id=sid, token_index=1, track="world")  # type: ignore[arg-type]
        with pytest.raises(BadRequest):
            ws.run_lens(session_id=sid, token_index=1, track=[""])
    finally:
        ws.unload_model()
