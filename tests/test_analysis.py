"""The analysis reports on a scripted game: insights.py on a console that cannot encode the lens tokens (#48)."""
import io
import json
import sys

from penumbra.analysis import insights


def test_insights_survives_a_cp1252_pipe(mock_game, tmp_path, monkeypatch):
    _, events = mock_game()
    # the settings insights.py compares (fair prompt, no thinking, Qwen sampling), as in a real batch
    events[0].update(mock=False, batch_id="batch-test", prompt_hash="0123456789", thinking=False, sampling="qwen")
    events[3]["latent"] = {"lens": [["的"], [" ال"], [" the"]]}
    log = tmp_path / "games.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    monkeypatch.setattr(insights, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(insights, "LATENT_DIR", tmp_path / "logs" / "latents")
    monkeypatch.setattr(sys, "argv", ["insights.py", "--log", str(log)])
    pipe = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(pipe, encoding="cp1252"))

    insights.main()
    sys.stdout.flush()

    report = (tmp_path / "logs" / "latent_insights.md").read_text(encoding="utf-8")
    assert "| T | 1 |" in report and "'的' 1" in report
    assert b"'\\u7684' 1" in pipe.getvalue()
