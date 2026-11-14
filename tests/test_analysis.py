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


def test_insights_reports_one_prompt_and_never_pools_fair_with_rules4(mock_game, tmp_path):
    # #99: the Qwen3-32B runs play rules4, the pilot fair; a report takes one of them
    lines = []
    for i, prompt in enumerate(["fair", "rules4", "rules4", "clear"]):
        _, events = mock_game(seed=i, game_id=f"20261114-12000{i}-abcd-mock", prompt=prompt)
        events[0].update(mock=False, batch_id=f"batch-{prompt}", prompt_hash="0123456789", thinking=False,
                         sampling="qwen")
        assert events[0]["prompt"] == prompt
        lines += [json.dumps(e) + "\n" for e in events]
    log = tmp_path / "games.jsonl"
    log.write_text("".join(lines), encoding="utf-8")
    prompts = lambda games: [g[0]["prompt"] for g in games]  # noqa: E731
    assert prompts(insights.load_games(log, None)) == ["rules4", "rules4"]  # the one with more games
    assert prompts(insights.load_games(log, None, "fair")) == ["fair"]
    assert insights.load_games(log, None, "clear") == []
