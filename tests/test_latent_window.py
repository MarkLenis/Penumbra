"""The window study of #63: its config plays in mock mode and experiments/10_latent_window/window.py reads the log.

Needs third_party/llm-mafia-game (see third_party/README.md); skipped without it.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "third_party" / "llm-mafia-game").exists():
    pytest.skip("third_party/llm-mafia-game is not fetched (tools/fetch_mafia_game.py)", allow_module_level=True)

from penumbra import batch  # noqa: E402

spec = importlib.util.spec_from_file_location("window", ROOT / "experiments" / "10_latent_window" / "window.py")
window = importlib.util.module_from_spec(spec)
spec.loader.exec_module(window)


@pytest.fixture
def mock_log(tmp_path):
    """configs/latent_window.json with scripted players, 2 games per run, in a temporary log."""
    cfg = json.loads((ROOT / "configs" / "latent_window.json").read_text(encoding="utf-8"))
    cfg.update(mock=True, log=str(tmp_path / "games.jsonl"))
    for run in cfg["runs"]:
        run["n"] = 2
    path = tmp_path / "window.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert batch.main([str(path)]) == 0
    return tmp_path / "games.jsonl"


def test_config_covers_every_cell():
    cfg = batch.load_config(ROOT / "configs" / "latent_window.json")
    cells = {(r["settings"]["channel"], r["settings"]["latent_translation"], r["settings"]["latent_window"])
             for r in cfg["runs"]}
    assert cells == {(ch, tr, w) for ch in ("L-thought", "L-full") for tr in ("soft", "identity") for w in (3, 4, 6, 0)}
    assert all(r["n"] == 20 and r["seed"] == cfg["runs"][0]["seed"] for r in cfg["runs"])
    assert not cfg["mock"] and cfg["log"] == ROOT / "data" / "latent_window" / "games.jsonl"


def test_script_runs_on_the_mock_log(mock_log, capsys):
    assert window.main([str(mock_log), "--name", "window"]) == 0
    out = capsys.readouterr().out
    rows, largest = window.analyse(window.load_cells(mock_log, "window"))
    assert len(rows) == 16 and all(r["n"] == 2 for r in rows.values())
    assert set(largest) == {(ch, tr) for ch in ("L-thought", "L-full") for tr in ("soft", "identity")}
    assert all(w in (3, 4, 6, 0) for w in largest.values())  # w = 3 is in the log, so every pair has a verdict
    assert all(rows[k]["ok"] for k in rows if k[2] == 3)
    for ch in ("L-thought", "L-full"):
        for tr in ("soft", "identity"):
            assert f"{ch}, {tr} translation" in out
    assert "Largest acceptable window" in out and "0 (every turn)" in out


def test_no_reference_window_gives_no_verdict(mock_log):
    cells = {k: v for k, v in window.load_cells(mock_log).items() if k[2] != 3}
    rows, largest = window.analyse(cells)
    assert all(r["ok"] is None for r in rows.values()) and set(largest.values()) == {None}


@pytest.mark.parametrize("text", [
    " the game is in the following order.\n\n the three surviving players talk once more",
    "</think>\n\nPRIVATE: I know I'm a villager.",
    "# NOW: DISCUSSION ROUND",
    "PRIVATE: the the the the",
    "PRIVATE: I suspect Bob. I suspect Bob. I suspect Bob.\nVOTE: Bob",
    "Okay, let's see.....\n\n\n\n\n\n\n\nAlright",
    "",
])
def test_degenerate_replies(text):
    assert window.degenerate(text)


@pytest.mark.parametrize("text", [
    "PRIVATE: I know Bob is the mafioso, and I've confirmed it through my investigation.\nVOTE: Bob",
    "**PRIVATE:** Charlie accused me first, which is what the mafioso would do.\nVOTE: Charlie",
    "I know that Alice is the mafioso, and that Charlie was killed by the mafioso. The town team needs to trust "
    "that Alice is the threat.\nAlice is the mafioso, I checked her.",
])
def test_ordinary_replies(text):
    assert not window.degenerate(text)


def test_old_games_default_to_identity():
    assert window.cell_of({"channel": "L-full", "latent_window": 3}) == ("L-full", "identity", 3)
