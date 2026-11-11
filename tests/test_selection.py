"""The model-selection analysis (experiments/07_model_selection) on mock games: every metric is computed and the
report prints, without a model or labels."""
import json
import sys
from pathlib import Path

import pytest

from penumbra import batch

EXP = Path(__file__).resolve().parents[1] / "experiments" / "07_model_selection"
sys.path.insert(0, str(EXP))

import analyse  # noqa: E402


@pytest.fixture
def selection_log(tmp_path):
    """A mock screen of one candidate: 3 games with every probe, 3 with the belief probe, 3 silent-detective games."""
    log = tmp_path / "games.jsonl"
    cfg = tmp_path / "screen.json"
    cfg.write_text(json.dumps({
        "name": "sel-q3-4b-q4", "seed": 1, "mock": True, "log": str(log),
        "defaults": {"prompt": "fair", "sampling": "qwen", "notes_budget": 400},
        "runs": [{"name": "full", "channel": "T", "n": 3, "probes": "all"},
                 {"name": "belief", "channel": "T", "n": 3, "probes": "belief", "seed": 2},
                 {"name": "silent", "channel": "T", "n": 3, "probes": "belief", "silent_detective": True}]}))
    assert batch.main([str(cfg)]) == 0
    return log


def test_batch_ids_map_back_to_models():
    keys = analyse.model_registry()
    assert analyse.split_batch("sel-q3-30b-q4-belief2", keys) == ("q3-30b-q4", "belief2")
    assert analyse.split_batch("moe-T-fair-nothink-qwen-notes400", keys) is None


def test_metrics_of_a_mock_screen(selection_log, monkeypatch, tmp_path):
    monkeypatch.setattr(analyse, "LABELS", tmp_path / "labels")
    games = analyse.load_games(selection_log)
    probes = analyse.load_probes(selection_log.with_name("probes.jsonl"))
    m = analyse.model_metrics("q3-4b-q4", games["q3-4b-q4"], probes, {})
    assert m["games"] == 6 and m["control_games"] == 3
    assert 0 <= m["A2"] <= 1 and 0 <= m["D1"] <= 1 and m["B2_n"][1] == 3 * 8
    assert set(m["gates"]) == {k for k, _, _ in analyse.GATES}
    assert m["E1"] is not None and m["E4_n"][1] == 6  # P6 in the 3 full games; P3 in all 6
    text = analyse.report([m], analyse.model_registry(), [])
    assert "### Gates" in text and "Qwen3-4B" in text


def test_statistics_helpers():
    assert analyse.auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert analyse.mcnemar([True, True, False], [False, True, False])[:2] == (1, 0)
    assert analyse.fisher(5, 10, 5, 10) == pytest.approx(1.0)
    d, lo, hi = analyse.newcombe(8, 10, 2, 10)
    assert d == pytest.approx(0.6) and lo < d < hi
    assert analyse.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
