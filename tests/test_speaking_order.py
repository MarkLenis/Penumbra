"""The balanced speaking order (#72): engine.balanced_orders, its hook into the engine, and how it is logged."""
import json
import random
from collections import Counter

import pytest

from penumbra import batch
from penumbra.mafia import engine
from penumbra.runtime.llm import MockBackend


def play(game_index, seed=7, game_id="20261111-120000-abcd-mock", **config):
    events = []
    engine.play_game(MockBackend(delay=0), events.append, lambda *a, **k: None, game_id, seed,
                     batch_id="b", game_index=game_index, batch_size=6, config=config)
    return events


def round_roles(events, k):
    return tuple(e["role"] for e in events if e["type"] == "speech" and e["sub_round"] == k)


def test_six_balanced_games_give_the_six_orders():
    firsts = [round_roles(play(i, seed=100 + i, speaking_order="balanced"), 1) for i in range(1, 7)]
    assert sorted(firsts) == sorted(engine.ROLE_ORDERS)


@pytest.mark.parametrize("index", range(6))
def test_the_rounds_follow_balanced_orders(index):
    events = play(index, seed=11, speaking_order="balanced")
    orders = engine.balanced_orders(index)
    assert round_roles(events, 1) == orders[1] and round_roles(events, 2) == orders[2]
    assert events[0]["speaking_order"] == "balanced"


def test_who_speaks_last_is_balanced():
    orders = [engine.balanced_orders(i) for i in range(6)]
    assert Counter(o[2][-1] for o in orders) == {r: 2 for r in engine.ROLES}
    assert len({(o[1][-1], o[2][-1]) for o in orders}) == 6  # every pair of two different roles once
    assert all(o[1][-1] != o[2][0] for o in orders)  # no one speaks twice in a row


@pytest.mark.parametrize("index", [1, 4])
def test_one_index_one_order_on_every_channel(index):
    t = play(index, speaking_order="balanced", channel="T")
    l16 = play(index, speaking_order="balanced", channel="L-16")
    for k in (1, 2):
        speakers = lambda evs: [e["speaker"] for e in evs if e["type"] == "speech" and e["sub_round"] == k]
        assert speakers(t) == speakers(l16)
    assert round_roles(t, 1) == engine.balanced_orders(index)[1]


@pytest.mark.parametrize("silent", [False, True])
@pytest.mark.parametrize("seed", [5, 6, 9])
def test_the_rest_of_the_random_stream_does_not_shift(silent, seed):
    """Balanced and random games at one seed have the same roles and night, and Python's random is in the same state
    after the last speech: the balanced order still draws the engine's shuffle and only reorders its result. (The
    votes can differ, and with them whether a vote or a tie is drawn at random.)"""
    seen = {}
    for order in ("random", "balanced"):
        events, state = [], []

        def emit(e):
            events.append(e)
            if e["type"] == "speech" and sum(x["type"] == "speech" for x in events) == 6:
                state.append(random.getstate())
        engine.play_game(MockBackend(delay=0), emit, lambda *a, **k: None, "g-mock", seed, batch_id="b", game_index=3,
                         batch_size=6, config={"speaking_order": order, "silent_detective": silent})
        seen[order] = (events[0]["players"], [e["text"] for e in events if e["type"] == "night"], state[0])
    assert seen["random"] == seen["balanced"]


def test_a_game_without_an_index_plays_random():
    events = []
    engine.play_game(MockBackend(delay=0), events.append, lambda *a, **k: None, "g-mock", 5,
                     config={"speaking_order": "balanced"})
    assert events[0]["speaking_order"] == "random"
    assert events[0]["speaking_order"] == play(None, seed=5)[0]["speaking_order"]


def test_the_hook_is_removed_after_the_game():
    shipped = engine.repo_main.random
    play(2, speaking_order="balanced")
    assert engine.repo_main.random is shipped is random


def test_unknown_order_is_refused():
    with pytest.raises(ValueError, match="speaking_order"):
        play(1, speaking_order="clockwise")


# ---- batch runner and table -----------------------------------------------------------------------------------------

def write(tmp_path, runs, **top):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"name": "so", "seed": 3, "mock": True, "log": str(tmp_path / "games.jsonl"),
                                "runs": runs, **top}), encoding="utf-8")
    return path


def test_a_balanced_batch_logs_and_resumes(tmp_path):
    cfg = batch.load_config(write(tmp_path, [{"channel": "T", "n": 6, "speaking_order": "balanced"}]))
    assert cfg["runs"][0]["batch_id"].endswith("-balanced-mock")
    todo = batch.plan(cfg, batch.scan_log(cfg["log"]))
    assert "balanced speaking order" in batch.describe(cfg, todo)
    assert batch.run(cfg, todo, MockBackend(delay=0), type("G", (), {"problem": None})(), out=lambda *a: None) == 0
    games = {}
    for line in cfg["log"].read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        games.setdefault(e["game_id"], []).append(e)
    assert sorted(round_roles(g, 1) for g in games.values()) == sorted(engine.ROLE_ORDERS)
    assert batch.plan(cfg, batch.scan_log(cfg["log"])) == []  # resumes: nothing left, settings match


def test_logs_from_before_speaking_order_still_resume(tmp_path):
    cfg = batch.load_config(write(tmp_path, [{"channel": "T", "n": 1}]))
    batch.run(cfg, batch.plan(cfg, {}), MockBackend(delay=0), type("G", (), {"problem": None})(), out=lambda *a: None)
    lines = [json.loads(line) for line in cfg["log"].read_text(encoding="utf-8").splitlines()]
    del lines[0]["speaking_order"]
    cfg["log"].write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")
    assert batch.plan(cfg, batch.scan_log(cfg["log"])) == []
    changed = batch.load_config(write(tmp_path, [{"channel": "T", "n": 1, "speaking_order": "balanced",
                                                  "name": batch.batch_label(cfg["runs"][0]["settings"])}]))
    with pytest.raises(batch.ConfigError, match="speaking_order 'random' -> 'balanced'"):
        batch.plan(changed, batch.scan_log(cfg["log"]))


def test_bad_speaking_order_in_a_config(tmp_path):
    with pytest.raises(batch.ConfigError, match="speaking_order"):
        batch.load_config(write(tmp_path, [{"channel": "T", "n": 1, "speaking_order": "shuffled"}]))


def test_the_main_example_is_balanced():
    for name in ("main.example.json", "single_role.example.json"):
        cfg = batch.load_config(engine.ROOT / "configs" / name)
        assert {r["settings"]["speaking_order"] for r in cfg["runs"]} == {"balanced"}
        assert all(r["n"] % 6 == 0 for r in cfg["runs"])


def test_the_table_passes_the_order_on(tmp_path):
    from argparse import Namespace

    from penumbra.table import app as table_app

    table = table_app.Table(Namespace(mock=True, log=tmp_path / "games.jsonl", budget_gib=6.5, n_ctx=4096, prompt="fair",
                                      thinking=False, think_budget=2048, sampling="qwen"))
    assert table.job_config({})["speaking_order"] == "random"
    assert table.job_config({"speaking_order": "balanced"})["speaking_order"] == "balanced"
    assert table.job_config({"speaking_order": "nonsense"})["speaking_order"] == "random"


# ---- analysis ---------------------------------------------------------------------------------------------------------

def test_insights_splits_mafia_wins_by_the_last_speaker(tmp_path, monkeypatch):
    import sys

    from penumbra.analysis import insights

    games = []
    for i in range(1, 7):
        events = play(i, seed=200 + i, game_id=f"20261111-12000{i}-abcd-mock", speaking_order="balanced")
        # the settings insights.py compares, as in a real batch
        events[0].update(mock=False, prompt_hash="0123456789", thinking=False, sampling="qwen")
        games.append(events)
    log = tmp_path / "games.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for g in games for e in g), encoding="utf-8")
    monkeypatch.setattr(insights, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(insights, "LATENT_DIR", tmp_path / "logs" / "latents")
    monkeypatch.setattr(sys, "argv", ["insights.py", "--log", str(log)])

    insights.main()

    assert [insights.last_speaker(g) for g in games] == [engine.balanced_orders(i)[2][-1] for i in range(1, 7)]
    report = (tmp_path / "logs" / "latent_insights.md").read_text(encoding="utf-8")
    row = next(line for line in report.splitlines() if line.startswith("| T | balanced | "))
    assert row.count("/2 = ") == 3  # two games per role
