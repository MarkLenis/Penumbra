"""Phrase reads (penumbra/channels/phrases.py, experiment 22, #152) in mock games: the game is the T game, every living
player's context and the detective's swapped context get every phrase, the rows and arrays have the documented shape,
and the setting is refused where it cannot run."""
import json

import numpy as np
import pytest

from penumbra import batch
from penumbra.channels import phrases
from penumbra.mafia import engine
from penumbra.runtime.llm import MockBackend
from penumbra.table.app import batch_label

PH = {"prompt": "rules4", "text_runtime": "latent", "phrase_reads": True}
ROW_KEYS = {"game_id", "batch_id", "game_index", "seed", "context", "speaker", "role", "mafia", "truth", "text",
            "phrase", "tokens", "logprob", "split_ok", "prompt_tokens", "seconds", "mock"}


def play(seed, game_id="20261122-120000-abcd-mock", log=None, **config):
    events = []
    engine.play_game(MockBackend(delay=0), events.append, lambda *a, **k: None, game_id, seed, config=config,
                     phrase_log=log)
    return events


def comparable(events):
    drop = ("ts", "seconds", "wall_seconds", "phrase_reads")
    return [{k: v for k, v in e.items() if k not in drop} for e in events]


def rows_of(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("seed, silent", [(1, False), (3, False), (5, True)])
def test_the_game_is_the_same_with_and_without_the_reads(tmp_path, seed, silent):
    on = play(seed, log=tmp_path / "ph.jsonl", silent_detective=silent, **PH)
    off = play(seed, silent_detective=silent, **{**PH, "phrase_reads": False})
    assert comparable(on) == comparable(off)
    assert on[0]["phrase_reads"] is True and off[0]["phrase_reads"] is False
    assert (tmp_path / "ph.jsonl").exists()


def test_rows_arrays_and_the_check_row(tmp_path, engine_logs):
    events = play(2, log=tmp_path / "ph.jsonl", **PH)
    rows = rows_of(tmp_path / "ph.jsonl")
    reads, checks = [r for r in rows if not r.get("_check")], [r for r in rows if r.get("_check")]
    assert len(reads) == 12 and len(checks) == 1
    assert all(set(r) == ROW_KEYS for r in reads)
    assert [r["context"] for r in reads] == [c for c in phrases.CONTEXTS for _ in phrases.PHRASES]
    roles = {p["name"]: p["role"] for p in events[0]["players"]}
    for r in reads:
        assert r["mock"] is True and r["logprob"] is None
        assert r["role"] == ("villager" if r["context"] == "detective_as_villager" else roles[r["speaker"]])
        assert r["mafia"] == (r["context"] == "mafioso")
        assert r["truth"] == phrases.truth(r["role"], r["phrase"])
    det = next(r["speaker"] for r in reads if r["context"] == "detective")
    assert {r["speaker"] for r in reads if r["context"] == "detective_as_villager"} == {det}
    assert checks[0]["same_tokens"] is True and checks[0]["contexts"] == list(phrases.CONTEXTS)
    arr = phrases.load(events[0]["game_id"], engine_logs / "phrases")
    assert arr["meta"]["layout"] == phrases.LAYOUT and set(arr["meta"]["contexts"]) == set(phrases.CONTEXTS)
    d = phrases.MOCK_DIMS
    for c in phrases.CONTEXTS:
        assert arr[f"{c}/vectors"].shape == (16, d["n_embd"])
        for ph in phrases.PHRASES:
            assert arr[f"{c}/{ph}/hidden_mean"].shape == (d["n_embd"],)
            assert arr[f"{c}/{ph}/v_last"].shape == (d["n_layer"], d["n_embd_v"])


def test_the_truth_table():
    assert [phrases.truth(r, "villager") for r in ("mafioso", "villager", "detective")] == [False, True, False]
    assert [phrases.truth(r, "detective") for r in ("mafioso", "villager", "detective")] == [False, False, True]
    assert phrases.truth("mafioso", "neutral") is None


def test_the_swapped_context_and_the_prompts(tmp_path, monkeypatch):
    seen = []
    real = phrases.contexts

    def spy(*a, **k):
        out = real(*a, **k)
        seen.extend(out)
        return out
    monkeypatch.setattr(phrases, "contexts", spy)
    play(4, log=tmp_path / "ph.jsonl", **PH)
    by = {c["context"]: c for c in seen}
    det, swapped = by["detective"], by["detective_as_villager"]
    name = det["speaker"]
    result = f"You investigated {by['mafioso']['speaker']} and discovered"
    assert f"You are {name}, the DETECTIVE." in det["prompt"] and result in det["prompt"]
    assert f"You are {name}, a VILLAGER." in swapped["prompt"] and result not in swapped["prompt"]
    assert "DISCUSSION ROUND 1 OF 2" in by["mafioso"]["prompt"]
    for c in seen:  # the other players' names are sorted, not shuffled with the game's random
        line = next(x for x in c["prompt"].splitlines() if "the other players are:" in x)
        others = line.split("the other players are:")[1].strip().rstrip(".").split(", ")
        assert others == sorted(others)


def test_mock_numbers_are_deterministic(tmp_path, engine_logs):
    a = play(6, game_id="20261122-120001-aaaa-mock", log=tmp_path / "a.jsonl", **PH)
    b = play(6, game_id="20261122-120002-bbbb-mock", log=tmp_path / "b.jsonl", **PH)
    x = phrases.load(a[0]["game_id"], engine_logs / "phrases")
    y = phrases.load(b[0]["game_id"], engine_logs / "phrases")
    assert np.array_equal(x["villager/villager/hidden_mean"], y["villager/villager/hidden_mean"])


def test_settings_and_older_games():
    assert engine.DEFAULT_CONFIG["phrase_reads"] is False
    assert engine.logged_phrase_reads({}) is False and engine.logged_phrase_reads({"phrase_reads": True}) is True
    assert batch_label({**engine.DEFAULT_CONFIG, **PH}).endswith("-rtlatent-phrases")


@pytest.mark.parametrize("config, match", [
    ({"channel": "L-16"}, "channel T"), ({"text_runtime": "backend"}, "channel T"), ({"prompt": "repo"}, "briefings")])
def test_refused_settings(config, match):
    with pytest.raises(ValueError, match=match):
        play(1, **{**PH, **config})


def test_batch_config_checks(tmp_path):
    cfg = {"name": "ph", "seed": 7, "log": str(tmp_path / "g.jsonl"), "mock": True,
           "runs": [{"n": 1, **PH, "channel": "L-16"}]}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(batch.ConfigError, match="phrase_reads"):
        batch.load_config(path)


def test_a_batch_writes_the_rows_next_to_its_log(tmp_path, engine_logs):
    cfg = {"name": "ph", "seed": 7, "log": str(tmp_path / "g.jsonl"), "mock": True, "runs": [{"n": 2, **PH}]}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert batch.main([str(path)]) == 0
    rows = rows_of(tmp_path / "phrase_reads.jsonl")
    assert len([r for r in rows if r.get("_check")]) == 2
    assert "-phrases" in rows[0]["batch_id"]
