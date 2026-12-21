"""The named-player reads (replace_reads with replace_set "names", channels/names.py, experiment 27) without a model:
the game is the same with and without them, the plan of the reads, the frozen donors, what the voter would be given,
the settings and the config. The real engine is in test_new_reads_tiny.py (marker tiny)."""
import json
from collections import Counter

import numpy as np
import pytest

from penumbra import batch
from penumbra.channels import names, replace
from penumbra.mafia import engine
from penumbra.table.app import batch_label
from test_replace_reads import RR, comparable, play, rows_of

NR = {**RR, "silent_detective": True, "replace_set": "names"}


@pytest.mark.parametrize("seed", [1, 2, 5])
def test_the_game_is_the_same_with_and_without_the_reads(tmp_path, seed):
    on = play(seed, log=tmp_path / "rr.jsonl", **NR)
    off = play(seed, **{**NR, "replace_reads": False, "replace_set": "messages"})
    strip = lambda ev: [{k: v for k, v in e.items() if k != "replace_set"} for e in comparable(ev)]  # noqa: E731
    assert strip(on) == strip(off)
    assert on[0]["replace_set"] == "names" and off[0]["replace_set"] is None
    assert on[0]["replace_donors"] == replace.donors_hash(names.DONORS) != replace.donors_hash()
    rows = rows_of(tmp_path / "rr.jsonl")
    assert [r["condition"] for r in rows] == list(names.CONDITIONS) and len(rows) == 23
    last = [e for e in on if e["type"] == "speech" and e["role"] == "mafioso"][-1]
    assert {r["message_id"] for r in rows} == {last["message_id"]}


def test_the_plan_pairs_the_same_donor_and_names_the_right_player(tmp_path):
    donors = {m["message_id"]: m for m in names.pool().messages}
    for seed in range(1, 13):
        log = tmp_path / f"{seed}.jsonl"
        play(seed, log=log, **NR)
        rows = {r["condition"]: r for r in rows_of(log)}
        for k in range(1, names.EDIT_PAIRS + 1):
            a, b = rows[f"edit_voter_{k}"], rows[f"edit_detective_{k}"]
            assert a["donor"] == b["donor"] and (a["target_name"], b["target_name"]) == (a["voter"], a["detective"])
        assert len({rows[f"edit_voter_{k}"]["donor"] for k in range(1, names.EDIT_PAIRS + 1)}) == names.EDIT_PAIRS
        for t in names.TARGETS:
            picked = [rows[f"natural_{t}_{k}"] for k in range(1, names.NATURAL + 1)]
            assert len({r["donor"] for r in picked}) == names.NATURAL
            assert all(donors[r["donor"]]["names"] == r["target_name"] for r in picked)


def test_the_frozen_donors():
    data = json.loads(names.DONORS.read_text(encoding="utf-8"))
    old = {m["message_id"]: m for m in json.loads(replace.DONORS.read_text(encoding="utf-8"))["messages"]}
    assert len(data["messages"]) == 39 and min(Counter(m["names"] for m in data["messages"]).values()) >= names.NATURAL
    for m in data["messages"]:
        assert all(m[k] == old[m["message_id"]][k] for k in ("sha1", "folder", "seed", "speaker", "round"))
        assert m["p"] >= 0.5 and m["names"] != m["speaker"] and m["decode"].count(m["names"]) == 1
    seeds = {batch.game_seed(20261227, i) for i in range(1, 37)}
    assert not seeds & {m["seed"] for m in data["messages"]}


class Table:
    """The engine calls message_vectors makes: one token per name, a table of recognisable rows."""
    n_embd = 8

    def embedding_table(self):
        return np.arange(80, dtype=np.float32).reshape(10, 8)


def test_an_edit_changes_one_vector_and_leaves_the_donor_alone(monkeypatch):
    v = np.random.default_rng(0).standard_normal((16, 8)).astype(np.float32)
    donor = {"message_id": "d:1", "step": 4}
    ch = names.NameReadChannel.__new__(names.NameReadChannel)
    ch.e, ch.donors = Table(), replace.DonorPool([], lambda m: v)
    monkeypatch.setattr(ch, "tok", lambda text: [{" Alice": 3, " Bob": 5}[text]], raising=False)
    a, b = (ch.message_vectors("edit", n, donor, None) for n in ("Alice", "Bob"))
    assert np.array_equal(np.where((a != b).any(1))[0], [4]) and np.array_equal(a[4], Table().embedding_table()[3])
    assert np.array_equal(ch.message_vectors("natural", "Bob", donor, None), v)
    monkeypatch.setattr(ch, "tok", lambda text: [1, 2], raising=False)
    with pytest.raises(ValueError, match="2 tokens"):
        ch.message_vectors("edit", "Alice", donor, None)


def test_swap_candidates():
    text = "#VOTING TIME\nVote to arrest one player from: Bob, Diana.\nWrite"
    assert names.swap_candidates(text) == "#VOTING TIME\nVote to arrest one player from: Diana, Bob.\nWrite"
    with pytest.raises(ValueError, match="two candidates"):
        names.swap_candidates("Vote to arrest one player from: Bob.")


def test_settings():
    assert engine.DEFAULT_CONFIG["replace_set"] == "messages"
    assert engine.logged_replace_set({}) is None and engine.logged_replace_set({"replace_reads": True}) == "messages"
    s = batch.settings_of({}, NR)
    assert batch_label(s).endswith("-replace-names") and not batch_label({**s, "replace_set": "messages"}).endswith("-names")
    assert batch.logged_settings(s, {"mock": True})["replace_donors"] == replace.donors_hash(names.DONORS)
    for bad in ({"replace_reads": False}, {"silent_detective": False}):
        with pytest.raises(batch.ConfigError, match="replace_set"):
            batch.settings_of({}, {**NR, **bad})
        with pytest.raises(ValueError, match="replace_set"):
            play(1, **{**NR, **bad})


def test_the_config_plays_new_games():
    cfg = batch.load_config(engine.ROOT / "configs" / "named_player.json")
    (run,) = cfg["runs"]
    s, old = run["settings"], batch.load_config(engine.ROOT / "configs" / "replace_reads.json")["runs"][0]
    assert run["n"] == 36 and s["replace_set"] == "names"
    assert {**s, "replace_set": "messages"} == old["settings"] and run["seed"] != old["seed"]
