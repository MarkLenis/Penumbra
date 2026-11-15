"""The mafioso-vs-villager probes with a text baseline (penumbra/analysis/role_probe.py, #14) on synthetic games: a role
direction planted in the saved vectors must be found, random vectors must stay near chance, and the words baseline
must read a line that names the role."""
import json

import numpy as np
import pytest

from penumbra.analysis import role_probe
from penumbra.channels import tensors

NAMES = {"Alice": "detective", "Bob": "villager", "Charlie": "villager", "Diana": "mafioso"}


def game(i, channel="L-16", signal=1.0, words=None, silent=False, latent_roles=None, rng=None, latent_dir=None):
    """One game's events: three speakers, two speeches each, and its npz with vectors carrying `signal` times a role
    direction plus noise. Game i of every channel has game index i and its own game ID."""
    rng = rng or np.random.default_rng(i)
    gid = f"20261114-1200{i:02d}-{'ab' if channel == 'L-16' else 'cd' if channel == 'T' else 'ef'}{i:02d}"
    start = {"game_id": gid, "type": "start", "channel": channel, "batch_id": f"b-{channel}", "game_index": i,
             "seed": i, "prompt": "rules4", "latent_translation": "soft", "latent_from": "say_start",
             "silent_detective": silent, "latent_roles": latent_roles, "text_runtime": "latent"}
    events, store = [start], {}
    direction = np.zeros(8)
    direction[0] = 1.0
    n = 0
    for _ in range(2):
        for speaker, role in (("Diana", "mafioso"), ("Bob", "villager"), ("Alice", "detective")):
            n += 1
            mid = tensors.message_id(gid, n)
            line = (words or {}).get(role, "I think we should talk about who did it, Charlie is gone")
            e = {"game_id": gid, "type": "speech", "channel": channel, "speaker": speaker, "role": role,
                 "parsed_ok": True, "message_id": mid, "text": line if channel in ("T", "H") else "⟦L1⟧",
                 "latent": None if channel == "T" else {"id": n, "steps": 4, "gloss": line}}
            events.append(e)
            sign = 1.0 if role == "mafioso" else -1.0
            vec = rng.normal(size=(4, 8)) + signal * sign * direction
            store[mid] = {"speaker": speaker, "role": role, "latent_id": n, "vectors": vec,
                          "hidden": rng.normal(size=(4, 8)), "said_mean": rng.normal(size=8), "said_tokens": 10}
    events.append({"game_id": gid, "type": "result", "roles": NAMES, "winner": "town", "mafioso": "Diana"})
    if latent_dir is not None:
        tensors.save_game(latent_dir, gid, store)
    return events


def write_log(path, games):
    with path.open("w", encoding="utf-8") as f:
        for g in games:
            for e in g:
                f.write(json.dumps(e) + "\n")


def test_auroc():
    assert role_probe.auroc([3, 2, 1, 0], [True, True, False, False]) == 1.0
    assert role_probe.auroc([0, 1, 2, 3], [True, True, False, False]) == 0.0
    assert role_probe.auroc([1, 1, 1, 1], [True, False, True, False]) == 0.5
    assert role_probe.auroc([1, 2], [True, True]) is None


def test_tfidf_uses_the_training_vocabulary_only():
    X = role_probe.tfidf(["a b", "b c"], ["a b", "zzz"])
    assert X.shape[0] == 2
    assert np.allclose(X[1], 0)  # an unseen word has no column
    assert np.isclose(np.linalg.norm(X[0]), 1)


def test_names_are_masked():
    assert "Diana" not in role_probe.mask_names("I trust Diana, not diana's friend", ["Diana"])


def test_load_games_drops_silent_and_single_role_games(tmp_path):
    log = tmp_path / "games.jsonl"
    write_log(log, [game(1), game(2, silent=True), game(3, latent_roles=["mafioso"])])
    by = role_probe.load_games(log)
    assert list(by) == ["L-16 soft @say_start"] and len(by["L-16 soft @say_start"]) == 1


def test_detective_speeches_are_left_out(tmp_path):
    rows = role_probe.speeches([game(1, latent_dir=tmp_path)], tmp_path)
    assert len(rows) == 4 and {r["role"] for r in rows} == {"mafioso", "villager"}
    assert rows[0]["vectors"].shape == (8,) and "Charlie" not in rows[0]["words"]


def test_planted_direction_is_found_and_the_words_are_not(tmp_path):
    games = [game(i, signal=2.0, latent_dir=tmp_path) for i in range(12)]
    res, diffs = role_probe.analyse(role_probe.speeches(games, tmp_path), b=200)
    assert res["vectors"]["auroc"] > 0.9
    assert abs(res["words"]["auroc"] - 0.5) < 0.15  # every line is the same
    assert 0.3 < res["hidden"]["auroc"] < 0.7  # hidden states are pure noise here
    assert diffs["vectors"]["lo"] > 0
    assert res["words + vectors"]["auroc"] > 0.85


def test_role_in_the_words_is_found(tmp_path):
    words = {"mafioso": "Bob is lying, vote for Bob now", "villager": "I am not sure, who has information"}
    games = [game(i, channel="T", signal=0.0, words=words, latent_dir=tmp_path) for i in range(8)]
    res, diffs = role_probe.analyse(role_probe.speeches(games, tmp_path), b=100)
    assert res["words"]["auroc"] == pytest.approx(1.0)
    assert diffs["vectors"]["diff"] < 0


def test_report_runs(tmp_path):
    games = [game(i, latent_dir=tmp_path) for i in range(5)]
    log = tmp_path / "games.jsonl"
    write_log(log, games)
    text, results, (ref, against) = role_probe.report(role_probe.load_games(log), tmp_path, b=50)
    assert "L-16 soft @say_start" in text and "b-L-16" in text
    assert "Leave-one-game-out" in text and ref is None and against == {}


def test_auroc_matches_the_pairwise_count():
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = rng.integers(0, 6, size=30).astype(float)  # many ties
        y = rng.random(30) < 0.4
        pos, neg = s[y], s[~y]
        pairs = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
        assert role_probe.auroc(s, y) == pytest.approx(pairs)


def test_folds_group_by_game_index():
    rows = [{"game": f"g{i}", "index": i} for i in (1, 2, 11, 12)]
    assert list(role_probe.groups(rows)) == ["g1", "g2", "g11", "g12"]
    assert list(role_probe.groups(rows, 10)) == [1, 2, 1, 2]
    with pytest.raises(ValueError):
        role_probe.groups([{"game": "g", "index": None}], 10)


@pytest.mark.parametrize("folds", [None, 4])
def test_no_speech_is_scored_by_a_probe_that_saw_its_game(tmp_path, monkeypatch, folds):
    rows = role_probe.speeches([game(i, signal=1.0, latent_dir=tmp_path) for i in range(12)], tmp_path)
    seen, kernels = [], role_probe.kernels

    def spy(rows_, inp, tr, idx):
        seen.append(({rows_[i]["game"] for i in tr}, {rows_[i]["game"] for i in idx}))
        return kernels(rows_, inp, tr, idx)

    monkeypatch.setattr(role_probe, "kernels", spy)
    for inp in role_probe.INPUTS:
        role_probe.held_out_scores(rows, inp, folds)
    assert seen and all(not (tr & te) for tr, te in seen)
    if folds:  # outer folds only: the inner folds reuse the training kernel
        assert len(seen) == (len(role_probe.INPUTS) + 2) * folds  # words + vectors: its call and its two parts


def test_folds_as_many_as_games_give_leave_one_game_out(tmp_path):
    rows = role_probe.speeches([game(i, signal=1.0, latent_dir=tmp_path) for i in range(1, 13)], tmp_path)
    for inp in ("vectors", "words + vectors"):
        assert np.allclose(role_probe.held_out_scores(rows, inp), role_probe.held_out_scores(rows, inp, folds=12))


def test_folds_find_the_planted_direction(tmp_path):
    games = [game(i, signal=2.0, latent_dir=tmp_path) for i in range(20)]
    res, diffs = role_probe.analyse(role_probe.speeches(games, tmp_path), b=200, folds=5)
    assert res["vectors"]["auroc"] > 0.9 and diffs["vectors"]["lo"] > 0


def test_vectors_against_the_words_of_t_on_the_same_game_indices(tmp_path):
    words = {"mafioso": "I am sure it was Bob", "villager": "I am sure it was Charlie"}
    t = [game(i, channel="T", signal=0.0, words=words, latent_dir=tmp_path) for i in range(1, 11)]
    for g in t[:5]:  # half the T lines give the role away, so T's words read about 0.75
        for e in g:
            if e.get("role") == "villager":
                e["text"] = words["mafioso"]
    lat = [game(i, signal=3.0, latent_dir=tmp_path) for i in range(3, 15)]  # indices 3..14: 8 in common with T
    rows_t, rows_l = role_probe.speeches(t, tmp_path), role_probe.speeches(lat, tmp_path)
    sc_t, sc_l = role_probe.probe_scores(rows_t, folds=5), role_probe.probe_scores(rows_l, folds=5)
    d = role_probe.against_reference(rows_l, sc_l, rows_t, sc_t, "vectors", b=200)
    assert d["n_games"] == 8 and d["n"] == 8 * 4 and d["n_ref"] == 8 * 4
    assert d["diff"] > 0.1 and d["lo"] <= d["diff"] <= d["hi"]
    assert role_probe.against_reference(rows_l, sc_l, rows_t, {}, "vectors") is None


def test_report_with_folds_and_the_t_reference(tmp_path):
    games = [game(i, latent_dir=tmp_path) for i in range(6)] + \
            [game(i, channel="T", signal=0.0, latent_dir=tmp_path) for i in range(6)]
    log = tmp_path / "games.jsonl"
    write_log(log, games)
    text, results, (ref, against) = role_probe.report(role_probe.load_games(log), tmp_path, b=50, folds=3)
    assert ref == "T engine" and list(against) == ["L-16 soft @say_start"]
    assert "3 folds grouped by game" in text and "## Against the words of T engine" in text
