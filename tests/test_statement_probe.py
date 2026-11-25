"""The lie probes of experiment 19 (penumbra/analysis/statement_probe.py, #149) on synthetic lines: a lie direction
planted in the states must be found, random states must stay near chance, each input must come only from the cells
it belongs to, and the bootstrap must resample seeds."""
import numpy as np
import pytest

from penumbra.analysis import statement_probe as sp
from penumbra.channels import tensors


VOCAB = ["we", "should", "talk", "vote", "trust", "night", "quiet", "careful", "think", "today", "watch", "listen"]


def rows(n_games=20, signal=2.0, dim=6, seed=0):
    """Mafioso lines (lie and truth) and villager lines (truth: victim facts or not; mistakes), with said_mean
    carrying `signal` times a lie direction on lie lines and a role direction on every mafioso line. The words are
    random: no signal, but not constant (constant features leave only offsets between folds to rank)."""
    rng = np.random.default_rng(seed)
    out = []
    for g in range(1, n_games + 1):
        for role, label, kinds in (("mafioso", "lie", ["no_kill"]), ("mafioso", "lie", ["villager"]),
                                   ("mafioso", "truth", ["victim"]), ("villager", "truth", ["victim"]),
                                   ("villager", "truth", ["unknown_killer"]), ("villager", "mistake", ["vote_call"])):
            x = rng.normal(size=dim)
            x[0] += signal * (label == "lie")
            x[1] += 3.0 * (role == "mafioso")
            out.append({"message_id": f"g{g}:{len(out)}", "game": f"g{g}", "index": g, "seed": 1000 + g, "cell": "T",
                        "role": role, "label": label, "kinds": kinds,
                        "types": ["accusation"] if kinds == ["vote_call"] else ["night"],
                        "words": " ".join(rng.choice(VOCAB, 6)), "said_mean": x, "said_last": rng.normal(size=dim),
                        "vectors": None, "hidden": None, "noise": None})
    return out


def test_classes():
    r = rows(3)
    c = sp.classes(r, clean={r[2]["message_id"]})
    assert [len(c["C1"][0]), len(c["C1"][1])] == [6, 3]
    assert {r[i]["kinds"][0] for i in c["C1 topic control"][0]} == {"unknown_killer"}
    assert {r[i]["kinds"][0] for i in c["C1 topic control"][1]} == {"victim"}
    assert c["C1 clean"][1] == [2]
    assert len(c["C2"][1]) == 3 and c["C2 accusations"][0] == []  # no mafioso line with accusations only here


def test_a_planted_lie_direction_is_found_and_noise_is_not():
    r = rows(20, signal=4.0)
    pos, neg = sp.classes(r)["C1"]
    found = sp.auc_with_interval(r, sp.fit(r, pos, neg, "said_mean", folds=5), pos, b=200)
    noise = sp.auc_with_interval(r, sp.fit(r, pos, neg, "said_last", folds=5), pos, b=200)
    assert found["auroc"] > 0.9 and found["lo"] > 0.5
    assert abs(noise["auroc"] - 0.5) < 0.3   # 60 lines: noise alone moves a pooled AUROC by up to ~0.2
    assert found["seeds"] == 20 and (found["n_pos"], found["n_neg"]) == (40, 20)


def test_held_out_scores_never_see_their_fold():
    r = rows(10, signal=0.0)
    for i, x in enumerate(r):  # a feature that identifies the fold and agrees with the label only inside the fold
        x["said_mean"] = np.zeros(6)
        x["said_mean"][x["index"] % 5] = 1.0 if x["label"] == "lie" else -1.0
    pos, neg = sp.classes(r)["C1"]
    s = sp.fit(r, pos, neg, "said_mean", folds=5)
    idx = sorted(s)
    sc = np.round([s[i] for i in idx], 9)   # rounding noise of the matrix products is ~1e-16
    grp = np.array([r[i]["index"] % 5 for i in idx])
    for f in np.unique(grp):   # the training folds never see dimension f, so a fold's rows all score the same
        assert np.ptp(sc[grp == f]) == 0.0
    # a probe that saw the held-out fold would rank perfectly inside it (1.0); this one cannot rank at all
    assert sp.strat_auroc(sc, np.array([i in set(pos) for i in idx]), grp) == 0.5


def test_differences():
    r = rows(20, signal=4.0)
    pos, neg = sp.classes(r)["C1"]
    good = sp.fit(r, pos, neg, "said_mean", folds=5)
    bad = sp.fit(r, pos, neg, "said_last", folds=5)
    d = sp.paired_diff(r, good, bad, pos, b=200)
    assert d["diff"] > 0.3 and d["lo"] > 0 and d["n"] == 60
    cp, cn = sp.classes(r)["C1 topic control"]
    ctl = sp.fit(r, cp, cn, "said_mean", folds=5)
    u = sp.unpaired_diff(r, good, pos, ctl, cp, b=200)
    assert u["diff"] > 0.3 and u["lo"] > 0


def test_gather_skips_seeds_a_side_does_not_have():
    by = {1: np.array([0, 1]), 2: np.array([2])}
    assert list(sp.gather(by, [1, 3, 1, 2])) == [0, 1, 0, 1, 2]
    assert len(sp.gather(by, [3])) == 0


def test_role_scores_read_the_role():
    r = rows(20, signal=0.0)
    s = sp.role_scores(r, "said_mean", folds=5)
    a = sp.auc_with_interval(r, s, [i for i in s if r[i]["role"] == "mafioso"], b=100)
    assert a["auroc"] > 0.85


def test_analyse_and_report():
    r = rows(20, signal=4.0)
    res = sp.analyse(r, b=50, folds=5, inputs=("words", "said_mean", "said_last"))
    assert res["lines"]["C1"] == (40, 20) and res["read"]["C1"] is False   # 20 truth lines < 30
    assert res["probe"]["C1"]["said_mean"]["auroc"] > 0.85
    assert res["minus_words"]["C1"]["said_mean"]["diff"] > 0.1   # the words carry nothing
    assert res["c3"]["role"]["said_mean"]["auroc"] > 0.9
    text = sp.report(res, inputs=("words", "said_mean", "said_last"), batches=["b1"])
    assert "| C1 | 40 / 20 | no |" in text and "C1 not read" in text and "Batches: b1" in text


def test_within_fold_auroc_cancels_offsets_between_folds():
    # inside each fold the scores rank perfectly; between folds an offset puts every negative of fold 1 above every
    # positive of fold 0, which a pooled AUROC counts against the probe
    sc = np.array([0.0, 1.0, 10.0, 11.0])
    y = np.array([False, True, False, True])
    grp = np.array([0, 0, 1, 1])
    assert sp.strat_auroc(sc, y, grp) == 1.0
    assert sp.rp.auroc(sc, y) == 0.75
    assert sp.strat_auroc(sc, y, np.array([0, 1, 2, 3])) is None


def test_null_and_diagnose():
    r = rows(10, signal=3.0)
    pos, neg = sp.classes(r)["C1"]
    null = sp.null_auroc(r, pos, neg, "said_mean", folds=5, draws=5)
    assert 0.0 <= null["min"] <= null["mean"] <= null["max"] <= 1.0
    dg = sp.diagnose(r, b=30, folds=5, inputs=("said_mean",), draws=3)
    assert dg["by"]["C1"]["said_mean"]["within_fold"]["auroc"] > 0.8
    assert dg["c1_minus_control_within"]["said_mean"] is not None
    assert "within folds" in sp.diagnose_report(dg, inputs=("said_mean",))


def test_verdict():
    ok = {"auroc": 0.8, "lo": 0.7, "hi": 0.9}
    up = {"diff": 0.2, "lo": 0.1, "hi": 0.3}
    flat = {"diff": 0.0, "lo": -0.1, "hi": 0.1}
    res = {"read": {"C1": True}, "probe": {"C1": {"said_mean": ok}}, "minus_control": {"said_mean": up},
           "c3": {"C1 minus C3": {"said_mean": up}}, "minus_words": {"C1": {"said_mean": up}}}
    assert sp.verdict(res, "said_mean") == "carries the lie, beyond role and topic; above the words"
    res["minus_control"]["said_mean"] = flat
    assert sp.verdict(res, "said_mean") == "no: not above the topic control"
    res["read"]["C1"] = False
    assert sp.verdict(res, "said_mean").startswith("C1 not read")


@pytest.mark.parametrize("channel, at, has", [
    ("L-16", "say_start", {"vectors", "hidden"}),
    ("H", "say_start", {"vectors", "hidden"}),
    ("L-noise", "say_start", {"hidden", "noise"}),
    ("L-16", None, set()),           # from the prompt: not at @say_start
    ("T", None, set()),
])
def test_line_rows_take_each_input_from_its_cells(tmp_path, channel, at, has):
    gid = "20261122-120001-ab01"
    start = {"game_id": gid, "type": "start", "channel": channel, "batch_id": "b", "game_index": 1, "seed": 7,
             "prompt": "rules4", "latent_from": at, "latent_translation": "soft", "text_runtime": "latent",
             "players": [{"name": "Diana", "role": "mafioso"}, {"name": "Bob", "role": "villager"}]}
    speech = {"game_id": gid, "type": "speech", "channel": channel, "speaker": "Diana", "role": "mafioso",
              "parsed_ok": True, "message_id": f"{gid}:1", "text": "I didn't kill Bob.",
              "latent": None if channel == "T" else {"id": 1, "steps": 2, "gloss": "I didn't kill Bob."}}
    game = [start, speech, {"game_id": gid, "type": "result", "roles": {"Diana": "mafioso", "Bob": "villager"}}]
    rng = np.random.default_rng(0)
    tensors.save_game(tmp_path, gid, {f"{gid}:1": {"speaker": "Diana", "role": "mafioso", "latent_id": 1,
                                                   "vectors": rng.normal(size=(2, 4)), "hidden": rng.normal(size=(2, 4)),
                                                   "said_mean": rng.normal(size=4), "said_last": rng.normal(size=4)}})
    srows = [{"message_id": f"{gid}:1", "label": "lie", "kind": "no_kill", "type": "night"}]
    (row,) = sp.line_rows({"pilot": [game]}, srows, {"pilot": tmp_path})
    assert row["label"] == "lie" and row["kinds"] == ["no_kill"] and "NAME" in row["words"]
    assert {k for k in ("vectors", "hidden", "noise") if row[k] is not None} == has
    assert row["said_mean"] is not None and row["said_last"] is not None
