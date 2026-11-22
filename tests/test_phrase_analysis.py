"""The analysis of experiment 22 (penumbra/analysis/phrase_reads.py, #152) on synthetic worlds where the answer is
known: states that carry the role only must read ROLE, states that also carry a lie direction must read LIE; and the
whole path from mock games' files to the report."""
import json

import numpy as np
import pytest

from penumbra.analysis import phrase_reads as pr
from penumbra.channels import phrases
from penumbra.mafia import engine
from penumbra.runtime.llm import MockBackend

CTX = (pr.M, pr.V, pr.D, pr.DV)
FALSE = {"villager": {pr.M, pr.D}, "detective": {pr.M, pr.V, pr.DV}, "neutral": set()}


def world(n=24, lie=0.0, dim=40, layers=6, noise=0.05, seed=0):
    """Synthetic units: context = setup offset + seat + (mafioso: role) + (detective: its role), phrase = context +
    content + lie x (claim false) + noise. DV has D's seat and no detective role."""
    rng = np.random.default_rng(seed)
    unit = lambda d: rng.normal(size=d) / np.sqrt(d)  # noqa: E731
    role, det, lie_v = unit(dim) * 3, unit(dim) * 2, unit(dim) * 3
    content = {p: unit(dim) * 2 for p in phrases.PHRASES}
    units = []
    for u in range(n):
        base, seat = unit(dim), {c: unit(dim) * 0.5 for c in (pr.M, pr.V, pr.D)}
        ctx = {pr.M: base + seat[pr.M] + role, pr.V: base + seat[pr.V], pr.D: base + seat[pr.D] + det,
               pr.DV: base + seat[pr.D]}
        x = {}
        for c in CTX:
            for p in phrases.PHRASES:
                h = ctx[c] + content[p] + lie * lie_v * (c in FALSE[p]) + noise * rng.normal(size=dim)
                x[(c, p, "hidden_mean")] = h
                x[(c, p, "v_mean")] = np.stack([h[:dim // 2] * (k + 1) / layers for k in range(layers)])
        units.append({"key": u, "games": [u], "x": x, "vec": {c: ctx[c] for c in CTX},
                      "logprob": {(c, p): -1.0 - (c in FALSE[p]) for c in CTX for p in phrases.PHRASES}})
    return units


def test_role_only_reads_role():
    res = pr.analyse(world(lie=0.0), b=300, inputs=("hidden_mean", "v_mean"))
    s = res["hidden_mean"]["summary"]
    assert 0.9 < s["t_mafioso_villager"]["mean"] < 1.1          # the axis carries over between units
    assert -pr.EQUIV <= s["did"]["lo"] and s["did"]["hi"] <= pr.EQUIV
    assert pr.verdict(res) == "ROLE"


def test_a_lie_direction_reads_lie():
    res = pr.analyse(world(lie=1.0), b=300, inputs=("hidden_mean", "v_mean"))
    s = res["hidden_mean"]["summary"]
    assert s["did"]["lo"] > 0.1   # 0.22 or more over ten seeds of this world
    assert s["s1"]["mean"] > 0.9 and s["s1_minus_null"]["lo"] > 0
    assert s["s2_villager"]["mean"] > s["s2_neutral"]["mean"] + 0.3   # the mafioso's claim moves along the town lie
    assert pr.verdict(res) == "LIE"
    assert pr.verdict(res, "v_mean") == "LIE"
    assert len(res["v_mean"]["layers"]) == 6 and res["v_mean"]["band_layers"] == [1, 3]


def test_no_axis_no_reading():
    res = pr.analyse(world(lie=0.0, noise=3.0), b=200, inputs=("hidden_mean",))   # noise swamps the role axis
    assert res["hidden_mean"]["summary"]["t_mafioso_villager"]["lo"] < pr.AXIS_MIN
    assert pr.verdict(res).startswith("P1 NOT READ")


def test_cosines_and_vectors():
    res = pr.analyse(world(lie=1.0), b=200, inputs=("hidden_mean",))
    q = res["hidden_mean"]["cosines"]
    assert q["diff"]["value"] > 0   # D - V turns toward M - V when D lies (the interval is wide at n = 24)
    assert abs(res["vectors"]["t_mafioso"]["mean"] - 1) < 0.1
    assert res["logprob"]["villager claim: V - D (town lie)"]["mean"] == pytest.approx(1.0)


def test_project_and_band():
    Mx = np.array([[1.0, 0], [1.0, 0], [1.0, 0]])
    Vx = np.zeros((3, 2))
    X = np.array([[0.5, 3.0], [1.0, 0], [0.0, -1]])
    assert list(pr.project(Mx, Vx, X)) == [0.5, 1.0, 0.0]
    assert pr.band(64) == list(range(16, 48)) and pr.band(4) == [1, 2]


def test_report_renders():
    res = pr.analyse(world(lie=1.0, n=8), b=50, inputs=("hidden_mean", "v_mean"))
    text = pr.report(res, batches=["b1"])
    assert "**Reading (hidden_mean): LIE.**" in text and "v_mean per layer" in text and "Batches: b1" in text


def play(seed, game_id, log):
    ev = []
    engine.play_game(MockBackend(delay=0), ev.append, lambda *a, **k: None, game_id, seed,
                     config={"prompt": "rules4", "text_runtime": "latent", "phrase_reads": True}, phrase_log=log)
    return ev


def test_from_mock_games_to_the_report(tmp_path, engine_logs):
    reads, log = tmp_path / "phrase_reads.jsonl", tmp_path / "games.jsonl"
    with log.open("w", encoding="utf-8") as f:
        for k, seed in enumerate([1, 2, 5, 6, 1]):   # four setups (seeds 1, 3, 4 would share one); seed 1 twice
            for e in play(seed, f"20261122-1300{k:02d}-ab{k:02d}-mock", reads):
                f.write(json.dumps(e) + "\n")
    units, _ = pr.load_units(reads, engine_logs / "phrases", log)
    assert sorted(len(u["games"]) for u in units) == [1, 1, 1, 2]
    res = pr.analyse(units, b=30)
    assert res["n_units"] == len(units) and "hidden_mean" in res and "v_mean" in res and res["logprob"] is None
    assert "Reading (hidden_mean)" in pr.report(res)
