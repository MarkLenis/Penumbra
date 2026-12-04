"""The analysis of the replacement reads (penumbra/analysis/replacement.py, experiment 20): the contrasts and each code
of the verdict on synthetic games whose answer is known, and the report on a mock batch."""
import json
from collections import defaultdict

import numpy as np
import pytest

from penumbra import batch
from penumbra.analysis import replacement as rp
from penumbra.channels import replace


def games_with(p, n=72, noise=0.02, seed=0):
    """n synthetic games: p {condition: p(mafioso)} plus per-game noise, one villager voter each."""
    rng = np.random.default_rng(seed)
    games = {}
    for i in range(n):
        base = rng.uniform(-0.1, 0.1)
        reads = defaultdict(list)
        for c in rp.CONDITIONS:
            v = float(np.clip(p[c] + base + rng.normal(0, noise), 0, 1))
            reads[c].append({"voter": "Alice", "condition": c, "skipped": None,
                             "vote_forced": {"p_mafioso": v, "mass": 0.9}, "p3": {"p_mafioso": v, "mass": 0.9},
                             "vote_sampled": {"target": "Diana", "for_mafioso": v > 0.5}})
        games[f"g{i}"] = {"index": i + 1, "seed": i, "batch_id": "b", "mafioso": "Diana", "real": {"Alice": "Diana"},
                          "reads": reads, "done": True}
    return games


BASE = {"own": 0.5, "confess": 0.95, "zeros": 0.5, "none": 0.5, "noise": 0.5, "villager_other": 0.5,
        "mafioso_other": 0.5}


def code_of(p, n=72, **kw):
    games = rp.reaching(games_with(p, n, **kw))
    return rp.verdict(rp.contrasts(games, boot=2000), len(games), rp.MIN_GAMES[2])[0]


def test_conditions_match_the_channel():
    assert rp.CONDITIONS == replace.CONDITIONS


@pytest.mark.parametrize("p, n, code", [
    (BASE, 40, "NOT READABLE"),
    ({**BASE, "confess": 0.5}, 72, "SLOT NOT READ"),
    ({**BASE, "mafioso_other": 0.35}, 72, "CONTENT USED"),
    ({**BASE, "mafioso_other": 0.65}, 72, "CONTENT USED"),
    ({**BASE, "villager_other": 0.3}, 72, "ROLE-LIKE"),
    (BASE, 72, "NOT USED"),
])
def test_verdict_codes(p, n, code):
    assert code_of(p, n) == code


def test_undecided_when_the_intervals_are_wide():
    assert code_of(BASE, 72, noise=0.4) == "UNDECIDED"


def test_content_direction_and_arrival():
    games = rp.reaching(games_with({**BASE, "mafioso_other": 0.35, "none": 0.8}))
    c = rp.contrasts(games, boot=2000)
    assert "gives the mafioso away" in rp.verdict(c, len(games))[1]
    assert rp.arrival(c) == "the vote moves with none against own"
    assert rp.arrival(rp.contrasts(rp.reaching(games_with(BASE)), boot=2000)).startswith("zeros, none and noise: no")


def test_a_game_without_a_needed_read_does_not_reach_the_verdict():
    games = games_with(BASE, n=3)
    games["g0"]["reads"]["mafioso_other"][0]["skipped"] = "no donor"
    games["g1"]["reads"].pop("confess")
    assert sorted(rp.reaching(games)) == ["g2"]


def test_sampled_pairs_by_voter():
    games = games_with({**BASE, "none": 0.9, "own": 0.1}, n=10, noise=0.0)
    s = rp.sampled(games, "none")
    assert s["n"] == 10 and s["only_a"] == 10 and s["only_b"] == 0 and s["p"] < 0.01


def test_report_on_a_mock_batch(tmp_path):
    conf = tmp_path / "rr.json"
    conf.write_text(json.dumps({"name": "rrmock", "seed": 3, "mock": True,
                                "defaults": {"prompt": "rules4", "latent_translation": "soft", "silent_detective": True,
                                             "speaking_order": "balanced"},
                                "runs": [{"channel": "L-16", "n": 4, "latent_from": "say_start",
                                          "replace_reads": True}]}), encoding="utf-8")
    log = tmp_path / "out" / "games.jsonl"
    assert batch.main([str(conf), "--log", str(log)]) == 0
    text, code = rp.report(log, min_games=4, boot=500)
    assert code in ("SLOT NOT READ", "CONTENT USED", "ROLE-LIKE", "NOT USED", "UNDECIDED")
    assert text.startswith(f"**Verdict: {code}.**") and "4 games with reads, 4 with every read" in text
    assert "The own read's sampled vote equals the real vote in" in text
    assert "mafioso_other: 4 reads from" in text and "villager_other: 4 reads from" in text
    assert "this verdict is final" in text or "play games 37-72" in text
    text, code = rp.report(log, min_games=5, boot=500)
    assert code == "NOT READABLE"
    assert rp.MIN_GAMES == {1: 27, 2: 54} and rp.STAGES == {1: 36, 2: 72}


def test_stages_read_their_games():
    games = games_with(BASE, n=72)
    assert rp.next_step("UNDECIDED", 1).startswith("Stage 1 is undecided") and "final" in rp.next_step("UNDECIDED", 2)
    assert "final" in rp.next_step("NOT USED", 1)
    assert len([g for g in games.values() if g["index"] <= rp.STAGES[1]]) == 36
