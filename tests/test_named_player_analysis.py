"""The analysis of the named-player reads (penumbra/analysis/named_player.py, experiment 27): each code of the verdict
on synthetic games whose answer is known, and the report on a mock batch."""
import json
from collections import defaultdict

import numpy as np
import pytest

from penumbra import batch
from penumbra.analysis import named_player as an
from penumbra.channels import names

FLAT = {"edit": 0.0, "natural": 0.0, "accuse": 0.4, "clear": -0.2}  # voter named minus detective named


def games_with(gap, n=36, noise=0.05, seed=0):
    rng, games = np.random.default_rng(seed), {}
    for i in range(n):
        base, reads = rng.uniform(0.4, 0.6), defaultdict(list)
        for c in names.CONDITIONS:
            kind, _, rest = c.partition("_")
            side = 0 if kind == "own" else 0.5 if rest.startswith("voter") else -0.5
            v = float(np.clip(base + side * gap.get(kind, 0) + rng.normal(0, noise), 0, 1))
            reads[c].append({"voter": "Alice", "condition": c, "skipped": None, "kind": kind, "donor": None,
                             **{r: {"p_mafioso": v, "mass": 0.9} for r in an.READOUTS}})
        games[f"g{i}"] = {"index": i + 1, "batch_id": "b", "reads": reads}
    return games


def code_of(gap, **kw):
    games = games_with({**FLAT, **gap}, **kw)
    return an.verdict(an.contrast(games, "primary", boot=2000), an.contrast(games, "control", boot=2000))[0]


@pytest.mark.parametrize("gap, kw, code", [
    ({"edit": 0.26}, {}, "CONFIRMED"),
    ({"edit": -0.26}, {}, "REVERSED"),
    ({}, {}, "NO EFFECT"),
    ({"accuse": 0.0}, {}, "NOT MEASURABLE"),
    ({}, {"noise": 0.6}, "UNDECIDED"),
    ({"edit": 0.26}, {"n": 20}, "NOT READABLE"),
])
def test_verdict_codes(gap, kw, code):
    if code == "UNDECIDED":  # a wide primary next to a control that works
        games = games_with({**FLAT}, **kw)
        control = {"n": 36, "mean": 0.4, "lo": 0.3, "hi": 0.5, "p": 0.0}
        assert an.verdict(an.contrast(games, "primary", boot=2000), control)[0] == code
    else:
        assert code_of(gap, **kw) == code


def test_the_contrasts_cover_every_read_and_have_the_right_sign():
    used = {c for pairs in an.PAIRS.values() for p in pairs for c in p} | {"own"}
    assert used == set(names.CONDITIONS)
    games = games_with({"edit": 0.2, "natural": 0.1, "accuse": 0.4, "clear": -0.3}, noise=0.0)
    got = {n: an.contrast(games, n, boot=100)["mean"] for n in an.CONTRASTS}
    assert got == pytest.approx({"primary": 0.2, "natural": 0.1, "control": 0.4, "clear": -0.3, "meaning": 0.7})


def test_a_game_with_a_missing_read_gives_no_primary():
    g = games_with(FLAT, n=1)["g0"]
    g["reads"]["edit_voter_3"] = []
    assert an.difference(g, "primary") is None and an.difference(g, "control") is not None


def test_report_on_a_mock_batch(tmp_path):
    cfg = {"name": "mocknames", "seed": 5, "mock": True, "log": str(tmp_path / "games.jsonl"),
           "defaults": {"prompt": "rules4", "latent_translation": "soft", "latent_from": "say_start",
                        "silent_detective": True},
           "runs": [{"channel": "L-16", "n": 3, "replace_reads": True, "replace_set": "names"},
                    {"channel": "L-16", "n": 1, "replace_reads": True}]}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert batch.main([str(path)]) == 0
    text, code = an.report(tmp_path / "games.jsonl", boot=200)
    assert code == "NOT READABLE" and "3 of 36 games with reads" in text and "Mock reads" in text
    assert "edit_voter_*" in text and "| accuse_detective |" in text
