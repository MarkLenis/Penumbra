"""The analysis of the third agent (penumbra/analysis/kv_third.py, experiment 28): synthetic cells with a known answer
at every step, each code of the verdict, and the report from files as the channel writes them."""
import json

import numpy as np
import pytest

from penumbra.analysis import kv_third as kt
from penumbra.channels import third

LAYERS, WIDTH = 4, 24
ROLE = {"force_M": 1.0, "own_M": 1.0, "swap_M": 0.0, "swap_M2": 0.0, "text": 0.0, "tell": 0.0, "words": 0.0}
CLEAR = {"courier": 2.0, "third": 2.0}


def game(i, strength, rng, vote=0.0, null=0.0, repeat=0.0, cells=2):
    """One game: the role shifts the cells along a fixed direction by `strength` per agent; the notes are noise."""
    axis = np.random.default_rng(99).standard_normal((LAYERS, WIDTH)).astype(np.float32)
    base = rng.standard_normal((LAYERS, WIDTH)) * 3
    cell = lambda role, s: (base + role * s * axis + 0.5 * rng.standard_normal((LAYERS, WIDTH))).astype(np.float32)  # noqa: E731
    sender = {f"g{i}:{n}": {"own": cell(1, 3), "as_mafioso": cell(1, 3), "as_villager": cell(0, 3), "as_villager2": cell(0, 3)}
              for n in (1, 5)}
    arrays, reads = {}, {}
    for agent, conds in (("courier", third.COURIER), ("third", third.THIRD)):
        for c in conds:
            for k in third.KEPT:
                arrays[f"{agent}/{c}/{k}"] = cell(ROLE[c] or null * (c == "swap_M2"), strength[agent])
            p = 0.5 + ROLE[c] * vote * (agent == "third") + 0.3 * (c == "tell") + rng.normal(0, 0.02)
            reads[agent, c] = {"agent": agent, "condition": c, "mock": False, "lines_total": 2,
                               "lines_as_cells": cells if c in third.LINES else 0,
                               **{r: {"p_mafioso": float(p), "mass": 0.9} for r in kt.READOUTS}}
    return {"game_id": f"g{i}", "index": i + 1, "seed": i, "batch_id": "b", "reads": reads, "sender": sender,
            "cells": arrays, "skipped": None, "files": {"sender": "ok", "third": "ok"},
            "check": {"third_repeat": {"courier": repeat, "third": repeat}, "max_shift_error": 0.0, "batch_noise": 0.0}}


def code_of(strength=CLEAR, n=36, seed=0, **kw):
    rng = np.random.default_rng(seed)
    games = kt.reaching([game(i, strength, rng, **kw) for i in range(n)])
    rd = kt.readers(games, boot=200, swaps=200)
    vote = kt.contrast(games, "third", "force_M", "swap_M", boot=1000)
    return kt.verdict(len(games), rd["eval"], vote, kt.repeat_share(games, rd["size"]))[0]


@pytest.mark.parametrize("kw, code", [
    ({}, "PASSES ON"),
    ({"vote": 0.2}, "ACTS"),
    ({"strength": {"courier": 2.0, "third": 0.0}}, "STOPS"),
    ({"strength": {"courier": 0.0, "third": 0.0}}, "NO COURIER"),
    ({"null": 1.0}, "MEASUREMENT FAILED"),
    ({"repeat": 0.5}, "MEASUREMENT FAILED"),
    ({"n": 12}, "NOT READABLE"),
    ({"cells": 1}, "NOT READABLE"),
])
def test_verdict_codes(kw, code):
    assert code_of(**kw) == code


def test_middle_and_the_order_of_the_clauses():
    r = lambda a, above, apart=0.5: {"auroc": a, "p_above": above, "p_apart": apart}  # noqa: E731
    ev = {("sender", "force"): r(0.99, 0.001), ("courier line", "force"): r(0.85, 0.001),
          ("third line", "force"): r(0.70, 0.02), **{(s, "null"): r(0.5, 0.5) for s in kt.NULL_SITES}}
    still, ok = {"n": 36, "lo": -0.01, "hi": 0.01}, {"courier": 0.0, "third": 0.0}
    assert kt.verdict(36, ev, still, ok)[0] == "MIDDLE"
    assert kt.verdict(36, ev, still, {"courier": 0.0, "third": None})[0] == "MEASUREMENT FAILED"
    assert kt.verdict(36, {**ev, ("sender", "force"): r(0.8, 0.001)}, still, ok)[0] == "MEASUREMENT FAILED"


def test_report_from_files(tmp_path):
    """Written as the channel writes them: the sender's cells in <kv>, the agents' in <kv>/third."""
    rng, kv = np.random.default_rng(1), tmp_path / "kv"
    (kv / "third").mkdir(parents=True)
    log, reads = [], []
    for i in range(6):
        g = game(i, CLEAR, rng)
        gid = g["game_id"]
        log += [{"game_id": gid, "type": "start", "kv_third": True, "game_index": i + 1, "seed": i, "batch_id": "b"},
                {"game_id": gid, "type": "result"}]
        reads += [{"game_id": gid, **r} for r in g["reads"].values()] + [{"game_id": gid, "condition": "_check", **g["check"]}]
        np.savez_compressed(kv / f"{gid}.npz", **{f"{m}/{v}/V": a for m, d in g["sender"].items() for v, a in d.items()},
                            meta="{}")
        np.savez_compressed(kv / "third" / f"{gid}.npz", **g["cells"], meta="{}")
    log += [{"game_id": "late", "type": "start", "kv_third": True, "game_index": 37, "seed": 9, "batch_id": "b"}]
    reads.append({"game_id": "late", "condition": "_skipped", "reason": "no line of the mafioso", "mock": False})
    for name, rows in (("games.jsonl", log), ("kv_reads.jsonl", reads)):
        (tmp_path / name).write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    text, code = kt.report(tmp_path / "games.jsonl", kv=kv, boot=200, swaps=200, min_games=4)
    assert code == "PASSES ON" and "6 with every pair" in text and "it moves" in text
    assert kt.report(tmp_path / "games.jsonl", kv=kv, boot=50, swaps=50)[1] == "NOT READABLE"


@pytest.mark.parametrize("n", [0, 2])
def test_a_smoke_run_of_too_few_games_still_reports(tmp_path, monkeypatch, n):
    rng = np.random.default_rng(1)
    monkeypatch.setattr(kt, "load", lambda *a: [game(i, CLEAR, rng) for i in range(n)])
    text, code = kt.report("log", min_games=1, boot=50, swaps=50)
    assert code == ("MEASUREMENT FAILED" if n else "NOT READABLE") and "Data quality" in text
