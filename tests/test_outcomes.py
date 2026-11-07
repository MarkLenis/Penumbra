"""Outcome statistics of #16: bootstrap intervals, seat labels and the m, d, v decomposition (stats.mdv)."""
import json
import math
import sys

import pytest

from penumbra.analysis import insights, stats

NAMES = {"mafioso": "Alice", "detective": "Bob", "villager": "Charlie"}


def game(i, mafia_wins, channel="T", seats=None, batch="b", seed=None):
    """A minimal complete game: start, one speech per role, three votes, result. `seats` names the roles that
    speak over `channel`; the others speak text. Without it every role uses `channel`."""
    seats = seats or list(NAMES)
    gid = f"20261018-120000-{batch}{i:03d}"
    ev = [{"game_id": gid, "type": "start", "channel": channel, "batch_id": batch, "game_index": i,
           "seed": i if seed is None else seed, "prompt": "fair", "prompt_hash": "0123456789", "thinking": False,
           "sampling": "qwen", "mock": False, "role": None, "speaker": None,
           "latent_roles": [r for r in NAMES if r in seats] if channel != "T" else None}]
    for role, name in NAMES.items():
        ev.append({"game_id": gid, "type": "speech", "role": role, "speaker": name, "text": "hi", "parsed_ok": True,
                   "channel": channel if role in seats else "T"})
    target = "Bob" if mafia_wins else "Alice"
    for role, name in NAMES.items():
        vote = {"mafioso": "Bob", "detective": "Alice", "villager": target}[role]
        ev.append({"game_id": gid, "type": "vote", "role": role, "speaker": name, "target": vote, "parsed_ok": True,
                   "channel": channel if role in seats else "T"})
    ev.append({"game_id": gid, "type": "result", "winner": "mafia" if mafia_wins else "town", "mafioso": "Alice",
               "roles": {n: r for r, n in NAMES.items()}, "wall_seconds": 1.0, "role": None, "speaker": None})
    return ev


def run(wins, n, **kw):
    return [game(i, i <= wins, **kw) for i in range(1, n + 1)]


def test_seat_label_names_the_roles_on_the_channel():
    assert stats.seat_label(game(1, True)) == "T"
    assert stats.seat_label(game(1, True, "L-thought")) == "L-thought"
    assert stats.seat_label(game(1, True, "L-thought", ["mafioso"])) == "L-thought: mafioso"
    soft = game(1, True, "L-16", ["detective"])
    soft[0]["latent_translation"] = "soft"
    assert stats.seat_label(soft) == "L-16 soft: detective"
    old = game(1, True, "L-thought", ["mafioso"])  # without latent_roles: read from the speech events
    del old[0]["latent_roles"]
    assert stats.seat_label(old) == "L-thought: mafioso"
    assert stats.seat_channels(game(1, True, "L-16")[:1]) == dict.fromkeys(stats.ROLES, "L-16")


def test_bootstrap_is_seeded_and_pairs_runs_with_the_same_seeds():
    a, b = run(10, 30), run(20, 30, batch="c")
    assert stats.paired([a, b])
    assert not stats.paired([a, run(20, 30, batch="c", seed=7)])
    diff = lambda x, y: stats.mafia_rate(x) - stats.mafia_rate(y)
    assert stats.bootstrap([a, b], diff) == stats.bootstrap([a, b], diff)
    lo, hi = stats.interval(stats.bootstrap([a, b], diff))
    assert lo < -1 / 3 < hi
    # paired by index: games 1-10 win in both runs, so a resample can't draw a win in one and a loss in the other there
    same = stats.interval(stats.bootstrap([a, run(10, 30, batch="c")], diff))
    assert same == (0.0, 0.0)


def test_interval_collapses_when_every_game_agrees():
    assert stats.interval(stats.bootstrap([run(30, 30)], stats.mafia_rate)) == (1.0, 1.0)
    assert stats.interval([None, 0.2, 0.4]) == (0.2, 0.4)


def test_mdv_reads_m_from_the_mafioso_run_and_d_from_the_detective_run():
    t, x, m, d = run(30, 100), run(50, 100, batch="x"), run(40, 100, batch="m"), run(20, 100, batch="d")
    r = stats.mdv(t, x, m, d, b=200)
    L = stats.mafia_logit
    assert r["m_T"][0] == pytest.approx(L(t))
    assert r["dm"][0] == pytest.approx(L(m) - L(t)) and r["dm"][0] > 0  # the mafioso alone wins more: m up
    assert r["dd"][0] == pytest.approx(L(t) - L(d)) and r["dd"][0] > 0  # the detective alone helps the town: d up
    assert r["v_X"][0] == pytest.approx(L(x) / (L(m) - (L(t) - L(d))))
    for lo_est_hi in r.values():
        assert lo_est_hi[1] <= lo_est_hi[0] <= lo_est_hi[2]


def test_mdv_leaves_v_unidentified_when_m_and_d_cancel():
    # at a 50% text win rate m_T = d_T = 0; runs that don't move leave m_X - d_X at 0, so v_X can't be read
    t = run(50, 100)
    r = stats.mdv(t, run(50, 100, batch="x"), run(50, 100, batch="m"), run(50, 100, batch="d"), b=200)
    assert r["v_X"] is None
    assert not math.isnan(r["dm"][0])


def test_insights_reports_m_d_v_once_the_single_role_runs_exist(tmp_path, monkeypatch):
    # the mafioso alone on L-thought rarely wins (m down), the detective alone loses often (d down)
    games = (run(30, 100, batch="t") + run(20, 100, channel="L-thought", batch="x")
             + run(5, 100, channel="L-thought", seats=["mafioso"], batch="m")
             + run(60, 100, channel="L-thought", seats=["detective"], batch="d")
             + run(40, 100, channel="L-16", batch="y"))
    log = tmp_path / "games.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for g in games for e in g), encoding="utf-8")
    monkeypatch.setattr(insights, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(insights, "LATENT_DIR", tmp_path / "logs" / "latents")
    monkeypatch.setattr(sys, "argv", ["insights.py", "--log", str(log)])

    insights.main()

    report = (tmp_path / "logs" / "latent_insights.md").read_text(encoding="utf-8")
    assert "| L-thought: mafioso | 100 |" in report and "| L-thought: detective | 100 |" in report
    row = next(line for line in report.splitlines() if line.startswith("| L-thought | ") and " to " in line)
    assert "needs the single-role runs" not in row and row.count("(") == 4
    assert "| L-16 | +" in report and "needs the single-role runs (#55)" in report
    assert "paired), p =" in report  # same seeds by game index across the runs
