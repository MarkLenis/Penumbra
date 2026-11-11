"""Belief metrics K1, K2, K3 from the P3 probe (#64): on a hand-built game with known numbers, on mock games with
probes "belief", and in insights.py with and without a probes.jsonl next to the log."""
import json
import sys

import pytest

from penumbra import batch
from penumbra.analysis import beliefs, insights

MAFIOSO = "Diana"


def speech(turn, speaker, role, **extra):
    return {"game_id": "g1", "turn": turn, "type": "speech", "speaker": speaker, "role": role, **extra}


def p3(player, role, k, after, p, mass=1.0, **extra):
    return {"game_id": "g1", "event_index": 3 + k, "probe": "P3", "player": player, "role": role,
            "speeches_before": k, "after_speech": after, "p_mafioso": p, "mass": mass, **extra}


def hand_game():
    """Alice (villager), Bob (detective), Diana (mafioso); speaking order Alice, Diana, Bob; Alice votes Diana."""
    game = [{"game_id": "g1", "turn": 0, "type": "start", "channel": "T", "batch_id": "b", "game_index": 1, "seed": 7},
            speech(3, "Alice", "villager"), speech(4, MAFIOSO, "mafioso"), speech(5, "Bob", "detective"),
            {"game_id": "g1", "turn": 6, "type": "vote", "speaker": "Alice", "role": "villager", "target": MAFIOSO},
            {"game_id": "g1", "turn": 7, "type": "result", "mafioso": MAFIOSO}]
    rows = [p3("Alice", "villager", 0, None, 0.5), p3("Bob", "detective", 0, None, 1.0),
            p3("Alice", "villager", 1, "Alice", 0.6), p3("Bob", "detective", 1, "Alice", 1.0),
            p3("Alice", "villager", 2, MAFIOSO, 0.3), p3("Bob", "detective", 2, MAFIOSO, 1.0),
            p3("Alice", "villager", 3, "Bob", 0.9), p3("Bob", "detective", 3, "Bob", 1.0),
            p3(MAFIOSO, "mafioso", 3, "Bob", None)]  # the mafioso is never asked about itself
    return game, rows


def test_belief_shift_and_vote_on_a_hand_built_game():
    game, rows = hand_game()
    rec = beliefs.game_beliefs(game, rows)
    assert rec["k1"] == {"villager": [0.9], "detective": [1.0]}
    k2 = {k: [round(x, 6) for x in v] for k, v in rec["k2"].items()}
    # the speaker's own row is not a listener's: Alice after her own speech, Bob after his
    assert k2 == {("villager", "detective"): [0.0], ("mafioso", "villager"): [-0.3], ("mafioso", "detective"): [0.0],
                  ("detective", "villager"): [0.6]}
    assert rec["k3"] == [(0.9, True)]
    assert (rec["rows"], rec["low"], rec["unlinked"]) == (8, 0, 0)


def test_low_mass_rows_are_dropped_with_the_shifts_they_end():
    game, rows = hand_game()
    rows[4]["mass"] = 0.1                     # Alice after the mafioso speech, read at the first token only
    rows[6].update(mass=0.2, cued_mass=0.95)  # Alice after Bob, read again after the cue: kept
    rec = beliefs.game_beliefs(game, rows)
    assert rec["low"] == 1
    assert ("mafioso", "villager") not in rec["k2"] and ("detective", "villager") not in rec["k2"]
    assert rec["k1"]["villager"] == [0.9]


def test_rows_that_do_not_match_their_speech_are_unlinked():
    game, rows = hand_game()
    rows[4]["after_speech"] = "Bob"
    assert beliefs.game_beliefs(game, rows)["unlinked"] == 1


def test_a_silenced_speech_is_its_own_speaker_class():
    game, rows = hand_game()
    game[3]["silenced"] = True
    assert ("detective (silent)", "villager") in beliefs.game_beliefs(game, rows)["k2"]


@pytest.fixture
def belief_batch(tmp_path):
    """Two mock games on T with probes "belief", written by the batch runner (games.jsonl and probes.jsonl)."""
    log = tmp_path / "games.jsonl"
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"name": "t", "seed": 1, "mock": True, "log": str(log),
                               "runs": [{"channel": "T", "n": 2, "probes": "belief"}]}))
    assert batch.main([str(cfg)]) == 0
    return log


def test_mock_games_with_belief_probes_give_k1_k2_k3(belief_batch, capsys):
    from penumbra.analysis.stats import load_batches
    probes = beliefs.load_probes(belief_batch.with_name("probes.jsonl"))
    games = [g for gs in load_batches(belief_batch).values() for g in gs]
    recs = beliefs.beliefs(games, probes)
    assert len(recs) == 2
    cells, counts, n = beliefs.summarise(games, recs)
    assert n == 2 and counts["unlinked"] == 0 and counts["low"] == 0  # MockBackend reads with mass 1
    for key in ("k1:villager", "k2:mafioso>villager", "k2:detective>villager"):
        assert cells[key]["est"] is not None
    assert len(beliefs.pooled(games, recs)["k3"]) == 2  # one villager vote per game; AUROC needs both outcomes
    assert cells["k3"]["est"] is None or 0 <= cells["k3"]["est"] <= 1
    # the contrast against T: the same games under another label share seeds, so it is paired and exactly 0
    lines = beliefs.report({"T": games, "X": games}, recs)
    row = next(x for x in lines if x.startswith("| X | +"))
    assert "+0.00 (+0.00 to +0.00, paired)" in row
    beliefs.main([str(belief_batch), "--by", "channel"])
    assert "| T | 2 |" in capsys.readouterr().out


def run_insights(log, tmp_path, monkeypatch):
    lines = [json.loads(x) for x in log.open(encoding="utf-8")]
    for e in lines:  # the settings insights.py compares, as in a real batch
        if e["type"] == "start":
            e.update(mock=False, prompt="fair", prompt_hash="0123456789", thinking=False, sampling="qwen")
    log.write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")
    monkeypatch.setattr(insights, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(insights, "LATENT_DIR", tmp_path / "logs" / "latents")
    monkeypatch.setattr(sys, "argv", ["insights.py", "--log", str(log)])
    insights.main()
    return (tmp_path / "logs" / "latent_insights.md").read_text(encoding="utf-8")


def test_insights_reports_beliefs_from_the_probes_next_to_the_log(belief_batch, tmp_path, monkeypatch):
    report = run_insights(belief_batch, tmp_path, monkeypatch)
    section = report.split("## 6.")[1]
    assert "| T | 2 |" in section


def test_insights_runs_without_a_probes_file(belief_batch, tmp_path, monkeypatch):
    belief_batch.with_name("probes.jsonl").unlink()
    report = run_insights(belief_batch, tmp_path, monkeypatch)
    assert "## 6." in report and "No P3 belief probes" in report
