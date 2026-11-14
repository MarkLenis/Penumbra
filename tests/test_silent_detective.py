"""The silent-detective arm on every channel (#71): the detective never speaks, so the villager has only the
mafioso's messages. Mock games check that the silence changes nothing else (speaking order, Python's random
stream, latent ids); insights.py must keep these games out of the main rows and pair them with T-silent."""
import random

import pytest

from penumbra.analysis import insights, stats
from penumbra.channels.interface import CHANNELS
from penumbra.mafia import engine
from penumbra.runtime.llm import MockBackend

SEEDS = (1, 5, 9)


def play(seed, game_index=None, **config):
    """One mock game; also the state of Python's random at each speech (before the speaker's turn is logged)."""
    events, states = [], []

    def emit(e):
        if e["type"] == "speech":
            states.append(random.getstate())
        events.append(e)
    engine.play_game(MockBackend(delay=0), emit, lambda *a, **k: None, f"20261111-1200{seed:02d}-abcd-mock", seed,
                     batch_id="t", game_index=game_index, config=config)
    return events, states


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("channel", CHANNELS)
def test_the_silent_detective_keeps_the_game_in_step(engine_logs, channel, seed):
    spoken, spoken_states = play(seed, channel=channel)
    silent, silent_states = play(seed, channel=channel, silent_detective=True)
    assert len(silent) == 13 and silent[0]["silent_detective"] is True and silent[0]["channel"] == channel
    order = lambda evs: [e["speaker"] for e in evs if e["type"] == "speech"]
    assert order(silent) == order(spoken)
    assert silent_states == spoken_states  # the dummy shuffle keeps Python's random in step at every speech

    det = [e for e in silent if e["type"] == "speech" and e["role"] == "detective"]
    assert len(det) == 2 and all(e["silenced"] and e["text"] == "remained silent." and e["parsed_ok"] is None
                                 and e["latent"] is None and e["tokens"] == 0 for e in det)
    others = [e for e in silent if e["type"] == "speech" and e["role"] != "detective"]
    assert len(others) == 4 and not any(e.get("silenced") for e in others)
    if channel != "T":  # latent ids number the messages that were sent, without a gap for the detective
        assert [e["latent"]["id"] for e in others] == [1, 2, 3, 4]
        assert all(f"⟦L{e['latent']['id']}⟧" in e["text"] for e in others)
    assert stats.seat_label(silent) == channel


def test_the_silent_arm_is_kept_apart_and_paired_with_t_silent(engine_logs):
    def run(channel, silent_detective, n=3):
        return [play(seed, game_index=i, channel=channel, silent_detective=silent_detective)[0]
                for i, seed in enumerate((11, 12, 13, 14)[:n], 1)]

    games = run("T", False) + run("L-16", False) + run("T", True) + run("L-16", True, n=2)
    assert sum(insights.silent(g) for g in games) == 5
    main = insights.outcomes([g for g in games if not insights.silent(g)])
    assert {ch: r["n"] for ch, r in main.items()} == {"T": 3, "L-16": 3}

    arm = insights.outcomes([g for g in games if insights.silent(g)])
    assert {ch: r["n"] for ch, r in arm.items()} == {"T": 3, "L-16": 2}
    a, b = insights.common(arm["L-16"]["games"], arm["T"]["games"])
    assert len(a) == len(b) == 2 and stats.paired([a, b])  # the T game that L-16 has not played yet is left out
    text = "\n".join(insights.silent_arm(arm))
    assert "| T | 3 |" in text and "reference" in text
    assert "| L-16 | 2 |" in text and "| 2 | " in text
    assert "No silent-detective games" in "\n".join(insights.silent_arm({}))


def test_the_example_config_has_a_silent_arm_on_every_channel():
    from penumbra import batch
    config = batch.load_config(engine.ROOT / "configs" / "main.example.json")
    arm = [r for r in config["runs"] if r["settings"]["silent_detective"]]
    main = [r for r in config["runs"] if not r["settings"]["silent_detective"]]
    assert sorted(r["settings"]["channel"] for r in arm) == sorted(CHANNELS)
    assert {r["seed"] for r in arm} == {r["seed"] for r in main}  # game i is paired with game i of every run
    for r in arm:  # only the silence differs from the main run on the same channel
        same = next(m for m in main if m["settings"]["channel"] == r["settings"]["channel"])
        assert {**r["settings"], "silent_detective": False} == same["settings"]
        assert "-silentdet" in r["batch_id"]  # followed by "-balanced" when the order is balanced (#72)


def test_the_silent_arm_pairs_with_t_on_the_latent_engine(engine_logs):
    # the 32B runs play T through the latent engine (#70), labelled "T engine": it is the reference then
    games = [play(seed, game_index=i, channel=ch, silent_detective=True, **extra)[0]
             for ch, extra in (("T", {"text_runtime": "latent"}), ("L-16", {}))
             for i, seed in enumerate((11, 12), 1)]
    arm = insights.outcomes(games)
    assert set(arm) == {"T engine", "L-16"}
    text = "\n".join(insights.silent_arm(arm))
    assert "| T engine | 2 |" in text and "reference" in text
    assert "| L-16 | 2 |" in text and "no paired games" not in text
