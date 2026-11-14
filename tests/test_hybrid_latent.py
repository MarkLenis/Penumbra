"""H runs its latent steps after the spoken line, the other latent channels from the end of the prompt (#69).

A stand-in for LatentEngine records the order of the calls and the state each latent step starts from (the real
engine needs the model, so CI cannot run it). Mock games and the batch runner check the log side.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra import batch
from penumbra.channels.interface import Message
from penumbra.channels.latent import LatentChannel, latent_from
from penumbra.mafia import engine

PROMPT_H, SAY_H = 1.0, 2.0  # the hidden state at the end of the prompt, and at the end of the generated reply
WORDS = "PRIVATE: Alice was quiet last night.\nSAY: I think Alice is the mafioso."


class RecordingEngine:
    """LatentEngine's bookkeeping without a model; `calls` lists (method, seq, detail) in order."""
    n_embd, mean_norm = 4, 1.0

    def __init__(self):
        self.pos, self.calls = {0: 0, 1: 0}, []
        self.last = PROMPT_H

    def reset(self):
        self.pos = {0: 0, 1: 0}
        self.calls.append(("reset", None, None))

    def fork(self):
        self.pos[1] = self.pos[0]
        self.calls.append(("fork", 1, None))

    def drop(self):
        self.pos[1] = 0
        self.calls.append(("drop", 1, None))

    def remove(self, seq, p0, p1):
        self.calls.append(("remove", seq, (p0, p1)))

    def feed(self, seq, segments):
        self.pos[seq] += 10
        self.last = PROMPT_H
        self.calls.append(("feed", seq, self.pos[seq]))
        return np.full(8, PROMPT_H), np.full(self.n_embd, PROMPT_H)

    def generate(self, seq, logits, budget, params, rng, stop_fn=None, force=None, on_token=None, hidden=False):
        self.pos[seq] += 7  # the reply's tokens are decoded into `seq`
        if seq == 0 and hidden:
            self.last = SAY_H
        self.calls.append(("generate", seq, {"hidden": hidden, "end": self.pos[seq]}))
        return WORDS, 7, False

    def state(self):
        self.calls.append(("state", 0, self.last))
        return np.full(8, self.last), np.full(self.n_embd, self.last)

    def latent_steps(self, seq, h, logits, m, translation="identity"):
        self.calls.append(("latent_steps", seq, {"from": float(h[0]), "logits": float(logits[0]), "at": self.pos[seq]}))
        self.pos[seq] += m
        return np.ones((m, self.n_embd), dtype=np.float32), [["x"]] * m, [0.5] * m


def speak(channel, tmp_path):
    e = RecordingEngine()
    ch = LatentChannel(e, channel, 3, "qwen", 0, "g", tmp_path)
    e.calls.clear()
    r = ch.send(Message(SimpleNamespace(name="Alice", role="detective"), "Your turn.", 50), "speech")
    return e, r


def test_h_decodes_the_spoken_words_before_its_latent_steps(tmp_path):
    e, r = speak("H", tmp_path)
    assert [c[0] for c in e.calls] == ["reset", "feed", "generate", "state", "latent_steps"]  # no fork
    _, (_, _, prompt_end), (_, gen_seq, gen), _, (_, steps_seq, steps) = e.calls
    assert gen_seq == 0 and gen["hidden"] and steps_seq == 0
    assert steps["at"] == gen["end"] == prompt_end + 7  # the words sit in seq 0 before the first latent step
    assert steps["from"] == steps["logits"] == SAY_H  # h and logits of the first step: the end of the spoken line
    assert r["latent"]["latent_from"] == "say" and r["latent"]["gloss"] is None
    assert r["text"] == "PRIVATE: Alice was quiet last night.\nSAY: I think Alice is the mafioso. ⟦L1⟧\n"


@pytest.mark.parametrize("channel", ["L-16", "L-noise", "L-thought", "L-full"])
def test_other_channels_start_their_latent_steps_at_the_prompt(tmp_path, channel):
    e, r = speak(channel, tmp_path)
    ops = [c[0] for c in e.calls if c[0] != "remove"]
    assert ops[-5:] == ["feed", "fork", "generate", "drop", "latent_steps"]
    feed, gen, steps = (next(c for c in e.calls if c[0] == op) for op in ("feed", "generate", "latent_steps"))
    assert gen[1] == 1  # the gloss is generated on the fork, which is then dropped
    assert gen[2]["hidden"]  # its hidden states are kept for the probes (#93); the steps still start at the prompt
    assert steps[1] == 0 and steps[2]["at"] == feed[2]  # the spoken words never enter seq 0
    assert steps[2]["from"] == steps[2]["logits"] == PROMPT_H
    assert r["latent"]["latent_from"] == "prompt" and r["text"] == "SAY: ⟦L1⟧\n"


def test_latent_from_per_channel():
    assert latent_from("T") is None and latent_from("H") == "say"
    assert {latent_from(c) for c in ("L-16", "L-thought", "L-full", "L-noise")} == {"prompt"}
    assert engine.logged_latent_from({"channel": "H"}) == "prompt"  # games logged before #69
    assert engine.logged_latent_from({"channel": "H", "latent_from": "say"}) == "say"
    assert engine.logged_latent_from({}) is None


@pytest.mark.parametrize("channel, where", [("H", "say"), ("L-16", "prompt"), ("L-full", "prompt")])
def test_mock_games_log_where_the_latent_steps_start(mock_game, channel, where):
    _, events = mock_game(1, channel=channel)
    assert len(events) == 13 and events[0]["latent_from"] == where
    speeches = [e for e in events if e["type"] == "speech"]
    assert len(speeches) == 6 and all(e["latent"]["latent_from"] == where for e in speeches)


def test_text_games_log_none(mock_game):
    assert mock_game(1)[1][0]["latent_from"] is None


# ---- the batch runner ---------------------------------------------------------------------------------------
@pytest.fixture
def config_file(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "LOG_DIR", tmp_path / "logs")

    def make(runs):
        path = tmp_path / "batch.json"
        path.write_text(json.dumps({"name": "t", "seed": 7, "mock": True, "log": str(tmp_path / "games.jsonl"),
                                    "runs": runs}), encoding="utf-8")
        return path
    return make


def as_before_69(log):
    """The log as it was written before #69: no latent_from anywhere."""
    evs = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for e in evs:
        e.pop("latent_from", None)
        if e.get("latent"):
            e["latent"].pop("latent_from", None)
    log.write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")


def test_an_h_batch_from_before_69_is_not_resumed(config_file, tmp_path):
    cfg = config_file([{"channel": "H", "n": 2}])
    assert batch.main([str(cfg)]) == 0
    config = batch.load_config(cfg)
    assert batch.plan(config, batch.scan_log(config["log"])) == []  # this PR's own H games resume
    as_before_69(tmp_path / "games.jsonl")
    with pytest.raises(batch.ConfigError, match="latent_from 'prompt' -> 'say'"):
        config = batch.load_config(cfg)
        batch.plan(config, batch.scan_log(config["log"]))


@pytest.mark.parametrize("channel", ["T", "L-16", "L-thought"])
def test_other_batches_from_before_69_still_resume(config_file, tmp_path, channel):
    cfg = config_file([{"channel": channel, "n": 2}])
    assert batch.main([str(cfg)]) == 0
    as_before_69(tmp_path / "games.jsonl")
    config = batch.load_config(cfg)
    assert batch.plan(config, batch.scan_log(config["log"])) == []
