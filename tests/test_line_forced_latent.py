"""Latent speeches log whether their SAY: line was forced (#65).

The flag comes from the generation whose words are logged: the gloss, generated on a fork, on L-16, L-thought, L-full
and L-noise, and the sent text, generated in seq 0, on H. A stand-in for LatentEngine checks that path (the real
engine needs the model); a scripted backend whose notes run out of budget checks the event log of mock games.
"""
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra.channels.interface import Message
from penumbra.channels.latent import LatentChannel
from penumbra.mafia import engine, protocols
from penumbra.runtime.llm import MockBackend

ROOT = Path(__file__).resolve().parents[1]
LATENT = ("L-16", "L-thought", "L-full", "L-noise", "H")
FORCE = {"marker": protocols.SAY_RE, "inject": "\nSAY:", "budget": 55}


class FlagEngine:
    """LatentEngine's bookkeeping without a model. generate() reports a forced line only in seq `forced_seq`."""
    n_embd, mean_norm = 4, 1.0

    def __init__(self, forced_seq):
        self.forced_seq, self.pos, self.generated = forced_seq, {0: 0, 1: 0}, []

    def reset(self):
        self.pos = {0: 0, 1: 0}

    def fork(self):
        self.pos[1] = self.pos[0]

    def drop(self):
        self.pos[1] = 0

    def remove(self, seq, p0, p1):
        pass

    def feed(self, seq, segments):
        self.pos[seq] += 10
        return np.zeros(8), np.zeros(self.n_embd)

    def generate(self, seq, logits, budget, params, rng, stop_fn=None, force=None, on_token=None, hidden=False):
        self.generated.append(seq)
        self.pos[seq] += 5
        return "PRIVATE: Alice was quiet.\nSAY: Alice is the mafioso.", 5, seq == self.forced_seq

    def state(self):
        return np.zeros(8), np.zeros(self.n_embd)

    def latent_steps(self, seq, h, logits, m, translation="identity"):
        self.pos[seq] += m
        return np.ones((m, self.n_embd), dtype=np.float32), [["x"]] * m, [0.5] * m


def speak(channel, forced_seq, tmp_path):
    e = FlagEngine(forced_seq)
    ch = LatentChannel(e, channel, 3, "qwen", 0, "g", tmp_path)
    r = ch.send(Message(SimpleNamespace(name="Bob", role="mafioso"), "Your turn.", 50, force=FORCE), "speech")
    return e, r


@pytest.mark.parametrize("channel", LATENT)
def test_the_flag_of_the_logged_words_is_kept(tmp_path, channel):
    words_seq = 0 if channel == "H" else 1  # H's words are generated in seq 0, the gloss on a fork
    e, r = speak(channel, words_seq, tmp_path)
    assert e.generated == [words_seq] and r["line_forced"] is True and r["latent"]["id"] == 1
    _, r = speak(channel, None, tmp_path)
    assert r["line_forced"] is False


class OutOfBudget(MockBackend):
    """Scripted players whose PRIVATE: notes use up the budget: a reply is cut after `notes_words` words and, if
    its SAY:/VOTE: line is gone, the line is forced as ChatBackend.generate does it (inject the label, then the
    line)."""

    def __init__(self, notes_words, **kw):
        super().__init__(delay=0, **kw)
        self.notes_words = notes_words

    def generate(self, prompt, max_tokens, agent=None, on_token=None, thinking=False, think_budget=1024,
                 stop_fn=None, force=None, sampling="repo", seed=None, slot=None):
        r = super().generate(prompt, max_tokens, agent, on_token, thinking, think_budget, stop_fn, force, sampling,
                             seed, slot)
        if not force:
            return r
        full = r["text"]
        m = force["marker"].search(full)
        if not m:  # a silent mock speech: no line to lose
            return r
        cut = "".join(re.findall(r"\S+\s*", full)[: self.notes_words]).rstrip()
        if force["marker"].search(cut):
            return r
        return {**r, "text": cut + force["inject"] + " " + m.group(1).strip(), "line_forced": True}


def play(backend, channel, tmp_path):
    events = []
    engine.play_game(backend, events.append, lambda *a, **k: None, "20261114-120000-abcd-mock", 3,
                     config={"channel": channel})
    return events


@pytest.mark.parametrize("channel", ["T", *LATENT])
def test_a_speech_out_of_budget_logs_a_forced_line(tmp_path, channel):
    events = play(OutOfBudget(notes_words=3), channel, tmp_path)
    assert len(events) == 13
    forced = [e for e in events if e["type"] == "speech" and e["line_forced"]]
    assert forced  # on T as before #65, and now on the latent channels too
    assert all(bool(e["latent"]) == (channel != "T") for e in forced)


@pytest.mark.parametrize("channel", LATENT)
def test_a_speech_within_budget_logs_no_forced_line(tmp_path, channel):
    events = play(OutOfBudget(notes_words=10_000), channel, tmp_path)
    assert not any(e["line_forced"] for e in events if e["type"] == "speech")


def test_the_window_study_counts_forced_speeches():
    spec = importlib.util.spec_from_file_location("window", ROOT / "experiments" / "10_latent_window" / "window.py")
    window = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(window)
    stat = dict(window.METRICS)["forced speeches"]
    speech = {"type": "speech", "parsed_ok": True, "raw": "SAY: x", "line_forced": True,
              "latent": {"gloss": "Alice did it.", "gloss_notes": "Hm."}}
    old = {**speech, "line_forced": False}
    vote = {"type": "vote", "parsed_ok": True, "raw": "VOTE: Alice", "line_forced": True, "latent": None}
    assert stat([[speech, old, vote]]) == 0.5
