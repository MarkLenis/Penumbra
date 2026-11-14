"""T through the latent engine (text_runtime "latent", #70) and the A/A check of the two runtimes.

Mock games check the event log; a stand-in for LatentEngine checks what EngineTextChannel feeds it and that it
keeps TextChannel's re-ask of a copied speech (the real engine needs the model, so CI cannot run it).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra import batch
from penumbra.analysis import stats
from penumbra.channels.interface import Message, TextChannel
from penumbra.channels import tensors
from penumbra.channels.latent import EngineTextChannel, LatentEngine
from penumbra.mafia import engine, protocols
from penumbra.runtime.llm import CHAT_PREFIX, CHAT_SUFFIX, MockBackend

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "11_aa_runtime"))

import compare  # noqa: E402

TYPES = ["start", "night", "night"] + ["speech"] * 6 + ["vote"] * 3 + ["result"]


def test_latent_runtime_game_has_the_log_of_a_text_game(mock_game):
    _, latent = mock_game(3, text_runtime="latent")
    _, backend = mock_game(3)
    assert [e["type"] for e in latent] == TYPES
    assert latent[0]["text_runtime"] == "latent" and backend[0]["text_runtime"] == "backend"
    assert {e["channel"] for e in latent} == {"T"} and all(e.get("latent") is None for e in latent)
    for a, b in zip(latent, backend):  # same fields on every event; only the start event's text_runtime differs
        assert set(a) == set(b)
    # in mock mode the scripted backend answers on both runtimes: same seed, same game
    said = lambda evs: [(e["type"], e["speaker"], e["text"], e["target"]) for e in evs[1:]]  # noqa: E731
    assert said(latent) == said(backend)


def test_only_the_spoken_lines_are_saved(mock_game, engine_logs):
    """No vectors (T has no latent steps); the hidden states of each speech's SAY: line (#93). On the backend nothing."""
    _, events = mock_game(1, text_runtime="latent")
    saved = tensors.load_game(events[0]["game_id"], engine_logs / "latents")
    speeches = [e for e in events if e["type"] == "speech" and "SAY:" in e["raw"]]
    assert speeches and sorted(saved) == sorted(e["message_id"] for e in speeches)
    assert all(m["vectors"] is None and m["hidden"] is None and m["said_last"].shape == (2560,) for m in saved.values())
    _, events = mock_game(1, game_id="20261006-120001-abcd-mock")
    assert tensors.load_game(events[0]["game_id"], engine_logs / "latents") == {}


def test_latent_channels_log_no_text_runtime(mock_game):
    _, events = mock_game(1, channel="L-16")
    assert events[0]["text_runtime"] is None
    _, events = mock_game(1, channel="L-16", text_runtime="latent")  # ignored: latent channels have no choice
    assert events[0]["text_runtime"] is None


def test_older_games_read_as_backend():
    assert engine.logged_text_runtime({"channel": "T"}) == "backend"
    assert engine.logged_text_runtime({}) == "backend"
    assert engine.logged_text_runtime({"channel": "L-full"}) is None
    assert engine.logged_text_runtime({"channel": "T", "text_runtime": "latent"}) == "latent"


def test_seat_label_keeps_the_runtimes_apart(mock_game):
    assert stats.seat_label(mock_game(1, text_runtime="latent")[1]) == "T engine"
    assert stats.seat_label(mock_game(1)[1]) == "T"


def test_refused_settings(mock_game):
    with pytest.raises(ValueError, match="thinking"):
        mock_game(1, text_runtime="latent", thinking=True)
    with pytest.raises(ValueError, match="text_runtime"):
        mock_game(1, text_runtime="server")
    server = SimpleNamespace(mock=False, name="server")  # a backend without the in-process model
    with pytest.raises(ValueError, match="in-process"):
        engine.play_game(server, lambda e: None, lambda *a, **k: None, "g", 1, config={"text_runtime": "latent"})


# ---- EngineTextChannel with a stand-in for LatentEngine -----------------------------------------------------
class FakeEngine:
    """LatentEngine's reply() on scripted generations; records what was fed and the sampler's generator."""

    def __init__(self, replies):
        self.replies, self.fed, self.rngs, self.pos = list(replies), [], [], {0: 0, 1: 0}

    def reset(self):
        self.pos = {0: 0, 1: 0}

    def feed(self, seq, segments):
        self.fed.append((seq, segments))
        self.pos[seq] += sum(len(v.split()) for _, v in segments)
        return np.zeros(8), np.zeros(4)

    def generate(self, seq, logits, budget, params, rng, stop_fn=None, force=None, on_token=None, hidden=False):
        self.rngs.append(rng)
        text = self.replies.pop(0)
        return text, len(text.split()), "forced" in text

    reply = LatentEngine.reply


def player(memory=()):
    return SimpleNamespace(name="Alice", role="villager", memory=list(memory))


def channel(fake, **kw):
    return EngineTextChannel(MockBackend(delay=0), fake, "qwen", 5, **kw)


def test_the_prompt_goes_to_the_engine_chat_wrapped():
    fake = FakeEngine(["PRIVATE: hm\nSAY: Bob is lying."])
    started = []
    r = channel(fake).send(Message(player(), "Who did it?", 50, on_start=lambda: started.append(1)), "speech")
    assert fake.fed == [(0, [("t", CHAT_PREFIX + "Who did it?" + CHAT_SUFFIX)])]
    assert r["text"] == "PRIVATE: hm\nSAY: Bob is lying." and r["latent"] is None and started == [1]
    assert r["prompt_tokens"] == fake.pos[0] and r["retries"] == [] and r["copy_of"] is None
    assert r["thinking"] is None and r["think_tokens"] == 0 and not r["think_forced"]
    record = {"text": "VOTE: Bob", "tokens": 3, "prompt_tokens": 9, "seconds": 0.1, "think_tokens": 0, "thinking": None,
              "think_forced": False, "think_stripped": False, "line_forced": False}  # what ChatBackend.generate returns
    backend = SimpleNamespace(generate=lambda *a, **k: dict(record))
    assert set(r) == set(TextChannel(backend).send(Message(player(), "x", 5), "vote"))  # TextChannel's call record


def test_one_generator_per_game_seeded_from_the_game():
    fake = FakeEngine(["a", "b"])
    ch = channel(fake)
    ch.send(Message(player(), "p", 5), "vote")
    ch.send(Message(player(), "p", 5), "vote")
    assert fake.rngs[0] is fake.rngs[1]
    assert np.random.default_rng(5).random() == EngineTextChannel(None, None, "qwen", 5).rng.random()


def test_a_copied_speech_is_asked_again_as_on_text():
    said = "Bob is lying about the night."
    fake = FakeEngine([f"PRIVATE: x\nSAY: {said}", "PRIVATE: y\nSAY: Charlie was quiet all day."])
    ch = channel(fake, parse=protocols.parse_briefed_say, retry_closing="Write PRIVATE: then SAY:",
                 max_copy_retries=engine.MAX_COPY_RETRIES)
    r = ch.send(Message(player([f'Bob: "{said}"']), "Your turn.", 50), "speech")
    assert len(fake.fed) == 2 and r["retries"] == [{"message": said, "copy_of": said}]
    assert r["copy_of"] is None and r["text"].endswith("Charlie was quiet all day.")
    retry_prompt = fake.fed[1][1][0][1]
    assert "repeats a message already said" in retry_prompt and retry_prompt.startswith(CHAT_PREFIX + "Your turn.")


def test_think_blocks_and_forced_lines_are_reported():
    r = channel(FakeEngine(["<think>plan</think>VOTE: Bob forced"])).send(Message(player(), "p", 5), "vote")
    assert r["text"] == "VOTE: Bob forced" and r["think_stripped"] and r["line_forced"]


# ---- batch config and the A/A comparison --------------------------------------------------------------------
@pytest.fixture
def aa_config(tmp_path):
    """configs/aa_runtime.json with scripted players, 3 games per run and a temporary log."""
    cfg = json.loads((ROOT / "configs" / "aa_runtime.json").read_text(encoding="utf-8"))
    cfg.update(mock=True, log=str(tmp_path / "games.jsonl"))
    for run in cfg["runs"]:
        run["n"] = 3
    path = tmp_path / "aa.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def test_aa_config_plays_paired_runs_and_compares(aa_config, tmp_path, capsys):
    assert batch.main([str(aa_config)]) == 0
    events = [json.loads(line) for line in (tmp_path / "games.jsonl").read_text(encoding="utf-8").splitlines()]
    starts = [e for e in events if e["type"] == "start"]
    assert sorted({s["batch_id"] for s in starts}) == ["aa-T-rules4-nothink-qwen-mock", "aa-T-rules4-nothink-qwen-rtlatent-mock"]
    for i in (1, 2, 3):
        assert len({s["seed"] for s in starts if s["game_index"] == i}) == 1
    assert batch.main([str(aa_config)]) == 0  # resumes: nothing left
    capsys.readouterr()
    assert compare.main([str(tmp_path / "games.jsonl")]) == 0  # mock: both runtimes play the same games
    out = capsys.readouterr().out
    assert "3 pairs" in out and "| Mafia wins |" in out and "no difference detected" in out


def test_compare_flags_a_difference():
    def game(i, rt, mafia):
        start = {"type": "start", "channel": "T", "game_index": i, "seed": i, "batch_id": "aa-x", "text_runtime": rt}
        return [start, {"type": "result", "winner": "mafia" if mafia else "town", "mafioso": "Bob"}]
    a = [game(i, "backend", False) for i in range(1, 11)]
    b = [game(i, "latent", True) for i in range(1, 11)]
    assert compare.mcnemar([g[-1]["winner"] == "mafia" for g in a], [g[-1]["winner"] == "mafia" for g in b])[2] < 0.01
    assert compare.sign_test([1, 1, 1], [1, 1, 1]) == (0, 0, 1.0)


def test_older_batches_still_resume(tmp_path):
    """A T batch logged before #70 has no text_runtime in its start events; it resumes as "backend"."""
    log = tmp_path / "games.jsonl"
    cfg = tmp_path / "b.json"
    cfg.write_text(json.dumps({"name": "old", "seed": 3, "mock": True, "log": str(log), "runs": [{"channel": "T", "n": 2}]}))
    assert batch.main([str(cfg)]) == 0
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for e in lines:
        e.pop("text_runtime", None)
    log.write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")
    config = batch.load_config(cfg)
    assert batch.plan(config, batch.scan_log(config["log"])) == []


def test_batch_refuses_what_the_latent_runtime_cannot_do(tmp_path):
    def load(**over):
        path = tmp_path / "c.json"
        path.write_text(json.dumps({"name": "c", "seed": 1, **over}))
        return batch.load_config(path)

    with pytest.raises(batch.ConfigError, match="thinking"):
        load(mock=True, runs=[{"channel": "T", "n": 1, "text_runtime": "latent", "thinking": True}])
    with pytest.raises(batch.ConfigError, match="text_runtime"):
        load(server={"url": "http://127.0.0.1:8080", "model": "m.gguf"},
             runs=[{"channel": "T", "n": 1, "text_runtime": "latent"}])
    with pytest.raises(batch.ConfigError, match="text_runtime"):
        load(mock=True, runs=[{"channel": "T", "n": 1, "text_runtime": "engine"}])
    # latent channels ignore it, so it can sit in the defaults of a batch with every channel
    cfg = load(mock=True, defaults={"text_runtime": "latent"}, runs=[{"channel": "T", "n": 1}, {"channel": "L-16", "n": 1}])
    assert [batch.logged_settings(r["settings"], cfg)["text_runtime"] for r in cfg["runs"]] == ["latent", None]
