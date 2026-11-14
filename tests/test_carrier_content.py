"""Carrier vs content (#81): latent_translation "hard" and latent_from "say_start".

The real LatentEngine needs the model, so ScriptedEngine keeps its generation code (generate, until_say, feed,
latent_steps, translate) and replaces only the llama.cpp calls: a tiny vocabulary, logits that always point at the
next token of one scripted reply, and a record of what was decoded into each sequence. Mock games and the batch
runner check the log side.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra import batch
from penumbra.analysis import stats
from penumbra.channels import tensors
from penumbra.channels.interface import Message
from penumbra.channels.latent import LatentChannel, LatentEngine, check_latent_from, latent_from
from penumbra.mafia import engine, protocols
from penumbra.table.app import batch_label

# The reply the scripted model writes: notes, the SAY: marker in two tokens, the spoken line, then the stop token.
VOCAB = ["PRIVATE:", " Alice", " is", " quiet.", "\n", "SAY", ":", " I", " suspect", " Bob.", "\n", "<stop>"]
PROMPT_TOK, STOP = 20, 11
NEXT = {None: 0, **{t: t + 1 for t in range(STOP)}}  # the token that follows each token of the reply


class ScriptedEngine(LatentEngine):
    n_embd, n_vocab, mean_norm = 4, 24, 1.0

    def __init__(self):  # no model: the parts of LatentEngine.__init__ the generation code uses
        self.stop_ids = {STOP}
        self.pos, self.max_used, self.n_ctx = {0: 0, 1: 0}, 0, 10_000
        self.hist = {0: [], 1: []}  # per sequence: token ids, or "e" for an input vector
        self.last_seq = 0
        self._E = np.arange(self.n_vocab * self.n_embd, dtype=np.float32).reshape(self.n_vocab, self.n_embd)

    def tok(self, text):
        """Text made only of scripted tokens (the injected "\\nSAY:") is tokenized; anything else is one prompt token."""
        out, rest = [], text
        while rest:
            t = next((i for i in sorted(range(STOP), key=lambda i: -len(VOCAB[i])) if rest.startswith(VOCAB[i])), None)
            if t is None:
                return [PROMPT_TOK]
            out.append(t)
            rest = rest[len(VOCAB[t]):]
        return out

    def detok(self, ids):
        return "".join(VOCAB[i] if i < len(VOCAB) else "" for i in ids)

    def reset(self):
        self.pos, self.hist = {0: 0, 1: 0}, {0: [], 1: []}

    def fork(self):
        self.hist[1], self.pos[1] = list(self.hist[0]), self.pos[0]

    def drop(self):
        self.hist[1], self.pos[1] = [], 0

    def remove(self, seq, p0, p1):
        raise AssertionError("not on L-16 / H / L-noise")

    def _decode(self, seq, tokens=None, embs=None, last_out=True, hidden=False):
        items = list(tokens) if tokens is not None else ["e"] * len(embs)
        self.hist[seq] += items
        self.pos[seq] += len(items)
        self.last_seq = seq

    def logits(self):
        """Peaked at the next token of the script; an input vector counts as the token it stands for."""
        t = None
        for x in self.hist[self.last_seq]:
            if x == "e":
                t = NEXT[t] if t != STOP else STOP
            elif x < STOP:
                t = x
        lg = np.zeros(self.n_vocab)
        lg[NEXT[t] if t != STOP else STOP] = 1000.0
        return lg

    def hidden(self):
        return np.array([self.pos[self.last_seq], 1.0, 0.0, 0.0])


FORCE = {"marker": protocols.SAY_RE, "inject": "\nSAY:", "budget": 20}


def speak(channel, tmp_path, budget=50, translation="identity", start_at="say_start"):
    e = ScriptedEngine()
    ch = LatentChannel(e, channel, 3, "qwen", 0, "g", tmp_path, translation=translation, start_at=start_at)
    shown = []
    msg = Message(SimpleNamespace(name="Alice", role="mafioso"), "Your turn.", budget, protocols.say_done, FORCE,
                  on_token=lambda delta, phase: shown.append((phase, delta)))
    return e, ch, ch.send(msg, "speech"), shown


def reply_part(hist):
    return [t for t in hist if t != PROMPT_TOK]


# ---- hard tokens --------------------------------------------------------------------------------------------
def test_hard_feeds_the_embedding_of_the_most_likely_token():
    e = ScriptedEngine()
    rng = np.random.default_rng(0)
    for _ in range(5):
        h, logits = rng.standard_normal(e.n_embd), rng.standard_normal(e.n_vocab)
        v = e.translate(h, logits, "hard")
        assert np.array_equal(v, e._E[int(np.argmax(logits))])
        assert not np.shares_memory(v, e._E)  # a copy: the table is never written through a message
    assert np.allclose(np.linalg.norm(e.translate(np.ones(4), np.zeros(24), "identity")), e.mean_norm)


def test_hard_steps_are_a_greedy_decoding_of_the_reply(tmp_path):
    e, ch, r, _ = speak("L-16", tmp_path, translation="hard", start_at=None)
    # from the end of the prompt the most likely tokens are PRIVATE:, Alice, is: rows 0, 1, 2 of the table
    assert np.array_equal(ch.store[1]["vectors"], e._E[[0, 1, 2]])
    assert r["latent"]["translation"] == "hard" and r["latent"]["latent_from"] == "prompt"


# ---- say_start ----------------------------------------------------------------------------------------------
def test_say_start_runs_the_steps_from_the_start_of_the_spoken_line(tmp_path):
    e, ch, r, shown = speak("L-16", tmp_path)
    # seq 0: prompt, the notes and the SAY: marker (two tokens), then the 3 latent steps; the spoken words never
    assert reply_part(e.hist[0]) == [0, 1, 2, 3, 4, 5, 6, "e", "e", "e"]
    assert r["latent"]["latent_from"] == "say_start" and r["line_forced"] is False
    assert r["latent"]["gloss"] == "I suspect Bob." and r["latent"]["gloss_notes"] == "Alice is quiet."
    assert r["text"] == "SAY: ⟦L1⟧\n"  # what the listeners receive: the vectors only, no notes, no words
    listener = ch._segments("Alice said: ⟦L1⟧")
    assert not any("quiet" in v or "suspect" in v for kind, v in listener if kind == "t")
    assert [kind for kind, _ in listener] == ["t", "e", "t"] and listener[1][1] is ch.store[1]["vectors"]
    assert all(phase == "gloss" for phase, _ in shown)  # viewers only
    assert r["tokens"] == 11 + 3  # 7 notes tokens, 4 of the gloss, 3 steps


def test_say_start_with_hard_tokens_reads_the_spoken_line(tmp_path):
    e, ch, r, _ = speak("L-16", tmp_path, translation="hard")
    assert np.array_equal(ch.store[1]["vectors"], e._E[[7, 8, 9]])  # " I", " suspect", " Bob."


def test_say_start_on_h_sends_the_words_from_the_same_position(tmp_path):
    e, ch, r, shown = speak("H", tmp_path)
    assert reply_part(e.hist[0]) == [0, 1, 2, 3, 4, 5, 6, "e", "e", "e"]
    assert r["text"] == "PRIVATE: Alice is quiet.\nSAY: I suspect Bob. ⟦L1⟧\n" and r["latent"]["gloss"] is None
    assert r["latent"]["latent_from"] == "say_start"
    assert all(phase == "answer" for phase, _ in shown)  # H's words are its message


def test_say_start_after_an_injected_say_logs_a_forced_line(tmp_path):
    e, ch, r, _ = speak("L-16", tmp_path, budget=3)  # the notes use up the budget before SAY:
    assert reply_part(e.hist[0]) == [0, 1, 2, 4, 5, 6, "e", "e", "e"]  # steps after the injected "\nSAY:"
    assert r["line_forced"] is True and r["latent"]["gloss"] == "I suspect Bob."


def test_say_start_noise_keeps_the_norm_of_the_real_vectors(tmp_path):
    e, ch, r, _ = speak("L-noise", tmp_path)
    assert reply_part(e.hist[0])[:7] == [0, 1, 2, 3, 4, 5, 6] and r["latent"]["noise"]
    assert np.allclose(np.linalg.norm(ch.store[1]["vectors"], axis=1), e.mean_norm)


def test_the_default_paths_are_unchanged(tmp_path):
    e, _, r, _ = speak("L-16", tmp_path, start_at=None)
    assert reply_part(e.hist[0]) == ["e", "e", "e"] and r["latent"]["latent_from"] == "prompt"
    e, _, r, _ = speak("H", tmp_path, start_at=None)
    assert reply_part(e.hist[0]) == list(range(STOP)) + ["e", "e", "e"]  # after the whole reply (#69)
    assert r["latent"]["latent_from"] == "say"


# ---- where it is allowed --------------------------------------------------------------------------------------
@pytest.mark.parametrize("channel, where, ok", [
    ("L-16", "say_start", True), ("L-noise", "say_start", True), ("H", "say_start", True), ("H", "say", True),
    ("H", "prompt", True), ("L-16", "prompt", True), ("L-full", "prompt", True),
    ("L-16", "say", False), ("L-noise", "say", False), ("L-thought", "say_start", False),
    ("L-full", "say_start", False), ("L-full", "say", False), ("T", "say_start", False), ("L-16", "later", False)])
def test_allowed_combinations(channel, where, ok):
    if ok:
        check_latent_from(channel, where)
        assert latent_from(channel, where) == where
    else:
        with pytest.raises(ValueError, match="latent_from"):
            check_latent_from(channel, where)


@pytest.mark.parametrize("run, error", [
    ({"channel": "L-thought", "latent_from": "say_start"}, "L-16, L-noise and H only"),
    ({"channel": "L-full", "latent_from": "say"}, "H only"),
    ({"channel": "L-16", "latent_from": "say"}, "H only"),
    ({"channel": "T", "latent_from": "say_start"}, "latent channels only"),
    ({"channel": "L-16", "latent_from": "end"}, "bad latent_from"),
    ({"channel": "L-16", "latent_translation": "argmax"}, "bad latent_translation")])
def test_the_batch_runner_refuses_them(config_file, run, error):
    with pytest.raises(batch.ConfigError, match=error):
        batch.load_config(config_file([{**run, "n": 1}]))


def test_play_game_refuses_them(mock_game):
    with pytest.raises(ValueError, match="say_start"):
        mock_game(1, channel="L-full", latent_from="say_start")


# ---- the log ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("channel", ["L-16", "H", "L-noise"])
def test_mock_games_log_say_start(mock_game, channel):
    _, events = mock_game(1, channel=channel, latent_translation="hard", latent_from="say_start")
    assert len(events) == 13 and events[0]["latent_from"] == "say_start"
    assert events[0]["latent_translation"] == "hard"
    speeches = [e for e in events if e["type"] == "speech" and e.get("latent")]
    assert speeches and all(e["latent"]["latent_from"] == "say_start" for e in speeches)


def test_message_bytes_do_not_depend_on_the_translation(mock_game):
    sizes = {}
    for tr in ("identity", "soft", "hard"):
        _, events = mock_game(3, channel="L-16", latent_translation=tr, latent_from="say_start")
        sizes[tr] = [e["bytes"] for e in events if e["type"] == "speech"]
    assert sizes["hard"] == sizes["soft"] == sizes["identity"] and any(sizes["hard"])
    latent = {"steps": 16, "translation": "hard"}
    assert tensors.message_bytes("L-16", "x", True, latent) == tensors.message_bytes(
        "L-16", "x", True, {**latent, "translation": "soft"}) == 16 * tensors.QWEN3_4B["n_embd"] * 2


def test_labels_name_both_settings():
    base = {**engine.DEFAULT_CONFIG, "channel": "L-16"}
    assert batch_label({**base, "latent_translation": "hard"}) == "L-16-fair-nothink-qwen-m16-hard"
    assert batch_label({**base, "latent_translation": "soft", "latent_from": "say_start"}) == \
        "L-16-fair-nothink-qwen-m16-soft-from-say_start"
    # the default position keeps the batch_ids of earlier runs
    assert batch_label({**base, "latent_translation": "soft", "latent_from": "prompt"}) == "L-16-fair-nothink-qwen-m16-soft"
    assert batch_label({**base, "channel": "H", "latent_from": "say"}) == "H-fair-nothink-qwen-m16"
    game = [{"type": "start", "channel": "L-16", "latent_translation": "hard", "latent_from": "say_start"}]
    assert stats.seat_label(game) == "L-16 hard @say_start"
    assert stats.seat_label([{"type": "start", "channel": "H", "latent_translation": "soft"}]) == "H soft"  # before #69
    assert stats.seat_label([{"type": "start", "channel": "H", "latent_from": "say"}]) == "H"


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


def rewrite_starts(log, **fields):
    evs = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for e in evs:
        if e["type"] == "start":
            e.update(fields)
            for k, v in fields.items():
                if v is None:
                    e.pop(k)
    log.write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")


def test_describe_shows_both(config_file, capsys):
    cfg = config_file([{"channel": "L-16", "n": 1, "latent_translation": "hard", "latent_from": "say_start"}])
    assert batch.main([str(cfg), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "t-L-16-fair-nothink-qwen-m16-hard-from-say_start-mock" in out
    assert "hard, latent steps from say_start" in out


def test_a_batch_with_another_latent_from_is_not_resumed(config_file, tmp_path):
    cfg = config_file([{"channel": "L-16", "n": 2, "latent_from": "say_start", "name": "x"}])
    assert batch.main([str(cfg)]) == 0
    config = batch.load_config(cfg)
    assert batch.plan(config, batch.scan_log(config["log"])) == []  # its own games resume
    rewrite_starts(tmp_path / "games.jsonl", latent_from="prompt")
    with pytest.raises(batch.ConfigError, match="latent_from 'prompt' -> 'say_start'"):
        batch.plan(config, batch.scan_log(config["log"]))


@pytest.mark.parametrize("channel", ["L-16", "H", "L-noise", "L-full"])
def test_runs_that_keep_the_default_still_resume_logs_from_before(config_file, tmp_path, channel):
    """A log written before #81 has no "hard" and no "say_start"; its runs keep their batch_ids and resume."""
    cfg = config_file([{"channel": channel, "n": 2, "latent_translation": "soft"}])
    assert batch.main([str(cfg)]) == 0
    config = batch.load_config(cfg)
    assert config["runs"][0]["batch_id"] == "t-" + batch_label({**engine.DEFAULT_CONFIG, "channel": channel,
                                                               "latent_translation": "soft"}) + "-mock"
    assert batch.plan(config, batch.scan_log(config["log"])) == []


def test_the_table_passes_both_on(tmp_path):
    from argparse import Namespace

    from penumbra.table import app as table_app

    table = table_app.Table(Namespace(mock=True, log=tmp_path / "games.jsonl", budget_gib=6.5, n_ctx=4096, prompt="fair",
                                      thinking=False, think_budget=2048, sampling="qwen"))
    cfg = table.job_config({"channel": "L-16", "latent_translation": "hard", "latent_from": "say_start"})
    assert (cfg["latent_translation"], cfg["latent_from"]) == ("hard", "say_start")
    assert table.job_config({"channel": "L-full", "latent_from": "say_start"})["latent_from"] is None  # not there
    assert table.job_config({"channel": "T", "latent_from": "say_start"})["latent_from"] is None
    assert table.job_config({})["latent_from"] is None


# ---- lens_p (#91) -------------------------------------------------------------------------------------------
def test_latent_steps_log_the_top_token_probability(tmp_path):
    _, _, r, _ = speak("L-16", tmp_path, translation="hard", start_at=None)
    assert r["latent"]["lens_p"] == [1.0, 1.0, 1.0]  # the scripted logits put all the mass on one token
    _, _, r, _ = speak("L-noise", tmp_path, start_at=None)
    assert r["latent"]["lens_p"] is None  # no lens on L-noise
