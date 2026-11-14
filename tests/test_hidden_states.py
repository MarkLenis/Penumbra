"""The hidden states the probes read (#93): the latent steps before translation and the spoken line, float32.

ScriptedEngine (tests/test_carrier_content.py) runs the real generation code of LatentEngine on a tiny scripted model
whose hidden state is [position, 1, 0, 0], so a saved state says which position it came from. Mock games check the
files on every channel and that saving them does not change the game.
"""
import json

import numpy as np
import pytest

from penumbra.channels import latent, tensors
from penumbra.channels.interface import CHANNELS
from penumbra.channels.latent import line_states, say_span
from penumbra.mafia import protocols
from test_carrier_content import speak

N = tensors.QWEN3_4B["n_embd"]


# ---- the spoken line ------------------------------------------------------------------------------------------
def test_say_span_finds_the_words_of_the_line():
    text = "PRIVATE: hm\nSAY:  I suspect Bob. \nmore"
    s, e = say_span(text)
    assert text[s:e] == "I suspect Bob."
    s, e = say_span("PRIVATE: hm\nSAY:\n\n  Bob did it.\n")  # the line on the next line, as split_reply reads it
    assert "PRIVATE: hm\nSAY:\n\n  Bob did it.\n"[s:e] == "Bob did it."
    assert say_span("PRIVATE: no line") is None and say_span(None) is None


def test_line_states_take_the_tokens_that_overlap_the_line():
    words = ["PRIVATE:", " x", "\n", "SAY", ":", " I", " see", ".", "\n"]
    states = {i: np.full(2, float(i)) for i in range(len(words))}
    r = line_states(lambda ids: "".join(words[i] for i in ids), list(range(len(words))), states)
    assert r["said_tokens"] == 3 and r["said_last"].tolist() == [7.0, 7.0] and r["said_mean"].tolist() == [6.0, 6.0]
    assert r["said_mean"].dtype == np.float32
    del states[7]  # a token without a state (an injected one) is left out
    assert line_states(lambda ids: "".join(words[i] for i in ids), list(range(len(words))), states)["said_tokens"] == 2
    assert line_states(lambda ids: "".join(words[i] for i in ids), [0, 1], states) == {}


# On the scripted model the line " I suspect Bob." is tokens 7, 8, 9, decoded at positions 8, 9, 10; the hidden state
# after decoding a token is [position + 1, 1, 0, 0], so the line's states are 9, 10 and 11 on every path.
@pytest.mark.parametrize("channel, start_at", [("L-16", "say_start"), ("H", "say_start"), ("L-noise", "say_start"),
                                               ("L-16", None), ("H", None)])
def test_the_spoken_line_states_come_from_its_tokens(tmp_path, channel, start_at):
    e, ch, r, _ = speak(channel, tmp_path, start_at=start_at)
    m = ch.store[1]
    assert m["said_tokens"] == 3
    assert m["said_last"].tolist() == [11.0, 1.0, 0.0, 0.0] and m["said_mean"].tolist() == [10.0, 1.0, 0.0, 0.0]


# ---- the latent steps ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("translation", ["identity", "hard"])  # soft takes the top 256 of a 24-token vocabulary
@pytest.mark.parametrize("channel, start_at", [("L-16", None), ("L-16", "say_start"), ("H", None), ("L-noise", None)])
def test_hidden_at_step_k_is_what_translate_was_given(tmp_path, monkeypatch, channel, start_at, translation):
    given = []
    real = latent.LatentEngine.translate
    monkeypatch.setattr(latent.LatentEngine, "translate",
                        lambda self, h, logits, t: given.append(np.array(h, dtype=np.float32)) or real(self, h, logits, t))
    e, ch, r, _ = speak(channel, tmp_path, translation=translation, start_at=start_at)
    m = ch.store[1]
    assert m["hidden"].dtype == np.float32 and m["hidden"].shape == m["vectors"].shape == (3, 4)
    assert np.array_equal(m["hidden"], np.array(given))
    if channel != "L-noise" and translation == "identity":  # the vector sent is the rescaled hidden state
        assert np.allclose(m["vectors"], m["hidden"] / np.linalg.norm(m["hidden"], axis=1, keepdims=True))


def test_the_engine_saves_what_the_channel_kept(tmp_path):
    e, ch, r, _ = speak("L-16", tmp_path)
    ch.save()
    mid = ch.store[1]["message_id"]
    for kind in tensors.KINDS:
        assert np.array_equal(tensors.read_tensor(mid, tmp_path, kind=kind), ch.store[1][kind])


# ---- the files of mock games --------------------------------------------------------------------------------------
def has_spoken_line(e):
    """Whether the words generated for a speech had a SAY: line: the reply of a text speech, the gloss of a latent one,
    the words sent with the vectors on H."""
    if e["latent"] is None:
        return say_span(e["raw"]) is not None
    if e["channel"] == "H":
        return bool(latent.strip_marks(protocols.split_reply(e["raw"])[1]))
    return e["latent"]["gloss"] is not None


@pytest.mark.parametrize("channel, runtime", [(c, "backend") for c in CHANNELS] + [("T", "latent")])
def test_shapes_on_every_channel(mock_game, engine_logs, channel, runtime):
    _, events = mock_game(1, channel=channel, text_runtime=runtime)
    saved = tensors.load_game(events[0]["game_id"], engine_logs / "latents")
    for e in (e for e in events if e["type"] == "speech"):
        mid, has_line = e["message_id"], has_spoken_line(e)
        read = {k: tensors.read_tensor(mid, engine_logs / "latents", kind=k) for k in tensors.KINDS}
        if channel == "T" and runtime == "backend":  # nothing: the backend gives no hidden states
            assert all(v is None for v in read.values()) and saved == {}
            continue
        if e["latent"]:
            assert read["vectors"].shape == read["hidden"].shape == (16, N)
            assert read["vectors"].dtype == read["hidden"].dtype == np.float32
        else:
            assert read["vectors"] is None and read["hidden"] is None
        if has_line:
            assert read["said_mean"].shape == read["said_last"].shape == (N,) and saved[mid]["said_tokens"] > 0
        else:
            assert read["said_mean"] is None and read["said_last"] is None


@pytest.mark.parametrize("channel", CHANNELS)
def test_saving_them_does_not_change_the_game(mock_game, engine_logs, monkeypatch, channel):
    """In mock games the extra arrays come from their own generator: the events and the vectors are what they are
    without them. (With the model they are outputs of decodes the game makes anyway; not checked here: no GPU.)"""
    def play(game_id):
        runtime = {"text_runtime": "latent"} if channel == "T" else {}
        _, events = mock_game(3, game_id=game_id, channel=channel, **runtime)
        drop = {"game_id", "ts", "seconds", "wall_seconds", "message_id"}
        return [{k: v for k, v in e.items() if k not in drop} for e in events]

    with_states = play("20261006-120000-aaaa-mock")
    monkeypatch.setattr(latent, "said_states", lambda *a: {})
    assert play("20261006-120000-bbbb-mock") == with_states
    a = tensors.load_game("20261006-120000-aaaa-mock", engine_logs / "latents")
    b = tensors.load_game("20261006-120000-bbbb-mock", engine_logs / "latents")
    for (_, x), (_, y) in zip(sorted(a.items()), sorted(b.items())):
        assert (x["vectors"] is None and y["vectors"] is None) or np.array_equal(x["vectors"], y["vectors"])
    assert all(m["said_mean"] is None for m in b.values())


# ---- layouts ---------------------------------------------------------------------------------------------------
def layout2(path, game_id, vectors):
    """A game saved between #7 and #93: float16 vectors under the message id, no hidden states."""
    path.mkdir(parents=True, exist_ok=True)
    meta = {"layout": 2, "messages": {mid: {"speaker": "Bob", "role": "mafioso", "latent_id": i}
                                      for i, mid in enumerate(vectors, start=1)}}
    np.savez_compressed(path / f"{game_id}.npz", **{mid: v.astype(np.float16) for mid, v in vectors.items()},
                        meta=json.dumps(meta))


def test_read_tensor_reads_layouts_2_and_3(tmp_path):
    rng = np.random.default_rng(0)
    v = rng.standard_normal((16, 8)).astype(np.float32)
    layout2(tmp_path, "g2", {"g2:1": v})
    assert tensors.read_tensor("g2:1", tmp_path).dtype == np.float32
    assert np.allclose(tensors.read_tensor("g2:1", tmp_path), v, atol=1e-2)  # stored as float16
    assert all(tensors.read_tensor("g2:1", tmp_path, kind=k) is None for k in ("hidden", "said_mean", "said_last"))
    m = tensors.load_game("g2", tmp_path)["g2:1"]
    assert m["hidden"] is None and m["said_tokens"] is None and m["latent_id"] == 1

    h, s = rng.standard_normal((16, 8)), rng.standard_normal(8)
    tensors.save_game(tmp_path, "g3", {"g3:1": {"vectors": v, "hidden": h, "said_mean": s, "said_last": s * 2,
                                                "said_tokens": 5, "speaker": "Bob", "role": "mafioso", "latent_id": 1},
                                       "g3:2": {"said_mean": s, "said_last": s, "said_tokens": 4, "speaker": "Ann",
                                                "role": "villager", "latent_id": None}})
    assert np.array_equal(tensors.read_tensor("g3:1", tmp_path), v)  # float32 now: no rounding
    assert np.array_equal(tensors.read_tensor("g3:1", tmp_path, kind="hidden"), h.astype(np.float32))
    assert tensors.read_tensor("g3:1", tmp_path, kind="said_last").dtype == np.float32
    assert tensors.read_tensor("g3:2", tmp_path) is None  # a text speech has no vectors
    game = tensors.load_game("g3", tmp_path)
    assert game["g3:2"]["vectors"] is None and game["g3:2"]["said_tokens"] == 4 and game["g3:1"]["said_tokens"] == 5
    with pytest.raises(ValueError):
        tensors.read_tensor("g3:1", tmp_path, kind="kv")


def test_disk_size_per_message():
    """What one latent message of 16 steps takes on disk, uncompressed: vectors and hidden, 16 x n_embd each, and the
    two line states, all float32 (docs/log_format.md)."""
    def size(n_embd):
        return (2 * 16 + 2) * n_embd * 4
    assert size(2560) == 348_160 and size(5120) == 696_320  # Qwen3-4B, Qwen3-32B
    assert 16 * 2560 * 2 == 81_920  # layout 2: the float16 vectors only
