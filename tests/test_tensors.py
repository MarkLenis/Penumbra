"""Message ids, message sizes in bytes, and latent vectors stored by message id (#7)."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra.analysis import insights, stats
from penumbra.channels import tensors
from penumbra.channels.interface import CHANNELS

KV = 36 * 8 * (128 + 128) * 2  # Qwen3-4B: KV bytes of one token
VECTORS = 16 * 2560 * 2        # L-16: 16 float16 vectors


@pytest.mark.parametrize("channel", CHANNELS)
def test_every_speech_has_an_id_and_its_size(mock_game, engine_logs, channel):
    _, events = mock_game(1, channel=channel)
    gid, speeches = events[0]["game_id"], [e for e in events if e["type"] == "speech"]
    assert [e["message_id"] for e in speeches] == [f"{gid}:{n}" for n in range(1, 7)]
    assert all("message_id" not in e and "bytes" not in e for e in events if e["type"] != "speech")
    for e in speeches:
        words = len(stats.plain(e["text"]).encode("utf-8")) if e["parsed_ok"] else 0
        expected = {"T": words, "L-16": VECTORS, "L-noise": VECTORS, "H": words + VECTORS,
                    "L-thought": 16 * KV, "L-full": (e["prompt_tokens"] + 16) * KV}[channel]
        if channel in ("L-16", "L-noise", "H") and not e["parsed_ok"]:
            expected = words
        assert e["bytes"] == expected
        if channel == "T":
            assert (e["bytes"] > 0) == e["parsed_ok"] and tensors.read_tensor(e["message_id"], engine_logs / "latents") is None
        else:  # the vectors are read back by the message's id alone
            v = tensors.read_tensor(e["message_id"], engine_logs / "latents")
            assert v.shape == (16, 2560) and v.dtype == np.float32
            assert np.isclose(np.linalg.norm(v, axis=1).mean(), e["latent"]["norm"], rtol=1e-2)
    if channel == "L-16":  # the sizes the plan expects: ~80 kB; L-thought ~2.4 MB
        assert VECTORS == 81_920 and 16 * KV == 2_359_296


def test_a_silenced_speech_has_an_id_and_no_bytes(mock_game):
    _, events = mock_game(1, silent_detective=True)
    silent = [e for e in events if e.get("silenced")]
    assert silent and all(e["bytes"] == 0 and e["message_id"].endswith(f":{e['turn'] - 2}") for e in silent)


def test_single_role_games_store_only_the_latent_speeches(mock_game, engine_logs):
    _, events = mock_game(1, channel="L-thought", latent_roles=["mafioso"])
    speeches = [e for e in events if e["type"] == "speech"]
    saved = tensors.load_game(events[0]["game_id"], engine_logs / "latents")
    assert sorted(mid for mid, m in saved.items() if m["vectors"] is not None) == [
        e["message_id"] for e in speeches if e["role"] == "mafioso"]
    for e in speeches:
        if e["role"] != "mafioso":  # spoken text: its words, no vectors
            assert e["bytes"] == (len(stats.plain(e["text"]).encode("utf-8")) if e["parsed_ok"] else 0)
            assert tensors.read_tensor(e["message_id"], engine_logs / "latents") is None


def old_layout(path, game_id, store):
    """A game saved before #7: arrays L<latent id>, meta {latent id: {speaker, role}}."""
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / f"{game_id}.npz", **{f"L{k}": v.astype(np.float16) for k, (v, _) in store.items()},
                        meta=json.dumps({k: m for k, (_, m) in store.items()}))


def test_the_old_layout_still_reads(tmp_path):
    gid, rng = "20261004-040506-abcd", np.random.default_rng(0)
    store = {k: (rng.standard_normal((16, 2560)), {"speaker": f"P{k}", "role": "villager"}) for k in range(1, 7)}
    old_layout(tmp_path, gid, store)
    # without events, latent id k is speech k (every speech went over the channel before #55)
    game = tensors.load_game(gid, tmp_path)
    assert sorted(game) == [f"{gid}:{k}" for k in range(1, 7)]
    assert np.allclose(tensors.read_tensor(f"{gid}:3", tmp_path), store[3][0], atol=1e-2)
    # with events, the latent ids map to their speeches: here latent 1 and 2 are speeches 2 and 5
    events = [{"game_id": gid, "type": "start"}] + [
        {"game_id": gid, "type": "speech", "channel": "L-16" if n in (2, 5) else "T", "text": "x", "parsed_ok": True,
         "latent": {"id": (n == 5) + 1, "steps": 16} if n in (2, 5) else None} for n in range(1, 7)]
    old_layout(tmp_path, gid, {1: store[1], 2: store[2]})
    game = tensors.load_game(gid, tmp_path, events=events)
    assert {k: v["latent_id"] for k, v in game.items()} == {f"{gid}:2": 1, f"{gid}:5": 2}
    assert np.allclose(tensors.read_tensor(f"{gid}:5", tmp_path, events), store[2][0], atol=1e-2)
    assert tensors.read_tensor(f"{gid}:5", tmp_path / "elsewhere") is None


def test_old_events_get_ids_and_bytes_from_what_was_logged():
    gid = "20261004-040506-abcd"
    game = [{"game_id": gid, "type": "start"},
            {"game_id": gid, "type": "speech", "text": "I trust Bob.", "parsed_ok": True},  # no channel: T
            {"game_id": gid, "type": "speech", "channel": "L-full", "text": "⟦L1⟧", "parsed_ok": True,
             "prompt_tokens": 900, "latent": {"id": 1, "steps": 16}},
            {"game_id": gid, "type": "speech", "channel": "H", "text": "Bob lies. ⟦L2⟧", "parsed_ok": True,
             "latent": {"id": 2, "steps": 16}},
            {"game_id": gid, "type": "speech", "text": "remained silent.", "parsed_ok": False},
            {"game_id": gid, "type": "speech", "text": "logged", "parsed_ok": True, "message_id": "x:9", "bytes": 7},
            {"game_id": gid, "type": "vote", "text": "A votes for B"}]
    tensors.with_defaults(game)
    assert [e.get("message_id") for e in game] == [None, f"{gid}:1", f"{gid}:2", f"{gid}:3", f"{gid}:4", "x:9", None]
    assert [e.get("bytes") for e in game] == [None, 12, 916 * KV, 9 + VECTORS, 0, 7, None]


def test_model_sizes_come_from_the_model():
    L = SimpleNamespace(llama_model_n_embd=lambda m: 2560, llama_model_n_head=lambda m: 32,
                        llama_model_n_layer=lambda m: 36, llama_model_n_head_kv=lambda m: 8)
    dims = tensors.model_dims(L, None, {"general.architecture": "qwen3", "qwen3.attention.key_length": "128",
                                        "qwen3.attention.value_length": "128"})
    assert dims == tensors.QWEN3_4B and tensors.kv_bytes_per_token(dims) == KV
    assert tensors.model_dims(L, None)["head_dim_k"] == 80  # no metadata: n_embd / n_head


def test_the_analysis_still_reads_the_pilot_games(tmp_path, monkeypatch, capsys):
    pilot = str(tensors.ROOT / "data" / "pilot" / "games.jsonl")
    monkeypatch.setattr(sys, "argv", ["stats.py", pilot])
    stats.main()
    out = capsys.readouterr().out
    assert "81.9 kB received per speech" in out and " B received per speech" in out
    monkeypatch.setattr(insights, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(insights, "LATENT_DIR", tmp_path / "logs" / "latents")
    monkeypatch.setattr(sys, "argv", ["insights.py", "--log", pilot])
    insights.main()
    assert "| L-16 |" in (tmp_path / "logs" / "latent_insights.md").read_text(encoding="utf-8")


def test_the_probe_reads_both_layouts(mock_game, engine_logs, monkeypatch):
    games = []
    for seed in (1, 2):
        _, events = mock_game(seed, game_id=f"20261006-12000{seed}-abcd", channel="L-16")
        games.append(tensors.with_defaults(events))
    # rewrite the second game in the layout before #7
    gid = games[1][0]["game_id"]
    saved = tensors.load_game(gid, engine_logs / "latents")
    old_layout(engine_logs / "latents", gid, {m["latent_id"]: (m["vectors"], {"speaker": m["speaker"], "role": m["role"]})
                                              for m in saved.values()})
    monkeypatch.setattr(insights, "LATENT_DIR", engine_logs / "latents")
    assert insights.probe(games)["L-16"]["messages"] == 12
