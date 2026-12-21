"""The third agent's reads (kv_third, channels/third.py, experiment 28) in mock mode: the game is the same with and
without them, the rows, the prompts of the two agents, the settings and the config. The real engine, with the cells, is
in test_new_reads_tiny.py (marker tiny)."""
import json

import pytest

from penumbra import batch
from penumbra.channels import kvline, third
from penumbra.mafia import engine
from penumbra.table.app import batch_label
from test_kv_relay import play, rows_of

T3 = {"prompt": "rules4", "text_runtime": "latent", "kv_reads": True, "kv_third": True, "silent_detective": True}


@pytest.mark.parametrize("seed", [1, 2, 5, 8])
def test_the_game_is_the_same_and_both_agents_are_read(tmp_path, seed):
    on = play(seed, log=tmp_path / "on.jsonl", **T3)
    off = play(seed, **{**T3, "kv_reads": False, "kv_third": False})
    drop = ("ts", "seconds", "wall_seconds", "kv_reads", "kv_third")
    strip = lambda ev: [{k: v for k, v in e.items() if k not in drop} for e in ev]  # noqa: E731
    assert strip(on) == strip(off) and on[0]["kv_third"] is True and off[0]["kv_third"] is False
    rows = rows_of(tmp_path / "on.jsonl")
    assert [(r.get("agent"), r["condition"]) for r in rows] == \
        [("courier", c) for c in third.COURIER] + [("third", c) for c in third.THIRD] + [(None, "_check")]
    roles = {p["name"]: p["role"] for p in on[0]["players"]}
    for r in rows[:-1]:
        assert roles[r["voter"]] == ("villager" if r["agent"] == "courier" else "detective") == r["voter_role"]
        assert roles[r["mafioso"]] == "mafioso" and r["mafioso"] in r["candidates"] and r["mock"] is True


PROMPT = ('#YOUR MEMORY\nYou\'re Bob, the villager.\nDiana: "One."\nBob: remained silent.\nDiana: "Two."\n\n\n'
          '#VOTING TIME: THE FINAL VOTE\nVote to arrest one player from: Bob, Diana.\n')


def test_the_sentence_is_the_last_line_of_the_memory():
    p = third.add_line(PROMPT, "Alice", kvline.RELAY_LINE)
    assert f'Diana: "Two."\nAlice: "{kvline.RELAY_LINE}"\n\n\n#VOTING TIME' in p
    words = kvline.WordTokenizer()
    rec = {"message_id": "s", "speaker": "Alice", "shown": kvline.RELAY_LINE, "matched": True,
           "ids": words.tok(kvline.RELAY_LINE), "before": "", "after": ""}
    ctx = kvline.voter_context(p, [rec], words.tok)
    assert ctx["usable"]["s"] and [b[0] for b in ctx["blocks"]] == ["t", "line", "t"]


def test_tell_replaces_the_last_line_only():
    p = third.tell(PROMPT, {"speaker": "Diana", "shown": "Two."}, "Carl")
    assert 'Diana: "One."' in p and "Two." not in p and 'Diana: "I am the mafioso. I killed Carl."\n\n\n#VOTING' in p
    with pytest.raises(ValueError, match="not in the prompt"):
        third.tell(PROMPT, {"speaker": "Diana", "shown": "Three."}, "Carl")


def test_settings_and_config():
    assert engine.DEFAULT_CONFIG["kv_third"] is False
    assert engine.logged_kv_third({}) is False and engine.logged_kv_third({"kv_third": True}) is True
    assert batch_label(batch.settings_of({}, T3)).endswith("-kvreads-third")
    for bad in ({"kv_reads": False}, {"silent_detective": False}, {"kv_relay": True}):
        with pytest.raises(batch.ConfigError, match="kv_third"):
            batch.settings_of({}, {**T3, **bad})
        with pytest.raises(ValueError, match="kv_third"):
            play(1, **{**T3, **bad})
    (run,) = batch.load_config(engine.ROOT / "configs" / "third_agent.json")["runs"]
    assert run["n"] == 36 and run["settings"]["kv_third"] and run["settings"]["prompt"] == "rules4"
    logged = [json.loads(x)["seed"] for f in ("kv_line", "kv_relay", "replacement", "pilot_32b")
              for x in (engine.ROOT / "data" / f / "games.jsonl").read_text(encoding="utf-8").splitlines()
              if '"start"' in x]
    assert not {batch.game_seed(run["seed"], i) for i in range(1, 37)} & set(logged)
