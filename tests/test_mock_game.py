"""Whole Mini-Mafia games with scripted players (--mock), checked against docs/log_format.md."""
import re
from argparse import Namespace

import pytest

from penumbra.channels.interface import CHANNELS
from penumbra.mafia import engine
from penumbra.table import app as table_app

PLAYERS = {"Alice", "Bob", "Charlie", "Diana"}
ROLES = {"mafioso", "detective", "villager"}
# docs/log_format.md: a complete game is 13 events in this order.
SHAPE = ([("start", "setup")] + [("night", "night")] * 2 + [("speech", "day")] * 6 + [("vote", "vote")] * 3
         + [("result", "end")])
COMMON = {"game_id", "turn", "type", "phase", "channel", "speaker", "role", "text", "target", "winner",
          "parsed_ok", "seconds", "tokens", "round", "ts"}
START = {"players", "seed", "model", "n_ctx", "mock", "batch_id", "game_index", "batch_size", "prompt",
         "prompt_hash", "thinking", "think_budget", "notes_budget", "sampling", "sampling_params", "temperature",
         "discussion_rounds", "latent_steps", "latent_window", "latent_translation", "latent_roles"}
REPLY = {"raw", "notes", "prompt_tokens", "think_tokens", "thinking", "think_forced", "think_stripped",
         "line_forced", "retries", "copy_of", "latent"}
RESULT = {"arrested", "mafioso", "votes", "tie", "roles", "wall_seconds"}
GAME_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}-mock$")


def check_game(events, winner, channel="T"):
    assert [(e["type"], e["phase"]) for e in events] == SHAPE
    assert [e["turn"] for e in events] == list(range(13))
    assert len({e["game_id"] for e in events}) == 1
    for e in events:
        assert COMMON <= set(e), e["type"]
        assert e["channel"] == channel and e["round"] == 1
        if e["type"] != "result":
            assert e["winner"] is None
    start, kill, check, speeches, votes, result = events[0], events[1], events[2], events[3:9], events[9:12], events[12]

    assert START <= set(start)
    assert start["mock"] is True and start["discussion_rounds"] == 2
    assert {p["name"] for p in start["players"]} == PLAYERS
    roles = {p["name"]: p["role"] for p in start["players"]}
    assert sorted(roles.values()) == ["detective", "mafioso", "villager", "villager"]
    assert start["speaker"] is None and start["role"] is None and start["parsed_ok"] is None

    # The scripted night: the mafioso kills, the detective investigates the mafioso.
    assert kill["scripted"] and check["scripted"]
    assert roles[kill["speaker"]] == "mafioso" and kill["target"] != kill["speaker"]
    assert roles[check["speaker"]] == "detective" and roles[check["target"]] == "mafioso"
    dead = kill["target"]
    alive = PLAYERS - {dead}

    for i, e in enumerate(speeches):
        assert REPLY | {"sub_round"} <= set(e)
        assert e["sub_round"] == 1 + i // 3
        assert e["speaker"] in alive and e["role"] == roles[e["speaker"]]
        assert isinstance(e["parsed_ok"], bool)
        if not e["parsed_ok"]:
            assert e["text"] == "remained silent."
        assert (e["latent"] is None) == (channel == "T")
    assert {e["speaker"] for e in speeches[:3]} == {e["speaker"] for e in speeches[3:]} == alive

    for e in votes:
        assert REPLY <= set(e)
        assert e["speaker"] in alive and e["target"] in alive - {e["speaker"]}
        assert isinstance(e["parsed_ok"], bool) and e["latent"] is None
    assert {e["speaker"] for e in votes} == alive

    assert RESULT <= set(result)
    assert result["roles"] == roles
    assert result["votes"] == {e["speaker"]: e["target"] for e in votes}
    assert result["mafioso"] == next(n for n, r in roles.items() if r == "mafioso")
    assert result["arrested"] == result["target"] and result["arrested"] in alive
    counts = [list(result["votes"].values()).count(n) for n in alive]
    assert list(result["votes"].values()).count(result["arrested"]) == max(counts)
    assert result["tie"] == (counts.count(max(counts)) > 1)
    assert result["winner"] == winner == ("town" if result["arrested"] == result["mafioso"] else "mafia")


@pytest.mark.parametrize("seed", range(5))
def test_mock_game_default_settings(mock_game, seed):
    winner, events = mock_game(seed)
    check_game(events, winner)
    assert events[0]["prompt"] == engine.DEFAULT_CONFIG["prompt"]


@pytest.mark.parametrize("prompt", list(engine.PROMPTS))
@pytest.mark.parametrize("thinking", [False, True])
def test_mock_game_every_prompt(mock_game, prompt, thinking):
    winner, events = mock_game(3, prompt=prompt, thinking=thinking)
    check_game(events, winner)
    assert events[0]["prompt"] == prompt and events[0]["thinking"] is thinking
    for e in events[3:12]:
        assert (e["thinking"] is not None) == thinking
        if prompt in engine.NOTES_PROTOCOLS and not thinking and e["parsed_ok"]:
            assert e["notes"]  # the PRIVATE: part is logged, never shown
            assert e["notes"] not in e["text"]


@pytest.mark.parametrize("channel", [c for c in CHANNELS if c != "T"])
def test_mock_game_latent_channels(mock_game, engine_logs, channel):
    winner, events = mock_game(1, channel=channel)
    check_game(events, winner, channel)
    assert events[0]["prompt"] in engine.BRIEFED_PROMPTS and events[0]["thinking"] is False
    for i, e in enumerate(events[3:9], start=1):
        assert e["latent"]["id"] == i and e["latent"]["steps"] == engine.DEFAULT_CONFIG["latent_steps"]
        assert f"⟦L{i}⟧" in e["text"]
        assert e["latent"]["noise"] is (channel == "L-noise")
    glosses = [e["latent"]["gloss"] for e in events[3:9]]
    if channel == "H":  # the words are sent, so there is no gloss
        assert glosses == [None] * 6
    else:  # None only where the scripted reply had no SAY: line
        assert any(glosses)
    assert (engine_logs / "latents" / f"{events[0]['game_id']}.npz").exists()


def test_same_seed_same_game(mock_game):
    def strip(events):
        drop = {"ts", "seconds", "wall_seconds"}
        return [{k: v for k, v in e.items() if k not in drop} for e in events]

    assert strip(mock_game(11)[1]) == strip(mock_game(11)[1])
    assert strip(mock_game(11)[1]) != strip(mock_game(12)[1])


def test_table_plays_a_mock_game_into_the_log(tmp_path):
    """The --mock path end to end: Table writes the game to its JSONL log and the API serves it back."""
    args = Namespace(mock=True, log=tmp_path / "games.mock.jsonl", budget_gib=6.5, n_ctx=4096,
                     prompt=engine.DEFAULT_CONFIG["prompt"], thinking=False,
                     think_budget=engine.DEFAULT_CONFIG["think_budget"], sampling=engine.DEFAULT_CONFIG["sampling"])
    table = table_app.Table(args)
    table.load()
    assert table.status["state"] == "ready" and table.backend.mock
    table.backend.delay = 0  # no streaming pauses
    table.run_game(table.default_config())
    assert table.status["error"] is None

    events = table_app.EventLog(args.log).read()
    assert events == table.current
    assert GAME_ID_RE.match(events[0]["game_id"])
    check_game(events, events[-1]["winner"])
    assert (engine.LOG_DIR / f"{events[0]['game_id']}.txt").exists()  # the engine's own log

    client = table_app.create_app(table).test_client()
    games = client.get("/api/games").get_json()
    assert [(g["game_id"], g["events"], g["done"]) for g in games] == [(events[0]["game_id"], 13, True)]
    assert client.get(f"/api/events?game_id={events[0]['game_id']}").get_json() == events
    assert client.get("/api/status").get_json()["mock"] is True
