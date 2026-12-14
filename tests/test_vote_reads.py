"""The vote reads (game setting vote_reads, channels/votes.py, experiment 25) in mock mode: the game is the T game, the
rows of vote_reads.jsonl, the donors a villager is shown, the rendered past games, the batch configs."""
import json

import pytest

from penumbra import batch
from penumbra.channels import votes
from penumbra.mafia import engine
from penumbra.runtime.llm import MockBackend

VR = {"prompt": "rules4", "text_runtime": "latent", "vote_reads": True}
ROW_KEYS = {"game_id", "batch_id", "game_index", "seed", "silent_detective", "voter", "voter_role", "mafioso",
            "candidates", "condition", "donors", "vote_forced", "vote_notes", "vote_sampled", "prompt_tokens",
            "seconds", "mock"}


def play(seed, game_id="20261214-120000-abcd-mock", log=None, **config):
    events = []
    engine.play_game(MockBackend(delay=0), events.append, lambda *a, **k: None, game_id, seed, config=config,
                     vote_log=log)
    return events


def comparable(events):
    drop = ("ts", "seconds", "wall_seconds", "vote_reads", "vote_donors")
    return [{k: v for k, v in e.items() if k not in drop} for e in events]


@pytest.mark.parametrize("seed, silent", [(1, False), (3, True), (7, False)])
def test_the_game_is_the_same_with_and_without_the_reads(tmp_path, seed, silent):
    on = play(seed, log=tmp_path / "v.jsonl", silent_detective=silent, **VR)
    off = play(seed, silent_detective=silent, **{**VR, "vote_reads": False})
    assert comparable(on) == comparable(off)
    assert on[0]["vote_reads"] is True and off[0]["vote_reads"] is False
    assert on[0]["vote_donors"] == votes.donors_hash() and off[0]["vote_donors"] is None


def test_settings_and_older_games():
    assert engine.DEFAULT_CONFIG["vote_reads"] is False
    assert engine.logged_vote_reads({}) is False and engine.logged_vote_reads({"vote_reads": True}) is True


@pytest.mark.parametrize("config, match", [
    ({"channel": "L-16"}, "channel T"), ({"text_runtime": "backend"}, "channel T"), ({"prompt": "repo"}, "briefings"),
    ({"kv_reads": True}, "not with")])
def test_refused_settings(config, match):
    with pytest.raises(ValueError, match=match):
        play(1, **{**VR, **config})


def test_rows_per_villager_vote(tmp_path):
    log = tmp_path / "v.jsonl"
    games = {s: play(s, game_id=f"20261214-12000{s}-abcd-mock", log=log, **VR) for s in range(1, 6)}
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for s, events in games.items():
        mine = [r for r in rows if r["game_id"] == events[0]["game_id"]]
        voters = [e["speaker"] for e in events if e["type"] == "vote" and e["role"] == "villager"]
        assert [r["condition"] for r in mine] == list(votes.CONDITIONS) * len(voters)
        for r in mine:
            assert set(r) == ROW_KEYS and r["mock"] is True and r["voter_role"] == "villager"
            assert sorted(r["vote_forced"]["probs"]) == sorted(r["candidates"])
            assert (r["donors"] == []) == (r["condition"] == "plain")
        past = [r for r in mine if r["condition"] != "plain"]
        assert len({tuple(r["donors"]) for r in past}) == 1 and len(past[0]["donors"]) == votes.K
        tokens = {r["condition"]: r["prompt_tokens"] for r in mine}
        assert tokens["plain"] < tokens["past_hidden"] < tokens["past"] == tokens["past_shuffled"]


def test_donors_never_the_game_itself_nor_its_setup():
    pool = votes.pool()
    assert len(pool) == 66
    for d in pool[:20]:
        setup = votes.setup_of(d["roles"], d["victim"])
        for voter in ("Alice", "Bob"):
            chosen = votes.pick(pool, d["seed"], voter, setup)
            assert len(chosen) == votes.K and len({c["id"] for c in chosen}) == votes.K
            assert all(c["seed"] != d["seed"] and votes.setup_of(c["roles"], c["victim"]) != setup for c in chosen)
    assert votes.pick(pool, 5, "Bob", ("Alice", "Bob", "Charlie")) == votes.pick(pool, 5, "Bob", ("Alice", "Bob", "Charlie"))


def test_rendered_games_use_other_names_and_shuffle_only_the_label():
    pool = votes.pool()
    for d in pool[:10]:
        for cond in ("past", "past_shuffled", "past_hidden"):
            text = votes.render_past([d], cond, 11)
            body = text.split("\n\n", 1)[1]
            assert not any(n in body.split() for n in ("Alice", "Bob", "Charlie", "Diana"))
            assert ("Roles revealed" in text) == (cond != "past_hidden")
        sh = votes.shuffled_roles(d, 11)
        true_m = next(n for n, r in d["roles"].items() if r == "mafioso")
        fake_m = next(n for n, r in sh.items() if r == "mafioso")
        assert fake_m != true_m and fake_m != d["victim"] and sorted(sh.values()) == sorted(d["roles"].values())
        same = votes.render_past([d], "past", 11).split("Roles revealed")[0]
        assert votes.render_past([d], "past_shuffled", 11).split("Roles revealed")[0] == same


def test_the_section_goes_before_players():
    prompt = "#CONTEXT\nx\n\n#PLAYERS\n- You're Bob\n\n#VOTING TIME: \nVote"
    out = votes.with_past(prompt, "#PAST GAMES\ny\n")
    assert out.index("#PAST GAMES") < out.index("#PLAYERS") and out.endswith("#VOTING TIME: \nVote")


@pytest.mark.parametrize("name, runs, games", [("vote_reads", 3, 102), ("vote_reads_4b", 1, 36)])
def test_configs(name, runs, games):
    config = batch.load_config(f"configs/{name}.json")
    assert len(config["runs"]) == runs and sum(r["n"] for r in config["runs"]) == games
    assert all(r["settings"]["vote_reads"] and r["settings"]["text_runtime"] == "latent" for r in config["runs"])


def test_the_32b_runs_replay_the_logged_games():
    """Game i of each 32B run has the seed of game i of the logged run it repeats."""
    config = batch.load_config("configs/vote_reads.json")
    logged = {}
    for path in ("data/pilot_32b/games.jsonl", "data/kv_line/games.jsonl"):
        for line in open(path, encoding="utf-8"):
            e = json.loads(line)
            if e["type"] == "start":
                logged[(e["batch_id"], e["game_index"])] = e["seed"]
    pairs = {"T-pilot": "pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced",
             "T-kvline": "kv_line-T-rules4-nothink-qwen-rtlatent-balanced-kvreads",
             "T-kvline-silentdet": "kv_line-T-rules4-nothink-qwen-rtlatent-silentdet-balanced-kvreads"}
    for run in config["runs"]:
        source = pairs[run["batch_id"].split("vote_reads-", 1)[1]]
        for i in range(1, run["n"] + 1):
            assert batch.game_seed(run["seed"], i) == logged[(source, i)]
