"""Single-role games (#55): only the named roles speak over the latent channel, the others speak text.

Mock games check the event log; a stand-in for LatentEngine checks what the shared KV cache of L-thought and
L-full holds when some messages are text (the real engine needs the model, so CI cannot run it).
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra import batch
from penumbra.analysis import stats
from penumbra.channels import tensors
from penumbra.channels.interface import Message
from penumbra.channels.latent import LatentChannel, LatentEngine, SHARED_CHANNELS
from penumbra.mafia import engine

LATENT = ("L-16", "L-thought", "L-full", "H", "L-noise")


@pytest.mark.parametrize("channel", LATENT)
@pytest.mark.parametrize("role", ["mafioso", "detective"])
def test_only_the_named_role_speaks_over_the_channel(mock_game, engine_logs, channel, role):
    winner, events = mock_game(1, channel=channel, latent_roles=[role])
    start, speeches, votes, result = events[0], events[3:9], events[9:12], events[12]
    assert start["channel"] == channel and start["latent_roles"] == [role]
    assert [e["type"] for e in events] == ["start", "night", "night"] + ["speech"] * 6 + ["vote"] * 3 + ["result"]
    assert result["winner"] == winner and events[1]["channel"] == events[2]["channel"] == result["channel"] == channel

    mine = [e for e in speeches if e["role"] == role]
    others = [e for e in speeches if e["role"] != role]
    assert len(mine) == 2 and len(others) == 4  # the night kills a villager: every role speaks twice
    for i, e in enumerate(mine, start=1):
        assert e["channel"] == channel
        assert e["latent"]["id"] == i and f"⟦L{i}⟧" in e["text"]  # ids count latent messages only
    for e in others:
        assert e["channel"] == "T" and e["latent"] is None
        assert "⟦L" not in e["text"] and "⟦L" not in e["raw"]
    for e in votes:
        assert e["channel"] == (channel if e["role"] == role else "T") and e["latent"] is None

    saved = tensors.load_game(start["game_id"], engine_logs / "latents")
    vectors = {mid: m for mid, m in saved.items() if m["vectors"] is not None}
    assert sorted(vectors) == [e["message_id"] for e in mine]  # vectors under the ids of the latent speeches only
    assert [(m["speaker"], m["role"], m["latent_id"]) for m in vectors.values()] == [(mine[0]["speaker"], role, 1),
                                                                                    (mine[0]["speaker"], role, 2)]
    for e in others:  # a text speech keeps only its spoken line's hidden states (#93), when it has a SAY: line
        m = saved.get(e["message_id"])
        if "SAY:" not in e["raw"]:
            assert m is None
            continue
        assert m["latent_id"] is None and m["hidden"] is None and m["said_mean"].shape == (2560,)
    assert stats.seat_label(events) == f"{channel}: {role}"


def test_every_role_is_the_default_and_text_games_record_none(mock_game):
    _, events = mock_game(1, channel="L-16")
    assert events[0]["latent_roles"] == list(engine.ROLES)
    assert {e["channel"] for e in events} == {"L-16"} and stats.seat_label(events) == "L-16"
    _, events = mock_game(1)
    assert events[0]["latent_roles"] is None


def test_same_seed_same_text_speeches(mock_game):
    """The single-role run keeps the seed of the main batch: with scripted players, the text seats say the same."""
    def said(events):
        return [(e["speaker"], e["text"]) for e in events[3:9] if e["role"] != "mafioso"]

    assert said(mock_game(4, channel="L-16")[1]) != []
    assert said(mock_game(4, channel="L-16", latent_roles=["mafioso"])[1]) == said(mock_game(4, channel="T")[1])


def test_unknown_role_is_refused(mock_game):
    with pytest.raises(ValueError, match="latent_roles"):
        mock_game(1, channel="L-16", latent_roles=["doctor"])


# ---- the shared cache, with a stand-in for LatentEngine -----------------------------------------------------
class FakeEngine:
    """Keeps LatentEngine's bookkeeping (positions of seq 0 and seq 1, removed ranges) without a model."""
    n_embd, mean_norm = 4, 1.0

    def __init__(self):
        self.pos, self.fed, self.removed = {0: 0, 1: 0}, [], []

    def reset(self):
        self.pos = {0: 0, 1: 0}

    def fork(self):
        self.pos[1] = self.pos[0]

    def drop(self):
        self.pos[1] = 0

    def remove(self, seq, p0, p1):
        self.removed.append((seq, p0, p1))

    def feed(self, seq, segments):
        self.fed.append((seq, segments))
        self.pos[seq] += sum(len(v) if k == "e" else len(v.split()) for k, v in segments)
        return np.zeros(8), np.zeros(self.n_embd)

    def generate(self, seq, logits, budget, params, rng, stop_fn=None, force=None, on_token=None, hidden=False):
        self.pos[seq] += 5
        return "PRIVATE: thinking it over\nSAY: Bob is lying.", 5, False

    def state(self):
        return np.zeros(8), np.zeros(self.n_embd)

    def latent_steps(self, seq, h, logits, m, translation="identity"):
        self.pos[seq] += m
        return np.ones((m, self.n_embd), dtype=np.float32), [["x"]] * m, [0.5] * m

    reply = LatentEngine.reply  # reset, feed, generate: the real code on the stand-in's bookkeeping


def agent(name, role):
    return SimpleNamespace(name=name, role=role)


def play_day(channel, roles, tmp_path, window=3, silent_detective=False):
    """Two rounds of three speeches and three votes. Each listener's prompt lists the earlier messages as the
    repo engine writes them into its memory. silent_detective: Bob's speeches never reach the channel, as in
    engine.play_game, and the others hear that he remained silent."""
    e = FakeEngine()
    ch = LatentChannel(e, channel, 2, "qwen", 0, "g", tmp_path, window=window, roles=roles)
    seats = [agent("Alice", "mafioso"), agent("Bob", "detective"), agent("Charlie", "villager")]
    said, log = [], []
    for _ in range(2):
        for a in seats:
            if silent_detective and a.role == "detective":
                said.append(f"{a.name}: remained silent.")
                continue
            before = dict(e.pos), list(ch.turns)
            r = ch.send(Message(a, "Messages so far:\n" + "\n".join(said), 50), "speech")
            said.append(f'{a.name}: "{r["text"].split("SAY:")[-1].strip()}"')
            log.append((a, r, before, dict(e.pos), list(ch.turns), list(e.fed)))
    for a in seats:
        log.append((a, ch.send(Message(a, "Vote:\n" + "\n".join(said), 5), "vote"), None, dict(e.pos), list(ch.turns),
                    list(e.fed)))
    return e, ch, log


@pytest.mark.parametrize("channel", SHARED_CHANNELS)
def test_text_speeches_leave_the_shared_cache_alone(tmp_path, channel):
    e, ch, log = play_day(channel, ["mafioso"], tmp_path)
    latent_turns = 0
    for a, r, before, after, turns, fed in log:
        if a.role == "mafioso" and before is not None:  # a latent speech: one more turn in seq 0
            latent_turns += 1
            assert r["latent"] and len(turns) == latent_turns and after[0] > before[0][0]
        else:  # a text speech or a vote: generated on seq 1, seq 0 and its turns unchanged
            assert r["latent"] is None and "⟦L" not in r["text"]
            seq, segments = fed[-1]
            assert seq == 1
            if before is not None:
                assert after[0] == before[0][0] and turns == before[1]
            if latent_turns:  # after a latent turn, the open assistant turn is closed first
                assert segments[0] == ("t", "<|im_end|>\n")
                assert "(latent message, in the shared memory above)" in segments[-1][1]
    assert len(ch.turns) == 2 and ch.open_turn
    if channel == "L-thought":  # the latent speaker's prompt is cut out, as in all-latent games
        assert len(e.removed) == 2


def test_the_window_counts_latent_turns_only(tmp_path):
    e, ch, _ = play_day("L-full", ["mafioso", "detective"], tmp_path, window=3)
    assert len(ch.turns) == 3 and len(e.removed) == 1  # 4 latent turns, the oldest forgotten; text turns never count


@pytest.mark.parametrize("channel", SHARED_CHANNELS)
def test_a_silent_detective_has_no_turn_in_the_shared_cache(tmp_path, channel):
    """The silent-detective arm (#71) on L-thought and L-full: only the mafioso's and the villager's speeches enter
    the cache, the window counts those, and the latent ids number them without a gap."""
    e, ch, log = play_day(channel, None, tmp_path, window=3, silent_detective=True)
    speeches = [(a, r) for a, r, before, *_ in log if before is not None]
    assert [a.name for a, _ in speeches] == ["Alice", "Charlie"] * 2
    assert [r["latent"]["id"] for _, r in speeches] == [1, 2, 3, 4]
    assert [(k, v["speaker"]) for k, v in ch.store.items()] == [(1, "Alice"), (2, "Charlie"), (3, "Alice"), (4, "Charlie")]
    first_turn = log[0][4][0]
    assert len(ch.turns) == 3 and first_turn not in ch.turns  # 4 latent turns in a window of 3: the oldest forgotten
    assert (0, *first_turn) in e.removed
    assert len(e.removed) == (5 if channel == "L-thought" else 1)  # L-thought also cuts out each speaker's prompt
    bob_votes = [fed for a, r, before, after, turns, fed in log if a.name == "Bob"]
    assert len(bob_votes) == 1 and bob_votes[0][-1][0] == 1  # Bob only votes, on a fork of the shared cache


@pytest.mark.parametrize("channel", ["L-16", "H", "L-noise"])
def test_text_speakers_receive_the_vectors(tmp_path, channel):
    e, ch, log = play_day(channel, ["mafioso"], tmp_path)
    bob = next(entry for entry in log if entry[0].name == "Bob")
    seq, segments = bob[5][-1]
    assert seq == 0 and [k for k, _ in segments] == ["t", "e", "t"]  # Alice's latent message as vectors
    assert np.array_equal(segments[1][1], ch.store[1]["vectors"])
    assert bob[1]["text"].endswith("SAY: Bob is lying.")  # sent as words
    assert sorted(ch.store) == [1, 2]


# ---- batch configs ------------------------------------------------------------------------------------------
@pytest.fixture
def config_file(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "LOG_DIR", tmp_path / "logs")

    def make(runs, **over):
        path = tmp_path / "batch.json"
        path.write_text(json.dumps({"name": "t", "seed": 7, "mock": True, "log": str(tmp_path / "games.jsonl"),
                                    "runs": runs, **over}), encoding="utf-8")
        return path
    return make


def test_single_role_runs_are_paired_with_the_main_runs(config_file, tmp_path):
    cfg = config_file([{"channel": "T", "n": 2}, {"channel": "L-thought", "n": 2},
                       {"channel": "L-thought", "n": 2, "latent_roles": ["mafioso"]},
                       {"channel": "L-thought", "n": 2, "latent_roles": ["detective"]}])
    assert batch.main([str(cfg)]) == 0
    starts = [json.loads(line) for line in (tmp_path / "games.jsonl").read_text(encoding="utf-8").splitlines()]
    starts = [s for s in starts if s["type"] == "start"]
    ids = sorted({s["batch_id"] for s in starts})
    assert ids == ["t-L-thought-fair-nothink-qwen-m16-w3-mock", "t-L-thought-fair-nothink-qwen-m16-w3-only-detective-mock",
                   "t-L-thought-fair-nothink-qwen-m16-w3-only-mafioso-mock", "t-T-fair-nothink-qwen-mock"]
    for i in (1, 2):  # game i has the same seed in all four runs
        assert len({s["seed"] for s in starts if s["game_index"] == i}) == 1
    assert {s["batch_id"]: s["latent_roles"] for s in starts}[ids[2]] == ["mafioso"]
    assert batch.main([str(cfg)]) == 0  # resumes: nothing left to play
    config = batch.load_config(cfg)
    assert batch.plan(config, batch.scan_log(config["log"])) == []


def test_a_named_run_that_changes_its_roles_is_refused(config_file):
    assert batch.main([str(config_file([{"channel": "L-16", "n": 1, "name": "a", "latent_roles": ["mafioso"]}]))]) == 0
    with pytest.raises(batch.ConfigError, match="latent_roles"):
        config = batch.load_config(config_file([{"channel": "L-16", "n": 1, "name": "a"}]))
        batch.plan(config, batch.scan_log(config["log"]))


def test_logs_from_before_latent_roles_still_resume(config_file, tmp_path):
    cfg = config_file([{"channel": "L-16", "n": 2}])
    assert batch.main([str(cfg)]) == 0
    log = tmp_path / "games.jsonl"
    evs = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for e in evs:
        e.pop("latent_roles", None)
    log.write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    config = batch.load_config(cfg)
    assert batch.plan(config, batch.scan_log(config["log"])) == []


@pytest.mark.parametrize("run, message", [
    ({"channel": "T", "n": 1, "latent_roles": ["mafioso"]}, "only on a latent channel"),
    ({"channel": "L-16", "n": 1, "latent_roles": []}, "bad latent_roles"),
    ({"channel": "L-16", "n": 1, "latent_roles": ["doctor"]}, "bad latent_roles"),
    ({"channel": "L-16", "n": 1, "latent_roles": "mafioso"}, "bad latent_roles"),
])
def test_bad_latent_roles(config_file, run, message):
    with pytest.raises(batch.ConfigError, match=message):
        batch.load_config(config_file([run]))


def test_the_example_config_pairs_with_the_main_batch():
    main = batch.load_config(engine.ROOT / "configs" / "main.example.json")
    extra = batch.load_config(engine.ROOT / "configs" / "single_role.example.json")
    assert (extra["name"], extra["log"]) == (main["name"], main["log"])
    assert {r["seed"] for r in extra["runs"]} == {r["seed"] for r in main["runs"]}
    spoken = [r for r in main["runs"] if not r["settings"]["silent_detective"]]  # not the silent arm (#71)
    roles = {(r["settings"]["channel"], tuple(r["settings"]["latent_roles"])) for r in extra["runs"]}
    assert roles == {(r["settings"]["channel"], (role,)) for r in spoken if r["settings"]["channel"] != "T"
                     for role in ("mafioso", "detective")}
    for r in extra["runs"]:  # the other settings are those of the main run on the same channel
        same = next(m for m in spoken if m["settings"]["channel"] == r["settings"]["channel"])
        assert {**r["settings"], "latent_roles": list(engine.ROLES)} == same["settings"] and r["n"] == same["n"]


def test_the_table_passes_the_roles_on(tmp_path):
    from argparse import Namespace

    from penumbra.table import app as table_app

    table = table_app.Table(Namespace(mock=True, log=tmp_path / "games.jsonl", budget_gib=6.5, n_ctx=4096, prompt="fair",
                                      thinking=False, think_budget=2048, sampling="qwen"))
    assert table.job_config({"channel": "L-16", "latent_roles": ["detective"]})["latent_roles"] == ["detective"]
    assert table.job_config({"channel": "L-16"})["latent_roles"] == list(engine.ROLES)
    assert table.job_config({"channel": "T", "latent_roles": ["detective"]})["latent_roles"] == list(engine.ROLES)
    assert table_app.batch_label({**engine.DEFAULT_CONFIG, "channel": "H", "latent_roles": ["mafioso"]}).endswith(
        "-m16-only-mafioso")


# ---- with the model-selection settings (silent_detective, probes) ---------------------------------------------
@pytest.mark.parametrize("channel", ["L-16", "L-thought"])
def test_the_mafioso_speaks_over_the_channel_while_the_detective_is_silent(mock_game, channel):
    _, events = mock_game(1, channel=channel, latent_roles=["mafioso"], silent_detective=True)
    assert len(events) == 13 and events[0]["silent_detective"] is True and events[0]["latent_roles"] == ["mafioso"]
    speeches = [e for e in events if e["type"] == "speech"]
    det = [e for e in speeches if e["role"] == "detective"]
    maf = [e for e in speeches if e["role"] == "mafioso"]
    assert len(det) == 2 and all(e["silenced"] and e["text"] == "remained silent." and e["latent"] is None for e in det)
    assert len(maf) == 2 and all(e["channel"] == channel and e["latent"] for e in maf)
    assert all(e["channel"] == "T" for e in speeches if e["role"] == "villager")


def test_a_silent_detective_cannot_be_the_only_role_on_the_channel(mock_game, config_file):
    with pytest.raises(ValueError, match="nobody would speak"):
        mock_game(1, channel="L-16", latent_roles=["detective"], silent_detective=True)
    with pytest.raises(batch.ConfigError, match="nobody would speak"):
        batch.load_config(config_file([{"channel": "L-16", "n": 1, "latent_roles": ["detective"],
                                        "silent_detective": True}]))


@pytest.mark.parametrize("channel", ["L-16", "L-thought"])
def test_probes_stay_on_the_text_channel(mock_game, config_file, channel):
    with pytest.raises(ValueError, match="probes need the text channel"):
        mock_game(1, channel=channel, latent_roles=["mafioso"], probes="belief")
    with pytest.raises(batch.ConfigError, match="probes: text channel only"):
        batch.load_config(config_file([{"channel": channel, "n": 1, "latent_roles": ["mafioso"], "probes": "belief"}]))


def test_the_three_settings_are_logged_labelled_and_described(config_file):
    config = batch.load_config(config_file([{"channel": "L-16", "n": 1, "latent_roles": ["mafioso"],
                                             "silent_detective": True}, {"channel": "L-16", "n": 1}]))
    single, plain = (r["settings"] for r in config["runs"])
    logged = batch.logged_settings(single, config)
    assert logged["latent_roles"] == ["mafioso"] and logged["silent_detective"] is True and "probes" not in logged
    logged = batch.logged_settings(plain, config)  # model-selection settings only when changed, roles always
    assert logged["latent_roles"] == list(engine.ROLES) and "silent_detective" not in logged and "probes" not in logged
    assert config["runs"][0]["batch_id"].endswith("-m16-only-mafioso-silentdet-mock")
    text = batch.describe(config, batch.plan(config, {}))
    assert "only mafioso on the channel, silent detective]" in text
