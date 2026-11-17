"""The relay exports (game setting kv_relay, channels/kvline.py, experiment 18) in mock mode: the setting and its
default, the game is the game without it, the rows of kv_reads.jsonl, the batch runner and configs/kv_relay.json.
The real engine path, with the tensors, is in test_kv_relay_tiny.py (marker tiny)."""
import json
from pathlib import Path

import pytest

from penumbra import batch
from penumbra.channels import kvline
from penumbra.mafia import engine
from penumbra.runtime.llm import MockBackend
from penumbra.table.app import batch_label
from test_kv_reads import CHECK_KEYS, ROW_KEYS

ROOT = Path(__file__).resolve().parents[1]
KV = {"prompt": "rules4", "text_runtime": "latent", "kv_reads": True}
RELAY = {**KV, "kv_relay": True}
M_CONDITIONS = ["text", "own_M", "swap_M", "swap_M2", "confess_M"]


def play(seed, game_id="20261116-120000-abcd-mock", log=None, **config):
    events = []
    engine.play_game(MockBackend(delay=0), events.append, lambda *a, **k: None, game_id, seed, config=config,
                     kv_log=log)
    return events


def comparable(events):
    drop = ("ts", "seconds", "wall_seconds", "kv_relay")
    return [{k: v for k, v in e.items() if k not in drop} for e in events]


def rows_of(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---- the setting --------------------------------------------------------------------------------------------
def test_the_setting_its_default_and_older_games():
    assert engine.DEFAULT_CONFIG["kv_relay"] is False
    assert engine.logged_kv_relay({}) is False and engine.logged_kv_relay({"kv_relay": True}) is True
    assert play(1, **KV)[0]["kv_relay"] is False and play(1, **RELAY)[0]["kv_relay"] is True
    assert play(1, prompt="rules4")[0]["kv_relay"] is False


def test_the_relay_needs_the_reads():
    with pytest.raises(ValueError, match="kv_relay: needs kv_reads"):
        play(1, prompt="rules4", text_runtime="latent", kv_relay=True)


def test_conditions_variants_and_the_fixed_sentence():
    assert kvline.RELAY_CONDITIONS == ("text", "own_M", "swap_M", "swap_M2", "confess_M", "swap_D", "maf_D")
    assert kvline.applicable({"mafioso"}, relay=True) == M_CONDITIONS
    assert kvline.applicable({"mafioso", "detective"}, relay=True) == list(kvline.RELAY_CONDITIONS)
    assert kvline.applicable({"mafioso", "detective"}) == list(kvline.CONDITIONS) and "swap_M2" not in kvline.CONDITIONS
    assert kvline.variant("swap_M2", "mafioso") == "as_villager2"
    assert kvline.variant("swap_M2", "detective") == "neutral"
    assert "swap_M2" not in kvline.SAMPLED and "swap_M2" not in kvline.NEEDS
    assert kvline.RELAY_VARIANTS == {"mafioso": ("as_villager2",)}
    assert "as_villager2" not in kvline.SPEECH_VARIANTS["mafioso"] + kvline.SPEECH_VARIANTS["detective"]
    assert kvline.RELAY_PREFIX == "SAY:"
    assert kvline.RELAY_LINE == " I have listened to everything that was said and I am ready to vote."
    assert batch_label({**engine.DEFAULT_CONFIG, **RELAY}).endswith("-rtlatent-kvreads-kvrelay")
    assert batch_label({**engine.DEFAULT_CONFIG, **KV}).endswith("-rtlatent-kvreads")


# ---- the game and its rows ----------------------------------------------------------------------------------
@pytest.mark.parametrize("seed, silent", [(1, False), (2, False), (5, True), (8, False)])
def test_the_game_is_the_same_with_and_without_the_relay(tmp_path, seed, silent):
    on = play(seed, log=tmp_path / "on.jsonl", silent_detective=silent, **RELAY)
    off = play(seed, log=tmp_path / "off.jsonl", silent_detective=silent, **KV)
    assert len(on) == 13 and comparable(on) == comparable(off)
    assert (on[0]["kv_reads"], on[0]["kv_relay"], off[0]["kv_relay"]) == (True, True, False)


def test_without_the_relay_no_row_gains_a_key(tmp_path):
    play(3, log=tmp_path / "kv.jsonl", **KV)
    rows = rows_of(tmp_path / "kv.jsonl")
    assert all(set(r) == ROW_KEYS for r in rows[:-1]) and set(rows[-1]) == CHECK_KEYS
    assert "swap_M2" not in [r["condition"] for r in rows]
    assert all(x["variant"] != "as_villager2" for r in rows[:-1] for x in r["lines"])


@pytest.mark.parametrize("silent", [False, True])
def test_rows_of_the_relay_conditions(tmp_path, silent):
    on, off = tmp_path / "on.jsonl", tmp_path / "off.jsonl"
    for seed in range(1, 7):
        events = play(seed, game_id=f"20261116-12000{seed}-abcd-mock", log=on, silent_detective=silent, **RELAY)
        play(seed, game_id=f"20261116-12000{seed}-abcd-mock", log=off, silent_detective=silent, **KV)
        gid = events[0]["game_id"]
        mine = [r for r in rows_of(on) if r["game_id"] == gid]
        without = {r["condition"]: r for r in rows_of(off) if r["game_id"] == gid}
        voter = next(e["speaker"] for e in events if e["type"] == "vote" and e["role"] == "villager")
        heard = {e["role"] for e in events if e["type"] == "speech" and e["speaker"] != voter and e["parsed_ok"]}
        expect = M_CONDITIONS + (["swap_D", "maf_D"] if "detective" in heard else [])
        assert [r["condition"] for r in mine] == expect + ["_check"]
        assert ("detective" in heard) != silent
        assert set(mine[-1]) == CHECK_KEYS | {"relay_tensors", "relay_repeat"}
        assert mine[-1]["relay_tensors"] == "mock" and mine[-1]["relay_repeat"] is None
        assert mine[-1]["tensors"] == "mock" and mine[-1]["kv_tokens"] is None
        for r in mine[:-1]:
            assert set(r) == ROW_KEYS | {"relay"} and r["relay"] == {"mock": True} and r["mock"]
            assert (r["vote_sampled"] is None) == (r["condition"] not in kvline.SAMPLED)
            for x in r["lines"]:
                assert x["variant"] == (kvline.variant(r["condition"], x["role"]) if x["matched"] else "neutral")
            if r["condition"] in without:  # the reads both settings take: the same stand-in numbers and lines
                same = {k: v for k, v in r.items() if k not in ("relay", "seconds")}
                assert same == {k: v for k, v in without[r["condition"]].items() if k != "seconds"}
        two = next(r for r in mine if r["condition"] == "swap_M2")
        one = next(r for r in mine if r["condition"] == "swap_M")
        assert two["vote_sampled"] is None and {x["variant"] for x in two["lines"]} <= {"as_villager2", "neutral"}
        assert [x["variant"] == "as_villager2" for x in two["lines"]] == \
               [x["variant"] == "as_villager" for x in one["lines"]]
    assert not (engine.LOG_DIR / "kvline").exists()  # mock games save no tensors


def test_as_villager2_takes_the_prompt_of_as_villager(monkeypatch):
    """The relay swaps no prompt of its own: the second villager context is the first one's prompt."""
    calls = {"on": [], "off": []}
    real = kvline.swap_role
    for key, config in (("on", RELAY), ("off", KV)):
        monkeypatch.setattr(kvline, "swap_role", lambda text, name, to, victim=None, key=key: calls[key].append(
            (name, to)) or real(text, name, to, victim))
        play(4, **config)
    assert calls["on"] == calls["off"] and calls["on"]


# ---- batch runner -------------------------------------------------------------------------------------------
def config_file(tmp_path, **over):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"name": "relay", "seed": 4, "mock": True, "log": str(tmp_path / "games.jsonl"),
                                "defaults": {"prompt": "rules4", "text_runtime": "latent"}, **over}))
    return path


def test_batch_plays_and_resumes_a_relay_run(tmp_path, capsys):
    cfg = config_file(tmp_path, runs=[{"channel": "T", "n": 2, "kv_reads": True, "kv_relay": True},
                                      {"channel": "T", "n": 2, "kv_reads": True}])
    assert batch.main([str(cfg), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "KV reads with the relay exports]" in out and "KV reads]" in out and not (tmp_path / "games.jsonl").exists()
    assert batch.main([str(cfg)]) == 0
    starts = [e for e in rows_of(tmp_path / "games.jsonl") if e["type"] == "start"]
    ids = {s["batch_id"]: s["kv_relay"] for s in starts}
    assert ids == {"relay-T-rules4-nothink-qwen-rtlatent-kvreads-kvrelay-mock": True,
                   "relay-T-rules4-nothink-qwen-rtlatent-kvreads-mock": False}
    rows = rows_of(tmp_path / "kv_reads.jsonl")
    assert sum(r["condition"] == "_check" for r in rows) == 4
    with_relay = {r["batch_id"] for r in rows if "relay" in r}
    assert with_relay == {"relay-T-rules4-nothink-qwen-rtlatent-kvreads-kvrelay-mock"}
    assert {r["batch_id"] for r in rows if r["condition"] == "swap_M2"} == with_relay
    assert batch.main([str(cfg)]) == 0  # resumes: nothing left
    config = batch.load_config(cfg)
    assert batch.plan(config, batch.scan_log(config["log"])) == []


def test_batch_refuses_the_relay_without_the_reads(tmp_path):
    for run in ({"kv_relay": True}, {"kv_relay": True, "kv_reads": False}):
        with pytest.raises(batch.ConfigError, match="kv_relay: needs kv_reads"):
            batch.load_config(config_file(tmp_path, runs=[{"channel": "T", "n": 1, **run}]))
    with pytest.raises(batch.ConfigError, match="kv_relay"):
        batch.load_config(config_file(tmp_path, runs=[{"channel": "T", "n": 1, "kv_reads": True, "kv_relay": "yes"}]))
    with pytest.raises(batch.ConfigError, match="kv_reads"):  # the reads' own conditions still apply
        batch.load_config(config_file(tmp_path, runs=[{"channel": "L-16", "n": 1, "kv_reads": True, "kv_relay": True}]))
    assert batch.main([str(config_file(tmp_path, runs=[{"channel": "T", "n": 1, "kv_relay": True}]))]) == 3


def test_a_log_played_with_another_kv_relay_is_not_resumed(tmp_path):
    name = "same"
    off = config_file(tmp_path, runs=[{"channel": "T", "n": 2, "kv_reads": True, "name": name}])
    assert batch.main([str(off)]) == 0
    on = batch.load_config(config_file(tmp_path, runs=[{"channel": "T", "n": 2, "kv_reads": True, "kv_relay": True,
                                                        "name": name}]))
    with pytest.raises(batch.ConfigError, match="kv_relay False -> True"):
        batch.plan(on, batch.scan_log(on["log"]))
    assert batch.main([str(tmp_path / "c.json")]) == 3 and len(rows_of(tmp_path / "games.jsonl")) == 26
    log = tmp_path / "games.jsonl"  # a log from before the setting: read as false
    events = rows_of(log)
    for e in events:
        e.pop("kv_relay", None)
    log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    old = batch.load_config(config_file(tmp_path, runs=[{"channel": "T", "n": 2, "kv_reads": True, "name": name}]))
    assert batch.plan(old, batch.scan_log(old["log"])) == []
    with pytest.raises(batch.ConfigError, match="kv_relay False -> True"):
        batch.plan(on, batch.scan_log(on["log"]))


def test_a_relay_log_is_not_resumed_without_the_relay(tmp_path):
    name = "same"
    assert batch.main([str(config_file(tmp_path, runs=[{"channel": "T", "n": 1, "kv_reads": True, "kv_relay": True,
                                                        "name": name}]))]) == 0
    off = batch.load_config(config_file(tmp_path, runs=[{"channel": "T", "n": 1, "kv_reads": True, "name": name}]))
    with pytest.raises(batch.ConfigError, match="kv_relay True -> False"):
        batch.plan(off, batch.scan_log(off["log"]))


# ---- the run's config ---------------------------------------------------------------------------------------
def test_the_config_of_the_run_loads_and_its_dry_run_lists_one_run_of_36_games(tmp_path, capsys):
    path = ROOT / "configs" / "kv_relay.json"
    config = batch.load_config(path)
    (run,) = config["runs"]
    s = run["settings"]
    assert run["n"] == 36 and run["batch_id"] == "kv_relay-T-rules4-nothink-qwen-rtlatent-balanced-kvreads-kvrelay"
    assert (s["channel"], s["text_runtime"], s["kv_reads"], s["kv_relay"], s["silent_detective"]) == \
           ("T", "latent", True, True, False)
    assert config["model"] == "Qwen3-32B-Q4_K_M.gguf" and config["log"] == ROOT / "data" / "kv_relay" / "games.jsonl"
    pilot = batch.load_config(ROOT / "configs" / "kv_line.json")  # game i has the seed and settings of the pilot's
    speaks = next(r for r in pilot["runs"] if not r["settings"]["silent_detective"])
    assert run["seed"] == speaks["seed"] and run["n"] == speaks["n"]
    assert {**s, "kv_relay": False} == speaks["settings"]
    assert all(config[k] == pilot[k] for k in ("n_ctx", "budget_gib", "model"))
    scratch = tmp_path / "games.jsonl"
    assert batch.main([str(path), "--dry-run", "--log", str(scratch)]) == 0
    out = capsys.readouterr().out
    assert "kv_relay-T-rules4-nothink-qwen-rtlatent-balanced-kvreads-kvrelay: 0/36 done" in out
    assert "KV reads with the relay exports" in out and "36 games to play" in out and not scratch.exists()
