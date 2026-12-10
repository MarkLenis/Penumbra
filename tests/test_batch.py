"""The batch runner with scripted players: seeds, resume after a cut-off game, and config checks.

    python -m pytest tests

Needs third_party/llm-mafia-game (see third_party/README.md); skipped without it.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "third_party" / "llm-mafia-game").exists():
    pytest.skip("third_party/llm-mafia-game is not fetched (tools/fetch_mafia_game.py)", allow_module_level=True)

from penumbra import batch  # noqa: E402
from penumbra.mafia import engine  # noqa: E402

# Fields that differ between two plays of the same seed.
VOLATILE = {"game_id", "message_id", "ts", "seconds", "wall_seconds"}


@pytest.fixture
def make_config(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "LOG_DIR", tmp_path / "logs")

    def make(**over):
        cfg = {"name": "t", "seed": 7, "mock": True, "log": str(tmp_path / "games.jsonl"),
               "runs": [{"channel": "T", "n": 2}, {"channel": "L-16", "n": 2}], **over}
        path = tmp_path / "batch.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return path
    return make


def events(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def by_game(evs):
    games = {}
    for e in evs:
        games.setdefault(e["game_id"], []).append(e)
    return games


def stable(game):
    return [{k: v for k, v in e.items() if k not in VOLATILE} for e in game]


def test_seeds_are_fixed_and_shared_across_runs():
    assert batch.game_seed(1, 1) == 1454739804  # same on every machine: a change here breaks resuming old batches
    assert batch.game_seed(7, 1) != batch.game_seed(7, 2)


def test_plays_every_game_once_then_skips(make_config, tmp_path):
    cfg = make_config()
    assert batch.main([str(cfg)]) == 0
    games = by_game(events(tmp_path / "games.jsonl"))
    assert len(games) == 4
    starts = [g[0] for g in games.values()]
    assert all(len(g) == 13 and g[-1]["type"] == "result" for g in games.values())
    assert {(s["batch_id"], s["game_index"], s["batch_size"]) for s in starts} == {
        ("t-T-fair-nothink-qwen-mock", 1, 2), ("t-T-fair-nothink-qwen-mock", 2, 2),
        ("t-L-16-fair-nothink-qwen-m16-mock", 1, 2), ("t-L-16-fair-nothink-qwen-m16-mock", 2, 2)}
    # Game i has the same seed in every run, so the runs differ only in their settings.
    seeds = {(s["batch_id"].split("-")[1], s["game_index"]): s["seed"] for s in starts}
    assert seeds[("T", 1)] == seeds[("L", 1)] == batch.game_seed(7, 1)

    assert batch.main([str(cfg)]) == 0
    assert len(events(tmp_path / "games.jsonl")) == 4 * 13


def test_resumes_a_game_that_was_cut_off(make_config, tmp_path):
    cfg = make_config()
    log = tmp_path / "games.jsonl"
    assert batch.main([str(cfg)]) == 0
    full = events(log)
    last = full[-1]["game_id"]
    original = [e for e in full if e["game_id"] == last]
    # Crash in the middle of the last game: its vote and result events are missing, and the last line is half written.
    cut = [e for e in full if not (e["game_id"] == last and e["type"] in ("vote", "result"))]
    log.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in cut) + '{"game_id": "x", "tu',
                   encoding="utf-8")

    config = batch.load_config(cfg)
    todo = batch.plan(config, batch.scan_log(config["log"]))
    assert [(r["batch_id"], i) for r, i, _ in todo] == [(original[0]["batch_id"], original[0]["game_index"])]

    assert batch.main([str(cfg)]) == 0
    games = by_game(events(log))  # every line parses: the half-written one was dropped
    assert len(games) == 5 and len(games[last]) == 9  # the cut-off game stays, without its 3 votes and result
    replay = next(g for gid, g in games.items() if g[0]["game_index"] == original[0]["game_index"]
                  and g[0]["batch_id"] == original[0]["batch_id"] and gid != last)
    assert stable(replay) == stable(original)  # same seed, same game
    assert batch.main([str(cfg), "--dry-run"]) == 0


def test_refuses_a_log_written_with_other_seeds(make_config):
    assert batch.main([str(make_config())]) == 0
    assert batch.main([str(make_config(seed=8))]) == 3


def test_refuses_a_named_run_whose_settings_changed(make_config):
    assert batch.main([str(make_config(runs=[{"channel": "T", "n": 1, "name": "a"}]))]) == 0
    with pytest.raises(batch.ConfigError, match="channel 'T' -> 'L-16'"):
        config = batch.load_config(make_config(runs=[{"channel": "L-16", "n": 1, "name": "a"}]))
        batch.plan(config, batch.scan_log(config["log"]))


@pytest.mark.parametrize("field, logged", [
    ("prompt_hash", "0000000000"),  # e.g. a role briefing was edited between two sittings of the same batch
    ("n_ctx", 2048),
    ("sampling_params", {"temp": 0.3}),
])
def test_refuses_a_log_played_with_other_generation_settings(make_config, tmp_path, field, logged):
    cfg = make_config()
    assert batch.main([str(cfg)]) == 0
    log = tmp_path / "games.jsonl"
    evs = events(log)
    evs[0][field] = logged
    log.write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    with pytest.raises(batch.ConfigError, match=f"{field} {logged!r}"[:20]):
        config = batch.load_config(cfg)
        batch.plan(config, batch.scan_log(config["log"]))
    assert batch.main([str(cfg)]) == 3


def test_game_ids_never_repeat(monkeypatch):
    from datetime import datetime
    now = datetime(2026, 10, 6, 12, 0, 0)
    tokens = iter(["aaaa", "aaaa", "aaaa", "bbbb"])
    monkeypatch.setattr(batch.secrets, "token_hex", lambda n: next(tokens))
    used = {"20261006-120000-aaaa-mock"}
    assert batch.new_game_id(True, used, now) == "20261006-120000-bbbb-mock"
    assert "20261006-120000-bbbb-mock" in used


@pytest.mark.parametrize("over, message", [
    ({"runs": [{"channel": "X", "n": 1}]}, "bad channel"),
    ({"runs": [{"channel": "T", "n": 0}]}, "n must be"),
    ({"runs": [{"channel": "T", "n": 1, "temp": 0.3}]}, "unknown keys: temp"),
    ({"runs": [{"channel": "T", "n": 1}, {"channel": "T", "n": 2}]}, "already used"),
    ({"defaults": {"sampling": "greedy"}}, "bad sampling"),
    ({"order": "random"}, "order"),
    ({"defaults": {"prompt": {}}}, "bad prompt"),
    ({"runs": [{"channel": [], "n": 1}]}, "bad channel"),
    ({"defaults": {"latent_steps": True}}, "bad latent_steps"),
    ({"mock": False, "server": {"url": "http://127.0.0.1:8080"}}, "server"),
    ({"server": {"url": "http://127.0.0.1:8080", "model": "m.gguf"}}, "not with mock"),
    ({"mock": False, "server": {"url": "http://127.0.0.1:8080", "model": "m.gguf"}}, "latent channels"),
    ({"model": "Qwen3-32B-Q4_K_M"}, "model: a .gguf"),
    ({"model": 32}, "model: a .gguf"),
    ({"mock": False, "model": "m.gguf", "server": {"url": "http://127.0.0.1:8080", "model": "m.gguf"},
      "runs": [{"channel": "T", "n": 1}]}, "not with \"server\""),
])
def test_config_errors(make_config, over, message):
    with pytest.raises(batch.ConfigError, match=message):
        batch.load_config(make_config(**over))


def test_a_changed_notes_budget_names_the_batch_and_is_checked(make_config):
    config = batch.load_config(make_config(defaults={"notes_budget": 400}, runs=[{"channel": "T", "n": 1}]))
    run = config["runs"][0]
    assert run["batch_id"] == "t-T-fair-nothink-qwen-notes400-mock"
    assert batch.logged_settings(run["settings"], config)["notes_budget"] == 400
    default = batch.load_config(make_config(runs=[{"channel": "T", "n": 1}]))
    assert "notes_budget" not in batch.logged_settings(default["runs"][0]["settings"], default)


def test_the_notes_budget_reaches_the_model_and_the_log(mock_game, monkeypatch):
    from penumbra.runtime.llm import MockBackend

    budgets = []
    real = MockBackend.generate
    monkeypatch.setattr(MockBackend, "generate", lambda self, prompt, max_tokens, **kw: (
        budgets.append(max_tokens), real(self, prompt, max_tokens, **kw))[1])
    _, events = mock_game(prompt="fair", notes_budget=400)
    assert events[0]["notes_budget"] == 400 and min(budgets) >= 400
    _, events = mock_game(prompt="fair", thinking=True, notes_budget=400)
    assert events[0]["notes_budget"] is None


def test_a_server_model_is_part_of_the_logged_settings(make_config):
    config = batch.load_config(make_config(mock=False, server={"url": "http://127.0.0.1:8080", "model": "m.gguf"},
                                           runs=[{"channel": "T", "n": 1}]))
    assert batch.logged_settings(config["runs"][0]["settings"], config)["model"] == "m.gguf"


def test_the_config_names_the_in_process_model(make_config, tmp_path, monkeypatch):
    default = batch.load_config(make_config(mock=False))
    assert default["model"] == engine.MODEL_FILE and default["model_path"] == engine.MODEL_PATH
    assert batch.logged_settings(default["runs"][0]["settings"], default)["model"] == engine.MODEL_FILE
    config = batch.load_config(make_config(mock=False, model="Qwen3-32B-Q4_K_M.gguf"))
    assert config["model"] == "Qwen3-32B-Q4_K_M.gguf"
    assert {batch.logged_settings(r["settings"], config)["model"] for r in config["runs"]} == {"Qwen3-32B-Q4_K_M.gguf"}
    assert "model: " in batch.describe(config, batch.plan(config, {}))
    mocked = batch.load_config(make_config())
    assert "model: " not in batch.describe(mocked, batch.plan(mocked, {}))
    mock = batch.load_config(make_config(model="Qwen3-32B-Q4_K_M.gguf"))  # mock ignores it
    from penumbra.runtime.llm import MockBackend
    assert batch.logged_settings(mock["runs"][0]["settings"], mock)["model"] == MockBackend.name


def test_a_bare_model_name_is_found_in_models_then_in_penumbra_models_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("PENUMBRA_MODELS_DIR", raising=False)
    name = "Not-In-Models-Q4_K_M.gguf"
    assert batch.model_path(name) == engine.ROOT / "models" / name  # the error names models/
    (tmp_path / name).write_bytes(b"GGUF")
    monkeypatch.setenv("PENUMBRA_MODELS_DIR", str(tmp_path))
    assert batch.model_path(name) == tmp_path / name
    assert batch.model_path("models/x.gguf") == engine.ROOT / "models" / "x.gguf"
    assert batch.model_path(str(tmp_path / name)) == tmp_path / name


def test_the_backend_loads_the_configs_model(make_config, tmp_path, monkeypatch):
    from penumbra.runtime import llm

    gguf = tmp_path / "Qwen3-32B-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")
    loaded = []
    monkeypatch.setattr(llm, "LlamaBackend", lambda path, n_ctx: loaded.append((path, n_ctx)) or "backend")
    monkeypatch.setattr(batch.time, "sleep", lambda s: None)
    config = batch.load_config(make_config(mock=False, model=str(gguf), n_ctx=8192))
    gpu = type("Gpu", (), {"mark_loaded": lambda self: None})()
    assert batch.load_backend(config, gpu) == "backend" and loaded == [(gguf, 8192)]
    with pytest.raises(FileNotFoundError, match="nothing.gguf"):
        batch.load_backend(batch.load_config(make_config(mock=False, model=str(tmp_path / "nothing.gguf"))), gpu)


def test_refuses_a_log_played_with_another_model(make_config, tmp_path):
    config = batch.load_config(make_config(mock=False, model="Qwen3-32B-Q4_K_M.gguf", runs=[{"channel": "T", "n": 1}]))
    run = config["runs"][0]
    start = {"type": "start", "game_id": "g1", "batch_id": run["batch_id"], "game_index": 1,
             "seed": batch.game_seed(run["seed"], 1), **batch.logged_settings(run["settings"], config)}
    games = {(run["batch_id"], 1): {"complete": [start], "partial": []}}
    assert batch.plan(config, games) == []
    games[(run["batch_id"], 1)]["complete"] = [{**start, "model": engine.MODEL_FILE}]
    with pytest.raises(batch.ConfigError, match="model 'Qwen3-4B-Q4_K_M.gguf' -> 'Qwen3-32B-Q4_K_M.gguf'"):
        batch.plan(config, games)


def test_named_runs_repeat_settings(make_config):
    config = batch.load_config(make_config(runs=[{"channel": "T", "n": 1}, {"channel": "T", "n": 1, "name": "rep2", "seed": 9}]))
    assert [r["batch_id"] for r in config["runs"]] == ["t-T-fair-nothink-qwen-mock", "t-rep2-mock"]
    assert [r["seed"] for r in config["runs"]] == [7, 9]


def test_latent_runs_drop_thinking(make_config):
    config = batch.load_config(make_config(defaults={"thinking": True, "prompt": "explained"},
                                           runs=[{"channel": "T", "n": 1}, {"channel": "L-full", "n": 1}]))
    t, latent = (r["settings"] for r in config["runs"])
    assert (t["thinking"], t["prompt"]) == (True, "explained")
    assert (latent["thinking"], latent["prompt"]) == (False, "fair")


def test_log_option_writes_to_the_given_file_only(make_config, tmp_path):
    cfg = make_config()
    scratch = tmp_path / "smoke" / "games.jsonl"
    assert batch.main([str(cfg), "--log", str(scratch)]) == 0
    assert not (tmp_path / "games.jsonl").exists()  # the config's log is untouched
    assert len(by_game(events(scratch))) == 4
    assert batch.main([str(cfg), "--log", str(scratch)]) == 0  # resumes from the scratch log: nothing left
    assert len(events(scratch)) == 4 * 13


def test_games_option_plays_the_first_games_of_every_run_with_their_seeds(make_config, tmp_path, capsys):
    cfg = make_config(runs=[{"channel": "T", "n": 5}, {"channel": "L-16", "n": 1}])
    scratch = tmp_path / "smoke.jsonl"
    assert batch.main([str(cfg), "--games", "2", "--log", str(scratch), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "0/2 done (first 2 of 5, --games)" in out and "0/1 done" in out and "3 games to play" in out
    assert not scratch.exists()

    assert batch.main([str(cfg), "--games", "2", "--log", str(scratch)]) == 0
    starts = [g[0] for g in by_game(events(scratch)).values()]
    assert sorted((s["batch_id"], s["game_index"], s["seed"]) for s in starts) == [
        ("t-L-16-fair-nothink-qwen-m16-mock", 1, batch.game_seed(7, 1)),
        ("t-T-fair-nothink-qwen-mock", 1, batch.game_seed(7, 1)),
        ("t-T-fair-nothink-qwen-mock", 2, batch.game_seed(7, 2))]

    # Game i of the capped log is game i of the full run: same seed, same game.
    assert batch.main([str(cfg)]) == 0
    full = {(g[0]["batch_id"], g[0]["game_index"]): g for g in by_game(events(tmp_path / "games.jsonl")).values()}
    for game in by_game(events(scratch)).values():
        twin = stable(full[(game[0]["batch_id"], game[0]["game_index"])])
        assert ({**stable(game)[0], "batch_size": None}, stable(game)[1:]) == ({**twin[0], "batch_size": None}, twin[1:])
        assert (stable(game)[0]["batch_size"], twin[0]["batch_size"]) in ((2, 5), (1, 1))

    # The resume check works on the scratch log as usual.
    assert batch.main([str(make_config(seed=8, runs=[{"channel": "T", "n": 5}])), "--games", "2",
                       "--log", str(scratch)]) == 3


@pytest.mark.parametrize("argv, message", [
    (["--games", "2"], "--games needs --log"),
    (["--games", "0", "--log", "x.jsonl"], "--games: a positive integer"),
])
def test_games_option_refuses_bad_use(make_config, tmp_path, capsys, argv, message):
    cfg = make_config()
    assert batch.main([str(cfg), *argv]) == 3
    assert message in capsys.readouterr().err
    assert not (tmp_path / "games.jsonl").exists() and not (tmp_path / "x.jsonl").exists()


def test_a_run_with_explicit_seeds(make_config, tmp_path):
    path = make_config(runs=[{"channel": "T", "seeds": [11, 5, 99]}])
    config = batch.load_config(path)
    assert config["runs"][0]["n"] == 3
    assert batch.main([str(path)]) == 0
    starts = [e for e in events(tmp_path / "games.jsonl") if e["type"] == "start"]
    assert [(e["game_index"], e["seed"]) for e in starts] == [(1, 11), (2, 5), (3, 99)]
    assert batch.main([str(path)]) == 0   # resumes: nothing left to play
    assert len([e for e in events(tmp_path / "games.jsonl") if e["type"] == "start"]) == 3


@pytest.mark.parametrize("run, match", [
    ({"channel": "T", "seeds": []}, "non-empty"),
    ({"channel": "T", "seeds": [1, 1]}, "each seed once"),
    ({"channel": "T", "seeds": [1, -2]}, "non-negative"),
    ({"channel": "T", "seeds": [1, 2], "n": 3}, "n must equal"),
    ({"channel": "T", "seeds": [1, 2], "seed": 4}, "give one of them"),
])
def test_bad_seed_lists(make_config, run, match):
    with pytest.raises(batch.ConfigError, match=match):
        batch.load_config(make_config(runs=[run]))
