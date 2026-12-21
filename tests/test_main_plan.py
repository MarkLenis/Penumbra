"""The plan of the main batch (#17 phase one, #5; experiments/15_main_plan): configs/main.json plays the pilot's
settings in nine paired runs, power.py's numbers (exact McNemar power, the probe's interval, the cost), the
checkpoint's technical checks (checkpoint.py) and the upload order of the runtime's sync (remote.py)."""
import json
import sys
from pathlib import Path

import pytest

from penumbra import batch
from penumbra.analysis import stats
from penumbra.channels.latent import latent_from
from penumbra.mafia import engine

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "third_party" / "llm-mafia-game").exists():
    pytest.skip("third_party/llm-mafia-game is not fetched (tools/fetch_mafia_game.py)", allow_module_level=True)

sys.path.insert(0, str(ROOT / "experiments" / "15_main_plan"))

import checkpoint  # noqa: E402
import power  # noqa: E402
import remote  # noqa: E402

CONFIG = ROOT / "configs" / "main.json"
T = ("T", None, None)


def cell_of(run):
    s = run["settings"]
    return T if s["channel"] == "T" else (s["channel"], s["latent_translation"],
                                          latent_from(s["channel"], s["latent_from"]))


def test_the_main_batch_plays_the_planned_cells():
    cfg = batch.load_config(CONFIG)
    spoken = [r for r in cfg["runs"] if not r["settings"]["silent_detective"]]
    silent = [r for r in cfg["runs"] if r["settings"]["silent_detective"]]
    main, hard, noise = ("L-16", "soft", "say_start"), ("L-16", "hard", "say_start"), ("L-noise", "soft", "say_start")
    h = ("H", "soft", "say_start")
    assert [(cell_of(r), r["n"]) for r in spoken] == [(T, 240), (main, 240), (h, 240), (hard, 120), (noise, 120)]
    assert [(cell_of(r), r["n"]) for r in silent] == [(T, 240), (main, 240), (h, 240), (noise, 24)]  # #121: the checkpoint's 24
    assert sum(r["n"] for r in cfg["runs"]) == 1704 and len({r["batch_id"] for r in cfg["runs"]}) == 9
    assert cfg["order"] == "interleave"  # an early stop leaves the same game indices in every run
    assert cfg["model"] == "Qwen3-32B-Q4_K_M.gguf" and cfg["log"] == engine.ROOT / "data" / "main" / "games.jsonl"
    # balanced speaking order (#72): every role speaks last equally often
    assert all(r["n"] % 6 == 0 and r["settings"]["speaking_order"] == "balanced" for r in cfg["runs"])
    # team decisions: T on the latent engine, no identity, no L-thought or L-full (D5, D11), H only @say_start
    # (#106), no belief probes (D13), every role on the channel (the single-role runs are phase two)
    assert all(engine.text_runtime(r["settings"]) == "latent" for r in cfg["runs"] if cell_of(r) == T)
    assert all(r["settings"]["latent_translation"] != "identity" for r in cfg["runs"] if cell_of(r) != T)
    assert not {r["settings"]["channel"] for r in cfg["runs"]} & {"L-thought", "L-full"}
    assert {r["settings"]["probes"] for r in cfg["runs"]} == {"none"}
    # K2's second condition reads the villager's vote again on the silent L-16 run, and only there
    reads = [r for r in cfg["runs"] if r["settings"]["replace_reads"]]
    assert [(cell_of(r), r["settings"]["silent_detective"]) for r in reads] == [(main, True)]
    assert all(r["settings"]["latent_roles"] == list(engine.ROLES) for r in cfg["runs"] if cell_of(r) != T)


def test_only_n_and_the_seed_differ_from_the_pilot():
    cfg = batch.load_config(CONFIG)
    pilot_cfg = batch.load_config(ROOT / "configs" / "pilot_32b.json")
    pilot = {cell_of(r): r for r in pilot_cfg["runs"]}

    def logged(run, config):  # what the start event records, without the silence and the reads after the vote
        apart = ("silent_detective", "replace_reads", "replace_donors")
        return {k: v for k, v in batch.logged_settings(run["settings"], config).items() if k not in apart}

    for r in cfg["runs"]:
        same = pilot[cell_of(r)]
        assert {**r["settings"], "silent_detective": False, "replace_reads": False} == same["settings"]
        assert logged(r, cfg) == logged(same, pilot_cfg)  # model, context, sampling and the prompt's hash too
    assert (cfg["n_ctx"], cfg["budget_gib"]) == (4096, 34)
    # one seed, so game i is paired across the nine runs, and not the pilot's: no pilot game is in the main batch
    assert len({r["seed"] for r in cfg["runs"]}) == 1
    assert {r["seed"] for r in cfg["runs"]}.isdisjoint({r["seed"] for r in pilot.values()})
    # the single-role runs of phase two pair with it (#55)
    extra = batch.load_config(ROOT / "configs" / "single_role.example.json")
    assert (extra["name"], extra["log"]) == (cfg["name"], cfg["log"])
    assert {r["seed"] for r in extra["runs"]} == {r["seed"] for r in cfg["runs"]}
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    example = json.loads((ROOT / "configs" / "main.example.json").read_text(encoding="utf-8"))
    assert raw["defaults"] == example["defaults"]


def test_a_mock_copy_plays_every_run(tmp_path):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg.update(mock=True, log=str(tmp_path / "games.jsonl"))
    for r in cfg["runs"]:
        r["n"] = 1
    path = tmp_path / "main.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert batch.main([str(path)]) == 0
    played = batch.scan_log(tmp_path / "games.jsonl")
    assert len(played) == 9 and all(g["complete"] for g in played.values())


def test_a_run_played_again_with_the_reads_is_not_counted_twice(mock_game):
    def game(gid, index, reads):
        events = [dict(e) for e in mock_game(seed=index)[1]]
        events[0].update(game_id=gid, game_index=index, seed=index, replace_reads=reads,
                         batch_id="main-L-16-silentdet-balanced" + ("-replace" if reads else ""))
        return events
    old, new = [game(f"old{i}", i, False) for i in (1, 2)], [game("new1", 1, True)]
    assert [g[0]["game_id"] for g in stats.without_replays(old + new)] == ["old2", "new1"]
    assert stats.without_replays(old) == old


def test_exact_mcnemar_power():
    # 10 discordant pairs: 9 to 1 rejects (p = 0.021), 8 to 2 does not (p = 0.109)
    assert power.critical(10) == 9 and power.critical(5) == 6
    assert power.upper_tail(9, 10, 0.5) == pytest.approx(11 / 1024)
    assert power.mcnemar_power(240, 0.2, 0.2) == 0.0 and power.mcnemar_power(240, 0.1, 0.3) == 0.0
    p = [power.mcnemar_power(n, 8 / 30, 4 / 30) for n in (30, 120, 240)]
    assert p[0] < p[1] < p[2] and 0.85 < p[2] < 0.95 and p[0] < 0.2  # the pilot's 8:4 of 30 pairs
    assert power.smallest_gap(240, 12 / 30) == pytest.approx(0.12)
    assert power.smallest_gap(300, 12 / 30) < power.smallest_gap(120, 12 / 30)
    assert power.smallest_gap(5, 0.4) is None  # 5 pairs cannot reject


def test_the_report_reads_the_pilot_and_the_config(capsys):
    assert power.main([]) == 0
    out = capsys.readouterr().out
    assert "| L-16 soft @say_start | 20/30 | 9/30 |" in out  # the pilot's cell, from its log
    assert "| detective silent: L-16 soft @say_start against T-silent | 8:4 of 30 | +13% | 240 | 90% | 12.0% |" in out
    assert "| L-16 soft @say_start | +0.09 (+0.00 to +0.17) | 240 | ±0.030 | 50% / 90% / 100% | 90% |" in out
    assert "| own - villager_other | 0.27 | 240 (planned) | ±0.034 | +0.049 | 82% / 100% | 82% |" in out
    assert "| L-16 soft @say_start, detective silent, with the reads | 240 | 54 | 3.61 | 45 |" in out
    assert "| **All runs** | **1704** | | **16.9** | **211** |" in out
    assert out == (ROOT / "experiments" / "15_main_plan" / "logs" / "power.txt").read_text(encoding="utf-8")
    probes = power.probe_intervals()
    assert probes["L-16 soft @say_start"] == (0.09, 0.0, 0.17) and probes["L-noise soft @say_start"][0] == -0.42
    assert power.main(["--units-per-hour", "6"]) == 0
    assert "| **All runs** | **1704** | | **16.9** | **101** |" in capsys.readouterr().out
    spread = power.read_spread()  # experiment 20's per-game differences, as its report has them
    assert {k: (round(m, 3), n) for k, (m, _, n) in spread.items()} == {
        ("own", "villager_other"): (0.025, 36), ("mafioso_other", "villager_other"): (0.086, 36)}


@pytest.fixture
def mock_main(tmp_path):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg.update(mock=True, log=str(tmp_path / "games.jsonl"))
    for r in cfg["runs"]:
        r["n"] = 2
    path = tmp_path / "main.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert batch.main([str(path)]) == 0
    return path


def test_the_checkpoint_counts_what_was_saved_and_prints_no_outcome(mock_main, tmp_path, capsys):
    log, latents = tmp_path / "games.jsonl", engine.LOG_DIR / "latents"
    table = checkpoint.rows(log, latents)
    assert len(table) == 9 and all(r["games"] == 2 for r in table.values())
    for bid, r in table.items():
        speeches = 8 if "-silentdet" in bid else 12  # a silenced detective's speeches are not counted
        assert r["speeches"] == speeches and r["replies"] == speeches + 6
        assert r["latent"] == r["vectors"] == r["hidden"] == (0 if bid.startswith("main-T-") else speeches)
    capsys.readouterr()
    assert checkpoint.main([str(log), "--latents", str(latents), "--config", str(mock_main)]) == 0
    out = capsys.readouterr().out
    assert "18 complete games" in out and "72 and 72 of 72 latent speeches" in out
    assert "forecast for the 18 games of main.json" in out and "no game yet" not in out
    assert not any(word in out for word in ("wins", "villager", "mafia", "vote"))  # the plan: no comparison here
    # vectors that were not saved are counted as missing, and a run without a game is named in the forecast
    lost = checkpoint.rows(log, tmp_path / "nowhere")
    assert all(r["vectors"] == r["hidden"] == r["said"] == 0 for r in lost.values())
    assert sum(r["latent"] for r in lost.values()) == 72
    cfg = batch.load_config(mock_main)
    first = cfg["runs"][0]["batch_id"]
    assert checkpoint.forecast({k: v for k, v in table.items() if k != first}, cfg)[2] == [first]


def test_the_sync_uploads_the_games_before_the_status(mock_main, tmp_path, monkeypatch):
    # at the first checkpoint the status was built first and failed, so no game left the runtime before it was removed
    log = tmp_path / "games.jsonl"
    text = remote.status(log)
    assert "18 complete games" in text and "   2  main-T-rules4-nothink-qwen-rtlatent-balanced-mock" in text

    class Api:
        sent = []

        def upload_file(self, path_in_repo, **kw):
            self.sent.append(path_in_repo)

        def upload_folder(self, path_in_repo, **kw):
            self.sent.append(path_in_repo)

    monkeypatch.setattr(remote, "status", lambda log: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        remote.sync_once(Api(), log, "t")
    # the reads of the silent L-16 run go with the log: they are in no other file
    assert Api.sent[:2] == ["main/games.jsonl", "main/replace_reads.jsonl"]
    assert "main/reports/status.txt" not in Api.sent
    assert remote.main([]) == 2 and remote.main(["play", "smoke"]) == 2  # a smoke run needs its number of games
