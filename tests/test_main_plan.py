"""The plan of the main batch (#17 phase one, #5; experiments/15_main_plan): configs/main.json plays the pilot's
settings in nine paired runs, and power.py's numbers (exact McNemar power, the probe's interval, the cost)."""
import json
import sys
from pathlib import Path

import pytest

from penumbra import batch
from penumbra.channels.latent import latent_from
from penumbra.mafia import engine

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "third_party" / "llm-mafia-game").exists():
    pytest.skip("third_party/llm-mafia-game is not cloned", allow_module_level=True)

sys.path.insert(0, str(ROOT / "experiments" / "15_main_plan"))

import power  # noqa: E402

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
    assert [(cell_of(r), r["n"]) for r in silent] == [(T, 240), (main, 240), (h, 240), (noise, 240)]
    assert sum(r["n"] for r in cfg["runs"]) == 1920 and len({r["batch_id"] for r in cfg["runs"]}) == 9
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
    assert all(r["settings"]["latent_roles"] == list(engine.ROLES) for r in cfg["runs"] if cell_of(r) != T)


def test_only_n_and_the_seed_differ_from_the_pilot():
    cfg = batch.load_config(CONFIG)
    pilot_cfg = batch.load_config(ROOT / "configs" / "pilot_32b.json")
    pilot = {cell_of(r): r for r in pilot_cfg["runs"]}

    def logged(run, config):  # what the start event records, without the silence
        return {k: v for k, v in batch.logged_settings(run["settings"], config).items() if k != "silent_detective"}

    for r in cfg["runs"]:
        same = pilot[cell_of(r)]
        assert {**r["settings"], "silent_detective": False} == same["settings"]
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
    assert "| **All runs** | **1920** | | **16.8** | **210** |" in out
    assert out == (ROOT / "experiments" / "15_main_plan" / "logs" / "power.txt").read_text(encoding="utf-8")
    probes = power.probe_intervals()
    assert probes["L-16 soft @say_start"] == (0.09, 0.0, 0.17) and probes["L-noise soft @say_start"][0] == -0.42
    assert power.main(["--units-per-hour", "6"]) == 0
    assert "| **All runs** | **1920** | | **16.8** | **101** |" in capsys.readouterr().out
