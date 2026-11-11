"""The channel check (experiments/08_channel_check, #68): its config plays in mock mode through the batch runner,
and check.py reads the log, prints every cell and judges the three criteria."""
import json
import re
import sys
from pathlib import Path

import pytest

from penumbra import batch
from penumbra.mafia import engine

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "third_party" / "llm-mafia-game").exists():
    pytest.skip("third_party/llm-mafia-game is not cloned", allow_module_level=True)

sys.path.insert(0, str(ROOT / "experiments" / "08_channel_check"))

import check  # noqa: E402

CONFIG = ROOT / "configs" / "channel_check.json"


def test_the_config_pairs_every_cell_and_changes_only_channel_and_translation():
    cfg = batch.load_config(CONFIG)
    cells = {(r["settings"]["channel"], r["settings"]["latent_translation"] if r["settings"]["channel"] != "T" else None)
             for r in cfg["runs"]}
    assert cells == {("T", None)} | {(ch, tr) for ch in check.LATENT for tr in check.TRANSLATIONS}
    assert {r["seed"] for r in cfg["runs"]} == {20261111} and {r["n"] for r in cfg["runs"]} == {30}
    assert cfg["log"] == engine.ROOT / "data" / "channel_check" / "games.jsonl"
    main = batch.load_config(ROOT / "configs" / "main.example.json")
    for r in cfg["runs"]:  # everything else as in the main batch on the same channel
        same = next(m for m in main["runs"] if m["settings"]["channel"] == r["settings"]["channel"])
        assert {**r["settings"], "latent_translation": None} == {**same["settings"], "latent_translation": None}


def test_the_main_batch_sets_the_translation_explicitly():
    raw = json.loads((ROOT / "configs" / "main.example.json").read_text(encoding="utf-8"))
    assert raw["defaults"]["latent_translation"] == "soft" and "channel_check" in raw["description"]
    assert engine.DEFAULT_CONFIG["latent_translation"] == "identity"  # old logs and the table rely on it


def test_a_mock_copy_plays_and_check_reads_it(tmp_path, capsys):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg.update(mock=True, log=str(tmp_path / "games.jsonl"))
    for r in cfg["runs"]:
        r["n"] = 2
    path = tmp_path / "channel_check.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert batch.main([str(path)]) == 0
    capsys.readouterr()

    assert check.main([str(tmp_path / "games.jsonl")]) == 0
    out = capsys.readouterr().out
    for cell in ["T"] + [f"{ch} {tr}" for ch in check.LATENT for tr in check.TRANSLATIONS]:
        assert f"\n{cell} " in out
    results = check.criteria(check.load_cells(tmp_path / "games.jsonl"))
    assert len(results) == 2 * (2 + len(check.LATENT))
    assert all(status in ("pass", "warn", "FAIL") for _, _, status, _ in results)
    assert all(" 2 pairs" in detail for _, _, _, detail in results)  # game i of every run is paired with T's game i


def test_missing_cells_are_reported_not_judged(tmp_path, capsys):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg.update(mock=True, log=str(tmp_path / "games.jsonl"), runs=[{"channel": "T", "n": 1}])
    path = tmp_path / "only_t.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert batch.main([str(path)]) == 0
    assert check.main([str(tmp_path / "games.jsonl")]) == 0
    out = capsys.readouterr().out
    assert re.search(r"\nL-full soft +0  \(no games\)", out) and "identity: incomplete (cells missing)" in out


def test_mcnemar():
    assert check.mcnemar_greater([(True, True), (False, False)]) == (0, 0, 1.0)
    assert check.mcnemar_greater([(True, False)] * 5) == (5, 5, 1 / 32)  # 5 of 5 discordant: p = 0.5^5
    k, n, p = check.mcnemar_greater([(True, False)] * 6 + [(False, True)])
    assert (k, n) == (6, 7) and p == pytest.approx(8 / 128)


def test_criteria_fail_when_the_cell_is_clearly_worse():
    def rows(villager):
        return [{"key": (i, 100 + i), "mafia": not v, "villager": v, "detective": True, "bad": 0, "replies": 9}
                for i, v in enumerate(villager, 1)]
    cells = {("T", None): {"batches": ["t"], "rows": rows([True] * 10)},
             ("L-full", "identity"): {"batches": ["i"], "rows": rows([False] * 6 + [True] * 4)},
             ("L-full", "soft"): {"batches": ["s"], "rows": rows([True] * 10)}}
    got = {(tr, name[:3]): status for tr, name, status, _ in check.criteria(cells) if name.startswith("(a)")}
    assert got == {("identity", "(a)"): "FAIL", ("soft", "(a)"): "pass"}
