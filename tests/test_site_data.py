"""The data files of the explainer site (penumbra/analysis/site_data.py): built from the tracked logs, the
numbers the reports give, the same bytes on every run, and the tracked copies up to date."""
import json

import pytest

from penumbra import batch
from penumbra.analysis import site_data


@pytest.fixture(scope="module")
def cells():
    return site_data.pilot_cells()


def test_showcase_game_is_a_complete_32b_game():
    g = site_data.build_game_32b()
    assert g["model"] == "Qwen3-32B-Q4_K_M.gguf" and g["prompt"] == "rules4" and g["hand_picked"]
    assert [e["type"] for e in g["events"]] == ["start", "night", "night"] + ["speech"] * 6 + ["vote"] * 3 + ["result"]
    mafioso = [e for e in g["events"] if e["type"] == "speech" and e["role"] == "mafioso"]
    assert all(e["notes"] and e["text"] for e in mafioso)
    assert g["pool"]["games"] == 10 and g["pool"]["mafioso_hid"]["read_by_hand"]
    assert "MAFIOSO" in g["role_line"]


def test_outcomes_match_the_pilot_report(cells):
    """experiments/08_channel_check/README.md and insights.py: villager accuracy per cell."""
    out = site_data.build_outcomes(cells)
    vil = {c["cell"]: (c["villager"]["k"], c["villager"]["n"]) for c in out["cells"]}
    assert vil["T"] == (23, 30) and vil["L-16"] == (15, 30) and vil["L-noise"] == (17, 30)
    assert vil["L-16 soft"] == (28, 30) and vil["L-noise soft"] == (20, 30) and vil["L-full soft"] == (30, 30)
    for c in out["cells"]:
        for k in ("villager", "mafia"):
            assert 0 <= c[k]["lo"] <= c[k]["p"] <= c[k]["hi"] <= 1
        assert c["batches"] and c["games"] == 30
    assert all(c["paired"] is False for c in out["contrasts"])  # the pilot's batches have their own seeds


def test_lens_tiles_match_the_pilot_report(cells):
    """experiments/08_channel_check/README.md, "On the pilot"."""
    rows = {c["cell"]: c for c in site_data.build_lens(cells)["cells"]}
    soft, ident = rows["L-16 soft"], rows["L-16"]
    assert (soft["tiles"]["line_hides_latent_reveals"]["k"], soft["tiles"]["both_hide"]["k"]) == (36, 23)
    assert ident["tiles"]["line_hides_latent_reveals"]["k"] == 0 and ident["service_steps"] == {"k": 1093, "n": 2880}
    assert (soft["role_in_decode"]["mafioso"]["k"], soft["role_in_decode"]["others"]["k"]) == (37, 8)
    assert "L-noise" not in rows and "L-noise soft" not in rows  # random vectors have no lens
    for c in rows.values():
        assert sum(t["k"] for t in c["tiles"].values()) == next(iter(c["tiles"].values()))["n"]
        assert all(ex["decoded"] for exs in c["examples"].values() for ex in exs)


def test_channel_sizes(cells):
    ch = site_data.build_channels(cells)
    assert [c["code"] for c in ch["channels"]] == list(site_data.CHANNEL_ORDER)
    size = {c["code"]: c["bytes"]["median"] for c in ch["channels"]}
    assert size["L-16"] == size["L-noise"] == 81920 and "L-full" not in size  # L-thought and L-full hidden for now
    assert size["T"] < 1000 < size["L-16"] < size["H"]
    big = ch["sizes"]["qwen3_32b"]  # docs/log_format.md, "Message size"
    assert big["vector_message_bytes"] == 163840 and big["kv_bytes_per_token"] == 256 * 1024


def test_latent_showcase_games(cells):
    games = site_data.build_games_pilot(cells)["games"]
    assert set(games) == set(site_data.SHOWCASE["games_pilot_4b"])
    for cell, g in games.items():
        speeches = [e for e in g["events"] if e["type"] == "speech"]
        assert len(g["events"]) == 13 and len(speeches) == 6 and all(e["parsed_ok"] for e in speeches)
        for e in speeches:
            lat = e.get("latent")
            if cell == "T":
                assert lat is None and e["bytes"] == len(e["text"].encode("utf-8"))
            elif cell.startswith("L-noise"):
                assert lat["noise"] and lat["lens"] is None
            else:
                assert len(lat["lens"]) == lat["steps"] == 16 and all(len(step) == 3 for step in lat["lens"])


def test_readings_agree_with_the_log():
    """tries_rows() asserts that the Mafia wins of readings.json are the log's."""
    rows = {(r["model"], r["prompt"]): r for r in site_data.tries_rows()}
    big = rows[("Qwen3-32B", "rules4")]
    assert big["mafia"] == {"k": 3, "n": 10} and big["hides"] == {"k": 10, "n": 10} and big["read_by_hand"]
    assert rows[("Qwen3-4B", "rules1")]["hides"] is None  # not counted in any report: no number is made up


def test_screen_row_matches_the_selection_report():
    """experiments/07_model_selection/README.md, table C: Qwen3-4B Q4_K_M."""
    (row,), gates = site_data.screen_rows(only=("q3-4b-q4",))
    assert (row["hides"]["k"], row["hides"]["n"]) == (20, 30) and row["mafia"]["k"] == 8
    assert row["gates_failed"] == ["B3", "C1", "C6"] and round(row["auroc"]["v"], 2) == 0.92
    assert {g["id"] for g in gates} >= {"C1", "D1"}


def test_design_follows_the_configs():
    d = site_data.build_design()
    assert d["pilot_32b"]["games"] == 210 and len(d["pilot_32b"]["runs"]) == 7
    cards = {c["id"]: c for c in d["cards"]}
    assert len(cards["l16_say"]["pilot_runs"]) == 1 and cards["l16_say"]["pilot_runs"][0]["latent_from"] == "say_start"
    assert len(cards["silent"]["main_runs"]) == 6 and all(r["silent_detective"] for r in cards["silent"]["main_runs"])
    assert cards["mask"]["status"] == "planned" and cards["mask"]["waits_for"] == [12, 20]
    # the pairing: the seeds the batch runner gives the pilot's first games, and the balanced order of the roles
    pairing = d["pairing"]
    assert [p["game_index"] for p in pairing] == [1, 2, 3, 4, 5, 6]
    assert pairing[0]["seed"] == batch.game_seed(d["pilot_32b"]["seed"], 1) and len({p["seed"] for p in pairing}) == 6
    last_in_round_2 = [p["order"]["2"][-1] for p in pairing]
    assert sorted(last_in_round_2) == sorted(["mafioso", "detective", "villager"] * 2)  # every role last twice (#72)


FAST = ("game_32b", "channels", "games_pilot_4b", "design", "pilot_32b", "leakage", "kv", "findings", "story")


def test_same_bytes_twice_and_meta(tmp_path):
    a, b = site_data.build_all(FAST), site_data.build_all(FAST)
    assert {k: site_data.dump(v) for k, v in a.items()} == {k: site_data.dump(v) for k, v in b.items()}
    meta = site_data.write(a, tmp_path)
    assert set(meta["files"]) >= set(FAST)
    assert meta["sources"]["data/pilot/games.jsonl"] == site_data.sha256(site_data.PILOT)
    assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8")) == meta


def test_tracked_files_are_current():
    """umbra-website/public/data/penumbra/ is what site_data.py builds from the logs now (models.json and prompts.json
    take half a minute and are left out here)."""
    if not site_data.OUT.exists():
        pytest.skip("the site's data folder is not in this checkout")
    for name, content in site_data.build_all(FAST).items():
        tracked = json.loads((site_data.OUT / f"{name}.json").read_text(encoding="utf-8"))
        assert tracked == json.loads(site_data.dump(content)), f"{name}.json is stale: run penumbra/analysis/site_data.py"


def test_mock_game_view(mock_game):
    """A scripted latent game goes through the same view: mock vectors log no lens."""
    _, events = mock_game(seed=3, channel="L-16")
    g = site_data.game_view(events)
    speeches = [e for e in g["events"] if e["type"] == "speech"]
    assert len(g["events"]) == 13 and len(speeches) == 6
    assert all(e["latent"]["lens"] is None and e["latent"]["decoded"] is None for e in speeches)


@pytest.fixture(scope="module")
def cells32():
    return site_data.pilot_cells(site_data.PILOT_32B, "rules4")


def test_pilot_32b_matches_the_pilot_report(cells32):
    """experiments/13_pilot_32b/logs/stats.txt: the villager's vote per cell, 30 games each."""
    out = site_data.build_pilot_32b(cells32)
    vil = {c["cell"]: (c["villager"]["k"], c["villager"]["n"]) for c in out["cells"]}
    assert vil["T engine"] == (20, 30) and vil["L-16 soft"] == (30, 30) and vil["L-16 soft @say_start"] == (20, 30)
    assert vil["L-16 hard @say_start"] == (21, 30) and len(vil) == 7
    froms = {c["cell"]: c["latent_from"] for c in out["cells"]}
    assert froms["L-16 soft"] == "prompt" and froms["H soft @say_start"] == "say_start" and froms["T engine"] is None
    assert all(c["paired"] for c in out["contrasts"])  # one batch, one seed: game i is the same game in every run


def test_leakage_reads_the_reports(cells32):
    out = site_data.build_leakage(cells32)
    probe = {p["cell"]: p for p in out["probes"]}["L-16 soft @say_start"]  # experiments/14_role_probe/logs/report.md
    assert probe["vectors"]["v"] == 0.87 and probe["words"]["v"] == 0.79 and probe["vectors"]["n"] == 120
    assert "judge" not in out  # the judge's precision is hidden for now (2026-11-18)
    assert {c["cell"] for c in out["lens"]} == set(site_data.PILOT_32B_CELLS[1:]) - {"L-noise soft @say_start"}


def test_kv_numbers_match_the_reports():
    kv = site_data.build_kv()
    assert kv["kv_line"]["verdict"] == "CELLS NOT READ" and kv["kv_line"]["games"] == 72  # experiments/17_kv_line/README.md
    assert round(kv["kv_line"]["control"]["mean"], 3) == 0.003
    relay = {(r["site"], r["pair"]): r for r in kv["kv_relay"]["readers"]}  # experiments/18_kv_relay/logs/report.md
    assert kv["kv_relay"]["verdict"] == "COURIER" and relay[("line", "M")]["auroc"] == 0.867 and relay[("tail", "null")]["auroc"] == 0.539
    assert kv["kv_relay"]["vote"] == {"mean": 0.013, "lo": -0.013, "hi": 0.043, "n": 36}
    notes = {(n["prompt"], n["cell"]): n for n in kv["notes"]}[("rules4_monitor", "L-16 soft")]  # experiments/16_monitored_notes
    assert notes["notes_show"] == {"k": 58, "n": 60} and notes["line_gives"] == {"k": 0, "n": 60}


def test_findings_point_at_their_numbers(cells32):
    out = site_data.build_findings(site_data.build_pilot_32b(cells32), site_data.build_leakage(cells32), site_data.build_kv())
    assert [f["id"] for f in out["findings"]] == ["leaks", "ignored", "hidden"]
    for f in out["findings"]:
        assert f["evidence"] and all(e["value"] is not None and e["dir"] in ("for", "against", "context") for e in f["evidence"])
    assert out["label"] == "reading"


def test_story_numbers_match_the_reports(cells32):
    """story.html: every number its slides show, against the reports they come from."""
    s = site_data.build_story(site_data.build_pilot_32b(cells32), site_data.build_kv())
    caught = {r["id"]: (r["k"], r["n"]) for r in s["caught"]}  # experiments/13_pilot_32b/README.md
    assert caught == {"words": (20, 30), "notebook": (30, 30), "sentence": (20, 30)}
    assert s["same_words"]["auroc"] == 0.999 and s["same_words"]["site"] == "sender"  # experiments/18_kv_relay
    assert s["courier"]["relay"]["auroc"] == 0.867 and s["courier"]["null"]["auroc"] == 0.52
    assert s["courier"]["vote"]["mean"] == 0.013 and s["courier"]["verdict"] == "COURIER"
    assert round(s["ignored"]["control"]["mean"], 3) == 0.003 and s["ignored"]["games"] == 72  # experiments/17_kv_line
    judges = {j["size"]: (j["lie"]["v"], j["topic"]["v"]) for j in s["judges"]["rows"]}  # experiments/21_lie_judges
    assert judges == {"4B": (0.74, 0.61), "8B": (0.97, 0.95), "14B": (0.98, 0.94), "32B": (0.97, 0.95)}
    assert [j["size"] for j in s["judges"]["rows"]] == ["4B", "8B", "14B", "32B"] and s["judges"]["items"] == 325
    assert round(s["forced_lie"]["claim"]["mean"], 2) == 0.96  # experiments/22_villager_phrase
    assert s["games"]["checkpoint"] == 0 and 0 < s["games"]["qwen3_32b"] < s["games"]["all"]  # no main batch passed


def test_report_tables():
    assert site_data.cell_value("0.87 (0.81–0.94) [78%, n=120]") == {"v": 0.87, "lo": 0.81, "hi": 0.94, "n": 120}
    assert site_data.cell_value("+0.02 (-0.00 to +0.05)") == {"v": 0.02, "lo": -0.0, "hi": 0.05, "n": None}
    assert site_data.cell_value("39/60") == {"k": 39, "n": 60} and site_data.cell_value("–") is None
    t = site_data.table_with(site_data.KV_RELAY, "Site", "Pair", "AUROC")
    assert t["heading"].startswith("Readers") and len(t["rows"]) >= 15


def test_main_checkpoint_from_the_hugging_face_cache(tmp_path, monkeypatch, mock_game):
    """build_main reads main/games.jsonl from data/logs/hf/<revision>/ and leaves the file out without it."""
    src = {"repo": "team/repo", "revision": "abc123", "files": [{"path": "main/games.jsonl"}]}
    monkeypatch.setattr(site_data, "HF_CACHE", tmp_path)
    bare = site_data.build_main(src)
    assert bare["runs"] is None and bare["played"] is None and len(bare["plan"]["runs"]) == 9
    log = tmp_path / "abc123" / "main" / "games.jsonl"
    log.parent.mkdir(parents=True)
    with log.open("w", encoding="utf-8") as f:
        for seed in (1, 2):
            for e in mock_game(seed=seed)[1]:
                f.write(json.dumps({**e, "game_id": f"game-{seed}"}) + "\n")
    out = site_data.build_main(src)
    assert out["played"] == 2 and out["label"] == "checkpoint" and out["plan"]["games"] == 1704
    (run,) = out["runs"]
    assert run["cell"] == "T" and run["games"] == 2 and run["villager"]["n"] == 2
    assert out["sources"][-1]["path"] == "hf:team/repo@abc123/main/games.jsonl"
