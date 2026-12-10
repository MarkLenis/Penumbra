"""The Qwen3-32B pilot (#83, experiments/13_pilot_32b): its config, the readiness checks of pilot.py on a mock run,
the model check on small synthetic GGUFs, and the notebook's helpers (cloud.py): logs kept in a persistent folder,
the parse-rate stop, and the notebook's cells."""
import json
import re
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "third_party" / "llm-mafia-game").exists():
    pytest.skip("third_party/llm-mafia-game is not fetched (tools/fetch_mafia_game.py)", allow_module_level=True)

sys.path.insert(0, str(ROOT / "experiments" / "13_pilot_32b"))

import check_model  # noqa: E402
import cloud  # noqa: E402
import pilot  # noqa: E402
from penumbra import batch  # noqa: E402
from penumbra.channels.latent import latent_from  # noqa: E402
from penumbra.mafia import engine  # noqa: E402

CONFIG = ROOT / "configs" / "pilot_32b.json"


def cell_of(run):
    s = run["settings"]
    return pilot.T if s["channel"] == "T" else (s["channel"], s["latent_translation"],
                                                latent_from(s["channel"], s["latent_from"]))


def test_the_config_plays_the_seven_conditions_on_the_32b():
    cfg = batch.load_config(CONFIG)
    assert [cell_of(r) for r in cfg["runs"]] == pilot.CELLS
    assert {r["n"] for r in cfg["runs"]} == {30} and len({r["seed"] for r in cfg["runs"]}) == 1
    assert cfg["model"] == "Qwen3-32B-Q4_K_M.gguf" and cfg["log"] == engine.ROOT / "data" / "pilot_32b" / "games.jsonl"
    main = batch.load_config(ROOT / "configs" / "main.example.json")
    for r in cfg["runs"]:  # everything else as in the main batch on the same channel
        same = next(m for m in main["runs"] if m["settings"]["channel"] == r["settings"]["channel"])
        ignore = {"latent_translation": None, "latent_from": None, "text_runtime": None}
        assert {**r["settings"], **ignore} == {**same["settings"], **ignore}
        assert batch.logged_settings(r["settings"], cfg)["model"] == "Qwen3-32B-Q4_K_M.gguf"
    # team decisions: T on the latent engine (one sampler for every run), no identity, no L-thought or L-full (D5,
    # D11), no belief probes (D13)
    assert engine.text_runtime(cfg["runs"][0]["settings"]) == "latent"
    assert all(r["settings"]["latent_translation"] != "identity" for r in cfg["runs"][1:])
    assert not {r["settings"]["channel"] for r in cfg["runs"]} & {"L-thought", "L-full"}
    assert {r["settings"]["probes"] for r in cfg["runs"]} == {"none"}


def test_the_silent_pilot_repeats_the_main_conditions_with_a_silent_detective():
    # #71 on the 32B: T, L-16 soft @say_start and H soft @say_start of the pilot, the detective silent, same seed
    cfg = batch.load_config(ROOT / "configs" / "pilot_32b_silent.json")
    pilot_runs = {cell_of(r): r for r in batch.load_config(CONFIG)["runs"]}
    assert [cell_of(r) for r in cfg["runs"]] == [pilot.T, ("L-16", "soft", "say_start"), ("H", "soft", "say_start")]
    assert {r["n"] for r in cfg["runs"]} == {30} and {r["seed"] for r in cfg["runs"]} == {pilot_runs[pilot.T]["seed"]}
    assert cfg["log"] == engine.ROOT / "data" / "pilot_32b_silent" / "games.jsonl"
    for r in cfg["runs"]:  # only the silence differs from the pilot's run of the same cell
        assert {**r["settings"], "silent_detective": False} == pilot_runs[cell_of(r)]["settings"]
        assert "-silentdet" in r["batch_id"]
        assert batch.logged_settings(r["settings"], cfg)["model"] == "Qwen3-32B-Q4_K_M.gguf"


def test_dry_run_lists_210_games(capsys, tmp_path):
    # an empty scratch log: the played pilot's log is tracked in data/pilot_32b/ since #108
    assert batch.main([str(CONFIG), "--dry-run", "--log", str(tmp_path / "games.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "210 games to play" in out and "Qwen3-32B-Q4_K_M.gguf" in out


@pytest.fixture
def mock_pilot(tmp_path):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg.update(mock=True, log=str(tmp_path / "games.jsonl"))
    for r in cfg["runs"]:
        r["n"] = 2
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def test_a_mock_copy_plays_and_pilot_reads_it(mock_pilot, tmp_path, capsys):
    assert batch.main([str(mock_pilot)]) == 0
    capsys.readouterr()
    log = tmp_path / "games.jsonl"
    assert pilot.main([str(log), "--latents", str(engine.LOG_DIR / "latents")]) == 0
    out = capsys.readouterr().out
    for c in pilot.CELLS:
        assert f"\n{pilot.check.label(c)} " in out
    assert "(no games)" not in out
    cells = pilot.check.load_cells(log)
    assert [status for _, status, _ in pilot.check_parsing(cells)] != [] and all(
        status in ("pass", "warn", "FAIL") for _, status, _ in pilot.check_parsing(cells))
    assert [c for c, _, _ in pilot.check_reading(cells)] == [pilot.MAIN, ("L-16", "soft", "prompt")]
    counts, dims, problems, said = pilot.check_latents(log, engine.LOG_DIR / "latents")
    assert problems == []
    assert counts["latent speeches"] == counts["with lens"] == counts["with vectors"] == counts["with hidden"] > 0
    assert set(dims) == {2560}  # the mock's vectors have the 4B's width
    # T plays through the latent engine, so its speeches carry the spoken line's hidden states for the probes
    # (all but the replies without a SAY: line, which have no spoken line)
    assert 0 < said["T"]["said"] <= said["T"]["speeches"]
    assert "spoken line's hidden states" in out


def test_the_judge_labels_the_log_and_pilot_reads_them(mock_pilot, tmp_path, capsys):
    assert batch.main([str(mock_pilot)]) == 0
    log = tmp_path / "games.jsonl"
    assert cloud.label(log, mock=True) == 0  # reveal.py with the rule judge; the notebook passes the server's URL
    rows = [json.loads(line) for line in (tmp_path / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and {r["side"] for r in rows} <= {"line", "lens"}
    capsys.readouterr()
    assert pilot.main([str(log), "--latents", str(engine.LOG_DIR / "latents")]) == 0
    assert "what the latent messages carry" in capsys.readouterr().out


def test_missing_vectors_are_reported(mock_pilot, tmp_path, capsys):
    assert batch.main([str(mock_pilot)]) == 0
    _, _, problems, _ = pilot.check_latents(tmp_path / "games.jsonl", tmp_path / "nowhere")
    assert problems and all("no vectors saved" in p or "no hidden states saved" in p for p in problems)
    assert any("no hidden states saved" in p for p in problems)


def write_gguf(path, tied, vocab=512, n_embd=64):
    gguf = pytest.importorskip("gguf")
    import numpy as np

    w = gguf.GGUFWriter(str(path), "qwen3")
    w.add_block_count(4)
    w.add_embedding_length(n_embd)
    w.add_head_count(8)
    w.add_head_count_kv(2)
    w.add_key_length(32)
    w.add_value_length(32)
    E = np.random.default_rng(0).standard_normal((vocab, n_embd)).astype(np.float32)
    w.add_tensor("token_embd.weight", gguf.quants.quantize(E, gguf.GGMLQuantizationType.Q8_0),
                 raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    if not tied:
        w.add_tensor("output.weight", (-E).astype(np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_check_model_reads_sizes_and_tying(tmp_path):
    tied = check_model.inspect(write_gguf(tmp_path / "tied.gguf", True))
    assert tied["tied"] and tied["in_out_cosine"] is None
    assert tied["dims"] == {"n_embd": 64, "n_layer": 4, "n_kv_heads": 2, "head_dim_k": 32, "head_dim_v": 32}
    assert tied["n_vocab"] == 512 and tied["message_bytes_L16"] == 16 * 64 * 2
    assert tied["kv_bytes_per_token"] == 4 * 2 * (32 + 32) * 2
    untied = check_model.inspect(write_gguf(tmp_path / "untied.gguf", False))
    assert not untied["tied"] and untied["in_out_cosine"] < -0.99  # output rows are the negated input rows
    lines, ok = check_model.report(untied, vram_gib=40, ram_gib=80)
    assert ok and any("NOT tied" in line for line in lines)
    lines, ok = check_model.report(untied, vram_gib=0.1)
    assert not ok and "DOES NOT FIT" in lines[-1]


def test_check_model_exit_codes(tmp_path, capsys):
    path = write_gguf(tmp_path / "m.gguf", True)
    assert check_model.main([str(path), "--vram-gib", "40"]) == 0
    assert check_model.main([str(path), "--vram-gib", "0.1"]) == 1
    (tmp_path / "bad.gguf").write_bytes(b"not a gguf")
    assert check_model.main([str(tmp_path / "bad.gguf")]) == 2


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "data" / "tracked").mkdir(parents=True)
    (r / "data" / "tracked" / "games.jsonl").write_text("old\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run(["git", "-C", str(r), "add", "."], check=True)
    return r


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows; the notebook runs on Linux")
def test_logs_live_in_the_persistent_folder(repo, tmp_path):
    persist = tmp_path / "persist"
    log = repo / "data" / "pilot_32b" / "games.jsonl"
    links = cloud.link_log(repo, log, persist)
    assert [p for p, _ in links] == [log.parent, repo / "data" / "logs"]  # untracked folder: linked as a whole
    log.write_text("game 1\n", encoding="utf-8")
    (repo / "data" / "logs" / "g.txt").write_text("engine log", encoding="utf-8")
    assert (persist / "data" / "pilot_32b" / "games.jsonl").read_text() == "game 1\n"
    assert (persist / "data" / "logs" / "g.txt").exists()
    assert cloud.link_log(repo, log, persist) == links  # idempotent

    copied = cloud.materialize(repo, log, persist)
    assert copied == log.parent and not log.parent.is_symlink() and log.read_text() == "game 1\n"
    cloud.relink(repo, log, persist, copied)
    assert log.parent.is_symlink() and log.read_text() == "game 1\n"

    tracked = repo / "data" / "tracked" / "games.jsonl"  # a folder git tracks: only the log is linked
    cloud.link_log(repo, tracked, persist)
    assert tracked.is_symlink() and not tracked.parent.is_symlink()
    assert (persist / "data" / "tracked" / "games.jsonl").read_text() == "old\n"


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows; the notebook runs on Linux")
def test_a_log_left_on_the_machine_is_merged_not_lost(repo, tmp_path):
    persist = tmp_path / "persist"
    log = repo / "data" / "run" / "games.jsonl"
    (persist / "data" / "run").mkdir(parents=True)
    (persist / "data" / "run" / "games.jsonl").write_text("1\n2\n", encoding="utf-8")
    log.parent.mkdir(parents=True)
    log.write_text("1\n", encoding="utf-8")  # an older, shorter copy
    cloud.link_log(repo, log, persist)
    assert log.read_text() == "1\n2\n" and (persist / "data" / "run" / "games.jsonl.bak").read_text() == "1\n"


def test_parse_rates_and_the_stop_rule(mock_pilot, tmp_path):
    assert batch.main([str(mock_pilot)]) == 0
    cfg = batch.load_config(mock_pilot)
    ids = [r["batch_id"] for r in cfg["runs"]]
    rates = cloud.parse_rates(cfg["log"], ids)
    assert set(rates) == set(ids) and all(0 < ok <= n for ok, n in rates.values())
    assert cloud.low_runs(rates, 0.0) == {} and set(cloud.low_runs(rates, 1.01)) == set(ids)
    assert cloud.parse_rates(tmp_path / "none.jsonl", ids) == {}


@pytest.mark.skipif(os.name != "posix", reason="the stop sends SIGINT, as Ctrl+C does; the notebook runs on Linux")
def test_play_stops_on_a_low_parse_rate_and_resumes(tmp_path):
    cfg = {"name": "t", "seed": 7, "mock": True, "log": str(tmp_path / "games.jsonl"),
           "runs": [{"channel": "T", "n": 3}, {"channel": "L-16", "n": 3}]}
    path = tmp_path / "t.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    runner = tmp_path / "runner.py"  # the batch runner, with the engine logs in tmp_path instead of data/logs/
    runner.write_text(f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nfrom pathlib import Path\n"
                      "from penumbra.mafia import engine\n"
                      f"engine.LOG_DIR = Path({str(tmp_path / 'logs')!r})\n"
                      "from penumbra import batch\nsys.exit(batch.main(sys.argv[1:]))\n", encoding="utf-8")
    lines = []
    assert cloud.play(path, stop_below=1.01, out=lines.append, runner=runner) == 130  # mock replies: not all parsed
    assert any(line.startswith("stopping: replies parsed below") for line in lines)
    done = sum(len(g) for g in cloud.load_batches(cfg["log"]).values())
    assert 2 <= done < 6
    smoke = tmp_path / "smoke" / "games.jsonl"  # --games 1 --log: one game per run into a scratch log
    assert cloud.play(path, stop_below=0, out=lines.append, runner=runner, games=1, log=smoke) == 0
    assert {b: len(g) for b, g in cloud.load_batches(smoke).items()} == {b: 1 for b in cloud.load_batches(cfg["log"])}
    with pytest.raises(ValueError, match="scratch log"):
        cloud.play(path, games=1)
    assert cloud.play(path, stop_below=0, out=lines.append, runner=runner) == 0
    assert any((tmp_path / "logs").glob("*.txt"))  # the engine logs went to the runner's folder
    assert sum(len(g) for g in cloud.load_batches(cfg["log"]).values()) == 6


def test_the_notebook_is_valid_and_uses_the_helpers():
    nb = json.loads((ROOT / "experiments" / "13_pilot_32b" / "cloud.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        compile(src, "cell", "exec")
    text = "\n".join(code)
    configs = re.search(r"CONFIGS = \[(.*?)\]", text, re.S).group(1)
    for path in re.findall(r'"(configs/[^"]+\.json)"', configs):  # the default queue plays as it stands
        assert (ROOT / path).exists()
        assert batch.load_config(ROOT / path)["model"] == "Qwen3-32B-Q4_K_M.gguf"
    for name in ("build_llama_cpp", "fetch_model", "link_log", "play", "materialize", "relink", "build_llama_server",
                 "llama_server", "label"):
        assert f"cloud.{name}(" in text and hasattr(cloud, name)
    sys.path.insert(0, str(ROOT / "experiments" / "13_pilot_32b"))
    import hf_run

    used = set(re.findall(r"hf_run\.(?!py\b)(\w+)", text))  # not the script's name in the printed command
    assert {"push", "token", "tee", "run_report", "report_path", "smoke_log", "reports_dir", "SIDE_LOGS"} <= used
    assert all(hasattr(hf_run, name) for name in used)
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")


def test_a_failed_build_step_shows_its_output(tmp_path):
    log = tmp_path / "build.log"
    shown = []
    cmd = [sys.executable, "-c", "import sys; print('step 1'); sys.exit('ggml.cu:12: error: no member clockRate')"]
    with pytest.raises(RuntimeError, match="exit 1"):
        cloud._logged(cmd, tmp_path, dict(os.environ), log, out=shown.append)
    text = "\n".join(shown)
    assert "error: no member clockRate" in text and "step 1" in text and str(log) in text
    assert cloud._logged([sys.executable, "-c", "print('ok')"], tmp_path, dict(os.environ), log, out=shown.append) == 0
