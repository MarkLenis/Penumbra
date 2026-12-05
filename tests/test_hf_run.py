"""experiments/13_pilot_32b/hf_run.py without the network: which files of a run go to Hugging Face and where, the
commits push makes (a stand-in API), and pull's placing of a downloaded run folder back into the checkout."""
import json
import shutil
import sys

import pytest

from penumbra import batch
from penumbra.mafia import engine

sys.path.insert(0, str(engine.ROOT / "experiments" / "13_pilot_32b"))
import hf_run  # noqa: E402

RR = {"prompt": "rules4", "latent_translation": "soft", "latent_from": "say_start", "speaking_order": "balanced",
      "silent_detective": True}


def config(tmp_path, name, n=3, **run):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"name": name, "seed": 5, "mock": True, "log": f"data/{name}/games.jsonl",
                                "defaults": RR, "runs": [{"channel": "L-16", "n": n, **run}]}), encoding="utf-8")
    return path


@pytest.fixture
def played(tmp_path):
    """Two configs played (mock) into one log, the first with a smoke run and a report; returns (cfg, other, logs)."""
    logs = engine.LOG_DIR
    log = tmp_path / "out" / "games.jsonl"
    mine, other = config(tmp_path, "mine", replace_reads=True), config(tmp_path, "other", n=2)
    cfg = batch.load_config(mine)
    cfg["log"] = log
    assert batch.main([str(mine), "--log", str(log)]) == 0
    assert batch.main([str(other), "--log", str(log)]) == 0
    assert batch.main([str(mine), "--log", str(hf_run.smoke_log(cfg, logs)), "--games", "1"]) == 0
    hf_run.tee(cfg, "play", logs, show=lambda line: None)("a line")
    other_cfg = batch.load_config(other)
    other_cfg["log"] = log
    return cfg, other_cfg, logs


def test_run_files_are_the_runs_own(played):
    cfg, other, logs = played
    files = dict((dst, src) for src, dst in hf_run.run_files(cfg, logs))
    mine = hf_run.game_ids(cfg["log"], {r["batch_id"] for r in cfg["runs"]})
    smoke = hf_run.game_ids(hf_run.smoke_log(cfg, logs), {r["batch_id"] for r in cfg["runs"]})
    theirs = hf_run.game_ids(cfg["log"], {r["batch_id"] for r in other["runs"]})
    assert len(mine) == 3 and len(smoke) == 1 and len(theirs) == 2
    assert {"mine/games.jsonl", "mine/replace_reads.jsonl", "mine/smoke/games.jsonl", "mine/smoke/replace_reads.jsonl",
            "mine/reports/play.txt"} <= set(files)
    for gid in mine + smoke:
        assert f"mine/data/logs/latents/{gid}.npz" in files and f"mine/data/logs/{gid}.txt" in files
    assert not any(gid in dst for gid in theirs for dst in files)
    assert all(dst.startswith("mine/") for dst in files)
    assert files["mine/data/logs/latents/" + mine[0] + ".npz"] == logs / "latents" / f"{mine[0]}.npz"


def test_push_sends_them_in_chunks(played, monkeypatch):
    pytest.importorskip("huggingface_hub")
    cfg, _, logs = played

    class Api:
        commits = []

        def create_commit(self, repo_id, repo_type, operations, commit_message):
            self.commits.append((repo_id, repo_type, [op.path_in_repo for op in operations], commit_message))

    monkeypatch.setattr(hf_run, "CHUNK", 5)
    n = hf_run.push(cfg, api=Api(), logs=logs, out=lambda line: None)
    sent = [p for c in Api.commits for p in c[2]]
    assert n == len(sent) == len(hf_run.run_files(cfg, logs)) and len(Api.commits) == -(-n // 5)
    assert {c[0] for c in Api.commits} == {hf_run.HF_REPO} and {c[1] for c in Api.commits} == {"model"}


def test_pull_places_every_file_back(played, tmp_path):
    cfg, _, logs = played
    hub = tmp_path / "hub"
    for src, dst in hf_run.run_files(cfg, logs):
        (hub / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, hub / dst)
    (hub / "mine" / "notes.md").write_text("?", encoding="utf-8")
    laptop = tmp_path / "laptop" / "logs"
    fresh = {**cfg, "log": tmp_path / "laptop" / "data" / "mine" / "games.jsonl"}
    quiet = {"out": lambda line: None}
    res = hf_run.place(fresh, hub / "mine", laptop, **quiet)
    assert res["unknown"] == ["notes.md"] and not res["kept"] and not res["same"]
    for src, dst in hf_run.run_files(cfg, logs):
        back = hf_run.destination(fresh, dst.split("/", 1)[1], laptop)
        assert back.read_bytes() == src.read_bytes()
    assert fresh["log"].exists() and fresh["log"].with_name("replace_reads.jsonl").exists()
    assert hf_run.smoke_log(fresh, laptop).exists() and (hf_run.reports_dir(fresh, laptop) / "play.txt").exists()
    again = hf_run.place(fresh, hub / "mine", laptop, **quiet)
    assert not again["placed"] and len(again["same"]) == len(res["placed"])
    fresh["log"].write_text("changed\n", encoding="utf-8")
    kept = hf_run.place(fresh, hub / "mine", laptop, **quiet)
    assert kept["kept"] == ["games.jsonl"] and fresh["log"].read_text(encoding="utf-8") == "changed\n"
    forced = hf_run.place(fresh, hub / "mine", laptop, force=True, **quiet)
    assert forced["placed"] == ["games.jsonl"] and fresh["log"].read_bytes() == cfg["log"].read_bytes()


def test_destinations():
    cfg = {"name": "x", "log": engine.ROOT / "data" / "x" / "games.jsonl"}
    d = lambda rel: hf_run.destination(cfg, rel, engine.ROOT / "L")  # noqa: E731
    assert d("games.jsonl") == cfg["log"] and d("replace_reads.jsonl") == cfg["log"].with_name("replace_reads.jsonl")
    assert d("smoke/phrase_reads.jsonl") == engine.ROOT / "L" / "smoke" / "x" / "phrase_reads.jsonl"
    assert d("data/logs/latents/g.npz") == engine.ROOT / "L" / "latents" / "g.npz"
    assert d("reports/play.txt") == engine.ROOT / "L" / "reports" / "x" / "play.txt"
    assert d("other.txt") is None and d("smoke/x/y.npz") is None


def test_run_report_writes_what_it_prints(tmp_path):
    shown = []
    cmd = [sys.executable, "-c", "print('hi'); import sys; sys.exit(3)"]
    code = hf_run.run_report([{"name": "x"}, {"name": "y"}], "hello", cmd, tmp_path, show=shown.append)
    assert code == 3 and shown == ["hi"]
    for name in ("x", "y"):
        assert (tmp_path / "reports" / name / "hello.txt").read_text(encoding="utf-8").endswith("hi\n")
