"""experiments/13_pilot_32b/cloud_run.py without a GPU or the network: what a config needs, the time limit, the pushes
that send only what changed, and a whole session on a mock config with the machine's steps replaced."""
import json
import sys
import threading
import types

import pytest

from penumbra import batch
from penumbra.channels import names, replace
from penumbra.mafia import engine

sys.path.insert(0, str(engine.ROOT / "experiments" / "13_pilot_32b"))
import cloud  # noqa: E402
import cloud_run  # noqa: E402
import hf_run  # noqa: E402

CONFIGS = engine.ROOT / "configs"


def test_what_each_config_needs():
    named, chain, old = (batch.load_config(CONFIGS / f"{n}.json") for n in ("named_player", "third_agent", "replace_reads"))
    assert [cloud_run.gpu_test_names(c["runs"][0]["settings"]) for c in (named, chain, old)] == [
        ["named_player"], ["third_agent"], ["replacement"]]
    assert cloud_run.donor_files([named]) == [names.DONORS.relative_to(engine.ROOT).as_posix()]
    assert cloud_run.donor_files([old]) == [replace.DONORS.relative_to(engine.ROOT).as_posix()]
    assert cloud_run.donor_files([chain]) == []
    tests = (engine.ROOT / "tests" / "test_latent_engine_gpu.py").read_text(encoding="utf-8")
    for name in ("named_player", "third_agent", "replacement", "phrase"):
        assert any(line.startswith("def test_") and name in line for line in tests.splitlines())
    for name, (script, *_) in cloud_run.ANALYSES.items():
        assert (engine.ROOT / script).exists(), name


def test_the_time_limit_interrupts_once():
    lines, now = [], [0.0]
    out = cloud_run.within(10, lines.append, clock=lambda: now[0])
    out("game 1")
    now[0] = 11.0
    with pytest.raises(KeyboardInterrupt):
        out("game 2")
    out("exit 130")
    assert lines[0] == "game 1" and lines[-1] == "exit 130"


class Hub:
    def __init__(self, fail=0):
        self.paths, self.fail = [], fail

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        if self.fail:
            self.fail -= 1
            raise OSError("network")
        self.paths += [op.path_in_repo for op in operations]


def mock_config(tmp_path):
    path = tmp_path / "third_agent.json"
    raw = json.loads((CONFIGS / "third_agent.json").read_text(encoding="utf-8"))
    raw["runs"][0]["n"] = 3
    raw.update(mock=True, log=str(tmp_path / "out" / "games.jsonl"))
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_the_sender_sends_only_what_changed_and_survives_a_failure(tmp_path):
    pytest.importorskip("huggingface_hub")
    path = mock_config(tmp_path)
    cfg = batch.load_config(path)
    assert batch.main([str(path)]) == 0
    hub, said = Hub(fail=1), []
    sender = cloud_run.Sender(hf_run, hub, every=0.01, out=said.append)
    sender.send(cfg, "one")
    assert not hub.paths and "not sent" in said[-1]
    pushed = threading.Event()
    real = sender.send
    sender.send = lambda *a, **k: (real(*a, **k), pushed.set())
    sender.during(cfg, lambda: pushed.wait(20))
    first = list(hub.paths)
    assert "third_agent/games.jsonl" in first and "third_agent/kv_reads.jsonl" in first and len(first) == len(set(first))
    with open(cfg["log"], "a", encoding="utf-8") as f:
        f.write("\n")
    real(cfg, "two")
    assert hub.paths[len(first):] == ["third_agent/games.jsonl"]
    with pytest.raises(cloud_run.Stop):
        cloud_run.Sender(hf_run, Hub(fail=1), out=said.append).send(cfg, "start", must=True)


def test_a_session_on_a_mock_config(tmp_path, monkeypatch, capsys):
    """setup, the model and its check are replaced; the smoke run, the games and the analysis are real (mock players)."""
    path = mock_config(tmp_path)
    monkeypatch.setattr(cloud_run, "setup", lambda wheels: {"gpu": "none", "vram_gib": 40.0, "ram_gib": 80.0, "arch": "80"})
    monkeypatch.setattr(cloud, "fetch_model", lambda model, folder, out: tmp_path / model)
    monkeypatch.setattr(hf_run, "LOGS", tmp_path / "logs")
    real, steps = hf_run.run_report, []

    def report(cfgs, name, cmd, **kw):
        steps.append(name)
        return 0 if name in ("model", "gpu_tests") else real(cfgs, name, cmd, **kw)
    monkeypatch.setattr(hf_run, "run_report", report)
    assert cloud_run.main([str(path), "--no-push", "--smoke", "1"]) == 0
    assert steps == ["plan", "model", "gpu_tests", "smoke_verdict", "verdict"]
    text = capsys.readouterr().out
    assert "RUN_EXIT 0" in text and "a game, so about" in text and "NOT READABLE" in text
    assert cloud_run.main([str(path), "--no-push", "--smoke", "0", "--hours", "0"]) == cloud_run.TIMED_OUT


def test_no_token_and_a_read_token_stop(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hf_run, "token", lambda: None)
    with pytest.raises(cloud_run.Stop, match="no HF_TOKEN"):
        cloud_run.hub(hf_run)
    monkeypatch.setattr(hf_run, "token", lambda: "x")
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setattr(hub, "HfApi", lambda token: types.SimpleNamespace(
        whoami=lambda: {"auth": {"accessToken": {"role": "read"}}}))
    with pytest.raises(cloud_run.Stop, match="only read"):
        cloud_run.hub(hf_run)
