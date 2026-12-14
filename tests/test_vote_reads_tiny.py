"""The vote reads (channels/votes.py, experiment 25) on a real LatentEngine: a tiny random-weights Qwen3-like GGUF on
CPU (experiments/17_kv_line/make_tiny_gguf.py). Marked tiny and deselected by default; run with python -m pytest -m tiny.
The weights are random, so the numbers mean nothing; the tests check that whole games run with the reads, that the
game's events are the same with and without them, and that the rows are well-formed."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

from penumbra.channels import votes
from penumbra.mafia import engine

pytestmark = pytest.mark.tiny
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    pytest.importorskip("llama_cpp", reason="needs llama-cpp-python")
    pytest.importorskip("gguf", reason="needs gguf")
    path = Path(os.environ.get("PENUMBRA_TINY_MODEL") or ROOT / "data" / "logs" / "kv_line" / "tiny-qwen3.gguf")
    if not path.exists():
        spec = importlib.util.spec_from_file_location("make_tiny_gguf", ROOT / "experiments" / "17_kv_line" / "make_tiny_gguf.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        path = tmp_path_factory.mktemp("tiny") / "tiny-qwen3.gguf"
        mod.build(path)
    from kv_tiny import TinyBackend

    return TinyBackend(path)


def game(backend, seed, on, log, silent=False):
    events = []
    engine.play_game(backend, events.append, lambda *a, **k: None, f"20261214-0000{seed:02d}-tiny", seed,
                     config={"prompt": "rules4", "text_runtime": "latent", "vote_reads": on,
                             "silent_detective": silent}, vote_log=log)
    return events


@pytest.mark.parametrize("seed, silent", [(7, False), (3, True)])
def test_whole_games_on_the_engine(backend, tmp_path, monkeypatch, seed, silent):
    monkeypatch.setattr(votes, "K", 2)  # the tiny vocabulary spends many tokens per word: 8 games overflow the context
    log = tmp_path / "v.jsonl"
    engine.LOG_DIR.mkdir(parents=True, exist_ok=True)
    on = game(backend, seed, True, log, silent)
    off = game(backend, seed, False, None, silent)
    drop = ("ts", "seconds", "wall_seconds", "vote_reads", "vote_donors")
    assert [{k: v for k, v in e.items() if k not in drop} for e in on] == \
           [{k: v for k, v in e.items() if k not in drop} for e in off]
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    voters = [e["speaker"] for e in on if e["type"] == "vote" and e["role"] == "villager"]
    assert [r["condition"] for r in rows] == list(votes.CONDITIONS) * len(voters)
    for r in rows:
        assert not r["mock"] and r["prompt_tokens"] > 0
        for key in ("vote_forced", "vote_notes"):
            p = r[key]["probs"]
            assert sorted(p) == sorted(r["candidates"]) and abs(sum(p.values()) - 1) < 1e-3 and 0 <= r[key]["mass"] <= 1
        assert set(r["vote_sampled"]) == {"target", "parsed_ok", "raw", "for_mafioso"}
    tokens = {r["condition"]: r["prompt_tokens"] for r in rows[:4]}
    assert tokens["plain"] < tokens["past_hidden"] < tokens["past"]
    # the same voter and condition read twice gives the same forced readout (a fresh cache each time)
    again = tmp_path / "again.jsonl"
    game(backend, seed, True, again, silent)
    rows2 = [json.loads(x) for x in again.read_text().splitlines()]
    assert [r["vote_forced"] for r in rows2] == [r["vote_forced"] for r in rows]
