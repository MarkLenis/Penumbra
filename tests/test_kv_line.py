"""Experiment 17 (KV cells of a spoken line): the scripts run mechanically on a tiny random-weights GGUF.

Skipped without llama_cpp (CI) or gguf; the model is built in tmp_path by make_tiny_gguf.py (a few MB, seconds)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1] / "experiments" / "17_kv_line"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"kv_line_{name}", EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(EXP))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(EXP))
    return mod


def test_line_problem():
    st = _load("secret_test")
    assert st.line_problem("  \n") == "empty"
    assert st.line_problem("The sky is clear and sunny.") is None
    assert st.line_problem("A Sapphire-blue sky today.") == "listed_word"
    assert st.line_problem("Clouds like rubies at dawn.") == "listed_word"
    assert len(set(st.SECRETS)) == 8 == len(st.LETTERS)
    assert "{x}" in st.VARIANTS["secret"][0] and "{x}" in st.VARIANTS["passive"][0]
    assert "secret" not in st.speaker_prompt("secret", None).lower()


def test_verdict_of():
    st = _load("secret_test")
    ci = lambda a, b, c: {"own - swap, P(X)": a, "swap: P(Y) - P(X)": b, "own - none, P(X)": c}  # noqa: E731
    up, zero = (0.1, 0.05, 0.15), (0.0, -0.05, 0.05)
    assert st.verdict_of(ci(up, up, zero)).startswith("the listener reads the secret")
    assert st.verdict_of(ci(up, zero, up)).startswith("partial")
    assert st.verdict_of(ci(zero, zero, up)).startswith("no transfer")
    assert st.verdict_of(ci((-0.1, -0.15, -0.05), zero, zero)).startswith("inconclusive")
    assert st.verdict_of(ci(up, up, up), smoke=True).startswith("smoke")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    pytest.importorskip("llama_cpp")
    pytest.importorskip("gguf")
    out = tmp_path_factory.mktemp("kv_line") / "tiny-qwen3.gguf"
    _load("make_tiny_gguf").build(out)
    return out


def test_secret_test_smoke(tiny_model, tmp_path):
    out = tmp_path / "secret.txt"
    for variant in ("secret", "passive"):
        r = subprocess.run([sys.executable, str(EXP / "secret_test.py"), "--model", str(tiny_model), "--smoke",
                            "--variant", variant, "--out", str(out), "--threads", "2"],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "smoke run: mechanics only, no verdict" in out.read_text()
        trials = [json.loads(line) for line in out.with_suffix(".jsonl").read_text().splitlines()]
        assert len(trials) == 5
        for t in trials:
            assert t["secret"] != t["swap"] and t["line_tokens"] > 0
            for src in ("own", "swap", "none", "neutral"):
                assert 0.0 <= t[src]["p_x"] <= 1.0 and len(t[src]["probs"]) == 8


def test_feasibility_passes(tiny_model):
    r = subprocess.run([sys.executable, str(EXP / "feasibility.py"), "--model", str(tiny_model), "--threads", "2",
                        "--prompt-tokens", "200"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert "checks passed" in r.stdout and "FAIL" not in r.stdout
