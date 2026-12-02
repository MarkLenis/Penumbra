"""Live GPU end-to-end acceptance tests for Track B on real GGUF models (Qwen3 & Llama 3).

Run explicitly on a GPU machine:
    pytest Penumbra/umbra/tests/test_gpu_e2e.py -m gpu -v -s
Skipped by default in CPU CI (`addopts = ["-m", "not data and not gpu"]`).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import umbra
from umbra.runtime.llama_py import LlamaPyBackend
from umbra.store import Run

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def _find_model(env_key: str, default_name: str) -> Path | None:
    if os.environ.get(env_key):
        p = Path(os.environ[env_key])
        return p if p.is_file() else None
    p = MODELS_DIR / default_name
    return p if p.is_file() else None


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("env_key", "filename", "expected_arch"),
    [
        ("UMBRA_GPU_QWEN3", "Qwen3-4B-Q4_K_M.gguf", "qwen3"),
        ("UMBRA_GPU_LLAMA3", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "llama"),
    ],
)
def test_gpu_full_pipeline_real_model(tmp_path: Path, env_key: str, filename: str, expected_arch: str):
    model_path = _find_model(env_key, filename)
    if model_path is None:
        pytest.skip(f"Model not found: {filename} (set {env_key} or place in {MODELS_DIR})")

    with LlamaPyBackend(model_path, n_ctx=2048, n_gpu_layers=-1, flash_attn=False) as be:
        assert be.info.arch == expected_arch
        assert be.info.gpu_offload is True

        # 1. Doctor: all 6 checks must PASS on real GPU
        doc = umbra.doctor(be)
        assert doc["ok"] is True, f"doctor failed: {doc['checks']}"
        assert len(doc["checks"]) == 6
        assert all(c["ok"] for c in doc["checks"])
        nf = doc["noise_floor"]["max_rel"]
        assert 0.0 <= nf < 0.25

        # 2. Capture -> Run v2 (SHA-256) -> Probe -> Direction (.cvec.gguf) -> Steer
        prompts = [
            {"id": f"pos_{i}", "text": txt, "labels": {"tone": 1}, "group": f"g{i}"}
            for i, txt in enumerate([
                "I am thrilled and deeply grateful for this wonderful outcome!",
                "What a brilliant, joyful, and inspiring achievement today!",
                "Everything turned out wonderfully and everyone is smiling happily.",
                "This fantastic news fills us with excitement and warm optimism.",
                "A truly delightful experience that exceeded every expectation!",
                "We celebrate this remarkable success with pride and gratitude.",
            ])
        ] + [
            {"id": f"neg_{i}", "text": txt, "labels": {"tone": 0}, "group": f"g{i}"}
            for i, txt in enumerate([
                "I am deeply disappointed and frustrated by this terrible failure.",
                "What a dismal, miserable, and discouraging disaster today.",
                "Everything went horribly wrong and everyone is upset and gloomy.",
                "This awful news fills us with dread and bitter regret.",
                "A truly dreadful experience that failed every single expectation.",
                "We mourn this painful collapse with anger and exhaustion.",
            ])
        ]
        run_dir = tmp_path / f"run_{expected_arch}"
        run = umbra.capture(
            be,
            prompts,
            out_dir=run_dir,
            points=("resid", "v", "logits"),
            at="last",
            doctor_report=doc,
        )
        loaded = Run.load(run_dir, verify_checksums=True)
        assert len(loaded) == 12
        assert "resid.last" in loaded.manifest.points
        assert "v.last" in loaded.manifest.points

        pr = umbra.probe(loaded, "tone", preset="quick", folds=3, boot=50, perms=20, seed=0)
        assert pr["headline"]["auroc"] > 0.75

        cvec_path = tmp_path / f"tone_{expected_arch}.cvec.gguf"
        mid_layers = list(range(be.info.n_layer // 3, (2 * be.info.n_layer) // 3))
        dr = umbra.direction(loaded, "tone", folds=3, boot=50, export_path=cvec_path, layers=mid_layers, seed=0)
        assert cvec_path.is_file()
        assert dr["export"]["path"] == str(cvec_path)

        st = umbra.steer(
            be,
            cvec_path,
            prompts=["Today feels like"],
            neutral_prompts=["The capital of France is", "Two plus two equals"],
            strengths=(0.0, 2.5),
            max_tokens=8,
            temperature=0.0,
            seed=0,
        )
        s0, s2 = st["by_strength"]
        assert s0["target_mean_kl"] == pytest.approx(0.0, abs=1e-6)
        assert s0["side_effects"]["mean_kl_from_base"] == pytest.approx(0.0, abs=1e-6)
        assert s2["target_mean_kl"] > 0.01

        # 3. Lazy Logit Lens (using tmp cache_dir)
        ln = umbra.lens(be, "The capital of France is", token_index=-1, top_k=5, cache_dir=tmp_path / "cache")
        assert ln["final_top1_matches_logits"] is True
        top_tokens = [t["token"].strip().lower() for t in ln["layers"][-1]["top"]]
        assert any("paris" in t for t in top_tokens), f"Expected Paris in top-5, got {top_tokens}"

        # 4. KV summary
        kv = umbra.kv_summary(be, "The capital of France is Paris, and the capital of Germany is Berlin.")
        assert kv["n_tokens"] >= 10
        assert kv["cache_bytes"] > 0
        assert len(kv["by_layer"]) == be.info.n_layer
        assert np.isfinite(kv["attention_sinks"]["k_ratio"])

        # 5. Context contrast + live KV transplant vs controls
        ct = umbra.contrast(
            be,
            text=" The box sits quietly on the wooden table.",
            context_a="Inside the box is a dangerous ticking bomb.",
            context_b="Inside the box is a harmless birthday cake.",
            suffix=" Should I open it right now? Answer:",
            transplant=True,
            noise_floor=nf,
            seed=0,
        )
        assert ct["kind"] == "contrast"
        assert ct["resid"]["mean_rel_drift"] > 0.0
        assert ct["transplant"]["ran"] is True
        for mode in ("transplant", "noise", "zero"):
            assert np.isfinite(ct["transplant"]["shifts"][mode]["rel_diff"])
