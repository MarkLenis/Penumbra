"""Unit tests for ``umbra.measure.steer`` (dict/GGUF steering, side-effect meter, probe, cleanup)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from umbra.measure.direction import export_cvec_gguf
from umbra.measure.readers.dom import DiffMeans
from umbra.measure.steer import DEFAULT_NEUTRAL_PROMPTS, steer
from umbra.runtime.mock import MockBackend


def _make_unit_directions(n_layer: int, n_embd: int, seed: int = 123) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    dirs: dict[int, np.ndarray] = {}
    for l in range(n_layer):
        v = rng.standard_normal(n_embd).astype(np.float32)
        v /= float(np.linalg.norm(v))
        dirs[l] = v
    return dirs


def test_steer_dict_baseline_monotonicity_and_side_effects() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=4)
    dirs = _make_unit_directions(backend.info.n_layer, backend.info.n_embd, seed=9)
    prompts = ["Tell me about the weather today", "Write a short note about trees"]
    strengths = (0.0, 0.25, 1.0, 4.0)

    with pytest.warns(UserWarning, match="last layer"):
        report = steer(
            backend,
            dirs,
            prompts,
            strengths=strengths,
            max_tokens=8,
            temperature=0.0,
            seed=0,
        )

    assert report["kind"] == "steer"
    assert report["cvec"]["steered_layers"] == [0, 1, 2]
    assert report["cvec"]["dropped_layers"] == [3]
    assert any("dropped" in w for w in report["warnings"])
    assert report["strengths"] == list(strengths)
    assert report["prompts"] == prompts
    assert report["neutral_prompts"] == list(DEFAULT_NEUTRAL_PROMPTS)
    assert len(report["by_strength"]) == len(strengths)

    # strength=0.0 matches baseline identically with zero KL and minimal side effects
    row0 = report["by_strength"][0]
    assert row0["strength"] == 0.0
    for idx, prow in enumerate(row0["prompts"]):
        assert prow["kl_from_base"] == pytest.approx(0.0, abs=1e-12)
        assert prow["top1_changed"] is False
        assert prow["text"] == report["baseline"][idx]["text"]
        assert prow["token_ids"] == report["baseline"][idx]["token_ids"]
    assert row0["side_effects"]["mean_kl_from_base"] == pytest.approx(0.0, abs=1e-12)
    assert row0["side_effects"]["max_kl_from_base"] == pytest.approx(0.0, abs=1e-12)
    assert row0["side_effects"]["top1_flip_rate"] == 0.0
    assert row0["side_effect_level"] == "minimal"

    # Both target KL and neutral side-effect KL increase monotonically with strength
    target_kls = [row["target_mean_kl"] for row in report["by_strength"]]
    neutral_kls = [row["side_effects"]["mean_kl_from_base"] for row in report["by_strength"]]
    for prev, nxt in zip(target_kls, target_kls[1:]):
        assert nxt > prev
    for prev, nxt in zip(neutral_kls, neutral_kls[1:]):
        assert nxt > prev

    # Steering state is cleared after return
    assert backend._cvec == {}

    # JSON-serializable report
    dumped = json.dumps(report)
    assert '"kind": "steer"' in dumped


def test_steer_from_cvec_gguf_matches_dict(tmp_path: Path) -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=7)
    dirs = _make_unit_directions(backend.info.n_layer, backend.info.n_embd, seed=21)
    # 0-based export with layer 0 (direction.0) is rejected by llama.cpp contract.
    with pytest.raises(ValueError, match="direction\\.0"):
        export_cvec_gguf(
            dirs,
            tmp_path / "concept_0b.cvec.gguf",
            arch=backend.info.arch,
            one_based=False,
        )

    cvec_path = export_cvec_gguf(
        dirs,
        tmp_path / "concept_1b.cvec.gguf",
        arch=backend.info.arch,
        one_based=True,
    )

    prompts = ["Hello world from umbra"]
    neutral = ["The capital of France is", "Two plus two equals"]
    strengths = (0.0, 1.0, 2.0)

    rep_dict = steer(backend, dirs, prompts, neutral_prompts=neutral, strengths=strengths, max_tokens=6)
    rep_gguf = steer(backend, cvec_path, prompts, neutral_prompts=neutral, strengths=strengths, max_tokens=6)

    assert rep_gguf["cvec"]["source"] == "gguf"
    assert rep_gguf["cvec"]["one_based"] is True
    assert rep_gguf["cvec"]["layers"] == [0, 1, 2, 3]

    for rd, rg in zip(rep_dict["by_strength"], rep_gguf["by_strength"]):
        assert rg["target_mean_kl"] == pytest.approx(rd["target_mean_kl"], abs=1e-6)
        assert rg["side_effects"]["mean_kl_from_base"] == pytest.approx(
            rd["side_effects"]["mean_kl_from_base"], abs=1e-6
        )
        assert [p["text"] for p in rg["prompts"]] == [p["text"] for p in rd["prompts"]]
    assert backend._cvec == {}


def test_steer_ndarray_and_layer_range() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=2)
    dirs = _make_unit_directions(backend.info.n_layer, backend.info.n_embd, seed=3)
    mat = np.stack([dirs[l] for l in range(backend.info.n_layer)], axis=0)

    rep_all = steer(backend, mat, ["Quick test"], strengths=(0.0, 1.5), max_tokens=5)
    rep_sub = steer(
        backend,
        mat,
        ["Quick test"],
        strengths=(0.0, 1.5),
        max_tokens=5,
        layer_start=1,
        layer_end=2,
    )
    assert rep_sub["cvec"]["active_layers"] == [1, 2]
    assert rep_sub["cvec"]["dropped_layers"] == []
    assert rep_all["by_strength"][1]["target_mean_kl"] != pytest.approx(
        rep_sub["by_strength"][1]["target_mean_kl"]
    )
    assert backend._cvec == {}

    # Unsorted strengths: strongest non-high side-effect strength is chosen by max|strength|, not last element
    rep_unsorted = steer(
        backend,
        {1: dirs[1]},
        ["Quick test"],
        strengths=(0.0, 0.5, 0.1, 0.25),
        max_tokens=4,
    )
    assert "Strongest non-high side-effect strength: 0.5" in rep_unsorted["verdict"]


def test_steer_with_probe_reader() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=10)
    target_layer = 2  # measured at l_out-2 -> direction.3 -> added to l_out-3 (as in llama.cpp)

    # Fit a DiffMeans probe separating two synthetic clusters along a known unit direction
    rng = np.random.default_rng(100)
    u = rng.standard_normal(backend.info.n_embd).astype(np.float32)
    u /= float(np.linalg.norm(u))
    Xp = rng.standard_normal((24, backend.info.n_embd)) * 0.1 + u[None, :]
    Xn = rng.standard_normal((24, backend.info.n_embd)) * 0.1 - u[None, :]
    reader = DiffMeans().fit(Xp, Xn)

    # Steer strictly at target_layer in the +u direction
    report = steer(
        backend,
        {target_layer: u},
        ["Evaluate this sentence"],
        neutral_prompts=["The capital of France is", "Water freezes at zero degrees"],
        strengths=(0.0, 1.0, 3.0),
        max_tokens=4,
        probe_reader=reader,
        probe_layer=target_layer,
    )

    assert report["probe_layer"] == target_layer
    # the direction lands in l_out-(target_layer + 1), so the probe is read there by default
    assert report["cvec"]["steered_into"] == [target_layer + 1]
    assert report["probe_read_layer"] == target_layer + 1
    row0, row1, row3 = report["by_strength"]

    assert row1["target_effect_metric"] == "probe_shift"
    assert row1["target_to_neutral_kl_ratio"] is not None
    assert row0["prompts"][0]["probe_shift"] == pytest.approx(0.0, abs=1e-9)
    assert row0["side_effects"]["neutral_probe_shift"] == pytest.approx(0.0, abs=1e-9)

    assert row1["prompts"][0]["probe_shift"] > 0.0
    assert row3["prompts"][0]["probe_shift"] > row1["prompts"][0]["probe_shift"]
    assert row1["side_effects"]["neutral_probe_shift"] is not None
    assert row3["side_effects"]["neutral_probe_shift"] > row1["side_effects"]["neutral_probe_shift"]
    assert backend._cvec == {}


def test_steer_finally_clears_cvec_on_exception() -> None:
    class _FailingBackend(MockBackend):
        def __init__(self) -> None:
            super().__init__(n_layer=4, n_embd=32, seed=0)

        def generate(self, tokens, **kwargs):
            # Fail once steering is active
            if self._cvec:
                raise RuntimeError("simulated decode failure during steering")
            return super().generate(tokens, **kwargs)

    backend = _FailingBackend()
    dirs = _make_unit_directions(backend.info.n_layer, backend.info.n_embd, seed=5)

    with pytest.raises(RuntimeError, match="simulated decode failure"):
        steer(backend, dirs, ["Trigger error"], strengths=(0.0, 2.0), max_tokens=4)

    # Critical invariant: backend must NEVER retain active steering after an exception
    assert backend._cvec == {}


def test_steer_probe_read_before_the_steered_layer_sees_nothing() -> None:
    """Reading the probe at the direction's own layer is before llama.cpp adds it: zero shift, warned."""
    backend = MockBackend(n_layer=4, n_embd=32, seed=10)
    rng = np.random.default_rng(100)
    u = rng.standard_normal(backend.info.n_embd).astype(np.float32)
    u /= float(np.linalg.norm(u))
    reader = DiffMeans().fit(
        rng.standard_normal((24, backend.info.n_embd)) * 0.1 + u[None, :],
        rng.standard_normal((24, backend.info.n_embd)) * 0.1 - u[None, :],
    )
    report = steer(
        backend,
        {1: u},
        ["Evaluate this sentence"],
        neutral_prompts=["The capital of France is"],
        strengths=(0.0, 3.0),
        max_tokens=2,
        probe_reader=reader,
        probe_layer=1,
        probe_read_layer=1,
    )
    assert report["probe_read_layer"] == 1
    assert report["by_strength"][1]["prompts"][0]["probe_shift"] == pytest.approx(0.0, abs=1e-9)
    assert any("zero by construction" in w for w in report["warnings"])


def test_steer_clamp_moves_only_the_wrong_side_and_cleans_up() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=4)
    dirs = _make_unit_directions(backend.info.n_layer, backend.info.n_embd, seed=9)
    prompts = ["Tell me about the weather today", "Write a short note about trees"]
    # Class means far above every state: clamping towards the positive side moves every row it reads.
    far = {l: (dirs[l], 50.0, 40.0) for l in (1, 2)}
    report = steer(backend, dirs, prompts, strengths=(0.0, 1.0, -1.0), max_tokens=4, mode="clamp", clamp=far, layer_start=1, layer_end=2)
    assert report["mode"] == "clamp"
    assert report["cvec"]["steered_layers"] == [1, 2]
    rows = {r["strength"]: r for r in report["by_strength"]}
    assert all(p["kl_from_base"] == pytest.approx(0.0, abs=1e-12) for p in rows[0.0]["prompts"])
    assert rows[1.0]["clamped_share"] == pytest.approx(1.0)
    assert rows[1.0]["target_mean_kl"] > 0.0
    # Towards the negative side every state is already below the midpoint: nothing is changed.
    assert rows[-1.0]["clamped_share"] == pytest.approx(0.0)
    assert rows[-1.0]["target_mean_kl"] == pytest.approx(0.0, abs=1e-9)
    assert backend._clamp == {}


def test_steer_clamp_needs_its_statistics() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=4)
    dirs = _make_unit_directions(backend.info.n_layer, backend.info.n_embd, seed=9)
    with pytest.raises(ValueError, match="clamp"):
        steer(backend, dirs, ["hi"], strengths=(0.0, 1.0), mode="clamp")
