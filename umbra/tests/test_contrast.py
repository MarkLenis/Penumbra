"""Unit tests for ``umbra.measure.contrast`` (contrast + KV transplant + contrast_dataset)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from umbra.measure.contrast import (
    NOT_CHECKED,
    NOT_READ_BY_THIS_READER,
    READS,
    _kl_logits,
    contrast,
    contrast_dataset,
)
from umbra.runtime.mock import MockBackend
from umbra.store.run import Run


def test_contrast_equal_prefix_invariants_and_drift() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, n_head=4, n_head_kv=2, seed=7)
    res = contrast(
        backend,
        text="the brown fox jumps over",
        context_a="alpha bravo charlie",
        context_b="delta echo foxtrot",
        points=("resid", "k", "v"),
    )

    assert res["kind"] == "contrast"
    assert res["verdict"] == NOT_CHECKED
    assert res["tokens"]["identical_tokenization"] is True
    assert res["tokens"]["identical_chunk_shape"] is True
    assert res["tokens"]["pos_offset"] == 0
    assert res["tokens"]["n_context_a"] == res["tokens"]["n_context_b"]
    assert res["warnings"] == []

    # Layer-0 K and V are context-invariant when prefix lengths match
    assert res["k"]["layer0_invariant"] is True
    assert res["k"]["by_layer"][0]["rel_drift"] < 1e-6
    assert res["v"]["layer0_invariant"] is True
    assert res["v"]["by_layer"][0]["rel_drift"] < 1e-6

    # Layers >= 1 show strictly positive context drift across resid, k, v
    for layer in range(1, backend.info.n_layer):
        assert res["resid"]["by_layer"][layer]["rel_drift"] > 0.0
        assert res["k"]["by_layer"][layer]["rel_drift"] > 0.0
        assert res["v"]["by_layer"][layer]["rel_drift"] > 0.0
        assert len(res["k"]["by_layer"][layer]["by_head"]) == backend.info.n_head_kv
        assert len(res["v"]["by_layer"][layer]["by_head"]) == backend.info.n_head_kv

    # Logits metrics are finite and non-negative
    lg = res["logits"]
    assert lg["kl_ab"] >= 0.0 and np.isfinite(lg["kl_ab"])
    assert lg["kl_ba"] >= 0.0 and np.isfinite(lg["kl_ba"])
    assert lg["max_abs_diff"] > 0.0
    assert lg["rel_diff"] > 0.0
    assert isinstance(lg["top1_agree"], bool)

    # JSON-serializable without numpy types
    dumped = json.dumps(res)
    assert '"kind": "contrast"' in dumped


def test_contrast_identical_contexts_zero_drift() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=3)
    res = contrast(
        backend,
        text="shared span tokens",
        context_a="same prefix here",
        context_b="same prefix here",
    )
    assert res["resid"]["max_rel_drift"] < 1e-6
    assert res["k"]["max_rel_drift"] < 1e-6
    assert res["v"]["max_rel_drift"] < 1e-6
    assert res["logits"]["kl_ab"] == 0.0
    assert res["logits"]["kl_ba"] == 0.0
    assert res["logits"]["max_abs_diff"] == 0.0
    assert res["logits"]["top1_agree"] is True


def test_contrast_warns_on_context_length_mismatch() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=11)
    res = contrast(
        backend,
        text="same target phrase",
        context_a="short prefix",
        context_b="this prefix has noticeably more tokens",
        points=("resid", "k", "v"),
    )
    assert res["tokens"]["pos_offset"] != 0
    assert any("lengths differ" in w for w in res["warnings"])
    # RoPE shifts layer-0 K when positions differ, while layer-0 V remains invariant
    assert res["k"]["layer0_rel_drift"] > 0.0
    assert res["v"]["layer0_invariant"] is True


def test_contrast_enforces_identical_tokenization() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=0)

    with pytest.raises(ValueError, match="at least one token"):
        contrast(backend, text="", context_a="a", context_b="b")

    class _TamperedBackend(MockBackend):
        def __init__(self) -> None:
            super().__init__(n_layer=4, n_embd=32, seed=0)
            self._calls = 0

        def forward_chunks(self, chunks, **kwargs):
            res = super().forward_chunks(chunks, **kwargs)
            self._calls += 1
            if self._calls == 2:
                res.token_ids = [t + 1 for t in res.token_ids]
            return res

    with pytest.raises(ValueError, match="identical tokenization violated"):
        contrast(_TamperedBackend(), text="hello world", context_a="one", context_b="two")


def test_contrast_kl_neginf_safe() -> None:
    p = np.array([2.0, 1.0, -np.inf, -np.inf], dtype=np.float64)
    q = np.array([1.5, 1.2, -np.inf, 0.5], dtype=np.float64)
    kl_pq = _kl_logits(p, q)
    assert np.isfinite(kl_pq) and kl_pq >= 0.0
    assert _kl_logits(p, p) == 0.0

    # q masks a token that has positive mass in p -> +inf without RuntimeWarning
    r = np.array([1.5, -np.inf, -np.inf, -np.inf], dtype=np.float64)
    assert np.isposinf(_kl_logits(p, r))


def test_contrast_transplant_modes_and_verdicts() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=5)

    # Without a given noise_floor, contrast measures it on the backend and runs all 4 modes
    res_default = contrast(
        backend,
        text="the shared span text",
        context_a="alpha bravo charlie",
        context_b="delta echo foxtrot",
        suffix=" therefore the answer is",
        transplant=True,
        seed=42,
    )
    tr = res_default["transplant"]
    assert tr is not None and tr["ran"] is True
    assert set(tr["modes"]) == {"clean", "transplant", "noise", "zero"}
    assert set(tr["shifts"]) == {"transplant", "noise", "zero"}
    assert tr["noise_floor_source"] == "measured"
    assert tr["noise_floor_defaulted"] is False
    assert tr["noise_floor_unit"] == "max_abs_diff_over_std"
    assert tr["noise_floor"] == pytest.approx(tr["noise_floor_measured"]["max_rel"])
    assert np.isfinite(tr["noise_floor"]) and tr["noise_floor"] >= 0.0
    assert res_default["verdict"] == tr["verdict"]
    assert res_default["verdict"] in (READS, NOT_READ_BY_THIS_READER)
    for mode in ("transplant", "noise", "zero"):
        sh = tr["shifts"][mode]
        assert np.isfinite(sh["rel_diff"]) and sh["rel_diff"] >= 0.0
        assert np.isfinite(sh["kl"]) and sh["kl"] >= 0.0
        assert isinstance(sh["top1_changed"], bool)

    # Very low noise floor -> reads
    res_reads = contrast(
        backend,
        text="the shared span text",
        context_a="alpha bravo charlie",
        context_b="delta echo foxtrot",
        suffix=" next token",
        transplant=True,
        noise_floor=1e-6,
        seed=42,
    )
    assert res_reads["transplant"]["transplant_exceeds_noise_floor"] is True
    assert res_reads["transplant"]["transplant_differs_from_noise"] is True
    assert res_reads["transplant"]["transplant_differs_from_zero"] is True
    assert res_reads["transplant"]["denominator"]["n_pairs"] == 1
    assert res_reads["transplant"]["verdict"] == READS
    assert res_reads["verdict"] == READS

    # Very high noise floor -> not_read_by_this_reader
    res_not_read = contrast(
        backend,
        text="the shared span text",
        context_a="alpha bravo charlie",
        context_b="delta echo foxtrot",
        suffix=" next token",
        transplant=True,
        noise_floor=1e6,
        seed=42,
    )
    assert res_not_read["transplant"]["transplant_exceeds_noise_floor"] is False
    assert res_not_read["transplant"]["verdict"] == NOT_READ_BY_THIS_READER
    assert res_not_read["verdict"] == NOT_READ_BY_THIS_READER

    # If transplant logits are indistinguishable from the noise control, verdict MUST be NOT_READ_BY_THIS_READER
    class _NoiseLikeTransplantBackend(MockBackend):
        def kv_transplant(self, prefix_src, span_tokens, prefix_dst, suffix_tokens, *, mode="transplant", seed=0):
            eff_mode = "noise" if mode == "transplant" else mode
            out = super().kv_transplant(prefix_src, span_tokens, prefix_dst, suffix_tokens, mode=eff_mode, seed=seed)
            out["mode"] = mode
            return out

    res_ctrl = contrast(
        _NoiseLikeTransplantBackend(n_layer=4, n_embd=32, seed=5),
        text="the shared span text",
        context_a="alpha bravo charlie",
        context_b="delta echo foxtrot",
        suffix=" next token",
        transplant=True,
        noise_floor=1e-6,
        seed=42,
    )
    assert res_ctrl["transplant"]["transplant_exceeds_noise_floor"] is True
    assert res_ctrl["transplant"]["transplant_differs_from_noise"] is False
    assert res_ctrl["transplant"]["verdict"] == NOT_READ_BY_THIS_READER
    assert res_ctrl["verdict"] == NOT_READ_BY_THIS_READER
    json.dumps(res_reads)


def test_contrast_dataset_grouped_probe_and_save(tmp_path: Path) -> None:
    backend = MockBackend(n_layer=4, n_embd=32, n_head=4, n_head_kv=2, seed=13)
    items = [
        {
            "text": f"neutral report number {i} with shared words",
            "context_a": f"alpha bravo charlie north {i}",
            "context_b": f"delta echo foxtrot south {i}",
            "group": f"grp_{i}",
        }
        for i in range(10)
    ]

    out_dir = tmp_path / "contrast_run"
    report = contrast_dataset(
        backend,
        items,
        points=("resid", "v"),
        at="mean",
        out_dir=out_dir,
        label_name="context",
        preset="quick",
        seed=0,
    )

    assert report["kind"] == "contrast_dataset"
    assert report["n_items"] == 10
    assert report["n_records"] == 20
    assert report["n_groups"] == 10
    assert report["out_dir"] == str(out_dir)
    assert "resid.mean" in report["by_point"]
    assert "v.mean" in report["by_point"]

    # Probe ran with paired identical-text design and high grouped-CV AUROC
    pr = report["probe"]
    assert pr["paired"] is True
    assert pr["n_pairs"] == 10
    assert pr["baselines"]["text"]["by_construction"] is True
    assert pr["baselines"]["text"]["auroc"] == pytest.approx(0.5)
    assert np.isfinite(report["auroc"]) and report["auroc"] > 0.85

    # Saved Run preserves shared pair_id and group across paired sides
    loaded = Run.load(out_dir, verify_checksums=True)
    assert len(loaded) == 20
    pairs = loaded.paired_sides("context")
    assert pairs is not None
    pos_run, neg_run = pairs
    assert len(pos_run) == 10 and len(neg_run) == 10
    assert [r.text for r in pos_run] == [r.text for r in neg_run]
    assert [r.group for r in pos_run] == [r.group for r in neg_run]
    assert [r.pair_id for r in pos_run] == [r.pair_id for r in neg_run]

    json.dumps(report)
