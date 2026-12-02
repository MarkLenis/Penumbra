"""Tests for umbra.view.lens and umbra.view.kv."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from umbra.runtime.mock import MockBackend
from umbra.view.kv import kv_summary
from umbra.view.lens import lens, logit_lens, rms_norm


def test_rms_norm_matches_reference() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 16)).astype(np.float32)
    w = (1.0 + 0.1 * rng.standard_normal(16)).astype(np.float32)
    eps = 1e-6

    out = rms_norm(x, w, eps=eps)
    assert out.dtype == np.float32
    assert out.shape == x.shape

    x64 = x.astype(np.float64)
    expected = (x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)) * w.astype(np.float64)
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)


def test_logit_lens_chunked_exactness_and_memmap(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    L, D, V = 5, 24, 300
    resid = rng.standard_normal((L, D)).astype(np.float32)
    w_norm = (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float32)
    W_f16 = (rng.standard_normal((V, D)) * 0.4).astype(np.float16)

    # Save as float16 .npy and open as read-only memmap to exercise real memmap path
    npy_path = tmp_path / "unembed.f16.npy"
    np.save(npy_path, W_f16)
    W_mmap = np.load(npy_path, mmap_mode="r")
    try:
        chunked = logit_lens(
            resid,
            W_mmap,
            output_norm=w_norm,
            rms_eps=1e-6,
            top_k=5,
            seed=123,
            vocab_chunk=37,
        )
        single = logit_lens(
            resid,
            W_f16,
            output_norm=w_norm,
            rms_eps=1e-6,
            top_k=5,
            seed=123,
            vocab_chunk=10000,
        )
    finally:
        # Release Windows mmap handle cleanly before tmp_path teardown
        del W_mmap

    # Full float32/float64 reference
    H = rms_norm(resid, w_norm, eps=1e-6)
    full_logits = (H @ W_f16.astype(np.float32).T).astype(np.float64)

    assert len(chunked["layers"]) == L
    for l_idx in range(L):
        c_layer = chunked["layers"][l_idx]
        s_layer = single["layers"][l_idx]
        assert c_layer["layer"] == l_idx
        assert [t["token_id"] for t in c_layer["top"]] == [t["token_id"] for t in s_layer["top"]]

        # Compare against direct reference softmax and entropy
        z = full_logits[l_idx]
        z_shift = z - np.max(z)
        p = np.exp(z_shift)
        p /= np.sum(p)
        ref_entropy = float(-np.sum(p * np.log(np.clip(p, 1e-300, 1.0))))
        ref_top5 = np.argsort(-z)[:5]

        assert [t["token_id"] for t in c_layer["top"]] == [int(i) for i in ref_top5]
        for rank, entry in enumerate(c_layer["top"]):
            tid = entry["token_id"]
            assert np.isclose(entry["logit"], z[tid], rtol=1e-5, atol=1e-5)
            assert np.isclose(entry["prob"], p[tid], rtol=1e-5, atol=1e-6)

        assert np.isclose(c_layer["entropy"], ref_entropy, rtol=1e-5, atol=1e-5)
        assert np.isclose(c_layer["noise_top1_logit"], s_layer["noise_top1_logit"], rtol=1e-5, atol=1e-5)
        assert np.isclose(c_layer["noise_top1_prob"], s_layer["noise_top1_prob"], rtol=1e-5, atol=1e-6)
        assert c_layer["above_noise"] == (
            (c_layer["top1_logit"] > c_layer["noise_top1_logit"])
            and (c_layer["top1_prob"] > c_layer["noise_top1_prob"])
        )


def test_logit_lens_zero_vector_no_warnings() -> None:
    rng = np.random.default_rng(0)
    resid = np.zeros((2, 16), dtype=np.float32)
    W_out = rng.standard_normal((64, 16)).astype(np.float16)
    out = logit_lens(resid, W_out, output_norm=np.ones(16, dtype=np.float32), top_k=3, seed=0)
    for layer in out["layers"]:
        assert np.isfinite(layer["top1_prob"])
        assert np.isfinite(layer["entropy"])
        assert np.isfinite(layer["noise_top1_prob"])
        assert layer["above_noise"] is False


def test_lens_backend_integration_and_indexing() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, n_head=4, n_head_kv=2, n_vocab=256, seed=5)
    prompt = "the quick brown fox"

    rep_last = lens(backend, prompt, token_index=-1, top_k=5, seed=0)
    assert rep_last["kind"] == "lens"
    assert rep_last["prompt"] == prompt
    assert rep_last["n_tokens"] == 5  # <bos> + 4 words
    assert rep_last["token_index"] == 4
    assert rep_last["final_top1_matches_logits"] is True
    assert len(rep_last["layers"]) == 4

    for layer in rep_last["layers"]:
        probs = [t["prob"] for t in layer["top"]]
        logits = [t["logit"] for t in layer["top"]]
        assert len(probs) == 5
        assert all(np.isfinite(p) and 0.0 < p <= 1.0 for p in probs)
        assert sum(probs) <= 1.0 + 1e-6
        assert logits == sorted(logits, reverse=True)
        assert np.isfinite(layer["entropy"]) and layer["entropy"] >= 0.0
        assert isinstance(layer["above_noise"], bool)
        assert np.isfinite(layer["noise_top1_prob"])
        assert np.isfinite(layer["noise_top1_logit"])

    # Positive last index matches negative -1 identically
    rep_pos_last = lens(backend, prompt, token_index=4, top_k=5, seed=0)
    assert rep_pos_last["final_top1_matches_logits"] is True
    assert rep_pos_last["layers"] == rep_last["layers"]

    # Non-final token (positive and negative indexing)
    rep_mid_pos = lens(backend, prompt, token_index=2, top_k=3, seed=0)
    rep_mid_neg = lens(backend, prompt, token_index=-3, top_k=3, seed=0)
    assert rep_mid_pos["token_index"] == 2
    assert rep_mid_neg["token_index"] == 2
    assert rep_mid_pos["final_top1_matches_logits"] is None
    assert rep_mid_pos["layers"] == rep_mid_neg["layers"]

    # Out-of-bounds token index raises IndexError
    with pytest.raises(IndexError):
        lens(backend, prompt, token_index=10)
    with pytest.raises(IndexError):
        lens(backend, prompt, token_index=-10)

    # JSON serializable
    json.dumps(rep_last)


def test_kv_summary_norms_sinks_and_single_token() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, n_head=4, n_head_kv=2, n_vocab=256, seed=9)
    prompt = "the quick brown fox"

    rep = kv_summary(backend, prompt)
    assert rep["kind"] == "kv"
    assert rep["prompt"] == prompt
    assert rep["n_tokens"] == 5
    assert len(rep["tokens"]) == 5
    assert len(rep["by_layer"]) == 4
    assert len(rep["by_token"]) == 5

    # Memory size: L=4, Hkv=2, hd_k=8, hd_v=8, f16 (2 bytes) -> 4*2*(8+8)*2 = 256 bytes/tok
    assert rep["bytes_per_token"] == 4 * 2 * (8 + 8) * 2
    assert rep["cache_bytes"] == rep["bytes_per_token"] * 5

    # Cross-check exact norms and attention sink ratios directly against backend.forward
    toks = backend.tokenize(prompt)
    fwd = backend.forward(toks, points=("k", "v"), at="all", return_logits=False)
    assert fwd.k is not None and fwd.v is not None
    k_norms = np.linalg.norm(fwd.k.astype(np.float64), axis=-1)  # (T, L, Hkv)
    v_norms = np.linalg.norm(fwd.v.astype(np.float64), axis=-1)

    for l_idx, layer_entry in enumerate(rep["by_layer"]):
        assert layer_entry["layer"] == l_idx
        assert len(layer_entry["k_head_norms"]) == 2
        assert len(layer_entry["v_head_norms"]) == 2
        assert all(np.isfinite(x) and x > 0.0 for x in layer_entry["k_head_norms"])
        assert all(np.isfinite(x) and x > 0.0 for x in layer_entry["v_head_norms"])
        np.testing.assert_allclose(layer_entry["k_norm_mean"], k_norms[:, l_idx].mean(), rtol=1e-6)
        np.testing.assert_allclose(layer_entry["v_norm_mean"], v_norms[:, l_idx].mean(), rtol=1e-6)
        expected_k_sink = k_norms[0, l_idx].mean() / k_norms[1:, l_idx].mean()
        expected_v_sink = v_norms[0, l_idx].mean() / v_norms[1:, l_idx].mean()
        np.testing.assert_allclose(layer_entry["k_sink_ratio"], expected_k_sink, rtol=1e-6)
        np.testing.assert_allclose(layer_entry["v_sink_ratio"], expected_v_sink, rtol=1e-6)

    sinks = rep["attention_sinks"]
    assert sinks["defined"] is True
    np.testing.assert_allclose(sinks["k_ratio"], k_norms[0].mean() / k_norms[1:].mean(), rtol=1e-6)
    np.testing.assert_allclose(sinks["v_ratio"], v_norms[0].mean() / v_norms[1:].mean(), rtol=1e-6)
    assert len(sinks["by_layer"]) == 4

    json.dumps(rep)

    # Single-token edge case (empty prompt -> [<bos>], T == 1)
    rep_one = kv_summary(backend, "")
    assert rep_one["n_tokens"] == 1
    assert rep_one["attention_sinks"]["defined"] is False
    assert rep_one["attention_sinks"]["k_ratio"] is None
    assert rep_one["attention_sinks"]["v_ratio"] is None
    assert rep_one["attention_sinks"]["k_rest_norm"] is None
    assert rep_one["attention_sinks"]["v_rest_norm"] is None
    assert all(row["k_sink_ratio"] is None and row["v_sink_ratio"] is None for row in rep_one["by_layer"])
    json.dumps(rep_one)
