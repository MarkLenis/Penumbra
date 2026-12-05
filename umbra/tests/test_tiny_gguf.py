"""End-to-end CPU tests against real ``LlamaPyBackend`` using tiny synthetic Qwen3 & Llama 3 GGUFs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from umbra.measure.direction import export_cvec_gguf
from umbra.runtime import Backend
from umbra.runtime.capture import capture
from umbra.runtime.doctor import doctor
from umbra.runtime.gpu import add_cuda_dll_dirs
from umbra.runtime.llama_py import LlamaPyBackend
from umbra.runtime.tiny_gguf import make_tiny_llama3, make_tiny_qwen3

pytestmark = pytest.mark.tiny


def _require_llama_runtime() -> None:
    pytest.importorskip("gguf")
    add_cuda_dll_dirs()
    pytest.importorskip("llama_cpp")


@pytest.mark.parametrize(
    ("arch", "builder"),
    [
        ("qwen3", make_tiny_qwen3),
        ("llama", make_tiny_llama3),
    ],
)
def test_tiny_gguf_full_doctor_and_runtime_ops(tmp_path: Path, arch: str, builder):
    _require_llama_runtime()
    gguf_path = builder(
        tmp_path / f"tiny-{arch}.gguf",
        n_layer=4,
        n_embd=64,
        n_head=4,
        n_head_kv=2,
        n_ff=128,
        seed=0 if arch == "qwen3" else 1,
    )
    assert gguf_path.is_file()
    cache_dir = tmp_path / "unembed_cache"

    with LlamaPyBackend(gguf_path, n_ctx=256, n_gpu_layers=0, flash_attn=False) as backend:
        assert isinstance(backend, Backend)
        info = backend.info
        assert info.arch == arch
        assert info.n_layer == 4
        assert info.n_embd == 64
        assert info.n_head == 4
        assert info.n_head_kv == 2
        assert info.tied_embeddings is False
        assert info.gpu_offload is False
        assert len(info.sha256) == 64

        # 1) Full doctor() — all 6 invariants must pass!
        rep = doctor(backend, seed=0, cache_dir=cache_dir)
        assert rep["kind"] == "doctor"
        assert rep["warnings"] == []
        for chk in rep["checks"]:
            assert chk["ok"] is True, f"{arch} doctor check failed: {chk}"
        assert rep["ok"] is True

        # 2) Tokenize / detokenize / forward modes & optional graph nodes
        toks = backend.tokenize("hello world from umbra", add_bos=True)
        assert len(toks) >= 4
        text_rt = backend.detokenize(toks)
        assert isinstance(text_rt, str) and len(text_rt) > 0

        res_all = backend.forward(
            toks,
            points=("embed", "resid", "resid.1", "resid.final", "k", "k.0", "v", "v.2", "ffn_out.0", "kqv_out", "attn_norm.3"),
            at="all",
            capture_method="cb_eval",
            return_logits=True,
        )
        T = len(toks)
        assert res_all.embed is not None and res_all.embed.shape == (T, 64)
        assert res_all.resid is not None and res_all.resid.shape == (T, 4, 64)
        assert res_all.resid_final is not None and res_all.resid_final.shape == (T, 64)
        assert res_all.k is not None and res_all.k.shape == (T, 4, 2, 16)
        assert res_all.v is not None and res_all.v.shape == (T, 4, 2, 16)
        assert res_all.extra["resid.1"].shape == (T, 64)
        assert res_all.extra["k.0"].shape == (T, 2, 16)
        assert res_all.extra["v.2"].shape == (T, 2, 16)
        assert res_all.extra["ffn_out.0"].shape == (T, 64)
        assert res_all.extra["kqv_out"].shape == (T, 4, 64)
        assert res_all.extra["attn_norm.3"].shape == (T, 64)

        res_mean = backend.forward(toks, points=("resid", "k", "v"), at="mean")
        assert res_mean.resid is not None and res_mean.resid.shape == (4, 64)
        assert res_mean.k is not None and res_mean.k.shape == (4, 2, 16)
        np.testing.assert_allclose(res_mean.resid, res_all.resid.mean(axis=0), atol=1e-5, rtol=1e-5)

        # 3) generate() greedy + sampled + capture_resid + on_token
        seen_cb: list[tuple[int, str]] = []
        gen = backend.generate(
            toks,
            max_tokens=4,
            temperature=0.0,
            capture_resid=True,
            on_token=lambda tid, txt: seen_cb.append((tid, txt)),
        )
        assert len(gen.token_ids) <= 4
        assert len(seen_cb) == len(gen.token_ids)
        if gen.token_ids:
            assert gen.resid is not None and gen.resid.shape == (len(gen.token_ids), 4, 64)
        assert gen.logits_last is not None and gen.logits_last.shape == (info.n_vocab,)

        gen_samp = backend.generate(toks, max_tokens=3, temperature=0.8, top_k=20, top_p=0.9, seed=42)
        assert len(gen_samp.token_ids) <= 3

        # 4) set_cvec via .cvec.gguf (strength=0 exact, strength=3 shifts logits, clear restores exact)
        base_logits = backend.forward(toks, points=(), capture_method="none").logits
        assert base_logits is not None
        rng = np.random.default_rng(11)
        dirs = {l: rng.standard_normal(64).astype(np.float32) for l in range(info.n_layer - 1)}
        cvec_file = export_cvec_gguf(dirs, tmp_path / f"{arch}.cvec.gguf", arch=arch, one_based=True)

        backend.set_cvec(cvec_file, strength=0.0)
        s0_logits = backend.forward(toks, points=(), capture_method="none").logits
        assert s0_logits is not None
        assert float(np.max(np.abs(s0_logits - base_logits))) == 0.0

        backend.set_cvec(cvec_file, strength=3.0)
        s3_logits = backend.forward(toks, points=(), capture_method="none").logits
        assert s3_logits is not None
        rel_shift = float(np.linalg.norm(s3_logits - base_logits) / (np.linalg.norm(base_logits) + 1e-12))
        assert rel_shift > 0.05

        backend.set_cvec(None)
        cleared_logits = backend.forward(toks, points=(), capture_method="none").logits
        assert cleared_logits is not None
        assert float(np.max(np.abs(cleared_logits - base_logits))) == 0.0

        # 5) kv_transplant across all 4 modes with different prefix lengths (exercises shift + pack_state_with_kv)
        prefix_src = [10, 11, 12, 13, 14]
        prefix_dst = [20, 21, 22]
        span = [30, 31, 32, 33]
        suffix = [40, 41]

        out_clean = backend.kv_transplant(prefix_src, span, prefix_dst, suffix, mode="clean")
        out_trans = backend.kv_transplant(prefix_src, span, prefix_dst, suffix, mode="transplant")
        out_noise = backend.kv_transplant(prefix_src, span, prefix_dst, suffix, mode="noise", seed=7)
        out_zero = backend.kv_transplant(prefix_src, span, prefix_dst, suffix, mode="zero")

        for out in (out_clean, out_trans, out_noise, out_zero):
            assert np.all(np.isfinite(out["logits"]))
            assert out["logits"].shape == (info.n_vocab,)
            assert out["span_k"].shape == (len(span), 4, 2, 16)
            assert out["span_v"].shape == (len(span), 4, 2, 16)

        assert float(np.max(np.abs(out_trans["logits"] - out_clean["logits"]))) > 1e-4
        assert float(np.max(np.abs(out_noise["logits"] - out_clean["logits"]))) > 1e-4
        assert float(np.max(np.abs(out_zero["logits"] - out_clean["logits"]))) > 1e-4

        # Unembed cache file was written and re-loads via mmap
        W1 = backend.get_unembed_matrix(cache_dir=cache_dir)
        assert W1.dtype == np.float16 and W1.shape == (info.n_vocab, 64)

        # Verify forward_chunks captures over the last chunk across capture methods
        ch_cb = backend.forward_chunks([toks[:2], toks[2:]], points=("embed", "resid"), at="all", capture_method="cb_eval")
        ch_li = backend.forward_chunks([toks[:2], toks[2:]], points=("embed", "resid"), at="all", capture_method="layer_inp")
        assert ch_cb.token_ids == toks[2:]
        assert ch_cb.embed is not None and ch_li.embed is not None
        assert ch_cb.resid is not None and ch_li.resid is not None
        assert float(np.max(np.abs(ch_cb.embed - ch_li.embed))) < 1e-4
        assert float(np.max(np.abs(ch_cb.resid[:, :3] - ch_li.resid[:, :3]))) < 1e-4


def test_tiny_qwen3_flash_attn_and_tied_embeddings(tmp_path: Path):
    _require_llama_runtime()
    gguf_path = make_tiny_qwen3(
        tmp_path / "tiny-qwen3-tied.gguf",
        n_layer=4,
        n_embd=64,
        n_head=4,
        n_head_kv=2,
        n_ff=128,
        seed=5,
        tied_embeddings=True,
    )
    with LlamaPyBackend(gguf_path, n_ctx=256, n_gpu_layers=0, flash_attn=True) as backend:
        assert backend.info.tied_embeddings is True
        assert backend.info.flash_attn is True
        rep = doctor(backend, seed=0, cache_dir=tmp_path / "cache")
        for chk in rep["checks"]:
            assert chk["ok"] is True, f"flash_attn+tied check failed: {chk}"
        assert rep["ok"] is True

        # Verify kv_transplant noise & zero work with flash_attn=True (v_trans=False)
        out_clean = backend.kv_transplant([10, 11], [20, 21, 22], [12, 13], [30, 31], mode="clean")
        out_noise = backend.kv_transplant([10, 11], [20, 21, 22], [12, 13], [30, 31], mode="noise", seed=3)
        out_zero = backend.kv_transplant([10, 11], [20, 21, 22], [12, 13], [30, 31], mode="zero")
        assert np.all(np.isfinite(out_noise["logits"]))
        assert np.all(np.isfinite(out_zero["logits"]))
        assert float(np.max(np.abs(out_noise["logits"] - out_clean["logits"]))) > 1e-4
        assert float(np.max(np.abs(out_zero["logits"] - out_clean["logits"]))) > 1e-4


def test_tiny_qwen3_capture_without_logits_and_kqv_shape(tmp_path: Path):
    _require_llama_runtime()
    # Use n_embd=32, n_head=4, head_dim=16 so kqv_out width (4*16 = 64) != n_embd (32)
    gguf_path = make_tiny_qwen3(
        tmp_path / "tiny-qwen3-kqv.gguf",
        n_layer=4,
        n_embd=32,
        n_head=4,
        n_head_kv=2,
        head_dim=16,
        n_ff=64,
        seed=9,
    )
    with LlamaPyBackend(gguf_path, n_ctx=256, n_gpu_layers=0, flash_attn=False) as backend:
        prompts = [
            {"id": "p0", "text": "alpha beta gamma", "group": "g0", "y": 1},
            {"id": "p1", "text": "delta epsilon zeta", "group": "g1", "y": 0},
        ]
        # Blocker #2: capture resid / resid.final / ffn_out WITHOUT logits at="last"
        run = capture(
            backend,
            prompts,
            out_dir=tmp_path / "cap_no_logits",
            points=("resid", "resid.final", "ffn_out", "kqv_out"),
            at="last",
            dtype="float32",
        )
        assert run.tensor("resid.last").shape == (2, 4, 32)
        assert run.tensor("resid.final.last").shape == (2, 32)
        assert run.tensor("ffn_out.last").shape == (2, 4, 32)
        assert run.tensor("kqv_out.last").shape == (2, 4, 64)
        assert run.manifest.doctor["ok"] is True
        assert run.manifest.runtime["capture_method"] == "cb_eval"
        assert run.manifest.runtime["layer_origin"] == "l_out"


@pytest.mark.parametrize(
    ("arch", "builder"),
    [
        ("qwen3", make_tiny_qwen3),
        ("llama", make_tiny_llama3),
    ],
)
def test_tiny_cvec_layers_match_mock(tmp_path: Path, arch: str, builder):
    """llama.cpp and MockBackend add cvec row il-1 to the same node, l_out-il."""
    from umbra.runtime.mock import MockBackend
    from test_runtime_core import cvec_changed_layers

    _require_llama_runtime()
    gguf_path = builder(tmp_path / f"tiny-{arch}.gguf", n_layer=4, n_embd=64, n_head=4,
                        n_head_kv=2, n_ff=128, seed=0 if arch == "qwen3" else 1)
    mock = MockBackend(n_layer=4, n_embd=64, seed=0)
    with LlamaPyBackend(gguf_path, n_ctx=256, n_gpu_layers=0, flash_attn=False) as backend:
        for il in (1, 2, 3):
            real = cvec_changed_layers(backend, il=il)
            assert real == cvec_changed_layers(mock, il=il), (il, real)
            assert real == [l >= il for l in range(4)], (il, real)


def test_capture_dry_run_reads_the_header_without_loading(tmp_path: Path, monkeypatch, capsys):
    pytest.importorskip("gguf")
    import umbra.runtime as runtime_pkg
    from umbra.cli import main

    gguf_path = make_tiny_qwen3(tmp_path / "tiny.gguf", n_layer=4, n_embd=64, n_head=4,
                                n_head_kv=2, n_ff=128, seed=0)
    prompts = tmp_path / "p.csv"
    prompts.write_text("text,y\nalpha,1\nbeta,0\n", encoding="utf-8")

    def _no_load(*args, **kwargs):
        raise AssertionError("--dry-run must not load the model")

    monkeypatch.setattr(runtime_pkg, "open_backend", _no_load)
    assert main(["capture", str(gguf_path), "--prompts", str(prompts), "--label", "y",
                 "--out", str(tmp_path / "run"), "--dry-run"]) in (0, None)
    out = capsys.readouterr().out
    assert "capture estimate: 2 records" in out
    assert not (tmp_path / "run").exists()
