"""Tests for umbra.runtime.capture (estimation, prompt loading, capture, resume, probe e2e)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

import umbra
from umbra.runtime.backend import ForwardResult, ModelInfo
from umbra.runtime.capture import capture, estimate_capture_bytes, load_prompts_file
from umbra.runtime.mock import MockBackend
from umbra.store.importers import NO_GROUP_WARNING
from umbra.store.run import Run


def _large_model_info() -> ModelInfo:
    return ModelInfo(
        path="mock://large-36L",
        sha256="0" * 64,
        name="large-36L",
        arch="qwen3",
        n_layer=36,
        n_embd=2560,
        n_head=32,
        n_head_kv=8,
        head_dim_k=128,
        head_dim_v=128,
        n_vocab=151936,
        rms_eps=1e-6,
        tied_embeddings=True,
        quant="Q4_K_M",
        backend_name="mock",
        gpu_offload=True,
        flash_attn=False,
    )


class _CountingFailBackend:
    """Thin proxy around MockBackend that counts forward calls and optionally fails on call N."""

    def __init__(self, inner: MockBackend, *, fail_on_call: int | None = None) -> None:
        self._inner = inner
        self._fail_on_call = fail_on_call
        self.forward_calls = 0

    @property
    def info(self) -> ModelInfo:
        return self._inner.info

    def tokenize(self, text: str, *, add_bos: bool = True, special: bool = True) -> list[int]:
        return self._inner.tokenize(text, add_bos=add_bos, special=special)

    def detokenize(self, token_ids: Sequence[int]) -> str:
        return self._inner.detokenize(token_ids)

    def token_pieces(self, token_ids: Sequence[int]) -> list[str]:
        return self._inner.token_pieces(token_ids)

    def forward(
        self,
        tokens: Sequence[int],
        *,
        points: Sequence[str] = ("resid",),
        at: str = "last",
        capture_method: str = "cb_eval",
        return_logits: bool = True,
    ) -> ForwardResult:
        self.forward_calls += 1
        if self._fail_on_call is not None and self.forward_calls == self._fail_on_call:
            raise RuntimeError("simulated interruption during capture")
        return self._inner.forward(
            tokens,
            points=points,
            at=at,
            capture_method=capture_method,
            return_logits=return_logits,
        )


def test_estimate_capture_bytes_exact_and_warning() -> None:
    backend = MockBackend(n_layer=4, n_embd=32, n_head=4, n_head_kv=2, n_vocab=256)
    est = estimate_capture_bytes(
        10,
        backend.info,
        points=("resid", "k", "v", "logits"),
        at="last",
        dtype="float16",
    )
    assert est["bytes_per_point"]["resid.last"] == 10 * 4 * 32 * 2
    assert est["bytes_per_point"]["k.last"] == 10 * 4 * 2 * 8 * 2
    assert est["bytes_per_point"]["v.last"] == 10 * 4 * 2 * 8 * 2
    assert est["bytes_per_point"]["logits.last"] == 10 * 256 * 4
    assert est["total_bytes"] == sum(est["bytes_per_point"].values())
    assert est["warning"] is None

    # Large at="all" triggers > 512 MiB warning; at="last" does not
    big = _large_model_info()
    est_all = estimate_capture_bytes(100, big, points=("resid",), at="all", mean_tokens=64, dtype="float16")
    assert est_all["total_mib"] > 512.0
    assert est_all["warning"] is not None and "512 MiB" in est_all["warning"]

    est_last = estimate_capture_bytes(100, big, points=("resid",), at="last", dtype="float16")
    assert est_last["warning"] is None

    with pytest.raises(ValueError, match="at must be"):
        estimate_capture_bytes(5, backend.info, at="first")
    with pytest.raises(ValueError, match="unsupported capture point"):
        estimate_capture_bytes(5, backend.info, points=("unknown",))


def test_load_prompts_file_csv_jsonl_txt(tmp_path: Path) -> None:
    # CSV
    csv_path = tmp_path / "prompts.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "prompt", "grp", "pair", "ctx", "y", "score"])
        w.writeheader()
        w.writerow({"pid": "p0", "prompt": "alpha beta", "grp": "g0", "pair": "pr0", "ctx": "c0", "y": "1", "score": "0.75"})
        w.writerow({"pid": "p1", "prompt": "gamma delta", "grp": "g1", "pair": "pr0", "ctx": "c1", "y": "0", "score": "0.25"})

    rows_csv = load_prompts_file(
        csv_path,
        text_col="prompt",
        label_cols=["y", "score"],
        group_col="grp",
        id_col="pid",
        pair_col="pair",
        context_col="ctx",
    )
    assert len(rows_csv) == 2
    assert rows_csv[0]["id"] == "p0"
    assert rows_csv[0]["group"] == "g0"
    assert rows_csv[0]["pair_id"] == "pr0"
    assert rows_csv[0]["context_id"] == "c0"
    assert rows_csv[0]["labels"] == {"y": 1, "score": 0.75}

    # JSONL
    jsonl_path = tmp_path / "prompts.jsonl"
    jsonl_path.write_text(
        json.dumps({"text": "one two", "y": True, "g": "gA"}) + "\n"
        + json.dumps({"text": "three four", "y": False, "g": "gB"}) + "\n",
        encoding="utf-8",
    )
    rows_jsonl = load_prompts_file(jsonl_path, group_col="g")
    assert len(rows_jsonl) == 2
    assert rows_jsonl[0]["group"] == "gA"
    assert rows_jsonl[0]["labels"] == {"y": True}
    assert rows_jsonl[1]["labels"] == {"y": False}

    # TXT
    txt_path = tmp_path / "prompts.txt"
    txt_path.write_text("first prompt\n\nsecond prompt\n", encoding="utf-8")
    rows_txt = load_prompts_file(txt_path)
    assert [r["text"] for r in rows_txt] == ["first prompt", "second prompt"]
    assert all(r["group"] is None for r in rows_txt)

    # Validation errors
    with pytest.raises(FileNotFoundError):
        load_prompts_file(tmp_path / "missing.csv")
    with pytest.raises(ValueError, match="unsupported prompts file format"):
        bad = tmp_path / "bad.yaml"
        bad.write_text("a: 1\n", encoding="utf-8")
        load_prompts_file(bad)
    with pytest.raises(ValueError, match="text_col"):
        load_prompts_file(csv_path, text_col="nonexistent")
    with pytest.raises(ValueError, match="column arguments are not supported"):
        load_prompts_file(txt_path, group_col="g")


@pytest.mark.parametrize("at", ["last", "mean", "all"])
def test_capture_at_modes_and_checksums(tmp_path: Path, at: str) -> None:
    backend = MockBackend(n_layer=4, n_embd=32, n_head=4, n_head_kv=2, n_vocab=256, seed=7)
    prompts = [
        {"id": "r0", "text": "hello world", "group": "g0", "y": 1},
        {"id": "r1", "text": "quick brown fox jumps", "group": "g1", "y": 0},
        {"id": "r2", "text": "umbra capture test", "group": "g2", "y": 1},
    ]
    progress_events: list[tuple[int, int]] = []
    doctor_rep = {"ok": True, "noise_floor": {"repeat": 0.0, "chunk": 0.02}}

    out_dir = tmp_path / f"run_{at}"
    run = capture(
        backend,
        prompts,
        out_dir=out_dir,
        points=("resid",),
        at=at,
        dtype="float16",
        doctor_report=doctor_rep,
        on_progress=lambda cur, tot: progress_events.append((cur, tot)),
    )

    assert progress_events == [(1, 3), (2, 3), (3, 3)]
    assert (out_dir / "run.json").exists()
    assert (out_dir / "records.jsonl").exists()
    assert (out_dir / "tokens.jsonl").exists()
    assert (out_dir / "tensors" / f"resid.{at}.safetensors").exists()
    assert not (out_dir / ".capture_partial").exists()
    assert not (out_dir / ".capture_progress.jsonl").exists()

    reloaded = Run.load(out_dir, verify_checksums=True)
    assert len(reloaded) == 3
    assert reloaded.tokens is not None and len(reloaded.tokens) == 3
    assert reloaded.manifest.doctor["noise_floor"]["repeat"] == 0.0
    assert "capture_estimate" in reloaded.manifest.extra
    assert reloaded.manifest.warnings == []

    key = f"resid.{at}"
    arr = reloaded.tensor(key)
    assert arr.dtype == np.float16
    if at == "all":
        total_toks = sum(r.n_tokens for r in reloaded.records)
        assert arr.shape == (total_toks, 4, 32)
        cursor = 0
        for rec, tok_row in zip(reloaded.records, reloaded.tokens):
            assert rec.n_tokens == tok_row["n_tokens"]
            assert rec.token_offsets == [cursor, cursor + rec.n_tokens]
            cursor += rec.n_tokens
    else:
        assert arr.shape == (3, 4, 32)
        assert all(r.token_offsets is None for r in reloaded.records)

    assert np.array_equal(run.tensor(key), reloaded.tensor(key))


def test_capture_multiple_points_and_no_group_warning(tmp_path: Path) -> None:
    backend = MockBackend(n_layer=3, n_embd=16, n_head=4, n_head_kv=2, n_vocab=128, seed=1)
    prompts = [
        {"text": "first test prompt", "label": 1},
        {"text": "second test prompt", "label": 0},
    ]
    out_dir = tmp_path / "multi_pts"
    run = capture(
        backend,
        prompts,
        out_dir=out_dir,
        points=("resid", "k", "v", "logits"),
        at="mean",
        dtype="float16",
    )

    reloaded = Run.load(out_dir, verify_checksums=True)
    assert set(reloaded.tensors.keys()) == {"resid.mean", "k.mean", "v.mean", "logits.last"}
    assert reloaded.tensor("resid.mean").shape == (2, 3, 16)
    assert reloaded.tensor("resid.mean").dtype == np.float16
    assert reloaded.tensor("k.mean").shape == (2, 3, 2, 4)
    assert reloaded.tensor("k.mean").dtype == np.float16
    assert reloaded.tensor("v.mean").shape == (2, 3, 2, 4)
    assert reloaded.tensor("v.mean").dtype == np.float16
    assert reloaded.tensor("logits.last").shape == (2, 128)
    assert reloaded.tensor("logits.last").dtype == np.float32
    assert reloaded.manifest.doctor["ok"] is True
    assert reloaded.manifest.runtime["capture_method"] == "cb_eval"
    assert reloaded.manifest.runtime["layer_origin"] == "l_out"
    assert reloaded.manifest.runtime["n_layers_model"] == 3
    assert reloaded.manifest.runtime["n_layers_captured"] == 3
    assert "dataset_digest" in reloaded.manifest.runtime

    assert [r.group for r in reloaded.records] == [r.id for r in reloaded.records]
    assert NO_GROUP_WARNING in reloaded.manifest.warnings
    assert NO_GROUP_WARNING in reloaded.manifest.extra["warnings"]
    assert reloaded.has_grouped_structure() is False
    assert run.primary == "resid.mean"


def test_capture_resume_recovers_from_partial_run(tmp_path: Path) -> None:
    inner = MockBackend(n_layer=4, n_embd=32, n_head=4, n_head_kv=2, n_vocab=256, seed=3)
    prompts = [
        {"id": f"rec_{i}", "text": f"prompt number {i} extra tokens", "group": f"g{i % 3}", "y": i % 2}
        for i in range(6)
    ]

    # Baseline full capture for bit-exact comparison
    ref_dir = tmp_path / "ref_run"
    ref_run = capture(inner, prompts, out_dir=ref_dir, points=("resid", "logits"), at="last", resume=False)

    # First attempt fails on the 4th record (after 3 records persisted)
    out_dir = tmp_path / "resumed_run"
    failing_backend = _CountingFailBackend(inner, fail_on_call=4)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        capture(failing_backend, prompts, out_dir=out_dir, points=("resid", "logits"), at="last", resume=True)

    assert failing_backend.forward_calls == 4
    assert (out_dir / ".capture_partial").exists()
    assert (out_dir / ".capture_progress.jsonl").exists()
    assert not (out_dir / "run.json").exists()

    # Resume must only compute the remaining 3 records and clean up partial state
    resuming_backend = _CountingFailBackend(inner)
    resumed_run = capture(
        resuming_backend, prompts, out_dir=out_dir, points=("resid", "logits"), at="last", resume=True
    )
    assert resuming_backend.forward_calls == 3
    assert not (out_dir / ".capture_partial").exists()
    assert not (out_dir / ".capture_progress.jsonl").exists()

    reloaded = Run.load(out_dir, verify_checksums=True)
    assert np.array_equal(reloaded.tensor("resid.last"), ref_run.tensor("resid.last"))
    assert np.array_equal(reloaded.tensor("logits.last"), ref_run.tensor("logits.last"))
    assert resumed_run.ids() == ref_run.ids()

    # Subsequent capture with resume=True on completed run reuses without forward passes
    noop_backend = _CountingFailBackend(inner)
    reused = capture(noop_backend, prompts, out_dir=out_dir, points=("resid", "logits"), at="last", resume=True)
    assert noop_backend.forward_calls == 0
    assert np.array_equal(reused.tensor("resid.last"), ref_run.tensor("resid.last"))


def test_capture_to_probe_end_to_end(tmp_path: Path) -> None:
    backend = MockBackend(n_layer=4, n_embd=32, n_head=4, n_head_kv=2, n_vocab=256, seed=11)
    prompts_csv = tmp_path / "dataset.csv"
    with open(prompts_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "group", "y"])
        w.writeheader()
        for g in range(10):
            w.writerow({"id": f"pos_{g}", "text": f"alpha sunny bright morning case {g}", "group": f"grp_{g}", "y": 1})
            w.writerow({"id": f"neg_{g}", "text": f"omega stormy dark midnight case {g}", "group": f"grp_{g}", "y": 0})

    run_dir = tmp_path / "captured_run"
    capture(
        backend,
        prompts_csv,
        out_dir=run_dir,
        points=("resid",),
        at="last",
        dtype="float16",
        id_col="id",
        group_col="group",
        label_cols=["y"],
    )

    loaded = Run.load(run_dir, verify_checksums=True)
    assert loaded.has_grouped_structure() is True

    report = umbra.probe(loaded, label="y", preset="quick", seed=0)
    assert report["what"] == "probe"
    assert report["point"] == "resid.last"
    assert report["n_records"] == 20
    assert report["n_layers"] == 4
    assert np.isfinite(report["headline"]["auroc"])
    assert 0.0 <= report["headline"]["auroc"] <= 1.0
    assert isinstance(report["verdict"], str) and len(report["verdict"]) > 0


def test_capture_rejects_edited_dataset_without_overwrite_and_untested_version(tmp_path: Path) -> None:
    backend = MockBackend(n_layer=4, n_embd=32, seed=5)
    out_dir = tmp_path / "cap_edit"
    prompts_v1 = [
        {"id": "a", "text": "alpha text", "group": "g0", "y": 1},
        {"id": "b", "text": "beta text", "group": "g1", "y": 0},
    ]
    capture(backend, prompts_v1, out_dir=out_dir, points=("resid",), at="last")

    # Editing labels or texts must raise ValueError unless overwrite=True
    prompts_v2 = [
        {"id": "a", "text": "alpha text", "group": "g0", "y": 0},
        {"id": "b", "text": "beta text", "group": "g1", "y": 1},
    ]
    with pytest.raises(ValueError, match="overwrite=True"):
        capture(backend, prompts_v2, out_dir=out_dir, points=("resid",), at="last")

    stale = out_dir / "reports" / "probe_y.json"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("{}", encoding="utf-8")
    rebuilt = capture(backend, prompts_v2, out_dir=out_dir, points=("resid",), at="last", overwrite=True)
    assert [r.labels["y"] for r in rebuilt.records] == [0, 1]
    # reports computed on the old labels must not survive the rebuild
    assert not stale.exists()

    # Untested llama-cpp-python version is refused unless allow_untested=True
    untested_info = ModelInfo(
        **{**backend.info.to_dict(), "backend_name": "llama_py", "llama_cpp_version": "0.3.16"}
    )

    class _UntestedProxy(MockBackend):
        @property
        def info(self) -> ModelInfo:
            return untested_info

    proxy = _UntestedProxy(n_layer=4, n_embd=32, seed=5)
    with pytest.raises(ValueError, match="allow_untested"):
        capture(proxy, prompts_v1, out_dir=tmp_path / "untested_fail")

    allowed = capture(
        proxy, prompts_v1, out_dir=tmp_path / "untested_ok", allow_untested=True
    )
    assert any("0.3.16" in w for w in allowed.manifest.warnings)


def test_umbra_capture_subpackage_does_not_collide_with_capture_run(tmp_path: Path) -> None:
    from umbra.capture import penumbra_kv

    assert callable(penumbra_kv.load)
    assert callable(umbra.capture_run)
    backend = MockBackend(n_layer=3, n_embd=16, seed=0)
    r = umbra.capture_run(
        backend,
        [{"id": "x0", "text": "hello world", "group": "g0", "y": 1}],
        out_dir=tmp_path / "no_collision",
        points=("resid",),
    )
    assert len(r) == 1
    from umbra.capture import penumbra_latent

    assert callable(penumbra_latent.import_all)
