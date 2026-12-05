"""Unit tests for ``umbra.measure.direction`` and GGUF v3 control vector export/reader."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from umbra.measure.direction import (
    GGUF_MAGIC,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    GGUF_VERSION,
    _read_gguf_string,
    _read_gguf_value,
    direction,
    export_cvec_gguf,
    extract_directions,
    read_cvec_gguf,
)
from umbra.store.run import Run
from umbra.store.schema import Record, RunManifest


def _make_planted_run(
    *,
    n_groups: int = 12,
    pairs_per_group: int = 4,
    n_layers: int = 5,
    dim: int = 32,
    signal_layers: tuple[int, ...] = (2, 3),
    signal_strength: float = 3.0,
    seed: int = 123,
    paired: bool = True,
    flat_2d: bool = False,
) -> tuple[Run, np.ndarray]:
    rng = np.random.default_rng(seed)
    true_dir = rng.normal(size=dim).astype(np.float64)
    true_dir = (true_dir / np.linalg.norm(true_dir)).astype(np.float32)

    records: list[Record] = []
    y: list[int] = []
    idx = 0
    for g in range(n_groups):
        for p in range(pairs_per_group):
            pid = f"g{g}_p{p}" if paired else None
            for lbl in (1, 0):
                records.append(
                    Record(
                        id=f"r_{idx:04d}",
                        group=f"g{g}",
                        text=f"Pair {p} in group {g}",
                        labels={"concept": bool(lbl)},
                        pair_id=pid,
                    )
                )
                y.append(lbl)
                idx += 1

    y_arr = np.array(y, dtype=np.int8)
    n = len(records)
    if flat_2d:
        X = rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float32)
        if signal_strength > 0:
            X[y_arr == 1] += signal_strength * true_dir
    else:
        X = rng.normal(0.0, 1.0, size=(n, n_layers, dim)).astype(np.float32)
        for l in signal_layers:
            X[y_arr == 1, l] += signal_strength * true_dir

    run = Run(
        records=records,
        tensors={"resid.last": X},
        manifest=RunManifest(
            run="planted_test",
            primary="resid.last",
            model={"name": "Qwen3-4B-Q4_K_M", "arch": "qwen3"},
        ),
    )
    return run, true_dir


def test_extract_directions_recovers_planted_signal():
    run, true_dir = _make_planted_run(signal_layers=(2, 3), signal_strength=5.0, seed=7)
    report, vectors = extract_directions(run, "concept", folds=6, boot=200, seed=0, normalize=True)

    assert report["what"] == "direction"
    assert report["dim"] == 32
    assert report["n_layers"] == 5
    assert report["groups"] == 12
    assert report["n_pos"] == 48
    assert report["n_neg"] == 48
    assert report["n_pairs"] == 48
    assert set(vectors.keys()) == {0, 1, 2, 3, 4}

    # Signal layers recover planted direction with cosine > 0.95 and near-perfect AUROC & paired_share
    for l in (2, 3):
        v = vectors[l]
        assert v.dtype == np.float32
        assert v.shape == (32,)
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)
        cos = float(np.dot(v.astype(np.float64), true_dir.astype(np.float64)))
        assert cos > 0.95
        row = report["by_layer"][l]
        assert row["auroc"] > 0.95
        assert row["ci"][0] > 0.85
        assert row["acc"] > 0.90
        assert row["paired_share"] is not None
        assert row["paired_share"] > 0.95

    # Noise layers stay near chance
    for l in (0, 1, 4):
        row = report["by_layer"][l]
        assert 0.25 <= row["auroc"] <= 0.75
        assert row["paired_share"] is not None

    assert report["best_layer"] in (2, 3)
    assert report["recommended_layers"] == [2, 3]


def test_extract_directions_unnormalized_and_pure_noise():
    run, true_dir = _make_planted_run(signal_layers=(1,), signal_strength=5.0, seed=19, paired=False)
    report, vectors = extract_directions(run, "concept", folds=6, boot=100, seed=0, normalize=False)

    assert report["by_layer"][1]["paired_share"] is None
    assert report["n_pairs"] is None
    raw_norm = float(np.linalg.norm(vectors[1]))
    assert raw_norm == pytest.approx(report["by_layer"][1]["norm"], rel=1e-5)
    assert raw_norm > 3.0
    cos = float(np.dot(vectors[1], true_dir) / (np.linalg.norm(vectors[1]) + 1e-12))
    assert cos > 0.95
    assert report["recommended_layers"] == [1]

    # Pure noise run -> no recommended layers
    noise_run, _ = _make_planted_run(signal_layers=(), signal_strength=0.0, seed=21, paired=False)
    noise_report, _ = extract_directions(noise_run, "concept", folds=6, boot=100, seed=0)
    assert noise_report["recommended_layers"] == []
    assert any("no layer passed" in w.lower() for w in noise_report["warnings"])


def test_extract_directions_2d_tensor():
    run, true_dir = _make_planted_run(flat_2d=True, signal_strength=5.0, seed=5)
    report, vectors = extract_directions(run, "concept", folds=6, boot=100, seed=0)

    assert report["n_layers"] == 1
    assert list(vectors.keys()) == [0]
    assert report["best_layer"] == 0
    assert report["recommended_layers"] == [0]
    cos = float(np.dot(vectors[0], true_dir))
    assert cos > 0.95


def _read_gguf_kv_wire_types(path: Path) -> dict[str, tuple[int, object]]:
    with open(path, "rb") as f:
        assert f.read(4) == GGUF_MAGIC
        _ver, _tc, kv_count = struct.unpack("<IQQ", f.read(20))
        out: dict[str, tuple[int, object]] = {}
        for _ in range(kv_count):
            k = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _read_gguf_value(f, vtype)
            out[k] = (vtype, val)
        return out


def test_cvec_gguf_binary_roundtrip_one_based_and_zero_based(tmp_path: Path):
    rng = np.random.default_rng(77)
    # Odd width (13 floats = 52 bytes) specifically tests alignment padding between tensors!
    dirs = {l: rng.normal(size=13).astype(np.float32) for l in range(6)}

    # 1. Default one_based=True with explicit model_hint and custom alignment=64 on sparse subset [2, 5]
    out1 = export_cvec_gguf(
        dirs,
        tmp_path / "steer_one_based.cvec.gguf",
        arch="qwen3",
        layers=[2, 5],
        one_based=True,
        model_hint="qwen3",
        alignment=64,
    )
    raw = out1.read_bytes()
    assert raw[:4] == GGUF_MAGIC
    version, tensor_count, kv_count = struct.unpack("<IQQ", raw[4:24])
    assert version == GGUF_VERSION == 3
    assert tensor_count == 2
    assert kv_count == 4  # architecture, model_hint, layer_count, alignment

    kv_wire = _read_gguf_kv_wire_types(out1)
    assert kv_wire["general.architecture"] == (GGUF_TYPE_STRING, "controlvector")
    assert kv_wire["controlvector.model_hint"] == (GGUF_TYPE_STRING, "qwen3")
    assert kv_wire["controlvector.layer_count"] == (GGUF_TYPE_INT32, 6)  # max([2, 5]) + 1 as INT32
    assert kv_wire["general.alignment"] == (GGUF_TYPE_UINT32, 64)

    meta1, tensors1 = read_cvec_gguf(out1)
    assert meta1["general.architecture"] == "controlvector"
    assert meta1["controlvector.model_hint"] == "qwen3"
    assert meta1["controlvector.layer_count"] == 6
    assert meta1["general.alignment"] == 64
    assert list(tensors1.keys()) == ["direction.3", "direction.6"]
    for l in (2, 5):
        arr = tensors1[f"direction.{l + 1}"]
        assert arr.dtype == np.float32
        assert arr.shape == (13,)
        assert np.array_equal(arr, dirs[l])

    # 2. one_based=False, sparse subset layers=[1, 4], empty model_hint falls back to arch, default alignment=32
    out0 = export_cvec_gguf(
        dirs,
        tmp_path / "steer_zero_based.cvec.gguf",
        arch="llama",
        layers=[1, 4],
        one_based=False,
        model_hint="",
    )
    kv_wire0 = _read_gguf_kv_wire_types(out0)
    assert kv_wire0["general.architecture"] == (GGUF_TYPE_STRING, "controlvector")
    assert kv_wire0["controlvector.model_hint"] == (GGUF_TYPE_STRING, "llama")
    assert kv_wire0["controlvector.layer_count"] == (GGUF_TYPE_INT32, 5)  # max([1, 4]) + 1 as INT32
    assert kv_wire0["general.alignment"] == (GGUF_TYPE_UINT32, 32)

    meta0, tensors0 = read_cvec_gguf(out0)
    assert meta0["general.architecture"] == "controlvector"
    assert meta0["controlvector.model_hint"] == "llama"
    assert meta0["controlvector.layer_count"] == 5
    assert meta0["general.alignment"] == 32
    assert list(tensors0.keys()) == ["direction.1", "direction.4"]
    assert np.array_equal(tensors0["direction.1"], dirs[1])
    assert np.array_equal(tensors0["direction.4"], dirs[4])

    # 3. Invalid alignments rejected per GGUF spec (must be >= 8 and a multiple of 8)
    for bad_align in (0, 1, 4, 12):
        with pytest.raises(ValueError, match="alignment"):
            export_cvec_gguf(dirs, tmp_path / f"bad_{bad_align}.gguf", alignment=bad_align)


def test_direction_convenience_wrapper_with_export(tmp_path: Path):
    run, _ = _make_planted_run(signal_layers=(2, 3), signal_strength=3.0, seed=31)
    out_file = tmp_path / "concept.cvec.gguf"

    report = direction(run, "concept", folds=6, boot=100, seed=0, export_path=out_file)
    assert report["what"] == "direction"
    assert "export" in report
    exp = report["export"]
    assert Path(exp["path"]) == out_file
    assert out_file.exists()
    assert exp["arch"] == "controlvector"
    assert exp["model_hint"] == "qwen3"
    # by default only what llama.cpp applies: the last measured layer (direction.5) is skipped
    assert exp["layer_count"] == 4
    assert exp["one_based"] is True
    assert exp["layers"] == [0, 1, 2, 3]
    assert exp["tensor_names"] == ["direction.1", "direction.2", "direction.3", "direction.4"]
    assert any("skipped measured layer(s) 4 (direction.5)" in w for w in exp["warnings"])
    assert exp["bytes"] == out_file.stat().st_size

    meta, tensors = read_cvec_gguf(out_file)
    assert meta["general.architecture"] == "controlvector"
    assert meta["controlvector.model_hint"] == "qwen3"
    assert meta["controlvector.layer_count"] == 4
    assert len(tensors) == 4


def test_extract_directions_outlier_channel_catches_raw_vs_zscored_divergence():
    run, _ = _make_planted_run(signal_layers=(2,), signal_strength=4.0, seed=41, paired=False)
    # Inject a massive-variance pure-noise outlier channel on layer 2 so raw mu_+ - mu_- is swamped
    rng = np.random.default_rng(999)
    X = run.tensor("resid.last").copy()
    X[:, 2, 0] = rng.normal(0.0, 300.0, size=len(run)).astype(np.float32)
    run.tensors["resid.last"] = X

    report, _ = extract_directions(run, "concept", folds=6, boot=100, seed=0)
    row2 = report["by_layer"][2]
    assert row2["auroc"] > 0.90  # z-scored DiffMeans ignores outlier variance
    assert row2["raw_auroc"] < 0.70  # raw exported direction is swamped by outlier channel
    assert abs(row2["auroc"] - row2["raw_auroc"]) > 0.10
    assert 2 not in report["recommended_layers"]
    joined_warnings = " | ".join(report["warnings"]).lower()
    assert "diverge" in joined_warnings
    assert "uncorrected" in joined_warnings


def test_direction_json_safe_with_numpy_scalar_labels():
    run, _ = _make_planted_run(signal_layers=(2,), signal_strength=4.0, seed=55, paired=False)
    for r in run.records:
        r.labels["concept"] = np.int64(1 if r.labels["concept"] else 0)

    report = direction(run, "concept", folds=6, boot=80, seed=0)
    serialized = json.dumps(report)
    assert isinstance(serialized, str)
    assert type(report["pos_value"]) is int
    assert type(report["neg_value"]) is int
    assert "raw_auroc" in report["by_layer"][0]
    assert "raw_ci" in report["by_layer"][0]
    assert any("uncorrected" in w.lower() for w in report["warnings"])


def test_read_cvec_gguf_rejects_invalid_files(tmp_path: Path):
    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="invalid GGUF magic"):
        read_cvec_gguf(bad_magic)

    bad_ver = tmp_path / "bad_ver.gguf"
    bad_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", 2, 0, 0))
    with pytest.raises(ValueError, match="unsupported GGUF version"):
        read_cvec_gguf(bad_ver)


def test_direction_layer_conventions_n_embd_and_boundary_guards(tmp_path: Path):
    # 1. layer_origin="layer_inp" (index 0 = embd, index l = l_out-(l-1))
    run, _ = _make_planted_run(n_layers=5, signal_layers=(2,), signal_strength=4.0, seed=61)
    run.manifest.layer_index_convention = "layer_inp"
    run.manifest.model["n_embd"] = 32
    run.manifest.model["n_layer"] = 4

    rep = direction(
        run,
        "concept",
        folds=6,
        boot=80,
        seed=0,
        layers=[1, 2, 3],
        export_path=tmp_path / "layer_inp.cvec.gguf",
    )
    assert rep["layer_index_convention"] == "layer_inp"
    assert rep["by_layer"][0]["measured_layer"] == 0
    assert rep["by_layer"][0]["applied_layer"] is None
    assert rep["by_layer"][0]["tensor_name"] is None
    assert rep["by_layer"][2]["measured_layer"] == 2
    assert rep["by_layer"][2]["applied_layer"] == 2
    assert rep["export"]["tensor_names"] == ["direction.1", "direction.2", "direction.3"]

    # 2. Reject direction.0 (index 0 under layer_inp / hf_hidden_states or one_based=False with layer 0)
    with pytest.raises(ValueError, match="direction\\.0"):
        direction(run, "concept", folds=6, boot=60, layers=[0], export_path=tmp_path / "bad0.cvec.gguf")
    with pytest.raises(ValueError, match="direction\\.0"):
        export_cvec_gguf({0: np.ones(32, dtype=np.float32)}, tmp_path / "bad_zero.cvec.gguf", one_based=False)

    # 3. Reject mismatched vector width vs n_embd (e.g. K/V vectors instead of residual stream)
    run_kv, _ = _make_planted_run(n_layers=4, dim=16, signal_layers=(2,), signal_strength=3.0, seed=62)
    run_kv.manifest.model["n_embd"] = 64
    with pytest.raises(ValueError, match="n_embd=64"):
        direction(run_kv, "concept", folds=6, boot=60, export_path=tmp_path / "kv_bad.cvec.gguf")

    # 4. Warn clearly when last layer (direction.{n_layer}) would be dropped by llama.cpp
    run_last, _ = _make_planted_run(n_layers=4, dim=32, signal_layers=(2,), signal_strength=3.0, seed=63)
    run_last.manifest.model["n_layer"] = 4
    with pytest.warns(UserWarning, match="dropped by llama\\.cpp"):
        rep_warn = direction(
            run_last,
            "concept",
            folds=6,
            boot=60,
            layers=[2, 3],
            export_path=tmp_path / "warn_last.cvec.gguf",
        )
    assert any("dropped by llama.cpp" in w for w in rep_warn["warnings"])
    assert any("dropped by llama.cpp" in w for w in rep_warn["export"]["warnings"])


@pytest.mark.parametrize("origin", ["layer_inp", "hf_hidden_states"])
def test_default_export_skips_layer_zero_for_input_conventions(tmp_path: Path, origin: str):
    """With no --layers, index 0 (embeddings) would be direction.0, which llama.cpp rejects: skip it."""
    run, _ = _make_planted_run(signal_layers=(2, 3), signal_strength=3.0, seed=31)
    run.manifest.layer_index_convention = origin
    with pytest.warns(UserWarning, match="skipped measured layer"):
        rep = direction(run, "concept", folds=6, boot=60, export_path=tmp_path / f"{origin}.cvec.gguf")
    names = rep["export"]["tensor_names"]
    assert "direction.0" not in names
    assert names[0] == "direction.1"
    _, tensors = read_cvec_gguf(tmp_path / f"{origin}.cvec.gguf")
    assert sorted(tensors) == sorted(names)


def test_direction_warns_when_no_layer_convention_is_recorded():
    run, _ = _make_planted_run(signal_layers=(2,), signal_strength=3.0, seed=5)
    run.manifest.layer_index_convention = None
    run.manifest.extra = {}
    rep, _ = extract_directions(run, "concept", folds=6, boot=60, seed=0)
    assert rep["layer_index_convention"] == "l_out"
    assert any("records no layer_index_convention" in w for w in rep["warnings"])
