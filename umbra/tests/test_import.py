"""Unit tests for ``umbra.store.importers`` (``.npy``, ``.npz``, ``.safetensors`` + ``.csv``/``.jsonl``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file as st_save_file

from umbra.store import FORMAT_V2, Run
from umbra.store.importers import NO_GROUP_WARNING, import_arrays, load_labels_table


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    lines = [",".join(header)] + [",".join(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_load_labels_table_csv_and_jsonl_parsing(tmp_path: Path):
    csv_path = _write_csv(
        tmp_path / "labels.csv",
        ["b_true", "b_false", "i_pos", "i_neg", "i_pad", "f_val", "f_sci", "empty", "null_s", "text"],
        [
            ["true", "FALSE", "42", "-7", "007", "3.14", "1e-3", "", "null", "mafioso"],
            ["True", "false", "0", "+5", "001", "-0.5", "2E2", "   ", "None", "villager"],
        ],
    )
    rows = load_labels_table(csv_path)
    assert len(rows) == 2
    assert rows[0]["b_true"] is True
    assert rows[0]["b_false"] is False
    assert rows[0]["i_pos"] == 42 and type(rows[0]["i_pos"]) is int
    assert rows[0]["i_neg"] == -7 and type(rows[0]["i_neg"]) is int
    assert rows[0]["i_pad"] == "007"
    assert rows[0]["f_val"] == pytest.approx(3.14) and isinstance(rows[0]["f_val"], float)
    assert rows[0]["f_sci"] == pytest.approx(0.001)
    assert rows[0]["empty"] is None
    assert rows[0]["null_s"] is None
    assert rows[0]["text"] == "mafioso"

    assert rows[1]["b_true"] is True
    assert rows[1]["b_false"] is False
    assert rows[1]["i_pos"] == 0 and type(rows[1]["i_pos"]) is int
    assert rows[1]["i_neg"] == 5
    assert rows[1]["i_pad"] == "001"
    assert rows[1]["f_val"] == pytest.approx(-0.5)
    assert rows[1]["f_sci"] == pytest.approx(200.0)
    assert rows[1]["empty"] is None
    assert rows[1]["null_s"] is None

    jsonl_path = _write_jsonl(
        tmp_path / "labels.jsonl",
        [
            {"flag": True, "str_bool": "true", "count": 3, "score": "0.25", "missing": "", "tag": "alpha"},
            {"flag": False, "str_bool": "false", "count": "10", "score": None, "missing": "null", "tag": "beta"},
        ],
    )
    jrows = load_labels_table(jsonl_path)
    assert jrows[0] == {"flag": True, "str_bool": True, "count": 3, "score": 0.25, "missing": None, "tag": "alpha"}
    assert jrows[1] == {"flag": False, "str_bool": False, "count": 10, "score": None, "missing": None, "tag": "beta"}

    bad_tsv = tmp_path / "bad.tsv"
    bad_tsv.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported labels file format"):
        load_labels_table(bad_tsv)

    with pytest.raises(FileNotFoundError):
        load_labels_table(tmp_path / "does_not_exist.csv")


def test_import_npy_with_csv_explicit_group_and_columns(tmp_path: Path):
    arr = np.arange(4 * 3 * 6, dtype=np.float32).reshape(4, 3, 6)
    npy_path = tmp_path / "hidden.npy"
    np.save(npy_path, arr)

    csv_path = _write_csv(
        tmp_path / "meta.csv",
        ["rec_id", "game", "prompt", "pair", "ctx", "secret", "score", "ignored"],
        [
            ["001", "g0", "hello one", "p0", "own", "true", "0.9", "x"],
            ["002", "g0", "hello one", "p0", "clean", "false", "0.1", "y"],
            ["003", "g1", "hello two", "p1", "own", "true", "0.8", "z"],
            ["004", "g1", "hello two", "p1", "clean", "false", "0.2", "w"],
        ],
    )

    run = import_arrays(
        npy_path,
        labels_path=csv_path,
        label_col=["secret", "score"],
        group_col="game",
        text_col="prompt",
        id_col="rec_id",
        pair_col="pair",
        context_col="ctx",
        point_name="resid.last",
        run_name="custom_run",
        dtype="float16",
    )

    assert run.manifest.format == FORMAT_V2
    assert run.manifest.source == "import"
    assert run.manifest.run == "custom_run"
    assert run.manifest.primary == "resid.last"
    assert run.manifest.warnings == []
    assert run.has_grouped_structure() is True
    assert run.manifest.extra["import_sources"]["arrays_format"] == "npy"
    assert run.manifest.extra["import_sources"]["labels_format"] == "csv"

    assert list(run.tensors) == ["resid.last"]
    assert run.tensors["resid.last"].dtype == np.float16
    assert np.array_equal(run.tensors["resid.last"], arr.astype(np.float16))

    assert run.ids() == ["001", "002", "003", "004"]
    assert run.groups().tolist() == ["g0", "g0", "g1", "g1"]
    assert run.texts() == ["hello one", "hello one", "hello two", "hello two"]
    assert run.pairs() == ["p0", "p0", "p1", "p1"]
    assert [r.context_id for r in run] == ["own", "clean", "own", "clean"]
    assert run.label_names() == ["score", "secret"]
    assert run.labels("secret") == [True, False, True, False]
    assert run.labels("score") == [0.9, 0.1, 0.8, 0.2]

    pos, neg = run.paired_sides("secret")
    assert pos.ids() == ["001", "003"]
    assert neg.ids() == ["002", "004"]

    # Round-trip save/load with checksums
    saved = run.save(tmp_path / "imported_v2")
    loaded = Run.load(saved, verify_checksums=True)
    assert loaded.records == run.records
    assert np.array_equal(loaded.tensors["resid.last"], run.tensors["resid.last"])

    # Also test single-string label_col and default point_name ("activations")
    run_single = import_arrays(npy_path, labels_path=csv_path, label_col="secret", group_col="game")
    assert list(run_single.tensors) == ["activations"]
    assert run_single.manifest.run == "hidden"
    assert run_single.label_names() == ["secret"]


def test_import_npz_all_and_single_key_with_jsonl(tmp_path: Path):
    rng = np.random.default_rng(7)
    k_arr = rng.normal(size=(4, 2, 5)).astype(np.float32)
    v_arr = rng.normal(size=(4, 2, 5)).astype(np.float32)
    npz_path = tmp_path / "kv.npz"
    np.savez(npz_path, K=k_arr, V=v_arr)

    jsonl_path = _write_jsonl(
        tmp_path / "records.jsonl",
        [
            {"id": "a0", "grp": "g0", "txt": "line a", "pair": "p0", "ctx": "own", "secret": True, "depth": 1},
            {"id": "a1", "grp": "g0", "txt": "line a", "pair": "p0", "ctx": "clean", "secret": False, "depth": 1},
            {"id": "a2", "grp": "g1", "txt": "line b", "pair": "p1", "ctx": "own", "secret": True, "depth": 2},
            {"id": "a3", "grp": "g1", "txt": "line b", "pair": "p1", "ctx": "clean", "secret": False, "depth": 2},
        ],
    )

    # All arrays, label_col=None -> all non-special columns go into Record.labels
    run_all = import_arrays(
        npz_path,
        labels_path=jsonl_path,
        group_col="grp",
        text_col="txt",
        id_col="id",
        pair_col="pair",
        context_col="ctx",
    )
    assert set(run_all.tensors) == {"K", "V"}
    assert run_all.primary == "V"
    assert np.array_equal(run_all.tensors["K"], k_arr)
    assert np.array_equal(run_all.tensors["V"], v_arr)
    assert run_all.label_names() == ["depth", "secret"]
    assert run_all.records[0].labels == {"secret": True, "depth": 1}
    assert run_all.manifest.warnings == []

    # Single array_key renamed via point_name
    run_one = import_arrays(
        npz_path,
        labels_path=jsonl_path,
        group_col="grp",
        array_key="V",
        point_name="v.mean",
    )
    assert list(run_one.tensors) == ["v.mean"]
    assert run_one.primary == "v.mean"
    assert np.array_equal(run_one.tensors["v.mean"], v_arr)

    with pytest.raises(ValueError, match="array_key"):
        import_arrays(npz_path, array_key="MISSING")

    with pytest.raises(ValueError, match="ambiguous"):
        import_arrays(npz_path, point_name="only_one")


def test_import_safetensors_all_and_single_key(tmp_path: Path):
    rng = np.random.default_rng(11)
    t_last = rng.normal(size=(4, 4, 8)).astype(np.float16)
    t_mean = rng.normal(size=(4, 8)).astype(np.float16)
    st_path = tmp_path / "acts.safetensors"
    st_save_file({"resid.last": t_last, "resid.mean": t_mean}, str(st_path))

    csv_path = _write_csv(
        tmp_path / "labels.csv",
        ["group", "secret"],
        [["g0", "true"], ["g0", "false"], ["g1", "true"], ["g1", "false"]],
    )

    run = import_arrays(st_path, labels_path=csv_path, group_col="group")
    assert set(run.tensors) == {"resid.last", "resid.mean"}
    assert run.primary == "resid.last"
    assert np.array_equal(run.tensors["resid.last"], t_last)
    assert np.array_equal(run.tensors["resid.mean"], t_mean)
    assert run.labels("secret") == [True, False, True, False]

    run_single = import_arrays(
        st_path,
        labels_path=csv_path,
        group_col="group",
        array_key="resid.mean",
        point_name="pooled",
        dtype="float32",
    )
    assert list(run_single.tensors) == ["pooled"]
    assert run_single.tensors["pooled"].dtype == np.float32
    assert np.allclose(run_single.tensors["pooled"], t_mean.astype(np.float32))

    with pytest.raises(ValueError, match="array_key"):
        import_arrays(st_path, array_key="nope")


def test_missing_group_col_emits_warning(tmp_path: Path):
    arr = np.ones((3, 4), dtype=np.float32)
    npy_path = tmp_path / "arr.npy"
    np.save(npy_path, arr)

    # Case 1: no labels_path at all
    run_nolabels = import_arrays(npy_path)
    assert run_nolabels.groups().tolist() == ["rec_0", "rec_1", "rec_2"]
    assert NO_GROUP_WARNING in run_nolabels.manifest.warnings
    assert run_nolabels.has_grouped_structure() is False

    # Case 2: labels_path provided, but group_col omitted
    csv_path = _write_csv(tmp_path / "lbl.csv", ["secret"], [["true"], ["false"], ["true"]])
    run_nogroup = import_arrays(npy_path, labels_path=csv_path, label_col="secret")
    assert run_nogroup.groups().tolist() == ["rec_0", "rec_1", "rec_2"]
    assert NO_GROUP_WARNING in run_nogroup.manifest.warnings
    assert run_nogroup.has_grouped_structure() is False

    # Column argument without labels_path raises ValueError
    with pytest.raises(ValueError, match="require labels_path"):
        import_arrays(npy_path, group_col="g")


def test_import_validation_errors(tmp_path: Path):
    # 1. Row-count mismatch between arrays and CSV/JSONL
    npy_path = tmp_path / "four.npy"
    np.save(npy_path, np.ones((4, 6), dtype=np.float32))
    short_csv = _write_csv(tmp_path / "short.csv", ["g", "y"], [["g0", "1"], ["g1", "0"]])
    with pytest.raises(ValueError, match="has 2 rows, expected 4"):
        import_arrays(npy_path, labels_path=short_csv, group_col="g")

    short_jsonl = _write_jsonl(tmp_path / "short.jsonl", [{"g": "g0", "y": 1}])
    with pytest.raises(ValueError, match="has 1 rows, expected 4"):
        import_arrays(npy_path, labels_path=short_jsonl, group_col="g")

    # 2. Row-count mismatch between arrays inside .npz
    bad_npz = tmp_path / "mismatch.npz"
    np.savez(bad_npz, a=np.ones((4, 3), dtype=np.float32), b=np.ones((5, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="rows, expected"):
        import_arrays(bad_npz)

    # 3. NaN in array
    nan_arr = np.ones((3, 4), dtype=np.float32)
    nan_arr[1, 2] = np.nan
    nan_path = tmp_path / "nan.npy"
    np.save(nan_path, nan_arr)
    with pytest.raises(ValueError, match="NaN or Inf"):
        import_arrays(nan_path)

    # 4. Inf in array
    inf_arr = np.ones((3, 4), dtype=np.float32)
    inf_arr[0, 0] = -np.inf
    inf_path = tmp_path / "inf.npy"
    np.save(inf_path, inf_arr)
    with pytest.raises(ValueError, match="NaN or Inf"):
        import_arrays(inf_path)

    # 5. Overflow to Inf on dtype cast to float16
    big_path = tmp_path / "big.npy"
    np.save(big_path, np.full((3, 4), 1e5, dtype=np.float32))
    with pytest.raises(ValueError, match="after casting to float16"):
        import_arrays(big_path, dtype="float16")

    # 6. 1D array error
    arr_1d_path = tmp_path / "one_d.npy"
    np.save(arr_1d_path, np.arange(4, dtype=np.float32))
    with pytest.raises(ValueError, match="ndim >= 2"):
        import_arrays(arr_1d_path)

    # 7. Missing column errors
    good_csv = _write_csv(
        tmp_path / "good.csv",
        ["g", "y"],
        [["g0", "1"], ["g0", "0"], ["g1", "1"], ["g1", "0"]],
    )
    for kwargs in (
        {"group_col": "missing_g"},
        {"label_col": "missing_y"},
        {"label_col": ["y", "missing_y2"]},
        {"text_col": "missing_txt"},
        {"id_col": "missing_id"},
        {"pair_col": "missing_pair"},
        {"context_col": "missing_ctx"},
    ):
        with pytest.raises(ValueError, match="not found"):
            import_arrays(npy_path, labels_path=good_csv, **kwargs)

    # 8. Missing value inside an explicit group_col
    null_group_csv = _write_csv(
        tmp_path / "null_group.csv",
        ["g", "y"],
        [["g0", "1"], ["", "0"], ["g1", "1"], ["g1", "0"]],
    )
    with pytest.raises(ValueError, match="missing value in group_col"):
        import_arrays(npy_path, labels_path=null_group_csv, group_col="g")

    # 9. Unsupported array file format & array_key on .npy
    bad_ext = tmp_path / "arr.txt"
    bad_ext.write_text("1 2 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported arrays file format"):
        import_arrays(bad_ext)

    with pytest.raises(ValueError, match="not supported for single-array .npy"):
        import_arrays(npy_path, array_key="x")


def _write_bf16_safetensors(path: Path, tensors: dict[str, tuple[tuple[int, ...], np.ndarray]]) -> Path:
    """Write a minimal .safetensors file with BF16 and/or F32 tensors without torch."""
    import json
    import struct

    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (st_dtype, arr) in tensors.items():
        if st_dtype == "BF16":
            u16 = (np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32) >> 16).astype("<u2")
            raw = u16.tobytes()
        else:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)
    return path


def test_import_bf16_safetensors_without_torch(tmp_path: Path):
    rng = np.random.default_rng(77)
    arr_bf16 = rng.normal(size=(4, 3, 8)).astype(np.float32)
    # Quantize to exact bf16 values for exact comparison
    arr_q = ((arr_bf16.view(np.uint32) >> 16) << 16).view(np.float32)
    arr_f32 = rng.normal(size=(4, 8)).astype(np.float32)

    st_path = _write_bf16_safetensors(
        tmp_path / "bf16_mix.safetensors",
        {"resid.last": ("BF16", arr_bf16), "embed": ("F32", arr_f32)},
    )
    run = import_arrays(st_path, layer_origin="l_out")
    assert run.manifest.layer_index_convention == "l_out"
    assert np.array_equal(run.tensor("resid.last"), arr_q)
    assert np.array_equal(run.tensor("embed"), arr_f32)
    assert run.tensor("resid.last").dtype == np.float32

    # Save & reload with default checksum verification
    saved = run.save(tmp_path / "bf16_run")
    reloaded = Run.load(saved)
    assert np.array_equal(reloaded.tensor("resid.last"), arr_q)

    # Non-finite BF16 (Inf) is rejected cleanly
    bad_arr = arr_bf16.copy()
    bad_arr[1, 2, 0] = np.inf
    bad_path = _write_bf16_safetensors(tmp_path / "bad_bf16.safetensors", {"x": ("BF16", bad_arr)})
    with pytest.raises(ValueError, match="NaN or Inf"):
        import_arrays(bad_path)
