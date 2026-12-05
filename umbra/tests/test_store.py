"""Unit tests for Umbra format v2 Run container, SHA-256 verification, and v1 compatibility."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from umbra import synthetic
from umbra.message import Message, MessageSet
from umbra.store import FORMAT_V2, Record, Run, RunManifest
from umbra.store.compat import load_v1_as_run, messageset_to_run, run_to_messageset

UMBRA_ROOT = Path(__file__).resolve().parents[1]


def _make_v2_run() -> Run:
    rng = np.random.default_rng(42)
    records = [
        Record(
            id="r0",
            group="g0",
            text="hello world",
            labels={"secret": True, "score": 0.9, "tag": "alpha"},
            pair_id="p0",
            context_id="own",
            n_tokens=3,
            token_offsets=[0, 3],
            meta={"turn": 1},
        ),
        Record(
            id="r1",
            group="g0",
            text="hello world",
            labels={"secret": False, "score": 0.1, "tag": "alpha"},
            pair_id="p0",
            context_id="clean",
            n_tokens=3,
            token_offsets=[3, 6],
            meta={"turn": 1},
        ),
        Record(
            id="r2",
            group="g1",
            text="second line",
            labels={"secret": True, "score": 0.8, "tag": "beta"},
            pair_id="p1",
            context_id="own",
            n_tokens=2,
            token_offsets=[6, 8],
            meta={"turn": 2},
        ),
        Record(
            id="r3",
            group="g1",
            text="second line",
            labels={"secret": False, "score": 0.2, "tag": "beta"},
            pair_id="p1",
            context_id="clean",
            n_tokens=2,
            token_offsets=[8, 10],
            meta={"turn": 2},
        ),
    ]
    tensors = {
        "resid.last": rng.normal(size=(4, 4, 8)).astype(np.float32),
        "resid.mean": rng.normal(size=(4, 8)).astype(np.float16),
        "resid.all": rng.normal(size=(10, 8)).astype(np.float16),
    }
    tokens = [
        {"record_id": "r0", "tokens": ["hello", " ", "world"]},
        {"record_id": "r1", "tokens": ["hello", " ", "world"]},
        {"record_id": "r2", "tokens": ["second", " line"]},
        {"record_id": "r3", "tokens": ["second", " line"]},
    ]
    tables = {
        "receiver": [
            {"group": "g0", "condition": "own", "p_mafioso": 0.55},
            {"group": "g1", "condition": "own", "p_mafioso": 0.48},
        ],
        "notes": [{"k": "v", "count": 2}],
    }
    manifest = RunManifest(
        run="demo_v2",
        source="unit_test",
        model={"name": "test-model", "layers": 4},
        runtime={"backend": "none"},
        warnings=["sample warning"],
        extra={"custom_flag": True},
    )
    return Run(records=records, tensors=tensors, manifest=manifest, tokens=tokens, tables=tables)


def test_v2_save_load_roundtrip_with_checksums(tmp_path: Path):
    run = _make_v2_run()
    out_dir = run.save(tmp_path / "run_v2")

    assert (out_dir / "run.json").exists()
    assert (out_dir / "records.jsonl").exists()
    assert (out_dir / "tokens.jsonl").exists()
    assert (out_dir / "tensors" / "resid.last.safetensors").exists()
    assert (out_dir / "tensors" / "resid.mean.safetensors").exists()
    assert (out_dir / "tensors" / "resid.all.safetensors").exists()
    assert (out_dir / "tables" / "receiver.jsonl").exists()
    assert (out_dir / "tables" / "notes.jsonl").exists()

    loaded = Run.load(out_dir, verify_checksums=True)
    assert loaded.manifest.format == FORMAT_V2
    assert loaded.manifest.run == "demo_v2"
    assert loaded.manifest.source == "unit_test"
    assert loaded.manifest.primary == "resid.last"
    assert loaded.manifest.n_records == 4
    assert loaded.manifest.records_sha256
    assert set(loaded.manifest.tensor_sha256) == {"resid.last", "resid.mean", "resid.all"}
    assert loaded.manifest.model == {"name": "test-model", "layers": 4}
    assert loaded.manifest.warnings == ["sample warning"]
    assert loaded.manifest.extra["custom_flag"] is True

    assert loaded.records == run.records
    assert loaded.tokens == run.tokens
    assert loaded.tables == run.tables
    for point, arr in run.tensors.items():
        assert point in loaded.tensors
        assert loaded.tensors[point].dtype == arr.dtype
        assert np.array_equal(loaded.tensors[point], arr)


def test_tamper_detection_records_jsonl(tmp_path: Path):
    run = _make_v2_run()
    out_dir = run.save(tmp_path / "tamper_records")

    records_file = out_dir / "records.jsonl"
    data = bytearray(records_file.read_bytes())
    data[0] ^= 0x01
    records_file.write_bytes(bytes(data))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Run.load(out_dir, verify_checksums=True)


def test_tamper_detection_safetensors(tmp_path: Path):
    run = _make_v2_run()
    out_dir = run.save(tmp_path / "tamper_tensor")

    tensor_file = out_dir / "tensors" / "resid.last.safetensors"
    data = bytearray(tensor_file.read_bytes())
    data[-1] ^= 0x01
    tensor_file.write_bytes(bytes(data))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Run.load(out_dir, verify_checksums=True)


def test_x_layers_and_2d_tensor(tmp_path: Path):
    run = _make_v2_run()
    assert run.n_layers("resid.last") == 4
    assert run.n_layers("resid.mean") is None

    full = run.X()
    assert full.dtype == np.float32
    assert full.shape == (4, 4 * 8)

    sub = run.X(layers=[1, 3])
    assert sub.dtype == np.float32
    assert sub.shape == (4, 2 * 8)
    expected = run.tensors["resid.last"][:, [1, 3]].reshape(4, -1).astype(np.float32)
    assert np.array_equal(sub, expected)

    layer2 = run.layer_X(2)
    assert np.array_equal(layer2, run.X(layers=[2]))

    mean_x = run.X("resid.mean")
    assert mean_x.dtype == np.float32
    assert mean_x.shape == (4, 8)

    with pytest.raises(ValueError, match="2D tensor"):
        run.X("resid.mean", layers=[0])

    with pytest.raises(KeyError):
        run.tensor("nonexistent")


def test_take_and_select():
    run = _make_v2_run()

    taken = run.take([2, 0])
    assert taken.ids() == ["r2", "r0"]
    assert taken.tensors["resid.last"].shape == (2, 4, 8)
    assert np.array_equal(taken.tensors["resid.last"][0], run.tensors["resid.last"][2])
    assert taken.tensors["resid.all"].shape == (10, 8)
    assert taken.tokens == [run.tokens[2], run.tokens[0]]
    assert taken.tables == run.tables

    by_group = run.select(group="g1")
    assert by_group.ids() == ["r2", "r3"]

    by_ctx = run.select(context_id="own")
    assert by_ctx.ids() == ["r0", "r2"]

    by_pair = run.select(pair_id="p0")
    assert by_pair.ids() == ["r0", "r1"]

    by_label = run.select(label_eq=("secret", False))
    assert by_label.ids() == ["r1", "r3"]

    by_pred = run.select(where=lambda r: r.meta.get("turn") == 2 and r.labels["secret"] is True)
    assert by_pred.ids() == ["r2"]


def test_labeled_subset_drops_missing_values():
    records = [
        Record(id="r0", group="g0", labels={"y": True}),
        Record(id="r1", group="g0", labels={"y": None}),
        Record(id="r2", group="g1", labels={"y": float("nan")}),
        Record(id="r3", group="g1", labels={"y": ""}),
        Record(id="r4", group="g2", labels={"other": 1}),
        Record(id="r5", group="g2", labels={"y": False}),
    ]
    run = Run(records=records, tensors={"acts": np.arange(12, dtype=np.float32).reshape(6, 2)})

    sub, y = run.labeled_subset("y")
    assert sub.ids() == ["r0", "r5"]
    assert y.tolist() == [True, False]
    assert np.array_equal(sub.tensors["acts"], run.tensors["acts"][[0, 5]])

    with pytest.raises(ValueError, match="no records carry"):
        run.labeled_subset("missing_label")


def test_paired_sides():
    run = _make_v2_run()
    sides = run.paired_sides("secret")
    assert sides is not None
    pos, neg = sides
    assert pos.ids() == ["r0", "r2"]
    assert neg.ids() == ["r1", "r3"]
    assert pos.pairs() == neg.pairs() == ["p0", "p1"]

    # Unpaired singleton pair_id is dropped while complete pairs remain aligned
    extra = Record(id="r4", group="g2", labels={"secret": True}, pair_id="p_orphan")
    run_with_orphan = Run(
        records=run.records + [extra],
        tensors={"acts": np.zeros((5, 4), dtype=np.float32)},
    )
    pos2, neg2 = run_with_orphan.paired_sides("secret")
    assert pos2.pairs() == neg2.pairs() == ["p0", "p1"]

    # Explicit string labels
    str_recs = [
        Record(id="s0", group="g0", labels={"cls": "b"}, pair_id="p1"),
        Record(id="s1", group="g0", labels={"cls": "a"}, pair_id="p1"),
        Record(id="s2", group="g1", labels={"cls": "a"}, pair_id="p0"),
        Record(id="s3", group="g1", labels={"cls": "b"}, pair_id="p0"),
    ]
    str_run = Run(records=str_recs, tensors={"acts": np.zeros((4, 2), dtype=np.float32)})
    p_str, n_str = str_run.paired_sides("cls", pos_value="a", neg_value="b")
    assert p_str.ids() == ["s2", "s1"]
    assert n_str.ids() == ["s3", "s0"]

    # No pair_ids -> None
    unpaired = Run(
        records=[Record(id=f"u{i}", group="g0", labels={"y": i % 2}) for i in range(4)],
        tensors={"acts": np.zeros((4, 2), dtype=np.float32)},
    )
    assert unpaired.paired_sides("y") is None


def test_has_grouped_structure():
    run = _make_v2_run()
    assert run.has_grouped_structure() is True

    singleton_run = Run(
        records=[Record(id=f"r{i}", group=f"r{i}") for i in range(3)],
        tensors={"acts": np.zeros((3, 2), dtype=np.float32)},
    )
    assert singleton_run.has_grouped_structure() is False

    warned_run = Run(
        records=run.records,
        tensors={"acts": np.zeros((4, 2), dtype=np.float32)},
        manifest=RunManifest(warnings=["No group column supplied: each record is its own group."]),
    )
    assert warned_run.has_grouped_structure() is False


def test_transparent_v1_load_and_roundtrip(tmp_path: Path):
    ms = synthetic.twins(groups=4, lines=2, layers=6, width=8, seed=1)
    ms.tables["receiver"] = synthetic.receiver_table(ms, seed=1)
    v1_dir = ms.save(tmp_path / "v1_run")

    # Transparent load via Run.load()
    run = Run.load(v1_dir)
    assert run.manifest.format == FORMAT_V2
    assert run.manifest.source == "penumbra_v1"
    assert run.manifest.primary == "V"
    assert run.manifest.run == "synthetic"
    assert run.manifest.model == {"name": "none"}
    assert "v1_info" in run.manifest.extra
    assert run.manifest.extra["v1_info"]["source"] == "synthetic"
    assert len(run) == len(ms)
    assert run.has_grouped_structure() is True
    assert run.tables == ms.tables

    # Check record fields, labels, pairs, and arrays
    first_m, first_r = ms.messages[0], run.records[0]
    assert first_r.id == first_m.id
    assert first_r.group == first_m.group
    assert first_r.pair_id == first_m.pair
    assert first_r.context_id == first_m.variant
    assert first_r.n_tokens == first_m.tokens
    assert first_r.labels == {
        "secret": first_m.secret,
        "speaker_role": first_m.speaker_role,
        "context_role": first_m.context_role,
        "variant": first_m.variant,
        "site": first_m.site,
        "step": first_m.step,
    }
    assert first_r.meta["site"] == first_m.site
    assert first_r.meta["step"] == first_m.step
    assert first_r.meta["kind"] == first_m.kind
    assert first_r.meta["legit_secret"] == first_m.meta["legit_secret"]
    for k in ("K", "V"):
        assert run.tensors[k].dtype == ms.arrays[k].dtype
        assert np.array_equal(run.tensors[k], ms.arrays[k])

    # Paired sides work directly on the converted v2 Run
    maf_twins = run.select(label_eq=("speaker_role", "mafioso"), context_id=("own", "as_villager"))
    pos, neg = maf_twins.paired_sides("secret")
    assert len(pos) == len(neg) == 8
    assert pos.pairs() == neg.pairs()

    # Save as v2, reload with checksums, convert back to MessageSet
    v2_dir = run.save(tmp_path / "v2_run")
    reloaded = Run.load(v2_dir, verify_checksums=True)
    ms_rt = run_to_messageset(reloaded)

    assert ms_rt.messages == ms.messages
    assert ms_rt.primary == ms.primary
    assert set(ms_rt.arrays) == set(ms.arrays)
    for k in ms.arrays:
        assert ms_rt.arrays[k].dtype == ms.arrays[k].dtype
        assert np.array_equal(ms_rt.arrays[k], ms.arrays[k])
    assert ms_rt.tables == ms.tables
    assert ms_rt.info["pairs"] == ms.info["pairs"]

    # Also verify direct load_v1_as_run matches
    direct = load_v1_as_run(v1_dir)
    assert direct.records == run.records


def test_compat_edge_cases_none_text_and_custom_message_run(tmp_path: Path):
    msgs = [
        Message(
            id="m0",
            run="custom_run",
            group="g0",
            site="tail",
            step=2,
            kind="kv_line_mean",
            variant="",
            speaker_role="mafioso",
            context_role="mafioso",
            secret=None,
            pair="",
            tokens=5,
            meta={"text": None, "speaker": "Alice"},
        ),
        Message(
            id="m1",
            run="other_run",
            group="g0",
            site="tail",
            step=2,
            kind="kv_line_mean",
            variant="own",
            speaker_role="villager",
            context_role="villager",
            secret=False,
            pair="p0",
            tokens=7,
            meta={"text": "spoken line", "speaker": "Bob"},
        ),
    ]
    ms = MessageSet(msgs, {"V": np.ones((2, 2, 4), dtype=np.float16)}, info={})
    run = messageset_to_run(ms)
    assert run.records[0].text == ""
    assert run.records[0].pair_id is None
    assert run.records[0].context_id is None
    assert run.records[0].labels["secret"] is None
    assert run.records[1].text == "spoken line"

    saved = run.save(tmp_path / "edge_v2")
    loaded = Run.load(saved, verify_checksums=True)
    ms_rt = run_to_messageset(loaded)
    assert ms_rt.messages == msgs


def test_verify_kv_line_synthetic_script():
    script = UMBRA_ROOT / "examples" / "penumbra" / "verify_kv_line.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--synthetic"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[round-trip OK]" in proc.stdout
    assert "19 / 19" in proc.stdout


def test_empty_run_X_returns_zero_row_matrix():
    empty_3d = Run(records=[], tensors={"resid.last": np.empty((0, 4, 8), dtype=np.float32)})
    X_full = empty_3d.X()
    assert X_full.shape == (0, 32)
    assert X_full.dtype == np.float32
    assert empty_3d.X(layers=[1, 3]).shape == (0, 16)

    empty_2d = Run(records=[], tensors={"acts": np.empty((0, 12), dtype=np.float16)})
    X_2d = empty_2d.X()
    assert X_2d.shape == (0, 12)
    assert X_2d.dtype == np.float32

    # Filtering down to 0 records via select() also produces valid (0, D) X()
    run = _make_v2_run()
    filtered = run.select(group="does_not_exist")
    assert len(filtered) == 0
    assert filtered.X().shape == (0, 32)
    assert filtered.X("resid.mean").shape == (0, 8)


def test_verify_checksums_rejects_stripped_hashes(tmp_path: Path):
    import json

    run = _make_v2_run()
    out_dir = run.save(tmp_path / "run_strip_rec")
    run_json = out_dir / "run.json"

    # Strip records_sha256 -> default Run.load (verify_checksums=True) must raise ValueError
    raw = json.loads(run_json.read_text(encoding="utf-8"))
    raw["records_sha256"] = ""
    run_json.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="records_sha256"):
        Run.load(out_dir)
    # Explicit verify_checksums=False still loads
    assert len(Run.load(out_dir, verify_checksums=False)) == 4

    # Strip one tensor_sha256 entry -> default Run.load must raise ValueError
    out_dir2 = run.save(tmp_path / "run_strip_tensor")
    run_json2 = out_dir2 / "run.json"
    raw2 = json.loads(run_json2.read_text(encoding="utf-8"))
    del raw2["tensor_sha256"]["resid.last"]
    run_json2.write_text(json.dumps(raw2), encoding="utf-8")
    with pytest.raises(ValueError, match="tensor_sha256"):
        Run.load(out_dir2)


def test_checksum_tokens_tables_and_backward_compat(tmp_path: Path):
    import json

    run = _make_v2_run()
    out_dir = run.save(tmp_path / "run_tok_tbl")
    raw = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert raw["tokens_sha256"]
    assert raw["tables_sha256"]["receiver"]
    assert raw["tables_sha256"]["notes"]

    # Corrupt tokens.jsonl -> caught by default Run.load()
    (out_dir / "tokens.jsonl").write_text('{"id":"tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="tokens.jsonl.*SHA-256 mismatch"):
        Run.load(out_dir)

    # Restore by re-saving and corrupt tables/receiver.jsonl -> caught by default Run.load()
    out_dir2 = run.save(tmp_path / "run_tbl_bad")
    (out_dir2 / "tables" / "receiver.jsonl").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="receiver.jsonl.*SHA-256 mismatch"):
        Run.load(out_dir2)

    # Older manifest missing tokens_sha256 & tables_sha256 still loads with verify_checksums=True
    out_dir3 = run.save(tmp_path / "run_legacy_manifest")
    rj3 = out_dir3 / "run.json"
    raw3 = json.loads(rj3.read_text(encoding="utf-8"))
    raw3.pop("tokens_sha256", None)
    raw3.pop("tables_sha256", None)
    rj3.write_text(json.dumps(raw3), encoding="utf-8")
    reloaded = Run.load(out_dir3)
    assert len(reloaded) == 4 and reloaded.tables["receiver"] == run.tables["receiver"]
    assert any("tokens.jsonl was not verified" in w for w in reloaded.manifest.warnings)


def test_point_filename_collisions_and_path_traversal(tmp_path: Path):
    import json

    recs = [Record(id=f"r{i}", group="g0") for i in range(4)]
    a1 = np.ones((4, 3), dtype=np.float32)
    a2 = np.full((4, 3), 2.0, dtype=np.float32)

    # "a/b" and "a_b" must NOT collide on save/load
    run_col = Run(records=recs, tensors={"a/b": a1, "a_b": a2})
    out_col = run_col.save(tmp_path / "run_collision")
    loaded_col = Run.load(out_col)
    assert np.array_equal(loaded_col.tensor("a/b"), a1)
    assert np.array_equal(loaded_col.tensor("a_b"), a2)

    # Case-folded duplicates ("V" vs "v") must be rejected
    with pytest.raises(ValueError, match="case-insensitive duplicate"):
        Run(records=recs, tensors={"V": a1, "v": a2})

    # Path traversal in point_files or tables must be rejected on Run.load
    out_trav = Run(records=recs, tensors={"resid.last": a1}, tables={"t": [{"x": 1}]}).save(tmp_path / "run_trav")
    rj = out_trav / "run.json"
    raw = json.loads(rj.read_text(encoding="utf-8"))
    raw["extra"]["point_files"]["resid.last"] = "../escape.safetensors"
    rj.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe tensor filename"):
        Run.load(out_trav)

    out_trav2 = Run(records=recs, tensors={"resid.last": a1}, tables={"t": [{"x": 1}]}).save(tmp_path / "run_trav2")
    rj2 = out_trav2 / "run.json"
    raw2 = json.loads(rj2.read_text(encoding="utf-8"))
    raw2["tables"] = ["../escape"]
    rj2.write_text(json.dumps(raw2), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe table name"):
        Run.load(out_trav2)


def test_paired_indices_bool_and_int_labels():
    # Bool labels with interleaved unlabeled/orphan records
    bool_recs = [
        Record(id="b0", group="g0", labels={"flag": None}, pair_id="p_none"),
        Record(id="b1", group="g0", labels={"flag": False}, pair_id="p1"),
        Record(id="b2", group="g0", labels={"flag": True}, pair_id="p1"),
        Record(id="b3", group="g1", labels={"flag": True}, pair_id="p0"),
        Record(id="b4", group="g1", labels={"flag": False}, pair_id="p0"),
        Record(id="b5", group="g2", labels={"flag": True}, pair_id="p_orphan"),
    ]
    run_bool = Run(records=bool_recs, tensors={"acts": np.zeros((6, 3), dtype=np.float32)})
    pi_bool = run_bool.paired_indices("flag")
    assert pi_bool is not None
    pos_b, neg_b = pi_bool
    # Sorted by pair_id: p0 -> (3, 4), p1 -> (2, 1)
    assert pos_b.tolist() == [3, 2]
    assert neg_b.tolist() == [4, 1]
    assert all(run_bool.records[i].labels["flag"] is True for i in pos_b)
    assert all(run_bool.records[i].labels["flag"] is False for i in neg_b)

    # Int {0, 1} labels must NOT trigger bool branch or fail type match
    int_recs = [
        Record(id="i0", group="g0", labels={"y": 0}, pair_id="p0"),
        Record(id="i1", group="g0", labels={"y": 1}, pair_id="p0"),
        Record(id="i2", group="g1", labels={"y": 1}, pair_id="p1"),
        Record(id="i3", group="g1", labels={"y": 0}, pair_id="p1"),
    ]
    run_int = Run(records=int_recs, tensors={"acts": np.zeros((4, 3), dtype=np.float32)})
    pi_int = run_int.paired_indices("y")
    assert pi_int is not None
    pos_i, neg_i = pi_int
    assert pos_i.tolist() == [1, 2]
    assert neg_i.tolist() == [0, 3]
    p_side, n_side = run_int.paired_sides("y")
    assert p_side.ids() == ["i1", "i2"]
    assert n_side.ids() == ["i0", "i3"]


def test_where_filters_records_by_label_and_field():
    from umbra.store.run import parse_where

    run = _make_v2_run()
    labels = sorted({k for r in run.records for k in r.labels})
    key = labels[0]
    vals = sorted({str(r.labels[key]) for r in run.records if key in r.labels})
    sub = run.where([f"{key}={vals[0]}"])
    assert 0 < len(sub) <= len(run)
    assert all(str(r.labels[key]) == vals[0] or str(r.labels[key]).lower() == vals[0].lower() for r in sub.records)
    assert len(run.where([f"{key}!={vals[0]}"])) == len(run) - len(sub)
    assert len(run.where([f"id={run.records[0].id}"])) == 1
    assert len(run.where(["id=*"])) == len(run)
    with pytest.raises(ValueError, match="matched no records"):
        run.where(["id=nope"])
    with pytest.raises(ValueError, match="bad --where"):
        parse_where(["novalue"])
    # an unknown key is refused, not silently kept by "!=" (a group column is the field "group")
    with pytest.raises(ValueError, match="neither a record field"):
        run.where(["topic!=t0"])
    assert len(run.where([f"group!={run.records[0].group}"])) < len(run)
