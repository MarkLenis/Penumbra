"""End-to-end CLI tests for Umbra v2 commands (import, probe, score, erase, sensitivity, compare, direction, report)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from umbra.cli import main
from umbra.measure.direction import read_cvec_gguf
from umbra.measure import synthetic


def test_cli_import_and_full_v2_pipeline(tmp_path: Path):
    rng = np.random.default_rng(7)
    n_groups, per_group, n_layers, width = 10, 4, 4, 16
    n = n_groups * per_group
    X_a = rng.normal(0.0, 1.0, (n, n_layers, width)).astype(np.float32)
    w = rng.normal(0.0, 1.0, width).astype(np.float32)
    w /= np.linalg.norm(w)

    rows = []
    for i in range(n):
        g = f"g{i // per_group}"
        y = int(i % 2)
        if y == 1:
            X_a[i, 2] += 3.0 * w
            X_a[i, 3] += 3.0 * w
        rows.append({"id": f"r{i}", "group": g, "y": y, "text": f"sample prompt number {i}"})

    X_b = X_a + rng.normal(0.0, 0.25, X_a.shape).astype(np.float32)
    arr_a = tmp_path / "a.npz"
    arr_b = tmp_path / "b.npz"
    np.savez(arr_a, **{"resid.last": X_a})
    np.savez(arr_b, **{"resid.last": X_b})

    csv_path = tmp_path / "labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["id", "group", "y", "text"])
        wr.writeheader()
        wr.writerows(rows)

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"

    assert main(["import", str(arr_a), "--labels", str(csv_path), "--id-col", "id", "--group-col", "group",
                 "--text-col", "text", "--out", str(run_a)]) == 0
    assert main(["import", str(arr_b), "--labels", str(csv_path), "--id-col", "id", "--group-col", "group",
                 "--text-col", "text", "--out", str(run_b)]) == 0

    assert main(["probe", str(run_a), "--label", "y", "--preset", "quick", "--boot", "100", "--perms", "40"]) == 0
    probe_json = run_a / "reports" / "probe_y.json"
    probe_html = run_a / "reports" / "probe_y.html"
    assert probe_json.exists() and probe_html.exists()
    pdoc = json.loads(probe_json.read_text(encoding="utf-8"))
    assert pdoc["what"] == "probe" and pdoc["headline"]["status"] == "reads"
    assert "<svg" in probe_html.read_text(encoding="utf-8")

    assert main(["score", str(run_a), "--label", "y", "--folds", "5", "--boot", "80"]) == 0
    assert (run_a / "reports" / "score_y.html").exists()

    assert main(["erase", str(run_a), "--label", "y", "--method", "leace", "--reps", "2", "--boot", "80"]) == 0
    edoc = json.loads((run_a / "reports" / "erase_leace_y.json").read_text(encoding="utf-8"))
    assert edoc["what"] == "erase" and edoc["mask"]["mask"] == "leace"

    assert main(["erase", str(run_a), "--label", "y", "--method", "mean", "--reps", "2", "--boot", "80"]) == 0
    mdoc = json.loads((run_a / "reports" / "erase_mean_y.json").read_text(encoding="utf-8"))
    assert mdoc["what"] == "erase" and mdoc["mask"]["mask"] == "erase"

    assert main(["sensitivity", str(run_a), "--folds", "5", "--boot", "80"]) == 0
    assert (run_a / "reports" / "sensitivity.html").exists()

    assert main(["compare", str(run_a), str(run_b), "--label", "y", "--folds", "5", "--boot", "80"]) == 0
    cmp_files = list((run_a / "reports").glob("compare_*.json"))
    assert len(cmp_files) == 1
    cdoc = json.loads(cmp_files[0].read_text(encoding="utf-8"))
    assert cdoc["what"] == "compare" and cdoc["probe_transfer"] is not None

    cvec_path = tmp_path / "y.cvec.gguf"
    assert main(["direction", str(run_a), "--label", "y", "--export", str(cvec_path), "--arch", "qwen3",
                 "--folds", "5", "--boot", "80"]) == 0
    assert cvec_path.exists()
    meta, tensors = read_cvec_gguf(cvec_path)
    assert meta["general.architecture"] == "controlvector"
    assert meta["controlvector.model_hint"] == "qwen3"
    # direction.{n_layers} (measured at the last layer) is skipped by default: llama.cpp never applies it
    assert meta["controlvector.layer_count"] == n_layers - 1
    assert len(tensors) == n_layers - 1

    # Sparse subset export (--layers 1,3): layer_count must be max(selected) + 1 = 4 for llama.cpp
    sparse_cvec = tmp_path / "y_sparse.cvec.gguf"
    assert main(["direction", str(run_a), "--label", "y", "--export", str(sparse_cvec), "--arch", "qwen3",
                 "--layers", "1,3", "--folds", "5", "--boot", "80"]) == 0
    assert sparse_cvec.exists()
    smeta, stensors = read_cvec_gguf(sparse_cvec)
    assert smeta["general.architecture"] == "controlvector"
    assert smeta["controlvector.model_hint"] == "qwen3"
    assert smeta["controlvector.layer_count"] == 4
    assert list(stensors.keys()) == ["direction.2", "direction.4"]

    rerender = tmp_path / "rerender.html"
    assert main(["report", str(probe_json), "--out", str(rerender)]) == 0
    assert rerender.exists() and "<html" in rerender.read_text(encoding="utf-8").lower()


def test_cli_probe_reads_legacy_v1_run(tmp_path: Path):
    v1_run = tmp_path / "legacy_syn"
    assert main(["synthetic", "--out", str(v1_run), "--groups", "10", "--signal", "3.0"]) == 0
    assert main(["probe", str(v1_run), "--label", "secret", "--preset", "quick", "--boot", "100", "--perms", "40"]) == 0
    pdoc = json.loads((v1_run / "reports" / "probe_secret.json").read_text(encoding="utf-8"))
    assert pdoc["what"] == "probe"
    assert pdoc["headline"]["status"] == "reads"
    assert pdoc["headline"]["auroc"] > 0.9


def test_top_level_python_api_smoke():
    import umbra

    r = synthetic.make_run(n_groups=10, per_group=4, n_layers=4, width=16, signal=2.5, signal_layers=(2, 3), seed=0)
    card = umbra.probe(r, label="target", preset="quick", boot=100, perms=40)
    assert card["headline"]["status"] == "reads"
    html_page = umbra.render(card)
    assert "<!doctype html>" in html_page.lower()
