"""End-to-end tests for Track B CLI commands and HTML report renderers on MockBackend."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from umbra import cli
from umbra.measure.direction import export_cvec_gguf
from umbra.store import Run


def test_cli_doctor_and_points_mock(tmp_path: Path):
    doc_out = tmp_path / "doctor.json"
    cli.main(["doctor", "mock", "--out", str(doc_out)])
    assert doc_out.is_file()
    assert doc_out.with_suffix(".html").is_file()
    doc = json.loads(doc_out.read_text(encoding="utf-8"))
    assert doc["ok"] is True
    assert len(doc["checks"]) == 6
    html_text = doc_out.with_suffix(".html").read_text(encoding="utf-8")
    assert "Runtime self-check (doctor)" in html_text
    assert "PASS" in html_text

    pts_out = tmp_path / "points.json"
    cli.main(["points", "mock", "--out", str(pts_out)])
    pts = json.loads(pts_out.read_text(encoding="utf-8"))
    assert pts["supported"] is True
    assert any(p["name"] == "resid" for p in pts["points"])


def test_cli_capture_then_probe_and_direction_then_steer_mock(tmp_path: Path):
    csv_path = tmp_path / "prompts.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "y", "topic"])
        for g in range(6):
            w.writerow([f"p{g}", f"positive alpha signal topic {g}", 1, f"g{g}"])
            w.writerow([f"n{g}", f"negative omega baseline topic {g}", 0, f"g{g}"])

    run_dir = tmp_path / "run_mock"
    cli.main(["capture", "mock", "--prompts", str(csv_path), "--out", str(run_dir), "--points", "resid,v", "--at", "last", "--label", "y", "--group", "topic"])
    run = Run.load(run_dir, verify_checksums=True)
    assert len(run) == 12
    assert "resid.last" in run.manifest.points

    cvec_path = tmp_path / "y.cvec.gguf"
    cli.main(["direction", str(run_dir), "--label", "y", "--export", str(cvec_path), "--folds", "3", "--boot", "20"])
    assert cvec_path.is_file()

    steer_out = tmp_path / "steer.json"
    cli.main(["steer", "mock", "--cvec", str(cvec_path), "--prompts", "Hello world", "--strength", "0,2", "--max-tokens", "4", "--out", str(steer_out)])
    assert steer_out.is_file()
    assert steer_out.with_suffix(".html").is_file()
    sdoc = json.loads(steer_out.read_text(encoding="utf-8"))
    assert sdoc["kind"] == "steer"
    assert len(sdoc["by_strength"]) == 2
    assert "Steering &amp; side-effect report" in steer_out.with_suffix(".html").read_text(encoding="utf-8")


def test_cli_lens_kv_and_contrast_mock(tmp_path: Path):
    lens_out = tmp_path / "lens.json"
    cli.main(["lens", "mock", "The capital of France is", "--token", "-1", "--top-k", "3", "--out", str(lens_out)])
    assert lens_out.with_suffix(".html").is_file()
    assert "Lazy logit lens report" in lens_out.with_suffix(".html").read_text(encoding="utf-8")

    kv_out = tmp_path / "kv.json"
    cli.main(["kv", "mock", "The capital of France is Paris", "--out", str(kv_out)])
    assert kv_out.with_suffix(".html").is_file()
    assert "KV cache summary" in kv_out.with_suffix(".html").read_text(encoding="utf-8")

    contrast_out = tmp_path / "contrast.json"
    cli.main([
        "contrast",
        "mock",
        "--text", "the weather looks calm today",
        "--context-a", "Context alpha report:",
        "--context-b", "Context beta report:",
        "--suffix", "Therefore",
        "--transplant",
        "--out", str(contrast_out),
    ])
    assert contrast_out.with_suffix(".html").is_file()
    cdoc = json.loads(contrast_out.read_text(encoding="utf-8"))
    assert cdoc["kind"] == "contrast"
    assert "transplant" in cdoc
    assert "Context contrast &amp; KV report" in contrast_out.with_suffix(".html").read_text(encoding="utf-8")
