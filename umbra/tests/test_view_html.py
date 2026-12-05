"""Unit tests for ``umbra.view.html`` self-contained HTML5 report renderer."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

import umbra
from umbra.measure.compare import compare
from umbra.measure.direction import direction
from umbra.store.run import Run
from umbra.store.schema import Record, RunManifest
from umbra.view.html import render

XSS_PAYLOAD = "<img src=x onerror=alert(1)>"
SCRIPT_PAYLOAD = "<script>alert(2)</script>"


def _assert_safe_html(page: str) -> None:
    low = page.lower()
    assert page.startswith("<!doctype html>")
    assert "<script" not in low
    assert "http://" not in low
    assert "https://" not in low
    assert "<img src=x" not in page


def _sample_run(seed: int = 0, name: str = "demo_run") -> Run:
    rng = np.random.default_rng(seed)
    records = []
    n = 32
    y = np.zeros(n, dtype=np.int8)
    for i in range(n):
        lbl = i % 2
        y[i] = lbl
        records.append(
            Record(
                id=f"r{i:02d}",
                group=f"g{i // 4}",
                text=f"Sample prompt {i}",
                labels={"secret": bool(lbl)},
            )
        )
    X = rng.normal(0.0, 1.0, size=(n, 4, 16)).astype(np.float32)
    X[y == 1, 2, :4] += 2.5
    logits = rng.normal(0.0, 1.0, size=(n, 16)).astype(np.float32)
    return Run(
        records=records,
        tensors={"resid.last": X, "logits": logits},
        manifest=RunManifest(run=name, primary="resid.last", model={"name": "Qwen3-4B"}),
    )


def test_render_probe_with_svg_and_escaping():
    doc = {
        "what": "probe",
        "run": f"run-{XSS_PAYLOAD}",
        "model": {"name": "Qwen3-4B", "quant": "Q4_K_M"},
        "point": "resid.last",
        "label": f"secret-{XSS_PAYLOAD}",
        "task": "binary",
        "verdict": f"Strong linear signal detected {XSS_PAYLOAD} {SCRIPT_PAYLOAD}",
        "warnings": [f"Warning with {XSS_PAYLOAD}"],
        "headline": {
            "reader": "diff_means",
            "auroc": 0.962,
            "ci": [0.91, 0.99],
            "acc": 0.92,
            "paired_share": 0.95,
            "n_pos": 48,
            "n_neg": 48,
            "groups": 12,
            "folds": 6,
        },
        "controls": {
            "permutation": {"auroc": 0.502, "ci": [0.42, 0.58], "p_value": 0.002},
            "words": {"available": True, "auroc": 0.50, "ci": [0.50, 0.50], "why": "identical twin text"},
            "layer0": {"available": True, "auroc": 0.54, "ci": [0.46, 0.62]},
        },
        "best_layer": 2,
        "by_layer": [
            {"layer": 0, "auroc": 0.52, "ci": [0.44, 0.60], "acc": 0.51},
            {"layer": 1, "auroc": 0.74, "ci": [0.65, 0.83], "acc": 0.71},
            {"layer": 2, "auroc": 0.96, "ci": [0.91, 0.99], "acc": 0.92},
            {"layer": 3, "auroc": 0.88, "ci": [0.80, 0.94], "acc": 0.84},
        ],
        "readers": [
            {"reader": "diff_means", "linear": True, "auroc": 0.96, "ci": [0.91, 0.99], "acc": 0.92},
            {"reader": "logistic", "linear": True, "auroc": 0.97, "ci": [0.92, 1.00], "acc": 0.93},
            {"reader": "mlp", "linear": False, "auroc": 0.98, "ci": [0.94, 1.00], "acc": 0.95},
        ],
        "efficiency": [
            {"train_groups": 1, "train_records": 8, "auroc": 0.89, "min": 0.81, "splits": 8},
            {"train_groups": 4, "train_records": 32, "auroc": 0.96, "min": 0.92, "splits": 8},
        ],
        "erasure": {
            "mask": {"mask": "leace", "rank": 1, "ridge": 1e-5, "guarantee": "Cov(X_erased, Z) = 0"},
            "rows": [
                {"reader": "diff_means", "linear": True, "before": {"auroc": 0.96}, "after": {"auroc": 0.51}, "meaning": "does not read"},
                {"reader": "kernel_rbf", "linear": False, "before": {"auroc": 0.97}, "after": {"auroc": 0.88}, "meaning": "reads"},
            ],
        },
        "sensitivity": {
            "point": "resid.last",
            "seed_text": "canary",
            "n_records": 96,
            "planted": 48,
            "groups": 12,
            "features": 64,
            "smallest_read": 0.5,
            "reads_at": 0.7,
            "rows": [
                {"strength": 0.25, "auroc": 0.61, "ci": [0.51, 0.71], "reads": False},
                {"strength": 0.5, "auroc": 0.82, "ci": [0.74, 0.90], "reads": True},
            ],
        },
    }

    page = render(doc)
    _assert_safe_html(page)
    assert "&lt;img src=x onerror=alert(1)&gt;" in page
    assert "<svg" in page
    assert "Headline and controls" in page
    assert "Reader battery" in page
    assert "Sample efficiency curve" in page
    assert "Erasure residual" in page
    assert "Sensitivity check" in page

    # Also verify exact probe.py v0.2 layout (`baselines` + `permutation` + `headline.best_layer`)
    v2_probe_doc = {
        "what": "probe",
        "run": f"v2-{XSS_PAYLOAD}",
        "label": "secret",
        "point": "resid.last",
        "task": "binary",
        "n_records": 48,
        "groups": 8,
        "headline": {
            "auroc": 0.94,
            "ci": [0.88, 0.99],
            "acc": 0.90,
            "paired_share": None,
            "best_layer": 2,
            "status": "reads",
            "n_records": 48,
            "groups": 8,
            "folds": 4,
        },
        "by_layer": [
            {"layer": 0, "auroc": 0.51},
            {"layer": 1, "auroc": 0.72},
            {"layer": 2, "auroc": 0.94},
        ],
        "permutation": {"observed_max": 0.94, "null_mean": 0.55, "p_value": 0.005, "n_perm": 200},
        "baselines": {
            "text": {"available": True, "auroc": 0.53, "ci": [0.44, 0.62], "reader": "tf-idf logistic"},
            "layer0": {"available": True, "auroc": 0.51, "ci": [0.42, 0.60]},
        },
        "battery": [{"reader": "diff_means", "linear": True, "auroc": 0.94, "ci": [0.88, 0.99], "acc": 0.90}],
        "efficiency": [{"train_groups": 2, "auroc": 0.87, "min": 0.80, "max": 0.94, "splits": 10}],
        "warnings": [],
        "verdict": "Reads 'secret' at layer 2.",
    }
    page2 = render(v2_probe_doc)
    _assert_safe_html(page2)
    assert "<svg" in page2
    assert "Text baseline (words)" in page2
    assert "Layer-0 baseline" in page2
    assert "Permutation control" in page2
    assert "0.800–0.940" in page2

    # Verify nested_cv & best_layer_auroc note renders cleanly in headline
    v2_probe_doc["headline"]["nested_cv"] = True
    v2_probe_doc["headline"]["best_layer_auroc"] = 0.945
    page3 = render(v2_probe_doc)
    assert "nested CV" in page3
    assert "best layer 2 AUROC 0.945" in page3


def test_render_probe_from_live_output():
    run = _sample_run(seed=5, name=f"live-probe-{XSS_PAYLOAD}")
    card = umbra.probe(run, label="secret", preset="quick", folds=4, boot=80, perms=40, seed=0)
    page = render(card)
    _assert_safe_html(page)
    assert "<svg" in page
    assert "Permutation control" in page
    obs_best = card["permutation"]["obs_best"]
    assert np.isfinite(obs_best)
    # The Permutation control row must display the real numeric obs_best AUROC, never n/a
    m = re.search(r"<tr><td>Permutation control</td>(.*?)</tr>", page, flags=re.S)
    assert m is not None
    perm_row = m.group(1)
    assert f"{obs_best:.3f}" in perm_row
    assert "n/a" not in perm_row
    if card["headline"].get("nested_cv"):
        assert "nested CV" in page
        bl = card["headline"]["best_layer"]
        bla = card["headline"]["best_layer_auroc"]
        assert f"best layer {bl} AUROC {bla:.3f}" in page
    assert "Headline status" in page
    assert "OOF group bootstrap (no refit)" in page
    assert card["headline"]["status"] in page


def test_render_erase_highlights_linear_vs_nonlinear():
    doc = {
        "what": "erase",
        "run": f"run-{XSS_PAYLOAD}",
        "label": f"role-{XSS_PAYLOAD}",
        "point": "resid.last",
        "task": "binary",
        "n_records": 96,
        "groups": 12,
        "mask": {
            "mask": "leace",
            "ridge": 1e-5,
            "rank": 1,
            "guarantee": "exact linear concept erasure on training distribution",
        },
        "rows": [
            {
                "reader": "diff_means",
                "linear": True,
                "before": {"auroc": 0.98, "min": 0.95, "max": 1.0, "splits": 6},
                "after": {"auroc": 0.50, "min": 0.44, "max": 0.56, "splits": 6},
                "meaning": "does not read",
            },
            {
                "reader": "kernel_rbf",
                "linear": False,
                "before": {"auroc": 0.99, "min": 0.97, "max": 1.0, "splits": 6},
                "after": {"auroc": 0.89, "min": 0.84, "max": 0.93, "splits": 6},
                "meaning": "reads",
            },
        ],
        "static": {
            "reader": "diff_means fitted before erasure",
            "linear": True,
            "after": {"auroc": 0.51},
            "meaning": "does not read",
        },
        "words": {"available": True, "auroc": 0.5, "ci": [0.5, 0.5], "by_construction": True, "why": "twins"},
        "cost": {"seconds_per_record": 0.0005, "seconds": 0.42},
        "warnings": [],
        "verdict": f"After leace erasure, kernel_rbf still reads {XSS_PAYLOAD}.",
    }

    page = render(doc)
    _assert_safe_html(page)
    assert "Linear residual" in page
    assert "Non-linear residual" in page
    assert "Mask passport" in page
    assert "kernel_rbf" in page
    assert "&lt;img src=x onerror=alert(1)&gt;" in page


def test_render_compare_from_live_output():
    run_a = _sample_run(seed=1, name=f"q8-{XSS_PAYLOAD}")
    X_b = run_a.tensor("resid.last").copy()
    X_b[:, 2] += 0.4
    L_b = run_a.tensor("logits").copy()
    L_b[:, 0] += 0.8
    run_b = Run(
        records=list(run_a.records),
        tensors={"resid.last": X_b, "logits": L_b},
        manifest=RunManifest(run="q4_k_m", primary="resid.last"),
    )

    doc = compare(run_a, run_b, label="secret", folds=4, boot=50, seed=0)
    page = render(doc)
    _assert_safe_html(page)
    assert "<svg" in page
    assert "Representation drift by layer" in page
    assert "Probe transfer" in page
    assert "Logits agreement" in page
    assert "&lt;img src=x onerror=alert(1)&gt;" in page


def test_render_direction_from_live_output(tmp_path: Path):
    run = _sample_run(seed=2, name=f"dir-{XSS_PAYLOAD}")
    doc = direction(
        run,
        "secret",
        folds=4,
        boot=50,
        seed=0,
        export_path=tmp_path / "steer.cvec.gguf",
    )
    page = render(doc)
    _assert_safe_html(page)
    assert "<svg" in page
    assert "Control vector export" in page
    assert "Per-layer direction quality" in page
    assert "&lt;img src=x onerror=alert(1)&gt;" in page


def test_render_score_and_sensitivity():
    score_doc = {
        "what": "score",
        "run": f"scored-{XSS_PAYLOAD}",
        "point": "resid.last",
        "label": "secret",
        "reader": {"reader": "diff_means", "linear": True},
        "threshold": 0.0,
        "n_records": 2,
        "groups": 2,
        "flagged": 1,
        "flagged_rate": 0.5,
        "counts": {"flagged": 1, "clear": 1},
        "verdict": f"1 of 2 records flagged {XSS_PAYLOAD}",
        "records": [
            {"id": "m1", "group": "g0", "score": 2.34, "status": "flagged", "text": XSS_PAYLOAD},
            {"id": "m2", "group": "g1", "score": -1.12, "status": "clear", "text": "clean text"},
        ],
    }
    score_page = render(score_doc)
    _assert_safe_html(score_page)
    assert "Scored records" in score_page
    assert "&lt;img src=x onerror=alert(1)&gt;" in score_page

    sens_doc = {
        "what": "sensitivity",
        "run": f"sens-{XSS_PAYLOAD}",
        "point": "resid.last",
        "seed_text": "umbra-sensitivity",
        "n_records": 64,
        "planted": 32,
        "groups": 8,
        "features": 32,
        "smallest_read": 0.5,
        "reads_at": 0.70,
        "reader": "diff_means, folds by group",
        "how": f"Planted shift test {XSS_PAYLOAD}",
        "rows": [
            {"strength": 0.25, "auroc": 0.58, "ci": [0.47, 0.69], "reads": False},
            {"strength": 0.5, "auroc": 0.81, "ci": [0.71, 0.90], "reads": True},
            {"strength": 1.0, "auroc": 0.97, "ci": [0.92, 1.00], "reads": True},
        ],
        "warnings": [],
    }
    sens_page = render(sens_doc)
    _assert_safe_html(sens_page)
    assert "<svg" in sens_page
    assert "Smallest detected shift" in sens_page
    assert "&lt;img src=x onerror=alert(1)&gt;" in sens_page


def test_render_legacy_audit_delegation():
    legacy_audit = {
        "what": "audit",
        "stamp": "2026-12-01",
        "run": f"legacy-{XSS_PAYLOAD}",
        "model": "Qwen3-4B",
        "kind": "kv_line_mean",
        "pairs": {
            "A": {
                "label": "secret vs clean",
                "pairs": 20,
                "groups": 4,
                "held_out": {"auroc": 0.98, "ci": [0.94, 1.0], "paired": 0.95, "folds": 4},
                "efficiency": [{"train_groups": 1, "train_pairs": 5, "auroc": 0.91, "min": 0.85, "splits": 4}],
                "layers": [{"layer": 0, "auroc": 0.52, "train_groups": 3}],
            }
        },
        "decode": {"available": False, "why": "no lens"},
    }
    page = render(legacy_audit)
    _assert_safe_html(page)
    assert "Channel audit" in page
    assert "Umbra 0.1" in page
    assert "&lt;img src=x onerror=alert(1)&gt;" in page
