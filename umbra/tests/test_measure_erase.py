"""Unit tests for umbra.measure.erase: exact LEACE covariance zeroing, MeanErase, and erase_report."""

from __future__ import annotations

import numpy as np
import pytest

from umbra.measure import erase
from umbra.measure.synthetic import make_run


def _max_abs_cov(X: np.ndarray, Z: np.ndarray) -> float:
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    Zc = Z.astype(np.float64) - Z.astype(np.float64).mean(axis=0, keepdims=True)
    cov = (Xc.T @ Zc) / len(X)
    return float(np.max(np.abs(cov)))


@pytest.mark.parametrize("ridge", [0.0, 1e-5])
def test_leace_exact_zero_covariance_binary_and_high_dim(ridge: float):
    rng = np.random.default_rng(0)
    # Standard regime: D < N
    X = rng.normal(size=(120, 32))
    y = rng.integers(0, 2, size=120)
    X[y == 1] += 2.5 * rng.normal(size=(1, 32))

    le = erase.LEACE(ridge=ridge).fit(X, y)
    assert le.rank_ == 1
    Xe = le.transform(X)
    assert Xe.dtype == np.float32
    assert _max_abs_cov(Xe, y[:, None]) < 1e-6

    # Convenience fit_sides matches fit
    le_sides = erase.LEACE(ridge=ridge).fit_sides(X[y == 1], X[y == 0])
    Xe_sides = le_sides.transform(X)
    assert _max_abs_cov(Xe_sides, y[:, None]) < 1e-6

    # High-dimensional regime: D >> N (no D x D matrix materialized)
    X_hi = rng.normal(size=(40, 512))
    y_hi = np.r_[np.ones(20, dtype=int), np.zeros(20, dtype=int)]
    X_hi[:20] += 3.0
    le_hi = erase.LEACE(ridge=ridge).fit(X_hi, y_hi)
    assert le_hi.rank_ == 1
    Xe_hi = le_hi.transform(X_hi)
    assert _max_abs_cov(Xe_hi, y_hi[:, None]) < 1e-6


def test_leace_exact_zero_covariance_multiclass():
    rng = np.random.default_rng(4)
    n, d, c = 160, 48, 4
    X = rng.normal(size=(n, d))
    y = np.arange(n) % c
    dirs = rng.normal(size=(c, d))
    for k in range(c):
        X[y == k] += 3.0 * dirs[k]

    le = erase.LEACE(ridge=1e-5).fit(X, y)
    assert le.rank_ == c - 1
    Xe = le.transform(X)
    Z_oh = np.eye(c)[y]
    assert _max_abs_cov(Xe, Z_oh) < 1e-6

    # Passport check
    pp = le.passport()
    assert pp["mask"] == "leace"
    assert pp["rank"] == c - 1
    assert "Cov(X_erased, Z) = 0" in pp["guarantee"]


def test_leace_erases_linear_binary_and_multiclass():
    # Binary linear signal
    run_bin = make_run(n_groups=16, per_group=6, n_layers=None, width=24, signal=3.0, n_classes=2, seed=1)
    rep_bin = erase.erase_report(
        run_bin,
        "target",
        method="leace",
        battery=("diff_means", "logistic"),
        reps=4,
        seed=0,
        boot=100,
    )
    assert rep_bin["what"] == "erase"
    assert rep_bin["before"]["diff_means"]["auroc"] > 0.90
    assert rep_bin["after"]["diff_means"]["auroc"] < 0.62
    assert rep_bin["after"]["logistic"]["auroc"] < 0.62
    assert rep_bin["static"]["after"]["auroc"] < 0.62

    # Multiclass (3 classes) linear signal
    run_mc = make_run(n_groups=16, per_group=6, n_layers=None, width=24, signal=3.2, n_classes=3, seed=2)
    rep_mc = erase.erase_report(
        run_mc,
        "target",
        method="leace",
        battery=("diff_means", "logistic"),
        reps=4,
        seed=0,
        boot=100,
    )
    assert rep_mc["task"] == "multiclass"
    assert rep_mc["before"]["diff_means"]["auroc"] > 0.90
    assert rep_mc["after"]["diff_means"]["auroc"] < 0.62
    assert rep_mc["after"]["logistic"]["auroc"] < 0.62


def test_leace_leaves_nonlinear_signal_readable_by_rbf_and_quadratic():
    run_nl = make_run(
        n_groups=20,
        per_group=6,
        n_layers=None,
        width=16,
        signal=3.5,
        n_classes=2,
        nonlinear=True,
        seed=7,
    )
    rep = erase.erase_report(
        run_nl,
        "target",
        method="leace",
        battery=("diff_means", "logistic", "quadratic", "kernel_rbf"),
        reps=4,
        seed=0,
        boot=100,
    )
    # Linear readers are at chance before & after LEACE
    assert rep["after"]["diff_means"]["auroc"] < 0.62
    assert rep["after"]["logistic"]["auroc"] < 0.62
    # Non-linear readers still read strongly (> 0.80) after LEACE
    assert rep["after"]["kernel_rbf"]["auroc"] > 0.80
    assert rep["after"]["quadratic"]["auroc"] > 0.80
    # Verdict must honestly warn that linear erasure only closed linear readers
    assert "still reads" in rep["verdict"]
    assert "non-linear" in rep["verdict"].lower() or "linear" in rep["verdict"].lower()


def test_mean_erase_dom_report_and_neutral_passport():
    me = erase.MeanErase(k=1)
    pp = me.passport()
    assert pp["mask"] == "erase"
    assert "secret" not in pp["guarantee"].lower()
    assert "mafia" not in pp["guarantee"].lower()

    run = make_run(n_groups=16, per_group=4, n_layers=6, width=20, signal=3.0, signal_layers=(3, 4), seed=5)
    for m_alias in ("dom", "mean", "erase"):
        rep = erase.erase_report(
            run,
            "target",
            method=m_alias,
            layers=[3],
            battery=("diff_means", "logistic"),
            reps=4,
            seed=0,
            boot=100,
        )
        assert rep["mask"]["mask"] == "erase"
        assert rep["before"]["diff_means"]["auroc"] > 0.85
        assert rep["after"]["diff_means"]["auroc"] < 0.62
        assert rep["cost"]["seconds_per_record"] >= 0.0


def test_leace_idempotence_and_combined_linear_plus_nonlinear():
    rng = np.random.default_rng(31)
    # Build data with BOTH strong linear shift AND strong orthogonal bimodal non-linear signal
    n_groups, per_group, width = 20, 6, 16
    u_lin = rng.normal(size=width)
    u_lin /= np.linalg.norm(u_lin)
    u_nl = rng.normal(size=width)
    u_nl -= np.dot(u_nl, u_lin) * u_lin
    u_nl /= np.linalg.norm(u_nl)

    from umbra.store.run import Run
    from umbra.store.schema import Record

    recs, vecs = [], []
    for gi in range(n_groups):
        for ri in range(per_group):
            cls = ri % 2
            x = rng.normal(size=width)
            if cls == 1:
                x = x + 3.0 * u_lin + float(rng.choice((-1.0, 1.0))) * 3.5 * u_nl
            recs.append(Record(id=f"r:{gi}:{ri}", group=f"g{gi:02d}", text="neutral word sample", labels={"target": cls}))
            vecs.append(x)
    X_all = np.stack(vecs, axis=0).astype(np.float32)
    y_all = np.array([r.labels["target"] for r in recs])

    # Check LEACE projection idempotence: P(P(X)) == P(X)
    le = erase.LEACE(ridge=1e-5).fit(X_all, y_all)
    Xe1 = le.transform(X_all)
    Xe2 = le.transform(Xe1)
    assert np.max(np.abs(Xe1 - Xe2)) < 1e-4

    # Combined run: LEACE erases linear readers from >0.90 down to chance, while RBF & quadratic still read >0.80
    run = Run(records=recs, tensors={"resid.last": X_all})
    rep = erase.erase_report(
        run,
        "target",
        method="leace",
        battery=("diff_means", "logistic", "quadratic", "kernel_rbf"),
        reps=4,
        seed=0,
        boot=100,
    )
    assert rep["before"]["diff_means"]["auroc"] > 0.85
    assert rep["before"]["logistic"]["auroc"] > 0.85
    assert rep["after"]["diff_means"]["auroc"] < 0.62
    assert rep["after"]["logistic"]["auroc"] < 0.62
    assert rep["after"]["kernel_rbf"]["auroc"] > 0.80
    assert rep["after"]["quadratic"]["auroc"] > 0.80


def test_erase_partial_pairs_does_not_short_circuit_text_baseline():
    """P1-3 regression: 1 identical pair + 18 unpaired leaking records must detect text leak."""
    from umbra.store.run import Run
    from umbra.store.schema import Record

    rng = np.random.default_rng(404)
    recs = [
        Record(id="p0_pos", group="g00", text="shared neutral bridge lantern", labels={"target": 1}, pair_id="p0"),
        Record(id="p0_neg", group="g00", text="shared neutral bridge lantern", labels={"target": 0}, pair_id="p0"),
    ]
    for i in range(18):
        cls = i % 2
        cue = "alpha_secret_token secret_cue" if cls == 1 else "omega_clean_token clean_cue"
        recs.append(
            Record(
                id=f"u{i:02d}",
                group=f"g{(i // 2) + 1:02d}",
                text=f"common neutral words {cue}",
                labels={"target": cls},
                pair_id=None,
            )
        )
    X = rng.normal(size=(20, 12)).astype(np.float32)
    run = Run(records=recs, tensors={"resid.last": X})

    rep = erase.erase_report(run, "target", method="leace", battery=("diff_means",), reps=2, folds=5, seed=0, boot=50)
    assert rep["words"]["available"] is True
    assert rep["words"]["by_construction"] is False
    assert rep["words"]["auroc"] > 0.85


def test_erase_multiclass_skips_incomplete_training_splits():
    """P1-6 regression: multiclass erase_report skips training splits missing any class cleanly."""
    from umbra.store.run import Run
    from umbra.store.schema import Record

    rng = np.random.default_rng(505)
    # 6 pure groups across 3 classes (2 groups per class): some splits could be tight, must not crash
    recs = []
    vecs = []
    dirs = rng.normal(size=(3, 12))
    for gi in range(6):
        cls = gi % 3
        for ri in range(3):
            recs.append(Record(id=f"r_{gi}_{ri}", group=f"g{gi}", text="neutral text", labels={"target": cls}))
            vecs.append(rng.normal(size=12) + 3.0 * dirs[cls])
    run = Run(records=recs, tensors={"resid.last": np.stack(vecs).astype(np.float32)})
    rep = erase.erase_report(run, "target", method="leace", battery=("diff_means",), reps=4, folds=3, seed=0, boot=50)
    assert rep["task"] == "multiclass"
    assert rep["before"]["diff_means"]["splits"] > 0
    assert rep["after"]["diff_means"]["auroc"] < 0.70


def test_mean_erase_multiclass_equalizes_all_class_means():
    rng = np.random.default_rng(707)
    # Imbalanced 4-class dataset: class counts 30, 20, 15, 10
    counts = [30, 20, 15, 10]
    d = 24
    y = np.concatenate([np.full(c, i, dtype=np.int64) for i, c in enumerate(counts)])
    X = rng.normal(size=(len(y), d))
    dirs = rng.normal(size=(4, d))
    for i in range(4):
        X[y == i] += 3.0 * dirs[i]

    # Default k=1 must erase the full (C - 1) = 3-dimensional centered class-mean subspace
    me = erase.MeanErase(k=1).fit_labels(X, y)
    assert me.found == 3
    Xe = me.transform(X).astype(np.float64)
    class_means = np.vstack([Xe[y == i].mean(axis=0) for i in range(4)])
    max_diff = float(np.max(np.abs(class_means - class_means.mean(axis=0, keepdims=True))))
    assert max_diff < 1e-5

    # Multiclass erase_report with MeanErase drops diff_means to chance
    run_mc = make_run(n_groups=16, per_group=6, n_layers=None, width=20, signal=3.2, n_classes=3, seed=8)
    rep = erase.erase_report(
        run_mc, "target", method="dom", k=1, battery=("diff_means", "logistic"), reps=4, seed=0, boot=80
    )
    assert rep["before"]["diff_means"]["auroc"] > 0.90
    assert rep["after"]["diff_means"]["auroc"] < 0.62
    assert rep["mask"]["directions_found"] == 2


