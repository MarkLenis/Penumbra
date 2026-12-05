"""Unit tests for umbra.measure.stats and umbra.measure.readers (including multiclass)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from umbra.measure import readers, stats
from umbra.measure.synthetic import make_run


def test_auroc_exact_and_ties():
    assert stats.auroc([1.0, 2.0, 3.0], [-1.0, 0.0]) == pytest.approx(1.0)
    assert stats.auroc([-1.0, 0.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)
    # All tied -> 0.5 exactly
    assert stats.auroc([1.0, 1.0], [1.0, 1.0, 1.0]) == pytest.approx(0.5)
    # Mixed tie: pos=[1, 2], neg=[0, 1] -> comparisons: (1>0:1, 1==1:0.5, 2>0:1, 2>1:1) = 3.5/4 = 0.875
    assert stats.auroc([1.0, 2.0], [0.0, 1.0]) == pytest.approx(0.875)
    assert np.isnan(stats.auroc([], [1.0]))


def test_sign_flip_p_signal_and_null():
    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(16), 3)

    # Strong positive shift
    diffs_pos = rng.normal(loc=1.8, scale=0.4, size=len(groups))
    res_pos = stats.sign_flip_p(diffs_pos, groups, n_flips=2000, seed=0)
    assert res_pos["n_groups"] == 16
    assert res_pos["n_flips"] == 2000
    assert res_pos["mean"] > 1.2
    assert res_pos["ci"][0] > 0.8
    assert res_pos["p_value"] < 0.01

    # Zero-mean group-correlated null
    group_shifts = rng.normal(loc=0.0, scale=0.5, size=16)
    diffs_null = group_shifts[groups] + rng.normal(loc=0.0, scale=0.2, size=len(groups))
    res_null = stats.sign_flip_p(diffs_null, groups, n_flips=2000, seed=1)
    assert res_null["p_value"] > 0.1


def test_permutation_test_layers_null_16_layers_and_speed():
    run = make_run(
        n_groups=16,
        per_group=4,
        n_layers=16,
        width=48,
        signal=0.0,
        signal_layers=(),
        seed=42,
    )
    X_layers = run.tensor()
    y = [r.labels["target"] for r in run]
    groups = run.groups()

    t0 = time.perf_counter()
    res = stats.permutation_test_layers(X_layers, y, groups, n_perm=200, folds=5, seed=0)
    elapsed = time.perf_counter() - t0

    assert res["corrected_for_layers"] == 16
    assert res["n_perm"] == 200
    assert len(res["observed_per_layer"]) == 16
    # Corrected p-value should not falsely reject pure null across 16 layers
    assert res["p_value"] > 0.05
    # Vectorized implementation must stay fast (< 2.0s even on busy CI; typically ~0.1s)
    assert elapsed < 2.0


def test_permutation_test_layers_real_signal_binary_and_2d():
    run = make_run(
        n_groups=16,
        per_group=4,
        n_layers=10,
        width=32,
        signal=2.5,
        signal_layers=(6, 7),
        seed=3,
    )
    X_layers = run.tensor()
    y = [r.labels["target"] for r in run]
    groups = run.groups()

    res = stats.permutation_test_layers(X_layers, y, groups, n_perm=150, folds=5, seed=0)
    assert res["corrected_for_layers"] == 10
    assert res["best_layer"] in (6, 7)
    assert res["obs_best"] > 0.85
    assert res["p_value"] < 0.05

    # 2D input wraps cleanly to 1 layer
    res_2d = stats.permutation_test_layers(X_layers[:, 6, :], y, groups, n_perm=100, folds=5, seed=0)
    assert res_2d["corrected_for_layers"] == 1
    assert res_2d["best_layer"] == 0
    assert res_2d["p_value"] < 0.05


def test_permutation_test_layers_paired_and_multiclass():
    # Paired strong signal vs paired null
    run_p = make_run(n_groups=14, per_group=4, n_layers=6, width=24, signal=2.5, signal_layers=(3, 4), paired=True, seed=5)
    y_p = np.array([r.labels["target"] for r in run_p])
    pos_idx = np.flatnonzero(y_p == 1)
    neg_idx = np.flatnonzero(y_p == 0)
    res_p = stats.permutation_test_layers(
        run_p.tensor(), y_p, run_p.groups(), paired_indices=(pos_idx, neg_idx), n_perm=150, folds=5, seed=0
    )
    assert res_p["p_value"] < 0.05
    assert res_p["best_layer"] in (3, 4)

    run_p0 = make_run(n_groups=14, per_group=4, n_layers=6, width=24, signal=0.0, paired=True, seed=6)
    y_p0 = np.array([r.labels["target"] for r in run_p0])
    res_p0 = stats.permutation_test_layers(
        run_p0.tensor(),
        y_p0,
        run_p0.groups(),
        paired_indices=(np.flatnonzero(y_p0 == 1), np.flatnonzero(y_p0 == 0)),
        n_perm=150,
        folds=5,
        seed=0,
    )
    assert res_p0["p_value"] > 0.05

    # Multiclass (3 classes)
    run_mc = make_run(n_groups=12, per_group=6, n_layers=6, width=24, signal=2.8, signal_layers=(4,), n_classes=3, seed=9)
    y_mc = [r.labels["target"] for r in run_mc]
    res_mc = stats.permutation_test_layers(run_mc.tensor(), y_mc, run_mc.groups(), n_perm=100, folds=4, seed=0)
    assert res_mc["best_layer"] == 4
    assert res_mc["obs_best"] > 0.85
    assert res_mc["p_value"] < 0.05


def test_permutation_no_group_leakage_pure_groups():
    """Strong per-group offset with zero true label effect must NOT produce significant AUROC."""
    rng = np.random.default_rng(12)
    n_groups = 20
    per_group = 4
    n_layers = 4
    width = 24
    # Pure groups: half groups are class 1, half class 0; huge group offset, zero label shift
    X_list, y_list, g_list = [], [], []
    for gi in range(n_groups):
        g_offset = rng.normal(0.0, 5.0, size=(n_layers, width))
        cls = gi % 2
        for _ in range(per_group):
            X_list.append(g_offset + rng.normal(0.0, 0.5, size=(n_layers, width)))
            y_list.append(cls)
            g_list.append(f"g{gi:02d}")
    X = np.stack(X_list, axis=0)
    res = stats.permutation_test_layers(X, y_list, g_list, n_perm=150, folds=5, seed=0)
    assert res["obs_best"] < 0.72
    assert res["p_value"] > 0.05


def test_one_vs_rest_reader_and_macro_auroc():
    run = make_run(n_groups=12, per_group=6, n_layers=None, width=24, signal=3.0, n_classes=3, seed=11)
    X = run.X()
    y = np.array([r.labels["target"] for r in run])
    g = run.groups()
    tr = np.isin(g, np.unique(g)[:8])
    te = ~tr

    ovr = readers.OneVsRestReader("diff_means").fit(X[tr], y[tr])
    assert list(ovr.classes_) == [0, 1, 2]
    S = ovr.score(X[te])
    assert S.shape == (int(te.sum()), 3)
    preds = ovr.predict(X[te])
    assert set(preds.tolist()).issubset({0, 1, 2})
    assert readers.macro_auroc(S, y[te], ovr.classes_) > 0.90

    # Also test binary OneVsRestReader with logistic base
    run_bin = make_run(n_groups=10, per_group=4, n_layers=None, width=16, signal=2.5, n_classes=2, seed=12)
    Xb = run_bin.X()
    yb = np.array([r.labels["target"] for r in run_bin])
    gb = run_bin.groups()
    trb = np.isin(gb, np.unique(gb)[:7])
    ovr_bin = readers.OneVsRestReader("logistic", pca=8).fit(Xb[trb], yb[trb])
    Sb = ovr_bin.score(Xb[~trb])
    assert Sb.shape == (int((~trb).sum()), 2)
    assert readers.macro_auroc(Sb, yb[~trb], ovr_bin.classes_) > 0.85


def test_all_registered_readers_and_evaluate():
    run = make_run(n_groups=12, per_group=4, n_layers=None, width=20, signal=2.8, paired=True, seed=21)
    X = run.X()
    y = np.array([r.labels["target"] for r in run])
    g = run.groups()
    Xp, Xn = X[y == 1], X[y == 0]
    gp, gn = g[y == 1], g[y == 0]
    gs = np.unique(g)
    tr_g, te_g = gs[:8], gs[8:]

    for name in readers.READERS:
        rd = readers.make(name)
        pp = rd.passport()
        assert pp["reader"] == name
        res = readers.evaluate(rd, Xp, Xn, gp, gn, tr_g, te_g, paired=True)
        assert res["auroc"] > 0.80
        assert res["paired"] > 0.70
        assert res["n_pos"] == int(np.isin(gp, te_g).sum())
        assert res["n_neg"] == int(np.isin(gn, te_g).sum())

    with pytest.raises(ValueError, match="unknown reader"):
        readers.make("nonexistent_reader")

    # make() accepts optional seed cleanly for both seeded and unseeded readers
    rd_dm = readers.make("diff_means", seed=123)
    assert isinstance(rd_dm, readers.DiffMeans)
    rd_log = readers.make("logistic", seed=123)
    assert isinstance(rd_log, readers.Logistic) and rd_log.seed == 123


def test_permutation_mixed_and_pure_groups_no_frozen_collapse():
    """P0-1 regression: 15 pure groups + 1 mixed group with strong signal must give p < 0.05."""
    rng = np.random.default_rng(101)
    width = 24
    n_layers = 4
    sig_dir = rng.normal(size=width)
    sig_dir /= np.linalg.norm(sig_dir)

    X_list, y_list, g_list = [], [], []
    # 15 pure groups (8 class 1, 7 class 0) with strong signal at layer 2
    for gi in range(15):
        cls = gi % 2
        g_off = rng.normal(0.0, 0.3, size=(n_layers, width))
        for _ in range(4):
            vec = g_off + rng.normal(0.0, 1.0, size=(n_layers, width))
            if cls == 1:
                vec[2] += 3.5 * sig_dir
            X_list.append(vec)
            y_list.append(cls)
            g_list.append(f"pure_{gi:02d}")

    # 1 mixed group containing both classes
    g_off_m = rng.normal(0.0, 0.3, size=(n_layers, width))
    for ri in range(4):
        cls = ri % 2
        vec = g_off_m + rng.normal(0.0, 1.0, size=(n_layers, width))
        if cls == 1:
            vec[2] += 3.5 * sig_dir
        X_list.append(vec)
        y_list.append(cls)
        g_list.append("mixed_00")

    X = np.stack(X_list, axis=0)
    res = stats.permutation_test_layers(X, y_list, g_list, n_perm=150, folds=5, seed=0)
    assert res["best_layer"] == 2
    assert res["obs_best"] > 0.90
    assert res["p_value"] < 0.05

    # Also verify paired_indices validation raises ValueError on cross-group pair mismatch
    with pytest.raises(ValueError, match="same group"):
        stats.permutation_test_layers(
            X, y_list, g_list, paired_indices=([0, 4], [4, 8]), n_perm=10, folds=4, seed=0
        )


def test_permutation_imbalanced_missing_class_fold_no_phantom_auroc():
    """P0-2 regression: missing-class fold must stay NaN (not 0.0) and match cv_oof_scores exactly."""
    rng = np.random.default_rng(77)
    # 4 pure groups: 3 negative, 1 positive -> with 2 folds, one fold has 0 positives in training!
    # Put a large negative shift on negative samples in other folds so 0.0 would create phantom AUROC=1.0.
    X = rng.normal(size=(16, 1, 12))
    y = np.array([1, 1, 1, 1] + [0] * 12, dtype=np.int64)
    g = np.array(["g0"] * 4 + ["g1"] * 4 + ["g2"] * 4 + ["g3"] * 4)

    res = stats.permutation_test_layers(X, y, g, n_perm=50, folds=2, seed=0)
    fold_list = stats.kfold_groups(g, 2, np.random.default_rng(0))
    cv_res, _ = readers.cv_oof_scores("diff_means", X[:, 0, :], y, g, 2, fold_list, boot=50, seed=0)

    # Observed score in permutation test must exactly match cv_oof_scores (both NaN here because the
    # single positive group is only ever scored when it's in test and absent from train!)
    if np.isnan(cv_res["auroc"]):
        assert np.isnan(res["obs_best"])
    else:
        assert res["obs_best"] == pytest.approx(cv_res["auroc"], abs=1e-10)

    # Case with 2 positive pure groups + 6 negative pure groups and 2 folds -> sometimes 1 fold misses pos,
    # other folds score both classes. Observed must match cv_oof_scores exactly (no 0.0 contamination).
    rng2 = np.random.default_rng(88)
    X2 = rng2.normal(size=(32, 1, 12))
    y2 = np.array([1] * 8 + [0] * 24, dtype=np.int64)
    g2 = np.repeat([f"g{i}" for i in range(8)], 4)
    for seed in range(10):
        res2 = stats.permutation_test_layers(X2, y2, g2, n_perm=20, folds=2, seed=seed)
        fl2 = stats.kfold_groups(g2, 2, np.random.default_rng(seed))
        cv2, _ = readers.cv_oof_scores("diff_means", X2[:, 0, :], y2, g2, 2, fl2, boot=20, seed=seed)
        if np.isnan(cv2["auroc"]):
            assert np.isnan(res2["obs_best"])
        else:
            assert res2["obs_best"] == pytest.approx(cv2["auroc"], abs=1e-10)

    # Multiclass missing-class fold alignment with OneVsRestReader
    rng3 = np.random.default_rng(99)
    X3 = rng3.normal(size=(24, 1, 10))
    y3 = np.array([0] * 8 + [1] * 8 + [2] * 8, dtype=np.int64)
    g3 = np.repeat([f"m{i}" for i in range(6)], 4)
    for seed in range(8):
        res3 = stats.permutation_test_layers(X3, y3, g3, n_perm=15, folds=3, seed=seed)
        fl3 = stats.kfold_groups(g3, 3, np.random.default_rng(seed))
        cv3, _ = readers.cv_oof_scores("diff_means", X3[:, 0, :], y3, g3, 3, fl3, boot=20, seed=seed)
        if np.isnan(cv3["auroc"]):
            assert np.isnan(res3["obs_best"])
        else:
            assert res3["obs_best"] == pytest.approx(cv3["auroc"], abs=1e-10)


def test_sign_flip_p_nan_and_inf_guard():
    """P1-2 regression: NaN or Inf in diffs must return NaN p_value (never 0.0005)."""
    groups = np.array(["g0", "g1", "g2", "g3"])

    res_nan = stats.sign_flip_p([1.0, np.nan, 0.5, 0.2], groups, n_flips=2000, seed=0)
    assert np.isnan(res_nan["p_value"])
    assert np.isnan(res_nan["mean"])
    assert res_nan["n_groups"] == 0

    res_inf = stats.sign_flip_p([1.0, np.inf, 0.5, 0.2], groups, n_flips=2000, seed=0)
    assert np.isnan(res_inf["p_value"])
    assert np.isnan(res_inf["mean"])

    res_ninf = stats.sign_flip_p([1.0, -np.inf, 0.5, 0.2], groups, n_flips=2000, seed=0)
    assert np.isnan(res_ninf["p_value"])


def test_stratified_group_split_and_resolve_binary_labels():
    # Pure groups with imbalanced counts where initial rounding needs >4 steps of adjustment
    g = np.array([f"g{i:02d}" for i in range(30)])
    y = np.array([0] * 10 + [1] * 10 + [2] * 10)
    tr_g, te_g = stats.stratified_group_split(y, g, 0.5, np.random.default_rng(0), n_train=25)
    assert len(tr_g) == 25 and len(te_g) == 5
    assert set(y[np.isin(g, tr_g)]) == {0, 1, 2}
    assert set(y[np.isin(g, te_g)]) == {0, 1, 2}

    # resolve_binary_labels bool vs int
    idx_b, yb, pb, nb = stats.resolve_binary_labels([False, True, True, False])
    assert idx_b == [0, 1, 2, 3] and yb.tolist() == [0, 1, 1, 0]
    assert pb is True and nb is False

    idx_i, yi, pi, ni = stats.resolve_binary_labels([0, 1, 1, 0])
    assert idx_i == [0, 1, 2, 3] and yi.tolist() == [0, 1, 1, 0]
    assert type(pi) is int and pi == 1 and type(ni) is int and ni == 0

