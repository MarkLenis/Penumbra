"""End-to-end unit tests for sensitivity, baselines, probe report card, and out-of-fold score."""

from __future__ import annotations

import json

import numpy as np
import pytest

from umbra.measure import baselines, probe, readers, score, sensitivity, stats
from umbra.measure.synthetic import make_run
from umbra.store.run import Run
from umbra.store.schema import Record


def test_sensitivity_multi_record_and_single_record_groups():
    # Multi-record groups
    run_grp = make_run(n_groups=16, per_group=4, n_layers=4, width=24, signal=0.0, seed=1)
    s_grp = sensitivity.sensitivity(run_grp, layers=[2], strengths=(0.25, 1.0, 4.0), folds=5, seed=0, boot=100)
    assert s_grp["what"] == "sensitivity"
    assert s_grp["planted"] == 32
    assert s_grp["smallest_read"] is not None
    assert s_grp["rows"][-1]["auroc"] > 0.90
    assert s_grp["rows"][-1]["reads"] is True

    # Single-record-per-group edge case (must plant half of the single-record groups!)
    run_one = make_run(n_groups=32, per_group=1, n_layers=None, width=24, signal=0.0, seed=2)
    s_one = sensitivity.sensitivity(run_one, strengths=(0.25, 1.0, 4.0), folds=5, seed=0, boot=100)
    assert s_one["planted"] == 16
    assert s_one["smallest_read"] is not None
    assert s_one["rows"][-1]["auroc"] > 0.90
    assert s_one["rows"][-1]["reads"] is True


def test_text_and_layer0_baselines():
    # Confounded text
    run_conf = make_run(n_groups=16, per_group=4, n_layers=6, width=20, signal=2.5, signal_layers=(4,), text_confound=0.95, seed=3)
    y = [r.labels["target"] for r in run_conf]
    tb = baselines.text_baseline(run_conf.texts(), y, run_conf.groups(), folds=5, seed=0, boot=100)
    assert tb["available"] is True
    assert tb["by_construction"] is False
    assert tb["auroc"] > 0.80

    # Paired identical text
    tb_pair = baselines.text_baseline(run_conf.texts(), y, run_conf.groups(), paired_identical=True)
    assert tb_pair["auroc"] == 0.5
    assert tb_pair["by_construction"] is True

    # Missing text
    tb_empty = baselines.text_baseline(["", "", "", ""], [0, 1, 0, 1], ["g0", "g0", "g1", "g1"])
    assert tb_empty["available"] is False
    assert tb_empty["auroc"] is None

    # Layer-0 baseline on 3D run (signal only at layer 4 -> layer 0 near chance)
    l0 = baselines.layer0_baseline(run_conf, "target", folds=5, seed=0, boot=100)
    assert l0["available"] is True
    assert l0["auroc"] < 0.70

    # Layer-0 baseline on 2D run -> unavailable
    run_2d = make_run(n_groups=12, per_group=4, n_layers=None, width=20, signal=2.5, seed=4)
    l0_2d = baselines.layer0_baseline(run_2d, "target", folds=5, seed=0, boot=100)
    assert l0_2d["available"] is False
    assert l0_2d["auroc"] is None


def test_probe_binary_strong_signal_and_null():
    # (a) Binary strong signal -> "reads"
    run_sig = make_run(n_groups=16, per_group=4, n_layers=8, width=24, signal=2.8, signal_layers=(4, 5, 6), seed=10)
    rep_sig = probe.probe(run_sig, "target", preset="quick", seed=0)
    assert rep_sig["what"] == "probe"
    assert rep_sig["task"] == "binary"
    assert rep_sig["headline"]["status"] == "reads"
    assert rep_sig["headline"]["auroc"] > 0.85
    assert rep_sig["headline"]["ci"][0] > 0.5
    assert rep_sig["headline"]["best_layer"] in (4, 5, 6)
    assert rep_sig["permutation"]["p_value"] < 0.05
    assert rep_sig["permutation"]["corrected_for_layers"] == 8
    assert rep_sig["baselines"]["layer0"]["available"] is True
    assert rep_sig["baselines"]["layer0"]["auroc"] < 0.72
    assert len(rep_sig["by_layer"]) == 8
    # Must be JSON-serializable
    json.dumps(rep_sig)

    # (b) Binary null signal -> "not_read_by_this_reader"
    run_null = make_run(n_groups=16, per_group=4, n_layers=8, width=24, signal=0.0, signal_layers=(), seed=11)
    rep_null = probe.probe(run_null, "target", preset="quick", seed=0)
    assert rep_null["headline"]["status"] == "not_read_by_this_reader"
    assert rep_null["headline"]["ci_method"] == "oof_group_bootstrap"
    assert "Not read by this reader" in rep_null["verdict"]


def test_probe_paired_twins():
    # (c) Paired twins -> paired=True, text.auroc == 0.5, calibrated paired_test populated
    run_pair = make_run(n_groups=14, per_group=4, n_layers=6, width=24, signal=2.8, signal_layers=(3, 4), paired=True, seed=12)
    rep = probe.probe(run_pair, "target", preset="quick", seed=0)
    assert rep["paired"] is True
    assert rep["n_pairs"] == 28
    assert rep["baselines"]["text"]["auroc"] == 0.5
    assert rep["baselines"]["text"]["by_construction"] is True
    assert rep["headline"]["status"] == "reads"
    assert rep["headline"]["paired_share"] > 0.80
    assert rep["headline"]["paired_test"] is not None
    assert rep["headline"]["paired_test"]["method"] == "paired_group_permutation_layers"
    assert rep["headline"]["paired_p_value"] < 0.01
    assert "sign_flip_p" not in rep["headline"]


def test_probe_multiclass_and_2d():
    # (d) Multiclass (3 classes)
    run_mc = make_run(n_groups=12, per_group=6, n_layers=6, width=24, signal=3.0, signal_layers=(3, 4), n_classes=3, seed=13)
    rep_mc = probe.probe(run_mc, "target", preset="quick", seed=0)
    assert rep_mc["task"] == "multiclass"
    assert rep_mc["classes"] == [0, 1, 2]
    assert rep_mc["headline"]["status"] == "reads"
    assert rep_mc["headline"]["auroc"] > 0.85
    assert rep_mc["permutation"]["p_value"] < 0.05

    # (e) 2D flat arrays -> layer0 unavailable, best_layer is None
    run_2d = make_run(n_groups=16, per_group=4, n_layers=None, width=24, signal=2.8, seed=14)
    rep_2d = probe.probe(run_2d, "target", preset="quick", seed=0)
    assert rep_2d["n_layers"] is None
    assert rep_2d["baselines"]["layer0"]["available"] is False
    assert rep_2d["headline"]["best_layer"] is None
    assert rep_2d["by_layer"] == []
    assert rep_2d["headline"]["status"] == "reads"


def test_probe_warnings_small_ungrouped_and_text_confound():
    # Too few groups (< 4) -> not_checked
    run_tiny = make_run(n_groups=3, per_group=4, n_layers=4, width=16, signal=2.5, seed=15)
    rep_tiny = probe.probe(run_tiny, "target", preset="quick", seed=0)
    assert rep_tiny["headline"]["status"] == "not_checked"
    assert any("Small number of groups" in w for w in rep_tiny["warnings"])

    # Ungrouped (1 record per group) -> warning about missing shared group structure
    run_ug = make_run(n_groups=20, per_group=1, n_layers=None, width=16, signal=2.5, seed=16)
    rep_ug = probe.probe(run_ug, "target", preset="quick", seed=0)
    assert any("No shared group structure" in w for w in rep_ug["warnings"])

    # Text confound comparable to probe -> warning + verdict caution
    run_tc = make_run(
        n_groups=16,
        per_group=4,
        n_layers=4,
        width=20,
        signal=2.0,
        signal_layers=(2,),
        text_confound=1.0,
        seed=17,
    )
    rep_tc = probe.probe(run_tc, "target", preset="quick", seed=0)
    assert rep_tc["baselines"]["text"]["auroc"] > 0.85
    assert any("Text-only baseline" in w for w in rep_tc["warnings"])
    assert "text-only baseline" in rep_tc["verdict"].lower()


def test_probe_thorough_preset_runs_all_sections():
    run = make_run(n_groups=12, per_group=4, n_layers=4, width=16, signal=3.0, signal_layers=(2,), seed=18)
    rep = probe.probe(run, "target", preset="thorough", folds=4, boot=100, perms=50, seed=0)
    assert rep["headline"]["status"] == "reads"
    assert rep["efficiency"] is not None and len(rep["efficiency"]) > 0
    assert rep["erase"] is not None and rep["erase"]["what"] == "erase"
    assert rep["erase"]["post_selection_layer_choice"] is True
    assert rep["sensitivity"] is not None and rep["sensitivity"]["what"] == "sensitivity"
    assert rep["sensitivity"]["post_selection_layer_choice"] is True
    assert rep["post_selection_layer_choice"]["erase"] is True
    assert rep["post_selection_layer_choice"]["sensitivity"] is True
    assert rep["post_selection_layer_choice"]["battery"] is False


def test_score_out_of_fold_and_score_records():
    base_run = make_run(n_groups=12, per_group=4, n_layers=None, width=20, signal=3.0, seed=19)
    # Add two unlabeled records to verify "scored" vs "not_checked" (never conflating predicted class 1 with "reads")
    rng = np.random.default_rng(19)
    extra_recs = [
        Record(id="unlabeled:0", group="g_extra", text="neutral pebble river", labels={}),
        Record(id="unlabeled:1", group="g_extra", text="neutral granite canyon", labels={"target": None}),
    ]
    X_all = np.vstack([base_run.tensor(), rng.normal(size=(2, 20)).astype(np.float32)])
    run = Run(records=base_run.records + extra_recs, tensors={"resid.last": X_all}, manifest=base_run.manifest)

    res = score.score(run, "target", reader="diff_means", folds=4, seed=0, boot=100)
    assert res["what"] == "score"
    assert sum(res["counts"].values()) == len(run)
    assert res["counts"]["not_checked"] == 2
    assert res["counts"]["scored"] == len(base_run)
    assert "reads" not in res["counts"]
    assert res["reader"]["status"] == "reads"
    assert res["reader"]["strength"]["auroc"] > 0.90
    scored_rows = [r for r in res["records"] if r["status"] == "scored"]
    assert all(r["predicted"] in (0, 1) and r["confidence"] >= 0.0 for r in scored_rows)
    assert all(r["prediction_label"] in ("positive", "negative") for r in scored_rows)

    # score_records with pre-fitted binary and multiclass readers
    X_l = base_run.X()
    y_l = np.array([r.labels["target"] for r in base_run])
    rd_bin = readers.DiffMeans().fit(X_l[y_l == 1], X_l[y_l == 0])
    scored = score.score_records(rd_bin, base_run)
    assert len(scored) == len(base_run)
    assert all(row["status"] == "scored" for row in scored)
    assert all(row["prediction_label"] in ("positive", "negative") and row["confidence"] >= 0.0 for row in scored)

    run_mc = make_run(n_groups=10, per_group=6, n_layers=None, width=16, signal=3.0, n_classes=3, seed=20)
    res_mc = score.score(run_mc, "target", reader="diff_means", folds=4, seed=0, boot=100)
    assert res_mc["task"] == "multiclass"
    assert res_mc["reader"]["status"] == "reads"
    assert res_mc["reader"]["strength"]["auroc"] > 0.85
    ovr = readers.OneVsRestReader("diff_means").fit(run_mc.X(), [r.labels["target"] for r in run_mc])
    scored_mc = score.score_records(ovr, run_mc)
    assert len(scored_mc) == len(run_mc)
    assert all("predicted" in row and "scores" in row and row["status"] == "scored" for row in scored_mc)


def test_probe_standard_preset_string_labels_and_layer0_warning():
    # String multiclass labels + standard preset + exact match with permutation obs_best
    base = make_run(n_groups=12, per_group=6, n_layers=5, width=20, signal=3.0, signal_layers=(3,), n_classes=3, seed=25)
    label_map = {0: "alpha", 1: "beta", 2: "gamma"}
    str_recs = [
        Record(
            id=r.id,
            group=r.group,
            text=r.text,
            labels={"kind": label_map[r.labels["target"]]},
            pair_id=r.pair_id,
            n_tokens=r.n_tokens,
        )
        for r in base.records
    ]
    run_str = Run(records=str_recs, tensors=base.tensors, manifest=base.manifest)
    rep = probe.probe(run_str, "kind", preset="standard", folds=4, boot=100, perms=60, seed=0)
    assert rep["task"] == "multiclass"
    assert rep["classes"] == ["alpha", "beta", "gamma"]
    assert rep["headline"]["status"] == "reads"
    assert rep["headline"]["nested_cv"] is True
    assert rep["headline"]["best_layer_auroc"] == pytest.approx(rep["permutation"]["obs_best"], abs=1e-10)
    assert rep["headline"]["auroc"] > 0.85
    assert rep["efficiency"] is not None

    # Signal planted at layer 0 triggers layer-0 warning and verdict caution
    run_l0 = make_run(n_groups=14, per_group=4, n_layers=5, width=20, signal=3.0, signal_layers=(0,), seed=26)
    rep_l0 = probe.probe(run_l0, "target", preset="quick", seed=0)
    assert rep_l0["headline"]["best_layer"] == 0
    assert rep_l0["baselines"]["layer0"]["auroc"] > 0.85
    assert any("Layer-0 baseline" in w for w in rep_l0["warnings"])
    assert "layer-0 baseline" in rep_l0["verdict"].lower()


def test_probe_nested_cv_eliminates_32_layer_null_post_selection_bias():
    """P0-3 regression: 32-layer pure null paired run must stay near 0.50 under nested CV, not >0.60."""
    nested_aurocs = []
    naive_aurocs = []
    perm_sig = 0
    for s in range(8):
        run_null = make_run(
            n_groups=16,
            per_group=4,
            n_layers=32,
            width=32,
            signal=0.0,
            signal_layers=(),
            paired=True,
            seed=100 + s,
        )
        rep = probe.probe(run_null, "target", preset="quick", folds=5, boot=100, perms=40, seed=s)
        hl = rep["headline"]
        assert hl["nested_cv"] is True
        assert hl["status"] == "not_read_by_this_reader"
        assert any("nested CV" in w for w in rep["warnings"])
        nested_aurocs.append(hl["auroc"])
        naive_aurocs.append(hl["best_layer_auroc"])
        if hl["paired_p_value"] <= 0.05:
            perm_sig += 1

    # Naive best_layer_auroc suffers post-selection inflation (>0.57 on 32 layers), whereas nested CV stays near 0.50
    assert float(np.mean(naive_aurocs)) > 0.57
    assert 0.42 <= float(np.mean(nested_aurocs)) <= 0.56
    assert perm_sig <= 2

    # Strong signal on 32 layers still reads cleanly with nested CV (> 0.90)
    run_sig = make_run(
        n_groups=16,
        per_group=4,
        n_layers=32,
        width=32,
        signal=2.5,
        signal_layers=(18, 19),
        paired=True,
        seed=77,
    )
    rep_sig = probe.probe(run_sig, "target", preset="quick", folds=5, boot=100, perms=100, seed=0)
    assert rep_sig["headline"]["nested_cv"] is True
    assert rep_sig["headline"]["auroc"] > 0.90
    assert rep_sig["headline"]["status"] == "reads"
    assert rep_sig["headline"]["paired_p_value"] < 0.01

    # 2D / single-layer run sets nested_cv=False and auroc == best_layer_auroc
    run_1l = make_run(n_groups=12, per_group=4, n_layers=None, width=20, signal=2.5, seed=78)
    rep_1l = probe.probe(run_1l, "target", preset="quick", folds=4, boot=50, perms=40, seed=0)
    assert rep_1l["headline"]["nested_cv"] is False
    assert rep_1l["headline"]["auroc"] == pytest.approx(rep_1l["headline"]["best_layer_auroc"], abs=1e-12)


def test_probe_adversarial_36_layer_null_battery_and_paired_calibration():
    """Adversarial null: 36-layer pure noise must NOT inflate reader battery or paired p-values."""
    battery_fp = 0
    paired_fp = 0
    battery_aurocs: dict[str, list[float]] = {"diff_means": [], "logistic": [], "kernel_rbf": []}
    n_seeds = 8
    for s in range(n_seeds):
        run_null = make_run(
            n_groups=12,
            per_group=4,
            n_layers=36,
            width=24,
            signal=0.0,
            signal_layers=(),
            paired=True,
            seed=500 + s,
        )
        rep = probe.probe(run_null, "target", preset="quick", folds=4, boot=80, perms=40, seed=s)
        assert rep["headline"]["status"] == "not_read_by_this_reader"
        if rep["headline"]["paired_p_value"] <= 0.05:
            paired_fp += 1
        any_row_fp = False
        for row in rep["battery"]:
            assert row["nested_cv"] is True
            battery_aurocs[row["reader"]].append(row["auroc"])
            if row["auroc"] >= 0.65 and row["ci"][0] > 0.50:
                any_row_fp = True
        if any_row_fp:
            battery_fp += 1

    # Previously 60-71% of 36-layer null runs triggered battery >= 0.65 & CI lo > 0.5; nested CV keeps it near chance
    for rd_name, vals in battery_aurocs.items():
        assert 0.40 <= float(np.mean(vals)) <= 0.58, f"{rd_name} inflated: {vals}"
    assert battery_fp <= 1
    assert paired_fp <= 1


def test_probe_adversarial_signal_only_in_group_confound():
    """Adversarial group confound: pure groups with unique group offsets and no shared direction stay at chance."""
    aurocs = []
    for s in range(4):
        rng = np.random.default_rng(910 + s)
        n_groups, per_group, n_layers, width = 24, 4, 4, 16
        recs = []
        vecs = []
        for gi in range(n_groups):
            cls = gi % 2
            # Huge group-specific offset (unrelated across groups -> leaky record CV would memorize, group CV stays near chance)
            group_sig = 10.0 * rng.normal(size=(n_layers, width))
            for ri in range(per_group):
                recs.append(
                    Record(
                        id=f"grp_{gi}_{ri}",
                        group=f"g{gi:02d}",
                        text="neutral pebble canyon",
                        labels={"target": cls},
                    )
                )
                vecs.append(group_sig + 0.5 * rng.normal(size=(n_layers, width)))
        run = Run(records=recs, tensors={"resid.last": np.stack(vecs, axis=0).astype(np.float32)})
        rep = probe.probe(run, "target", preset="quick", folds=4, boot=60, perms=30, seed=s)
        assert rep["headline"]["status"] == "not_read_by_this_reader"
        aurocs.append(rep["headline"]["auroc"])
    assert 0.35 <= float(np.mean(aurocs)) <= 0.62

    # Demonstrate that without group boundaries (one group per record), non-linear reader memorizes groups (>0.90)
    rng_leak = np.random.default_rng(910)
    recs_leak = []
    vecs_leak = []
    for gi in range(24):
        cls = gi % 2
        group_sig = 10.0 * rng_leak.normal(size=(16,))
        for ri in range(4):
            rid = f"leak_{gi}_{ri}"
            recs_leak.append(Record(id=rid, group=rid, text="neutral pebble canyon", labels={"target": cls}))
            vecs_leak.append(group_sig + 0.3 * rng_leak.normal(size=(16,)))
    run_leak = Run(records=recs_leak, tensors={"resid.last": np.stack(vecs_leak, axis=0).astype(np.float32)})
    fold_list = stats.kfold_groups(run_leak.groups(), 4, np.random.default_rng(0))
    y_leak = np.array([r.labels["target"] for r in run_leak], dtype=np.int64)
    res_leak, _ = readers.cv_oof_scores("kernel_rbf", run_leak.X(), y_leak, run_leak.groups(), 2, fold_list, boot=40, seed=0)
    assert res_leak["auroc"] > 0.90


def test_layer0_baseline_embed_vs_contextualized_l_out():
    run = make_run(n_groups=12, per_group=4, n_layers=4, width=16, signal=2.5, signal_layers=(2,), seed=33)
    # Without embed point: layer 0 is l_out-0 (contextualized, not token-only)
    l0_out = baselines.layer0_baseline(run, "target", folds=4, seed=0, boot=60)
    assert l0_out["available"] is True
    assert l0_out["token_only"] is False
    assert l0_out["contextualized"] is True
    assert l0_out["kind"] == "layer_0_out (contextualized, not token-only)"

    # With explicit embed point: uses embed (token-only)
    rng = np.random.default_rng(34)
    emb = rng.normal(size=(len(run), 16)).astype(np.float32)
    run_with_emb = Run(
        records=run.records,
        tensors={"resid.last": run.tensor("resid.last"), "embed": emb},
        manifest=run.manifest,
    )
    l0_emb = baselines.layer0_baseline(run_with_emb, "target", folds=4, seed=0, boot=60)
    assert l0_emb["available"] is True
    assert l0_emb["token_only"] is True
    assert l0_emb["contextualized"] is False
    assert l0_emb["source"] == "embed"


def test_nan_inf_rejected_across_measure_functions():
    from umbra.measure import compare, direction, erase

    run = make_run(n_groups=8, per_group=4, n_layers=3, width=12, signal=2.0, signal_layers=(1,), seed=44)
    run_clean = make_run(n_groups=8, per_group=4, n_layers=3, width=12, signal=2.0, signal_layers=(1,), seed=45)
    for bad_val in (np.nan, np.inf):
        bad_run = Run(
            records=run.records,
            tensors={"resid.last": run.tensor("resid.last").copy()},
            manifest=run.manifest,
        )
        bad_run.tensors["resid.last"][0, 2, 0] = bad_val

        with pytest.raises(ValueError, match="resid.last.*layer\\(s\\) \\[2\\]"):
            probe.probe(bad_run, "target", preset="quick")
        with pytest.raises(ValueError, match="resid.last.*layer\\(s\\) \\[2\\]"):
            erase.erase_report(bad_run, "target", reps=2)
        with pytest.raises(ValueError, match="resid.last.*layer\\(s\\) \\[2\\]"):
            score.score(bad_run, "target")
        with pytest.raises(ValueError, match="resid.last.*layer\\(s\\) \\[2\\]"):
            direction.direction(bad_run, "target")
        with pytest.raises(ValueError, match="resid.last.*layer\\(s\\) \\[2\\]"):
            compare.compare(bad_run, run_clean)
        with pytest.raises(ValueError, match="resid.last.*layer\\(s\\) \\[2\\]"):
            sensitivity.sensitivity(bad_run)


def test_probe_partial_pairs_does_not_short_circuit_text_baseline():
    """P1-3 regression: 1 identical pair + 18 unpaired leaking records must detect text leak."""
    rng = np.random.default_rng(303)
    recs = [
        Record(id="p0_pos", group="g00", text="identical neutral harbor cedar", labels={"target": 1}, pair_id="p0"),
        Record(id="p0_neg", group="g00", text="identical neutral harbor cedar", labels={"target": 0}, pair_id="p0"),
    ]
    for i in range(18):
        cls = i % 2
        cue = "pos_leak_marker alpha_signal" if cls == 1 else "neg_leak_marker omega_clean"
        recs.append(
            Record(
                id=f"u{i:02d}",
                group=f"g{(i // 2) + 1:02d}",
                text=f"neutral pebble meadow {cue}",
                labels={"target": cls},
                pair_id=None,
            )
        )
    X = rng.normal(size=(20, 4, 12)).astype(np.float32)
    run = Run(records=recs, tensors={"resid.last": X})

    rep = probe.probe(run, "target", preset="quick", folds=5, boot=50, perms=20, seed=0)
    tb = rep["baselines"]["text"]
    assert tb["available"] is True
    assert tb["by_construction"] is False
    assert tb["auroc"] > 0.85



def test_score_reader_status_needs_the_permutation_test():
    null_reads = 0
    for seed in range(12):
        run = make_run(n_groups=12, per_group=4, n_layers=None, width=20, signal=0.0, seed=500 + seed)
        res = score.score(run, "target", reader="diff_means", folds=4, seed=seed, boot=100, n_perm=60)
        assert res["reader"]["strength"]["permutation"]["method"] == "group_permutation_diff_means"
        null_reads += res["reader"]["status"] == "reads"
    assert null_reads <= 2
    sig = make_run(n_groups=12, per_group=4, n_layers=None, width=20, signal=3.0, seed=7)
    res = score.score(sig, "target", reader="diff_means", folds=4, seed=0, boot=100, n_perm=60)
    assert res["reader"]["status"] == "reads"
    assert res["reader"]["strength"]["permutation"]["p_value"] < 0.05
