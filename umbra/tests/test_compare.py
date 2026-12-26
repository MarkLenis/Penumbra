"""Unit tests for ``umbra.measure.compare``."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from umbra.measure.compare import compare
from umbra.store.run import Run
from umbra.store.schema import Record, RunManifest


def _make_run(
    *,
    n_groups: int = 8,
    per_group: int = 6,
    n_layers: int = 4,
    dim: int = 24,
    seed: int = 42,
    signal_scale: float = 4.0,
    run_name: str = "run_a",
    include_logits: bool = True,
    include_tokens: bool = True,
    flat_2d: bool = False,
) -> Run:
    rng = np.random.default_rng(seed)
    n = n_groups * per_group
    records: list[Record] = []
    tokens: list[dict] = []
    y = np.zeros(n, dtype=np.int8)

    for g in range(n_groups):
        for j in range(per_group):
            idx = g * per_group + j
            lbl = 1 if j < per_group // 2 else 0
            y[idx] = lbl
            records.append(
                Record(
                    id=f"rec_{idx:03d}",
                    group=f"g{g}",
                    text=f"Prompt {idx} in group {g} class {lbl}",
                    labels={"secret": bool(lbl)},
                    n_tokens=4,
                )
            )
            tokens.append({"id": f"rec_{idx:03d}", "token_ids": [10, 20 + g, 30 + j, 40 + lbl]})

    if flat_2d:
        X = rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float32)
        direction = np.zeros(dim, dtype=np.float32)
        direction[:4] = 0.5
        X[y == 1] += signal_scale * direction
    else:
        X = rng.normal(0.0, 1.0, size=(n, n_layers, dim)).astype(np.float32)
        direction = np.zeros(dim, dtype=np.float32)
        direction[:4] = 0.5
        for l in range(n_layers):
            X[y == 1, l] += (signal_scale * (0.5 + 0.5 * l / max(1, n_layers - 1))) * direction

    tensors: dict[str, np.ndarray] = {"resid.last": X}
    if include_logits:
        logits = rng.normal(0.0, 2.0, size=(n, 32)).astype(np.float32)
        tensors["logits"] = logits

    return Run(
        records=records,
        tensors=tensors,
        manifest=RunManifest(run=run_name, primary="resid.last", model={"name": "mock-model"}),
        tokens=tokens if include_tokens else None,
    )


def test_compare_identical_runs():
    run_a = _make_run(seed=7, run_name="fp16")
    # Shuffled copy of run_a to verify alignment by Record.id
    perm = list(reversed(range(len(run_a))))
    run_b = run_a.take(perm)
    run_b.manifest.run = "fp16_shuffled"

    res = compare(run_a, run_b, label="secret", folds=4, boot=200, seed=0)

    assert res["what"] == "compare"
    assert res["point"] == "resid.last"
    assert res["n_layers"] == 4
    assert res["alignment"]["aligned"] == len(run_a)
    assert res["alignment"]["only_in_a"] == 0
    assert res["alignment"]["only_in_b"] == 0
    assert res["alignment"]["text_match_rate"] == pytest.approx(1.0)
    assert res["alignment"]["token_match_rate"] == pytest.approx(1.0)

    ov = res["drift"]["overall"]
    assert ov["cosine"] == pytest.approx(1.0, abs=1e-6)
    assert ov["rel_error"] == pytest.approx(0.0, abs=1e-6)
    assert len(res["drift"]["by_layer"]) == 4
    for row in res["drift"]["by_layer"]:
        assert row["cosine"] == pytest.approx(1.0, abs=1e-6)
        assert row["rel_error"] == pytest.approx(0.0, abs=1e-6)

    tr = res["probe_transfer"]
    assert tr is not None
    assert tr["overall"]["auroc_a"] > 0.90
    assert tr["overall"]["auroc_b"] == pytest.approx(tr["overall"]["auroc_a"], abs=1e-12)
    assert tr["overall"]["transfer_a_to_b"] == pytest.approx(tr["overall"]["auroc_b"], abs=1e-12)
    assert tr["overall"]["transfer_gap"] == pytest.approx(0.0, abs=1e-12)
    assert tr["overall"]["direction_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert len(tr["by_layer"]) == 4
    for row in tr["by_layer"]:
        assert row["transfer_gap"] == pytest.approx(0.0, abs=1e-12)
        assert row["direction_cosine"] == pytest.approx(1.0, abs=1e-6)

    lg = res["logits"]
    assert lg["available"] is True
    assert lg["top1_agreement"] == pytest.approx(1.0)
    assert lg["kl_divergence"] == pytest.approx(0.0, abs=1e-12)
    assert "nearly identical" in res["verdict"].lower()


def test_compare_capture_logits_last_baseline():
    run_a = _make_run(n_groups=6, per_group=4, seed=29, include_logits=False)
    logits_a = np.arange(len(run_a) * 32, dtype=np.float32).reshape(len(run_a), 32)
    logits_b = logits_a.copy()
    logits_b[:, 0] += 1.0
    run_a.tensors["logits.last"] = logits_a
    run_b = Run(
        records=list(run_a.records),
        tensors={"resid.last": run_a.tensor("resid.last").copy(), "logits.last": logits_b},
        manifest=RunManifest(run="captured_b", primary="resid.last"),
        tokens=list(run_a.tokens or []),
    )

    res = compare(run_a, run_b, folds=4, boot=100, seed=0)

    assert res["logits"]["available"] is True
    assert res["logits"]["n"] == len(run_a)
    assert res["logits"]["vocab_size"] == 32
    assert res["logits"]["top1_agreement"] == pytest.approx(1.0)
    assert res["logits"]["kl_divergence"] > 0.0


def test_compare_noisy_quantized_run():
    run_a = _make_run(seed=11, run_name="q8_0")
    rng = np.random.default_rng(99)

    X_b = run_a.tensor("resid.last").copy()
    # Mild quantization noise everywhere, heavy distortion on layer 2 (orthogonal rotation + noise)
    X_b += rng.normal(0.0, 0.15, size=X_b.shape).astype(np.float32)
    # Permute coordinates on layer 2 so probe transfer breaks on layer 2
    X_b[:, 2, :] = np.roll(X_b[:, 2, :], shift=8, axis=1) + rng.normal(0.0, 1.5, size=(len(run_a), X_b.shape[2])).astype(np.float32)

    logits_b = run_a.tensor("logits") + rng.normal(0.0, 1.5, size=run_a.tensor("logits").shape).astype(np.float32)

    run_b = Run(
        records=list(run_a.records),
        tensors={"resid.last": X_b, "logits": logits_b},
        manifest=RunManifest(run="q4_k_m", primary="resid.last"),
        tokens=list(run_a.tokens or []),
    )

    res = compare(run_a, run_b, label="secret", folds=4, boot=200, seed=0)

    assert res["drift"]["overall"]["cosine"] < 0.99
    assert res["drift"]["overall"]["rel_error"] > 0.05
    assert res["drift"]["worst_layer_cosine"]["layer"] == 2
    assert res["drift"]["worst_layer_rel_error"]["layer"] == 2

    # Layer 2 probe transfer should drop sharply and have low direction cosine
    tr_l2 = res["probe_transfer"]["by_layer"][2]
    assert tr_l2["direction_cosine"] < 0.5
    assert tr_l2["transfer_a_to_b"] < tr_l2["auroc_a"] - 0.15

    # Logits drift detected
    assert res["logits"]["available"] is True
    assert res["logits"]["kl_divergence"] > 0.05
    assert res["logits"]["top1_agreement"] < 1.0


def test_compare_partial_overlap_and_mismatches():
    run_a = _make_run(n_groups=4, per_group=4, seed=3, run_name="a")
    # Keep records 2..15 from run_a, add 2 extra records only in run_b
    sub = run_a.take(list(range(2, len(run_a))))
    recs_b = [Record.from_dict(r.to_dict()) for r in sub.records]
    toks_b = [dict(t) for t in (sub.tokens or [])]

    # Mutate text on record 0, token_ids on record 1, and label on record 2
    recs_b[0].text = "DIFFERENT TEXT"
    toks_b[1] = {"id": recs_b[1].id, "token_ids": [999, 998, 997]}
    recs_b[2].labels["secret"] = not recs_b[2].labels["secret"]

    extra_recs = [
        Record(id="extra_1", group="g_extra", text="extra 1", labels={"secret": True}),
        Record(id="extra_2", group="g_extra", text="extra 2", labels={"secret": False}),
    ]
    X_b = np.concatenate([sub.tensor("resid.last"), np.zeros((2, 4, 24), dtype=np.float32)], axis=0)
    L_b = np.concatenate([sub.tensor("logits"), np.zeros((2, 32), dtype=np.float32)], axis=0)
    toks_b.extend([{"id": "extra_1", "token_ids": [1]}, {"id": "extra_2", "token_ids": [2]}])

    run_b = Run(
        records=recs_b + extra_recs,
        tensors={"resid.last": X_b, "logits": L_b},
        manifest=RunManifest(run="b", primary="resid.last"),
        tokens=toks_b,
    )

    res = compare(run_a, run_b, label="secret", folds=4, boot=100, seed=0)
    assert res["alignment"]["aligned"] == 14
    assert res["alignment"]["only_in_a"] == 2
    assert res["alignment"]["only_in_b"] == 2
    assert res["alignment"]["text_match_rate"] == pytest.approx(13 / 14)
    assert res["alignment"]["token_match_rate"] == pytest.approx(13 / 14)
    joined_warnings = " | ".join(res["warnings"]).lower()
    assert "partial id overlap" in joined_warnings
    assert "text differs" in joined_warnings
    assert "tokenization differs" in joined_warnings
    assert "disagrees" in joined_warnings


def test_compare_2d_flat_tensors():
    run_a = _make_run(n_groups=6, per_group=4, flat_2d=True, include_logits=False, include_tokens=False)
    X_b = run_a.tensor("resid.last") + 0.05
    run_b = Run(
        records=list(run_a.records),
        tensors={"resid.last": X_b},
        manifest=RunManifest(run="run_b_2d", primary="resid.last"),
    )

    res = compare(run_a, run_b, label="secret", folds=4, boot=100, seed=0)
    assert res["n_layers"] == 1
    assert len(res["drift"]["by_layer"]) == 1
    assert res["drift"]["by_layer"][0]["layer"] == 0
    assert res["alignment"]["token_match_rate"] is None
    assert res["logits"]["available"] is False
    assert res["probe_transfer"] is not None
    assert len(res["probe_transfer"]["by_layer"]) == 1
    assert res["probe_transfer"]["by_layer"][0]["layer"] == 0


def test_compare_validation_errors():
    run_a = _make_run(n_groups=2, per_group=2, include_logits=False)
    # Only 1 shared ID -> ValueError
    only_one = run_a.take([0])
    with pytest.raises(ValueError, match="fewer than 2 shared"):
        compare(run_a, only_one)

    # Shape mismatch -> ValueError
    wrong_shape = Run(
        records=list(run_a.records),
        tensors={"resid.last": np.zeros((len(run_a), 4, 12), dtype=np.float32)},
        manifest=RunManifest(run="bad_shape", primary="resid.last"),
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        compare(run_a, wrong_shape)

    # Missing point -> ValueError
    with pytest.raises(ValueError, match="must exist in both"):
        compare(run_a, run_a, point="nonexistent.point")


def test_compare_masked_neginf_logits_zero_kl_and_no_warnings():
    run_a = _make_run(n_groups=6, per_group=4, seed=13, include_logits=True)
    logits = run_a.tensor("logits").copy()
    # Mask half the vocabulary with -inf (top-k / forbidden-token masking)
    logits[:, ::2] = -np.inf
    run_a.tensors["logits"] = logits
    run_b = Run(
        records=list(run_a.records),
        tensors={"resid.last": run_a.tensor("resid.last").copy(), "logits": logits.copy()},
        manifest=RunManifest(run="run_b_masked", primary="resid.last"),
        tokens=list(run_a.tokens or []),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = compare(run_a, run_b, folds=4, boot=100, seed=0)

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == []
    lg = res["logits"]
    assert lg["available"] is True
    assert lg["top1_agreement"] == pytest.approx(1.0)
    assert lg["kl_divergence"] == pytest.approx(0.0, abs=1e-12)
    assert lg["kl_max"] == pytest.approx(0.0, abs=1e-12)
    assert lg["kl_divergence_ci"] == [pytest.approx(0.0, abs=1e-12), pytest.approx(0.0, abs=1e-12)]

    # Disjoint support (q == 0 where p > 0) -> +inf KL without crashing boot_mean or emitting RuntimeWarning
    logits_disjoint = logits.copy()
    logits_disjoint[0, 1] = -np.inf
    run_c = Run(
        records=list(run_a.records),
        tensors={"resid.last": run_a.tensor("resid.last").copy(), "logits": logits_disjoint},
        manifest=RunManifest(run="run_c_disjoint", primary="resid.last"),
        tokens=list(run_a.tokens or []),
    )
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        res_inf = compare(run_a, run_c, folds=4, boot=100, seed=0)

    runtime_warns2 = [w for w in caught2 if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns2 == []
    assert math.isinf(res_inf["logits"]["kl_divergence"]) and res_inf["logits"]["kl_divergence"] > 0
    assert math.isinf(res_inf["logits"]["kl_max"]) and res_inf["logits"]["kl_max"] > 0
    assert any("+inf" in w for w in res_inf["warnings"])


def test_compare_small_norm_tensors_not_biased_to_zero():
    run_a = _make_run(n_groups=6, per_group=4, n_layers=2, dim=16, seed=17, include_logits=False)
    small_X = (run_a.tensor("resid.last") * np.float32(1e-7)).astype(np.float32)
    run_a.tensors["resid.last"] = small_X
    run_b = Run(
        records=list(run_a.records),
        tensors={"resid.last": small_X.copy()},
        manifest=RunManifest(run="small_b", primary="resid.last"),
        tokens=list(run_a.tokens or []),
    )

    res = compare(run_a, run_b, label="secret", folds=4, boot=100, seed=0)
    assert res["drift"]["overall"]["cosine"] == pytest.approx(1.0, abs=1e-6)
    assert res["drift"]["overall"]["rel_error"] == pytest.approx(0.0, abs=1e-6)
    assert res["probe_transfer"]["overall"]["direction_cosine"] == pytest.approx(1.0, abs=1e-6)
    for row in res["drift"]["by_layer"]:
        assert row["cosine"] == pytest.approx(1.0, abs=1e-6)


def test_compare_json_safe_numpy_scalar_labels_and_raw_direction_cosine():
    run_a = _make_run(n_groups=6, per_group=4, n_layers=2, dim=16, seed=23, include_logits=False)
    # Use NumPy scalar labels (np.int64) to verify JSON serialization safety
    for r in run_a.records:
        r.labels["secret"] = np.int64(1 if r.labels["secret"] else 0)

    # Construct run_b with identical raw class-mean difference (mean_pos - mean_neg)
    # but 20x wider within-class variance on channel 0 (which would distort z-scored ra.w vs rb.w)
    X_a = run_a.tensor("resid.last")
    X_b = X_a.copy()
    y = np.array([int(r.labels["secret"]) for r in run_a.records])
    for cls in (0, 1):
        m = y == cls
        c0 = X_b[m, :, 0]
        X_b[m, :, 0] = c0.mean(axis=0, keepdims=True) + 20.0 * (c0 - c0.mean(axis=0, keepdims=True))

    run_b = Run(
        records=[Record.from_dict(r.to_dict()) for r in run_a.records],
        tensors={"resid.last": X_b},
        manifest=RunManifest(run="run_b_scaled_var", primary="resid.last"),
    )
    for r in run_b.records:
        r.labels["secret"] = np.int64(r.labels["secret"])

    res = compare(run_a, run_b, label="secret", folds=4, boot=80, seed=0)
    # JSON serialization must succeed without TypeError on numpy scalars
    serialized = json.dumps(res)
    assert isinstance(serialized, str)
    assert type(res["probe_transfer"]["pos_value"]) is int
    assert type(res["probe_transfer"]["neg_value"]) is int
    # Raw-space direction cosine is invariant to zero-mean within-class variance scaling
    assert res["probe_transfer"]["overall"]["direction_cosine"] == pytest.approx(1.0, abs=1e-5)
