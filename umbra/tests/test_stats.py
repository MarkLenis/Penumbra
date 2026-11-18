import numpy as np
import pytest

from umbra import stats


def test_auroc_basic_and_ties():
    assert stats.auroc([3, 4], [1, 2]) == 1.0
    assert stats.auroc([1, 2], [3, 4]) == 0.0
    assert stats.auroc([1, 1], [1, 1]) == 0.5
    assert stats.auroc([2, 1], [1, 0]) == pytest.approx(0.875)


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    p, n = rng.normal(1, 1, 50).round(1), rng.normal(0, 1, 40).round(1)
    assert stats.auroc(p, n) == pytest.approx(roc_auc_score(np.r_[np.ones(50), np.zeros(40)], np.r_[p, n]))


def test_group_splits_keep_groups_apart():
    g = np.repeat(np.arange(10), 3)
    for tr, te in stats.group_splits(g, 3, 5, np.random.default_rng(0)):
        assert len(tr) == 3 and len(te) == 7 and not set(tr) & set(te)


def test_boot_intervals_contain_the_estimate():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(20), 2)
    p, n = rng.normal(1, 1, 40), rng.normal(0, 1, 40)
    lo, hi = stats.boot_auroc(p, n, g, g, b=500)
    assert lo <= stats.auroc(p, n) <= hi
    lo, hi = stats.boot_mean(p, g, b=500)
    assert lo <= p.mean() <= hi
