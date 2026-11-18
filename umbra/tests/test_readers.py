import numpy as np
import pytest

from umbra import readers, stats


def sides(S):
    return S.select(speaker_role="mafioso", variant="own"), S.select(speaker_role="mafioso", variant="as_villager")


@pytest.mark.parametrize("name", sorted(readers.READERS))
def test_every_reader_reads_a_clear_signal(twins, name):
    P, N = sides(twins)
    g = P.groups()
    r = readers.evaluate(readers.make(name), P.X(), N.X(), g, g, np.unique(g)[:10], paired=True)
    assert r["auroc"] > 0.9, r
    assert r["n_pos"] == r["n_neg"] == 12


@pytest.mark.parametrize("name", ["diff_means", "logistic", "kernel_rbf"])
def test_readers_stay_near_chance_without_a_signal(null_twins, name):
    P, N = sides(null_twins)
    g = P.groups()
    res = [readers.evaluate(readers.make(name), P.X(), N.X(), g, g, tr, te)["auroc"]
           for tr, te in stats.group_splits(g, 8, 5, np.random.default_rng(0))]
    assert 0.3 < np.mean(res) < 0.7


def test_layer_zero_carries_nothing(twins):
    P, N = sides(twins)
    g = P.groups()
    r = readers.evaluate(readers.DiffMeans(), P.X(layers=[0]), N.X(layers=[0]), g, g, np.unique(g)[:8])
    assert r["auroc"] == pytest.approx(0.5, abs=0.15)


def test_threshold_is_the_midpoint(twins):
    P, N = sides(twins)
    r = readers.DiffMeans().fit(P.X(), N.X())
    sp, sn = r.score(P.X()), r.score(N.X())
    assert (sp.mean() + sn.mean()) / 2 == pytest.approx(0.0, abs=1e-4)
    assert (sp > 0).mean() > 0.9 and (sn <= 0).mean() > 0.9


def test_top_k_uses_k_features(twins):
    P, N = sides(twins)
    r = readers.TopK(5).fit(P.X(), N.X())
    assert len(r.idx) == 5
    assert r.passport() == {"reader": "top_k", "linear": True, "k": 5}


def test_unknown_reader():
    with pytest.raises(ValueError):
        readers.make("lie_detector")
