import numpy as np
import pytest

from umbra import readers, stats, synthetic
from umbra.masks import MeanErase
from umbra.message import twin_sides


def sides(S):
    return twin_sides(S, S.info["pairs"]["M"])


def test_one_direction_equalises_the_means(twins):
    P, N = sides(twins)
    m = MeanErase(1).fit(P.X(), N.X())
    Mp, Mn = m.transform(P.X()), m.transform(N.X())
    assert Mp.shape == P.X().shape
    gap_before = np.linalg.norm((P.X().mean(0) - N.X().mean(0)) / m.sd)
    gap_after = np.linalg.norm((Mp.mean(0) - Mn.mean(0)) / m.sd)
    assert gap_after < 1e-3 * gap_before


def test_zero_directions_change_nothing(twins):
    P, N = sides(twins)
    m = MeanErase(0).fit(P.X(), N.X())
    assert np.allclose(m.transform(P.X()), P.X(), atol=1e-2)


def test_erasure_blinds_a_linear_reader_but_not_a_kernel():
    S = synthetic.twins(groups=24, lines=4, layers=4, width=16, signal=3.0, spread=4.0, noise=0.2, seed=3)
    P, N = sides(S)
    g = P.groups()
    rng = np.random.default_rng(0)
    lin, ker = [], []
    for tr_g, te_g in stats.group_splits(g, 18, 4, rng):
        tr = np.isin(g, tr_g)
        m = MeanErase(1).fit(P.X()[tr], N.X()[tr])
        Mp, Mn = m.transform(P.X()), m.transform(N.X())
        for store, name in ((lin, "logistic"), (ker, "kernel_rbf")):
            store.append(readers.evaluate(readers.make(name), Mp, Mn, g, g, tr_g, te_g)["auroc"])
    assert np.mean(lin) < 0.65
    assert np.mean(ker) > 0.75


def test_passport_names_the_limit():
    assert "non-linear" in MeanErase(2).passport()["guarantee"]
    assert MeanErase(2).passport()["k"] == 2


@pytest.mark.parametrize("k", [1, 3])
def test_k_directions_are_orthonormal(twins, k):
    P, N = sides(twins)
    m = MeanErase(k).fit(P.X(), N.X())
    W = m.W
    assert len(W) == 1 == m.passport()["directions_found"]  # one binary secret: the means are equal after one
    assert np.allclose(W @ W.T, np.eye(len(W)), atol=1e-5)
