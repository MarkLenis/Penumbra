import pytest

from umbra import receiver, synthetic


def test_a_blind_receiver_reads_near_chance(twins):
    rows = synthetic.receiver_table(twins, shift=0.0)
    r = receiver.as_reader(rows, "own_M", "swap_M", boot=200)
    assert r["groups"] == 16
    assert 0.35 < r["auroc"] < 0.65
    assert r["diff_ci"][0] <= r["diff"] <= r["diff_ci"][1]


def test_a_receiver_that_uses_the_cells_reads_them(twins):
    rows = synthetic.receiver_table(twins, shift=0.3)
    assert receiver.as_reader(rows, "own_M", "swap_M")["auroc"] > 0.85


def test_other_target_is_renormalised():
    row = {"candidates": ["A", "M"], "mafioso": "M", "p3": {"probs": {"A": 0.2, "M": 0.6}, "p_mafioso": 0.75}}
    assert receiver.p_target(row, "p3", "other") == pytest.approx(0.25)
    assert receiver.p_target(row, "p3") == 0.75
    assert receiver.p_target(row, "vote_forced") is None
