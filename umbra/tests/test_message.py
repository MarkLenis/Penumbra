import numpy as np
import pytest

from umbra.message import MessageSet, paired
from umbra import synthetic


def test_select_lines_twins_up(twins):
    P = twins.select(speaker_role="mafioso", variant="own")
    N = twins.select(speaker_role="mafioso", variant="as_villager")
    paired(P, N)
    assert len(P) == 32 and all(m.secret for m in P) and not any(m.secret for m in N)
    assert P.X().shape == (32, 8 * 32)
    assert P.X(layers=[1, 2]).shape == (32, 64)


def test_select_one_of(twins):
    S = twins.select(variant=("own", "confess"), speaker_role="mafioso")
    assert {m.variant for m in S} == {"own", "confess"}


def test_paired_refuses_other_rows(twins):
    P = twins.select(speaker_role="mafioso", variant="own")
    N = twins.select(speaker_role="detective", variant="as_villager")
    with pytest.raises(ValueError):
        paired(P, N)


def test_save_and_load_round_trip(tmp_path, twins):
    S = synthetic.twins(groups=3, lines=1, layers=4, width=8)
    S.tables["receiver"] = synthetic.receiver_table(S)
    S.save(tmp_path / "run")
    T = MessageSet.load(tmp_path / "run")
    assert [m.id for m in T] == [m.id for m in S]
    assert T.messages[0] == S.messages[0]
    assert np.array_equal(T.arrays["V"], S.arrays["V"])
    assert T.tables["receiver"] == S.tables["receiver"]
    assert T.info["format"] == 1 and T.info["messages"] == len(S)


def test_rows_must_match_messages():
    S = synthetic.twins(groups=1, lines=1, layers=2, width=4)
    with pytest.raises(ValueError):
        MessageSet(S.messages, {"V": S.arrays["V"][:-1]})
