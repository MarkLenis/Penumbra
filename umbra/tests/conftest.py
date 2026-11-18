import pytest

from umbra import synthetic


@pytest.fixture(scope="session")
def twins():
    return synthetic.twins(groups=16, lines=2, layers=8, width=32, signal=3.0, seed=0)


@pytest.fixture(scope="session")
def null_twins():
    return synthetic.twins(groups=16, lines=2, layers=8, width=32, signal=0.0, seed=1)
