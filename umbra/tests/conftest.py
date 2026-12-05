import pytest

from umbra import synthetic


@pytest.fixture(scope="session")
def twins():
    return synthetic.twins(groups=16, lines=2, layers=8, width=32, signal=3.0, seed=0)


@pytest.fixture(scope="session")
def null_twins():
    return synthetic.twins(groups=16, lines=2, layers=8, width=32, signal=0.0, seed=1)


@pytest.fixture(autouse=True)
def _no_running_server(tmp_path_factory, monkeypatch):
    """Tests never find or write the user's ``umbra serve`` state file (``~/.umbra/serve.json``)."""
    monkeypatch.setenv("UMBRA_HOME", str(tmp_path_factory.mktemp("umbra_home")))
    monkeypatch.delenv("UMBRA_SERVER", raising=False)
