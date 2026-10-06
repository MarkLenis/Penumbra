import pytest

from penumbra.mafia import engine
from penumbra.runtime.llm import MockBackend


@pytest.fixture(autouse=True)
def engine_logs(tmp_path, monkeypatch):
    """Per-game engine logs and latent vectors go to a temporary folder, not data/logs/."""
    monkeypatch.setattr(engine, "LOG_DIR", tmp_path / "logs")
    return engine.LOG_DIR


@pytest.fixture
def mock_game():
    """play(seed, **config) -> (winner, events) for one scripted game, without the browser."""
    def play(seed=0, game_id="20261006-120000-abcd-mock", **config):
        events = []
        winner, _ = engine.play_game(MockBackend(delay=0), events.append, lambda *a, **k: None,
                                     game_id, seed, config=config)
        return winner, events
    return play
