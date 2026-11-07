"""GpuWatch without a GPU: which watchers start on Windows and elsewhere, and what the peak means."""
import pytest

from penumbra.runtime import gpu


@pytest.fixture
def watch(monkeypatch):
    started = []

    class FakeThread:
        def __init__(self, target, daemon):
            self.target = target

        def start(self):
            started.append(self.target.__name__)

    monkeypatch.setattr(gpu.threading, "Thread", FakeThread)
    w = object.__new__(gpu.GpuWatch)  # skip NVML
    w.__dict__.update(ok=True, name="fake", used=0, peak=20 * gpu.GIB, baseline=0, total=40 * gpu.GIB,
                      budget=38 * gpu.GIB, proc=None, proc_peak=0, shared=None, shared_baseline=None, problem=None)
    return w, started


def test_the_shared_memory_watch_runs_on_windows_only(watch, monkeypatch):
    w, started = watch
    monkeypatch.setattr(gpu.os, "name", "posix")
    w.start()
    assert started == ["_poll_nvml"]  # no PowerShell on Linux (it crashed the thread on Colab)
    assert w.snapshot()["proc_peak_gib"] == 20.0  # the whole GPU's peak, not 0
    started.clear()
    monkeypatch.setattr(gpu.os, "name", "nt")
    w.start()
    assert started == ["_poll_nvml", "_poll_shared"]
    assert w.snapshot()["proc_peak_gib"] == 0.0  # the process's own counter, not sampled yet
