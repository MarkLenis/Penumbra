"""Windows CUDA DLL discovery and lightweight GPU telemetry for ``umbra.runtime``."""
from __future__ import annotations

import os
import site
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

# Keep Windows os.add_dll_directory handles alive for the lifetime of the process.
_DLL_DIR_HANDLES: list[Any] = []
_ADDED_DIRS: list[str] = []
_ADDED_SET: set[str] = set()


def _candidate_cuda_dirs() -> list[Path]:
    """Return existing CUDA DLL directories in search order (Windows only)."""
    roots: list[Path] = []
    seen_roots: set[str] = set()

    def _add_root(p: str | Path) -> None:
        if not p:
            return
        try:
            rp = Path(p).resolve()
        except OSError:
            return
        key = os.path.normcase(str(rp))
        if key not in seen_roots and rp.is_dir():
            seen_roots.add(key)
            roots.append(rp)

    for entry in sys.path:
        _add_root(entry)
    try:
        for entry in site.getsitepackages():
            _add_root(entry)
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            _add_root(user_site)
    except Exception:
        pass

    found: list[Path] = []
    seen_dirs: set[str] = set()

    def _collect(d: Path) -> None:
        if not d.is_dir():
            return
        try:
            rd = d.resolve()
        except OSError:
            return
        key = os.path.normcase(str(rd))
        if key not in seen_dirs:
            seen_dirs.add(key)
            found.append(rd)

    # Scan nvidia/*/bin and nvidia/*/bin/x86_64 (CUDA 12 and CUDA 13 wheels).
    for root in roots:
        nv = root / "nvidia"
        if not nv.is_dir():
            continue
        for sub in sorted(nv.glob("*/bin/x86_64")):
            _collect(sub)
        for sub in sorted(nv.glob("*/bin")):
            _collect(sub)

    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        cp = Path(cuda_path)
        _collect(cp / "bin" / "x64")
        _collect(cp / "bin")

    return found


def add_cuda_dll_dirs() -> list[str]:
    """Register NVIDIA/CUDA DLL directories on Windows via ``os.add_dll_directory`` and ``PATH``.

    Safe to call multiple times (idempotent) and a no-op returning ``[]`` on non-Windows OSes.
    Must be called before importing ``llama_cpp`` so ``ggml-cuda.dll`` can resolve
    ``cublas64_13.dll``, ``cublasLt64_13.dll``, and ``cudart64_13.dll``.
    """
    if sys.platform != "win32":
        return []

    path_entries = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    path_norm = {os.path.normcase(p) for p in path_entries}
    add_dll = getattr(os, "add_dll_directory", None)

    for d in _candidate_cuda_dirs():
        ds = str(d)
        key = os.path.normcase(ds)
        if key not in _ADDED_SET:
            if add_dll is not None:
                try:
                    _DLL_DIR_HANDLES.append(add_dll(ds))
                except OSError:
                    pass
            _ADDED_SET.add(key)
            _ADDED_DIRS.append(ds)
        if key not in path_norm:
            path_entries.insert(0, ds)
            path_norm.add(key)

    os.environ["PATH"] = os.pathsep.join(path_entries)
    return list(_ADDED_DIRS)


def _gpu_info_pynvml(device_index: int = 0) -> dict[str, Any] | None:
    try:
        import pynvml  # type: ignore[import-not-found]
    except Exception:
        return None
    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        raw_drv = pynvml.nvmlSystemGetDriverVersion()
        driver = raw_drv.decode("utf-8", errors="replace") if isinstance(raw_drv, bytes) else str(raw_drv)
        mib = 1024.0 * 1024.0
        return {
            "name": name,
            "used_mib": round(float(mem.used) / mib, 2),
            "free_mib": round(float(mem.free) / mib, 2),
            "total_mib": round(float(mem.total) / mib, 2),
            "driver": driver,
        }
    except Exception:
        return None
    finally:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def _gpu_info_smi(device_index: int = 0) -> dict[str, Any] | None:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.free,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if device_index < 0 or device_index >= len(lines):
        return None
    parts = [p.strip() for p in lines[device_index].split(",")]
    if len(parts) < 5:
        return None
    try:
        return {
            "name": parts[0],
            "used_mib": round(float(parts[1]), 2),
            "free_mib": round(float(parts[2]), 2),
            "total_mib": round(float(parts[3]), 2),
            "driver": parts[4],
        }
    except ValueError:
        return None


def gpu_info(device_index: int = 0) -> dict[str, Any] | None:
    """Query GPU name, VRAM used/free/total (MiB), and driver version.

    Uses optional ``pynvml`` first, falling back to ``nvidia-smi``. Returns ``None``
    when no NVIDIA GPU or query tool is available.
    """
    info = _gpu_info_pynvml(device_index=device_index)
    if info is not None:
        return info
    return _gpu_info_smi(device_index=device_index)


class GpuWatch:
    """Lightweight context manager and sampler recording peak VRAM used & min free MiB."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        poll_interval_s: float = 0.0,
        query_fn: Any | None = None,
    ) -> None:
        self._device_index = int(device_index)
        self._poll_interval_s = float(poll_interval_s)
        self._query_fn = query_fn or (lambda: gpu_info(device_index=self._device_index))
        self.start: dict[str, Any] | None = None
        self.end: dict[str, Any] | None = None
        self.peak_used_mib: float | None = None
        self.min_free_mib: float | None = None
        self.samples: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def sample(self) -> dict[str, Any] | None:
        """Take one VRAM measurement and update peak used / min free trackers."""
        snap = self._query_fn()
        if snap is None:
            return None
        used = float(snap["used_mib"])
        free = float(snap["free_mib"])
        with self._lock:
            self.samples += 1
            if self.start is None:
                self.start = snap
            self.end = snap
            if self.peak_used_mib is None or used > self.peak_used_mib:
                self.peak_used_mib = used
            if self.min_free_mib is None or free < self.min_free_mib:
                self.min_free_mib = free
        return snap

    def _poll_loop(self) -> None:
        while not self._stop.wait(self._poll_interval_s):
            self.sample()

    def __enter__(self) -> "GpuWatch":
        self._stop.clear()
        self.sample()
        if self._poll_interval_s > 0.0:
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=max(0.5, self._poll_interval_s * 2.0))
            self._thread = None
        self.sample()

    @property
    def delta_used_mib(self) -> float | None:
        if self.start is None or self.end is None:
            return None
        return round(float(self.end["used_mib"]) - float(self.start["used_mib"]), 2)

    def to_dict(self) -> dict[str, Any]:
        ref = self.end or self.start
        if ref is None:
            return {
                "available": False,
                "name": None,
                "driver": None,
                "start_used_mib": None,
                "end_used_mib": None,
                "peak_used_mib": None,
                "min_free_mib": None,
                "delta_used_mib": None,
                "total_mib": None,
                "samples": self.samples,
            }
        return {
            "available": True,
            "name": ref["name"],
            "driver": ref["driver"],
            "start_used_mib": float(self.start["used_mib"]) if self.start else None,
            "end_used_mib": float(self.end["used_mib"]) if self.end else None,
            "peak_used_mib": self.peak_used_mib,
            "min_free_mib": self.min_free_mib,
            "delta_used_mib": self.delta_used_mib,
            "total_mib": float(ref["total_mib"]),
            "samples": self.samples,
        }
