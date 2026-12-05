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
    """Lightweight context manager and sampler recording peak VRAM used, budget, and spill."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        budget_gib: float = 6.5,
        spill_mib: float = 256.0,
        poll_interval_s: float = 0.0,
        pid: int | None = None,
        query_fn: Any | None = None,
    ) -> None:
        self._device_index = int(device_index)
        self.budget_gib = float(budget_gib)
        self.spill_mib = float(spill_mib)
        self.pid = int(pid) if pid is not None else os.getpid()
        self._poll_interval_s = float(poll_interval_s)
        self._custom_query = query_fn is not None
        self._query_fn = query_fn or (lambda: gpu_info(device_index=self._device_index))
        self.start: dict[str, Any] | None = None
        self.end: dict[str, Any] | None = None
        self.peak_used_mib: float | None = None
        self.min_free_mib: float | None = None
        self.proc_dedicated_mib: float | None = None
        self.proc_peak_mib: float | None = None
        self.shared_mib: float | None = None
        self.shared_baseline_mib: float | None = None
        self.problem: str | None = None
        self.samples: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._shared_thread: threading.Thread | None = None
        self._shared_proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def mark_loaded(self) -> None:
        """Baseline Windows shared GPU memory after model load; later growth flags spill."""
        with self._lock:
            self.shared_baseline_mib = self.shared_mib

    def sample(self) -> dict[str, Any] | None:
        """Take one VRAM measurement and update peak used, min free, and budget trackers."""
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
            if (
                self.proc_dedicated_mib is None
                and self.budget_gib > 0.0
                and (used / 1024.0) > self.budget_gib
                and self.problem is None
            ):
                self.problem = (
                    f"over budget: {used / 1024.0:.2f} GiB used on the GPU > {self.budget_gib:.1f} GiB"
                )
        return snap

    def _poll_loop(self) -> None:
        while not self._stop.wait(self._poll_interval_s):
            self.sample()

    def _poll_shared(self) -> None:
        pid = self.pid
        ps = (
            "while ($true) { try { "
            f"$s = (Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Shared Usage',"
            f"'\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage' -ErrorAction Stop).CounterSamples; "
            "$s | ForEach-Object { '{0}|{1}|{2}' -f $_.Path, $_.InstanceName, [int64]$_.CookedValue } ; 'END' "
            "} catch { 'END' } ; Start-Sleep -Seconds 2 }"
        )
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=0x08000000,
            )
        except OSError:
            return
        self._shared_proc = proc
        mib = 1024.0 * 1024.0
        rows: dict[str, dict[str, int]] = {}
        try:
            if proc.stdout is None:
                return
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                s = line.strip()
                if s != "END":
                    parts = s.split("|")
                    if len(parts) == 3:
                        path, inst, val = parts
                        kind = "shared" if "shared usage" in path.lower() else "dedicated"
                        try:
                            rows.setdefault(inst, {})[kind] = int(val)
                        except ValueError:
                            pass
                    continue
                if rows:
                    nv = max(rows.values(), key=lambda r: r.get("dedicated", 0))
                    shared_mib = float(nv.get("shared", 0)) / mib
                    ded_mib = float(nv.get("dedicated", 0)) / mib
                    with self._lock:
                        self.shared_mib = round(shared_mib, 2)
                        if self.shared_baseline_mib is None:
                            self.shared_baseline_mib = self.shared_mib
                        self.proc_dedicated_mib = round(ded_mib, 2)
                        if self.proc_peak_mib is None or ded_mib > self.proc_peak_mib:
                            self.proc_peak_mib = round(ded_mib, 2)
                        if (
                            self.budget_gib > 0.0
                            and (ded_mib / 1024.0) > self.budget_gib
                            and self.problem is None
                        ):
                            self.problem = (
                                f"over budget: process uses {ded_mib / 1024.0:.2f} GiB VRAM "
                                f"> {self.budget_gib:.1f} GiB"
                            )
                        if (
                            self.shared_baseline_mib is not None
                            and (shared_mib - self.shared_baseline_mib) > self.spill_mib
                            and self.problem is None
                        ):
                            self.problem = (
                                f"spill: {shared_mib - self.shared_baseline_mib:.0f} MiB moved to "
                                "shared system RAM (out of VRAM)"
                            )
                rows = {}
        finally:
            try:
                proc.terminate()
            except Exception:
                pass

    def __enter__(self) -> "GpuWatch":
        self._stop.clear()
        self.sample()
        if self._poll_interval_s > 0.0:
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
            if sys.platform == "win32" and not self._custom_query:
                self._shared_thread = threading.Thread(target=self._poll_shared, daemon=True)
                self._shared_thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._shared_proc is not None:
            try:
                self._shared_proc.terminate()
            except Exception:
                pass
            self._shared_proc = None
        if self._thread is not None:
            self._thread.join(timeout=max(0.5, self._poll_interval_s * 2.0))
            self._thread = None
        if self._shared_thread is not None:
            self._shared_thread.join(timeout=1.0)
            self._shared_thread = None
        self.sample()

    @property
    def delta_used_mib(self) -> float | None:
        if self.start is None or self.end is None:
            return None
        return round(float(self.end["used_mib"]) - float(self.start["used_mib"]), 2)

    @property
    def shared_delta_mib(self) -> float | None:
        if self.shared_baseline_mib is None or self.shared_mib is None:
            return None
        return round(float(self.shared_mib - self.shared_baseline_mib), 2)

    def to_dict(self) -> dict[str, Any]:
        ref = self.end or self.start
        spill_detected = bool(self.problem and self.problem.startswith("spill:"))
        common = {
            "budget_gib": self.budget_gib,
            "spill_mib": self.spill_mib,
            "proc_peak_mib": self.proc_peak_mib,
            "shared_mib": self.shared_mib,
            "shared_delta_mib": self.shared_delta_mib,
            "spill_detected": spill_detected,
            "problem": self.problem,
            "samples": self.samples,
        }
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
                **common,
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
            **common,
        }
