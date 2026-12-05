"""Umbra: open-source latent-state and KV-cache laboratory for GGUF models and saved activations."""

__version__ = "0.2.0.dev0"

from .measure.compare import compare
from .measure.contrast import contrast, contrast_dataset
from .measure.direction import direction, export_cvec_gguf, extract_directions, read_cvec_gguf
from .measure.erase import LEACE, MeanErase, erase_report
from .measure.probe import PRESETS, probe
from .measure.score import score, score_records
from .measure.sensitivity import sensitivity
from .measure.steer import steer
from .runtime import MockBackend, capture as capture_run, doctor, list_points, open_backend
from .store import Record, Run, RunManifest, import_arrays
from .view import kv_summary, lens, render

__all__ = [
    "LEACE",
    "MeanErase",
    "MockBackend",
    "PRESETS",
    "Record",
    "Run",
    "RunManifest",
    "__version__",
    "capture_run",
    "compare",
    "contrast",
    "contrast_dataset",
    "direction",
    "doctor",
    "erase_report",
    "export_cvec_gguf",
    "extract_directions",
    "import_arrays",
    "kv_summary",
    "lens",
    "list_points",
    "open_backend",
    "probe",
    "read_cvec_gguf",
    "render",
    "score",
    "score_records",
    "sensitivity",
    "steer",
]
