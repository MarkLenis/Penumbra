"""Umbra: open-source latent-state and KV-cache laboratory for GGUF models and saved activations."""

__version__ = "0.2.0.dev0"

from .measure.compare import compare
from .measure.direction import direction, export_cvec_gguf, extract_directions, read_cvec_gguf
from .measure.erase import LEACE, MeanErase, erase_report
from .measure.probe import PRESETS, probe
from .measure.score import score, score_records
from .measure.sensitivity import sensitivity
from .store import Record, Run, RunManifest, import_arrays
from .view import render

__all__ = [
    "LEACE",
    "MeanErase",
    "PRESETS",
    "Record",
    "Run",
    "RunManifest",
    "__version__",
    "compare",
    "direction",
    "erase_report",
    "export_cvec_gguf",
    "extract_directions",
    "import_arrays",
    "probe",
    "read_cvec_gguf",
    "render",
    "score",
    "score_records",
    "sensitivity",
]
