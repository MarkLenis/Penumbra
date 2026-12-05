"""Umbra model runtime: Backend protocol, llama.cpp Path A, KV/cvec primitives, doctor, and capture."""
from .backend import Backend, ForwardResult, GenerationResult, ModelInfo, open_backend
from .capture import capture, estimate_capture_bytes, load_prompts_file
from .doctor import doctor
from .gpu import GpuWatch, add_cuda_dll_dirs, gpu_info
from .llama_py import LlamaPyBackend
from .mock import MockBackend
from .points import SUPPORTED_ARCHS, list_points, parse_points

__all__ = [
    "Backend",
    "ForwardResult",
    "GenerationResult",
    "GpuWatch",
    "LlamaPyBackend",
    "MockBackend",
    "ModelInfo",
    "SUPPORTED_ARCHS",
    "add_cuda_dll_dirs",
    "capture",
    "doctor",
    "estimate_capture_bytes",
    "gpu_info",
    "list_points",
    "load_prompts_file",
    "open_backend",
    "parse_points",
]
