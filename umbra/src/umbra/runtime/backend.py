"""Unified Backend protocol and data containers for ``umbra.runtime``.

Everything above ``umbra.runtime`` (``capture``, ``doctor``, ``lens``, ``kv``,
``contrast``, ``steer``, ``serve``, ``mcp``) interacts exclusively through this
protocol, keeping all ``llama.cpp`` / ``ctypes`` details isolated inside
concrete backends (``LlamaPyBackend``, ``MockBackend``, or future backends).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

VERIFIED_LLAMA_CPP_VERSIONS: frozenset[str] = frozenset({"0.3.37"})


@dataclass(frozen=True)
class ModelInfo:
    """Static metadata describing a loaded model and runtime configuration."""

    path: str
    sha256: str
    name: str
    arch: str
    n_layer: int
    n_embd: int
    n_head: int
    n_head_kv: int
    head_dim_k: int
    head_dim_v: int
    n_vocab: int
    rms_eps: float
    tied_embeddings: bool
    quant: str
    backend_name: str
    gpu_offload: bool
    flash_attn: bool
    kv_type: str = "f16"
    llama_cpp_version: str = ""
    size_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "name": self.name,
            "arch": self.arch,
            "n_layer": int(self.n_layer),
            "n_embd": int(self.n_embd),
            "n_head": int(self.n_head),
            "n_head_kv": int(self.n_head_kv),
            "head_dim_k": int(self.head_dim_k),
            "head_dim_v": int(self.head_dim_v),
            "n_vocab": int(self.n_vocab),
            "rms_eps": float(self.rms_eps),
            "tied_embeddings": bool(self.tied_embeddings),
            "quant": self.quant,
            "backend_name": self.backend_name,
            "gpu_offload": bool(self.gpu_offload),
            "flash_attn": bool(self.flash_attn),
            "kv_type": self.kv_type,
            "llama_cpp_version": self.llama_cpp_version,
            "size_bytes": int(self.size_bytes),
        }


@dataclass
class ForwardResult:
    """Outputs captured from one forward pass over a token sequence or chunk list."""

    token_ids: list[int]
    token_texts: list[str]
    logits: np.ndarray | None = None
    resid: np.ndarray | None = None
    resid_final: np.ndarray | None = None
    embed: np.ndarray | None = None
    k: np.ndarray | None = None
    v: np.ndarray | None = None
    extra: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class GenerationResult:
    """Result of token generation (optionally capturing per-step residuals)."""

    prompt_ids: list[int]
    token_ids: list[int]
    token_texts: list[str]
    text: str
    resid: np.ndarray | None = None
    logits_last: np.ndarray | None = None
    seconds: float = 0.0


@runtime_checkable
class Backend(Protocol):
    """Protocol implemented by all Umbra model backends."""

    @property
    def info(self) -> ModelInfo: ...

    def tokenize(
        self, text: str, *, add_bos: bool = True, special: bool = True
    ) -> list[int]: ...

    def detokenize(self, token_ids: Sequence[int]) -> str: ...

    def token_pieces(self, token_ids: Sequence[int]) -> list[str]: ...

    def forward(
        self,
        tokens: Sequence[int],
        *,
        points: Sequence[str] = ("resid",),
        at: str = "last",
        capture_method: str = "cb_eval",
        return_logits: bool = True,
    ) -> ForwardResult: ...

    def forward_chunks(
        self,
        chunks: Sequence[Sequence[int]],
        *,
        points: Sequence[str] = ("resid",),
        at: str = "last",
        capture_method: str = "cb_eval",
        return_logits: bool = True,
    ) -> ForwardResult: ...

    def generate(
        self,
        tokens: Sequence[int],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: int = 0,
        capture_resid: bool = False,
        on_token: Callable[[int, str], None] | None = None,
    ) -> GenerationResult: ...

    def set_cvec(
        self,
        vectors: Mapping[int, np.ndarray] | np.ndarray | None,
        *,
        strength: float = 1.0,
        layer_start: int | None = None,
        layer_end: int | None = None,
        one_based: bool = True,
    ) -> None: ...

    def set_clamp(self, spec: Mapping[int, tuple[np.ndarray, float, float, int]] | None) -> None: ...

    def clamp_stats(self) -> tuple[int, int]: ...

    def get_output_norm(self) -> np.ndarray | None: ...

    def get_unembed_matrix(
        self, *, cache_dir: str | Path | None = None
    ) -> np.ndarray: ...

    def kv_transplant(
        self,
        prefix_src: Sequence[int],
        span_tokens: Sequence[int],
        prefix_dst: Sequence[int],
        suffix_tokens: Sequence[int],
        *,
        mode: str = "transplant",
        seed: int = 0,
    ) -> dict[str, Any]: ...

    def kv_roundtrip_check(self, tokens: Sequence[int]) -> dict[str, Any]: ...

    def close(self) -> None: ...

    def __enter__(self) -> "Backend": ...

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None: ...


def open_backend(
    model: str | Path | Backend,
    *,
    n_ctx: int = 4096,
    n_gpu_layers: int = -1,
    flash_attn: bool = False,
    n_threads: int | None = None,
) -> tuple[Backend, bool]:
    """Return ``(backend, owned)`` from a model path or an existing ``Backend``.

    If ``model`` is already a ``Backend``, returns ``(model, False)`` so the caller
    knows not to close it. If ``model`` is ``"mock"`` (or ``mock://...``), opens a
    ``MockBackend``. Otherwise loads a GGUF via ``LlamaPyBackend``.
    """
    if isinstance(model, Backend):
        return model, False
    s = str(model)
    if s == "mock" or s.startswith("mock://"):
        from .mock import MockBackend

        return MockBackend(), True
    from .llama_py import LlamaPyBackend

    return (
        LlamaPyBackend(
            s,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            flash_attn=flash_attn,
            n_threads=n_threads,
        ),
        True,
    )
