"""Control vector (``.cvec.gguf`` / array / mapping) loader and llama.cpp adapter helpers.

Follows Track 0 invariant #5 (``SPIKE_DECISION.md``):
- Uses ``llama_set_adapter_cvec(ctx, data_ptr, len_floats, n_embd, il_start, il_end)``.
- ``data`` is a contiguous ``float32`` buffer of shape ``(n_layer - 1, n_embd)`` indexed
  from 1-based layer ``il = 1`` (``buf[il - 1]``), with inclusive range ``[il_start, il_end]``.
- ``direction.1`` in ``.cvec.gguf`` maps to ``il = 1`` (``buf[0]``).
- Passing ``NULL, 0, n_embd, -1, -1`` clears the control vector.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..measure.direction import read_cvec_gguf


def load_cvec_array(
    source: str | Path | Mapping[int, np.ndarray] | np.ndarray,
    n_layer: int,
    n_embd: int,
    *,
    strength: float = 1.0,
    layer_start: int | None = None,
    layer_end: int | None = None,
) -> tuple[np.ndarray, int, int]:
    """Build a contiguous ``float32`` ``(n_layer - 1, n_embd)`` cvec buffer and ``(il_start, il_end)``.

    Parameters
    ----------
    source:
        Either a path to a ``.cvec.gguf`` file (parsed via ``read_cvec_gguf``),
        a ``Mapping[int, np.ndarray]`` mapping layer indices to 1D vectors of length ``n_embd``,
        or a 2D ``np.ndarray`` of shape ``(n_layer - 1, n_embd)`` or ``(n_layer, n_embd)``.
    n_layer:
        Total number of transformer layers in the target model (must be ``>= 2``).
    n_embd:
        Hidden dimension of the target model.
    strength:
        Scalar multiplier applied to every vector.
    layer_start, layer_end:
        Optional inclusive 1-based layer bounds in ``[1, n_layer - 1]``. Defaults to
        ``(1, n_layer - 1)``.
    """
    L = int(n_layer)
    D = int(n_embd)
    if L < 2:
        raise ValueError(f"control vectors require n_layer >= 2 (got {L})")
    if D < 1:
        raise ValueError(f"n_embd must be >= 1 (got {D})")

    max_il = L - 1
    buf = np.zeros((max_il, D), dtype=np.float32)
    scale = float(strength)

    if isinstance(source, (str, Path)):
        _meta, tensors = read_cvec_gguf(source)
        found_any = False
        for tname, arr in tensors.items():
            if not tname.startswith("direction."):
                continue
            suffix = tname.split(".", 1)[1]
            if not suffix.isdigit():
                raise ValueError(f"invalid cvec tensor name {tname!r} in {source}")
            il = int(suffix)
            vec = np.asarray(arr, dtype=np.float32).ravel()
            if vec.shape[0] != D:
                raise ValueError(
                    f"cvec tensor {tname!r} has width {vec.shape[0]} != expected n_embd={D}"
                )
            if 1 <= il <= max_il:
                buf[il - 1] = vec * scale
                found_any = True
        if not found_any and tensors:
            raise ValueError(
                f"no direction.<il> tensors in 1..{max_il} found in {source} "
                f"(available: {sorted(tensors)})"
            )
    elif isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != D:
            raise ValueError(
                f"cvec array must have shape ({max_il}, {D}) or ({L}, {D}), got {arr.shape}"
            )
        if arr.shape[0] == max_il:
            buf[:] = arr * scale
        elif arr.shape[0] == L:
            buf[:] = arr[:max_il] * scale
        else:
            raise ValueError(
                f"cvec array row count {arr.shape[0]} incompatible with n_layer={L} (expected {max_il} or {L})"
            )
    elif isinstance(source, Mapping):
        if not source:
            raise ValueError("cvec mapping is empty")
        keys = [int(k) for k in source]
        # Auto-detect 0-based mappings (e.g. extract_directions output {0: ..., 1: ...})
        # vs 1-based llama.cpp mappings ({1: ..., 2: ...}).
        is_zero_based = 0 in keys
        for k_raw, vec_raw in source.items():
            k = int(k_raw)
            il = (k + 1) if is_zero_based else k
            vec = np.asarray(vec_raw, dtype=np.float32).ravel()
            if vec.shape[0] != D:
                raise ValueError(f"cvec layer {k} width {vec.shape[0]} != expected n_embd={D}")
            if 1 <= il <= max_il:
                buf[il - 1] = vec * scale
    else:
        raise TypeError(f"unsupported cvec source type: {type(source).__name__}")

    il_start = 1 if layer_start is None else max(1, int(layer_start))
    il_end = max_il if layer_end is None else min(max_il, int(layer_end))
    if il_start > il_end:
        raise ValueError(
            f"invalid cvec layer range [{il_start}, {il_end}] for n_layer={L} (valid 1..{max_il})"
        )

    return np.ascontiguousarray(buf, dtype=np.float32), il_start, il_end


def apply_cvec(
    L: Any,
    ctx: Any,
    buf: np.ndarray,
    n_embd: int,
    il_start: int,
    il_end: int,
) -> int:
    """Apply a contiguous float32 control vector buffer via ``llama_set_adapter_cvec``."""
    arr = np.ascontiguousarray(buf, dtype=np.float32)
    D = int(n_embd)
    if arr.size == 0 or arr.size % D != 0:
        raise ValueError(f"cvec buffer size {arr.size} must be a positive multiple of n_embd={D}")
    ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    rc = int(L.llama_set_adapter_cvec(ctx, ptr, int(arr.size), D, int(il_start), int(il_end)))
    if rc != 0:
        raise RuntimeError(f"llama_set_adapter_cvec failed with rc={rc}")
    return rc


def clear_cvec(L: Any, ctx: Any, n_embd: int) -> int:
    """Clear any active control vector on ``ctx``."""
    rc = int(L.llama_set_adapter_cvec(ctx, None, 0, int(n_embd), -1, -1))
    if rc != 0:
        raise RuntimeError(f"llama_set_adapter_cvec(clear) failed with rc={rc}")
    return rc
