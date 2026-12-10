"""Control vector (``.cvec.gguf`` / array / mapping) loader and llama.cpp adapter helpers.

Follows Track 0 invariant #5 (``docs/dev/SPIKE_DECISION.md``):
- Uses ``llama_set_adapter_cvec(ctx, data_ptr, len_floats, n_embd, il_start, il_end)``.
- ``data`` is a contiguous ``float32`` buffer of shape ``(n_layer - 1, n_embd)`` indexed
  from 1-based layer ``il = 1`` (``buf[il - 1]``), with inclusive range ``[il_start, il_end]``.
- Row ``buf[il - 1]`` is added to the output of 0-based block ``il`` (graph node ``l_out-il``,
  which is the input of block ``il + 1``). The output of block 0 is never steered, and
  ``il = n_layer`` does not exist.
- ``direction.1`` in ``.cvec.gguf`` maps to ``il = 1`` (``buf[0]``, added to ``l_out-1``).
  ``cvector-generator`` and ``umbra direction`` write the direction measured at ``l_out-l`` as
  ``direction.{l+1}``, so it lands one block later than where it was measured, and a direction
  measured at the last block (``direction.{n_layer}``) is dropped.
- Passing ``NULL, 0, n_embd, -1, -1`` clears the control vector.
"""
from __future__ import annotations

import ctypes
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..measure.direction import read_cvec_gguf


def _warn_dropped_last_layer(n_layer: int) -> None:
    warnings.warn(
        f"llama.cpp llama_set_adapter_cvec only takes direction.1..direction.{n_layer - 1} "
        f"(added to l_out-1..l_out-{n_layer - 1}); the non-zero direction.{n_layer} "
        f"(measured at the last layer, l_out-{n_layer - 1}) was dropped.",
        UserWarning,
        stacklevel=3,
    )


def load_cvec_array(
    source: str | Path | Mapping[int, np.ndarray] | np.ndarray,
    n_layer: int,
    n_embd: int,
    *,
    strength: float = 1.0,
    layer_start: int | None = None,
    layer_end: int | None = None,
    one_based: bool = True,
) -> tuple[np.ndarray, int, int]:
    """Build a contiguous ``float32`` ``(n_layer - 1, n_embd)`` cvec buffer and ``(il_start, il_end)``.

    Conventions (matching ``llama.cpp``'s ``llama_set_adapter_cvec``):
    - ``buf`` has shape ``(n_layer - 1, n_embd)`` where row ``i`` corresponds to 1-based layer
      ``il = i + 1`` and is added to the output of 0-based block ``il`` (``l_out-il``).
    - ``layer_start`` and ``layer_end`` are inclusive **1-based** bounds in ``[1, n_layer - 1]``
      (defaulting to ``(1, n_layer - 1)``).
    - ``il == n_layer`` has no row: a direction measured at the last block (``direction.{n_layer}``,
      or row ``n_layer - 1`` of an ``(n_layer, n_embd)`` array) cannot be applied. A non-zero one
      emits an explicit ``UserWarning`` and is dropped.
    - For ``Mapping[int, np.ndarray]`` and ``.cvec.gguf`` inputs, indexing is controlled
      explicitly by ``one_based`` (default ``True``, matching ``direction.1..direction.(L-1)``)
      or explicit GGUF metadata (``umbra.one_based`` / ``controlvector.one_based``) when present;
      keys are never guessed from key ``0`` presence. Pass ``one_based=False`` for 0-based
      mappings (such as ``extract_directions()`` output).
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
    dropped_last_nonzero = False

    if isinstance(source, (str, Path)):
        meta, tensors = read_cvec_gguf(source)
        meta_one_based = meta.get("umbra.one_based", meta.get("controlvector.one_based"))
        eff_one_based = bool(meta_one_based) if meta_one_based is not None else bool(one_based)
        found_any = False
        for tname, arr in tensors.items():
            if not tname.startswith("direction."):
                continue
            suffix = tname.split(".", 1)[1]
            if not suffix.isdigit():
                raise ValueError(f"invalid cvec tensor name {tname!r} in {source}")
            raw_idx = int(suffix)
            if eff_one_based and raw_idx == 0:
                raise ValueError(
                    f"cvec file {source} contains 0-based tensor {tname!r} while one_based=True; "
                    "pass one_based=False or export with one_based=True"
                )
            il = raw_idx if eff_one_based else (raw_idx + 1)
            vec = np.asarray(arr, dtype=np.float32).ravel()
            if vec.shape[0] != D:
                raise ValueError(
                    f"cvec tensor {tname!r} has width {vec.shape[0]} != expected n_embd={D}"
                )
            if 1 <= il <= max_il:
                buf[il - 1] = vec * scale
                found_any = True
            elif il == L and scale != 0.0 and bool(np.any(vec != 0.0)):
                dropped_last_nonzero = True
        if not found_any and not dropped_last_nonzero and tensors:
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
            if scale != 0.0 and bool(np.any(arr[max_il] != 0.0)):
                dropped_last_nonzero = True
        else:
            raise ValueError(
                f"cvec array row count {arr.shape[0]} incompatible with n_layer={L} (expected {max_il} or {L})"
            )
    elif isinstance(source, Mapping):
        if not source:
            raise ValueError("cvec mapping is empty")
        eff_one_based = bool(one_based)
        for k_raw, vec_raw in source.items():
            k = int(k_raw)
            if eff_one_based and k < 1:
                raise ValueError(
                    f"1-based cvec mapping cannot contain layer key {k} (expected >= 1); "
                    "pass one_based=False for 0-based layer keys"
                )
            if not eff_one_based and k < 0:
                raise ValueError(f"0-based cvec mapping cannot contain negative layer key {k}")
            il = k if eff_one_based else (k + 1)
            vec = np.asarray(vec_raw, dtype=np.float32).ravel()
            if vec.shape[0] != D:
                raise ValueError(f"cvec layer {k} width {vec.shape[0]} != expected n_embd={D}")
            if 1 <= il <= max_il:
                buf[il - 1] = vec * scale
            elif il == L and scale != 0.0 and bool(np.any(vec != 0.0)):
                dropped_last_nonzero = True
    else:
        raise TypeError(f"unsupported cvec source type: {type(source).__name__}")

    if dropped_last_nonzero:
        _warn_dropped_last_layer(L)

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
