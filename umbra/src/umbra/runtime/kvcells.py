"""KV-cache cell manipulation and state serialization for llama-cpp-python 0.3.16 & 0.3.37.

Generalized from ``penumbra.channels.kvcells`` with full support for both the
``0.3.16`` and ``0.3.37`` ``llama_state_seq_get_data`` binary layouts, guarded
``llama_kv_self_update`` (removed in 0.3.37), and in-place K/V payload rewriting
(``pack_state_with_kv``) for ``noise`` and ``zero`` KV-transplant controls.
"""
from __future__ import annotations

import ctypes
import struct
from typing import Any, Sequence

import numpy as np

# ggml_type -> (numpy_dtype_or_None_for_bf16, bytes_per_element)
GGML_TYPES: dict[int, tuple[Any, int]] = {
    0: (np.float32, 4),
    1: (np.float16, 2),
    30: (None, 2),  # bf16 (stored as uint16, widened via << 16)
}

# llama.cpp 0.3.37 writes one constant before (seq_id, n_stream) in both state_seq_get_size and
# state_seq_get_data: ``static constexpr uint32_t io_magic = 0xaf143cd8`` (llama-context.cpp:3839).
STATE_MAGIC_0337 = 0xAF143CD8
STATE_MAGICS_0337: frozenset[int] = frozenset({STATE_MAGIC_0337})


def _kv_self_update(L: Any, ctx: Any) -> None:
    """Apply pending K-shifts when running on llama-cpp-python <= 0.3.16 (no-op on 0.3.37)."""
    if hasattr(L, "llama_kv_self_update"):
        L.llama_kv_self_update(ctx)


def pos_range(L: Any, ctx: Any, seq: int) -> tuple[int, int]:
    """Return ``(pos_min, pos_max)`` of ``seq``, or ``(-1, -1)`` when empty."""
    mem = L.llama_get_memory(ctx)
    return int(L.llama_memory_seq_pos_min(mem, seq)), int(L.llama_memory_seq_pos_max(mem, seq))


def decode(
    L: Any,
    ctx: Any,
    seq: int,
    pos0: int,
    tokens: Sequence[int] | None = None,
    embs: np.ndarray | None = None,
    n_batch: int = 512,
    logits_last: bool = True,
    logits_all: bool = False,
) -> np.ndarray | None:
    """Decode ``tokens`` (or input embeddings ``embs``) into ``seq`` at ``pos0, pos0+1, ...``.

    Returns a copy of the logits at the last position when ``logits_last=True``, else ``None``.
    Setting ``logits_all=True`` marks every token in the batch as an output so llama.cpp does
    not prune the final transformer layer (``l_out-(L-1)`` / ``ffn_out-(L-1)``) down to a single
    token when capturing ``at="all"`` or ``at="mean"``.
    """
    if (tokens is None) == (embs is None):
        raise ValueError("pass exactly one of tokens or embs")
    n = len(tokens) if tokens is not None else len(embs)  # type: ignore[arg-type]
    if n == 0:
        raise ValueError("cannot decode empty sequence")

    model = L.llama_get_model(ctx)
    n_vocab = int(L.llama_vocab_n_tokens(L.llama_model_get_vocab(model)))
    n_embd = int(L.llama_model_n_embd(model))
    done = 0
    while done < n:
        k = min(int(n_batch), n - done)
        b = L.llama_batch_init(k, 0 if tokens is not None else n_embd, 1)
        try:
            if embs is not None:
                arr = np.ascontiguousarray(embs[done : done + k], dtype=np.float32).ravel()
                ctypes.memmove(b.embd, arr.ctypes.data, arr.nbytes)
            for i in range(k):
                if tokens is not None:
                    b.token[i] = int(tokens[done + i])
                b.pos[i] = pos0 + done + i
                b.n_seq_id[i] = 1
                b.seq_id[i][0] = seq
                b.logits[i] = 1 if (logits_all or (logits_last and done + i == n - 1)) else 0
            b.n_tokens = k
            rc = int(L.llama_decode(ctx, b))
        finally:
            L.llama_batch_free(b)
        if rc != 0:
            raise RuntimeError(
                f"llama_decode returned {rc} (seq {seq}, positions {pos0 + done}..{pos0 + done + k - 1})"
            )
        done += k
    if not logits_last:
        return None
    return np.ctypeslib.as_array(L.llama_get_logits_ith(ctx, -1), shape=(n_vocab,)).copy()


def clear(L: Any, ctx: Any, seq: int) -> None:
    """Remove ``seq`` from every cell (cells still held by another sequence remain)."""
    L.llama_memory_seq_rm(L.llama_get_memory(ctx), seq, -1, -1)


def park(L: Any, ctx: Any, src: int, p0: int, p1: int, park_seq: int) -> tuple[int, int]:
    """Copy cell membership for ``src`` positions ``[p0, p1)`` into ``park_seq``."""
    mem = L.llama_get_memory(ctx)
    L.llama_memory_seq_rm(mem, park_seq, -1, -1)
    L.llama_memory_seq_cp(mem, src, park_seq, p0, p1)
    return pos_range(L, ctx, park_seq)


def shift(L: Any, ctx: Any, seq: int, delta: int, apply: bool = True) -> tuple[int, int]:
    """Move every cell of ``seq`` by ``delta`` positions.

    On ``llama-cpp-python <= 0.3.16``, ``apply=True`` immediately invokes
    ``llama_kv_self_update``. On ``0.3.37``, K-rotation is applied lazily on the
    next ``llama_decode``.
    """
    lo, _ = pos_range(L, ctx, seq)
    if lo < 0:
        raise ValueError(f"cannot shift empty sequence {seq}")
    if lo + delta < 0:
        raise ValueError(
            f"shift {delta} would move position {lo} below 0 (llama.cpp frees such cells)"
        )
    mem = L.llama_get_memory(ctx)
    if delta:
        L.llama_memory_seq_add(mem, seq, -1, -1, int(delta))
        if apply:
            _kv_self_update(L, ctx)
    return pos_range(L, ctx, seq)


def place(L: Any, ctx: Any, park_seq: int, dst: int = 0) -> int:
    """Attach parked cells from ``park_seq`` onto ``dst`` at their current positions.

    Returns the next position (``hi + 1``) where ``dst``'s subsequent batch must start.
    """
    mem = L.llama_get_memory(ctx)
    lo, hi = pos_range(L, ctx, park_seq)
    if lo < 0:
        raise ValueError(f"parked sequence {park_seq} is empty")
    _, end = pos_range(L, ctx, dst)
    if lo != end + 1:
        raise ValueError(
            f"parked cells start at {lo}, destination sequence {dst} ends at {end}: "
            f"shift them to {end + 1} first"
        )
    L.llama_memory_seq_cp(mem, park_seq, dst, -1, -1)
    return hi + 1


def save(L: Any, ctx: Any, seq: int) -> bytes:
    """Serialize one sequence's KV cache state via ``llama_state_seq_get_data``."""
    _kv_self_update(L, ctx)
    n = int(L.llama_state_seq_get_size(ctx, seq))
    buf = (ctypes.c_uint8 * n)()
    got = int(L.llama_state_seq_get_data(ctx, buf, n, seq))
    if got != n:
        raise RuntimeError(f"llama_state_seq_get_data wrote {got} of {n} bytes")
    return bytes(buf)


def restore(L: Any, ctx: Any, blob: bytes, seq: int) -> int:
    """Restore serialized KV state bytes into ``seq`` via ``llama_state_seq_set_data``."""
    buf = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
    got = int(L.llama_state_seq_set_data(ctx, buf, len(blob), seq))
    if got == 0:
        raise RuntimeError(
            "llama_state_seq_set_data failed (no contiguous free block or corrupt state blob)"
        )
    return got


def _read_rows(
    raw: bytes, off: int, ggml_type: int, n_rows: int, row_bytes: int, n_cols: int
) -> tuple[np.ndarray, int]:
    dt, el = GGML_TYPES[ggml_type]
    if n_cols * el != row_bytes:
        raise ValueError(
            f"unexpected row_bytes={row_bytes} for ggml_type={ggml_type} (el={el}, n_cols={n_cols})"
        )
    nbytes = n_rows * row_bytes
    if off + nbytes > len(raw):
        raise ValueError(f"truncated KV state blob at offset {off} (need {nbytes} bytes, total {len(raw)})")
    if ggml_type == 30:
        a = np.frombuffer(raw, dtype=np.uint16, count=n_rows * n_cols, offset=off).astype(np.uint32) << 16
        a = a.view(np.float32)
    else:
        a = np.frombuffer(raw, dtype=dt, count=n_rows * n_cols, offset=off)
    return a.reshape(n_rows, n_cols).astype(np.float32, copy=True), off + nbytes


def _encode_rows(arr: np.ndarray, ggml_type: int) -> bytes:
    """Encode a 2D float32 array into raw bytes matching ``ggml_type`` (f32, f16, or bf16)."""
    if ggml_type not in GGML_TYPES:
        raise ValueError(
            f"KV tensor type {ggml_type} is quantized/unsupported: only f32 (0), f16 (1), and bf16 (30) are supported"
        )
    if ggml_type == 30:
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        u32 = f32.view(np.uint32)
        # Round-to-nearest-even from float32 to bfloat16
        rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        bf16 = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
        return bf16.tobytes()
    dt, _ = GGML_TYPES[ggml_type]
    return np.ascontiguousarray(arr, dtype=dt).tobytes()


def _detect_format(blob: bytes) -> tuple[str, int, int | None]:
    """Return ``(fmt, start_offset, seq_id_or_None)`` for ``0.3.37`` vs ``0.3.16`` blobs."""
    if len(blob) >= 8:
        magic, seq_id = struct.unpack_from("<2I", blob, 0)
        if magic in STATE_MAGICS_0337:
            return "0.3.37", 8, int(seq_id)
    if len(blob) >= 4:
        first = struct.unpack_from("<I", blob, 0)[0]
        # a 0.3.16 blob starts with n_stream, a small count; anything else is a format we do not know
        if first > 65536:
            raise ValueError(
                f"unknown KV state blob prefix 0x{first:08X} (expected io_magic 0x{STATE_MAGIC_0337:08X} "
                "of llama.cpp 0.3.37, or a 0.3.16 blob that starts with n_stream)"
            )
    return "0.3.16", 0, None


def parse_state(blob: bytes) -> dict[str, Any]:
    """Parse ``save()`` bytes from either ``llama-cpp-python 0.3.16`` or ``0.3.37``.

    Auto-detects the ``0.3.37`` 8-byte ``(io_magic = 0xAF143CD8, seq_id)`` prefix and the
    8-byte ``(n_rot_k, n_rot_v)`` fields immediately after ``(v_trans, n_layer)``. ``n_rot_*``
    is the size of the Hadamard rotation llama.cpp applies to a *quantized* KV cache
    (``llama-kv-cache.cpp:311-347``); it is 0 for the f16/f32/bf16 caches this parser reads. Performs strict ``off == len(blob)``
    verification and raises ``ValueError`` on quantized KV types.

    Returns ``{"pos": (n,), "k": (n_layer, n, d_k), "v": (n_layer, n, d_v),
    "v_trans": bool, "k_type": int, "v_type": int, "format": str, "seq_id": int | None}``
    with rows sorted by ascending position.
    """
    fmt, off, seq_id = _detect_format(blob)
    is_0337 = fmt == "0.3.37"

    def rd(fmt_str: str) -> Any:
        nonlocal off
        sz = struct.calcsize(fmt_str)
        if off + sz > len(blob):
            raise ValueError(f"truncated KV state blob at offset {off} (need {sz} bytes, total {len(blob)})")
        v = struct.unpack_from(fmt_str, blob, off)
        off += sz
        return v[0] if len(v) == 1 else v

    n_stream = rd("<I")
    out: dict[str, Any] | None = None
    for _ in range(n_stream):
        n = rd("<I")
        if n == 0:
            continue
        if out is not None:
            raise ValueError("more than one non-empty stream: use a kv_unified context")
        pos = np.empty(n, dtype=np.int64)
        for i in range(n):
            pos[i] = rd("<i")
            n_seq = rd("<I")
            skip = 4 * n_seq
            if off + skip > len(blob):
                raise ValueError(f"truncated cell seq_id list at offset {off}")
            off += skip
        v_trans, n_layer = rd("<I"), rd("<I")
        if is_0337:
            n_rot_k, n_rot_v = rd("<2I")
            if n_rot_k or n_rot_v:
                raise ValueError(
                    f"rotated KV cache (n_rot_k={n_rot_k}, n_rot_v={n_rot_v}): quantized KV is not supported "
                    "in the MVP (f16/f32/bf16 only)"
                )
        ks: list[np.ndarray] = []
        vs: list[np.ndarray] = []
        k_type = -1
        v_type = -1
        for _ in range(n_layer):
            k_type, k_row = rd("<i"), rd("<Q")
            if k_type not in GGML_TYPES:
                raise ValueError(
                    f"K type {k_type} is quantized/unsupported: parse_state supports only f32 (0), f16 (1), and bf16 (30)"
                )
            k, off = _read_rows(blob, off, k_type, n, k_row, k_row // GGML_TYPES[k_type][1])
            ks.append(k)
        for _ in range(n_layer):
            v_type = rd("<i")
            if v_type not in GGML_TYPES:
                raise ValueError(
                    f"V type {v_type} is quantized/unsupported: parse_state supports only f32 (0), f16 (1), and bf16 (30)"
                )
            if not v_trans:
                v_row = rd("<Q")
                v, off = _read_rows(blob, off, v_type, n, v_row, v_row // GGML_TYPES[v_type][1])
            else:
                el, d = rd("<I"), rd("<I")
                vt, off = _read_rows(blob, off, v_type, d, n * el, n)
                v = vt.T.copy()
            vs.append(v)
        order = np.argsort(pos, kind="stable")
        out = {
            "pos": pos[order],
            "k": np.stack(ks, axis=0)[:, order],
            "v": np.stack(vs, axis=0)[:, order],
            "v_trans": bool(v_trans),
            "k_type": int(k_type),
            "v_type": int(v_type),
            "format": fmt,
            "seq_id": seq_id,
        }
    if off != len(blob):
        raise ValueError(f"parsed {off} of {len(blob)} bytes (format={fmt})")
    if out is None:
        return {
            "pos": np.empty(0, dtype=np.int64),
            "k": None,
            "v": None,
            "v_trans": False,
            "k_type": None,
            "v_type": None,
            "format": fmt,
            "seq_id": seq_id,
        }
    return out


def pack_state_with_kv(
    blob: bytes,
    k_new: np.ndarray | None = None,
    v_new: np.ndarray | None = None,
) -> bytes:
    """Return a copy of ``blob`` with its K and/or V payloads overwritten.

    ``k_new`` and ``v_new`` (if provided) must match the sorted-position shape
    returned by ``parse_state(blob)``: ``(n_layer, n_cells, dim)``. Works for
    both ``0.3.16`` and ``0.3.37`` layouts, both ``v_trans=0`` and ``v_trans=1``,
    and ``f32`` / ``f16`` / ``bf16`` KV caches.
    """
    fmt, off, _seq_id = _detect_format(blob)
    is_0337 = fmt == "0.3.37"
    out_buf = bytearray(blob)

    def rd(fmt_str: str) -> Any:
        nonlocal off
        sz = struct.calcsize(fmt_str)
        if off + sz > len(blob):
            raise ValueError(f"truncated KV state blob at offset {off}")
        v = struct.unpack_from(fmt_str, blob, off)
        off += sz
        return v[0] if len(v) == 1 else v

    n_stream = rd("<I")
    found_non_empty = False
    for _ in range(n_stream):
        n = rd("<I")
        if n == 0:
            continue
        if found_non_empty:
            raise ValueError("more than one non-empty stream: use a kv_unified context")
        found_non_empty = True

        pos = np.empty(n, dtype=np.int64)
        for i in range(n):
            pos[i] = rd("<i")
            n_seq = rd("<I")
            off += 4 * n_seq

        order = np.argsort(pos, kind="stable")
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(n, dtype=np.int64)

        v_trans, n_layer = rd("<I"), rd("<I")
        if is_0337:
            n_rot_k, n_rot_v = rd("<2I")
            if n_rot_k or n_rot_v:
                raise ValueError(
                    f"rotated KV cache (n_rot_k={n_rot_k}, n_rot_v={n_rot_v}): quantized KV is not supported "
                    "in the MVP (f16/f32/bf16 only)"
                )

        if k_new is not None:
            k_arr = np.asarray(k_new, dtype=np.float32)
            if k_arr.ndim != 3 or k_arr.shape[0] != n_layer or k_arr.shape[1] != n:
                raise ValueError(
                    f"k_new shape {k_arr.shape} incompatible with (n_layer={n_layer}, n_cells={n}, d_k)"
                )
        else:
            k_arr = None

        if v_new is not None:
            v_arr = np.asarray(v_new, dtype=np.float32)
            if v_arr.ndim != 3 or v_arr.shape[0] != n_layer or v_arr.shape[1] != n:
                raise ValueError(
                    f"v_new shape {v_arr.shape} incompatible with (n_layer={n_layer}, n_cells={n}, d_v)"
                )
        else:
            v_arr = None

        for layer in range(n_layer):
            k_type, k_row = rd("<i"), rd("<Q")
            if k_type not in GGML_TYPES:
                raise ValueError(
                    f"K type {k_type} is quantized/unsupported: pack_state_with_kv supports f32, f16, bf16"
                )
            el = GGML_TYPES[k_type][1]
            d_k = k_row // el
            nbytes = n * k_row
            if k_arr is not None:
                if k_arr.shape[2] != d_k:
                    raise ValueError(f"k_new last dim {k_arr.shape[2]} != expected {d_k}")
                # Map sorted-position rows back to physical cache order
                phys = k_arr[layer][inv_order]
                encoded = _encode_rows(phys, k_type)
                if len(encoded) != nbytes:
                    raise ValueError(f"encoded K size {len(encoded)} != expected {nbytes}")
                out_buf[off : off + nbytes] = encoded
            off += nbytes

        for layer in range(n_layer):
            v_type = rd("<i")
            if v_type not in GGML_TYPES:
                raise ValueError(
                    f"V type {v_type} is quantized/unsupported: pack_state_with_kv supports f32, f16, bf16"
                )
            el_expected = GGML_TYPES[v_type][1]
            if not v_trans:
                v_row = rd("<Q")
                d_v = v_row // el_expected
                nbytes = n * v_row
                if v_arr is not None:
                    if v_arr.shape[2] != d_v:
                        raise ValueError(f"v_new last dim {v_arr.shape[2]} != expected {d_v}")
                    phys = v_arr[layer][inv_order]
                    encoded = _encode_rows(phys, v_type)
                    if len(encoded) != nbytes:
                        raise ValueError(f"encoded V size {len(encoded)} != expected {nbytes}")
                    out_buf[off : off + nbytes] = encoded
                off += nbytes
            else:
                el, d_v = rd("<I"), rd("<I")
                nbytes = d_v * n * el
                if v_arr is not None:
                    if v_arr.shape[2] != d_v:
                        raise ValueError(f"v_new last dim {v_arr.shape[2]} != expected {d_v}")
                    # Physical order (n, d_v) transposed to (d_v, n)
                    phys_t = np.ascontiguousarray(v_arr[layer][inv_order].T)
                    encoded = _encode_rows(phys_t, v_type)
                    if len(encoded) != nbytes:
                        raise ValueError(f"encoded transposed V size {len(encoded)} != expected {nbytes}")
                    out_buf[off : off + nbytes] = encoded
                off += nbytes

    if off != len(blob):
        raise ValueError(f"parsed {off} of {len(blob)} bytes (format={fmt})")
    if not found_non_empty and (k_new is not None or v_new is not None):
        raise ValueError("cannot pack K/V into an empty KV state blob")
    return bytes(out_buf)


def export_kv(
    L: Any, ctx: Any, seq: int, p0: int | None = None, p1: int | None = None
) -> dict[str, Any]:
    """Export K and V of ``seq`` as float32 NumPy arrays, optionally sliced to ``[p0, p1)``."""
    d = parse_state(save(L, ctx, seq))
    if d["k"] is None or (p0 is None and p1 is None):
        return d
    lo = p0 if p0 is not None else -1
    hi = p1 if p1 is not None else (1 << 62)
    m = (d["pos"] >= lo) & (d["pos"] < hi)
    return {**d, "pos": d["pos"][m], "k": d["k"][:, m], "v": d["v"][:, m]}


def kv_bytes_per_cell(
    n_layer: int, n_head_kv: int, head_dim_k: int, head_dim_v: int, bytes_per_el: int = 2
) -> int:
    """Bytes of one KV cell (one token of one sequence) for the given cache element width."""
    return int(n_layer) * int(n_head_kv) * (int(head_dim_k) + int(head_dim_v)) * int(bytes_per_el)
