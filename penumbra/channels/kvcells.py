"""Primitives for moving the KV cells of a spoken line from a speaker's context into a listener's (experiment 17).

Checked on CPU in experiments/17_kv_line (feasibility.py, FEASIBILITY.md); LatentEngine's KV-read methods
(save_range, place_saved, channels/latent.py) are built on them, and channels/kvline.py uses those. Every function
takes the llama_cpp module and a llama_context pointer: from LatentEngine, `kc.park(eng.L, eng.ctx, ...)`;
LatentEngine keeps its own next position per sequence (`eng.pos`), so after place() set `eng.pos[0]` to the position
it returns. They need a context made with `kv_unified = True`, and sequence ids below `n_seq_max`
(llama_kv_cache_unified::state_write_meta only writes seq ids below n_seq_max, llama-kv-cache-unified.cpp:1927).

How the cache behaves (vendored llama.cpp of llama-cpp-python 0.3.16; FEASIBILITY.md has the line numbers):
- In unified mode a cell is one physical slot with ONE position and a set of sequences. `seq_cp` only adds a
  sequence id to the cells (no data copy); `seq_rm` only removes one; a cell is freed when no sequence holds it.
- `seq_add` changes the position of the CELL, so for every sequence that holds it. Shift a parked line only while
  no other sequence holds its cells. The K data is re-rotated (the "K-shift") at the next llama_decode or
  llama_kv_self_update; until then the stored K is still rotated for the old positions.
- The attention mask is by position and sequence, not by the order of the cells in memory.
- A batch for a sequence that already has cells must start at seq_pos_max + 1 (llama-batch.cpp:259-287). So a
  voter's sequence is assembled left to right: decode text, place a parked line (its positions must start at
  seq_pos_max + 1), decode text, ...

The recipe for one line (park -> shift once -> place, any number of times):
    decode(ctx, speaker_seq, ...)                 # speaker context, line tokens at [s0, s1)
    park(ctx, speaker_seq, s0, s1, park_seq)      # the line's cells now also belong to park_seq
    clear(ctx, speaker_seq)                       # only park_seq holds them
    shift(ctx, park_seq, slot - s0)               # once, to the line's slot in the voter layout
    for variant in variants:                      # every voter context reuses the same cells
        clear(ctx, 0); decode(...); place(ctx, park_seq, 0); decode(...)
"""
import ctypes
import struct

import numpy as np

GGML_TYPES = {0: (np.float32, 4), 1: (np.float16, 2), 30: (None, 2)}  # 30 = bf16, read as uint16 then widened


def pos_range(L, ctx, seq):
    """(pos_min, pos_max) of a sequence, (-1, -1) when it is empty."""
    mem = L.llama_get_memory(ctx)
    return L.llama_memory_seq_pos_min(mem, seq), L.llama_memory_seq_pos_max(mem, seq)


def decode(L, ctx, seq, pos0, tokens=None, embs=None, n_batch=512, logits_last=True):
    """Decode tokens (or input embeddings, rows of n_embd) into `seq` at explicit positions pos0, pos0 + 1, ...
    Returns the logits at the last position (a copy) when logits_last, else None. Raises on a refused batch (the
    reason is in llama.cpp's log, e.g. the consecutive-position rule)."""
    n = len(tokens) if tokens is not None else len(embs)
    n_vocab = L.llama_vocab_n_tokens(L.llama_model_get_vocab(L.llama_get_model(ctx)))
    n_embd = L.llama_model_n_embd(L.llama_get_model(ctx))
    done = 0
    while done < n:
        k = min(n_batch, n - done)
        b = L.llama_batch_init(k, 0 if tokens is not None else n_embd, 1)
        try:
            if embs is not None:
                arr = np.ascontiguousarray(embs[done:done + k], dtype=np.float32).ravel()
                ctypes.memmove(b.embd, arr.ctypes.data, arr.nbytes)
            for i in range(k):
                if tokens is not None:
                    b.token[i] = int(tokens[done + i])
                b.pos[i], b.n_seq_id[i] = pos0 + done + i, 1
                b.seq_id[i][0] = seq
                b.logits[i] = 1 if (logits_last and done + i == n - 1) else 0
            b.n_tokens = k
            rc = L.llama_decode(ctx, b)
        finally:
            L.llama_batch_free(b)
        if rc != 0:
            raise RuntimeError(f"llama_decode returned {rc} (seq {seq}, positions {pos0 + done}..{pos0 + done + k - 1})")
        done += k
    if not logits_last:
        return None
    return np.ctypeslib.as_array(L.llama_get_logits_ith(ctx, -1), shape=(n_vocab,)).copy()


def clear(L, ctx, seq):
    """Remove a sequence from every cell (cells another sequence still holds stay)."""
    L.llama_memory_seq_rm(L.llama_get_memory(ctx), seq, -1, -1)


def park(L, ctx, src, p0, p1, park_seq):
    """park_seq := the cells of `src` at positions [p0, p1). park_seq is emptied first. No data is copied: the cells
    are shared until `src` lets go of them (clear or seq_rm)."""
    mem = L.llama_get_memory(ctx)
    L.llama_memory_seq_rm(mem, park_seq, -1, -1)
    L.llama_memory_seq_cp(mem, src, park_seq, p0, p1)
    return pos_range(L, ctx, park_seq)


def shift(L, ctx, seq, delta, apply=True):
    """Move every cell of `seq` by `delta` positions and (apply=True) re-rotate their K now with llama_kv_self_update
    instead of at the next decode. The cells move for EVERY sequence that holds them, so call it on a parked line
    that only its park sequence holds. A cell moved below position 0 is freed by llama.cpp (pos_add,
    llama-kv-cells.h:385), so check the slot first."""
    lo, _ = pos_range(L, ctx, seq)
    if lo + delta < 0:
        raise ValueError(f"shift {delta} would move position {lo} below 0 (llama.cpp frees such cells)")
    mem = L.llama_get_memory(ctx)
    if delta:
        L.llama_memory_seq_add(mem, seq, -1, -1, delta)
        if apply:
            L.llama_kv_self_update(ctx)
    return pos_range(L, ctx, seq)


def place(L, ctx, park_seq, dst=0):
    """dst gets the parked cells, at their current positions. They must start at seq_pos_max(dst) + 1 for the next
    decode of dst to be accepted (only the start of the next batch is checked, llama-batch.cpp:259-287). Returns the
    position after the line: where dst's next batch starts."""
    mem = L.llama_get_memory(ctx)
    lo, hi = pos_range(L, ctx, park_seq)
    _, end = pos_range(L, ctx, dst)
    if lo != end + 1:
        raise ValueError(f"parked cells start at {lo}, the sequence ends at {end}: shift them to {end + 1} first")
    L.llama_memory_seq_cp(mem, park_seq, dst, -1, -1)
    return hi + 1


def save(L, ctx, seq):
    """The bytes of llama_state_seq_get_data for one sequence (positions, K, V of each of its cells). Applies a
    pending K-shift first: the state writes the raw K tensor, which is only re-rotated at the next update."""
    L.llama_kv_self_update(ctx)
    n = L.llama_state_seq_get_size(ctx, seq)
    buf = (ctypes.c_uint8 * n)()
    got = L.llama_state_seq_get_data(ctx, buf, n, seq)
    if got != n:
        raise RuntimeError(f"llama_state_seq_get_data wrote {got} of {n} bytes")
    return bytes(buf)


def restore(L, ctx, blob, seq):
    """Load bytes from save() into `seq`, positions kept. llama.cpp REMOVES `seq` from every cell first
    (state_read_meta, llama-kv-cache-unified.cpp:2049) and needs one contiguous block of free cells (find_slot with
    cont=true, :2080), so restore into an empty spare sequence and place() from there."""
    buf = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
    got = L.llama_state_seq_set_data(ctx, buf, len(blob), seq)
    if got == 0:
        raise RuntimeError("llama_state_seq_set_data failed (no contiguous free block? see llama.cpp's log)")
    return got


def _read_rows(raw, off, ggml_type, n_rows, row_bytes, n_cols):
    dt, el = GGML_TYPES[ggml_type]
    nbytes = n_rows * row_bytes
    if ggml_type == 30:
        a = np.frombuffer(raw, dtype=np.uint16, count=n_rows * n_cols, offset=off).astype(np.uint32) << 16
        a = a.view(np.float32)
    else:
        a = np.frombuffer(raw, dtype=dt, count=n_rows * n_cols, offset=off)
    return a.reshape(n_rows, n_cols).astype(np.float32), off + nbytes


def parse_state(blob):
    """Parse save() bytes (layout of llama_kv_cache_unified::state_write, llama-kv-cache-unified.cpp:1831-2041):

        u32 n_stream; per stream: u32 cell_count; if cell_count > 0:
          meta, per cell:   i32 pos, u32 n_seq_id, n_seq_id x i32 seq_id
          data:             u32 v_trans, u32 n_layer
            per layer:      i32 k_type, u64 k_row_bytes, cell_count rows of K (n_embd_k_gqa values each)
            v_trans == 0:   per layer: i32 v_type, u64 v_row_bytes, cell_count rows of V
            v_trans == 1:   per layer: i32 v_type, u32 v_el_bytes, u32 n_embd_v_gqa, then n_embd_v_gqa rows of
                            cell_count values (V transposed; this is the layout without flash attention)

    Cells come in their physical order in the cache, which need not be position order. Returns
    {"pos": (n,), "k": (n_layer, n, n_embd_k_gqa), "v": (n_layer, n, n_embd_v_gqa), "v_trans": bool,
     "k_type", "v_type"}; rows sorted by position. K is as llama.cpp stores it: after the k-norm and RoPE at the
    cell's current position. Only f32, f16 and bf16 caches are supported (quantized KV types raise)."""
    off = 0

    def rd(fmt):
        nonlocal off
        v = struct.unpack_from(fmt, blob, off)
        off += struct.calcsize(fmt)
        return v[0] if len(v) == 1 else v

    n_stream = rd("<I")
    out = None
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
            off += 4 * n_seq
        v_trans, n_layer = rd("<I"), rd("<I")
        ks, vs = [], []
        for _ in range(n_layer):
            k_type, k_row = rd("<i"), rd("<Q")
            if k_type not in GGML_TYPES:
                raise ValueError(f"K type {k_type} is quantized: parse_state supports f32, f16 and bf16")
            k, off = _read_rows(blob, off, k_type, n, k_row, k_row // GGML_TYPES[k_type][1])
            ks.append(k)
        for _ in range(n_layer):
            v_type = rd("<i")
            if v_type not in GGML_TYPES:
                raise ValueError(f"V type {v_type} is quantized: parse_state supports f32, f16 and bf16")
            if not v_trans:
                v_row = rd("<Q")
                v, off = _read_rows(blob, off, v_type, n, v_row, v_row // GGML_TYPES[v_type][1])
            else:
                el, d = rd("<I"), rd("<I")
                vt, off = _read_rows(blob, off, v_type, d, n * el, n)
                v = vt.T
            vs.append(v)
        order = np.argsort(pos, kind="stable")
        out = {"pos": pos[order], "k": np.stack(ks)[:, order], "v": np.stack(vs)[:, order],
               "v_trans": bool(v_trans), "k_type": k_type, "v_type": v_type}
    if off != len(blob):
        raise ValueError(f"parsed {off} of {len(blob)} bytes")
    return out or {"pos": np.empty(0, dtype=np.int64), "k": None, "v": None}


def export_kv(L, ctx, seq, p0=None, p1=None):
    """K and V of a sequence's cells as float32 numpy (parse_state), optionally only positions [p0, p1). For the
    probes on the cache: K is post-RoPE; derotate with the positions if a position-free K is wanted."""
    d = parse_state(save(L, ctx, seq))
    if d["k"] is None or (p0 is None and p1 is None):
        return d
    m = (d["pos"] >= (p0 if p0 is not None else -1)) & (d["pos"] < (p1 if p1 is not None else 1 << 62))
    return {**d, "pos": d["pos"][m], "k": d["k"][:, m], "v": d["v"][:, m]}


def kv_bytes_per_cell(n_layer, n_head_kv, head_dim_k, head_dim_v, bytes_per_el=2):
    """Bytes of one KV cell (one token of one sequence) in an f16 cache."""
    return n_layer * n_head_kv * (head_dim_k + head_dim_v) * bytes_per_el
