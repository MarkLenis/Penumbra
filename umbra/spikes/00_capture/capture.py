"""The thin capture layer the spike tests: what Umbra adds on top of llama-cpp-python 0.3.37 to take states from a GGUF.

Four pieces, each written against the vendored llama.cpp of 0.3.37 (file and line references in README.md):

- `GgmlTensor` and `EvalCapture`: a ctypes view of `struct ggml_tensor` and a `cb_eval` callback that copies chosen
  graph tensors (by name, e.g. "l_out-3", "Kcur-0") to numpy during llama_decode. The context must be made with
  the callback; which names are taken can change between decodes.
- `layer_inputs()`: the residual at the input of each layer through llama_set/get_embeddings_layer_inp (bound in
  llama_cpp.py since 0.3.37). Only architectures whose graph sets `res->t_layer_inp` support it; on the others
  llama.cpp aborts the process (GGML_ASSERT), so `LAYER_INP_ARCHS` lists the supported ones and nothing else is tried.
- `parse_seq_state()`: the bytes of llama_state_seq_get_data in the 0.3.37 layout (llama-kv-cache.cpp:2233-2500),
  which adds n_rot_k and n_rot_v after n_layer, an optional cell "ext", and, for iSWA models (Gemma 3), two caches
  one after the other.
- `write_control_vector()` / `read_control_vector()`: the GGUF layout of common_control_vector_load_one
  (common/common.cpp:1998) and the flat buffer llama_set_adapter_cvec takes.

This is spike code: no error recovery beyond clear messages, CPU-tested only.
"""
import ctypes
import os
import struct

import numpy as np
import llama_cpp as L

_LIB_DIR = os.path.join(os.path.dirname(L.__file__), "lib")
if os.name == "nt":
    _base_name = "ggml-base.dll"
elif os.uname().sysname == "Darwin":
    _base_name = "libggml-base.dylib"
else:
    _base_name = "libggml-base.so"
ggml = ctypes.CDLL(os.path.join(_LIB_DIR, _base_name))

GGML_MAX_DIMS, GGML_MAX_SRC, GGML_MAX_OP_PARAMS, GGML_MAX_NAME = 4, 10, 64, 64


class GgmlTensor(ctypes.Structure):
    """struct ggml_tensor, ggml/include/ggml.h:513 (0.3.37). Checked at import against ggml_nbytes and ggml_get_name
    on a live tensor (EvalCapture asserts it on the first tensor it sees)."""
    _fields_ = [
        ("type", ctypes.c_int),
        ("buffer", ctypes.c_void_p),
        ("ne", ctypes.c_int64 * GGML_MAX_DIMS),
        ("nb", ctypes.c_size_t * GGML_MAX_DIMS),
        ("op", ctypes.c_int),
        ("op_params", ctypes.c_int32 * (GGML_MAX_OP_PARAMS // 4)),
        ("flags", ctypes.c_int32),
        ("src", ctypes.c_void_p * GGML_MAX_SRC),
        ("view_src", ctypes.c_void_p),
        ("view_offs", ctypes.c_size_t),
        ("data", ctypes.c_void_p),
        ("name", ctypes.c_char * GGML_MAX_NAME),
        ("extra", ctypes.c_void_p),
        ("padding", ctypes.c_char * 8),
    ]


# what Umbra declares itself through ctypes (not bound by llama_cpp.py 0.3.37)
ggml.ggml_backend_tensor_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
ggml.ggml_backend_tensor_get.restype = None
ggml.ggml_nbytes.argtypes = [ctypes.c_void_p]
ggml.ggml_nbytes.restype = ctypes.c_size_t
ggml.ggml_is_contiguous.argtypes = [ctypes.c_void_p]
ggml.ggml_is_contiguous.restype = ctypes.c_bool
ggml.ggml_get_name.argtypes = [ctypes.c_void_p]
ggml.ggml_get_name.restype = ctypes.c_char_p
ggml.ggml_backend_buffer_is_host.argtypes = [ctypes.c_void_p]
ggml.ggml_backend_buffer_is_host.restype = ctypes.c_bool
class GgufInitParams(ctypes.Structure):
    _fields_ = [("no_alloc", ctypes.c_bool), ("ctx", ctypes.c_void_p)]


ggml.gguf_init_from_file.argtypes = [ctypes.c_char_p, GgufInitParams]
ggml.gguf_init_from_file.restype = ctypes.c_void_p
ggml.gguf_get_n_tensors.argtypes = [ctypes.c_void_p]
ggml.gguf_get_n_tensors.restype = ctypes.c_int64
ggml.gguf_get_tensor_name.argtypes = [ctypes.c_void_p, ctypes.c_int64]
ggml.gguf_get_tensor_name.restype = ctypes.c_char_p
ggml.gguf_get_tensor_type.argtypes = [ctypes.c_void_p, ctypes.c_int64]
ggml.gguf_get_tensor_type.restype = ctypes.c_int
ggml.gguf_find_key.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
ggml.gguf_find_key.restype = ctypes.c_int64
ggml.gguf_get_val_str.argtypes = [ctypes.c_void_p, ctypes.c_int64]
ggml.gguf_get_val_str.restype = ctypes.c_char_p
ggml.gguf_free.argtypes = [ctypes.c_void_p]
ggml.gguf_free.restype = None

GGML_F32, GGML_F16, GGML_BF16 = 0, 1, 30
_NP = {GGML_F32: np.float32, GGML_F16: np.float16}

# general.architecture values whose graph sets res->t_layer_inp and that the spike ran: qwen3 and llama. 32 of the 179
# graphs in vendor/llama.cpp/src/models/ set it (qwen3moe, qwen3next, granite, lfm2, openai-moe and others, by file
# name; the architecture strings are not checked); gemma3 does not. Enabling layer_inp where the graph does not set
# it aborts the process, so nothing outside this set is tried.
LAYER_INP_ARCHS = {"qwen3", "llama"}


def tensor_to_numpy(ptr):
    """Copy a ggml tensor (f32 or f16) to a float32 numpy array of shape ne[::-1] (rows last-dim-first, as numpy)."""
    t = GgmlTensor.from_address(ptr)
    if t.type not in _NP:
        raise TypeError(f"tensor {t.name!r} has ggml type {t.type}; only f32 and f16 are read")
    ne = [t.ne[i] for i in range(GGML_MAX_DIMS)]
    dt = _NP[t.type]
    if ggml.ggml_is_contiguous(ptr):
        n = ggml.ggml_nbytes(ptr)
        out = np.empty(n // np.dtype(dt).itemsize, dtype=dt)
        ggml.ggml_backend_tensor_get(ptr, out.ctypes.data, 0, n)
        return out.reshape(ne[::-1]).astype(np.float32)
    # a non-contiguous view: read it through its strides, only from host memory
    if not t.buffer or not ggml.ggml_backend_buffer_is_host(t.buffer):
        raise RuntimeError(f"tensor {t.name!r} is a non-contiguous view in device memory")
    nb = [t.nb[i] for i in range(GGML_MAX_DIMS)]
    span = sum((ne[i] - 1) * nb[i] for i in range(GGML_MAX_DIMS)) + np.dtype(dt).itemsize
    raw = (ctypes.c_uint8 * span).from_address(t.data)
    a = np.lib.stride_tricks.as_strided(np.frombuffer(raw, dtype=dt), shape=ne[::-1], strides=nb[::-1])
    return np.array(a, dtype=np.float32)


class EvalCapture:
    """A cb_eval callback. Put the instance's `params_hook()` into llama_context_params before making the context,
    then set `want` (a set of tensor names, or a predicate) before each llama_decode. `got[name]` collects one array
    per graph evaluation (one per ubatch); `take(name)` joins them along the token axis."""

    def __init__(self):
        self.want = set()
        self.got = {}       # name -> [(decode number, ggml op, array), ...]
        self.decode_no = 0
        self.calls_ask = 0
        self.checked_struct = False
        self._cb = L.ggml_backend_sched_eval_callback(self._callback)

    def params_hook(self, cparams):
        cparams.cb_eval = self._cb
        cparams.cb_eval_user_data = None
        return cparams

    def _wanted(self, name):
        return self.want(name) if callable(self.want) else name in self.want

    def _callback(self, t_ptr, ask, user_data):
        name = ggml.ggml_get_name(t_ptr).decode()
        if ask:
            self.calls_ask += 1
            return self._wanted(name)
        if not self._wanted(name):
            return True
        if not self.checked_struct:
            t = GgmlTensor.from_address(t_ptr)
            assert t.name.decode() == name, "GgmlTensor layout does not match this ggml build (name)"
            self.checked_struct = True
        op = GgmlTensor.from_address(t_ptr).op
        self.got.setdefault(name, []).append((self.decode_no, op, tensor_to_numpy(t_ptr)))
        return True  # False would cancel the graph compute

    def new_decode(self):
        """Call before each llama_decode (Ctx.decode does): take() keeps one tensor per decode."""
        self.decode_no += 1

    def clear(self):
        self.got = {}

    def take(self, name):
        """The captured tensor joined over decodes, on the token axis (axis 0 in numpy order: l_out is [n_tokens,
        n_embd], Kcur [n_tokens, n_head_kv, head_dim]).

        One name can label several graph nodes: in 0.3.37 "Kcur-0" is the K matmul, its reshape and the RoPE output,
        "Vcur-0" the matmul and its reshape (build_qkv and the model's own cb() calls). The last node of a name in a
        decode is the one the model named last, so take() keeps that one. This needs one ubatch per decode (the
        spike's prompts are shorter than n_ubatch); the runtime of stage 1 should pick the node by op instead."""
        parts = self.got.get(name)
        if not parts:
            raise KeyError(f"tensor {name!r} was not captured (names seen: {sorted(self.got)[:8]}...)")
        last = {}
        for d, _op, a in parts:
            last[d] = a
        heads = name.split("-")[0] in ("Kcur", "Vcur", "Qcur")
        # numpy order is (ne3, ne2, ne1, ne0): activations are [n_tokens, n_embd] = (ne1, ne0); K, V and Q are
        # [n_tokens, n_head, head_dim] = (ne2, ne1, ne0)
        rows = [last[d].reshape(-1, *last[d].shape[-2:]) if heads else last[d].reshape(-1, last[d].shape[-1])
                for d in sorted(last)]
        return np.concatenate(rows, axis=0)

    def ops(self, name):
        """The ggml ops of the nodes captured under a name in the first decode (for the report)."""
        first = self.got[name][0][0]
        return [op for d, op, _ in self.got[name] if d == first]


def layer_inputs_enable(ctx, n_layer, on=True):
    for il in range(n_layer):
        L.llama_set_embeddings_layer_inp(ctx, il, on)


def layer_inputs(ctx, n_layer, n_tokens, n_embd):
    """[n_layer, n_tokens, n_embd] from llama_get_embeddings_layer_inp after a decode of n_tokens tokens. The buffer
    holds every token of the last llama_decode, whatever batch.logits says."""
    out = np.empty((n_layer, n_tokens, n_embd), dtype=np.float32)
    for il in range(n_layer):
        p = L.llama_get_embeddings_layer_inp(ctx, il)
        out[il] = np.ctypeslib.as_array(p, shape=(n_tokens * n_embd,)).reshape(n_tokens, n_embd)
    return out


# ---------------------------------------------------------------- KV state blob, 0.3.37 layout

def _bf16(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


def _rows(blob, off, typ, n_rows, row_bytes):
    if typ == GGML_F32:
        a = np.frombuffer(blob, dtype=np.float32, count=n_rows * row_bytes // 4, offset=off)
    elif typ == GGML_F16:
        a = np.frombuffer(blob, dtype=np.float16, count=n_rows * row_bytes // 2, offset=off).astype(np.float32)
    elif typ == GGML_BF16:
        a = _bf16(np.frombuffer(blob, dtype=np.uint16, count=n_rows * row_bytes // 2, offset=off))
    else:
        raise ValueError(f"ggml type {typ} in the KV cache is not read (quantized KV is not supported by the spike)")
    return a.reshape(n_rows, -1).astype(np.float32), off + n_rows * row_bytes


SEQ_STATE_MAGIC = 0xAF143CD8


def parse_seq_state(blob, has_cell_ext=False):
    """Parse llama_state_seq_get_data bytes of llama-cpp-python 0.3.37.

    The bytes start with a header that 0.3.16 did not write: u32 magic 0xaf143cd8, i32 seq_id of the saved sequence
    (llama-context.cpp:3839-3866); the reader checks the magic and ignores the seq_id. Then one block per KV cache (a plain model has one; an iSWA model writes the full-attention cache, then the SWA cache,
    llama-kv-cache-iswa.cpp:257). A block (llama_kv_cache::state_write, llama-kv-cache.cpp:2233):

        u32 n_stream; per stream: u32 cell_count; if cell_count > 0:
          meta, per cell:  i32 pos, u32 n_seq_id, [ext: i32 x, i32 y, i32 tok when has_cell_ext], n_seq_id x i32
          data:            u32 v_trans, u32 n_layer, u32 n_rot_k, u32 n_rot_v      <- n_rot_* are new since 0.3.16
            per layer:     i32 k_type, u64 k_row_bytes, cell_count rows
            v_trans == 0:  per layer: i32 v_type, u64 v_row_bytes, cell_count rows
            v_trans == 1:  per layer: i32 v_type, u32 v_el_bytes, u32 n_embd_v_gqa, n_embd_v_gqa x cell_count values

    The blob does not say which model layer a cache layer is; for iSWA the caller maps them (full layers to the first
    block, SWA layers to the second). Returns a list of blocks, each {"pos", "k": [n_layer, n_cells, n_embd_k_gqa],
    "v": [...], "v_trans", "n_rot_k", "n_rot_v", "k_type", "v_type"}, rows sorted by position."""
    off = 0

    def rd(fmt):
        nonlocal off
        v = struct.unpack_from(fmt, blob, off)
        off += struct.calcsize(fmt)
        return v[0] if len(v) == 1 else v

    magic = rd("<I")
    rd("<i")  # seq_id of the saved sequence
    if magic != SEQ_STATE_MAGIC:
        raise ValueError(f"magic {magic:#x}, expected {SEQ_STATE_MAGIC:#x}: not a 0.3.37 sequence state")
    blocks = []
    while off < len(blob):
        n_stream = rd("<I")
        if n_stream < 1 or n_stream > 64:
            raise ValueError(f"n_stream {n_stream} at byte {off - 4}: not a 0.3.37 sequence state")
        block = None
        for _ in range(n_stream):
            n = rd("<I")
            if n == 0:
                continue
            if block is not None:
                raise ValueError("more than one non-empty stream: use kv_unified")
            pos = np.empty(n, dtype=np.int64)
            for i in range(n):
                pos[i] = rd("<i")
                n_seq = rd("<I")
                if has_cell_ext:
                    off += 12
                off += 4 * n_seq
            v_trans, n_layer, n_rot_k, n_rot_v = rd("<I"), rd("<I"), rd("<I"), rd("<I")
            ks, vs = [], []
            for _ in range(n_layer):
                k_type, k_row = rd("<i"), rd("<Q")
                k, off = _rows(blob, off, k_type, n, k_row)
                ks.append(k)
            for _ in range(n_layer):
                v_type = rd("<i")
                if not v_trans:
                    v_row = rd("<Q")
                    v, off = _rows(blob, off, v_type, n, v_row)
                else:
                    el, d = rd("<I"), rd("<I")
                    vt, off = _rows(blob, off, v_type, d, n * el)
                    v = vt.T
                vs.append(v)
            order = np.argsort(pos, kind="stable")
            block = {"pos": pos[order], "pos_physical": pos, "k": np.stack(ks)[:, order], "v": np.stack(vs)[:, order],
                     "v_trans": bool(v_trans), "n_rot_k": n_rot_k, "n_rot_v": n_rot_v,
                     "k_type": k_type, "v_type": v_type}
        blocks.append(block)
    if off != len(blob):
        raise ValueError(f"parsed {off} of {len(blob)} bytes")
    return blocks


def save_seq(ctx, seq):
    n = L.llama_state_seq_get_size(ctx, seq)
    buf = (ctypes.c_uint8 * n)()
    got = L.llama_state_seq_get_data(ctx, buf, n, seq)
    if got != n:
        raise RuntimeError(f"llama_state_seq_get_data wrote {got} of {n} bytes")
    return bytes(buf)


def restore_seq(ctx, blob, seq):
    buf = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
    got = L.llama_state_seq_set_data(ctx, buf, len(blob), seq)
    if got == 0:
        raise RuntimeError("llama_state_seq_set_data failed")
    return got


# ---------------------------------------------------------------- control vectors

def write_control_vector(path, directions, model_hint="unknown"):
    """directions: {layer N (>= 1): float32 vector of n_embd}. The layout llama.cpp's loader reads and
    cvector-generator writes: general.architecture = "controlvector", controlvector.model_hint,
    controlvector.layer_count, F32 1-D tensors "direction.N". llama.cpp adds direction.N to the output (l_out) of
    layer N (0-based) and never applies N = n_layer, although its loader accepts it (llama-adapter.cpp:126)."""
    import gguf
    w = gguf.GGUFWriter(str(path), "controlvector")
    w.add_string("controlvector.model_hint", model_hint)
    w.add_int32("controlvector.layer_count", len(directions))
    for n in sorted(directions):
        if n < 1:
            raise ValueError("direction.0 is rejected by llama.cpp's loader")
        w.add_tensor(f"direction.{n}", np.asarray(directions[n], dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def read_control_vector(path, n_layer):
    """The flat buffer of llama_set_adapter_cvec: layer 1 at offset 0 (common_control_vector_load_one)."""
    import gguf
    r = gguf.GGUFReader(str(path))
    dirs = {}
    for t in r.tensors:
        if not t.name.startswith("direction."):
            raise ValueError(f"unexpected tensor {t.name}")
        dirs[int(t.name.split(".")[1])] = np.array(t.data, dtype=np.float32).ravel()
    n_embd = len(next(iter(dirs.values())))
    flat = np.zeros(n_embd * max(dirs), dtype=np.float32)
    for n, v in dirs.items():
        if n < 1 or n > n_layer:
            raise ValueError(f"direction.{n} outside 1..{n_layer}")
        flat[n_embd * (n - 1): n_embd * n] += v
    return flat, n_embd


def ggml_reads_control_vector(path):
    """Open the file with ggml's own gguf_init_from_file (what llama.cpp's loader calls) and list its tensors."""
    g = ggml.gguf_init_from_file(str(path).encode(), GgufInitParams(True, None))  # metadata only
    if not g:
        return None
    try:
        arch = ggml.gguf_get_val_str(g, ggml.gguf_find_key(g, b"general.architecture")).decode()
        names = [(ggml.gguf_get_tensor_name(g, i).decode(), ggml.gguf_get_tensor_type(g, i))
                 for i in range(ggml.gguf_get_n_tensors(g))]
        return {"arch": arch, "tensors": names}
    finally:
        ggml.gguf_free(g)
