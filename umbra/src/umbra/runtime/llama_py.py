"""Path A ``llama-cpp-python`` + ``ctypes`` Backend implementation for ``umbra.runtime``.

Implements all 13 methods of ``Backend`` following every verified Track 0 invariant
in ``docs/dev/SPIKE_DECISION.md``:
- Calls ``add_cuda_dll_dirs()`` before importing ``llama_cpp``.
- Primary capture via ``cb_eval`` + ``ggml_backend_tensor_get`` from bundled ``ggml-base``.
- Cross-check capture via ``llama_set_embeddings_layer_inp`` for ``lid in 0..n_layer-1``
  (strictly never ``lid == n_layer``), reading ``(n_tokens_in_batch, n_embd)``.
- Targets verified ``llama-cpp-python==0.3.37`` (``flash_attn_type`` enum).
- Closes ``gguf.GGUFReader`` memmaps cleanly on Windows.
- Dequantizes and caches ``float16`` unembed matrix to ``<cache_dir>/unembed_<sha[:12]>.f16.npy``.
"""
from __future__ import annotations

import ctypes
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..store.schema import sha256_file
from . import cvec as cvec_mod
from . import kvcells
from .backend import ForwardResult, GenerationResult, ModelInfo
from .gpu import add_cuda_dll_dirs, gpu_info
from .points import parse_points

_BACKEND_INITIALIZED = False
_NULL_LOG_CB: Any | None = None


def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x64 = x.astype(np.float64)
    rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    return ((x64 / rms) * w.astype(np.float64)).astype(np.float32)


def _close_gguf_reader(reader: Any) -> None:
    """Explicitly release ``np.memmap`` handles inside ``gguf.GGUFReader`` on Windows."""
    try:
        mm = getattr(getattr(reader, "data", None), "_mmap", None)
        if mm is not None:
            mm.close()
    except Exception:
        pass
    try:
        reader.tensors.clear()
        reader.fields.clear()
    except Exception:
        pass


def _reader_field(reader: Any, key: str, default: Any = None) -> Any:
    field = reader.fields.get(key)
    if field is None:
        return default
    try:
        val = field.contents()
        if isinstance(val, np.generic):
            return val.item()
        return val
    except Exception:
        pass
    try:
        part = field.parts[field.data[0]]
        if isinstance(part, np.ndarray):
            if part.dtype == np.uint8:
                return bytes(part).decode("utf-8", errors="replace")
            if part.size == 1:
                return part.item()
        return part
    except Exception:
        return default


def _gguf_file_type_name(ft_val: Any) -> str:
    if ft_val is None:
        return "unknown"
    try:
        import gguf

        return gguf.LlamaFileType(int(ft_val)).name
    except Exception:
        return str(ft_val)


def _read_gguf_meta_and_norm(path: Path) -> tuple[dict[str, Any], np.ndarray | None]:
    """Inspect GGUF metadata and copy ``output_norm.weight`` while closing mmap cleanly."""
    import gguf

    reader = gguf.GGUFReader(str(path))
    try:
        arch = str(_reader_field(reader, "general.architecture", "unknown"))
        name = str(_reader_field(reader, "general.name", path.stem))
        file_type = _gguf_file_type_name(_reader_field(reader, "general.file_type", None))
        rms_eps = float(_reader_field(reader, f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
        head_dim_k = _reader_field(reader, f"{arch}.attention.key_length", None)
        head_dim_v = _reader_field(reader, f"{arch}.attention.value_length", None)

        tensor_names = {t.name for t in reader.tensors}
        tied = "output.weight" not in tensor_names

        out_norm: np.ndarray | None = None
        for t in reader.tensors:
            if t.name == "output_norm.weight":
                if t.tensor_type == gguf.GGMLQuantizationType.F32:
                    out_norm = np.asarray(t.data, dtype=np.float32).copy().ravel()
                else:
                    out_norm = np.asarray(
                        gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32
                    ).copy().ravel()
                break

        meta = {
            "arch": arch,
            "name": name,
            "quant": file_type,
            "rms_eps": rms_eps,
            "head_dim_k": int(head_dim_k) if head_dim_k is not None else None,
            "head_dim_v": int(head_dim_v) if head_dim_v is not None else None,
            "tied_embeddings": tied,
            "chat_template": _reader_field(reader, "tokenizer.chat_template", None),
        }
        return meta, out_norm
    finally:
        _close_gguf_reader(reader)
        del reader
        gc.collect()


def read_gguf_shape(path: str | Path) -> Any:
    """Model sizes from GGUF metadata alone, without loading the model (for ``capture --dry-run``).

    Returns a namespace with the ``ModelInfo`` fields ``estimate_capture_bytes`` reads.
    """
    import types

    import gguf

    reader = gguf.GGUFReader(str(path))
    try:
        arch = str(_reader_field(reader, "general.architecture", "unknown"))
        n_layer = int(_reader_field(reader, f"{arch}.block_count"))
        n_embd = int(_reader_field(reader, f"{arch}.embedding_length"))
        n_head = int(_reader_field(reader, f"{arch}.attention.head_count"))
        n_head_kv = int(_reader_field(reader, f"{arch}.attention.head_count_kv", n_head))
        head_dim_k = _reader_field(reader, f"{arch}.attention.key_length", None)
        head_dim_v = _reader_field(reader, f"{arch}.attention.value_length", None)
        tokens = reader.fields.get("tokenizer.ggml.tokens")
        n_vocab = len(tokens.data) if tokens is not None else int(_reader_field(reader, f"{arch}.vocab_size", 0))
        return types.SimpleNamespace(
            arch=arch,
            n_layer=n_layer,
            n_embd=n_embd,
            n_head=n_head,
            n_head_kv=n_head_kv,
            head_dim_k=int(head_dim_k) if head_dim_k is not None else n_embd // n_head,
            head_dim_v=int(head_dim_v) if head_dim_v is not None else n_embd // n_head,
            n_vocab=int(n_vocab),
        )
    finally:
        _close_gguf_reader(reader)
        del reader
        gc.collect()


def _load_ggml_base(llama_cpp_mod: Any) -> ctypes.CDLL:
    """Locate and bind ``ggml-base`` shared library shipped alongside ``llama_cpp``."""
    pkg_dir = Path(llama_cpp_mod.__file__).resolve().parent
    if sys.platform == "win32":
        names = ["ggml-base.dll"]
    elif sys.platform == "darwin":
        names = ["libggml-base.dylib"]
    else:
        names = ["libggml-base.so"]

    candidates: list[Path] = []
    for base_dir in (pkg_dir / "lib", pkg_dir):
        if not base_dir.is_dir():
            continue
        for n in names:
            p = base_dir / n
            if p.is_file():
                candidates.append(p)
        if not candidates and sys.platform not in ("win32", "darwin"):
            candidates.extend(sorted(base_dir.glob("libggml-base.so*")))

    if not candidates:
        raise FileNotFoundError(f"could not locate ggml-base library under {pkg_dir}")

    lib = ctypes.CDLL(str(candidates[0]))
    lib.ggml_get_name.argtypes = [ctypes.c_void_p]
    lib.ggml_get_name.restype = ctypes.c_char_p
    lib.ggml_nbytes.argtypes = [ctypes.c_void_p]
    lib.ggml_nbytes.restype = ctypes.c_size_t
    lib.ggml_nelements.argtypes = [ctypes.c_void_p]
    lib.ggml_nelements.restype = ctypes.c_int64
    lib.ggml_backend_tensor_get.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.ggml_backend_tensor_get.restype = None
    lib.ggml_backend_tensor_set.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.ggml_backend_tensor_set.restype = None
    return lib


def _ensure_llama_init(L: Any, *, verbose: bool) -> None:
    global _BACKEND_INITIALIZED, _NULL_LOG_CB
    if not verbose and hasattr(L, "llama_log_set") and _NULL_LOG_CB is None:
        cb_type = L.llama_log_set.argtypes[0]
        _NULL_LOG_CB = cb_type(lambda _level, _text, _user: None)
        L.llama_log_set(_NULL_LOG_CB, None)
    if not _BACKEND_INITIALIZED:
        L.llama_backend_init()
        _BACKEND_INITIALIZED = True


def _sample_token(
    logits: np.ndarray,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    rng: np.random.Generator,
) -> int:
    if temperature <= 0.0:
        return int(np.argmax(logits))
    z = logits.astype(np.float64) / max(float(temperature), 1e-5)
    k = min(max(1, int(top_k)), z.size)
    top_idx = np.argpartition(-z, k - 1)[:k]
    top_idx = top_idx[np.argsort(-z[top_idx])]
    v = z[top_idx]
    p = np.exp(v - v.max())
    p /= p.sum()
    keep = (np.cumsum(p) - p) < float(top_p)
    keep[0] = True
    cand = top_idx[keep]
    pc = p[keep]
    pc /= pc.sum()
    return int(rng.choice(cand, p=pc))


class LlamaPyBackend:
    """Concrete ``Backend`` built on ``llama-cpp-python`` + ``ctypes`` (Path A)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        flash_attn: bool = False,
        n_threads: int | None = None,
        n_batch: int = 512,
        n_seq_max: int = 4,
        verbose: bool = False,
    ) -> None:
        self._closed = True  # flipped to False once native handles are initialized
        self._model: Any = None
        self._ctx: Any = None
        self._cvec_buf: np.ndarray | None = None

        path = Path(model_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {path}")
        self._path = path
        self._n_ctx = int(n_ctx)
        self._n_batch = int(min(max(1, n_batch), n_ctx))
        self._n_seq_max = max(4, int(n_seq_max))
        self._n_gpu_layers = int(n_gpu_layers)
        self._flash_attn = bool(flash_attn)
        self._n_threads = n_threads

        # Invariant #1: discover CUDA DLL directories before importing llama_cpp.
        add_cuda_dll_dirs()

        import llama_cpp
        import llama_cpp.llama_cpp as L

        self._llama_cpp = llama_cpp
        self._L = L
        self._ggml = _load_ggml_base(llama_cpp)
        _ensure_llama_init(L, verbose=verbose)

        # Read GGUF metadata & output_norm.weight, closing mmap before loading in llama.cpp.
        gguf_meta, out_norm = _read_gguf_meta_and_norm(path)
        self._output_norm = out_norm
        tmpl = gguf_meta.get("chat_template")
        self._chat_template: str | None = tmpl if isinstance(tmpl, str) and tmpl.strip() else None
        model_sha = sha256_file(path)

        mp = L.llama_model_default_params()
        mp.n_gpu_layers = self._n_gpu_layers
        model = L.llama_model_load_from_file(str(path).encode("utf-8"), mp)
        if not model:
            raise RuntimeError(f"llama_model_load_from_file failed for {path}")
        self._model = model

        vocab = L.llama_model_get_vocab(model)
        self._vocab = vocab
        n_layer = int(L.llama_model_n_layer(model))
        n_embd = int(L.llama_model_n_embd(model))
        n_head = int(L.llama_model_n_head(model))
        n_head_kv = int(L.llama_model_n_head_kv(model))
        n_vocab = int(L.llama_vocab_n_tokens(vocab))
        head_dim_default = n_embd // max(1, n_head)
        head_dim_k = gguf_meta["head_dim_k"] or head_dim_default
        head_dim_v = gguf_meta["head_dim_v"] or head_dim_default

        supports_gpu = (
            bool(L.llama_supports_gpu_offload())
            if hasattr(L, "llama_supports_gpu_offload")
            else False
        )
        gpu_offload = bool(
            supports_gpu
            and (self._n_gpu_layers != 0)
            and (sys.platform == "darwin" or gpu_info() is not None)
        )

        self._info = ModelInfo(
            path=str(path),
            sha256=model_sha,
            name=gguf_meta["name"],
            arch=gguf_meta["arch"],
            n_layer=n_layer,
            n_embd=n_embd,
            n_head=n_head,
            n_head_kv=n_head_kv,
            head_dim_k=int(head_dim_k),
            head_dim_v=int(head_dim_v),
            n_vocab=n_vocab,
            rms_eps=float(gguf_meta["rms_eps"]),
            tied_embeddings=bool(gguf_meta["tied_embeddings"]),
            quant=str(gguf_meta["quant"]),
            backend_name="llama_py",
            gpu_offload=gpu_offload,
            flash_attn=self._flash_attn,
            kv_type="f16",
            llama_cpp_version=str(getattr(llama_cpp, "__version__", "")),
            size_bytes=int(path.stat().st_size),
        )

        # Capture callback state (callback ref kept alive on self).
        self._capture_active: bool = False
        self._capture_last_only: bool = True
        self._wanted_nodes_bytes: set[bytes] = set()
        self._wanted_node_widths: dict[bytes, int] = {}
        self._captured_last: dict[bytes, np.ndarray] = {}
        self._captured_all: dict[bytes, list[np.ndarray]] = {}
        self._cb_error: Exception | None = None
        # Conditional steering (set_clamp): node name -> (unit direction, threshold, target, side).
        self._clamp: dict[bytes, tuple[np.ndarray, float, float, int]] = {}
        self._clamp_rows = 0
        self._clamp_hits = 0
        self._cb_eval_fn = L.ggml_backend_sched_eval_callback(self._on_eval)

        cp = L.llama_context_default_params()
        cp.n_ctx = self._n_ctx
        cp.n_batch = self._n_batch
        cp.n_ubatch = self._n_batch
        cp.n_seq_max = self._n_seq_max
        cp.kv_unified = True
        cp.no_perf = True
        if self._n_threads is not None:
            cp.n_threads = int(self._n_threads)
            cp.n_threads_batch = int(self._n_threads)
        # Handle flash_attn_type enum (0.3.37) with fallback for bool flash_attn.
        if hasattr(cp, "flash_attn_type"):
            cp.flash_attn_type = 1 if self._flash_attn else 0
        elif hasattr(cp, "flash_attn"):
            cp.flash_attn = self._flash_attn
        cp.cb_eval = self._cb_eval_fn
        cp.cb_eval_user_data = None

        ctx = L.llama_init_from_model(model, cp)
        if not ctx:
            L.llama_model_free(model)
            self._model = None
            raise RuntimeError(f"llama_init_from_model failed for {path}")
        self._ctx = ctx
        self._closed = False

    def _check_open(self) -> None:
        if self._closed or self._ctx is None or self._model is None:
            raise RuntimeError("LlamaPyBackend is closed")

    def _apply_clamp(self, tensor_ptr: Any, spec: tuple[np.ndarray, float, float, int]) -> None:
        # Only the last row: the position whose next token is being chosen (the prompt's last token, then each
        # generated one). The tensor is written back before the next layer reads it, as the scheduler computes the
        # graph up to an observed node, calls back, and goes on from there.
        u, thr, target, side = spec
        width = self._info.n_embd
        nb = int(self._ggml.ggml_nbytes(tensor_ptr))
        ne = int(self._ggml.ggml_nelements(tensor_ptr))
        row_bytes = width * 4
        if nb != ne * 4 or ne % width or nb < row_bytes:
            return
        row = np.empty(width, dtype=np.float32)
        self._ggml.ggml_backend_tensor_get(tensor_ptr, row.ctypes.data_as(ctypes.c_void_p), nb - row_bytes, row_bytes)
        p = float(row @ u)
        self._clamp_rows += 1
        if (side > 0 and p < thr) or (side < 0 and p > thr):
            row += np.float32(target - p) * u
            self._ggml.ggml_backend_tensor_set(tensor_ptr, row.ctypes.data_as(ctypes.c_void_p), nb - row_bytes, row_bytes)
            self._clamp_hits += 1

    def _on_eval(self, tensor_ptr: Any, ask: bool, _user_data: Any) -> bool:
        if not self._capture_active and not self._clamp:
            return False if ask else True
        try:
            raw_name = self._ggml.ggml_get_name(tensor_ptr)
            spec = self._clamp.get(raw_name) if (raw_name and self._clamp) else None
            want = bool(self._capture_active and raw_name and raw_name in self._wanted_nodes_bytes)
            if spec is None and not want:
                return False if ask else True
            if ask:
                return True
            if spec is not None:
                self._apply_clamp(tensor_ptr, spec)
            if not want:
                return True

            nb = int(self._ggml.ggml_nbytes(tensor_ptr))
            ne = int(self._ggml.ggml_nelements(tensor_ptr))
            if nb <= 0 or ne <= 0:
                return True

            width = self._wanted_node_widths.get(raw_name, self._info.n_embd)
            row_bytes = width * 4
            if self._capture_last_only and nb == ne * 4 and nb >= row_bytes and (ne % width == 0):
                buf = np.empty(width, dtype=np.float32)
                self._ggml.ggml_backend_tensor_get(
                    tensor_ptr,
                    buf.ctypes.data_as(ctypes.c_void_p),
                    nb - row_bytes,
                    row_bytes,
                )
                self._captured_last[raw_name] = buf
            elif nb == ne * 4:
                buf = np.empty(ne, dtype=np.float32)
                self._ggml.ggml_backend_tensor_get(
                    tensor_ptr,
                    buf.ctypes.data_as(ctypes.c_void_p),
                    0,
                    nb,
                )
                arr = buf.reshape(-1, width) if (ne % width == 0) else buf
                self._captured_all.setdefault(raw_name, []).append(arr)
            else:
                raw = np.empty(nb, dtype=np.uint8)
                self._ggml.ggml_backend_tensor_get(
                    tensor_ptr,
                    raw.ctypes.data_as(ctypes.c_void_p),
                    0,
                    nb,
                )
                self._captured_all.setdefault(raw_name, []).append(raw)
        except Exception as exc:
            self._cb_error = exc
        return True

    @property
    def info(self) -> ModelInfo:
        return self._info

    def chat_template(self) -> str | None:
        """The GGUF's ``tokenizer.chat_template`` (Jinja), or None when the file has none."""
        return getattr(self, "_chat_template", None)

    def tokenize(
        self, text: str, *, add_bos: bool = True, special: bool = True
    ) -> list[int]:
        self._check_open()
        raw = text.encode("utf-8")
        cap = max(16, len(raw) + 8)
        buf = (ctypes.c_int32 * cap)()
        n = int(
            self._L.llama_tokenize(
                self._vocab, raw, len(raw), buf, cap, bool(add_bos), bool(special)
            )
        )
        if n < 0:
            cap = -n
            buf = (ctypes.c_int32 * cap)()
            n = int(
                self._L.llama_tokenize(
                    self._vocab, raw, len(raw), buf, cap, bool(add_bos), bool(special)
                )
            )
        if n < 0:
            raise RuntimeError(f"llama_tokenize failed with code {n}")
        return [int(buf[i]) for i in range(n)]

    def token_pieces(self, token_ids: Sequence[int]) -> list[str]:
        self._check_open()
        out: list[str] = []
        cap = 64
        buf = ctypes.create_string_buffer(cap)
        for tid in token_ids:
            t = int(tid)
            n = int(self._L.llama_token_to_piece(self._vocab, t, buf, cap, 0, True))
            if n < 0:
                need = -n + 1
                tmp = ctypes.create_string_buffer(need)
                n = int(self._L.llama_token_to_piece(self._vocab, t, tmp, need, 0, True))
                out.append(tmp.raw[: max(0, n)].decode("utf-8", errors="replace"))
            else:
                out.append(buf.raw[:n].decode("utf-8", errors="replace"))
        return out

    def detokenize(self, token_ids: Sequence[int]) -> str:
        self._check_open()
        toks = [int(t) for t in token_ids]
        if not toks:
            return ""
        if hasattr(self._L, "llama_detokenize"):
            arr = (ctypes.c_int32 * len(toks))(*toks)
            cap = max(64, len(toks) * 8)
            buf = ctypes.create_string_buffer(cap)
            n = int(self._L.llama_detokenize(self._vocab, arr, len(toks), buf, cap, False, False))
            if n < 0:
                cap = -n + 1
                buf = ctypes.create_string_buffer(cap)
                n = int(self._L.llama_detokenize(self._vocab, arr, len(toks), buf, cap, False, False))
            if n >= 0:
                return buf.raw[:n].decode("utf-8", errors="replace")
        return "".join(self.token_pieces(toks))

    def _decode_layer_inp_chunk(
        self,
        tokens: list[int],
        pos0: int,
        *,
        lids: list[int],
        logits_last: bool,
    ) -> tuple[dict[int, np.ndarray], np.ndarray | None]:
        """Decode ``tokens`` capturing ``layer_inp`` for valid ``lids`` in ``0..n_layer-1``."""
        L_mod = self._L
        ctx = self._ctx
        D = self._info.n_embd
        n_layer = self._info.n_layer
        valid_lids = [lid for lid in lids if 0 <= lid < n_layer]
        collected: dict[int, list[np.ndarray]] = {lid: [] for lid in valid_lids}

        for lid in valid_lids:
            L_mod.llama_set_embeddings_layer_inp(ctx, lid, True)
        try:
            n = len(tokens)
            done = 0
            logits: np.ndarray | None = None
            while done < n:
                k = min(self._n_batch, n - done)
                is_last_mb = (done + k) == n
                mb_logits = kvcells.decode(
                    L_mod,
                    ctx,
                    0,
                    pos0 + done,
                    tokens=tokens[done : done + k],
                    n_batch=self._n_batch,
                    logits_last=(logits_last and is_last_mb),
                )
                if is_last_mb:
                    logits = mb_logits
                # Invariant #2: layer_inp buffer shape is (n_tokens_in_batch, n_embd).
                for lid in valid_lids:
                    ptr = L_mod.llama_get_embeddings_layer_inp(ctx, lid)
                    if not ptr:
                        raise RuntimeError(f"llama_get_embeddings_layer_inp returned NULL for lid={lid}")
                    arr = np.ctypeslib.as_array(ptr, shape=(k, D)).copy()
                    collected[lid].append(arr)
                done += k
        finally:
            for lid in valid_lids:
                L_mod.llama_set_embeddings_layer_inp(ctx, lid, False)

        merged = {
            lid: (parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0))
            for lid, parts in collected.items()
        }
        return merged, logits

    def _pool(self, arr: np.ndarray, at: str) -> np.ndarray:
        if at == "last":
            return arr[-1].copy()
        if at == "mean":
            return arr.mean(axis=0).astype(np.float32)
        return arr.copy()

    def forward(
        self,
        tokens: Sequence[int],
        *,
        points: Sequence[str] = ("resid",),
        at: str = "last",
        capture_method: str = "cb_eval",
        return_logits: bool = True,
    ) -> ForwardResult:
        return self.forward_chunks(
            [tokens],
            points=points,
            at=at,
            capture_method=capture_method,
            return_logits=return_logits,
        )

    def forward_chunks(
        self,
        chunks: Sequence[Sequence[int]],
        *,
        points: Sequence[str] = ("resid",),
        at: str = "last",
        capture_method: str = "cb_eval",
        return_logits: bool = True,
    ) -> ForwardResult:
        self._check_open()
        if at not in ("last", "mean", "all"):
            raise ValueError(f"at must be 'last', 'mean', or 'all' (got {at!r})")
        if capture_method not in ("cb_eval", "layer_inp", "none"):
            raise ValueError(
                f"capture_method must be 'cb_eval', 'layer_inp', or 'none' (got {capture_method!r})"
            )

        non_empty = [[int(t) for t in ch] for ch in chunks if len(ch) > 0]
        if not non_empty:
            raise ValueError("chunks must contain at least one token")
        total_tokens = sum(len(ch) for ch in non_empty)
        if total_tokens > self._n_ctx:
            raise ValueError(
                f"total tokens ({total_tokens}) exceeds context length n_ctx={self._n_ctx}"
            )

        spec = parse_points(points, self._info)
        want_logits = bool(return_logits or spec["want_logits"])

        L_mod = self._L
        ctx = self._ctx
        kvcells.clear(L_mod, ctx, 0)

        # Decode prefix chunks in their exact batch shapes with capture disabled.
        self._capture_active = False
        pos = 0
        for ch in non_empty[:-1]:
            kvcells.decode(L_mod, ctx, 0, pos, tokens=ch, n_batch=self._n_batch, logits_last=False)
            pos += len(ch)

        last_chunk = non_empty[-1]
        last_pos0 = pos
        n_layer = self._info.n_layer

        logits: np.ndarray | None = None
        resid_out: np.ndarray | None = None
        resid_final_out: np.ndarray | None = None
        embed_out: np.ndarray | None = None
        extra_out: dict[str, np.ndarray] = {}

        if capture_method == "none":
            logits = kvcells.decode(
                L_mod, ctx, 0, last_pos0, tokens=last_chunk, n_batch=self._n_batch, logits_last=want_logits
            )
        elif capture_method == "cb_eval":
            wanted_names: set[str] = set(spec["graph_nodes"])
            if (spec["want_resid_all"] or spec["want_resid_final"]) and n_layer > 0:
                wanted_names.add(f"l_out-{n_layer - 1}")
            self._wanted_nodes_bytes = {n.encode("utf-8") for n in wanted_names}
            self._wanted_node_widths = {
                n.encode("utf-8"): int(w) for n, w in spec.get("node_widths", {}).items()
            }
            if (spec["want_resid_all"] or spec["want_resid_final"]) and n_layer > 0:
                self._wanted_node_widths.setdefault(
                    f"l_out-{n_layer - 1}".encode("utf-8"), self._info.n_embd
                )
            self._captured_last = {}
            self._captured_all = {}
            self._cb_error = None
            self._capture_last_only = at == "last"
            self._capture_active = bool(self._wanted_nodes_bytes)
            last_layer_suffix = f"-{n_layer - 1}"
            needs_last_layer = n_layer > 0 and any(
                n.endswith(last_layer_suffix) for n in wanted_names
            )
            need_logits_all = (at != "last") and needs_last_layer
            need_logits_last = want_logits or (at == "last" and needs_last_layer)
            try:
                logits = kvcells.decode(
                    L_mod,
                    ctx,
                    0,
                    last_pos0,
                    tokens=last_chunk,
                    n_batch=self._n_batch,
                    logits_last=need_logits_last,
                    logits_all=need_logits_all,
                )
                if not want_logits:
                    logits = None
            finally:
                self._capture_active = False
                self._wanted_nodes_bytes = set()
                self._wanted_node_widths = {}
                self._wanted_node_widths = {}

            if self._cb_error is not None:
                err = self._cb_error
                self._cb_error = None
                raise RuntimeError(f"cb_eval capture failed: {err}") from err

            def _get_node(node: str) -> np.ndarray:
                key = node.encode("utf-8")
                if self._capture_last_only:
                    if key not in self._captured_last:
                        raise RuntimeError(
                            f"graph node {node!r} was not captured by cb_eval "
                            f"(captured: {sorted(k.decode('utf-8') for k in self._captured_last)})"
                        )
                    return self._captured_last[key].copy()
                if key not in self._captured_all:
                    raise RuntimeError(
                        f"graph node {node!r} was not captured by cb_eval "
                        f"(captured: {sorted(k.decode('utf-8') for k in self._captured_all)})"
                    )
                parts = self._captured_all[key]
                return parts[0].copy() if len(parts) == 1 else np.concatenate(parts, axis=0)

            if spec["want_embed"]:
                raw_e = _get_node("embd")
                embed_out = raw_e if at == "last" else self._pool(raw_e, at)

            if spec["resid_layers"]:
                per_layer = [_get_node(f"l_out-{l}") for l in spec["resid_layers"]]
                if at == "last":
                    stacked = np.stack(per_layer, axis=0)  # (K, D)
                    resid_out = stacked
                else:
                    # each item is (T, D) -> stack along layer axis => (T, K, D)
                    stacked_t = np.stack(per_layer, axis=1)
                    resid_out = self._pool(stacked_t, at)
                for l in spec["resid_explicit_layers"]:
                    raw_l = _get_node(f"l_out-{l}")
                    extra_out[f"resid.{l}"] = raw_l if at == "last" else self._pool(raw_l, at)

            want_final = spec["want_resid_final"] or spec["want_resid_all"]
            if want_final and n_layer > 0 and self._output_norm is not None:
                raw_last = _get_node(f"l_out-{n_layer - 1}")
                normed = _rms_norm(raw_last, self._output_norm, eps=self._info.rms_eps)
                resid_final_out = normed if at == "last" else self._pool(normed, at)

            for fam, fspec in spec["extra_families"].items():
                prefix = fam
                per_l = [_get_node(f"{prefix}-{l}") for l in fspec["layers"]]
                if fspec["all"] and per_l:
                    if at == "last":
                        extra_out[fam] = np.stack(per_l, axis=0)
                    else:
                        extra_out[fam] = self._pool(np.stack(per_l, axis=1), at)
                for l in fspec["explicit_layers"]:
                    raw_l = _get_node(f"{prefix}-{l}")
                    extra_out[f"{fam}.{l}"] = raw_l if at == "last" else self._pool(raw_l, at)

        else:  # capture_method == "layer_inp"
            # Invariant #2: lid in 0..n_layer-1 ONLY; lid=0 is embd, lid=l is l_out-(l-1).
            needed_lids: set[int] = set()
            if spec["want_embed"]:
                needed_lids.add(0)
            for l in spec["resid_layers"]:
                if l + 1 < n_layer:
                    needed_lids.add(l + 1)
            lids_sorted = sorted(needed_lids)
            captured_li, logits = self._decode_layer_inp_chunk(
                last_chunk, last_pos0, lids=lids_sorted, logits_last=want_logits
            )
            if spec["want_embed"] and 0 in captured_li:
                embed_out = self._pool(captured_li[0], at)
            if spec["resid_layers"]:
                avail_layers = [l for l in spec["resid_layers"] if (l + 1) in captured_li]
                if avail_layers:
                    stacked_t = np.stack([captured_li[l + 1] for l in avail_layers], axis=1)  # (T, K, D)
                    resid_out = self._pool(stacked_t, at)
                for l in spec["resid_explicit_layers"]:
                    if (l + 1) in captured_li:
                        extra_out[f"resid.{l}"] = self._pool(captured_li[l + 1], at)

        # Optional KV cache export for k / v points
        k_out: np.ndarray | None = None
        v_out: np.ndarray | None = None
        want_k = bool(spec["k_layers"])
        want_v = bool(spec["v_layers"])
        if want_k or want_v:
            kv = kvcells.export_kv(L_mod, ctx, 0, p0=last_pos0, p1=last_pos0 + len(last_chunk))
            T_last = len(last_chunk)
            Hkv = self._info.n_head_kv
            hdk = self._info.head_dim_k
            hdv = self._info.head_dim_v
            if want_k and kv["k"] is not None:
                # kv["k"]: (L, T, Hkv * hdk) -> (T, L, Hkv, hdk)
                k_all = np.transpose(kv["k"], (1, 0, 2)).reshape(T_last, n_layer, Hkv, hdk)
                if spec["want_k_all"]:
                    k_out = self._pool(k_all, at)
                else:
                    k_out = self._pool(k_all[:, spec["k_layers"]], at)
                for l in spec["k_explicit_layers"]:
                    extra_out[f"k.{l}"] = self._pool(k_all[:, l], at)
            if want_v and kv["v"] is not None:
                v_all = np.transpose(kv["v"], (1, 0, 2)).reshape(T_last, n_layer, Hkv, hdv)
                if spec["want_v_all"]:
                    v_out = self._pool(v_all, at)
                else:
                    v_out = self._pool(v_all[:, spec["v_layers"]], at)
                for l in spec["v_explicit_layers"]:
                    extra_out[f"v.{l}"] = self._pool(v_all[:, l], at)

        return ForwardResult(
            token_ids=list(last_chunk),
            token_texts=self.token_pieces(last_chunk),
            logits=logits.astype(np.float32, copy=False) if logits is not None else None,
            resid=resid_out,
            resid_final=resid_final_out,
            embed=embed_out,
            k=k_out,
            v=v_out,
            extra=extra_out,
        )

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
    ) -> GenerationResult:
        self._check_open()
        prompt_ids = [int(t) for t in tokens]
        if not prompt_ids:
            raise ValueError("prompt tokens must be non-empty")
        if len(prompt_ids) + max(0, int(max_tokens)) > self._n_ctx:
            raise ValueError(
                f"prompt ({len(prompt_ids)}) + max_tokens ({max_tokens}) exceeds n_ctx={self._n_ctx}"
            )

        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        L_mod = self._L
        ctx = self._ctx
        n_layer = self._info.n_layer
        eos_id = int(L_mod.llama_vocab_eos(self._vocab))
        has_is_eog = hasattr(L_mod, "llama_vocab_is_eog")

        kvcells.clear(L_mod, ctx, 0)

        l_nodes = [f"l_out-{l}".encode("utf-8") for l in range(n_layer)]
        wanted_set = set(l_nodes)

        def _decode_step(step_tokens: list[int], pos0: int) -> tuple[np.ndarray, np.ndarray | None]:
            self._cb_error = None
            if capture_resid:
                self._wanted_nodes_bytes = wanted_set
                self._captured_last = {}
                self._capture_last_only = True
                self._capture_active = True
            else:
                self._capture_active = False
            try:
                logits = kvcells.decode(
                    L_mod, ctx, 0, pos0, tokens=step_tokens, n_batch=self._n_batch, logits_last=True
                )
            finally:
                self._capture_active = False
                self._wanted_nodes_bytes = set()
                self._wanted_node_widths = {}
            if self._cb_error is not None:
                err = self._cb_error
                self._cb_error = None
                raise RuntimeError(f"cb_eval failed during generate: {err}") from err
            assert logits is not None
            resid_step: np.ndarray | None = None
            if capture_resid:
                resid_step = np.stack([self._captured_last[k].copy() for k in l_nodes], axis=0)
            return logits, resid_step

        gen_ids: list[int] = []
        gen_pieces: list[str] = []
        resid_steps: list[np.ndarray] = []

        logits, resid_step = _decode_step(prompt_ids, 0)
        pos = len(prompt_ids)
        logits_last: np.ndarray | None = logits

        for step in range(int(max_tokens)):
            if capture_resid and resid_step is not None:
                resid_steps.append(resid_step)
            nxt = _sample_token(
                logits, temperature=temperature, top_k=top_k, top_p=top_p, rng=rng
            )
            is_eos = (nxt == eos_id) or (has_is_eog and bool(L_mod.llama_vocab_is_eog(self._vocab, nxt)))
            if is_eos:
                break
            gen_ids.append(nxt)
            piece = self.token_pieces([nxt])[0]
            gen_pieces.append(piece)
            if on_token is not None:
                on_token(nxt, piece)
            if step + 1 < int(max_tokens):
                logits, resid_step = _decode_step([nxt], pos)
                logits_last = logits
                pos += 1

        return GenerationResult(
            prompt_ids=prompt_ids,
            token_ids=gen_ids,
            token_texts=gen_pieces,
            text="".join(gen_pieces),
            resid=np.stack(resid_steps, axis=0) if (capture_resid and resid_steps) else None,
            logits_last=logits_last.copy() if logits_last is not None else None,
            seconds=time.perf_counter() - t0,
        )

    def set_cvec(
        self,
        vectors: str | Path | Mapping[int, np.ndarray] | np.ndarray | None,
        *,
        strength: float = 1.0,
        layer_start: int | None = None,
        layer_end: int | None = None,
        one_based: bool = True,
    ) -> None:
        self._check_open()
        if vectors is None:
            cvec_mod.clear_cvec(self._L, self._ctx, self._info.n_embd)
            self._cvec_buf = None
            return
        buf, il_start, il_end = cvec_mod.load_cvec_array(
            vectors,
            self._info.n_layer,
            self._info.n_embd,
            strength=strength,
            layer_start=layer_start,
            layer_end=layer_end,
            one_based=one_based,
        )
        self._cvec_buf = buf
        cvec_mod.apply_cvec(self._L, self._ctx, buf, self._info.n_embd, il_start, il_end)

    def set_clamp(self, spec: Mapping[int, tuple[np.ndarray, float, float, int]] | None) -> None:
        """Conditional steering on the residual stream, or ``None`` to stop it.

        ``spec`` maps a 0-based layer ``l`` to ``(direction, threshold, target, side)``: at ``l_out-l`` of the position
        being predicted, the projection ``p`` on the unit direction is moved to ``target`` when it is on the wrong
        side of ``threshold`` (below it for ``side`` > 0, above it for ``side`` < 0); the rest of the state is kept.
        ``clamp_stats()`` counts the rows read and changed since the last call.
        """
        self._check_open()
        self._clamp = {}
        self._clamp_rows = self._clamp_hits = 0
        if not spec:
            return
        for l, (u, thr, target, side) in spec.items():
            v = np.asarray(u, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(v))
            if v.size != self._info.n_embd or n == 0.0:
                raise ValueError(f"clamp direction for layer {l} must be a non-zero vector of {self._info.n_embd}")
            self._clamp[f"l_out-{int(l)}".encode("utf-8")] = (v / n, float(thr), float(target), 1 if side > 0 else -1)

    def clamp_stats(self) -> tuple[int, int]:
        out = (self._clamp_rows, self._clamp_hits)
        self._clamp_rows = self._clamp_hits = 0
        return out

    def get_output_norm(self) -> np.ndarray | None:
        return None if self._output_norm is None else self._output_norm.copy()

    def get_unembed_matrix(self, *, cache_dir: str | Path | None = None) -> np.ndarray:
        self._check_open()
        cdir = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache" / "umbra" / "unembed")
        cdir.mkdir(parents=True, exist_ok=True)
        cache_path = cdir / f"unembed_{self._info.sha256[:12]}.f16.npy"
        if cache_path.is_file():
            return np.load(cache_path, mmap_mode="r")

        import gguf

        reader = gguf.GGUFReader(str(self._path))
        try:
            target = None
            for t in reader.tensors:
                if t.name == "output.weight":
                    target = t
                    break
            if target is None:
                for t in reader.tensors:
                    if t.name == "token_embd.weight":
                        target = t
                        break
            if target is None:
                raise RuntimeError(
                    f"neither 'output.weight' nor 'token_embd.weight' found in {self._path}"
                )

            if target.tensor_type == gguf.GGMLQuantizationType.F32:
                mat = np.asarray(target.data, dtype=np.float32).reshape(
                    self._info.n_vocab, self._info.n_embd
                )
                f16 = mat.astype(np.float16, copy=True)
            elif target.tensor_type == gguf.GGMLQuantizationType.F16:
                f16 = np.asarray(target.data, dtype=np.float16).reshape(
                    self._info.n_vocab, self._info.n_embd
                ).copy()
            else:
                deq = gguf.quants.dequantize(target.data, target.tensor_type)
                f16 = np.asarray(deq, dtype=np.float16).reshape(
                    self._info.n_vocab, self._info.n_embd
                ).copy()
        finally:
            _close_gguf_reader(reader)
            del reader
            gc.collect()

        tmp_path = cdir / f".tmp_{os.getpid()}_{self._info.sha256[:12]}.npy"
        try:
            np.save(tmp_path, f16)
            os.replace(tmp_path, cache_path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        return np.load(cache_path, mmap_mode="r")

    def kv_transplant(
        self,
        prefix_src: Sequence[int],
        span_tokens: Sequence[int],
        prefix_dst: Sequence[int],
        suffix_tokens: Sequence[int],
        *,
        mode: str = "transplant",
        seed: int = 0,
    ) -> dict[str, Any]:
        self._check_open()
        if mode not in ("transplant", "clean", "noise", "zero"):
            raise ValueError(f"unsupported kv_transplant mode: {mode!r}")

        p_src = [int(t) for t in prefix_src]
        span = [int(t) for t in span_tokens]
        p_dst = [int(t) for t in prefix_dst]
        suf = [int(t) for t in suffix_tokens]
        if not span:
            raise ValueError("span_tokens must be non-empty")
        if not suf:
            raise ValueError("suffix_tokens must be non-empty")

        L_mod = self._L
        ctx = self._ctx
        self._capture_active = False
        n_layer = self._info.n_layer
        Hkv = self._info.n_head_kv
        hdk = self._info.head_dim_k
        hdv = self._info.head_dim_v

        try:
            for s in (0, 1, 2, 3):
                kvcells.clear(L_mod, ctx, s)

            # 1) Encode source context (prefix_src + span) into seq 1 and park span into seq 2.
            if p_src:
                kvcells.decode(L_mod, ctx, 1, 0, tokens=p_src, n_batch=self._n_batch, logits_last=False)
            kvcells.decode(L_mod, ctx, 1, len(p_src), tokens=span, n_batch=self._n_batch, logits_last=False)
            kvcells.park(L_mod, ctx, src=1, p0=len(p_src), p1=len(p_src) + len(span), park_seq=2)
            kvcells.clear(L_mod, ctx, 1)

            # Shift parked span to destination slot [len(p_dst), len(p_dst) + len(span)).
            delta = len(p_dst) - len(p_src)
            if delta != 0:
                kvcells.shift(L_mod, ctx, 2, delta, apply=True)

            span_blob = kvcells.save(L_mod, ctx, 2)
            parsed_span = kvcells.parse_state(span_blob)
            span_k = np.transpose(parsed_span["k"], (1, 0, 2)).reshape(len(span), n_layer, Hkv, hdk)
            span_v = np.transpose(parsed_span["v"], (1, 0, 2)).reshape(len(span), n_layer, Hkv, hdv)

            # 2) Execute target mode on seq 0.
            if mode == "clean":
                kvcells.clear(L_mod, ctx, 2)
                pos = 0
                if p_dst:
                    kvcells.decode(L_mod, ctx, 0, pos, tokens=p_dst, n_batch=self._n_batch, logits_last=False)
                    pos += len(p_dst)
                kvcells.decode(L_mod, ctx, 0, pos, tokens=span, n_batch=self._n_batch, logits_last=False)
                pos += len(span)
                logits = kvcells.decode(L_mod, ctx, 0, pos, tokens=suf, n_batch=self._n_batch, logits_last=True)
            elif mode == "transplant":
                if p_dst:
                    kvcells.decode(L_mod, ctx, 0, 0, tokens=p_dst, n_batch=self._n_batch, logits_last=False)
                next_pos = kvcells.place(L_mod, ctx, park_seq=2, dst=0)
                logits = kvcells.decode(L_mod, ctx, 0, next_pos, tokens=suf, n_batch=self._n_batch, logits_last=True)
            else:  # "noise" or "zero"
                k_orig = parsed_span["k"]
                v_orig = parsed_span["v"]
                if mode == "zero":
                    k_new = np.zeros_like(k_orig)
                    v_new = np.zeros_like(v_orig)
                else:
                    rng = np.random.default_rng(seed)
                    k_std = np.std(k_orig, axis=(1, 2), keepdims=True).astype(np.float32) + 1e-6
                    v_std = np.std(v_orig, axis=(1, 2), keepdims=True).astype(np.float32) + 1e-6
                    k_new = (rng.standard_normal(k_orig.shape) * k_std).astype(np.float32)
                    v_new = (rng.standard_normal(v_orig.shape) * v_std).astype(np.float32)
                mod_blob = kvcells.pack_state_with_kv(span_blob, k_new=k_new, v_new=v_new)
                kvcells.clear(L_mod, ctx, 2)
                kvcells.restore(L_mod, ctx, mod_blob, 3)
                if p_dst:
                    kvcells.decode(L_mod, ctx, 0, 0, tokens=p_dst, n_batch=self._n_batch, logits_last=False)
                next_pos = kvcells.place(L_mod, ctx, park_seq=3, dst=0)
                logits = kvcells.decode(L_mod, ctx, 0, next_pos, tokens=suf, n_batch=self._n_batch, logits_last=True)
        finally:
            for s in (1, 2, 3):
                kvcells.clear(L_mod, ctx, s)

        assert logits is not None
        return {
            "mode": mode,
            "logits": logits.astype(np.float32, copy=False),
            "top1": int(np.argmax(logits)),
            "span_k": span_k.astype(np.float32, copy=False),
            "span_v": span_v.astype(np.float32, copy=False),
        }

    def kv_roundtrip_check(self, tokens: Sequence[int]) -> dict[str, Any]:
        self._check_open()
        toks = [int(t) for t in tokens]
        if len(toks) < 2:
            raise ValueError("kv_roundtrip_check requires at least 2 tokens")

        L_mod = self._L
        ctx = self._ctx
        self._capture_active = False
        prefix = toks[:-1]
        tail = toks[-1:]

        try:
            kvcells.clear(L_mod, ctx, 0)
            kvcells.clear(L_mod, ctx, 1)

            kvcells.decode(L_mod, ctx, 0, 0, tokens=prefix, n_batch=self._n_batch, logits_last=False)
            blob0 = kvcells.save(L_mod, ctx, 0)
            p0 = kvcells.parse_state(blob0)
            logits_ref = kvcells.decode(
                L_mod, ctx, 0, len(prefix), tokens=tail, n_batch=self._n_batch, logits_last=True
            )

            kvcells.clear(L_mod, ctx, 0)
            kvcells.clear(L_mod, ctx, 1)
            kvcells.restore(L_mod, ctx, blob0, 1)
            blob1 = kvcells.save(L_mod, ctx, 1)
            p1 = kvcells.parse_state(blob1)
            logits_restored = kvcells.decode(
                L_mod, ctx, 1, len(prefix), tokens=tail, n_batch=self._n_batch, logits_last=True
            )
        finally:
            kvcells.clear(L_mod, ctx, 0)
            kvcells.clear(L_mod, ctx, 1)

        assert logits_ref is not None and logits_restored is not None
        k_max_abs = float(np.max(np.abs(p0["k"] - p1["k"])))
        v_max_abs = float(np.max(np.abs(p0["v"] - p1["v"])))
        logits_rel = float(
            np.linalg.norm(logits_ref.astype(np.float64) - logits_restored.astype(np.float64))
            / (np.linalg.norm(logits_ref.astype(np.float64)) + 1e-12)
        )
        argmax_eq = bool(int(np.argmax(logits_ref)) == int(np.argmax(logits_restored)))
        ok = bool(k_max_abs == 0.0 and v_max_abs == 0.0 and argmax_eq and logits_rel < 1e-2)

        return {
            "ok": ok,
            "blob_format": str(p0.get("format", "unknown")),
            "n_cells": int(len(p0["pos"])),
            "k_max_abs": k_max_abs,
            "v_max_abs": v_max_abs,
            "logits_rel": logits_rel,
            "argmax_eq": argmax_eq,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._capture_active = False
        L_mod = getattr(self, "_L", None)
        if L_mod is not None:
            if self._ctx is not None:
                try:
                    L_mod.llama_free(self._ctx)
                finally:
                    self._ctx = None
            if self._model is not None:
                try:
                    L_mod.llama_model_free(self._model)
                finally:
                    self._model = None
        self._cvec_buf = None

    def __enter__(self) -> "LlamaPyBackend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
