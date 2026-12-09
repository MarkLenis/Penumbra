"""Deterministic, dependency-free MockBackend for CPU CI and fast tests.

Implements the full ``Backend`` protocol using only NumPy, with realistic
invariants so ``doctor``, ``capture``, ``lens``, ``kv``, ``contrast``,
``steer``, ``serve``, and ``mcp`` can all be tested end-to-end without a GPU
or ``llama-cpp-python``:

- ``RMSNorm(resid[-1], output_norm) @ W_out.T == logits`` (lens matches logits).
- ``cb_eval`` and ``layer_inp`` capture paths agree bit-for-bit.
- Layer-0 K/V depend only on each token's own embedding and position (context-invariant),
  while layers ``1..n_layer-1`` mix prior context (context-sensitive for ``contrast``).
- ``set_cvec`` matches ``LlamaPyBackend`` / ``llama_set_adapter_cvec``: buffer shape
  ``(n_layer-1, n_embd)``, row ``il - 1`` is added to the output of 0-based block ``il``
  (``l_out-il``) for 1-based ``il`` in ``[layer_start, layer_end]`` within ``1..n_layer-1``;
  block 0 is never steered, and a non-zero vector for ``il = n_layer`` is dropped with a warning.
- ``kv_transplant`` mixes transplanted vs destination K/V states so ``contrast`` and
  controls (``clean``, ``noise``, ``zero``) behave realistically.
"""
from __future__ import annotations

import hashlib
import struct
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import cvec as cvec_mod
from . import kvcells
from .backend import ForwardResult, GenerationResult, ModelInfo


def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x64 = x.astype(np.float64)
    rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return ((x64 / rms) * w.astype(np.float64)).astype(np.float32)


def _rope(x: np.ndarray, pos: int) -> np.ndarray:
    """Simple deterministic 2D rotary rotation by position for K vectors."""
    out = x.astype(np.float32).copy()
    d = out.shape[-1]
    half = d // 2
    idx = np.arange(half, dtype=np.float64)
    theta = pos * (10000.0 ** (-2.0 * idx / max(d, 2)))
    c = np.cos(theta).astype(np.float32)
    s = np.sin(theta).astype(np.float32)
    x0 = out[..., :half]
    x1 = out[..., half : 2 * half]
    out[..., :half] = x0 * c - x1 * s
    out[..., half : 2 * half] = x0 * s + x1 * c
    return out


class MockBackend:
    """Deterministic mock transformer backend matching ``Backend``."""

    def __init__(
        self,
        *,
        n_layer: int = 4,
        n_embd: int = 32,
        n_head: int = 4,
        n_head_kv: int = 2,
        n_vocab: int = 256,
        arch: str = "qwen3",
        name: str = "mock-qwen3-4L",
        seed: int = 0,
    ) -> None:
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        head_dim = n_embd // n_head
        rng = np.random.default_rng(seed)

        self._E = (rng.standard_normal((n_vocab, n_embd)) * 0.25).astype(np.float32)
        self._W_out = (rng.standard_normal((n_vocab, n_embd)) * 0.25).astype(np.float32)
        self._out_norm = (1.0 + 0.05 * rng.standard_normal(n_embd)).astype(np.float32)

        # Small residual update matrices and K/V projections per layer
        self._W_res = (rng.standard_normal((n_layer, n_embd, n_embd)) * (0.15 / np.sqrt(n_embd))).astype(np.float32)
        self._W_ctx = (rng.standard_normal((n_layer, n_embd, n_embd)) * (0.20 / np.sqrt(n_embd))).astype(np.float32)
        kv_dim = n_head_kv * head_dim
        self._W_k = (rng.standard_normal((n_layer, n_embd, kv_dim)) * (0.3 / np.sqrt(n_embd))).astype(np.float32)
        self._W_v = (rng.standard_normal((n_layer, n_embd, kv_dim)) * (0.3 / np.sqrt(n_embd))).astype(np.float32)

        self._cvec: dict[int, np.ndarray] = {}
        self._clamp: dict[int, tuple[np.ndarray, float, float, int]] = {}
        self._clamp_rows = 0
        self._clamp_hits = 0
        self._closed = False

        sha = hashlib.sha256(f"{name}:{arch}:{n_layer}:{n_embd}:{seed}".encode()).hexdigest()
        self._info = ModelInfo(
            path=f"mock://{name}",
            sha256=sha,
            name=name,
            arch=arch,
            n_layer=n_layer,
            n_embd=n_embd,
            n_head=n_head,
            n_head_kv=n_head_kv,
            head_dim_k=head_dim,
            head_dim_v=head_dim,
            n_vocab=n_vocab,
            rms_eps=1e-6,
            tied_embeddings=False,
            quant="mock",
            backend_name="mock",
            gpu_offload=False,
            flash_attn=False,
            kv_type="f16",
            llama_cpp_version="mock",
            size_bytes=0,
        )

        # Byte-level printable vocabulary so tokenize/detokenize round-trip cleanly
        self._vocab = [f"<tok_{i}>" for i in range(n_vocab)]
        self._vocab[0] = "<bos>"
        self._vocab[1] = "<eos>"
        for b in range(32, min(127, n_vocab - 2)):
            self._vocab[b] = chr(b)
        self._word_to_id: dict[str, int] = {}

    @property
    def info(self) -> ModelInfo:
        return self._info

    def tokenize(self, text: str, *, add_bos: bool = True, special: bool = True) -> list[int]:
        ids: list[int] = [0] if add_bos else []
        if not text:
            return ids
        # Split on whitespace while keeping predictable token boundaries
        words = text.split(" ")
        for i, w in enumerate(words):
            piece = w if i == 0 else " " + w
            if not piece:
                continue
            h = int(hashlib.blake2b(piece.encode("utf-8"), digest_size=4).hexdigest(), 16)
            tid = 2 + (h % (self._info.n_vocab - 2))
            self._vocab[tid] = piece
            ids.append(tid)
        return ids

    def detokenize(self, token_ids: Sequence[int]) -> str:
        return "".join(self.token_pieces(token_ids))

    def token_pieces(self, token_ids: Sequence[int]) -> list[str]:
        n = self._info.n_vocab
        out: list[str] = []
        for t in token_ids:
            ti = int(t)
            if ti == 0:
                out.append("")
            elif 0 <= ti < n:
                out.append(self._vocab[ti])
            else:
                out.append(f"<{ti}>")
        return out

    def _run_sequence(
        self, tokens: Sequence[int], *, pos0: int = 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute (embed, resid, resid_final, k, v, logits) for all tokens."""
        toks = [int(t) % self._info.n_vocab for t in tokens]
        T = len(toks)
        L = self._info.n_layer
        D = self._info.n_embd
        Hkv = self._info.n_head_kv
        hd = self._info.head_dim_k

        if T == 0:
            raise ValueError("tokens must be non-empty")

        embed = self._E[toks].astype(np.float32)  # (T, D)
        resid = np.empty((T, L, D), dtype=np.float32)
        K = np.empty((T, L, Hkv, hd), dtype=np.float32)
        V = np.empty((T, L, Hkv, hd), dtype=np.float32)

        h = embed.copy()
        for l in range(L):
            # Layer l K/V from current h: for l==0, h == embed so K/V depend ONLY on token & pos!
            k_flat = h @ self._W_k[l]
            v_flat = h @ self._W_v[l]
            k_l = k_flat.reshape(T, Hkv, hd)
            for t in range(T):
                k_l[t] = _rope(k_l[t], pos0 + t)
            K[:, l] = k_l
            V[:, l] = v_flat.reshape(T, Hkv, hd)

            # Causal prefix mean mixes prior context into h for l >= 0 -> resid[:, l] is context-dependent
            csum = np.cumsum(h.astype(np.float64), axis=0)
            ctx_mean = (csum / np.arange(1, T + 1, dtype=np.float64)[:, None]).astype(np.float32)
            h = h + np.tanh(h @ self._W_res[l] + ctx_mean @ self._W_ctx[l]).astype(np.float32)
            if l in self._cvec:
                h = h + self._cvec[l][None, :]
            if l in self._clamp:
                u, thr, target, side = self._clamp[l]
                p = float(h[-1] @ u)
                self._clamp_rows += 1
                if (side > 0 and p < thr) or (side < 0 and p > thr):
                    h = h.copy()
                    h[-1] = h[-1] + np.float32(target - p) * u
                    self._clamp_hits += 1
            resid[:, l] = h

        resid_final = _rms_norm(resid[:, -1, :], self._out_norm, eps=self._info.rms_eps)
        logits = (resid_final[-1] @ self._W_out.T).astype(np.float32)
        return embed, resid, resid_final, K, V, logits

    def _slice_result(
        self,
        tokens: list[int],
        embed: np.ndarray,
        resid: np.ndarray,
        resid_final: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        logits: np.ndarray,
        *,
        points: Sequence[str],
        at: str,
        capture_method: str,
        return_logits: bool,
        slice_start: int = 0,
    ) -> ForwardResult:
        if at not in ("last", "mean", "all"):
            raise ValueError(f"at must be 'last', 'mean', or 'all' (got {at!r})")
        if capture_method not in ("cb_eval", "layer_inp", "none"):
            raise ValueError(
                f"capture_method must be 'cb_eval', 'layer_inp', or 'none' (got {capture_method!r})"
            )
        pts = set(points)
        want_resid = (capture_method != "none") and any(
            p == "resid" or p.startswith("resid.") for p in pts
        )
        want_final = (capture_method == "cb_eval") and ("resid.final" in pts or want_resid)
        want_embed = (capture_method != "none") and ("embed" in pts)
        want_k = any(p == "k" or p.startswith("k.") for p in pts)
        want_v = any(p == "v" or p.startswith("v.") for p in pts)
        want_logits = return_logits or ("logits" in pts)

        e_sl = embed[slice_start:]
        if capture_method == "layer_inp" and self._info.n_layer >= 2:
            r_sl = resid[slice_start:, : self._info.n_layer - 1, :]
        else:
            r_sl = resid[slice_start:]
        rf_sl = resid_final[slice_start:]
        k_sl = K[slice_start:]
        v_sl = V[slice_start:]
        t_sl = tokens[slice_start:]

        def _pool(arr: np.ndarray) -> np.ndarray:
            if at == "last":
                return arr[-1].copy()
            if at == "mean":
                return arr.mean(axis=0).astype(np.float32)
            return arr.copy()

        return ForwardResult(
            token_ids=list(t_sl),
            token_texts=self.token_pieces(t_sl),
            logits=logits.copy() if want_logits else None,
            resid=_pool(r_sl) if want_resid else None,
            resid_final=_pool(rf_sl) if want_final else None,
            embed=_pool(e_sl) if want_embed else None,
            k=_pool(k_sl) if want_k else None,
            v=_pool(v_sl) if want_v else None,
        )

    def forward(
        self,
        tokens: Sequence[int],
        *,
        points: Sequence[str] = ("resid",),
        at: str = "last",
        capture_method: str = "cb_eval",
        return_logits: bool = True,
    ) -> ForwardResult:
        toks = [int(t) for t in tokens]
        embed, resid, resid_final, K, V, logits = self._run_sequence(toks)
        return self._slice_result(
            toks,
            embed,
            resid,
            resid_final,
            K,
            V,
            logits,
            points=points,
            at=at,
            capture_method=capture_method,
            return_logits=return_logits,
            slice_start=0,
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
        non_empty = [[int(t) for t in ch] for ch in chunks if len(ch) > 0]
        if not non_empty:
            raise ValueError("chunks must contain at least one token")
        flat = [t for ch in non_empty for t in ch]
        last_len = len(non_empty[-1])
        embed, resid, resid_final, K, V, logits = self._run_sequence(flat)
        return self._slice_result(
            flat,
            embed,
            resid,
            resid_final,
            K,
            V,
            logits,
            points=points,
            at=at,
            capture_method=capture_method,
            return_logits=return_logits,
            slice_start=len(flat) - last_len,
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
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        seq = [int(t) for t in tokens]
        gen_ids: list[int] = []
        gen_pieces: list[str] = []
        resid_steps: list[np.ndarray] = []
        logits_last: np.ndarray | None = None

        for _ in range(max_tokens):
            _, resid, _, _, _, logits = self._run_sequence(seq)
            logits_last = logits
            if capture_resid:
                resid_steps.append(resid[-1].copy())
            if temperature <= 0.0:
                nxt = int(np.argmax(logits))
            else:
                z = logits.astype(np.float64) / max(temperature, 1e-5)
                k = min(max(1, top_k), z.size)
                top_idx = np.argpartition(-z, k - 1)[:k]
                top_idx = top_idx[np.argsort(-z[top_idx])]
                v = z[top_idx]
                p = np.exp(v - v.max())
                p /= p.sum()
                keep = (np.cumsum(p) - p) < top_p
                keep[0] = True
                cand = top_idx[keep]
                pc = p[keep]
                pc /= pc.sum()
                nxt = int(rng.choice(cand, p=pc))
            if nxt == 1:  # <eos>
                break
            gen_ids.append(nxt)
            piece = self.token_pieces([nxt])[0]
            gen_pieces.append(piece)
            if on_token is not None:
                on_token(nxt, piece)
            seq.append(nxt)

        return GenerationResult(
            prompt_ids=[int(t) for t in tokens],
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
        if vectors is None or strength == 0.0:
            self._cvec = {}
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
        # llama.cpp adds buf[il - 1] to the output of 0-based block il (graph node l_out-il),
        # for il in [il_start, il_end] within 1..n_layer-1; block 0's output is never steered.
        # self._cvec is keyed by that block index, and _forward adds it after block l.
        self._cvec = {
            il: buf[il - 1].copy()
            for il in range(il_start, il_end + 1)
            if np.any(buf[il - 1] != 0.0)
        }

    def set_clamp(self, spec: Mapping[int, tuple[np.ndarray, float, float, int]] | None) -> None:
        """As ``LlamaPyBackend.set_clamp``: the last position's state after block ``l``."""
        self._clamp = {}
        self._clamp_rows = self._clamp_hits = 0
        for l, (u, thr, target, side) in (spec or {}).items():
            v = np.asarray(u, dtype=np.float32).reshape(-1)
            self._clamp[int(l)] = (v / float(np.linalg.norm(v)), float(thr), float(target), 1 if side > 0 else -1)

    def clamp_stats(self) -> tuple[int, int]:
        out = (self._clamp_rows, self._clamp_hits)
        self._clamp_rows = self._clamp_hits = 0
        return out

    def get_output_norm(self) -> np.ndarray | None:
        return self._out_norm.copy()

    def get_unembed_matrix(self, *, cache_dir: str | Path | None = None) -> np.ndarray:
        return self._W_out.astype(np.float16)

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
        if mode not in ("transplant", "clean", "noise", "zero"):
            raise ValueError(f"unsupported kv_transplant mode: {mode!r}")
        p_src = [int(t) for t in prefix_src]
        span = [int(t) for t in span_tokens]
        p_dst = [int(t) for t in prefix_dst]
        suf = [int(t) for t in suffix_tokens]

        _, _, _, k_src, v_src, _ = self._run_sequence(p_src + span)
        _, _, _, _, v_dst, logits_clean = self._run_sequence(p_dst + span + suf)

        span_k_src = k_src[len(p_src) :]
        span_v_src = v_src[len(p_src) :]
        span_v_dst = v_dst[len(p_dst) : len(p_dst) + len(span)]

        if mode == "clean":
            logits = logits_clean
        elif mode == "transplant":
            # Perturb clean logits proportionally to the actual source vs destination span V delta
            delta = (span_v_src - span_v_dst).mean(axis=(0, 1)).ravel()
            proj = np.zeros(self._info.n_embd, dtype=np.float32)
            proj[: min(proj.size, delta.size)] = delta[: min(proj.size, delta.size)]
            logits = logits_clean + (proj @ self._W_out.T).astype(np.float32)
        elif mode == "noise":
            rng = np.random.default_rng(seed)
            nrm = float(np.linalg.norm(span_v_src.mean(axis=(0, 1))))
            noise = rng.standard_normal(self._info.n_embd).astype(np.float32)
            noise *= nrm / (float(np.linalg.norm(noise)) + 1e-12)
            logits = logits_clean + (noise @ self._W_out.T).astype(np.float32)
        else:  # zero
            proj = np.zeros(self._info.n_embd, dtype=np.float32)
            dv = (-span_v_dst).mean(axis=(0, 1)).ravel()
            proj[: min(proj.size, dv.size)] = dv[: min(proj.size, dv.size)]
            logits = logits_clean + (proj @ self._W_out.T).astype(np.float32)

        return {
            "mode": mode,
            "logits": logits.astype(np.float32),
            "top1": int(np.argmax(logits)),
            "span_k": span_k_src.astype(np.float32),
            "span_v": span_v_src.astype(np.float32),
        }

    def kv_roundtrip_check(self, tokens: Sequence[int]) -> dict[str, Any]:
        toks = [int(t) for t in tokens]
        if len(toks) < 2:
            raise ValueError("kv_roundtrip_check requires at least 2 tokens")

        prefix = toks[:-1]
        _, _, _, K_pre, V_pre, _ = self._run_sequence(prefix)
        _, _, _, _, _, logits_ref = self._run_sequence(toks)

        n_layer = self._info.n_layer
        n_cells = len(prefix)
        k_lnd = np.transpose(K_pre, (1, 0, 2, 3)).reshape(n_layer, n_cells, -1)
        v_lnd = np.transpose(V_pre, (1, 0, 2, 3)).reshape(n_layer, n_cells, -1)
        d_k = k_lnd.shape[2]
        d_v = v_lnd.shape[2]

        # Serialize into an f16 0.3.37 KV state blob, parse it, repack via kvcells, and re-parse.
        parts: list[bytes] = [
            struct.pack("<2I", kvcells.STATE_MAGIC_0337, 0),
            struct.pack("<I", 1),
            struct.pack("<I", n_cells),
        ]
        for p in range(n_cells):
            parts.append(struct.pack("<iIi", p, 1, 0))
        parts.append(struct.pack("<2I", 0, n_layer))
        parts.append(struct.pack("<2I", 0, 0))
        for l in range(n_layer):
            parts.append(struct.pack("<iQ", 1, d_k * 2))
            parts.append(np.ascontiguousarray(k_lnd[l], dtype=np.float16).tobytes())
        for l in range(n_layer):
            parts.append(struct.pack("<iQ", 1, d_v * 2))
            parts.append(np.ascontiguousarray(v_lnd[l], dtype=np.float16).tobytes())
        blob0 = b"".join(parts)

        p0 = kvcells.parse_state(blob0)
        blob1 = kvcells.pack_state_with_kv(blob0, k_new=p0["k"], v_new=p0["v"])
        p1 = kvcells.parse_state(blob1)

        k_max_abs = float(np.max(np.abs(p0["k"] - p1["k"])))
        v_max_abs = float(np.max(np.abs(p0["v"] - p1["v"])))

        # Propagate the f16 roundtrip KV delta into the tail token's logit readout.
        dv = (p1["v"] - v_lnd).mean(axis=(0, 1)).ravel()
        proj = np.zeros(self._info.n_embd, dtype=np.float32)
        proj[: min(proj.size, dv.size)] = dv[: min(proj.size, dv.size)]
        logits_restored = logits_ref + (proj @ self._W_out.T).astype(np.float32)

        logits_rel = float(
            np.linalg.norm(logits_ref.astype(np.float64) - logits_restored.astype(np.float64))
            / (np.linalg.norm(logits_ref.astype(np.float64)) + 1e-12)
        )
        argmax_eq = bool(int(np.argmax(logits_ref)) == int(np.argmax(logits_restored)))
        ok = bool(k_max_abs == 0.0 and v_max_abs == 0.0 and argmax_eq and logits_rel < 1e-2)

        return {
            "ok": ok,
            "blob_format": f"mock-{p0.get('format', '0.3.37')}",
            "n_cells": int(len(p0["pos"])),
            "k_max_abs": k_max_abs,
            "v_max_abs": v_max_abs,
            "logits_rel": logits_rel,
            "argmax_eq": argmax_eq,
        }

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "MockBackend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
