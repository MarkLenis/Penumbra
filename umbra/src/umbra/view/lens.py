"""Lazy logit lens with norm-matched random noise controls.

Projects each layer's residual stream for a single token through the model's
output norm and unembedding matrix using chunked float32 matmul + streaming
log-sum-exp so large float16 memmapped unembedding tables stay low-memory.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..runtime.backend import Backend

__all__ = ["lens", "logit_lens", "rms_norm"]


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Apply RMSNorm ``(x / sqrt(mean(x^2) + eps)) * w`` in float64, returning float32."""
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(w, dtype=np.float64)
    rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    return ((x64 / rms) * w64).astype(np.float32)


def _format_token_ids(
    token_ids: Sequence[int],
    *,
    detokenize_fn: Callable[[Sequence[int]], str] | None,
    token_pieces_fn: Callable[[Sequence[int]], list[str]] | None,
) -> list[str]:
    ids = [int(t) for t in token_ids]
    if token_pieces_fn is not None:
        return [str(p) for p in token_pieces_fn(ids)]
    if detokenize_fn is not None:
        return [str(detokenize_fn([tid])) for tid in ids]
    return [str(tid) for tid in ids]


def logit_lens(
    resid_layers: np.ndarray,
    W_out: np.ndarray,
    *,
    output_norm: np.ndarray | None = None,
    rms_eps: float = 1e-6,
    detokenize_fn: Callable[[Sequence[int]], str] | None = None,
    token_pieces_fn: Callable[[Sequence[int]], list[str]] | None = None,
    top_k: int = 5,
    seed: int = 0,
    vocab_chunk: int = 16384,
    track_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute lazy logit lens across all ``L`` layers for one token plus norm-matched noise.

    Parameters
    ----------
    resid_layers:
        Array of shape ``(L, D)`` containing the residual vector at every layer for one token.
    W_out:
        Unembedding matrix of shape ``(V, D)`` (may be a float16 memmap).
    output_norm:
        Optional RMSNorm weight vector of shape ``(D,)`` applied before unembedding.
    track_ids:
        Optional token ids whose probability is reported at every layer (``track`` in the result), whether or not
        they are in the top-k: the lens of one position, followed for chosen candidates such as the true answer
        and the one the model said.
    """
    raw = np.asarray(resid_layers, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"resid_layers must have shape (L, D) with L, D >= 1, got {raw.shape}")
    if W_out.ndim != 2 or W_out.shape[0] == 0 or W_out.shape[1] != raw.shape[1]:
        raise ValueError(
            f"W_out must have shape (V, {raw.shape[1]}) with V >= 1, got {W_out.shape}"
        )
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if vocab_chunk < 1:
        raise ValueError(f"vocab_chunk must be >= 1, got {vocab_chunk}")

    n_layer, n_embd = int(raw.shape[0]), int(raw.shape[1])
    n_vocab = int(W_out.shape[0])
    k = min(int(top_k), n_vocab)

    # Generate one norm-matched random noise vector per layer
    rng = np.random.default_rng(seed)
    raw_norms = np.linalg.norm(raw.astype(np.float64), axis=-1, keepdims=True)
    noise_u = rng.standard_normal((n_layer, n_embd)).astype(np.float64)
    noise_norms = np.linalg.norm(noise_u, axis=-1, keepdims=True)
    safe_noise_norms = np.where(noise_norms > 0.0, noise_norms, 1.0)
    noise_raw = np.where(
        noise_norms > 0.0,
        noise_u * (raw_norms / safe_noise_norms),
        0.0,
    ).astype(np.float32)

    if output_norm is not None:
        w_norm = np.asarray(output_norm, dtype=np.float32)
        if w_norm.shape != (n_embd,):
            raise ValueError(f"output_norm must have shape ({n_embd},), got {w_norm.shape}")
        h_real = rms_norm(raw, w_norm, eps=rms_eps)
        h_noise = rms_norm(noise_raw, w_norm, eps=rms_eps)
    else:
        h_real = raw
        h_noise = noise_raw

    H = np.ascontiguousarray(np.concatenate([h_real, h_noise], axis=0), dtype=np.float32)

    # Streaming exact log-sum-exp, Shannon entropy, and top-k across vocab chunks
    m: np.ndarray | None = None
    Z: np.ndarray | None = None
    D_acc: np.ndarray | None = None
    top_vals: np.ndarray | None = None
    top_ids: np.ndarray | None = None

    for start in range(0, n_vocab, vocab_chunk):
        end = min(start + vocab_chunk, n_vocab)
        chunk_len = end - start
        w_chunk = np.asarray(W_out[start:end], dtype=np.float32)
        z = (H @ w_chunk.T).astype(np.float64)  # (2 * L, chunk_len)

        m_c = np.max(z, axis=1)
        diff_c = z - m_c[:, None]
        exp_c = np.exp(diff_c)
        Z_c = np.sum(exp_c, axis=1)
        D_c = np.sum(diff_c * exp_c, axis=1)

        if m is None:
            m = m_c
            Z = Z_c
            D_acc = D_c
        else:
            assert Z is not None and D_acc is not None
            m_new = np.maximum(m, m_c)
            alpha = np.exp(m - m_new)
            beta = np.exp(m_c - m_new)
            Z_new = Z * alpha + Z_c * beta
            D_new = alpha * (D_acc + (m - m_new) * Z) + beta * (D_c + (m_c - m_new) * Z_c)
            m, Z, D_acc = m_new, Z_new, D_new

        z_real = z[:n_layer]
        kc = min(k, chunk_len)
        if chunk_len > kc:
            local_idx = np.argpartition(-z_real, kc - 1, axis=1)[:, :kc]
            local_vals = np.take_along_axis(z_real, local_idx, axis=1)
        else:
            local_idx = np.broadcast_to(
                np.arange(chunk_len, dtype=np.int64)[None, :], (n_layer, chunk_len)
            )
            local_vals = z_real
        global_idx = local_idx + start

        if top_vals is None:
            top_vals = local_vals.copy()
            top_ids = global_idx.copy()
        else:
            assert top_ids is not None
            cand_vals = np.concatenate([top_vals, local_vals], axis=1)
            cand_ids = np.concatenate([top_ids, global_idx], axis=1)
            new_vals = np.empty((n_layer, k), dtype=np.float64)
            new_ids = np.empty((n_layer, k), dtype=np.int64)
            for l_idx in range(n_layer):
                order = np.lexsort((cand_ids[l_idx], -cand_vals[l_idx]))[:k]
                new_vals[l_idx] = cand_vals[l_idx, order]
                new_ids[l_idx] = cand_ids[l_idx, order]
            top_vals = new_vals
            top_ids = new_ids

    assert m is not None and Z is not None and D_acc is not None
    assert top_vals is not None and top_ids is not None

    log_Z = np.log(Z)
    lse = m + log_Z
    entropies = np.maximum(0.0, log_Z - D_acc / Z)

    layers_out: list[dict[str, Any]] = []
    for l_idx in range(n_layer):
        order = np.lexsort((top_ids[l_idx], -top_vals[l_idx]))[:k]
        sorted_ids = [int(x) for x in top_ids[l_idx, order]]
        sorted_logits = [float(x) for x in top_vals[l_idx, order]]
        sorted_probs = [float(np.exp(val - lse[l_idx])) for val in sorted_logits]
        pieces = _format_token_ids(
            sorted_ids,
            detokenize_fn=detokenize_fn,
            token_pieces_fn=token_pieces_fn,
        )

        top_entries = [
            {
                "token_id": tid,
                "token": piece,
                "logit": logit_val,
                "prob": prob_val,
            }
            for tid, piece, logit_val, prob_val in zip(
                sorted_ids, pieces, sorted_logits, sorted_probs
            )
        ]

        top1_logit = top_entries[0]["logit"]
        top1_prob = top_entries[0]["prob"]
        noise_top1_logit = float(m[n_layer + l_idx])
        noise_top1_prob = float(1.0 / Z[n_layer + l_idx])
        above_noise = bool((top1_logit > noise_top1_logit) and (top1_prob > noise_top1_prob))

        layers_out.append(
            {
                "layer": int(l_idx),
                "top": top_entries,
                "top1_prob": top1_prob,
                "top1_logit": top1_logit,
                "entropy": float(entropies[l_idx]),
                "noise_top1_prob": noise_top1_prob,
                "noise_top1_logit": noise_top1_logit,
                "above_noise": above_noise,
            }
        )

    out: dict[str, Any] = {
        "n_layer": n_layer,
        "n_vocab": n_vocab,
        "top_k": k,
        "seed": int(seed),
        "layers": layers_out,
    }
    if track_ids:
        ids = [int(t) for t in track_ids]
        bad = [t for t in ids if t < 0 or t >= n_vocab]
        if bad:
            raise ValueError(f"track_ids out of range for a vocabulary of {n_vocab}: {bad}")
        w_t = np.asarray(W_out[ids], dtype=np.float32)
        z_t = (np.ascontiguousarray(h_real, dtype=np.float32) @ w_t.T).astype(np.float64)  # (L, n_track)
        pieces = _format_token_ids(ids, detokenize_fn=detokenize_fn, token_pieces_fn=token_pieces_fn)
        out["track"] = [
            {
                "token_id": tid,
                "token": piece,
                "logits": [float(x) for x in z_t[:, j]],
                "probs": [float(np.exp(z_t[l_idx, j] - lse[l_idx])) for l_idx in range(n_layer)],
                "ranks_top_k": [
                    next((r + 1 for r, e in enumerate(layers_out[l_idx]["top"]) if e["token_id"] == tid), None)
                    for l_idx in range(n_layer)
                ],
            }
            for j, (tid, piece) in enumerate(zip(ids, pieces))
        ]
    return out


def lens(
    backend: Backend,
    prompt: str,
    *,
    token_index: int = -1,
    top_k: int = 5,
    seed: int = 0,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run lazy logit lens on one token of ``prompt`` through ``backend``."""
    toks = backend.tokenize(prompt)
    n_tokens = len(toks)
    if n_tokens == 0:
        raise ValueError("prompt tokenized to 0 tokens")

    resolved_idx = int(token_index) if token_index >= 0 else n_tokens + int(token_index)
    if resolved_idx < 0 or resolved_idx >= n_tokens:
        raise IndexError(f"token_index {token_index} out of range for sequence of length {n_tokens}")

    res = backend.forward(toks, points=("resid",), at="all", return_logits=True)
    if res.resid is None:
        raise RuntimeError("backend.forward did not return residual activations")

    resid_layers = np.asarray(res.resid[resolved_idx], dtype=np.float32)
    W_out = backend.get_unembed_matrix(cache_dir=cache_dir)
    output_norm = backend.get_output_norm()

    ll = logit_lens(
        resid_layers,
        W_out,
        output_norm=output_norm,
        rms_eps=backend.info.rms_eps,
        detokenize_fn=backend.detokenize,
        token_pieces_fn=backend.token_pieces,
        top_k=top_k,
        seed=seed,
    )

    final_top1_matches_logits: bool | None = None
    if resolved_idx == n_tokens - 1 and res.logits is not None:
        logits_top1 = int(np.argmax(res.logits))
        lens_top1 = int(ll["layers"][-1]["top"][0]["token_id"])
        final_top1_matches_logits = bool(lens_top1 == logits_top1)

    return {
        "kind": "lens",
        "prompt": prompt,
        "token_index": resolved_idx,
        "token_id": int(res.token_ids[resolved_idx]),
        "token_text": str(res.token_texts[resolved_idx]),
        "n_tokens": int(n_tokens),
        "model": backend.info.to_dict(),
        "layers": ll["layers"],
        "final_top1_matches_logits": final_top1_matches_logits,
    }
