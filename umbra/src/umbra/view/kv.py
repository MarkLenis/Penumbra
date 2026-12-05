"""KV-cache inspection summary: per-layer/head/token norms, the first token's norm ratio, and memory footprint.

The "first token norm ratio" (position 0 against the mean of positions 1..T-1) is often where an
attention sink shows, but it is a ratio of K/V norms, not of attention weights: it does not show that
later tokens attend to position 0. It is reported under ``first_token_norm_ratio`` and, for older
clients, under the old key ``attention_sinks``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..runtime.backend import Backend

__all__ = ["kv_summary"]

_KV_TYPE_BYTES: dict[str, float] = {
    "f32": 4.0,
    "float32": 4.0,
    "f16": 2.0,
    "float16": 2.0,
    "bf16": 2.0,
    "bfloat16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "q4_1": 20.0 / 32.0,
}


def _reshape_kv(arr: np.ndarray, n_head_kv: int, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 4:
        return a
    if a.ndim == 3 and n_head_kv > 0 and a.shape[2] % n_head_kv == 0:
        return a.reshape(a.shape[0], a.shape[1], n_head_kv, a.shape[2] // n_head_kv)
    raise ValueError(f"unexpected {name} tensor shape {a.shape} for n_head_kv={n_head_kv}")


def _safe_ratio(num: float, denom: float) -> float | None:
    if denom <= 1e-12:
        return None
    return float(num / denom)


def kv_summary(backend: Backend, prompt: str) -> dict[str, Any]:
    """Run a forward pass capturing ``K`` and ``V`` across all tokens and summarize KV geometry."""
    toks = backend.tokenize(prompt)
    if not toks:
        raise ValueError("prompt tokenized to 0 tokens")

    res = backend.forward(toks, points=("k", "v"), at="all", return_logits=False)
    if res.k is None or res.v is None:
        raise RuntimeError("backend.forward did not return K and V tensors")

    info = backend.info
    K = _reshape_kv(res.k, info.n_head_kv, "K")  # (T, L, Hkv, hd_k)
    V = _reshape_kv(res.v, info.n_head_kv, "V")  # (T, L, Hkv, hd_v)

    if K.shape[:3] != V.shape[:3]:
        raise ValueError(f"K shape {K.shape} incompatible with V shape {V.shape}")

    n_tokens, n_layer, n_head_kv, head_dim_k = (int(d) for d in K.shape)
    head_dim_v = int(V.shape[3])

    k_norms = np.linalg.norm(K.astype(np.float64), axis=-1)  # (T, L, Hkv)
    v_norms = np.linalg.norm(V.astype(np.float64), axis=-1)  # (T, L, Hkv)

    # Mean L2 norm across tokens per (layer, head) and per layer
    k_layer_head = k_norms.mean(axis=0)  # (L, Hkv)
    v_layer_head = v_norms.mean(axis=0)  # (L, Hkv)
    k_layer_mean = k_layer_head.mean(axis=1)  # (L,)
    v_layer_mean = v_layer_head.mean(axis=1)  # (L,)

    # Mean L2 norm across layers and heads per token
    k_tok_mean = k_norms.mean(axis=(1, 2))  # (T,)
    v_tok_mean = v_norms.mean(axis=(1, 2))  # (T,)

    # First-token norm ratios: pos 0 norm / mean norm of positions 1..T-1 (not attention weights)
    sinks_defined = n_tokens > 1
    k_pos0_overall = float(k_norms[0].mean())
    v_pos0_overall = float(v_norms[0].mean())
    if sinks_defined:
        k_rest_overall: float | None = float(k_norms[1:].mean())
        v_rest_overall: float | None = float(v_norms[1:].mean())
        k_ratio_overall = _safe_ratio(k_pos0_overall, k_rest_overall)
        v_ratio_overall = _safe_ratio(v_pos0_overall, v_rest_overall)
        k_sink_by_layer: list[float | None] = [
            _safe_ratio(float(k_norms[0, l].mean()), float(k_norms[1:, l].mean()))
            for l in range(n_layer)
        ]
        v_sink_by_layer: list[float | None] = [
            _safe_ratio(float(v_norms[0, l].mean()), float(v_norms[1:, l].mean()))
            for l in range(n_layer)
        ]
    else:
        k_rest_overall = None
        v_rest_overall = None
        k_ratio_overall = None
        v_ratio_overall = None
        k_sink_by_layer = [None] * n_layer
        v_sink_by_layer = [None] * n_layer

    elem_bytes = _KV_TYPE_BYTES.get(info.kv_type.lower(), 2.0)
    bytes_per_token = int(round(n_layer * n_head_kv * (head_dim_k + head_dim_v) * elem_bytes))
    cache_bytes = int(bytes_per_token * n_tokens)

    tokens_out = [
        {
            "index": int(t),
            "token_id": int(res.token_ids[t]),
            "token": str(res.token_texts[t]),
        }
        for t in range(n_tokens)
    ]

    by_layer = [
        {
            "layer": int(l),
            "k_norm_mean": float(k_layer_mean[l]),
            "v_norm_mean": float(v_layer_mean[l]),
            "k_head_norms": [float(x) for x in k_layer_head[l]],
            "v_head_norms": [float(x) for x in v_layer_head[l]],
            "k_sink_ratio": k_sink_by_layer[l],
            "v_sink_ratio": v_sink_by_layer[l],
        }
        for l in range(n_layer)
    ]

    by_token = [
        {
            "index": int(t),
            "token_id": int(res.token_ids[t]),
            "token": str(res.token_texts[t]),
            "k_norm_mean": float(k_tok_mean[t]),
            "v_norm_mean": float(v_tok_mean[t]),
        }
        for t in range(n_tokens)
    ]

    first_token = {
        "measure": "norm of position 0 over the mean norm of positions 1..T-1; not attention weights",
        "defined": sinks_defined,
        "k_ratio": k_ratio_overall,
        "v_ratio": v_ratio_overall,
        "k_pos0_norm": k_pos0_overall,
        "v_pos0_norm": v_pos0_overall,
        "k_rest_norm": k_rest_overall,
        "v_rest_norm": v_rest_overall,
        "by_layer": [
            {
                "layer": int(l),
                "k_ratio": k_sink_by_layer[l],
                "v_ratio": v_sink_by_layer[l],
            }
            for l in range(n_layer)
        ],
    }

    return {
        "kind": "kv",
        "prompt": prompt,
        "n_tokens": n_tokens,
        "tokens": tokens_out,
        "model": info.to_dict(),
        "cache_bytes": cache_bytes,
        "total_bytes": cache_bytes,
        "bytes_per_token": bytes_per_token,
        "by_layer": by_layer,
        "by_token": by_token,
        "attention_sinks": first_token,
        "first_token_norm_ratio": first_token,
    }