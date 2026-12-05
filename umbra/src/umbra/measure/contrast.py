"""Controlled context-contrast and KV-transplant measurement on identical tokens.

Enforces two strict methodological invariants on every contrast measurement:

1. **Identical tokenization**: the shared ``text`` span is tokenized once without BOS and
   passed as the final chunk to ``backend.forward_chunks([tok_context, tok_text], ...)`` in
   both contexts, verifying identical token IDs on the captured span.
2. **Batch-shape invariance**: ``text`` is evaluated as its own chunk of identical length
   in both forward passes, eliminating batch-shape numerical drift across contexts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..runtime.backend import Backend
from ..store.run import Run
from ..store.schema import Record, RunManifest
from . import probe as probe_mod

READS = "reads"
NOT_READ_BY_THIS_READER = "not_read_by_this_reader"
NOT_CHECKED = "not_checked"

DEFAULT_NOISE_FLOOR = 0.1
_EPS = 1e-12


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.max(x64, axis=-1, keepdims=True)
        shifted = x64 - m
        return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _kl_logits(logits_p: np.ndarray, logits_q: np.ndarray) -> float:
    """Compute ``KL(softmax(logits_p) || softmax(logits_q))`` safely with ``-inf`` entries."""
    lp = _log_softmax(logits_p)
    lq = _log_softmax(logits_q)
    p = np.exp(lp)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = lp - lq
        terms = np.where(p > 0.0, p * diff, 0.0)
    val = float(np.sum(terms))
    if np.isnan(val):
        return float("nan")
    return float(max(val, 0.0))


def _logit_comparison(
    logits_ref: np.ndarray,
    logits_alt: np.ndarray,
    backend: Backend,
) -> dict[str, Any]:
    """Compare two 1D logit vectors with ``-inf``-safe KL and relative max shift."""
    a = np.asarray(logits_ref, dtype=np.float64).ravel()
    b = np.asarray(logits_alt, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"logit vectors must be non-empty and share shape ({a.shape} vs {b.shape})")

    top1_a = int(np.argmax(a))
    top1_b = int(np.argmax(b))
    pieces = backend.token_pieces([top1_a, top1_b])

    both_neginf = np.isneginf(a) & np.isneginf(b)
    with np.errstate(invalid="ignore"):
        raw_diff = np.where(both_neginf, 0.0, np.abs(a - b))
    max_abs_diff = float(np.max(raw_diff))

    fin_a = a[np.isfinite(a)]
    std_a = float(np.std(fin_a)) if fin_a.size > 0 else 0.0
    rel_diff = float(max_abs_diff / (std_a + _EPS)) if np.isfinite(max_abs_diff) else max_abs_diff

    return {
        "top1_a": top1_a,
        "top1_b": top1_b,
        "top1_token_a": pieces[0] if len(pieces) > 0 else "",
        "top1_token_b": pieces[1] if len(pieces) > 1 else "",
        "top1_agree": bool(top1_a == top1_b),
        "top1_changed": bool(top1_a != top1_b),
        "kl_ab": _kl_logits(a, b),
        "kl_ba": _kl_logits(b, a),
        "max_abs_diff": max_abs_diff,
        "rel_diff": rel_diff,
    }


def _vector_cosine_and_drift(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row cosine similarity and relative L2 drift ``||a - b|| / (||a|| + 1e-12)``."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a64, axis=-1)
    nb = np.linalg.norm(b64, axis=-1)
    dot = np.sum(a64 * b64, axis=-1)
    both_zero = (na < _EPS) & (nb < _EPS)
    denom = np.maximum(na * nb, _EPS)
    cos = np.where(both_zero, 1.0, np.clip(dot / denom, -1.0, 1.0))
    rel = np.linalg.norm(a64 - b64, axis=-1) / (na + _EPS)
    return cos, rel


def _resid_metrics(resid_a: np.ndarray, resid_b: np.ndarray) -> dict[str, Any]:
    """Per-layer residual cosine similarity, relative L2 drift, and per-token max drift."""
    a = np.asarray(resid_a, dtype=np.float64)
    b = np.asarray(resid_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"expected matching 3D (T, L, D) resid tensors, got {a.shape} and {b.shape}")
    _, n_layers, _ = a.shape
    by_layer: list[dict[str, Any]] = []
    for l in range(n_layers):
        cos_tok, rel_tok = _vector_cosine_and_drift(a[:, l, :], b[:, l, :])
        by_layer.append(
            {
                "layer": int(l),
                "cosine": float(np.mean(cos_tok)),
                "cosine_min": float(np.min(cos_tok)),
                "rel_drift": float(np.mean(rel_tok)),
                "max_token_drift": float(np.max(rel_tok)),
                "per_token_drift": [float(v) for v in rel_tok],
            }
        )
    peak = max(by_layer, key=lambda r: r["rel_drift"])
    return {
        "n_layers": int(n_layers),
        "mean_cosine": float(np.mean([r["cosine"] for r in by_layer])),
        "mean_rel_drift": float(np.mean([r["rel_drift"] for r in by_layer])),
        "max_rel_drift": float(peak["rel_drift"]),
        "max_token_drift": float(max(r["max_token_drift"] for r in by_layer)),
        "peak_layer": int(peak["layer"]),
        "by_layer": by_layer,
    }


def _reshape_kv(arr: np.ndarray, n_head_kv: int) -> np.ndarray:
    """Normalize KV tensor to 4D ``(T, L, H_kv, head_dim)``."""
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 4:
        return x
    if x.ndim == 3:
        t, l, d = x.shape
        if n_head_kv > 0 and d % n_head_kv == 0:
            return x.reshape(t, l, n_head_kv, d // n_head_kv)
        return x.reshape(t, l, 1, d)
    raise ValueError(f"expected 3D or 4D KV tensor, got shape {x.shape}")


def _kv_metrics(arr_a: np.ndarray, arr_b: np.ndarray, n_head_kv: int) -> dict[str, Any]:
    """Per-layer and per-head cosine similarity and relative L2 drift for K or V tensors."""
    a = _reshape_kv(arr_a, n_head_kv)
    b = _reshape_kv(arr_b, n_head_kv)
    if a.shape != b.shape:
        raise ValueError(f"expected matching KV tensor shapes, got {a.shape} and {b.shape}")
    _, n_layers, n_heads, _ = a.shape
    by_layer: list[dict[str, Any]] = []
    for l in range(n_layers):
        by_head: list[dict[str, Any]] = []
        for h in range(n_heads):
            cos_tok, rel_tok = _vector_cosine_and_drift(a[:, l, h, :], b[:, l, h, :])
            by_head.append(
                {
                    "head": int(h),
                    "cosine": float(np.mean(cos_tok)),
                    "rel_drift": float(np.mean(rel_tok)),
                    "max_token_drift": float(np.max(rel_tok)),
                }
            )
        by_layer.append(
            {
                "layer": int(l),
                "cosine": float(np.mean([hd["cosine"] for hd in by_head])),
                "rel_drift": float(np.mean([hd["rel_drift"] for hd in by_head])),
                "max_head_drift": float(max(hd["rel_drift"] for hd in by_head)),
                "max_token_drift": float(max(hd["max_token_drift"] for hd in by_head)),
                "by_head": by_head,
            }
        )
    peak = max(by_layer, key=lambda r: r["rel_drift"])
    layer0_rel = float(by_layer[0]["rel_drift"]) if by_layer else 0.0
    return {
        "n_layers": int(n_layers),
        "n_heads": int(n_heads),
        "mean_cosine": float(np.mean([r["cosine"] for r in by_layer])),
        "mean_rel_drift": float(np.mean([r["rel_drift"] for r in by_layer])),
        "max_rel_drift": float(peak["rel_drift"]),
        "peak_layer": int(peak["layer"]),
        "layer0_rel_drift": layer0_rel,
        "layer0_invariant": bool(layer0_rel <= 1e-4),
        "by_layer": by_layer,
    }


def _tokenize_contrast_chunks(
    backend: Backend,
    text: str,
    context_a: str,
    context_b: str,
    suffix: str = "",
) -> tuple[list[int], list[int], list[int], list[int]]:
    tok_a = [int(t) for t in backend.tokenize(context_a, add_bos=True)]
    tok_b = [int(t) for t in backend.tokenize(context_b, add_bos=True)]
    tok_text = [int(t) for t in backend.tokenize(text, add_bos=False)]
    if not tok_text:
        raise ValueError("text must tokenize to at least one token")
    tok_suffix = [int(t) for t in backend.tokenize(suffix, add_bos=False)] if suffix else []
    return tok_a, tok_b, tok_text, tok_suffix


def _verify_identical_span_tokens(
    tok_text: list[int],
    res_a_ids: Sequence[int],
    res_b_ids: Sequence[int],
    backend: Backend,
) -> None:
    ids_a = [int(t) for t in res_a_ids]
    ids_b = [int(t) for t in res_b_ids]
    if ids_a != tok_text or ids_b != tok_text or ids_a != ids_b:
        raise ValueError(
            "identical tokenization violated on shared text span: "
            f"expected {tok_text}, got context_a={ids_a}, context_b={ids_b}"
        )
    if backend.detokenize(ids_a) != backend.detokenize(ids_b):
        raise ValueError("detokenized shared text span differs between context_a and context_b")


def _run_kv_transplant(
    backend: Backend,
    tok_a: list[int],
    tok_text: list[int],
    tok_b: list[int],
    tok_suffix: list[int],
    *,
    noise_floor: float | None,
    seed: int,
    warnings: list[str],
) -> dict[str, Any]:
    modes: dict[str, dict[str, Any]] = {}
    for mode in ("clean", "transplant", "noise", "zero"):
        modes[mode] = backend.kv_transplant(
            tok_a,
            tok_text,
            tok_b,
            tok_suffix,
            mode=mode,
            seed=seed,
        )

    clean_logits = np.asarray(modes["clean"]["logits"], dtype=np.float64)
    shifts: dict[str, dict[str, Any]] = {}
    for mode in ("transplant", "noise", "zero"):
        cmp = _logit_comparison(clean_logits, modes[mode]["logits"], backend)
        shifts[mode] = {
            "rel_diff": cmp["rel_diff"],
            "kl": cmp["kl_ab"],
            "kl_reverse": cmp["kl_ba"],
            "max_abs_diff": cmp["max_abs_diff"],
            "top1_clean": cmp["top1_a"],
            "top1_mode": cmp["top1_b"],
            "top1_token_clean": cmp["top1_token_a"],
            "top1_token_mode": cmp["top1_token_b"],
            "top1_changed": cmp["top1_changed"],
        }

    noise_floor_measured: dict[str, Any] | None = None
    if noise_floor is None:
        # Measure it here, on this model and on the destination sequence, in the unit the shifts
        # below use (max|Δlogits| / std): batch-shape noise alone, as doctor's check 6 does.
        from ..runtime.doctor import measure_noise_floor

        try:
            noise_floor_measured = measure_noise_floor(backend, list(tok_b) + list(tok_text) + list(tok_suffix))
            eff_floor = float(noise_floor_measured["max_rel"])
            noise_floor_source = "measured"
        except Exception as exc:  # pragma: no cover - only on a backend that cannot chunk
            eff_floor = DEFAULT_NOISE_FLOOR
            noise_floor_source = "default"
            warnings.append(
                f"could not measure the noise floor ({exc}); using default {DEFAULT_NOISE_FLOOR:.2f}"
            )
        if noise_floor_source == "measured" and not np.isfinite(eff_floor):
            eff_floor = DEFAULT_NOISE_FLOOR
            noise_floor_source = "default"
            warnings.append(f"measured noise floor is not finite; using default {DEFAULT_NOISE_FLOOR:.2f}")
        noise_floor_defaulted = noise_floor_source == "default"
    else:
        eff_floor = float(noise_floor)
        noise_floor_defaulted = False
        noise_floor_source = "given"

    t_rel = float(shifts["transplant"]["rel_diff"])
    cmp_t_noise = _logit_comparison(modes["transplant"]["logits"], modes["noise"]["logits"], backend)
    cmp_t_zero = _logit_comparison(modes["transplant"]["logits"], modes["zero"]["logits"], backend)
    tvn_rel = float(cmp_t_noise["rel_diff"])
    tvz_rel = float(cmp_t_zero["rel_diff"])

    exceeds = bool(np.isfinite(t_rel) and t_rel > eff_floor)
    differs_from_noise = bool(np.isfinite(tvn_rel) and tvn_rel > eff_floor)
    differs_from_zero = bool(np.isfinite(tvz_rel) and tvz_rel > eff_floor)
    verdict = (
        READS
        if (exceeds and differs_from_noise and differs_from_zero)
        else NOT_READ_BY_THIS_READER
    )

    denominator = {
        "n_pairs": 1,
        "n_text_tokens": len(tok_text),
        "n_suffix_tokens": len(tok_suffix),
        "n_vocab": int(clean_logits.size),
        "n_controls": 2,
    }
    transplant_vs_controls = {
        "noise": {
            "rel_diff": tvn_rel,
            "kl": cmp_t_noise["kl_ab"],
            "top1_changed": cmp_t_noise["top1_changed"],
            "exceeds_noise_floor": differs_from_noise,
        },
        "zero": {
            "rel_diff": tvz_rel,
            "kl": cmp_t_zero["kl_ab"],
            "top1_changed": cmp_t_zero["top1_changed"],
            "exceeds_noise_floor": differs_from_zero,
        },
    }

    return {
        "ran": True,
        "modes": {
            m: {
                "top1": int(modes[m]["top1"]),
                "top1_token": backend.token_pieces([int(modes[m]["top1"])])[0],
            }
            for m in ("clean", "transplant", "noise", "zero")
        },
        "shifts": shifts,
        "transplant_vs_controls": transplant_vs_controls,
        "noise_floor": eff_floor,
        "noise_floor_unit": "max_abs_diff_over_std",
        "noise_floor_source": noise_floor_source,
        "noise_floor_measured": noise_floor_measured,
        "noise_floor_defaulted": noise_floor_defaulted,
        "transplant_exceeds_noise_floor": exceeds,
        "transplant_differs_from_noise": differs_from_noise,
        "transplant_differs_from_zero": differs_from_zero,
        "denominator": denominator,
        "ci_note": "single-pair check (n=1 pair; no group CI — use contrast_dataset across >=2 pairs for paired CI)",
        "verdict": verdict,
    }


def contrast(
    backend: Backend,
    text: str,
    context_a: str,
    context_b: str,
    *,
    suffix: str = "",
    transplant: bool = False,
    points: Sequence[str] = ("resid", "k", "v"),
    noise_floor: float | Mapping[str, Any] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure internal representation and logit differences on identical ``text`` in two contexts.

    Parameters
    ----------
    backend:
        Any runtime implementing :class:`~umbra.runtime.backend.Backend`.
    text:
        Shared text span evaluated with identical token IDs and chunk shape in both contexts.
    context_a, context_b:
        The two preceding contexts to contrast.
    suffix:
        Optional continuation appended after ``text`` during KV transplantation.
    transplant:
        If True, also runs :meth:`Backend.kv_transplant` across ``clean``, ``transplant``,
        ``noise``, and ``zero`` modes to test causal readout from the span's KV state.
    points:
        Hook points to capture on the shared ``text`` chunk (default: ``("resid", "k", "v")``).
    noise_floor:
        Calibrated relative-logit noise floor for transplant significance (defaults to ``0.1``
        with a warning when omitted).
    seed:
        Random seed forwarded to ``kv_transplant`` noise controls.
    """
    warnings: list[str] = []
    tok_a, tok_b, tok_text, tok_suffix = _tokenize_contrast_chunks(
        backend, text, context_a, context_b, suffix=suffix
    )

    pos_offset = len(tok_a) - len(tok_b)
    if pos_offset != 0:
        warnings.append(
            f"Context token lengths differ (len(context_a)={len(tok_a)} vs len(context_b)={len(tok_b)}, "
            f"offset={pos_offset:+d}): shared text tokens occupy different rotary positions, "
            "so layer-0 K will differ due to positional encoding."
        )

    chunks_a = [tok_a, tok_text] if tok_a else [tok_text]
    chunks_b = [tok_b, tok_text] if tok_b else [tok_text]

    res_a = backend.forward_chunks(chunks_a, points=points, at="all", return_logits=True)
    res_b = backend.forward_chunks(chunks_b, points=points, at="all", return_logits=True)
    _verify_identical_span_tokens(tok_text, res_a.token_ids, res_b.token_ids, backend)

    resid_block: dict[str, Any] | None = None
    if res_a.resid is not None and res_b.resid is not None:
        resid_block = _resid_metrics(res_a.resid, res_b.resid)

    k_block: dict[str, Any] | None = None
    if res_a.k is not None and res_b.k is not None:
        k_block = _kv_metrics(res_a.k, res_b.k, backend.info.n_head_kv)
        if pos_offset == 0 and not k_block["layer0_invariant"]:
            warnings.append(
                f"Layer-0 K was expected to be context-invariant with matching prefix lengths "
                f"but showed rel_drift={k_block['layer0_rel_drift']:.4g}."
            )

    v_block: dict[str, Any] | None = None
    if res_a.v is not None and res_b.v is not None:
        v_block = _kv_metrics(res_a.v, res_b.v, backend.info.n_head_kv)
        if not v_block["layer0_invariant"]:
            warnings.append(
                f"Layer-0 V showed unexpected drift (rel_drift={v_block['layer0_rel_drift']:.4g})."
            )

    logits_block: dict[str, Any] | None = None
    if res_a.logits is not None and res_b.logits is not None:
        logits_block = _logit_comparison(res_a.logits, res_b.logits, backend)

    resolved_floor: float | None
    if isinstance(noise_floor, Mapping):
        raw_nf = noise_floor.get("max_rel", noise_floor.get("value"))
        resolved_floor = float(raw_nf) if raw_nf is not None else None
    elif noise_floor is not None:
        resolved_floor = float(noise_floor)
    else:
        resolved_floor = None

    transplant_block: dict[str, Any] | None = None
    if transplant:
        transplant_block = _run_kv_transplant(
            backend,
            tok_a,
            tok_text,
            tok_b,
            tok_suffix,
            noise_floor=resolved_floor,
            seed=seed,
            warnings=warnings,
        )
        verdict = transplant_block["verdict"]
        t_sh = transplant_block["shifts"]["transplant"]
        n_sh = transplant_block["shifts"]["noise"]
        z_sh = transplant_block["shifts"]["zero"]
        tvc = transplant_block["transplant_vs_controls"]
        den = transplant_block["denominator"]
        verdict_detail = (
            f"KV transplant verdict: {verdict} "
            f"(transplant vs clean rel_diff={t_sh['rel_diff']:.4f}, KL={t_sh['kl']:.4f}, "
            f"noise_floor={transplant_block['noise_floor']:.4f}; "
            f"controls vs clean: noise rel_diff={n_sh['rel_diff']:.4f}, zero rel_diff={z_sh['rel_diff']:.4f}; "
            f"transplant vs controls: vs_noise rel_diff={tvc['noise']['rel_diff']:.4f}, "
            f"vs_zero rel_diff={tvc['zero']['rel_diff']:.4f}; "
            f"denominator: n={den['n_pairs']} pair, {den['n_text_tokens']} span token(s), "
            f"{den['n_controls']} controls, no group CI for n=1)."
        )
    else:
        verdict = NOT_CHECKED
        parts = [f"Contrast on {len(tok_text)} identical text token(s) (transplant not checked):"]
        if resid_block is not None:
            parts.append(
                f"resid mean_rel_drift={resid_block['mean_rel_drift']:.4f} "
                f"(peak layer {resid_block['peak_layer']}={resid_block['max_rel_drift']:.4f})"
            )
        if logits_block is not None:
            parts.append(
                f"logits rel_diff={logits_block['rel_diff']:.4f}, "
                f"KL(A||B)={logits_block['kl_ab']:.4f}, top1_agree={logits_block['top1_agree']}"
            )
        verdict_detail = " ".join(parts) + "."

    return {
        "kind": "contrast",
        "what": "contrast",
        "model": backend.info.to_dict(),
        "text": text,
        "context_a": context_a,
        "context_b": context_b,
        "suffix": suffix,
        "tokens": {
            "n_context_a": len(tok_a),
            "n_context_b": len(tok_b),
            "pos_offset": int(pos_offset),
            "n_text": len(tok_text),
            "n_suffix": len(tok_suffix),
            "text_ids": list(tok_text),
            "text_pieces": list(res_a.token_texts),
            "identical_tokenization": True,
            "identical_chunk_shape": True,
        },
        "points": list(points),
        "resid": resid_block,
        "k": k_block,
        "v": v_block,
        "logits": logits_block,
        "transplant": transplant_block,
        "verdict": verdict,
        "verdict_detail": verdict_detail,
        "warnings": warnings,
    }


def contrast_dataset(
    backend: Backend,
    items: Sequence[Mapping[str, Any]],
    *,
    points: Sequence[str] = ("resid", "v"),
    at: str = "mean",
    out_dir: str | Path | None = None,
    label_name: str = "context",
    preset: str = "quick",
    seed: int = 0,
) -> dict[str, Any]:
    """Capture paired context-contrast activations across items and run grouped-CV probing.

    Each item in ``items`` is a mapping with ``text``, ``context_a``, ``context_b``, and optional
    ``group``, ``pair_id``, ``label_a`` (default ``"A"``), and ``label_b`` (default ``"B"``).
    Both sides of every pair share the exact same ``pair_id``, ``group``, and ``text`` token IDs.
    """
    if not items:
        raise ValueError("items must be non-empty")
    if at not in ("mean", "last"):
        raise ValueError(f"at must be 'mean' or 'last' for contrast_dataset (got {at!r})")

    warnings: list[str] = []
    records: list[Record] = []
    token_rows: list[dict[str, Any]] = []
    bufs: dict[str, list[np.ndarray]] = {}
    pos_mismatch_count = 0

    for idx, item in enumerate(items):
        text = str(item["text"])
        context_a = str(item["context_a"])
        context_b = str(item["context_b"])
        pair_id = str(item.get("pair_id") if item.get("pair_id") is not None else f"pair_{idx:04d}")
        group = str(item.get("group") if item.get("group") is not None else pair_id)
        label_a = item.get("label_a", "A")
        label_b = item.get("label_b", "B")

        tok_a, tok_b, tok_text, _ = _tokenize_contrast_chunks(backend, text, context_a, context_b)
        if len(tok_a) != len(tok_b):
            pos_mismatch_count += 1

        chunks_a = [tok_a, tok_text] if tok_a else [tok_text]
        chunks_b = [tok_b, tok_text] if tok_b else [tok_text]

        res_a = backend.forward_chunks(chunks_a, points=points, at=at, return_logits=True)
        res_b = backend.forward_chunks(chunks_b, points=points, at=at, return_logits=True)
        _verify_identical_span_tokens(tok_text, res_a.token_ids, res_b.token_ids, backend)

        for side, ctx_len, lbl, res in (
            ("a", len(tok_a), label_a, res_a),
            ("b", len(tok_b), label_b, res_b),
        ):
            rec_id = f"{pair_id}_{side}"
            records.append(
                Record(
                    id=rec_id,
                    group=group,
                    text=text,
                    labels={label_name: lbl},
                    pair_id=pair_id,
                    context_id=side,
                    n_tokens=len(tok_text),
                    meta={
                        "context_side": side,
                        "n_context_tokens": int(ctx_len),
                        "item_index": int(idx),
                    },
                )
            )
            token_rows.append(
                {
                    "id": rec_id,
                    "token_ids": list(res.token_ids),
                    "token_texts": list(res.token_texts),
                }
            )
            if res.resid is not None:
                bufs.setdefault(f"resid.{at}", []).append(np.asarray(res.resid, dtype=np.float32))
            if res.resid_final is not None and "resid.final" in points:
                bufs.setdefault(f"resid.final.{at}", []).append(
                    np.asarray(res.resid_final, dtype=np.float32)
                )
            if res.embed is not None:
                bufs.setdefault(f"embed.{at}", []).append(np.asarray(res.embed, dtype=np.float32))
            if res.k is not None:
                bufs.setdefault(f"k.{at}", []).append(np.asarray(res.k, dtype=np.float32))
            if res.v is not None:
                bufs.setdefault(f"v.{at}", []).append(np.asarray(res.v, dtype=np.float32))
            if res.logits is not None:
                bufs.setdefault("logits", []).append(np.asarray(res.logits, dtype=np.float32))

    if pos_mismatch_count:
        warnings.append(
            f"Context token lengths differed in {pos_mismatch_count}/{len(items)} item(s); "
            "shared text tokens sat at different rotary positions on those pairs."
        )

    tensors = {k: np.stack(v, axis=0) for k, v in bufs.items() if v}
    if not tensors:
        raise ValueError(f"no tensors were captured for points={list(points)!r}")

    manifest = RunManifest(
        run="contrast_dataset",
        source="contrast_dataset",
        model=backend.info.to_dict(),
        warnings=list(warnings),
    )
    run = Run(records=records, tensors=tensors, manifest=manifest, tokens=token_rows)
    saved_path: str | None = None
    if out_dir is not None:
        saved_path = str(run.save(out_dir))

    primary_point = run.primary
    rep_points = [k for k in sorted(tensors) if k != "logits"]
    if not rep_points:
        rep_points = [primary_point]

    by_point: dict[str, dict[str, Any]] = {}
    for pt in rep_points:
        by_point[pt] = probe_mod.probe(run, label_name, point=pt, preset=preset, seed=seed)

    primary_probe = by_point[primary_point]
    all_warnings = list(warnings) + list(primary_probe.get("warnings", []))

    return {
        "kind": "contrast_dataset",
        "what": "contrast_dataset",
        "model": backend.info.to_dict(),
        "n_items": int(len(items)),
        "n_records": int(len(records)),
        "n_groups": int(len(set(r.group for r in records))),
        "label": label_name,
        "at": at,
        "points": sorted(tensors),
        "primary_point": primary_point,
        "out_dir": saved_path,
        "auroc": primary_probe["headline"]["auroc"],
        "ci": primary_probe["headline"]["ci"],
        "best_layer": primary_probe["headline"]["best_layer"],
        "status": primary_probe["headline"]["status"],
        "probe": primary_probe,
        "by_point": by_point,
        "verdict": primary_probe["verdict"],
        "warnings": all_warnings,
    }
