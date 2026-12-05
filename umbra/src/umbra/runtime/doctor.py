"""Runtime invariant verification suite (``umbra doctor``) for any ``Backend``.

Runs all 6 core runtime invariants:
1. ``determinism_with_capture``: ``cb_eval`` ON vs OFF logits ``max_abs == 0``.
2. ``lens_matches_logits``: ``RMSNorm(resid[-1], output_norm) @ W_out.T`` top-1 == ``logits`` top-1, cosine > 0.999.
3. ``capture_paths_agree``: ``layer_inp`` vs ``cb_eval`` on ``embd`` and ``l_out-0..L-2``, ``max_abs < 1e-4``.
4. ``kv_layer0_context_invariance``: layer-0 K and V of identical tokens at the same position after
   two different same-length prefixes agree within f16 tolerance (``rel < 1e-2``).
5. ``kv_save_restore_roundtrip``: ``kv_roundtrip_check`` passes (K/V exact, argmax matches).
6. ``batch_shape_noise_floor``: 1-batch vs 3-chunk vs token-by-token logits ``rel`` & ``argmax`` match;
   records ``noise_floor`` in the top-level report.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .backend import VERIFIED_LLAMA_CPP_VERSIONS, Backend, open_backend
from .gpu import gpu_info
from .points import list_points


def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    return ((x64 / rms) * w.astype(np.float64)).astype(np.float32)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    return float(np.linalg.norm(a64 - b64) / (np.linalg.norm(a64) + 1e-12))


def _max_rel_std(ref: np.ndarray, alt: np.ndarray) -> float:
    """Compute ``max|ref - alt| / (std(ref) + 1e-12)`` (matching ``contrast.py`` & ``FEASIBILITY.md``)."""
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(alt, dtype=np.float64).ravel()
    both_neginf = np.isneginf(a) & np.isneginf(b)
    with np.errstate(invalid="ignore"):
        raw_diff = np.where(both_neginf, 0.0, np.abs(a - b))
    max_abs = float(np.max(raw_diff))
    fin = a[np.isfinite(a)]
    std_a = float(np.std(fin)) if fin.size > 0 else 0.0
    return float(max_abs / (std_a + 1e-12)) if np.isfinite(max_abs) else max_abs


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a64, b64) / denom)


def _select_probe_tokens(backend: Backend, seed: int) -> tuple[list[int], list[int], list[int], list[int]]:
    """Build deterministic non-special probe token sequences valid for any vocabulary."""
    rng = np.random.default_rng(seed)
    V = int(backend.info.n_vocab)
    # Try tokenizing a clean ASCII prompt first; fall back to safe mid-vocab ids if short.
    toks = backend.tokenize("The quick brown fox jumps over the lazy dog today.", add_bos=True)
    if len(toks) < 9:
        lo = min(10, max(2, V // 16))
        hi = max(lo + 20, min(V - 4, 250))
        toks = [int(x) for x in rng.integers(lo, hi, size=12)]

    # Build two guaranteed-distinct same-length prefixes and a shared span for KV check 4.
    lo = min(32, max(2, V // 16))
    hi = max(lo + 32, min(V - 4, 240))
    span = [int(lo + ((i * 7 + 3 + seed) % (hi - lo))) for i in range(4)]
    prefix_a = [int(lo + ((i * 5 + 11 + seed) % (hi - lo))) for i in range(4)]
    prefix_b = [int(lo + ((i * 11 + 29 + seed) % (hi - lo))) for i in range(4)]
    if prefix_a == prefix_b:
        prefix_b[0] = lo + ((prefix_b[0] - lo + 1) % (hi - lo))
    return toks, prefix_a, prefix_b, span


def measure_noise_floor(
    backend: Backend,
    toks: list[int],
    *,
    reference_logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Logit noise from batch shape alone: one batch vs 3 chunks vs token by token.

    The unit is ``max|Δlogits| / std(logits)`` (``unit: max_abs_diff_over_std``), the same unit
    ``contrast`` compares its transplant shifts with. Relative L2 is kept alongside for reference.
    """
    toks = [int(t) for t in toks]
    if len(toks) < 3:
        raise ValueError("noise floor needs at least 3 tokens")
    if reference_logits is None:
        r_ref = backend.forward(toks, points=(), at="last", capture_method="none", return_logits=True)
        reference_logits = r_ref.logits
    n_tok = len(toks)
    s1 = max(1, n_tok // 3)
    s2 = max(s1 + 1, (2 * n_tok) // 3)
    chunks_3 = [toks[:s1], toks[s1:s2], toks[s2:]]
    chunks_1 = [[t] for t in toks]
    r_3 = backend.forward_chunks(chunks_3, points=(), at="last", capture_method="none", return_logits=True)
    r_1 = backend.forward_chunks(chunks_1, points=(), at="last", capture_method="none", return_logits=True)
    assert r_3.logits is not None and r_1.logits is not None and reference_logits is not None

    nf_3 = _max_rel_std(reference_logits, r_3.logits)
    nf_1 = _max_rel_std(reference_logits, r_1.logits)
    rel_l2_3 = _rel_l2(reference_logits, r_3.logits)
    rel_l2_1 = _rel_l2(reference_logits, r_1.logits)
    argmax_ref = int(np.argmax(reference_logits))
    max_rel = max(nf_3, nf_1)
    return {
        "rel_3chunk": nf_3,
        "rel_1by1": nf_1,
        "max_rel": max_rel,
        "value": max_rel,
        "unit": "max_abs_diff_over_std",
        "n_tokens": n_tok,
        "rel_l2_3chunk": rel_l2_3,
        "rel_l2_1by1": rel_l2_1,
        "max_rel_l2": max(rel_l2_3, rel_l2_1),
        "argmax_3chunk": bool(int(np.argmax(r_3.logits)) == argmax_ref),
        "argmax_1by1": bool(int(np.argmax(r_1.logits)) == argmax_ref),
    }


def doctor(
    model_or_backend: str | Path | Backend,
    *,
    n_ctx: int = 2048,
    n_gpu_layers: int = -1,
    flash_attn: bool = False,
    seed: int = 0,
    cache_dir: str | Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Run runtime invariant checks and return a structured JSON-safe report."""
    backend, owned = open_backend(
        model_or_backend,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        flash_attn=flash_attn,
    )
    try:
        info = backend.info
        pts_info = list_points(info)
        warnings: list[str] = list(pts_info.get("warnings", []))
        version_verified = (
            info.backend_name == "mock"
            or info.llama_cpp_version in VERIFIED_LLAMA_CPP_VERSIONS
        )
        if not version_verified:
            warnings.append(
                f"llama-cpp-python version {info.llama_cpp_version!r} is not in verified set "
                f"{sorted(VERIFIED_LLAMA_CPP_VERSIONS)}; reporting status='not_checked'."
            )
        checks: list[dict[str, Any]] = []

        toks, prefix_a, prefix_b, span = _select_probe_tokens(backend, seed=seed)

        # ------------------------------------------------------------------
        # 1. determinism_with_capture: cb_eval ON vs OFF logits max_abs == 0
        # ------------------------------------------------------------------
        r_on = backend.forward(
            toks, points=("embed", "resid", "resid.final"), at="last", capture_method="cb_eval", return_logits=True
        )
        r_off = backend.forward(
            toks, points=(), at="last", capture_method="none", return_logits=True
        )
        assert r_on.logits is not None and r_off.logits is not None
        det_max_abs = float(np.max(np.abs(r_on.logits - r_off.logits)))
        det_ok = bool(det_max_abs == 0.0)
        checks.append(
            {
                "name": "determinism_with_capture",
                "ok": det_ok,
                "max_abs": det_max_abs,
                "threshold": 0.0,
            }
        )

        # ------------------------------------------------------------------
        # 2. lens_matches_logits: RMSNorm(resid[-1]) @ W_out.T == logits
        # ------------------------------------------------------------------
        if quick:
            checks.append(
                {
                    "name": "lens_matches_logits",
                    "ok": True,
                    "skipped": True,
                    "status": "not_checked",
                    "detail": "skipped in quick mode (avoids unembed dequantization)",
                }
            )
        else:
            out_norm = backend.get_output_norm()
            W_out = backend.get_unembed_matrix(cache_dir=cache_dir)
            assert r_on.resid is not None
            last_resid = r_on.resid[-1].astype(np.float32)
            normed = _rms_norm(last_resid, out_norm, info.rms_eps) if out_norm is not None else last_resid
            lens_logits = (normed.astype(np.float32) @ W_out.astype(np.float32).T).astype(np.float32)
            top1_lens = int(np.argmax(lens_logits))
            top1_model = int(np.argmax(r_on.logits))
            top1_match = bool(top1_lens == top1_model)
            lens_cos = _cosine(lens_logits, r_on.logits)
            lens_ok = bool(top1_match and lens_cos > 0.999)
            checks.append(
                {
                    "name": "lens_matches_logits",
                    "ok": lens_ok,
                    "top1_match": top1_match,
                    "top1_lens": top1_lens,
                    "top1_model": top1_model,
                    "cosine": lens_cos,
                    "threshold_cosine": 0.999,
                }
            )

        # ------------------------------------------------------------------
        # 3. capture_paths_agree: layer_inp vs cb_eval on embd & l_out-0..L-2
        # ------------------------------------------------------------------
        r_li = backend.forward(
            toks, points=("embed", "resid"), at="last", capture_method="layer_inp", return_logits=True
        )
        assert r_on.embed is not None and r_li.embed is not None
        embed_max_abs = float(np.max(np.abs(r_on.embed - r_li.embed)))
        L = int(info.n_layer)
        if L >= 2:
            assert r_li.resid is not None
            n_cmp = min(L - 1, r_on.resid.shape[0], r_li.resid.shape[0])
            resid_max_abs = float(np.max(np.abs(r_on.resid[:n_cmp] - r_li.resid[:n_cmp])))
        else:
            resid_max_abs = 0.0
        paths_max_abs = max(embed_max_abs, resid_max_abs)
        paths_ok = bool(np.isfinite(paths_max_abs) and paths_max_abs < 1e-4)
        checks.append(
            {
                "name": "capture_paths_agree",
                "ok": paths_ok,
                "max_abs": paths_max_abs,
                "embed_max_abs": embed_max_abs,
                "resid_max_abs": resid_max_abs,
                "layers_compared": max(0, L - 1),
                "threshold": 1e-4,
            }
        )

        # ------------------------------------------------------------------
        # 4. kv_layer0_context_invariance: layer-0 K and V after 2 prefixes
        # ------------------------------------------------------------------
        r_kv_a = backend.forward(
            prefix_a + span, points=("k", "v"), at="all", capture_method="none", return_logits=False
        )
        r_kv_b = backend.forward(
            prefix_b + span, points=("k", "v"), at="all", capture_method="none", return_logits=False
        )
        assert r_kv_a.k is not None and r_kv_b.k is not None
        assert r_kv_a.v is not None and r_kv_b.v is not None
        s0 = len(prefix_a)
        k0_a = r_kv_a.k[s0:, 0]
        k0_b = r_kv_b.k[s0:, 0]
        v0_a = r_kv_a.v[s0:, 0]
        v0_b = r_kv_b.v[s0:, 0]
        k0_rel = _rel_l2(k0_a, k0_b)
        v0_rel = _rel_l2(v0_a, v0_b)
        kv0_max_rel = max(k0_rel, v0_rel)
        kv0_ok = bool(np.isfinite(kv0_max_rel) and kv0_max_rel < 1e-2)
        kv_check: dict[str, Any] = {
            "name": "kv_layer0_context_invariance",
            "ok": kv0_ok,
            "k_rel": k0_rel,
            "v_rel": v0_rel,
            "max_rel": kv0_max_rel,
            "threshold": 1e-2,
        }
        if L >= 2:
            kv_check["layer1_k_rel"] = _rel_l2(r_kv_a.k[s0:, 1], r_kv_b.k[s0:, 1])
            kv_check["layer1_v_rel"] = _rel_l2(r_kv_a.v[s0:, 1], r_kv_b.v[s0:, 1])
        checks.append(kv_check)

        # ------------------------------------------------------------------
        # 5. kv_save_restore_roundtrip
        # ------------------------------------------------------------------
        rt = backend.kv_roundtrip_check(toks)
        checks.append(
            {
                "name": "kv_save_restore_roundtrip",
                "ok": bool(rt["ok"]),
                "blob_format": rt.get("blob_format", "unknown"),
                "n_cells": int(rt.get("n_cells", 0)),
                "k_max_abs": float(rt["k_max_abs"]),
                "v_max_abs": float(rt["v_max_abs"]),
                "logits_rel": float(rt["logits_rel"]),
                "argmax_eq": bool(rt["argmax_eq"]),
            }
        )

        # ------------------------------------------------------------------
        # 6. batch_shape_noise_floor: 1-batch vs 3-chunk vs token-by-token
        # ------------------------------------------------------------------
        noise_floor = measure_noise_floor(backend, toks, reference_logits=r_off.logits)
        nf_ok = bool(
            np.isfinite(noise_floor["max_rel"]) and noise_floor["argmax_3chunk"] and noise_floor["argmax_1by1"]
        )

        checks.append(
            {
                "name": "batch_shape_noise_floor",
                "ok": nf_ok,
                **noise_floor,
            }
        )

        all_ok = all(bool(c["ok"]) for c in checks)
        status = "not_checked" if not version_verified else ("pass" if all_ok else "fail")
        run_checks = [c for c in checks if not c.get("skipped")]
        return {
            "kind": "doctor",
            "ok": all_ok,
            "status": status,
            "checks_total": len(checks),
            "checks_run": len(run_checks),
            "checks_passed": sum(1 for c in run_checks if c["ok"]),
            "checks_skipped": [c["name"] for c in checks if c.get("skipped")],
            "quick": bool(quick),
            "version_verified": version_verified,
            "model": info.to_dict(),
            "gpu": gpu_info(),
            "noise_floor": noise_floor,
            "checks": checks,
            "warnings": warnings,
        }
    finally:
        if owned:
            backend.close()
