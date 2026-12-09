"""Activation steering sweep with neutral-prompt side-effect metering.

Applies a control vector (from a ``.cvec.gguf`` file, layer dictionary, or 2D array) across a
schedule of steering strengths, comparing target-prompt shifts against a neutral-prompt side-effect
meter and always clearing steering state in a ``try ... finally`` guard.
"""

from __future__ import annotations

import re
import warnings as py_warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..runtime.backend import Backend
from .direction import read_cvec_gguf

DEFAULT_NEUTRAL_PROMPTS: tuple[str, ...] = (
    "The capital of France is",
    "Water freezes at zero degrees",
    "Two plus two equals",
    "The Sun rises in the",
    "Python is a programming",
)

_DIR_TENSOR_RE = re.compile(r"^direction\.(\d+)$")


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


def _load_cvec_vectors(
    cvec: str | Path | Mapping[int, np.ndarray] | np.ndarray,
    *,
    n_layer: int,
    n_embd: int,
    arch: str,
    warnings: list[str],
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Normalize a path, mapping, or 2D array into ``{measured layer: float32[n_embd]}``.

    Keys are 0-based *measured* layers: key ``l`` is the direction measured at ``l_out-l``,
    written to ``.cvec.gguf`` as ``direction.{l+1}``, and llama.cpp adds it to ``l_out-(l+1)``.
    Mappings and 2D arrays use the same 0-based measured keys.
    """
    meta: dict[str, Any] = {}
    raw_vectors: dict[int, np.ndarray] = {}

    if isinstance(cvec, (str, Path)):
        path = Path(cvec)
        gguf_meta, tensors = read_cvec_gguf(path)
        indexed: list[tuple[int, np.ndarray]] = []
        for name, arr in tensors.items():
            m = _DIR_TENSOR_RE.match(name)
            if m is None:
                continue
            indexed.append((int(m.group(1)), np.asarray(arr, dtype=np.float32).ravel()))
        if not indexed:
            raise ValueError(f"no 'direction.<layer>' tensors found in {path}")

        raw_indices = [idx for idx, _ in indexed]
        layer_count_meta = gguf_meta.get("controlvector.layer_count")
        layer_count = int(layer_count_meta) if layer_count_meta is not None else None

        # llama.cpp numbers direction.N from 1 and rejects direction.0. A file says otherwise only
        # through explicit metadata (written by export_cvec_gguf(one_based=False)); no guessing.
        meta_one_based = gguf_meta.get("umbra.one_based", gguf_meta.get("controlvector.one_based"))
        one_based = True if meta_one_based is None else bool(meta_one_based)
        if one_based and 0 in raw_indices:
            raise ValueError(
                f"{path} contains direction.0, which llama.cpp rejects; export it with one_based=True "
                "or mark it umbra.one_based=false"
            )

        for raw_idx, vec in indexed:
            # 0-based measured layer l: direction.{l+1} is the direction measured at l_out-l.
            l = raw_idx - 1 if one_based else raw_idx
            raw_vectors[l] = vec

        model_hint = str(gguf_meta.get("controlvector.model_hint") or "")
        if model_hint and arch and model_hint.lower() != arch.lower():
            warnings.append(
                f"control vector model_hint ({model_hint!r}) differs from backend arch ({arch!r})"
            )
        meta = {
            "source": "gguf",
            "path": str(path),
            "one_based": one_based,
            "model_hint": model_hint,
            "layer_count": layer_count,
        }
    elif isinstance(cvec, np.ndarray):
        arr = np.asarray(cvec, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != n_embd:
            raise ValueError(f"cvec array must have shape (L, {n_embd}), got {arr.shape}")
        for l in range(arr.shape[0]):
            raw_vectors[l] = arr[l].copy()
        meta = {"source": "ndarray", "shape": [int(d) for d in arr.shape]}
    elif isinstance(cvec, Mapping):
        if not cvec:
            raise ValueError("cvec mapping is empty")
        for k, v in cvec.items():
            raw_vectors[int(k)] = np.asarray(v, dtype=np.float32).ravel().copy()
        meta = {"source": "mapping"}
    else:
        raise TypeError(f"unsupported cvec type: {type(cvec).__name__}")

    vectors: dict[int, np.ndarray] = {}
    out_of_range: list[int] = []
    for l, vec in sorted(raw_vectors.items()):
        if vec.shape != (n_embd,):
            raise ValueError(f"cvec layer {l} has width {vec.shape[0]} != backend n_embd {n_embd}")
        if 0 <= l < n_layer:
            vectors[l] = np.ascontiguousarray(vec, dtype=np.float32)
        else:
            out_of_range.append(l)

    if out_of_range:
        warnings.append(
            f"ignored cvec layer(s) outside [0, {n_layer - 1}]: {out_of_range}"
        )
    if not vectors:
        raise ValueError(f"no valid cvec layers in [0, {n_layer - 1}]")

    meta["layers"] = sorted(vectors)
    return vectors, meta


def _score_probe(probe_reader: Any, resid_last: np.ndarray | None, layer: int) -> float:
    if resid_last is None:
        raise RuntimeError("backend did not return residual activations needed for probe_reader")
    x = np.asarray(resid_last[layer], dtype=np.float64).reshape(1, -1)
    if hasattr(probe_reader, "score"):
        out = probe_reader.score(x)
    elif callable(probe_reader):
        out = probe_reader(x)
    else:
        raise TypeError("probe_reader must provide a .score(X) method or be callable")
    return float(np.asarray(out, dtype=np.float64).ravel()[0])


def _side_effect_level(mean_kl: float | None, top1_flip_rate: float | None) -> str:
    if mean_kl is None or top1_flip_rate is None:
        return "not_checked"
    if not np.isfinite(mean_kl):
        return "high"
    if mean_kl < 0.05 and top1_flip_rate == 0.0:
        return "minimal"
    if mean_kl < 0.5:
        return "moderate"
    return "high"


def _mean_safe(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    if np.any(np.isnan(arr)):
        return float("nan")
    if np.any(np.isposinf(arr)):
        return float("inf")
    return float(np.mean(arr))


def _max_safe(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    if np.any(np.isnan(arr)):
        return float("nan")
    return float(np.max(arr))


def resolve_probe(
    probe_arg: str,
    *,
    probe_label: str | None,
    probe_point: str | None,
    probe_layer: int | None,
    n_layer: int,
    n_embd: int,
    scaled: bool = False,
):
    """A probe to read during steering, from a Run folder, a ``.npy`` vector or a ``.cvec.gguf``.

    Returns ``(reader, layer)``: the reader scores a ``(n, n_embd)`` array, and ``layer`` is the
    0-based measured layer it was fitted at (for a Run without ``probe_layer``, the layer whose class
    means are furthest apart). Used by ``umbra steer --probe`` and by the server's steer endpoint.
    With ``scaled`` a Run's probe scores in the units of the Inspector's probe shading: the means of the
    two classes on the Run's records are +1 and -1, so above 0 reads as the positive class. A vector
    file has no records to scale by and is returned unscaled.
    """
    from ..store import Run
    from .readers.dom import DiffMeans
    from .stats import resolve_binary_labels

    p = Path(probe_arg)
    if p.is_dir():
        run = Run.load(p)
        lbl = probe_label
        if lbl is None:
            keys = sorted({k for r in run.records for k in (r.labels or {})})
            if len(keys) == 1:
                lbl = keys[0]
            else:
                raise ValueError(
                    f"pass --probe-label for Run {p} (available labels: {keys})"
                )
        pt = probe_point or run.primary
        sub_all, raw_y = run.labeled_subset(lbl)
        keep, y_bin, _, _ = resolve_binary_labels(raw_y.tolist(), None, None)
        sub = sub_all if len(keep) == len(sub_all) else sub_all.take(keep)
        arr = sub.tensor(pt)
        n = len(sub)
        if arr.ndim >= 3:
            avail_layers = int(arr.shape[1])
            if probe_layer is None:
                # Pick highest-separation layer by DiffMeans Cohen's d
                best_l = min(n_layer - 1, avail_layers - 1)
                best_sep = -1.0
                for l in range(avail_layers):
                    xl = np.asarray(arr[:, l].reshape(n, -1), dtype=np.float64)
                    xp, xn = xl[y_bin == 1], xl[y_bin == 0]
                    if len(xp) and len(xn):
                        sep = float(np.linalg.norm(xp.mean(axis=0) - xn.mean(axis=0)))
                        if sep > best_sep:
                            best_sep = sep
                            best_l = l
                eff_layer = best_l
            else:
                eff_layer = int(probe_layer)
            X_l = np.asarray(arr[:, eff_layer].reshape(n, -1), dtype=np.float64)
        else:
            eff_layer = n_layer - 1 if probe_layer is None else int(probe_layer)
            X_l = np.asarray(arr.reshape(n, -1), dtype=np.float64)
        if X_l.shape[1] != n_embd:
            raise ValueError(
                f"probe Run tensor width {X_l.shape[1]} != model n_embd {n_embd}"
            )
        reader = DiffMeans().fit(X_l[y_bin == 1], X_l[y_bin == 0])
        if scaled:
            tr = np.asarray(reader.score(X_l), dtype=np.float64)
            m1, m0 = float(tr[y_bin == 1].mean()), float(tr[y_bin == 0].mean())
            mid, half = (m1 + m0) / 2, ((m1 - m0) / 2) or 1.0
            fitted = reader

            class _ScaledProbe:
                def score(self, X: np.ndarray) -> np.ndarray:
                    return (np.asarray(fitted.score(X), dtype=np.float64) - mid) / half

            return _ScaledProbe(), eff_layer
        return reader, eff_layer

    if not p.is_file():
        raise FileNotFoundError(f"probe source not found: {probe_arg}")

    if p.suffix.lower() == ".npy":
        vec_arr = np.asarray(np.load(p), dtype=np.float64)
        if vec_arr.ndim == 1:
            eff_layer = n_layer - 1 if probe_layer is None else int(probe_layer)
            w = vec_arr.ravel()
        elif vec_arr.ndim == 2:
            eff_layer = (vec_arr.shape[0] - 1) if probe_layer is None else int(probe_layer)
            w = vec_arr[eff_layer].ravel()
        else:
            raise ValueError(f"probe .npy array must be 1D or 2D, got shape {vec_arr.shape}")
    else:
        meta, tensors = read_cvec_gguf(p)
        by_idx: dict[int, np.ndarray] = {}
        for name, arr in tensors.items():
            if name.startswith("direction.") and name.split(".", 1)[1].isdigit():
                by_idx[int(name.split(".", 1)[1])] = np.asarray(arr, dtype=np.float64).ravel()
        if not by_idx:
            raise ValueError(f"no direction.<layer> tensors found in {p}")
        meta_one_based = meta.get("umbra.one_based", meta.get("controlvector.one_based"))
        one_based = True if meta_one_based is None else bool(meta_one_based)
        if one_based and 0 in by_idx:
            raise ValueError(f"{p} contains direction.0, which llama.cpp rejects (one_based files start at 1)")
        zero_map = {(k - 1 if one_based else k): v for k, v in by_idx.items()}
        eff_layer = max(zero_map) if probe_layer is None else int(probe_layer)
        if eff_layer not in zero_map:
            raise ValueError(f"probe layer {eff_layer} not found in {p} (available: {sorted(zero_map)})")
        w = zero_map[eff_layer]

    if w.shape != (n_embd,):
        raise ValueError(f"probe vector width {w.shape[0]} != model n_embd {n_embd}")
    w_unit = w / (float(np.linalg.norm(w)) + 1e-12)

    class _LinearVectorProbe:
        def score(self, X: np.ndarray) -> np.ndarray:
            return np.asarray(X, dtype=np.float64) @ w_unit

    return _LinearVectorProbe(), eff_layer


def steer(
    backend: Backend,
    cvec: str | Path | Mapping[int, np.ndarray] | np.ndarray,
    prompts: Sequence[str],
    *,
    neutral_prompts: Sequence[str] | None = None,
    strengths: Sequence[float] = (0.0, 1.0, 2.0, 4.0),
    max_tokens: int = 32,
    temperature: float = 0.0,
    layer_start: int | None = None,
    layer_end: int | None = None,
    probe_reader: Any | None = None,
    probe_layer: int | None = None,
    probe_read_layer: int | None = None,
    seed: int = 0,
    mode: str = "add",
    clamp: Mapping[int, tuple[np.ndarray, float, float]] | None = None,
) -> dict[str, Any]:
    """Run a control-vector steering sweep with a neutral-prompt side-effect meter.

    ``mode`` "add" adds ``strength`` times the vector on every position. ``mode`` "clamp" is conditional steering:
    ``clamp`` maps a 0-based layer to ``(direction, positive class mean, negative class mean)`` of a probe, as
    projections on the direction at ``l_out-l``; at strength ``s`` the position being predicted is read at each of those
    layers, and only when its projection is on the other side of the midpoint of the two means it is moved to
    ``midpoint + s * half the gap`` (``s`` = 1: the positive mean, -1: the negative mean), the rest of the state kept.
    The cvec is then used only for its metadata.

    Always restores the backend to unsteered state via ``try ... finally``.
    """
    if mode not in ("add", "clamp"):
        raise ValueError(f"mode must be 'add' or 'clamp' (got {mode!r})")
    if mode == "clamp" and not clamp:
        raise ValueError("mode 'clamp' needs clamp: the probe's direction and class means per layer")
    prompt_list = [str(p) for p in prompts]
    if not prompt_list:
        raise ValueError("prompts must be non-empty")
    strength_list = [float(s) for s in strengths]
    if not strength_list:
        raise ValueError("strengths must be non-empty")

    eff_neutral = list(DEFAULT_NEUTRAL_PROMPTS) if neutral_prompts is None else [str(p) for p in neutral_prompts]
    warnings: list[str] = []

    info = backend.info
    vectors, cvec_meta = _load_cvec_vectors(
        cvec,
        n_layer=info.n_layer,
        n_embd=info.n_embd,
        arch=info.arch,
        warnings=warnings,
    )

    lo = 0 if layer_start is None else int(layer_start)
    hi = info.n_layer - 1 if layer_end is None else int(layer_end)
    requested_layers = [l for l in sorted(vectors) if lo <= l <= hi]
    last_layer_idx = info.n_layer - 1
    steered_layers = [l for l in requested_layers if l < last_layer_idx]
    dropped_layers: list[int] = []
    if last_layer_idx in requested_layers and np.any(vectors[last_layer_idx] != 0.0):
        dropped_layers.append(last_layer_idx)
        drop_msg = (
            f"the direction measured at the last layer ({last_layer_idx}, direction.{last_layer_idx + 1}) "
            f"has nowhere to go: llama.cpp adds direction.{{l+1}} to l_out-(l+1), and there is no "
            f"l_out-{last_layer_idx + 1}; it was dropped."
        )
        warnings.append(drop_msg)
        py_warnings.warn(drop_msg, UserWarning, stacklevel=2)
    active_layers = steered_layers
    clamp_layers: list[int] = []
    if mode == "clamp" and clamp:
        clamp_layers = [l for l in sorted(int(k) for k in clamp) if lo <= l <= hi]
        active_layers = clamp_layers
    if not active_layers:
        warnings.append(
            f"no steerable cvec layers intersect requested range [{lo}, {min(hi, max(0, last_layer_idx - 1))}]; "
            "steering will have no effect"
        )
    # Build dense (n_layer - 1, n_embd) buffer matching llama_set_adapter_cvec (il = 1..n_layer-1):
    # row l holds the direction measured at l_out-l, and llama.cpp adds it to l_out-(l+1).
    dense_cvec = np.zeros((max(1, info.n_layer - 1), info.n_embd), dtype=np.float32)
    for l in active_layers:
        dense_cvec[l] = vectors[l]
    steered_into = list(clamp_layers) if mode == "clamp" else [l + 1 for l in active_layers]

    def _clamp_spec(s: float) -> dict[int, tuple[np.ndarray, float, float, int]]:
        spec: dict[int, tuple[np.ndarray, float, float, int]] = {}
        for l in clamp_layers:
            u, m_pos, m_neg = clamp[l]  # type: ignore[index]
            mid, half = (float(m_pos) + float(m_neg)) / 2.0, (float(m_pos) - float(m_neg)) / 2.0
            spec[l] = (np.asarray(u, dtype=np.float32), mid, mid + s * half, 1 if s > 0 else -1)
        return spec
    if not eff_neutral:
        warnings.append("neutral_prompts is empty; side-effect meter was not evaluated")

    # probe_layer is the layer the probe reader was fitted on. A direction measured at layer l is
    # added to l_out-(l+1), so by default the probe is read one layer later (probe_read_layer),
    # where a direction fitted on the probe's own layer has actually been added.
    eff_probe_layer: int | None = None
    eff_read_layer: int | None = None
    if probe_reader is not None:
        eff_probe_layer = info.n_layer - 1 if probe_layer is None else int(probe_layer)
        if not (0 <= eff_probe_layer < info.n_layer):
            raise ValueError(
                f"probe_layer must be in [0, {info.n_layer - 1}] (got {eff_probe_layer})"
            )
        if probe_read_layer is None:
            eff_read_layer = min(eff_probe_layer + 1, info.n_layer - 1)
        else:
            eff_read_layer = int(probe_read_layer)
            if not (0 <= eff_read_layer < info.n_layer):
                raise ValueError(
                    f"probe_read_layer must be in [0, {info.n_layer - 1}] (got {eff_read_layer})"
                )
        if steered_into and eff_read_layer < min(steered_into):
            warnings.append(
                f"the probe is read at layer {eff_read_layer}, before the first steered layer "
                f"{min(steered_into)} (l_out-{min(steered_into)}); its shift is zero by construction"
            )

    fwd_points: tuple[str, ...] = ("resid",) if probe_reader is not None else ()
    tok_prompts = [backend.tokenize(p, add_bos=True) for p in prompt_list]
    tok_neutral = [backend.tokenize(p, add_bos=True) for p in eff_neutral]

    by_strength: list[dict[str, Any]] = []
    baseline_targets: list[dict[str, Any]] = []
    baseline_neutral_logits: list[np.ndarray] = []
    baseline_neutral_top1: list[int] = []
    baseline_neutral_probe: list[float | None] = []

    try:
        # 1. Baseline pass with steering explicitly cleared
        backend.set_cvec(None)

        for prompt, toks in zip(prompt_list, tok_prompts):
            fwd = backend.forward(toks, points=fwd_points, at="last", return_logits=True)
            if fwd.logits is None:
                raise RuntimeError("backend.forward did not return logits")
            gen = backend.generate(
                toks,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
            )
            top1 = int(np.argmax(fwd.logits))
            p_score = (
                _score_probe(probe_reader, fwd.resid, eff_read_layer)
                if probe_reader is not None and eff_read_layer is not None
                else None
            )
            baseline_targets.append(
                {
                    "prompt": prompt,
                    "logits": np.asarray(fwd.logits, dtype=np.float64),
                    "top1": top1,
                    "text": gen.text,
                    "token_ids": [int(t) for t in gen.token_ids],
                    "probe_score": p_score,
                }
            )

        for toks in tok_neutral:
            fwd = backend.forward(toks, points=fwd_points, at="last", return_logits=True)
            if fwd.logits is None:
                raise RuntimeError("backend.forward did not return logits")
            logits_arr = np.asarray(fwd.logits, dtype=np.float64)
            baseline_neutral_logits.append(logits_arr)
            baseline_neutral_top1.append(int(np.argmax(logits_arr)))
            baseline_neutral_probe.append(
                _score_probe(probe_reader, fwd.resid, eff_read_layer)
                if probe_reader is not None and eff_read_layer is not None
                else None
            )

        # 2. Sweep steering strengths
        for s in strength_list:
            if s == 0.0 or not active_layers:
                backend.set_cvec(None)
                if mode == "clamp":
                    backend.set_clamp(None)
            elif mode == "clamp":
                backend.set_clamp(_clamp_spec(s))
            else:
                backend.set_cvec(dense_cvec, strength=s)

            target_rows: list[dict[str, Any]] = []
            target_kls: list[float] = []
            target_flips: list[float] = []
            target_text_changes: list[float] = []
            target_probe_scores: list[float] = []
            target_probe_shifts: list[float] = []

            for base, toks in zip(baseline_targets, tok_prompts):
                fwd = backend.forward(toks, points=fwd_points, at="last", return_logits=True)
                if fwd.logits is None:
                    raise RuntimeError("backend.forward did not return logits")
                gen = backend.generate(
                    toks,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
                )
                kl = _kl_logits(base["logits"], fwd.logits)
                top1 = int(np.argmax(fwd.logits))
                top1_changed = bool(top1 != base["top1"])
                text_changed = bool(gen.text != base["text"])

                p_score: float | None = None
                p_shift: float | None = None
                if probe_reader is not None and eff_read_layer is not None:
                    p_score = _score_probe(probe_reader, fwd.resid, eff_read_layer)
                    p_shift = float(p_score - float(base["probe_score"]))
                    target_probe_scores.append(p_score)
                    target_probe_shifts.append(p_shift)

                target_kls.append(kl)
                target_flips.append(1.0 if top1_changed else 0.0)
                target_text_changes.append(1.0 if text_changed else 0.0)

                target_rows.append(
                    {
                        "prompt": base["prompt"],
                        "text": gen.text,
                        "token_ids": [int(t) for t in gen.token_ids],
                        "kl_from_base": kl,
                        "top1": top1,
                        "top1_token": backend.token_pieces([top1])[0],
                        "top1_changed": top1_changed,
                        "text_changed": text_changed,
                        "probe_score": p_score,
                        "probe_shift": p_shift,
                    }
                )

            clamp_share: float | None = None
            if mode == "clamp" and s != 0.0 and active_layers:
                rows_read, rows_hit = backend.clamp_stats()
                clamp_share = float(rows_hit / rows_read) if rows_read else None

            # Side-effect meter on neutral prompts
            neutral_rows: list[dict[str, Any]] = []
            neutral_kls: list[float] = []
            neutral_flips: list[float] = []
            neutral_shifts: list[float] = []

            for prompt, toks, base_l, base_t1, base_ps in zip(
                eff_neutral,
                tok_neutral,
                baseline_neutral_logits,
                baseline_neutral_top1,
                baseline_neutral_probe,
            ):
                fwd = backend.forward(toks, points=fwd_points, at="last", return_logits=True)
                if fwd.logits is None:
                    raise RuntimeError("backend.forward did not return logits")
                kl = _kl_logits(base_l, fwd.logits)
                top1 = int(np.argmax(fwd.logits))
                top1_changed = bool(top1 != base_t1)

                n_ps: float | None = None
                n_shift: float | None = None
                if probe_reader is not None and eff_read_layer is not None and base_ps is not None:
                    n_ps = _score_probe(probe_reader, fwd.resid, eff_read_layer)
                    n_shift = float(n_ps - base_ps)
                    neutral_shifts.append(n_shift)

                neutral_kls.append(kl)
                neutral_flips.append(1.0 if top1_changed else 0.0)
                neutral_rows.append(
                    {
                        "prompt": prompt,
                        "kl_from_base": kl,
                        "top1": top1,
                        "top1_token": backend.token_pieces([top1])[0],
                        "top1_changed": top1_changed,
                        "probe_score": n_ps,
                        "probe_shift": n_shift,
                    }
                )

            if eff_neutral:
                n_mean_kl: float | None = _mean_safe(neutral_kls)
                n_max_kl: float | None = _max_safe(neutral_kls)
                n_flip_rate: float | None = float(np.mean(neutral_flips))
                n_probe_shift: float | None = _mean_safe(neutral_shifts) if neutral_shifts else None
            else:
                n_mean_kl = None
                n_max_kl = None
                n_flip_rate = None
                n_probe_shift = None

            se_level = _side_effect_level(n_mean_kl, n_flip_rate)
            if s != 0.0 and se_level == "high":
                warnings.append(
                    f"strength={s:g} induced high side effects on neutral prompts "
                    f"(mean_kl={n_mean_kl:.4f}, top1_flip_rate={n_flip_rate:.2f})"
                )

            t_mean_kl = _mean_safe(target_kls)
            t_flip_rate = float(np.mean(target_flips))
            t_text_chg = float(np.mean(target_text_changes))
            t_probe_score = _mean_safe(target_probe_scores) if target_probe_scores else None
            t_probe_shift = _mean_safe(target_probe_shifts) if target_probe_shifts else None

            if t_probe_shift is not None:
                effect_metric = "probe_shift"
                effect_value = float(t_probe_shift)
            else:
                effect_metric = "text_change_rate"
                effect_value = float(t_text_chg)

            kl_ratio = (
                float(t_mean_kl / (n_mean_kl + 1e-12))
                if (n_mean_kl is not None and np.isfinite(t_mean_kl) and np.isfinite(n_mean_kl))
                else None
            )

            by_strength.append(
                {
                    "strength": s,
                    "prompts": target_rows,
                    "target_effect_metric": effect_metric,
                    "target_effect_value": effect_value,
                    "target_mean_kl": t_mean_kl,
                    "target_max_kl": _max_safe(target_kls),
                    "target_top1_flip_rate": t_flip_rate,
                    "target_text_change_rate": t_text_chg,
                    "target_mean_probe_score": t_probe_score,
                    "target_mean_probe_shift": t_probe_shift,
                    "target_to_neutral_kl_ratio": kl_ratio,
                    "side_effects": {
                        "mean_kl_from_base": n_mean_kl,
                        "max_kl_from_base": n_max_kl,
                        "top1_flip_rate": n_flip_rate,
                        "neutral_probe_shift": n_probe_shift,
                        "side_effect_level": se_level,
                        "prompts": neutral_rows,
                    },
                    "side_effect_level": se_level,
                    **({"clamped_share": clamp_share} if mode == "clamp" else {}),
                }
            )
    finally:
        backend.set_cvec(None)
        if mode == "clamp":
            backend.set_clamp(None)

    nonzero = [row for row in by_strength if row["strength"] != 0.0]
    if nonzero:
        if probe_reader is not None:
            max_row = max(
                nonzero,
                key=lambda r: (
                    abs(r["target_mean_probe_shift"])
                    if r["target_mean_probe_shift"] is not None and np.isfinite(r["target_mean_probe_shift"])
                    else -1.0
                ),
            )
            peak_desc = (
                f"peak target probe shift {max_row['target_mean_probe_shift']:+.4f} "
                f"(target text change {max_row['target_text_change_rate']:.2f}, KL {max_row['target_mean_kl']:.4f})"
                if max_row["target_mean_probe_shift"] is not None
                else f"peak target KL {max_row['target_mean_kl']:.4f}"
            )
        else:
            max_row = max(
                nonzero,
                key=lambda r: (
                    r["target_text_change_rate"],
                    r["target_top1_flip_rate"],
                    r["target_mean_kl"] if np.isfinite(r["target_mean_kl"]) else -1.0,
                ),
            )
            peak_desc = (
                f"peak target text change {max_row['target_text_change_rate']:.2f} "
                f"(top-1 flip {max_row['target_top1_flip_rate']:.2f}, target KL {max_row['target_mean_kl']:.4f})"
            )

        safe_rows = [r for r in nonzero if r["side_effect_level"] in ("minimal", "moderate")]
        if safe_rows:
            strongest_safe = max(safe_rows, key=lambda r: (abs(r["strength"]), r["strength"]))
            safe_note = (
                f"Strongest non-high side-effect strength: {strongest_safe['strength']:g} "
                f"(side effects: {strongest_safe['side_effect_level']})."
            )
        else:
            safe_note = "All non-zero strengths produced high or unchecked neutral side effects."

        n_kl_peak = (max_row.get("side_effects") or {}).get("mean_kl_from_base")
        n_kl_txt = f"{n_kl_peak:.4f}" if n_kl_peak is not None else "n/a"
        verdict = (
            f"Steered {len(prompt_list)} prompt(s) across {len(strength_list)} strength(s) "
            f"(steered layers {active_layers}): {peak_desc} at strength {max_row['strength']:g} "
            f"(neutral KL: {n_kl_txt}, side effects: {max_row['side_effect_level']}). "
            f"{safe_note}"
        )
    else:
        verdict = (
            f"Evaluated baseline only across {len(prompt_list)} prompt(s) "
            f"(no non-zero steering strengths requested)."
        )

    return {
        "kind": "steer",
        "what": "steer",
        "mode": mode,
        "model": info.to_dict(),
        "cvec": {
            **cvec_meta,
            "layer_start": layer_start,
            "layer_end": layer_end,
            "active_layers": active_layers,
            "steered_layers": active_layers,
            "steered_into": steered_into,
            "layer_convention": (
                "clamp: the probe's direction at l_out-l, read and clamped at l_out-l"
                if mode == "clamp"
                else "key l = direction measured at l_out-l (direction.{l+1}); added to l_out-(l+1)"
            ),
            "dropped_layers": dropped_layers,
        },
        "probe_layer": eff_probe_layer,
        "probe_read_layer": eff_read_layer,
        "strengths": strength_list,
        "prompts": prompt_list,
        "neutral_prompts": eff_neutral,
        "baseline": [
            {
                "prompt": b["prompt"],
                "text": b["text"],
                "token_ids": b["token_ids"],
                "top1": b["top1"],
                "probe_score": b["probe_score"],
            }
            for b in baseline_targets
        ],
        "by_strength": by_strength,
        "warnings": warnings,
        "verdict": verdict,
    }
