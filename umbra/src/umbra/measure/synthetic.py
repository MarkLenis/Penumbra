"""General-purpose synthetic v2 ``Run`` generator for unit tests, benchmarks, and tutorials.

Produces neutral records with groups, texts, optional paired designs, binary or multiclass labels,
configurable signal layers (layer 0 defaults to pure noise unless listed), optional pure non-linear
(zero-mean bimodal/quadratic) signals, and optional surface text confounds.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..store.run import Run
from ..store.schema import Record, RunManifest

_NEUTRAL_VOCAB: tuple[str, ...] = (
    "river", "granite", "compass", "lantern", "meadow", "timber", "harbor", "canvas",
    "quartz", "bridge", "canyon", "pebble", "breeze", "cedar", "orchard", "vessel",
    "summit", "valley", "copper", "linen", "anchor", "glacier", "prairie", "willow",
    "marina", "terrace", "cobalt", "amber", "velvet", "beacon", "channel", "horizon",
    "island", "journal", "lattice", "mineral", "nautilus", "observe", "pattern", "quantum",
    "ripple", "sandstone", "thistle", "uplift", "veranda", "whisper", "zenith", "acorn",
)


def _sample_text(rng: np.random.Generator, cls: int, text_confound: float, paired: bool) -> str:
    words = [str(_NEUTRAL_VOCAB[int(i)]) for i in rng.integers(0, len(_NEUTRAL_VOCAB), size=10)]
    if not paired and text_confound > 0.0 and rng.random() < text_confound:
        # Inject class-correlated tokens proportional to text_confound
        tag_id = int(rng.integers(0, 3))
        words.append(f"cue_class{cls}_v{tag_id}")
        words.append(f"marker_class{cls}")
    return " ".join(words)


def _unit_directions(rng: np.random.Generator, n_dirs: int, width: int) -> np.ndarray:
    """Return ``(n_dirs, width)`` approximately orthogonal unit vectors."""
    M = rng.normal(size=(n_dirs, width))
    if n_dirs <= width:
        Q, _ = np.linalg.qr(M.T)
        return Q.T[:n_dirs]
    norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    return M / norms


def make_run(
    n_groups: int = 16,
    per_group: int = 4,
    n_layers: int | None = 8,
    width: int = 32,
    signal: float = 2.5,
    signal_layers: Sequence[int] | None = (4, 5, 6),
    n_classes: int = 2,
    paired: bool = False,
    nonlinear: bool = False,
    text_confound: float = 0.0,
    noise: float = 1.0,
    seed: int = 0,
    name: str = "synthetic",
) -> Run:
    """Generate a synthetic v2 ``Run`` with controllable signal geometry, layers, groups, and controls.

    Parameters
    ----------
    n_groups : int
        Number of distinct groups.
    per_group : int
        Records per group (when ``paired=True``, rounded to ``2 * max(1, per_group // 2)``).
    n_layers : int | None
        Number of layers for a 3D tensor ``(N, L, width)``; pass ``None`` or ``0`` for a 2D ``(N, width)`` tensor.
    width : int
        Feature dimension per layer.
    signal : float
        Effect size of the planted signal (0.0 produces a pure null dataset).
    signal_layers : Sequence[int] | None
        Layer indices carrying the signal (ignored when ``n_layers`` is None/0; layer 0 is pure noise unless listed).
    n_classes : int
        Number of target classes (``>= 2``).
    paired : bool
        If True (requires ``n_classes == 2``), emit matched pairs sharing identical text and base activations.
    nonlinear : bool
        If True, encode a zero-mean bimodal/quadratic signal (linear mean difference is 0 while Quadratic/RBF read strongly).
    text_confound : float
        Probability in ``[0, 1]`` of injecting class-correlated surface tokens (ignored when ``paired=True``).
    noise : float
        Per-feature noise scale.
    seed : int
        Random seed.
    name : str
        Run name stored in the manifest.
    """
    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2, got {n_classes}")
    if paired and n_classes != 2:
        raise ValueError("paired=True requires n_classes == 2")

    rng = np.random.default_rng(seed)
    is_2d = n_layers is None or int(n_layers) <= 0
    L = 1 if is_2d else int(n_layers)
    if is_2d:
        active_layers = {0}
    elif signal_layers is None:
        active_layers = set(range(1, L)) if L > 1 else {0}
    else:
        active_layers = {int(l) for l in signal_layers if 0 <= int(l) < L}

    # Per-layer class directions
    lin_dirs = np.stack([_unit_directions(rng, n_classes, width) for _ in range(L)], axis=0)  # (L, C, D)
    # Per-layer orthogonal bimodal directions for pure non-linear signals
    nl_dirs = np.stack([_unit_directions(rng, max(2, n_classes), width) for _ in range(L)], axis=0)  # (L, K, D)

    records: list[Record] = []
    vectors: list[np.ndarray] = []

    def _make_signal_shift(cls: int) -> np.ndarray:
        shift = np.zeros((L, width), dtype=np.float64)
        if signal == 0.0:
            return shift
        for l_idx in active_layers:
            if nonlinear:
                # Zero-mean bimodal shift along class-specific orthogonal direction(s)
                if n_classes == 2:
                    if cls == 1:
                        sgn = float(rng.choice((-1.0, 1.0)))
                        shift[l_idx] = sgn * signal * nl_dirs[l_idx, 0]
                else:
                    sgn = float(rng.choice((-1.0, 1.0)))
                    shift[l_idx] = sgn * signal * nl_dirs[l_idx, cls]
            else:
                if n_classes == 2:
                    if cls == 1:
                        shift[l_idx] = signal * lin_dirs[l_idx, 0]
                else:
                    shift[l_idx] = signal * lin_dirs[l_idx, cls]
        return shift

    rec_counter = 0
    for gi in range(int(n_groups)):
        group = f"g{gi:03d}"
        group_offset = 0.35 * noise * rng.normal(size=(L, width))

        if paired:
            n_pairs = max(1, int(per_group) // 2)
            for pi in range(n_pairs):
                pair_id = f"{group}:p{pi:02d}"
                shared_text = _sample_text(rng, 0, 0.0, paired=True)
                base_vec = group_offset + 0.7 * noise * rng.normal(size=(L, width))
                for cls in (1, 0):
                    vec = base_vec + _make_signal_shift(cls) + 0.5 * noise * rng.normal(size=(L, width))
                    records.append(
                        Record(
                            id=f"{name}:{rec_counter:05d}",
                            group=group,
                            text=shared_text,
                            labels={"target": int(cls)},
                            pair_id=pair_id,
                            n_tokens=len(shared_text.split()),
                        )
                    )
                    vectors.append(vec)
                    rec_counter += 1
        else:
            for ri in range(int(per_group)):
                if per_group >= n_classes:
                    cls = ri % n_classes
                else:
                    cls = (gi * per_group + ri) % n_classes
                text = _sample_text(rng, cls, text_confound, paired=False)
                vec = group_offset + _make_signal_shift(cls) + noise * rng.normal(size=(L, width))
                records.append(
                    Record(
                        id=f"{name}:{rec_counter:05d}",
                        group=group,
                        text=text,
                        labels={"target": int(cls)},
                        pair_id=None,
                        n_tokens=len(text.split()),
                    )
                )
                vectors.append(vec)
                rec_counter += 1

    arr = np.stack(vectors, axis=0).astype(np.float32)
    if is_2d:
        arr = arr[:, 0, :]

    manifest = RunManifest(
        run=name,
        source="synthetic",
        primary="resid.last",
        extra={
            "signal": float(signal),
            "n_classes": int(n_classes),
            "paired": bool(paired),
            "nonlinear": bool(nonlinear),
            "seed": int(seed),
        },
    )
    return Run(records=records, tensors={"resid.last": arr}, manifest=manifest)
