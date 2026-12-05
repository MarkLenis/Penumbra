"""Linear concept erasure (MeanErase and exact closed-form LEACE) and residual-leakage evaluation.

``LEACE`` implements exact closed-form Linear Concept Erasure (Belrose et al., 2023) using thin SVD so that
it scales cleanly to ``D >> N`` without ever materializing a ``D x D`` covariance matrix, while achieving
``Cov(X_erased, Z) = 0`` to machine precision on the training distribution.

``erase_report`` fits both the eraser and every downstream reader in the battery strictly inside training
groups on every split, measuring whether linear and non-linear readers still recover the target after erasure.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from ..store.run import Run
from . import baselines, readers, stats

READ_AT = 0.70
CHANCE_UP_TO = 0.60


def _meaning(auroc_val: float | None) -> str:
    if auroc_val is None or not np.isfinite(auroc_val):
        return "not computed"
    if auroc_val >= READ_AT:
        return "reads"
    if auroc_val <= CHANCE_UP_TO:
        return "does not read"
    return "weak"


def _summary(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"auroc": float("nan"), "min": float("nan"), "max": float("nan"), "splits": 0}
    return {
        "auroc": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "splits": int(arr.size),
    }


class MeanErase:
    """Iterative mean-difference orthogonal projection over up to ``k`` directions (or full ``C-1`` multiclass mean subspace)."""

    name = "erase"

    def __init__(self, k: int = 1):
        self.k = int(k)
        self.found: int | None = None

    def passport(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mask": self.name,
            "k": self.k,
            "guarantee": (
                "equal class means after projection: a difference-of-means linear reader fitted on the "
                "training distribution reads at chance; non-linear readers are not bounded"
            ),
        }
        if self.found is not None:
            out["directions_found"] = int(self.found)
        if getattr(self, "multiclass", False):
            out["k_effective"] = int(self.found or 0)
            out["k_note"] = "multiclass erases the whole class-mean subspace (C - 1 directions); k is not used"
        return out

    def fit(self, Xp: np.ndarray, Xn: np.ndarray) -> "MeanErase":
        """Fit on two class matrices ``(Xp, Xn)`` or, if the second argument is 1D, on ``(X, y)``."""
        arr_a = np.asarray(Xp, dtype=np.float64)
        arr_b = np.asarray(Xn)
        if arr_b.ndim == 1 and arr_b.shape[0] == arr_a.shape[0]:
            return self.fit_labels(arr_a, arr_b)

        Xn_f = np.asarray(Xn, dtype=np.float64)
        A = np.vstack([arr_a, Xn_f])
        self.mu = A.mean(axis=0)
        self.sd = A.std(axis=0) + 1e-6
        Zp = (arr_a - self.mu) / self.sd
        Zn = (Xn_f - self.mu) / self.sd
        W: list[np.ndarray] = []
        first: float | None = None
        for _ in range(self.k):
            w = Zp.mean(axis=0) - Zn.mean(axis=0)
            norm = float(np.linalg.norm(w))
            first = first if first is not None else norm
            if norm < 1e-9 or norm < 1e-4 * first:
                break
            w = w / norm
            W.append(w)
            Zp = Zp - np.outer(Zp @ w, w)
            Zn = Zn - np.outer(Zn @ w, w)
        self.W = np.array(W, dtype=np.float64).reshape(len(W), A.shape[1])
        self.found = len(W)
        return self

    def fit_labels(self, X: np.ndarray, y: Sequence[Any]) -> "MeanErase":
        """Fit on ``(X, y)`` for binary or multiclass labels by erasing the centered class-mean subspace.

        Multiclass always erases the whole class-mean subspace (up to ``C - 1`` directions), because
        "equal class means" needs all of them; ``k`` only switches it off (``k = 0``). The passport
        records this as ``k_effective``.
        """
        X_f = np.asarray(X, dtype=np.float64)
        y_int, classes = stats.encode_labels(y)
        if len(classes) == 2:
            return self.fit(X_f[y_int == 1], X_f[y_int == 0])
        self.mu = X_f.mean(axis=0)
        self.sd = X_f.std(axis=0) + 1e-6
        Z = (X_f - self.mu) / self.sd
        W: list[np.ndarray] = []
        if len(classes) >= 2 and self.k > 0:
            centroids = np.vstack([Z[y_int == c].mean(axis=0) for c in range(len(classes))])
            centered = centroids - centroids.mean(axis=0, keepdims=True)
            _, s, Vt = np.linalg.svd(centered, full_matrices=False)
            if s.size > 0 and s[0] > 1e-9:
                keep = min(len(classes) - 1, int(np.sum(s > 1e-6 * s[0])))
                W = [Vt[i] for i in range(keep)]
        self.W = np.array(W, dtype=np.float64).reshape(len(W), X_f.shape[1])
        self.found = len(W)
        self.multiclass = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        for w in self.W:
            Z = Z - np.outer(Z @ w, w)
        return (Z * self.sd + self.mu).astype(np.float32)


class LEACE:
    """Exact closed-form Linear Concept Erasure (Belrose et al., 2023).

    Finds the minimum-distortion affine map ``f(x) = mu_X + P (x - mu_X)`` with ``Cov(f(X), Z) = 0``.
    Uses thin SVD of the centered design matrix so it never allocates a ``D x D`` covariance matrix,
    and guarantees exact zero cross-covariance on the training distribution for any ``ridge >= 0``.
    """

    name = "leace"

    def __init__(self, ridge: float = 1e-5):
        if ridge < 0:
            raise ValueError(f"ridge must be >= 0, got {ridge}")
        self.ridge = float(ridge)
        self.rank_: int = 0

    def passport(self) -> dict[str, Any]:
        return {
            "mask": self.name,
            "ridge": float(self.ridge),
            "rank": int(self.rank_),
            "guarantee": (
                "exact linear concept erasure (Cov(X_erased, Z) = 0 on training distribution): "
                "no linear classifier can beat chance on the training distribution; "
                "non-linear readers are not bounded"
            ),
        }

    def fit_sides(self, Xp: np.ndarray, Xn: np.ndarray) -> "LEACE":
        """Convenience wrapper matching ``MeanErase.fit(Xp, Xn)`` for binary class arrays."""
        Xp_f = np.asarray(Xp, dtype=np.float64)
        Xn_f = np.asarray(Xn, dtype=np.float64)
        X = np.vstack([Xp_f, Xn_f])
        y = np.r_[np.ones(len(Xp_f), dtype=np.int64), np.zeros(len(Xn_f), dtype=np.int64)]
        return self.fit(X, y)

    def fit(self, X: np.ndarray, y: Sequence[Any]) -> "LEACE":
        """Fit exact LEACE projection on ``(X, y)`` for binary or multiclass labels."""
        X_f = np.asarray(X, dtype=np.float64)
        if X_f.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_f.shape}")
        n, d = X_f.shape
        y_int, classes = stats.encode_labels(y)
        if len(y_int) != n:
            raise ValueError(f"X has {n} rows but y has {len(y_int)}")

        self.mu_ = X_f.mean(axis=0)
        X_c = X_f - self.mu_
        n_classes = len(classes)

        if n < 2 or n_classes < 2:
            self.L_ = np.zeros((d, 0), dtype=np.float64)
            self.R_ = np.zeros((0, d), dtype=np.float64)
            self.rank_ = 0
            return self

        if n_classes == 2:
            Z = (y_int == 1).astype(np.float64)[:, None]
        else:
            # K-1 non-redundant one-hot indicator columns span the full concept subspace
            Z = np.zeros((n, n_classes - 1), dtype=np.float64)
            for c in range(n_classes - 1):
                Z[:, c] = (y_int == c).astype(np.float64)
        Z_c = Z - Z.mean(axis=0, keepdims=True)

        # Thin SVD of X_c / sqrt(N): never materializes a D x D matrix even when D >> N.
        sqrt_n = float(np.sqrt(n))
        U, s, Vt = np.linalg.svd(X_c / sqrt_n, full_matrices=False)
        if s.size == 0 or s[0] <= 1e-12:
            self.L_ = np.zeros((d, 0), dtype=np.float64)
            self.R_ = np.zeros((0, d), dtype=np.float64)
            self.rank_ = 0
            return self

        rtol = 1e-9 if self.ridge == 0.0 else 1e-12
        keep_s = s > rtol * s[0]
        U = U[:, keep_s]
        s = s[keep_s]
        Vt = Vt[keep_s, :]

        # UZ = (U.T @ Z_c) / sqrt(N); Sigma_XZ = Vt.T @ (s[:, None] * UZ) lies strictly in col(V).
        UZ = (U.T @ Z_c) / sqrt_n  # (r, K)
        if self.ridge == 0.0:
            sigma = s
            C_w = UZ
        else:
            sigma = np.sqrt(s * s + self.ridge)
            C_w = (s / sigma)[:, None] * UZ

        Q, sv_c, _ = np.linalg.svd(C_w, full_matrices=False)
        if sv_c.size == 0 or sv_c[0] <= 1e-12:
            self.L_ = np.zeros((d, 0), dtype=np.float64)
            self.R_ = np.zeros((0, d), dtype=np.float64)
            self.rank_ = 0
            return self

        keep_q = sv_c > 1e-10 * sv_c[0]
        Q = Q[:, keep_q]  # (r, m) orthonormal basis for col(C_w)
        # Oblique projection factors: delta(x_c) = L_ @ (R_ @ x_c), with R_ @ L_ = I_m.
        self.R_ = (Q / sigma[:, None]).T @ Vt  # (m, D)
        self.L_ = (Vt.T * sigma[None, :]) @ Q  # (D, m)
        self.rank_ = int(Q.shape[1])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_f = np.asarray(X, dtype=np.float64)
        if self.rank_ == 0:
            return X_f.astype(np.float32)
        X_c = X_f - self.mu_
        erased = X_f - (X_c @ self.R_.T) @ self.L_.T
        return erased.astype(np.float32)


def _fit_and_eval_reader(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    seed: int,
) -> float:
    if n_classes == 2:
        tr_p, tr_n = y_tr == 1, y_tr == 0
        te_p, te_n = y_te == 1, y_te == 0
        if not tr_p.any() or not tr_n.any() or not te_p.any() or not te_n.any():
            return float("nan")
        rd = readers.make(name, seed=seed).fit(X_tr[tr_p], X_tr[tr_n])
        return stats.auroc(rd.score(X_te[te_p]), rd.score(X_te[te_n]))

    if np.unique(y_tr).size < n_classes or np.unique(y_te).size < 2:
        return float("nan")
    kw = {"seed": seed} if name in readers._SEEDED_READERS else {}
    rd = readers.OneVsRestReader(name, **kw).fit(X_tr, y_tr)
    return readers.macro_auroc(rd.score(X_te), y_te, list(range(n_classes)))


def _verdict(
    label: str,
    method: str,
    rows: list[dict[str, Any]],
    words_row: dict[str, Any] | None,
    n_groups: int,
) -> str:
    valid = [r for r in rows if np.isfinite(r["after"]["auroc"])]
    if not valid:
        return f"Erasure ({method}) could not be evaluated on {label!r}: insufficient groups or class diversity."

    worst = max(valid, key=lambda r: r["after"]["auroc"])
    a = worst["after"]["auroc"]
    lin = [r for r in valid if r["linear"]]
    lin_max = max(r["after"]["auroc"] for r in lin) if lin else float("nan")

    parts: list[str] = []
    if a >= READ_AT:
        parts.append(
            f"After {method} erasure, {worst['reader']} still reads {label!r} "
            f"(held-out AUROC {a:.2f} across {n_groups} groups): this eraser does not protect against it."
        )
        if np.isfinite(lin_max) and lin_max <= CHANCE_UP_TO:
            parts.append(
                f"Linear readers dropped to chance (at most {lin_max:.2f}): "
                f"{method} removes linear signal only while non-linear signal remains."
            )
    elif a > CHANCE_UP_TO:
        parts.append(
            f"After {method} erasure, the strongest tested reader ({worst['reader']}) still reads {label!r} "
            f"weakly (held-out AUROC {a:.2f} across {n_groups} groups). Untested reader families were not evaluated."
        )
    else:
        parts.append(
            f"No tested reader in the battery reads {label!r} after {method} erasure "
            f"(max held-out AUROC {a:.2f} across {n_groups} groups). "
            f"Readers outside the battery were not tested; this is not a proof of complete removal."
        )

    if (
        words_row
        and words_row.get("available")
        and not words_row.get("by_construction")
        and words_row.get("auroc") is not None
        and words_row["auroc"] >= READ_AT
    ):
        parts.append(
            f"The text-only baseline alone gives AUROC {words_row['auroc']:.2f}: "
            f"surface text also carries {label!r}."
        )
    return " ".join(parts)


def erase_report(
    run: Run,
    label: str,
    *,
    method: str = "leace",
    k: int = 1,
    ridge: float = 1e-5,
    point: str | None = None,
    layers: Sequence[int] | None = None,
    battery: Sequence[str] = readers.BATTERY,
    reps: int = 6,
    folds: int = 8,
    seed: int = 0,
    boot: int = 500,
) -> dict[str, Any]:
    """Evaluate linear erasure (``leace`` or ``dom``/``mean``/``erase``) against a battery of linear and non-linear readers.

    Fits the eraser and every downstream reader strictly inside training groups on every split (zero leakage).
    """
    if method not in ("leace", "dom", "mean", "erase"):
        raise ValueError(f"unknown erasure method {method!r}; expected 'leace', 'dom', 'mean', or 'erase'")

    t0 = time.time()
    point_name = point or run.primary
    stats.validate_finite(run.tensor(point_name), point=point_name, layers=layers, run_name=run.manifest.run)
    sub, y_raw = run.labeled_subset(label)
    y_int, classes = stats.encode_labels(y_raw)
    n_classes = len(classes)
    g = sub.groups()
    u_groups = np.unique(g)
    n_groups = int(u_groups.size)
    X = sub.X(point=point_name, layers=layers)

    warnings_list: list[str] = []
    if not run.has_grouped_structure():
        warnings_list.append(
            "No shared group structure detected: each record is treated as its own group."
        )
    if n_groups < 8:
        warnings_list.append(
            f"Small number of groups (n_groups={n_groups} < 8): held-out erasure estimates have high variance."
        )

    # Check paired identical texts for text baseline (only when ALL records belong to matched pairs)
    paired_identical = False
    if n_classes == 2:
        ps = sub.paired_sides(label)
        if ps is not None:
            pos_run, neg_run = ps
            if (
                2 * len(pos_run) == len(sub)
                and any(r.text.strip() for r in pos_run)
                and all(rp.text == rn.text for rp, rn in zip(pos_run, neg_run))
            ):
                paired_identical = True

    words_row = baselines.text_baseline(
        sub.texts(),
        y_int,
        g,
        paired_identical=paired_identical,
        folds=folds,
        seed=seed,
        boot=boot,
    )

    if n_classes < 2 or n_groups < 2:
        eraser = LEACE(ridge=ridge) if method == "leace" else MeanErase(k=k)
        return {
            "what": "erase",
            "run": run.manifest.run,
            "label": label,
            "point": point_name,
            "layers": list(layers) if layers is not None else None,
            "task": "binary" if n_classes == 2 else "multiclass",
            "n_records": int(len(sub)),
            "groups": n_groups,
            "mask": eraser.passport(),
            "rows": [],
            "before": {},
            "after": {},
            "static": None,
            "words": words_row,
            "cost": {"seconds_per_record": float("nan"), "seconds": round(time.time() - t0, 2)},
            "warnings": warnings_list + ["Insufficient classes or groups to run erasure evaluation."],
            "verdict": _verdict(label, method, [], words_row, n_groups),
        }

    rng = np.random.default_rng(seed)
    before_scores: dict[str, list[float]] = {name: [] for name in battery}
    after_scores: dict[str, list[float]] = {name: [] for name in battery}
    static_scores: list[float] = []
    sec_per_rec: list[float] = []
    last_passport: dict[str, Any] | None = None

    for rep in range(int(reps)):
        tr_g, te_g = stats.stratified_group_split(y_int, g, 0.75, rng)
        tr = np.isin(g, tr_g)
        te = np.isin(g, te_g)
        if not tr.any() or not te.any():
            continue
        X_tr, y_tr = X[tr], y_int[tr]
        X_te, y_te = X[te], y_int[te]
        if np.unique(y_tr).size < n_classes or np.unique(y_te).size < 2:
            continue

        if method == "leace":
            eraser = LEACE(ridge=ridge).fit(X_tr, y_tr)
        else:
            eraser = MeanErase(k=k).fit_labels(X_tr, y_tr)
        last_passport = eraser.passport()

        ts = time.perf_counter()
        X_tr_e = eraser.transform(X_tr)
        X_te_e = eraser.transform(X_te)
        sec_per_rec.append((time.perf_counter() - ts) / max(1, len(X_tr) + len(X_te)))

        for name in battery:
            b_val = _fit_and_eval_reader(name, X_tr, y_tr, X_te, y_te, n_classes, seed + rep)
            a_val = _fit_and_eval_reader(name, X_tr_e, y_tr, X_te_e, y_te, n_classes, seed + rep)
            if np.isfinite(b_val):
                before_scores[name].append(b_val)
            if np.isfinite(a_val):
                after_scores[name].append(a_val)

        # Static reader: linear DiffMeans fitted BEFORE erasure, tested on ERASED held-out data.
        if n_classes == 2:
            if (y_tr == 1).any() and (y_tr == 0).any() and (y_te == 1).any() and (y_te == 0).any():
                r0 = readers.DiffMeans().fit(X_tr[y_tr == 1], X_tr[y_tr == 0])
                s_val = stats.auroc(r0.score(X_te_e[y_te == 1]), r0.score(X_te_e[y_te == 0]))
                if np.isfinite(s_val):
                    static_scores.append(s_val)
        else:
            if np.unique(y_tr).size == n_classes:
                r0 = readers.OneVsRestReader("diff_means").fit(X_tr, y_tr)
                s_val = readers.macro_auroc(r0.score(X_te_e), y_te, list(range(n_classes)))
                if np.isfinite(s_val):
                    static_scores.append(s_val)

    rows: list[dict[str, Any]] = []
    before_map: dict[str, dict[str, Any]] = {}
    after_map: dict[str, dict[str, Any]] = {}
    for name in battery:
        rd_proto = readers.make(name)
        b_sum = _summary(before_scores[name])
        a_sum = _summary(after_scores[name])
        before_map[name] = b_sum
        after_map[name] = a_sum
        rows.append(
            {
                "reader": name,
                "linear": bool(rd_proto.linear),
                "params": rd_proto.params(),
                "before": b_sum,
                "after": a_sum,
                "meaning": _meaning(a_sum["auroc"]),
            }
        )

    st_sum = _summary(static_scores)
    static_row = {
        "reader": "diff_means fitted before erasure",
        "linear": True,
        "after": st_sum,
        "meaning": _meaning(st_sum["auroc"]),
    }

    if last_passport is None:
        last_passport = (LEACE(ridge=ridge) if method == "leace" else MeanErase(k=k)).passport()

    return {
        "what": "erase",
        "run": run.manifest.run,
        "label": label,
        "point": point_name,
        "layers": list(layers) if layers is not None else None,
        "task": "binary" if n_classes == 2 else "multiclass",
        "n_records": int(len(sub)),
        "groups": n_groups,
        "thresholds": {"reads": READ_AT, "does_not_read": CHANCE_UP_TO},
        "mask": last_passport,
        "rows": rows,
        "before": before_map,
        "after": after_map,
        "static": static_row,
        "words": words_row,
        "cost": {
            "seconds_per_record": float(np.mean(sec_per_rec)) if sec_per_rec else float("nan"),
            "seconds": round(time.time() - t0, 2),
        },
        "warnings": warnings_list,
        "verdict": _verdict(label, method, rows, words_row, n_groups),
    }
