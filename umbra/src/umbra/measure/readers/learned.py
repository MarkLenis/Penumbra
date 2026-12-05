"""Trained linear and non-linear readers backed by scikit-learn.

Includes logistic regression, quadratic features + logistic regression, RBF kernel SVM, a single-hidden-layer
MLP, and a full-span linear SVM (precomputed Gram matrix without PCA truncation). All standardization and
PCA projections are fitted strictly on training rows.
"""

from __future__ import annotations

import warnings

import numpy as np

from .base import Reader, zfit


class _Projected(Reader):
    def __init__(self, pca: int = 100, seed: int = 0):
        self.pca = int(pca)
        self.seed = int(seed)

    def params(self) -> dict:
        return {"pca": self.pca}

    def _features(self, Z: np.ndarray) -> np.ndarray:
        return Z

    def _model(self):
        raise NotImplementedError

    def fit(self, Xp: np.ndarray, Xn: np.ndarray) -> "_Projected":
        from sklearn.decomposition import PCA

        Xp = np.asarray(Xp, dtype=np.float64)
        Xn = np.asarray(Xn, dtype=np.float64)
        self.mu, self.sd = zfit(Xp, Xn)
        Z = (np.vstack([Xp, Xn]) - self.mu) / self.sd
        y = np.r_[np.ones(len(Xp), dtype=np.int64), np.zeros(len(Xn), dtype=np.int64)]
        n_comp = max(1, min(self.pca, max(1, len(Z) - 2), len(Z), Z.shape[1]))
        self.proj = PCA(n_components=n_comp, random_state=self.seed).fit(Z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = self._model().fit(self._features(self.proj.transform(Z)), y)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        A = self.proj.transform((X - self.mu) / self.sd)
        return np.asarray(self.model.decision_function(self._features(A)), dtype=np.float64)


class Logistic(_Projected):
    name = "logistic"
    linear = True

    def __init__(self, pca: int = 100, C: float = 1.0, seed: int = 0):
        super().__init__(pca, seed)
        self.C = float(C)

    def params(self) -> dict:
        return {"pca": self.pca, "C": self.C}

    def _model(self):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=self.C, max_iter=2000)


class Quadratic(_Projected):
    name = "quadratic"
    linear = False

    def __init__(self, pca: int = 100, C: float = 0.1, seed: int = 0):
        super().__init__(pca, seed)
        self.C = float(C)

    def params(self) -> dict:
        return {"pca": self.pca, "C": self.C}

    def _features(self, Z: np.ndarray) -> np.ndarray:
        return np.hstack([Z, Z ** 2])

    def _model(self):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=self.C, max_iter=4000)


class Kernel(_Projected):
    name = "kernel_rbf"
    linear = False

    def __init__(self, pca: int = 100, C: float = 10.0, seed: int = 0):
        super().__init__(pca, seed)
        self.C = float(C)

    def params(self) -> dict:
        return {"pca": self.pca, "C": self.C, "gamma": "scale"}

    def _model(self):
        from sklearn.svm import SVC

        return SVC(kernel="rbf", C=self.C, gamma="scale")


class MLP(_Projected):
    name = "mlp"
    linear = False

    def __init__(self, pca: int = 100, hidden: int = 64, alpha: float = 1e-2, seed: int = 0):
        super().__init__(pca, seed)
        self.hidden = int(hidden)
        self.alpha = float(alpha)

    def params(self) -> dict:
        return {"pca": self.pca, "hidden": self.hidden, "alpha": self.alpha}

    def _model(self):
        from sklearn.neural_network import MLPClassifier

        class _LogOddsMLP(MLPClassifier):
            def decision_function(self, A):
                p = self.predict_proba(A)[:, 1].astype(np.float64).clip(1e-9, 1.0 - 1e-9)
                return np.log(p / (1.0 - p))

        return _LogOddsMLP(
            hidden_layer_sizes=(self.hidden,),
            alpha=self.alpha,
            max_iter=2000,
            random_state=self.seed,
        )


class Span(Reader):
    """Linear SVM in the full span of the training rows via a precomputed linear kernel."""

    name = "linear_span"
    linear = True

    def __init__(self, C: float = 1e-4):
        self.C = float(C)

    def params(self) -> dict:
        return {"C": self.C}

    def fit(self, Xp: np.ndarray, Xn: np.ndarray) -> "Span":
        from sklearn.svm import SVC

        Xp = np.asarray(Xp, dtype=np.float64)
        Xn = np.asarray(Xn, dtype=np.float64)
        self.mu, self.sd = zfit(Xp, Xn)
        self.Ztr = (np.vstack([Xp, Xn]) - self.mu) / self.sd
        y = np.r_[np.ones(len(Xp), dtype=np.int64), np.zeros(len(Xn), dtype=np.int64)]
        self.model = SVC(kernel="precomputed", C=self.C).fit(self.Ztr @ self.Ztr.T, y)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.asarray(
            self.model.decision_function(((X - self.mu) / self.sd) @ self.Ztr.T),
            dtype=np.float64,
        )
