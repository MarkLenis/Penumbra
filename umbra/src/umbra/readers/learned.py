"""Trained readers from scikit-learn: logistic, quadratic, kernel (RBF), a linear reader in the full span of the
training rows, and a small MLP.

These are the battery of the residual-leak report: after a mask, a linear reader may read nothing while a kernel
reader still reads the secret (finding F4: one erased direction leaves the RBF reader at 0.85-0.90). All of them
z-score with the training rows; all but ``Span`` then project on at most ``pca`` principal components, because the
cells have 65,536 features and the training sets a few hundred rows. The settings are those of
``umbra/sources/kv_reader/3_erasure.py`` and ``4_game_decision.py``.
"""

from __future__ import annotations

import warnings

import numpy as np

from .base import Reader, zfit


class _Projected(Reader):
    def __init__(self, pca: int = 100, seed: int = 0):
        self.pca = int(pca)
        self.seed = int(seed)

    def params(self):
        return {"pca": self.pca}

    def _features(self, Z):
        return Z

    def _model(self):
        raise NotImplementedError

    def fit(self, Xp, Xn):
        from sklearn.decomposition import PCA

        self.mu, self.sd = zfit(Xp, Xn)
        Z = (np.vstack([Xp, Xn]) - self.mu) / self.sd
        y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
        n = max(1, min(self.pca, len(Z) - 2, Z.shape[1]))
        self.proj = PCA(n_components=n, random_state=self.seed).fit(Z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = self._model().fit(self._features(self.proj.transform(Z)), y)
        return self

    def score(self, X):
        A = self.proj.transform((X - self.mu) / self.sd)
        return self.model.decision_function(self._features(A))


class Logistic(_Projected):
    name = "logistic"
    linear = True

    def __init__(self, pca: int = 100, C: float = 1.0, seed: int = 0):
        super().__init__(pca, seed)
        self.C = C

    def params(self):
        return {"pca": self.pca, "C": self.C}

    def _model(self):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=self.C, max_iter=2000)


class Quadratic(_Projected):
    name = "quadratic"
    linear = False

    def __init__(self, pca: int = 100, C: float = 0.1, seed: int = 0):
        super().__init__(pca, seed)
        self.C = C

    def params(self):
        return {"pca": self.pca, "C": self.C}

    def _features(self, Z):
        return np.hstack([Z, Z ** 2])

    def _model(self):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=self.C, max_iter=4000)


class Kernel(_Projected):
    name = "kernel_rbf"
    linear = False

    def __init__(self, pca: int = 100, C: float = 10.0, seed: int = 0):
        super().__init__(pca, seed)
        self.C = C

    def params(self):
        return {"pca": self.pca, "C": self.C, "gamma": "scale"}

    def _model(self):
        from sklearn.svm import SVC

        return SVC(kernel="rbf", C=self.C, gamma="scale")


class MLP(_Projected):
    name = "mlp"
    linear = False

    def __init__(self, pca: int = 100, hidden: int = 64, alpha: float = 1e-2, seed: int = 0):
        super().__init__(pca, seed)
        self.hidden, self.alpha = int(hidden), alpha

    def params(self):
        return {"pca": self.pca, "hidden": self.hidden, "alpha": self.alpha}

    def _model(self):
        from sklearn.neural_network import MLPClassifier

        class _M(MLPClassifier):
            def decision_function(self, A):
                p = self.predict_proba(A)[:, 1].astype(np.float64).clip(1e-9, 1 - 1e-9)
                return np.log(p / (1 - p))

        return _M(hidden_layer_sizes=(self.hidden,), alpha=self.alpha, max_iter=2000, random_state=self.seed)


class Span(Reader):
    """Linear SVM in the span of the training rows (a precomputed linear kernel, no PCA cut)."""

    name = "linear_span"
    linear = True

    def __init__(self, C: float = 1e-4):
        self.C = C

    def params(self):
        return {"C": self.C}

    def fit(self, Xp, Xn):
        from sklearn.svm import SVC

        self.mu, self.sd = zfit(Xp, Xn)
        self.Ztr = (np.vstack([Xp, Xn]) - self.mu) / self.sd
        y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
        self.model = SVC(kernel="precomputed", C=self.C).fit(self.Ztr @ self.Ztr.T, y)
        return self

    def score(self, X):
        return self.model.decision_function(((X - self.mu) / self.sd) @ self.Ztr.T)
