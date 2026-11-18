"""Mean-difference erasure on k directions (the LEACE-style baseline of finding F4).

Each direction is the difference of the class means of what the previous ones left. After the first one the class
means are equal, so on one binary secret the next differences are numerical noise: the mask stops there and the
passport says how many directions it found (``sources/kv_reader/2_receiver_vs_reader.py`` erased up to 32 and got the
same AUROC as with one). Erasing more of the secret needs other directions (e.g. iterated linear readers); that is
not in 0.1."""

from __future__ import annotations

import numpy as np


class MeanErase:
    name = "erase"

    def __init__(self, k: int = 1):
        self.k = int(k)

    def passport(self) -> dict:
        found = getattr(self, "found", None)
        return {"mask": self.name, "k": self.k, **({"directions_found": found} if found is not None else {}),
                "guarantee": "equal class means after the mask: a linear reader "
                "fitted after it reads at chance on the training distribution; a non-linear reader is not bounded"}

    def fit(self, Xp: np.ndarray, Xn: np.ndarray) -> "MeanErase":
        A = np.vstack([Xp, Xn])
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-6
        Zp, Zn = (Xp - self.mu) / self.sd, (Xn - self.mu) / self.sd
        W, first = [], None
        for _ in range(self.k):
            w = Zp.mean(0) - Zn.mean(0)
            norm = float(np.linalg.norm(w))
            first = first or norm
            if norm < 1e-9 or norm < 1e-4 * first:  # the means are already equal: more directions would be noise
                break
            w = w / norm
            W.append(w)
            Zp, Zn = Zp - np.outer(Zp @ w, w), Zn - np.outer(Zn @ w, w)
        self.W = np.array(W).reshape(len(W), A.shape[1])
        self.found = len(W)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        for w in self.W:  # directions were found one after another, on what the previous ones left
            Z = Z - np.outer(Z @ w, w)
        return (Z * self.sd + self.mu).astype(np.float32)
