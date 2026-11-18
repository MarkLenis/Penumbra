"""The words' row: what a reader of the spoken words alone gets on the same lines.

Every report shows it (finding F8: a bag-of-words classifier finds the mafioso in 65 of 66 text games), so that a
clean latent is never mistaken for a hidden secret. On twins the row is 0.5 by construction: both sides have the same
tokens. On the speaker task (which line is the mafioso's) it is a TF-IDF logistic reader with folds by group.
"""

from __future__ import annotations

import numpy as np

from . import stats


def speaker_task(texts_pos, texts_neg, gpos, gneg, folds: int = 8, seed: int = 0, boot: int = 1000) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts = list(texts_pos) + list(texts_neg)
    y = np.r_[np.ones(len(texts_pos)), np.zeros(len(texts_neg))]
    g = np.r_[np.asarray(gpos), np.asarray(gneg)]
    if not len(texts_pos) or not len(texts_neg) or not all(texts):
        return {"auroc": None, "why": "the words of these lines are not in the run"}
    scores = np.zeros(len(texts))
    for te_groups in stats.kfold_groups(g, folds, np.random.default_rng(seed)):
        te = np.isin(g, te_groups)
        if not te.any():  # fewer groups than folds
            continue
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        A = vec.fit_transform([t for t, k in zip(texts, ~te) if k])
        model = LogisticRegression(C=1.0, max_iter=2000).fit(A, y[~te])
        scores[te] = model.decision_function(vec.transform([t for t, k in zip(texts, te) if k]))
    sp, sn = scores[y == 1], scores[y == 0]
    lo, hi = stats.boot_auroc(sp, sn, g[y == 1], g[y == 0], b=boot, seed=seed)
    return {"auroc": stats.auroc(sp, sn), "ci": [lo, hi], "n_pos": len(sp), "n_neg": len(sn),
            "groups": len(np.unique(g)), "reader": "tf-idf logistic, words 1-2-grams", "folds": folds}


TWINS = {"auroc": 0.5, "why": "both sides of a twin pair have the same tokens: the words give 0.50 by construction"}
