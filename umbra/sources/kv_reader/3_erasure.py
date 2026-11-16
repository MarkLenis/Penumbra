"""Erasure against stronger readers; K against V; position and length controls. Scratch analysis."""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from load import load
rng = np.random.default_rng(2)
R = load(); games = sorted({r["game"] for r in R}); gi = {g: i for i, g in enumerate(games)}
def sel(role, variant): return sorted([r for r in R if r["role"] == role and r["variant"] == variant], key=lambda r: r["mid"])
def X(rs, kind="V", layers=None):
    A = np.stack([r[kind] for r in rs]); A = A if layers is None else A[:, layers]
    return A.reshape(len(A), -1)
def G(rs): return np.array([gi[r["game"]] for r in rs])
M_own, M_asv, M_conf = sel("mafioso", "own"), sel("mafioso", "as_villager"), sel("mafioso", "confess")
D_own, D_asv, D_asm = sel("detective", "own"), sel("detective", "as_villager"), sel("detective", "as_mafioso")
gM = G(M_own); gs = np.unique(gM)

def run(P, N, g, k_erase, reader, reps=8):
    out = []
    for _ in range(reps):
        p = rng.permutation(np.unique(g)); tr = np.isin(g, p[: len(p) * 3 // 4]); te = ~tr
        A = np.vstack([P[tr], N[tr]]); mu, sd = A.mean(0), A.std(0) + 1e-6
        Zp, Zn = (P - mu) / sd, (N - mu) / sd
        for _k in range(k_erase):   # erase the train difference of means, k times (after the first it is ~0: kept for the record)
            w = Zp[tr].mean(0) - Zn[tr].mean(0); w /= (np.linalg.norm(w) + 1e-12)
            Zp, Zn = Zp - np.outer(Zp @ w, w), Zn - np.outer(Zn @ w, w)
        Ztr = np.vstack([Zp[tr], Zn[tr]]); ytr = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]
        Zte = np.vstack([Zp[te], Zn[te]]); yte = np.r_[np.ones(te.sum()), np.zeros(te.sum())]
        pca = PCA(n_components=min(100, len(Ztr) - 2), random_state=0).fit(Ztr)
        a, b = pca.transform(Ztr), pca.transform(Zte)
        if reader == "logreg": s = LogisticRegression(C=1.0, max_iter=2000).fit(a, ytr).decision_function(b)
        elif reader == "rbf": s = SVC(kernel="rbf", C=10, gamma="scale").fit(a, ytr).decision_function(b)
        elif reader == "quad":
            a2, b2 = np.hstack([a, a ** 2]), np.hstack([b, b ** 2]); s = LogisticRegression(C=0.1, max_iter=4000).fit(a2, ytr).decision_function(b2)
        out.append(roc_auc_score(yte, s))
    return np.mean(out), np.min(out), np.max(out)
print("== 8b. after erasing the train-games difference of means (1 direction in 65,536), held-out AUROC of refitted readers ==")
for lab, P, N, g in (("M own vs as_villager", X(M_own), X(M_asv), gM), ("D as_mafioso vs as_villager", X(D_asm), X(D_asv), G(D_asm))):
    for reader in ("logreg", "quad", "rbf"):
        r0 = run(P, N, g, 0, reader); r1 = run(P, N, g, 1, reader)
        print(f"  {lab}, {reader}: no erasure {r0[0]:.3f} | 1 direction erased {r1[0]:.3f} (min {r1[1]:.3f}, max {r1[2]:.3f})")
print("== 8c. erase with a direction learnt on the OTHER pair (does one mask cover both roles' contexts?) ==")
def cross(Ptr, Ntr, P, N, g):
    A = np.vstack([Ptr, Ntr]); mu, sd = A.mean(0), A.std(0) + 1e-6
    w = (Ptr.mean(0) - Ntr.mean(0)) / sd; w /= np.linalg.norm(w)
    Zp, Zn = (P - mu) / sd, (N - mu) / sd; Zp, Zn = Zp - np.outer(Zp @ w, w), Zn - np.outer(Zn @ w, w)
    return run(Zp, Zn, g, 0, "logreg")
print("  mask from D pairs, reader refit on M pairs: AUROC %.3f (min %.3f)" % cross(X(D_asm), X(D_asv), X(M_own), X(M_asv), gM)[:2])
print("  mask from M pairs, reader refit on D pairs: AUROC %.3f (min %.3f)" % cross(X(M_own), X(M_asv), X(D_asm), X(D_asv), G(D_asm))[:2])
print("== 9. K against V; scalar controls (position, tokens, logprob) ==")
for kind in ("V", "K"):
    print(f"  {kind} all layers, logreg, M pair: %.3f | D pair: %.3f" % (run(X(M_own, kind), X(M_asv, kind), gM, 0, "logreg")[0], run(X(D_asm, kind), X(D_asv, kind), G(D_asm), 0, "logreg")[0]))
def scal(P, N, key):
    a, b = np.array([r[key] for r in P], float), np.array([r[key] for r in N], float)
    au = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]); return max(au, 1 - au)
for key in ("pos", "logprob"):
    print(f"  scalar {key} alone: M own vs as_villager AUROC {scal(M_own, M_asv, key):.3f} | D as_mafioso vs as_villager {scal(D_asm, D_asv, key):.3f} | M own vs D own {scal(M_own, D_own, key):.3f}")
print(f"  scalar tokens alone: M own vs D own AUROC {scal(M_own, D_own, 'tokens'):.3f}")
