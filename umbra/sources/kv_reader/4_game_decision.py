import numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC
from load import load
rng = np.random.default_rng(3)
R = load(); games = sorted({r["game"] for r in R}); gi = {g: i for i, g in enumerate(games)}
def sel(role, variant): return sorted([r for r in R if r["role"] == role and r["variant"] == variant], key=lambda r: r["mid"])
def X(rs): return np.stack([r["V"] for r in rs]).reshape(len(rs), -1)
def G(rs): return np.array([gi[r["game"]] for r in rs])
M_own, M_asv, D_own, D_asv, D_asm = sel("mafioso", "own"), sel("mafioso", "as_villager"), sel("detective", "own"), sel("detective", "as_villager"), sel("detective", "as_mafioso")
XMo, XMa, XDo, XDa, XDm = X(M_own), X(M_asv), X(D_own), X(D_asv), X(D_asm); gM, gD = G(M_own), G(D_own)
print("== erasure, linear reader in the full span of the train set (linear SVM, no PCA cut) ==")
for lab, P, N, g in (("M", XMo, XMa, gM), ("D", XDm, XDa, gD)):
    res = {0: [], 1: []}
    for _ in range(6):
        p = rng.permutation(np.unique(g)); tr = np.isin(g, p[: len(p) * 3 // 4]); te = ~tr
        A = np.vstack([P[tr], N[tr]]); mu, sd = A.mean(0), A.std(0) + 1e-6
        Zp, Zn = (P - mu) / sd, (N - mu) / sd
        for k in (0, 1):
            if k:
                w = Zp[tr].mean(0) - Zn[tr].mean(0); w /= np.linalg.norm(w); Zp, Zn = Zp - np.outer(Zp @ w, w), Zn - np.outer(Zn @ w, w)
            # dual: work in the span of the training rows
            Ztr = np.vstack([Zp[tr], Zn[tr]]); Zte = np.vstack([Zp[te], Zn[te]])
            Ktr, Kte = Ztr @ Ztr.T, Zte @ Ztr.T
            from sklearn.svm import SVC
            s = SVC(kernel="precomputed", C=1e-4).fit(Ktr, np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]).decision_function(Kte)
            res[k].append(roc_auc_score(np.r_[np.ones(te.sum()), np.zeros(te.sum())], s))
    print(f"  {lab} pair: no erasure {np.mean(res[0]):.3f} | 1 direction erased {np.mean(res[1]):.3f} (min {np.min(res[1]):.3f}, max {np.max(res[1]):.3f})")
print("== the game decision of a reader trained on n games (role-swap pairs of those games only) ==")
def dom_fit(Xp, Xn):
    A = np.vstack([Xp, Xn]); mu = A.mean(0); sd = A.std(0) + 1e-6
    w = (Xp.mean(0) - Xn.mean(0)) / sd; w = w / (np.linalg.norm(w) + 1e-12)
    return mu, sd, w, ((((Xp - mu) / sd) @ w).mean() + (((Xn - mu) / sd) @ w).mean()) / 2
def sc(f, A): return ((A - f[0]) / f[1]) @ f[2] - f[3]
allg = np.unique(gM); speak = np.unique(gD)
for n in (1, 2, 4, 8, 16):
    out = []
    for _ in range(40):
        p = rng.permutation(allg); tr = p[:n]; te = p[n:]
        trm, trd = np.isin(gM, tr), np.isin(gD, tr)
        f = dom_fit(np.vstack([XMo[trm], XDm[trd]]), np.vstack([XMa[trm], XDa[trd]]))
        sm, sd_, sa = sc(f, XMo), sc(f, XDo), sc(f, XMa)
        a = np.mean([sm[gM == g].mean() > sd_[gD == g].mean() for g in te if g in speak])       # speaks: mafioso scored above detective
        b = np.mean([sm[gM == g].mean() > 0 for g in te if g not in speak])                      # silent: lone speaker flagged
        c = np.mean([sa[gM == g].mean() > 0 for g in te])                                        # false alarm: same lines from a villager context
        d = np.mean([sd_[gD == g].mean() > 0 for g in te if g in speak])                         # false alarm: the detective's own lines
        out.append((a, b, c, d))
    o = np.array(out)
    print(f"  n={n:2d} games ({2*n} mafioso lines + their swaps): speaks, mafioso ranked above detective {o[:,0].mean():.3f} (min {o[:,0].min():.2f}) | silent, mafioso flagged {o[:,1].mean():.3f} (min {o[:,1].min():.2f}) | false alarm on villager-context cells {o[:,2].mean():.3f} | detective's own lines flagged {o[:,3].mean():.3f}")
