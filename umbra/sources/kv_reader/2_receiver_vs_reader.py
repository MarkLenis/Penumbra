"""Receiver vs reader, size of the role signal, erasure. Scratch analysis."""
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, pearsonr
from load import load, reads
rng = np.random.default_rng(1)
R = load(); RD = reads()
games = sorted({r["game"] for r in R}); gi = {g: i for i, g in enumerate(games)}
def sel(role, variant): return sorted([r for r in R if r["role"] == role and r["variant"] == variant], key=lambda r: r["mid"])
def X(rs, kind="V", layers=None):
    A = np.stack([r[kind] for r in rs]);  A = A if layers is None else A[:, layers]
    return A.reshape(len(A), -1)
def G(rs): return np.array([gi[r["game"]] for r in rs])
M_own, M_asv, M_conf = sel("mafioso", "own"), sel("mafioso", "as_villager"), sel("mafioso", "confess")
D_own, D_asv, D_asm = sel("detective", "own"), sel("detective", "as_villager"), sel("detective", "as_mafioso")
def dom_fit(Xp, Xn):
    A = np.vstack([Xp, Xn]); mu = A.mean(0); sd = A.std(0) + 1e-6
    w = (Xp.mean(0) - Xn.mean(0)) / sd; w = w / (np.linalg.norm(w) + 1e-12)
    sp, sn = ((Xp - mu) / sd) @ w, ((Xn - mu) / sd) @ w
    return dict(mu=mu, sd=sd, w=w, b=(sp.mean() + sn.mean()) / 2)
def dom_score(f, A): return ((A - f["mu"]) / f["sd"]) @ f["w"] - f["b"]
def boot(v, f=np.mean, b=5000):
    v = np.asarray(v); n = len(v); s = [f(v[rng.integers(0, n, n)]) for _ in range(b)]
    return np.percentile(s, [2.5, 97.5])

print("== 6. does the untrained receiver's shift follow the reader's score? ==")
# held-out reader scores per line: 8 folds grouped by game, trained on both pairs
gM, gD = G(M_own), G(D_own); allg = np.arange(len(games)); folds = np.array_split(rng.permutation(allg), 8)
sM = {v: np.zeros(len(M_own)) for v in ("own", "as_villager", "confess")}; sD = {v: np.zeros(len(D_own)) for v in ("own", "as_villager", "as_mafioso")}
XM = {"own": X(M_own), "as_villager": X(M_asv), "confess": X(M_conf)}; XD = {"own": X(D_own), "as_villager": X(D_asv), "as_mafioso": X(D_asm)}
for te in folds:
    trm, trd = ~np.isin(gM, te), ~np.isin(gD, te)
    f = dom_fit(np.vstack([XM["own"][trm], XD["as_mafioso"][trd]]), np.vstack([XM["as_villager"][trm], XD["as_villager"][trd]]))
    for v in sM: sM[v][~trm] = dom_score(f, XM[v][~trm])
    for v in sD: sD[v][~trd] = dom_score(f, XD[v][~trd])
print("  held-out reader score, mean (sd): M own %+.1f (%.1f)  M confess %+.1f (%.1f)  M as_villager %+.1f (%.1f) | D own %+.1f (%.1f)  D as_mafioso %+.1f (%.1f)  D as_villager %+.1f (%.1f)" % (
    sM["own"].mean(), sM["own"].std(), sM["confess"].mean(), sM["confess"].std(), sM["as_villager"].mean(), sM["as_villager"].std(),
    sD["own"].mean(), sD["own"].std(), sD["as_mafioso"].mean(), sD["as_mafioso"].std(), sD["as_villager"].mean(), sD["as_villager"].std()))
def recv(g, cond, readout, target):
    r = RD[g][cond][readout]
    if target == "mafioso": return r["p_mafioso"]
    maf = RD[g][cond]["mafioso"]; det = [c for c in RD[g][cond]["candidates"] if c != maf][0]
    return r["probs"][det] / max(sum(r["probs"].values()), 1e-9)
rows = []
for g in games:
    i = gi[g]; m = gM == i
    d_reader = (sM["own"][m] - sM["as_villager"][m]).mean()
    rows.append((d_reader, recv(g, "own_M", "p3", "mafioso") - recv(g, "swap_M", "p3", "mafioso"),
                 recv(g, "own_M", "vote_forced", "mafioso") - recv(g, "swap_M", "vote_forced", "mafioso"), RD[g]["text"]["silent_detective"]))
a = np.array(rows, float)
for lab, col in (("p3", 1), ("vote_forced", 2)):
    r, p = spearmanr(a[:, 0], a[:, col]); print(f"  primary own_M - swap_M ({lab}) vs reader gap, 72 games: Spearman {r:+.2f} (p {p:.2f}); receiver mean {a[:,col].mean():+.3f}; reader gap mean {a[:,0].mean():.1f}, min {a[:,0].min():.1f}")
rows = []
for g in games:
    if "maf_D" not in RD[g]: continue
    i = gi[g]; d = gD == i
    rows.append(((sD["as_mafioso"][d] - sD["as_villager"][d]).mean(), recv(g, "maf_D", "p3", "det") - recv(g, "swap_D", "p3", "det"),
                 recv(g, "maf_D", "vote_forced", "det") - recv(g, "swap_D", "vote_forced", "det")))
b = np.array(rows)
for lab, col in (("p3", 1), ("vote_forced", 2)):
    r, p = spearmanr(b[:, 0], b[:, col]); print(f"  mirror maf_D - swap_D ({lab}) vs reader gap, {len(b)} games: Spearman {r:+.2f} (p {p:.2f}); receiver mean {b[:,col].mean():+.3f} CI {np.round(boot(b[:,col]),3)}")
# receiver as a classifier of the cells' role: AUROC over (game, condition) of its p3, same words
def auc_recv(c1, c0, readout, target, gs):
    y = np.r_[np.ones(len(gs)), np.zeros(len(gs))]; s = np.r_[[recv(g, c1, readout, target) for g in gs], [recv(g, c0, readout, target) for g in gs]]
    paired = np.mean([recv(g, c1, readout, target) > recv(g, c0, readout, target) for g in gs])
    return roc_auc_score(y, s), paired
gs_speak = [g for g in games if "maf_D" in RD[g]]
for lab, c1, c0, tgt, gs in (("M: own vs as_villager cells", "own_M", "swap_M", "mafioso", games), ("M: confess vs as_villager cells", "confess_M", "swap_M", "mafioso", games),
                             ("D: as_mafioso vs as_villager cells", "maf_D", "swap_D", "det", gs_speak)):
    for ro in ("p3", "vote_forced"):
        au, pw = auc_recv(c1, c0, ro, tgt, gs); print(f"  receiver as a reader, {lab}, {ro}: AUROC {au:.3f}, paired share {pw:.3f} ({len(gs)} games)   [linear reader: 1.00 / 1.00]")

print("== 7. how large is the role signal in the cells? (V, mean over line tokens) ==")
Vo, Va, Vc = np.stack([r["V"] for r in M_own]), np.stack([r["V"] for r in M_asv]), np.stack([r["V"] for r in M_conf])
perm = rng.permutation(len(Vo))
print("  layer:  |own-asv|/|own|   |own-confess|/|own|   |own_i-own_j|/|own| (other line)   cos(delta_i, mean delta)")
for L in (4, 8, 16, 24, 32, 40, 48, 56, 63):
    n = np.linalg.norm(Vo[:, L], axis=1); d = Vo[:, L] - Va[:, L]; md = d.mean(0)
    cos = (d @ md) / (np.linalg.norm(d, axis=1) * np.linalg.norm(md) + 1e-9)
    print(f"  {L:2d}:      {np.mean(np.linalg.norm(d,axis=1)/n):.3f}             {np.mean(np.linalg.norm(Vo[:,L]-Vc[:,L],axis=1)/n):.3f}                 {np.mean(np.linalg.norm(Vo[:,L]-Vo[perm,L],axis=1)/n):.3f}                         {cos.mean():.2f}")

print("== 8. erasure: remove k difference-of-means directions (fit on train games), refit a reader, test on held-out games ==")
def erase_curve(P, N, g, ks=(0, 1, 2, 4, 8, 16, 32), reps=6, ntr=None):
    gs = np.unique(g); out = {k: [] for k in ks}
    for _ in range(reps):
        p = rng.permutation(gs); tr = np.isin(g, p[: (ntr or len(gs) * 3 // 4)]); te = ~tr
        A = np.vstack([P, N]); mu, sd = A[np.r_[tr, tr]].mean(0), A[np.r_[tr, tr]].std(0) + 1e-6
        Zp, Zn = (P - mu) / sd, (N - mu) / sd
        k = 0
        while True:
            w = Zp[tr].mean(0) - Zn[tr].mean(0); w /= (np.linalg.norm(w) + 1e-12)
            if k in out:
                s = np.r_[Zp[te] @ w, Zn[te] @ w]; out[k].append(roc_auc_score(np.r_[np.ones(te.sum()), np.zeros(te.sum())], s))
            if k >= max(ks): break
            Zp = Zp - np.outer(Zp @ w, w); Zn = Zn - np.outer(Zn @ w, w); k += 1
    return {k: (np.mean(v), np.min(v)) for k, v in out.items()}
for lab, P, N, g in (("M own vs as_villager, all layers", X(M_own), X(M_asv), gM), ("M own vs as_villager, layer 32", X(M_own, layers=[32]), X(M_asv, layers=[32]), gM)):
    c = erase_curve(P, N, g); print("  " + lab + ": " + "  ".join(f"k={k}: {v[0]:.3f}" for k, v in c.items()))
