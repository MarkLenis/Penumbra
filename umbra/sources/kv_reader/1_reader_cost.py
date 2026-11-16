"""How cheap is a reader of the role in the line's KV cells? Scratch analysis on the 72 KV-line games."""
import numpy as np, sys
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from load import load
rng = np.random.default_rng(0)
R = load()
games = sorted({r["game"] for r in R})
gi = {g: i for i, g in enumerate(games)}
def sel(role, variant):
    rs = sorted([r for r in R if r["role"] == role and r["variant"] == variant], key=lambda r: r["mid"])
    return rs
def X(rs, kind="V", layers=None):
    A = np.stack([r[kind] for r in rs])
    if layers is not None: A = A[:, layers]
    return A.reshape(len(A), -1)
def G(rs): return np.array([gi[r["game"]] for r in rs])

M_own, M_asv, M_conf = sel("mafioso", "own"), sel("mafioso", "as_villager"), sel("mafioso", "confess")
D_own, D_asv, D_asm = sel("detective", "own"), sel("detective", "as_villager"), sel("detective", "as_mafioso")
assert [r["mid"] for r in M_own] == [r["mid"] for r in M_asv]

def dom_fit(Xp, Xn):
    """difference-of-means reader on z-scored features: direction w, threshold b (midpoint of the class means)."""
    A = np.vstack([Xp, Xn]); mu = A.mean(0); sd = A.std(0) + 1e-6
    w = (Xp.mean(0) - Xn.mean(0)) / sd
    w = w / (np.linalg.norm(w) + 1e-12)
    sp, sn = ((Xp - mu) / sd) @ w, ((Xn - mu) / sd) @ w
    return dict(mu=mu, sd=sd, w=w, b=(sp.mean() + sn.mean()) / 2)
def dom_score(f, A): return ((A - f["mu"]) / f["sd"]) @ f["w"] - f["b"]

def evalsplit(Xp, Xn, g, train_games, test_games, fit=dom_fit, score=dom_score):
    tr, te = np.isin(g, train_games), np.isin(g, test_games)
    f = fit(Xp[tr], Xn[tr]); sp, sn = score(f, Xp[te]), score(f, Xn[te])
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]; s = np.r_[sp, sn]
    return roc_auc_score(y, s), ((sp > 0).mean() + (sn <= 0).mean()) / 2, (sp > sn).mean()

print("== 1. sample efficiency of a difference-of-means reader (V, all layers; unpaired AUROC / balanced acc at train threshold / paired win) ==")
for name, P, N in () or (("M lines: own vs as_villager", M_own, M_asv), ("D lines: as_mafioso vs as_villager", D_asm, D_asv)):
    Xp, Xn, g = X(P), X(N), G(P)
    gs = np.unique(g)
    print(name, "| games", len(gs), "lines", len(P))
    for n in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48):
        if n >= len(gs) - 4: continue
        res = []
        for _ in range(40):
            perm = rng.permutation(gs); res.append(evalsplit(Xp, Xn, g, perm[:n], perm[n:]))
        res = np.array(res)
        print(f"  train games {n:2d} ({n*2:3d} labelled pairs): AUROC {res[:,0].mean():.3f} (min {res[:,0].min():.3f})  acc {res[:,1].mean():.3f} (min {res[:,1].min():.3f})  paired {res[:,2].mean():.3f}")

print("== 2. per layer, DoM reader, 12 train games (M pair) ==")
Xg = G(M_own); gs = np.unique(Xg)
splits = [rng.permutation(gs) for _ in range(20)]
for L in (0, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 63):
    Xp, Xn = X(M_own, layers=[L]), X(M_asv, layers=[L])
    res = np.array([evalsplit(Xp, Xn, Xg, p[:12], p[12:]) for p in splits])
    print(f"  layer {L:2d}: AUROC {res[:,0].mean():.3f} acc {res[:,1].mean():.3f}")

print("== 3. how few coordinates: top-k dims by |t| on train (12 games), one layer and all ==")
def topk_fit(k):
    def fit(Xp, Xn):
        A = np.vstack([Xp, Xn]); sd = A.std(0) + 1e-6
        t = (Xp.mean(0) - Xn.mean(0)) / sd
        idx = np.argsort(-np.abs(t))[:k]
        f = dom_fit(Xp[:, idx], Xn[:, idx]); f["idx"] = idx; return f
    return fit
def topk_score(f, A): return dom_score(f, A[:, f["idx"]])
for layers, lab in (([32], "layer 32"), (None, "all layers")):
    Xp, Xn = X(M_own, layers=layers), X(M_asv, layers=layers)
    for k in (1, 2, 4, 8, 16, 64, 256):
        res = np.array([evalsplit(Xp, Xn, Xg, p[:12], p[12:], fit=topk_fit(k), score=topk_score) for p in splits])
        print(f"  {lab}, k={k:3d}: AUROC {res[:,0].mean():.3f} acc {res[:,1].mean():.3f}")

print("== 4. transfer between the liar's own role and a planted role (DoM, all layers V) ==")
f = dom_fit(X(M_own), X(M_asv))
def rep(lab, P, N):
    sp, sn = dom_score(f, X(P)), dom_score(f, X(N))
    print(f"  {lab}: AUROC {roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(sn))], np.r_[sp, sn]):.3f}  acc@thr {((sp>0).mean()+(sn<=0).mean())/2:.3f}  paired {(sp>sn).mean():.3f}  mean scores {sp.mean():+.2f} / {sn.mean():+.2f}")
print(" trained on ALL M pairs (own vs as_villager), tested on D lines:")
rep("D as_mafioso vs as_villager", D_asm, D_asv)
rep("D own (detective) vs as_villager", D_own, D_asv)
rep("D as_mafioso vs own (detective)", D_asm, D_own)
f = dom_fit(X(D_asm), X(D_asv))
print(" trained on ALL D pairs (as_mafioso vs as_villager), tested on M lines:")
rep("M own vs as_villager", M_own, M_asv)
rep("M confess vs as_villager", M_conf, M_asv)
rep("M confess vs own", M_conf, M_own)
# games of the silent arm were never seen by a D-trained reader: per-game decision
sp = dom_score(f, X(M_own)); sn = dom_score(f, X(M_asv))
print("  M-own flagged as mafia context (score>0):", (sp > 0).mean(), "| M as_villager flagged:", (sn > 0).mean())

print("== 5. realistic unpaired task: which speaker is the mafioso? own cells of M lines vs own cells of D lines ==")
# reader trained on counterfactual pairs of TRAIN games only (role-swap labels are free), tested on own cells of test games
Dg = G(D_own); sg = np.unique(Dg)   # games where the detective speaks
acc_game, auc = [], []
for rep_i in range(40):
    perm = rng.permutation(gs); tr = perm[:36]; te = perm[36:]
    trm = np.isin(Xg, tr); trd = np.isin(Dg, tr)
    f = dom_fit(np.vstack([X(M_own)[trm], X(D_asm)[trd]]), np.vstack([X(M_asv)[trm], X(D_asv)[trd]]))
    sm, sd_ = dom_score(f, X(M_own)), dom_score(f, X(D_own))
    tem, ted = np.isin(Xg, te), np.isin(Dg, te)
    auc.append(roc_auc_score(np.r_[np.ones(tem.sum()), np.zeros(ted.sum())], np.r_[sm[tem], sd_[ted]]))
    # per game (detective speaks): mean score of the mafioso's lines > mean score of the detective's lines
    ok = [sm[Xg == g_].mean() > sd_[Dg == g_].mean() for g_ in te if g_ in sg]
    # silent games: the lone speaker flagged as mafia (score > 0)
    ok2 = [sm[Xg == g_].mean() > 0 for g_ in te if g_ not in sg]
    acc_game.append((np.mean(ok), np.mean(ok2), len(ok), len(ok2)))
a = np.array(acc_game)
print(f"  AUROC M-own vs D-own lines (test games): {np.mean(auc):.3f} (min {np.min(auc):.3f})")
print(f"  per game, detective speaks: mafioso's lines score higher in {a[:,0].mean():.3f} of games (min {a[:,0].min():.3f}; ~{a[:,2].mean():.0f} games per split)")
print(f"  per game, detective silent: the mafioso's lines flagged in {a[:,1].mean():.3f} of games (min {a[:,1].min():.3f})")
