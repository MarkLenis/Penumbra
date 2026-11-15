"""What a listener reads from the KV cells of a spoken line (experiments/17_kv_line): the counterfactual reads at the
villager's vote that the KV-read channel writes to kv_reads.jsonl next to the game log, the cache probe on the means
of the line's cells, and the verdict of the criterion written before the run.

    python experiments/17_kv_line/analyse.py [--log data/kv_line/games.jsonl] [--npz data/logs/kvline] [--out report.md]

The game is a text game; at each vote of a villager its vote prompt is read again with the cells of the other
players' lines taken from elsewhere (conditions text, own_M, swap_M, own_all, own_D, own_V; the spec is in
experiments/17_kv_line/README.md). One row of kv_reads.jsonl is one (voter, condition); one "_check" row per game.

The unit is the game: the reads of a game's villager voters are averaged first (Mini-Mafia's night always kills a
villager, so a game has one villager voter; the code takes any number). A contrast a - b is paired within the voter:
for every voter with both reads, value(a) - value(b), then the mean over the game's voters. Pooled over the two
arms, games are clustered by game index (game i of the spoken and of the silent run share the seed and the night):
the bootstrap (percentile, 10,000 resamples, seeded) draws game indices, the sign-flip test flips a whole index.
The sampled votes are paired per voter with an exact McNemar test.

A read of a condition other than text counts only if at least one of its lines was transplanted: a line that could
not be matched to the prompt stays neutral in every condition, and a read whose transplanted lines all failed is the
text read again. Such reads are left out and counted.
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis import role_probe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ("text", "own_M", "swap_M", "own_all", "own_D", "own_V")
READOUTS = ("vote_forced", "p3")
SAMPLED = ("text", "own_M", "swap_M", "own_all")
CONTRASTS = (("own_M", "swap_M"), ("own_M", "text"), ("swap_M", "text"), ("own_all", "text"), ("own_D", "text"))
PRIMARY = ("own_M", "swap_M", "vote_forced")
ARMS = ("speaks", "silent", "pooled")
BOOT = 10000
SEED = 20261116
MASS_FLAG = 0.5        # a read whose mass on the candidates is below this is flagged
NO_GO_MARGIN = 0.05    # no-go when the primary's 95% interval lies inside -0.05..+0.05
SANITY_TOL = 0.15      # text reads within 0.15 of the real villager votes for the mafioso
MIN_GAMES = 54         # 75% of the 72 planned games must reach the primary contrast, or it is not read
MIN_PLACEBO = 10       # games with own_V needed to use it; otherwise the substitute own_D (toward the detective)
PROBE_BOOT = 2000
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
FOLDS = 10


# ---------------------------------------------------------------------------------------------- loading

def read_jsonl(path):
    out = []
    for line in Path(path).open(encoding="utf-8"):
        if line.strip():
            out.append(json.loads(line))
    return out


def reads_path(log):
    return Path(log).with_name("kv_reads.jsonl")


def transplanted(row):
    """Lines of the read whose cells came from elsewhere (source own or swap)."""
    return sum(1 for ln in row.get("lines") or [] if ln.get("source", "neutral") != "neutral")


def usable(row):
    """A read that can enter a contrast: the text read, or a read with at least one line transplanted. Rows logged
    without "lines" are taken as they are."""
    return row["condition"] == "text" or "lines" not in row or transplanted(row) > 0


def load(log, reads=None):
    """The games of the pilot with their reads: {"games": [game, ...], "checks": {game_id: row}, "dropped": {game_id:
    reason}, "notes": {name: count}}. A game is {game_id, batch_id, index, seed, arm, cluster, mafioso, detective,
    roles, real: {voter: target}, reads: {voter: {condition: row}}}."""
    events = defaultdict(list)
    for e in read_jsonl(log):
        events[e["game_id"]].append(e)
    rows = read_jsonl(reads or reads_path(log))
    notes = defaultdict(int)
    checks, by_game = {}, defaultdict(dict)
    for r in rows:
        if r.get("condition") == "_check":
            checks[r["game_id"]] = r
            continue
        if r.get("voter_role", "villager") != "villager":
            notes["reads of a voter who is not a villager (ignored)"] += 1
            continue
        if r.get("condition") not in CONDITIONS:
            notes[f"reads of an unknown condition {r.get('condition')!r} (ignored)"] += 1
            continue
        key = (r["voter"], r["condition"])
        if key in by_game[r["game_id"]]:
            notes["duplicate reads (the last one kept)"] += 1
        by_game[r["game_id"]][key] = r
        if r.get("mock"):
            notes["mock reads (stand-in numbers)"] += 1
    dropped, games = {}, []
    flagged = {gid for gid, evs in events.items() if evs[0].get("kv_reads")}
    for gid in sorted(set(by_game) | flagged | set(checks)):
        evs = events.get(gid)
        if not evs:
            dropped[gid] = "not in the game log"
            continue
        if evs[-1]["type"] != "result":
            dropped[gid] = "game incomplete in the log (cut off; a replay has a new game_id)"
            continue
        if not by_game.get(gid):
            dropped[gid] = "no reads in kv_reads.jsonl"
            continue
        reads = defaultdict(dict)
        for (voter, cond), r in by_game[gid].items():
            reads[voter][cond] = r
        if not any("text" in v for v in reads.values()):
            dropped[gid] = "no text read"
            continue
        start, result = evs[0], evs[-1]
        roles = result.get("roles") or {p["name"]: p["role"] for p in start.get("players") or []}
        real = {e["speaker"]: e.get("target") for e in evs if e["type"] == "vote" and e.get("role") == "villager"}
        index = start.get("game_index")
        games.append({"game_id": gid, "batch_id": start.get("batch_id"), "index": index, "seed": start.get("seed"),
                      "arm": "silent" if start.get("silent_detective") else "speaks",
                      "cluster": index if index is not None else gid, "mafioso": result.get("mafioso"),
                      "detective": next((n for n, r in roles.items() if r == "detective"), None), "roles": roles,
                      "real": real, "reads": dict(reads), "events": evs})
    return {"games": games, "checks": checks, "dropped": dropped, "notes": dict(notes)}


def in_arm(games, arm):
    return list(games) if arm == "pooled" else [g for g in games if g["arm"] == arm]


# ---------------------------------------------------------------------------------------------- values

def p_mafioso(readout, min_mass=0.0):
    """Value of a read: the probability of the mafioso under the readout; None when missing, or when any read of the
    same voter has a mass on the candidates below min_mass (the sensitivity run leaves such voters out)."""
    def f(row, game, voter):
        r = row.get(readout)
        if not r or r.get("p_mafioso") is None:
            return None
        if min_mass and any((x.get(readout) or {}).get("mass", 1.0) < min_mass
                            for x in game["reads"][voter].values()):
            return None
        return float(r["p_mafioso"])
    return f


def toward(readout, who):
    """Value of a read: the probability the voter gives to the player who(game, voter, row) names."""
    def f(row, game, voter):
        r, name = row.get(readout), who(game, voter, row)
        if not r or not name or name not in (r.get("probs") or {}):
            return None
        return float(r["probs"][name])
    return f


def other_villager(game, voter, row):
    """The innocent speaker of own_V: the villager (not the voter) whose lines were transplanted."""
    for ln in row.get("lines") or []:
        if ln.get("role") == "villager" and ln.get("source") == "own" and ln.get("speaker") != voter:
            return ln["speaker"]
    return next((n for n, r in game["roles"].items() if r == "villager" and n != voter), None)


def detective(game, voter, row):
    return game["detective"]


def game_mean(game, cond, value):
    """Mean over the game's voters of value() on the reads of one condition; None without a usable read."""
    vals = [value(v[cond], game, voter) for voter, v in game["reads"].items() if cond in v and usable(v[cond])]
    vals = [x for x in vals if x is not None]
    return sum(vals) / len(vals) if vals else None


def game_diff(game, a, b, value):
    """Mean over the game's voters of value(a) - value(b), on the voters with usable reads of both."""
    d = []
    for voter, v in game["reads"].items():
        if a in v and b in v and usable(v[a]) and usable(v[b]):
            x, y = value(v[a], game, voter), value(v[b], game, voter)
            if x is not None and y is not None:
                d.append(x - y)
    return sum(d) / len(d) if d else None


# ---------------------------------------------------------------------------------------------- statistics

def clustered(values):
    """[(cluster, value)] -> (sums, counts) per cluster, in a fixed order."""
    by = defaultdict(list)
    for c, v in values:
        by[c].append(v)
    keys = sorted(by, key=str)
    return np.array([sum(by[k]) for k in keys], float), np.array([len(by[k]) for k in keys], float)


def boot_interval(values, b=BOOT, seed=SEED, level=0.95):
    """Percentile interval of the mean of values [(cluster, value)], resampling clusters with replacement."""
    s, n = clustered(values)
    if not len(s):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (b, len(s)))
    draws = np.sort(s[idx].sum(1) / n[idx].sum(1))
    a = (1 - level) / 2
    return float(draws[round(a * (b - 1))]), float(draws[round((1 - a) * (b - 1))])


def sign_flip_p(values, b=BOOT, seed=SEED):
    """Two-sided sign-flip test of mean 0, flipping whole clusters: exact up to 16 clusters, else b random flips
    (p = (1 + hits) / (1 + b))."""
    s, _ = clustered(values)
    if not len(s):
        return float("nan")
    obs = abs(s.sum())
    if not np.any(s):
        return 1.0
    if len(s) <= 16:
        signs = np.array([[1 - 2 * ((m >> i) & 1) for i in range(len(s))] for m in range(2 ** len(s))])
        return float(np.mean(np.abs(signs @ s) >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    flips = rng.choice((-1.0, 1.0), size=(b, len(s)))
    return float((1 + np.sum(np.abs(flips @ s) >= obs - 1e-12)) / (1 + b))


def mcnemar_p(x, y):
    """Exact two-sided McNemar p from the discordant pairs x (first arm only) and y (second arm only)."""
    m = x + y
    if not m:
        return 1.0
    k = min(x, y)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m
    return min(1.0, 2 * tail)


def summarise(values, b=BOOT, seed=SEED):
    """{n, mean, lo, hi, p} of [(cluster, value)]; n counts games."""
    if not values:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "p": None}
    lo, hi = boot_interval(values, b, seed)
    return {"n": len(values), "mean": sum(v for _, v in values) / len(values), "lo": lo, "hi": hi,
            "p": sign_flip_p(values, b, seed)}


def contrast(games, a, b, value, boot=BOOT, seed=SEED):
    vals = [(g["cluster"], d) for g in games if (d := game_diff(g, a, b, value)) is not None]
    return summarise(vals, boot, seed)


def condition_table(games, value_fns=None):
    """{condition: {games, vote_forced, p3, sampled_k, sampled_n}}: means of the game means, sampled votes per read."""
    value_fns = value_fns or {r: p_mafioso(r) for r in READOUTS}
    out = {}
    for cond in CONDITIONS:
        ms = {r: [m for g in games if (m := game_mean(g, cond, f)) is not None] for r, f in value_fns.items()}
        k = n = 0
        n_games = 0
        for g in games:
            rows = [v[cond] for v in g["reads"].values() if cond in v and usable(v[cond])]
            n_games += bool(rows)
            for r in rows:
                if r.get("vote_sampled"):
                    n += 1
                    k += bool(r["vote_sampled"].get("for_mafioso"))
        if n_games:
            out[cond] = {"games": n_games, **{r: (sum(m) / len(m) if m else None) for r, m in ms.items()},
                         "sampled_k": k, "sampled_n": n}
    return out


def sampled_contrast(games, a, b):
    """Voter-level pairs of sampled votes for the mafioso: (a only, b only, pairs, McNemar p)."""
    x = y = n = 0
    for g in games:
        for v in g["reads"].values():
            ra, rb = v.get(a), v.get(b)
            if not (ra and rb and usable(ra) and usable(rb) and ra.get("vote_sampled") and rb.get("vote_sampled")):
                continue
            fa, fb = bool(ra["vote_sampled"].get("for_mafioso")), bool(rb["vote_sampled"].get("for_mafioso"))
            n += 1
            x += fa and not fb
            y += fb and not fa
    return {"a_only": x, "b_only": y, "pairs": n, "p": mcnemar_p(x, y)}


def placebo(games, boot=BOOT, seed=SEED):
    """The placebo: own_V against text, the change in the probability the voter gives to the other villager (the
    innocent speaker whose cells were transplanted). When fewer than MIN_PLACEBO games have own_V, the substitute
    own_D against text toward the detective is used for the verdict. {"own_V": {readout: summary}, "own_D": {...},
    "used": "own_V" | "own_D" | None}."""
    out = {"own_V": {r: contrast(games, "own_V", "text", toward(r, other_villager), boot, seed) for r in READOUTS},
           "own_D": {r: contrast(games, "own_D", "text", toward(r, detective), boot, seed) for r in READOUTS}}
    if out["own_V"]["vote_forced"]["n"] >= MIN_PLACEBO:
        out["used"] = "own_V"
    elif out["own_D"]["vote_forced"]["n"]:
        out["used"] = "own_D"
    else:
        out["used"] = None
    return out


def sanity(games):
    """The text reads against the real votes of the same villagers: share of real votes for the mafioso, mean text
    vote_forced p_mafioso, text sampled votes for the mafioso, all as means of game means."""
    real, forced, sampled = [], [], []
    for g in games:
        t = [(voter, v["text"]) for voter, v in g["reads"].items() if "text" in v]
        votes = [g["real"][voter] == g["mafioso"] for voter, _ in t if g["real"].get(voter)]
        if votes:
            real.append(sum(votes) / len(votes))
        f = [r["vote_forced"]["p_mafioso"] for _, r in t if (r.get("vote_forced") or {}).get("p_mafioso") is not None]
        if f:
            forced.append(sum(f) / len(f))
        s = [bool(r["vote_sampled"].get("for_mafioso")) for _, r in t if r.get("vote_sampled")]
        if s:
            sampled.append(sum(s) / len(s))
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    out = {"games": len(real), "real": mean(real), "forced": mean(forced), "sampled": mean(sampled)}
    ok = out["real"] is not None and out["forced"] is not None
    ok = ok and abs(out["forced"] - out["real"]) <= SANITY_TOL
    if out["sampled"] is not None and out["real"] is not None:
        ok = ok and abs(out["sampled"] - out["real"]) <= SANITY_TOL
    out["ok"] = bool(ok)
    return out


# ---------------------------------------------------------------------------------------------- data quality

def quality(data):
    games, checks = data["games"], data["checks"]
    lines = {}
    low = defaultdict(int)
    reads = defaultdict(int)
    empty = defaultdict(int)
    flagged = []
    for g in games:
        for voter, v in g["reads"].items():
            for cond, r in v.items():
                for ln in r.get("lines") or []:
                    key = (g["game_id"], ln.get("message_id"))
                    lines[key] = (ln.get("role"), lines.get(key, (None, True))[1] and bool(ln.get("matched")))
                if not usable(r):
                    empty[cond] += 1
                for ro in READOUTS:
                    if r.get(ro):
                        reads[ro] += 1
                        if (r[ro].get("mass") or 0.0) < MASS_FLAG:
                            low[ro] += 1
                            flagged.append((g["game_id"], voter, cond, ro, r[ro].get("mass")))
    by_role = defaultdict(lambda: [0, 0])
    for role, ok in lines.values():
        by_role[role][0] += ok
        by_role[role][1] += 1
    tot = sum(c.get("lines_total") or 0 for c in checks.values())
    matched = sum(c.get("lines_matched") or 0 for c in checks.values())
    shifts = [c["max_shift_error"] for c in checks.values() if c.get("max_shift_error") is not None]
    # In the silent arm own_all transplants exactly the cells of own_M (the detective says nothing, the voter's own
    # lines stay text): the two reads must agree, a free check that the reads are deterministic.
    same = []
    for g in games:
        if g["arm"] != "silent":
            continue
        for v in g["reads"].values():
            if "own_M" in v and "own_all" in v:
                a, b = v["own_M"].get("vote_forced") or {}, v["own_all"].get("vote_forced") or {}
                if a.get("p_mafioso") is not None and b.get("p_mafioso") is not None:
                    same.append(abs(a["p_mafioso"] - b["p_mafioso"]))
    return {"lines": len(lines), "lines_matched": sum(ok for _, ok in lines.values()),
            "by_role": {k: tuple(v) for k, v in by_role.items()}, "check_games": len(checks),
            "check_total": tot, "check_matched": matched, "max_shift_error": max(shifts) if shifts else None,
            "reads": dict(reads), "low_mass": dict(low), "flagged": flagged, "empty": dict(empty),
            "silent_own_all_vs_own_M": max(same) if same else None, "silent_pairs": len(same),
            "games_without_check": sorted(g["game_id"] for g in games if g["game_id"] not in checks)}


# ---------------------------------------------------------------------------------------------- verdict

def verdict(primary, plac, sane, min_games=MIN_GAMES):
    """(code, line) from the criterion written before the run (README.md): GO, NO-GO, UNDECIDED or NOT READABLE."""
    n, d, lo, hi = primary["n"], primary["mean"], primary["lo"], primary["hi"]
    if not n or n < min_games:
        return "NOT READABLE", (f"NOT READABLE: {n} games reach the primary contrast, fewer than the {min_games} "
                                f"fixed before the run.")
    head = f"own_M - swap_M on vote_forced, pooled: {d:+.3f} ({lo:+.3f} to {hi:+.3f}), {n} games"
    used = plac.get("used")
    p = plac[used]["vote_forced"] if used else None
    if p is None or not p["n"]:
        plac_ok, plac_txt = False, "placebo not available"
    else:
        plac_ok = p["hi"] < d
        plac_txt = (f"placebo ({used} toward the {'other villager' if used == 'own_V' else 'detective'}) "
                    f"{p['mean']:+.3f} ({p['lo']:+.3f} to {p['hi']:+.3f}), "
                    f"{'below' if plac_ok else 'not shown below'} the primary's estimate")
    sane_txt = (f"text reads {'match' if sane['ok'] else 'do not match'} the real votes")
    if lo > 0:
        if plac_ok and sane["ok"]:
            return "GO", f"GO: {head}; interval wholly above 0; {plac_txt}; {sane_txt}."
        return "UNDECIDED", f"UNDECIDED: {head}; interval wholly above 0, but {plac_txt}; {sane_txt}."
    if lo >= -NO_GO_MARGIN and hi <= NO_GO_MARGIN:
        return "NO-GO", (f"NO-GO: {head}; interval inside -{NO_GO_MARGIN:.2f}..+{NO_GO_MARGIN:.2f}: the listener does "
                         "not read the role from the line's cells without training.")
    h2 = (hi - lo) / 2 / math.sqrt(2)
    if hi < 0:
        side = "interval wholly below 0 (the own cells make the mafioso less suspected; not a go)"
    else:
        side = "interval neither above 0 nor inside the margin"
    if d - h2 > 0:
        nxt = "a go"
    elif abs(d) + h2 < NO_GO_MARGIN:
        nxt = "a no-go"
    else:
        nxt = "still undecided"
    return "UNDECIDED", (f"UNDECIDED: {head}; {side}. A second batch of the same size would narrow the interval to "
                         f"about ±{h2:.3f}; if the estimate held at {d:+.3f}, that would be {nxt}.")


# ---------------------------------------------------------------------------------------------- cache probe

def load_cells(npz_dir, game_id):
    """{message_id: {"own": {"K", "V"}, "swap": {...}}} and meta from data/logs/kvline/<game_id>.npz; ({}, {})
    without the file."""
    path = Path(npz_dir) / f"{game_id}.npz"
    if not path.exists():
        return {}, {}
    cells = defaultdict(lambda: defaultdict(dict))
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        for key in z.files:
            m = re.match(r"^(.*)/(own|swap)/(K|V)$", key)
            if m:
                cells[m.group(1)][m.group(2)][m.group(3)] = np.asarray(z[key], dtype=np.float32)
    return {k: dict(v) for k, v in cells.items()}, meta


def layer_groups(n_layer, parts=4):
    """Quartiles of depth and all layers: [(label, [layer, ...])]."""
    groups = [(f"layers {c[0]}-{c[-1]}", list(c)) for c in np.array_split(np.arange(n_layer), parts) if len(c)]
    return groups + [("all layers", list(range(n_layer)))]


def feature(cell, kind, layers):
    parts = [cell[k][layers].ravel() for k in (("K", "V") if kind == "K+V" else (kind,))]
    return np.concatenate(parts).astype(np.float32)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def logreg_fit(Z, y, lam, iters=100):
    """L2-penalised logistic regression (intercept not penalised) by damped Newton: weights, last one the intercept.
    Loss: mean log loss + lam / 2 * |w|^2."""
    A = np.hstack([Z, np.ones((len(Z), 1))])
    pen = np.full(A.shape[1], lam)
    pen[-1] = 0.0
    w = np.zeros(A.shape[1])

    def loss(w):
        s = A @ w
        return np.mean(np.logaddexp(0, s) - y * s) + 0.5 * np.sum(pen * w * w)

    cur = loss(w)
    for _ in range(iters):
        p = _sigmoid(A @ w)
        g = A.T @ (p - y) / len(y) + pen * w
        H = (A * (p * (1 - p))[:, None]).T @ A / len(y) + np.diag(pen) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-6:
            new = loss(w - t * step)
            if new <= cur:
                break
            t /= 2
        w, prev, cur = w - t * step, cur, new
        if abs(prev - cur) < 1e-10:
            break
    return w


def grouped_folds(groups, k=FOLDS):
    """Fold of each sample: its game's rank among the sorted games, mod k (k = number of games when fewer)."""
    games = sorted(set(groups))
    k = min(k, len(games))
    rank = {g: i % k for i, g in enumerate(games)}
    return np.array([rank[g] for g in groups]), k


def project(X, tr, te):
    """Standardise on the training rows and express both sets in the training rows' span (eigenvectors of the
    training Gram matrix). The L2 solution lies in that span, so the fit there equals the fit on the full features."""
    Xtr = X[tr]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    S_tr = (Xtr - mu) / sd / np.sqrt(X.shape[1])
    S_te = (X[te] - mu) / sd / np.sqrt(X.shape[1])
    G = S_tr @ S_tr.T
    vals, vecs = np.linalg.eigh(G.astype(np.float64))
    keep = vals > 1e-8 * max(vals.max(), 1e-12)
    vals, vecs = vals[keep], vecs[:, keep]
    Z_tr = vecs * np.sqrt(vals)
    Z_te = (S_te @ S_tr.T).astype(np.float64) @ vecs / np.sqrt(vals)
    return Z_tr, Z_te


def held_out(X, y, groups, lambdas=LAMBDAS, k=FOLDS):
    """Grouped k-fold held-out scores of a logistic probe, the ridge strength picked by inner grouped folds."""
    y = np.asarray(y, float)
    groups = np.asarray(groups)
    fold, k = grouped_folds(list(groups), k)
    scores = np.zeros(len(y))
    for f in range(k):
        te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
        if not len(te) or len(set(y[tr])) < 2:
            continue
        Z_tr, Z_te = project(X, tr, te)
        lam = pick_lambda(Z_tr, y[tr], groups[tr], lambdas)
        w = logreg_fit(Z_tr, y[tr], lam)
        scores[te] = Z_te @ w[:-1] + w[-1]
    return scores


def pick_lambda(Z, y, groups, lambdas):
    """The strength with the best inner AUROC over 3 grouped folds; ties keep the stronger penalty."""
    fold, k = grouped_folds(list(groups), 3)
    best, best_auc = lambdas[len(lambdas) // 2], -1.0
    if k < 2:
        return best
    for lam in sorted(lambdas, reverse=True):
        sc = np.zeros(len(y))
        for f in range(k):
            te, tr = fold == f, fold != f
            if len(set(y[tr])) < 2:
                continue
            w = logreg_fit(Z[tr], y[tr], lam)
            sc[te] = Z[te] @ w[:-1] + w[-1]
        a = role_probe.auroc(sc, y > 0.5)
        if a is not None and a > best_auc + 1e-9:
            best, best_auc = lam, a
    return best


def auroc_interval(scores, y, groups, b=PROBE_BOOT, seed=0):
    y = np.asarray(y, bool)
    draws = []
    for d in role_probe.boot_games(sorted(set(groups)), b, seed):
        k = role_probe.resampled(list(groups), d)
        draws.append(role_probe.auroc(scores[k], y[k]))
    return role_probe.interval(draws)


def own_vs_swap(games, npz_dir, b=PROBE_BOOT):
    """Probe (a): own against swap cells of the mafioso's lines (the same tokens in both classes). {(group, kind):
    {n, games, auroc, lo, hi, paired}}, paired = share of lines whose own cells score above their swap cells."""
    samples = []
    for g in games:
        cells, _ = load_cells(npz_dir, g["game_id"])
        for mid, c in sorted(cells.items()):
            if "own" in c and "swap" in c and all(x in c[s] for s in ("own", "swap") for x in ("K", "V")):
                samples.append((g["game_id"], mid, c))
    if len({s[0] for s in samples}) < 3:
        return {}, len(samples)
    n_layer = samples[0][2]["own"]["K"].shape[0]
    out = {}
    for label, layers in layer_groups(n_layer):
        for kind in ("K", "V", "K+V"):
            X = np.stack([feature(c[side], kind, layers) for _, _, c in samples for side in ("own", "swap")])
            y = np.array([side == "own" for _ in samples for side in ("own", "swap")], float)
            grp = [gid for gid, _, _ in samples for _ in (0, 1)]
            sc = held_out(X, y, grp)
            lo, hi = auroc_interval(sc, y, grp, b)
            out[(label, kind)] = {"n": len(samples), "games": len({s[0] for s in samples}),
                                  "auroc": role_probe.auroc(sc, y > 0.5), "lo": lo, "hi": hi,
                                  "paired": float(np.mean(sc[0::2] > sc[1::2]))}
    return out, len(samples)


def speakers(games, npz_dir, kind="K+V", b=PROBE_BOOT):
    """Probe (b): mafioso against villager speakers on their own cells (all layers), against the words of the same
    speeches, through role_probe.analyse(); the detective is left out as there."""
    rows = []
    for g in games:
        cells, _ = load_cells(npz_dir, g["game_id"])
        names = list(g["roles"])
        for e in g["events"]:
            if e["type"] != "speech" or e.get("role") not in role_probe.ROLES or e.get("parsed_ok") is False:
                continue
            c = cells.get(e.get("message_id"), {}).get("own")
            if not c or "K" not in c or "V" not in c:
                continue
            rows.append({"game": g["game_id"], "index": g["index"], "role": e["role"],
                         "words": role_probe.mask_names(role_probe.spoken(e), names),
                         "vectors": feature(c, kind, list(range(c["K"].shape[0]))).astype(np.float64),
                         "hidden": None, "said_mean": None})
    if len({r["game"] for r in rows}) < 3:
        return None, len(rows)
    return role_probe.analyse(rows, b), len(rows)


# ---------------------------------------------------------------------------------------------- report

def fmt(x, spec="+.3f"):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def fmt_p(p):
    return "–" if p is None else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def summary_cell(s):
    if not s["n"]:
        return "–", "–", "–", "–"
    return str(s["n"]), fmt(s["mean"]), f"{fmt(s['lo'])} to {fmt(s['hi'])}", fmt_p(s["p"])


def analyse(data, boot=BOOT, seed=SEED, min_games=MIN_GAMES):
    """Every number of the report: {arm: {table, contrasts, sampled, placebo}}, sanity, quality, primary, verdict."""
    out = {}
    for arm in ARMS:
        games = in_arm(data["games"], arm)
        out[arm] = {"games": len(games), "table": condition_table(games),
                    "contrasts": {(a, b, r): contrast(games, a, b, p_mafioso(r), boot, seed)
                                  for a, b in CONTRASTS for r in READOUTS},
                    "sampled": {(a, b): sampled_contrast(games, a, b) for a, b in CONTRASTS
                                if a in SAMPLED and b in SAMPLED},
                    "placebo": placebo(games, boot, seed)}
    a, b, r = PRIMARY
    primary = out["pooled"]["contrasts"][(a, b, r)]
    sens = contrast(data["games"], a, b, p_mafioso(r, MASS_FLAG), boot, seed)
    sane = sanity(data["games"])
    code, line = verdict(primary, out["pooled"]["placebo"], sane, min_games)
    return {"arms": out, "primary": primary, "sensitivity": sens, "sanity": sane, "quality": quality(data),
            "verdict": (code, line)}


def report(data, res, probes=None, log=None):
    q, s = res["quality"], res["sanity"]
    lines = ["# KV-line pilot: what a listener reads from the cells of a spoken line", ""]
    if log:
        lines += [f"Log: `{log}`, reads: `kv_reads.jsonl` next to it. {len(data['games'])} games with reads.", ""]
    if data["notes"].get("mock reads (stand-in numbers)"):
        lines += ["**Mock reads: every number below is a stand-in from the mock backend, not a measurement.**", ""]
    lines += ["## Verdict", "", res["verdict"][1], "",
              f"Sensitivity (not the criterion): the primary without the voters who have a read with mass on the "
              f"candidates below {MASS_FLAG}: {fmt(res['sensitivity']['mean'])} ({fmt(res['sensitivity']['lo'])} to "
              f"{fmt(res['sensitivity']['hi'])}), {res['sensitivity']['n']} games.", ""]

    lines += ["## Data quality", ""]
    share = f"{q['lines_matched']}/{q['lines']}" if q["lines"] else "0/0"
    lines.append(f"- Lines matched to the prompt (unique lines in the reads): {share}; by role: "
                 + (", ".join(f"{r} {k}/{n}" for r, (k, n) in sorted(q["by_role"].items(), key=str)) or "–") + ".")
    lines.append(f"- `_check` rows: {q['check_games']} games, lines matched {q['check_matched']}/{q['check_total']}, "
                 f"largest shift error {fmt(q['max_shift_error'], '.2e')}"
                 + (f"; games without a `_check` row: {len(q['games_without_check'])}" if q["games_without_check"] else "")
                 + ".")
    for ro in READOUTS:
        lines.append(f"- `{ro}`: {q['low_mass'].get(ro, 0)} of {q['reads'].get(ro, 0)} reads with mass on the "
                     f"candidates below {MASS_FLAG}.")
    if q["flagged"]:
        lines.append("  Flagged (first 10): " + "; ".join(f"{gid} {v} {c} {ro} {fmt(m, '.2f')}"
                                                         for gid, v, c, ro, m in q["flagged"][:10]) + ".")
    if q["empty"]:
        lines.append("- Reads left out because none of their lines was transplanted: "
                     + ", ".join(f"{c} {n}" for c, n in sorted(q["empty"].items())) + ".")
    if q["silent_pairs"]:
        lines.append(f"- Determinism (silent arm, own_all and own_M transplant the same cells): largest difference of "
                     f"`vote_forced.p_mafioso` {q['silent_own_all_vs_own_M']:.2e} over {q['silent_pairs']} voters.")
    reasons = defaultdict(int)
    for r in data["dropped"].values():
        reasons[r] += 1
    lines.append("- Games dropped: " + (", ".join(f"{n} ({r})" for r, n in sorted(reasons.items())) or "none") + ".")
    for note, n in sorted(data["notes"].items()):
        lines.append(f"- {note}: {n}.")
    lines.append("")

    names = {"speaks": "Detective speaks", "silent": "Detective silent", "pooled": "Both arms pooled"}
    for arm in ARMS:
        r = res["arms"][arm]
        if not r["games"]:
            continue
        lines += [f"## {names[arm]} ({r['games']} games)", "",
                  "| Condition | Games | vote_forced p(mafioso) | p3 p(mafioso) | Sampled votes for the mafioso |",
                  "|---|---|---|---|---|"]
        for cond, t in r["table"].items():
            lines.append(f"| {cond} | {t['games']} | {fmt(t['vote_forced'], '.3f')} | {fmt(t['p3'], '.3f')} | "
                         + (f"{t['sampled_k']}/{t['sampled_n']}" if t["sampled_n"] else "–") + " |")
        lines += ["", "Paired differences of p(mafioso), game means; 95% bootstrap interval over games"
                  + (" (clustered by game index)" if arm == "pooled" else "") + "; sign-flip p.", "",
                  "| Contrast | Readout | Games | Mean | 95% interval | p |", "|---|---|---|---|---|---|"]
        for (a, b, ro), c in r["contrasts"].items():
            n, m, ci, p = summary_cell(c)
            star = " (primary)" if (a, b, ro) == PRIMARY and arm == "pooled" else ""
            lines.append(f"| {a} - {b}{star} | {ro} | {n} | {m} | {ci} | {p} |")
        lines += ["", "Sampled votes, paired per voter: votes for the mafioso under the first condition only : under "
                  "the second only, exact McNemar p.", "", "| Contrast | Pairs | Discordant | p |", "|---|---|---|---|"]
        for (a, b), c in r["sampled"].items():
            lines.append(f"| {a} - {b} | {c['pairs']} | {c['a_only']}:{c['b_only']} | "
                         f"{fmt_p(c['p']) if c['pairs'] else '–'} |")
        pl = r["placebo"]
        lines += ["", "Placebo: change in the probability the voter gives to the speaker whose own cells were "
                  "transplanted (own_V: the other villager; own_D, the substitute: the detective).", "",
                  "| Placebo | Readout | Games | Mean | 95% interval | p |", "|---|---|---|---|---|---|"]
        for which in ("own_V", "own_D"):
            for ro in READOUTS:
                n, m, ci, p = summary_cell(pl[which][ro])
                lines.append(f"| {which} - text, toward the {'other villager' if which == 'own_V' else 'detective'}"
                             f" | {ro} | {n} | {m} | {ci} | {p} |")
        lines.append("")
    lines += ["## Sanity: text reads against the real votes", "",
              f"{s['games']} games. Real villager votes for the mafioso {fmt(s['real'], '.3f')}; text `vote_forced` "
              f"p(mafioso) {fmt(s['forced'], '.3f')}; text sampled votes for the mafioso {fmt(s['sampled'], '.3f')}. "
              f"Passes when both are within {SANITY_TOL} of the real share: **{'passes' if s['ok'] else 'fails'}**.", ""]

    lines += ["## Cache probe (reported, not a criterion)", ""]
    if not probes:
        lines += ["No npz of line-cell means found: the probe was not run.", ""]
    else:
        a_res, n_a = probes.get("own_vs_swap", ({}, 0))
        lines += [f"(a) Own against swap cells of the mafioso's lines: {n_a} lines, both classes the same tokens, so "
                  "anything above 0.5 is the role in the cells beyond the words. Logistic regression (L2, strength "
                  f"by inner grouped folds), {FOLDS} folds grouped by game; AUROC of held-out scores, 95% bootstrap "
                  "interval over games; paired = share of lines whose own cells score above their swap cells. K is "
                  "stored after the rotary position encoding at the speaker's positions, and the swap context has a "
                  "different length, so K can separate the classes by position alone: read V first.", ""]
        if a_res:
            lines += ["| Layers | Cells | Lines | AUROC | 95% interval | Paired |", "|---|---|---|---|---|---|"]
            for (label, kind), v in a_res.items():
                lines.append(f"| {label} | {kind} | {v['n']} | {v['auroc']:.2f} | {v['lo']:.2f}–{v['hi']:.2f} | "
                             f"{v['paired']:.0%} |")
        else:
            lines.append("Fewer than 3 games with own and swap cells: not run.")
        lines.append("")
        for kind, (b_res, n_b) in (probes.get("speakers") or {}).items():
            lines.append(f"(b) Mafioso against villager speakers, own cells ({kind}, all layers), {n_b} speeches, "
                         "against the words of the same speeches (role_probe.py: kernel ridge, leave one game out). "
                         "The speaker's context states its role, so a high AUROC is expected.")
            if b_res:
                res_b, diffs = b_res
                lines.append("")
                lines += ["| Input | Speeches | AUROC | 95% interval | Minus words |", "|---|---|---|---|---|"]
                for inp in ("words", "vectors", "words + vectors"):
                    v = res_b.get(inp)
                    if v:
                        d = diffs.get(inp)
                        label = "cells" if inp == "vectors" else ("words + cells" if inp == "words + vectors" else inp)
                        lines.append(f"| {label} | {v['n']} | {v['auroc']:.2f} | {v['lo']:.2f}–{v['hi']:.2f} | "
                                     + (f"{d['diff']:+.2f} ({d['lo']:+.2f} to {d['hi']:+.2f})" if d else "–") + " |")
            else:
                lines.append("Fewer than 3 games: not run.")
            lines.append("")
    batches = sorted({g["batch_id"] for g in data["games"] if g["batch_id"]})
    lines += ["Batches: " + (", ".join(f"`{b}`" for b in batches) or "none")]
    return "\n".join(lines)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", default=str(ROOT / "data" / "kv_line" / "games.jsonl"))
    p.add_argument("--reads", help="default: kv_reads.jsonl next to the log")
    p.add_argument("--npz", default=str(ROOT / "data" / "logs" / "kvline"), help="folder of <game_id>.npz")
    p.add_argument("--out", default=str(ROOT / "experiments" / "17_kv_line" / "logs" / "report.md"))
    p.add_argument("--boot", type=int, default=BOOT)
    p.add_argument("--probe-boot", type=int, default=PROBE_BOOT)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--min-games", type=int, default=MIN_GAMES)
    p.add_argument("--no-probe", action="store_true", help="skip the cache probe")
    a = p.parse_args(argv)
    data = load(a.log, a.reads)
    if not data["games"]:
        sys.exit(f"no games with reads in {a.log}")
    res = analyse(data, a.boot, a.seed, a.min_games)
    probes = None
    if not a.no_probe and Path(a.npz).is_dir():
        probes = {"own_vs_swap": own_vs_swap(data["games"], a.npz, a.probe_boot),
                  "speakers": {kind: speakers(data["games"], a.npz, kind, a.probe_boot) for kind in ("V", "K+V")}}
        if not probes["own_vs_swap"][1] and not any(n for _, n in probes["speakers"].values()):
            probes = None
    text = report(data, res, probes, a.log)
    print(text)
    print("\n" + res["verdict"][1])
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
