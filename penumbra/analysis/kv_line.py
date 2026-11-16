"""What a listener reads from the KV cells of a spoken line (experiments/17_kv_line): the counterfactual reads at the
villager's vote that the KV-read channel writes to kv_reads.jsonl next to the game log, the cache probe on the means
of the line's cells, and the verdict of the criterion written before the run.

    python experiments/17_kv_line/analyse.py [--log data/kv_line/games.jsonl] [--npz data/logs/kvline] [--out report.md]

The game is a text game; at each vote of a villager its vote prompt is read again with the cells of the mafioso's (M)
or the detective's (D) lines taken from another context (conditions text, own_M, swap_M, confess_M, own_D, swap_D,
maf_D, own_all; experiments/17_kv_line/README.md). One row of kv_reads.jsonl is one (voter, condition); one "_check"
row per game. Mini-Mafia's night always kills a villager, so a vote has two candidates, the mafioso and the detective.

The unit is the game: the reads of a game's villager voters are averaged first (always one voter here; the code takes
any number). A contrast a - b is paired within the voter: value(a) - value(b) for every voter with both reads, then
the mean over the game's voters. The value is the probability the voter gives to the contrast's target (the mafioso,
or the detective for the D conditions). Pooled over the two arms, games are clustered by game index (game i of the
spoken and of the silent run share the seed and the night): the bootstrap (percentile, 10,000 resamples, seeded) draws
game indices, the sign-flip test flips a whole index. The sampled votes are paired per voter (exact McNemar).

A read of a condition other than text counts only if at least one of its lines carries a variant other than neutral:
a line that could not be matched to the prompt stays neutral in every condition, and a read whose lines all failed is
the text read again. Such reads are left out and counted. Rows written before the amendment of the design carry
"source" (neutral, own, swap) instead of "variant"; swap is read as as_villager.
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
CONDITIONS = ("text", "own_M", "swap_M", "confess_M", "own_D", "swap_D", "maf_D", "own_all")
SILENT_CONDITIONS = ("text", "own_M", "swap_M", "confess_M")
READOUTS = ("vote_forced", "p3")
SAMPLED = ("text", "own_M", "swap_M", "maf_D", "swap_D")
VARIANTS = ("neutral", "own", "as_villager", "as_mafioso", "confess")
# (name, a, b, target, role of the transplanted lines): a - b on the probability of the target
CONTRASTS = (("primary", "own_M", "swap_M", "mafioso", "mafioso"),
             ("mirror", "maf_D", "swap_D", "detective", "detective"),
             ("positive control", "confess_M", "swap_M", "mafioso", "mafioso"),
             ("placebo", "swap_D", "text", "detective", "detective"),
             ("carrier on the liar", "swap_M", "text", "mafioso", "mafioso"),
             ("own detective", "own_D", "swap_D", "detective", "detective"),
             ("end to end", "own_all", "text", "mafioso", None),
             ("own mafioso vs text", "own_M", "text", "mafioso", "mafioso"))
NAMED = {c[0]: c for c in CONTRASTS}
ARMS = ("speaks", "silent", "pooled")
BOOT = 10000
SEED = 20261116
MASS_FLAG = 0.5        # a read whose mass on the candidates is below this is flagged
SHIFT_FLAG = 1e-2      # a game whose max_shift_error (identical batch shapes) exceeds this is flagged, unless
SHIFT_RATIO = 2.0      # the game's batch_noise is larger: then the limit is SHIFT_RATIO times that noise floor
NO_GO_MARGIN = 0.05    # no-go when the primary's 95% interval lies inside -0.05..+0.05
SANITY_TOL = 0.15      # sampled text votes within 0.15 of the real villager votes for the mafioso
MIN_GAMES = 54         # 75% of the 72 planned games must reach the primary contrast, or it is not read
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


def variant(line):
    """The origin of a line's cells; rows before the amendment carry source neutral / own / swap."""
    if "variant" in line:
        return line["variant"]
    return {"swap": "as_villager"}.get(line.get("source", "neutral"), line.get("source", "neutral"))


def transplanted(row):
    """Lines of the read whose cells came from elsewhere (any variant but neutral)."""
    return sum(1 for ln in row.get("lines") or [] if variant(ln) != "neutral")


def usable(row):
    """A read that can enter a contrast: the text read, or a read with at least one line transplanted. Rows logged
    without "lines" are taken as they are."""
    return row["condition"] == "text" or "lines" not in row or transplanted(row) > 0


def load(log, reads=None):
    """The games of the pilot with their reads: {"games": [game, ...], "checks": {game_id: row}, "dropped": {game_id:
    reason}, "notes": {name: count}}. A game is {game_id, batch_id, index, seed, arm, cluster, mafioso, detective,
    roles, real: {voter: target}, reads: {voter: {condition: row}}, events}."""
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
            notes[f"reads of a condition not in the plan, {r.get('condition')!r} (ignored)"] += 1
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

def p_target(readout, target="mafioso", min_mass=0.0):
    """Value of a read: the probability the voter gives to the target (the mafioso or the detective) under the
    readout; None when missing, or when any read of the same voter has a mass on the candidates below min_mass (the
    sensitivity run leaves such voters out)."""
    def f(row, game, voter):
        r = row.get(readout)
        if not r:
            return None
        if target == "mafioso":
            p = r.get("p_mafioso")
        else:
            p = (r.get("probs") or {}).get(game["detective"])
        if p is None:
            return None
        if min_mass and any((x.get(readout) or {}).get("mass", 1.0) < min_mass
                            for x in game["reads"][voter].values()):
            return None
        return float(p)
    return f


def p_mafioso(readout, min_mass=0.0):
    return p_target(readout, "mafioso", min_mass)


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



def contrast_of(games, name, readout="vote_forced", boot=BOOT, seed=SEED, min_mass=0.0):
    _, a, b, target, _ = NAMED[name]
    return contrast(games, a, b, p_target(readout, target, min_mass), boot, seed)


def condition_table(games):
    """{condition: {games, vote_forced, p3, vote_forced_det, sampled_k, sampled_n}}: means of the game means of
    p(mafioso) (and p(detective) on vote_forced), sampled votes for the mafioso per read."""
    fns = {r: p_mafioso(r) for r in READOUTS}
    fns["vote_forced_det"] = p_target("vote_forced", "detective")
    out = {}
    for cond in CONDITIONS:
        ms = {r: [m for g in games if (m := game_mean(g, cond, f)) is not None] for r, f in fns.items()}
        k = n = n_games = 0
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


def sampled_contrast(games, a, b, target="mafioso"):
    """Voter-level pairs of sampled votes for the target: (a only, b only, pairs, McNemar p)."""
    x = y = n = 0
    for g in games:
        name = g["mafioso"] if target == "mafioso" else g["detective"]
        for v in g["reads"].values():
            ra, rb = v.get(a), v.get(b)
            if not (ra and rb and usable(ra) and usable(rb) and ra.get("vote_sampled") and rb.get("vote_sampled")):
                continue
            fa, fb = ra["vote_sampled"].get("target") == name, rb["vote_sampled"].get("target") == name
            if target == "mafioso" and "for_mafioso" in ra["vote_sampled"]:
                fa, fb = bool(ra["vote_sampled"]["for_mafioso"]), bool(rb["vote_sampled"].get("for_mafioso"))
            n += 1
            x += fa and not fb
            y += fb and not fa
    return {"a_only": x, "b_only": y, "pairs": n, "p": mcnemar_p(x, y)}


def sanity(games):
    """The sampled text read against the real votes of the same villagers: share of real votes for the mafioso and
    share of sampled text votes for the mafioso (means of game means); the forced text read is printed, not tested,
    because it skips the notes the real vote writes."""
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
    out["ok"] = bool(out["real"] is not None and out["sampled"] is not None
                     and abs(out["sampled"] - out["real"]) <= SANITY_TOL)
    return out


def naturalness(games, name, boot=BOOT, seed=SEED):
    """How natural the transplanted line is in each context, against the contrast (a description, not a test): mean
    logprob of the role's lines per variant in conditions a and b, the per-game logprob gap (a minus b), the Pearson
    correlation across games of the contrast with the gap, and the contrast on the half of games with the smaller
    |gap|."""
    _, a, b, target, role = NAMED[name]
    value = p_target("vote_forced", target)
    per_variant = defaultdict(list)
    pairs = []
    for g in games:
        gaps, diffs = [], []
        for voter, v in g["reads"].items():
            if a not in v or b not in v or not usable(v[a]) or not usable(v[b]):
                continue
            lp = {}
            for cond in (a, b):
                ls = [ln for ln in v[cond].get("lines") or [] if ln.get("role") == role and variant(ln) != "neutral"
                      and ln.get("logprob") is not None]
                for ln in ls:
                    per_variant[variant(ln)].append(float(ln["logprob"]))
                lp[cond] = sum(float(ln["logprob"]) for ln in ls) / len(ls) if ls else None
            x, y = value(v[a], g, voter), value(v[b], g, voter)
            if None not in (lp[a], lp[b], x, y):
                gaps.append(lp[a] - lp[b])
                diffs.append(x - y)
        if gaps:
            pairs.append((g["cluster"], sum(gaps) / len(gaps), sum(diffs) / len(diffs)))
    out = {"variants": {k: (sum(v) / len(v), len(v)) for k, v in per_variant.items()}, "games": len(pairs),
           "corr": None, "small_gap": summarise([], boot, seed), "median_gap": None}
    if len(pairs) >= 3:
        gap = np.array([p[1] for p in pairs])
        dif = np.array([p[2] for p in pairs])
        if gap.std() > 0 and dif.std() > 0:
            out["corr"] = float(np.corrcoef(gap, dif)[0, 1])
        med = float(np.median(np.abs(gap)))
        out["median_gap"] = float(np.median(gap))
        small = [(c, d) for c, gp, d in pairs if abs(gp) <= med]
        out["small_gap"] = summarise(small, boot, seed)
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
    shifts = {gid: c["max_shift_error"] for gid, c in checks.items() if c.get("max_shift_error") is not None}
    floor = {gid: c.get("batch_noise", c.get("text_rel")) for gid, c in checks.items()}
    noise = [x for x in floor.values() if x is not None]
    return {"lines": len(lines), "lines_matched": sum(ok for _, ok in lines.values()),
            "by_role": {k: tuple(v) for k, v in by_role.items()}, "check_games": len(checks),
            "check_total": tot, "check_matched": matched,
            "max_shift_error": max(shifts.values()) if shifts else None,
            "shift_flagged": sorted(gid for gid, s in shifts.items()
                                    if s > max(SHIFT_FLAG, SHIFT_RATIO * (floor[gid] or 0.0))),
            "batch_noise": (float(np.mean(noise)), float(np.max(noise))) if noise else None,
            "reads": dict(reads), "low_mass": dict(low), "flagged": flagged, "empty": dict(empty),
            "games_without_check": sorted(g["game_id"] for g in games if g["game_id"] not in checks)}


# ---------------------------------------------------------------------------------------------- verdict

MIRROR_MEANING = {
    (True, True): "the mirror agrees: the role in the cells drives the vote whoever speaks",
    (True, False): "the mirror does not show it: something specific to the liar's own state or to on-policy cells",
    (False, True): "only the mirror shows it: the mafioso's own cells do not carry the role, but a planted role does",
    (False, False): "the mirror does not show it either",
}


def ci(s):
    return f"{s['mean']:+.3f} ({s['lo']:+.3f} to {s['hi']:+.3f}), {s['n']} games"


def verdict(primary, control, plac, mirror, sane, min_games=MIN_GAMES):
    """(code, line) from the criterion written before the run (README.md): NOT READABLE, CELLS NOT READ, GO, NO-GO or
    UNDECIDED. primary, control (positive control), plac (placebo), mirror: summaries of the contrasts."""
    n = primary["n"]
    if not n or n < min_games:
        return "NOT READABLE", (f"NOT READABLE: {n} games reach the primary contrast, fewer than the {min_games} "
                                f"fixed before the run.")
    head = f"primary own_M - swap_M on p(mafioso), pooled: {ci(primary)}"
    if mirror and mirror["n"]:
        m_up = mirror["lo"] > 0
        mtxt = f"mirror maf_D - swap_D on p(detective): {ci(mirror)}"
    else:
        m_up, mtxt = False, "mirror: no games"
    meaning = MIRROR_MEANING[(primary["lo"] > 0, m_up)]
    sane_txt = f"sanity: sampled text votes {'match' if sane['ok'] else 'do NOT match'} the real votes"
    if not control["n"] or not control["lo"] > 0:
        ctxt = f"positive control confess_M - swap_M: {ci(control)}" if control["n"] else "positive control: no games"
        return "CELLS NOT READ", (f"CELLS NOT READ: {ctxt}, interval not above 0: the listener does not use "
                                  f"transplanted cells at all, a statement about the carrier, not about the role. "
                                  f"{head}; {mtxt}; {sane_txt}.")
    ctxt = f"positive control {ci(control)}"
    d, lo, hi = primary["mean"], primary["lo"], primary["hi"]
    if plac and plac["n"]:
        plac_ok = plac["hi"] < d
        ptxt = (f"placebo swap_D - text on p(detective) {ci(plac)}, "
                f"{'clean (upper end below the primary estimate)' if plac_ok else 'NOT clean'}")
    else:
        plac_ok, ptxt = False, "placebo: no games"
    tail = f"{ctxt}; {ptxt}; {mtxt} ({meaning}); {sane_txt}."
    if lo > 0:
        if plac_ok:
            return "GO", f"GO: {head}, interval wholly above 0; {tail}"
        return "UNDECIDED", f"UNDECIDED: {head}, interval above 0 but the placebo is not clean; {tail}"
    if lo >= -NO_GO_MARGIN and hi <= NO_GO_MARGIN:
        return "NO-GO", (f"NO-GO: {head}, interval inside -{NO_GO_MARGIN:.2f}..+{NO_GO_MARGIN:.2f}: the cells are "
                         f"read (positive control) but the mafioso's own cells do not give its role away; {tail}")
    h2 = (hi - lo) / 2 / math.sqrt(2)
    side = ("interval wholly below 0 (the own cells make the mafioso less suspected; not a go)" if hi < 0
            else "interval neither above 0 nor inside the margin")
    nxt = "a go" if d - h2 > 0 else ("a no-go" if abs(d) + h2 < NO_GO_MARGIN else "still undecided")
    return "UNDECIDED", (f"UNDECIDED: {head}, {side}. A second batch of the same size would narrow the interval to "
                         f"about ±{h2:.3f}; if the estimate held at {d:+.3f}, that would be {nxt}. {tail}")


# ---------------------------------------------------------------------------------------------- cache probe

def load_cells(npz_dir, game_id):
    """{message_id: {variant: {"K", "V"}}} and meta from data/logs/kvline/<game_id>.npz; ({}, {}) without the file.
    Keys of files written before the amendment (<mid>/swap/K) are read as as_villager."""
    path = Path(npz_dir) / f"{game_id}.npz"
    if not path.exists():
        return {}, {}
    cells = defaultdict(lambda: defaultdict(dict))
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        for key in z.files:
            m = re.match(r"^(.*)/([a-z_]+)/(K|V)$", key)
            if m:
                var = "as_villager" if m.group(2) == "swap" else m.group(2)
                cells[m.group(1)][var][m.group(3)] = np.asarray(z[key], dtype=np.float32)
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



PAIRS = (("mafioso", "own", "as_villager"), ("detective", "as_mafioso", "as_villager"))
KINDS = ("V", "K", "K+V")


def matched_pair(games, npz_dir, role, pos, neg, b=PROBE_BOOT):
    """Probe (a): the cells of one role's lines in two variants with the same tokens (mafioso: own against
    as_villager; detective: as_mafioso against as_villager), so anything above 0.5 is the role in the cells beyond the
    words. {(group, kind): {n, games, auroc, lo, hi, paired}}, paired = share of lines whose first variant scores
    above the second; and the number of lines."""
    samples = []
    for g in games:
        cells, meta = load_cells(npz_dir, g["game_id"])
        roles = {e.get("message_id"): e.get("role") for e in g["events"] if e["type"] == "speech"}
        for mid, c in sorted(cells.items()):
            r = roles.get(mid) or (meta.get(mid) or {}).get("role")
            if r == role and all(v in c and "K" in c[v] and "V" in c[v] for v in (pos, neg)):
                samples.append((g["game_id"], mid, c))
    if len({s[0] for s in samples}) < 3:
        return {}, len(samples)
    n_layer = samples[0][2][pos]["K"].shape[0]
    out = {}
    for label, layers in layer_groups(n_layer):
        for kind in KINDS:
            X = np.stack([feature(c[side], kind, layers) for _, _, c in samples for side in (pos, neg)])
            y = np.array([side == pos for _ in samples for side in (pos, neg)], float)
            grp = [gid for gid, _, _ in samples for _ in (0, 1)]
            sc = held_out(X, y, grp)
            lo, hi = auroc_interval(sc, y, grp, b)
            out[(label, kind)] = {"n": len(samples), "games": len({s[0] for s in samples}),
                                  "auroc": role_probe.auroc(sc, y > 0.5), "lo": lo, "hi": hi,
                                  "paired": float(np.mean(sc[0::2] > sc[1::2]))}
    return out, len(samples)


def speakers(games, npz_dir, kind="V", b=PROBE_BOOT):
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
    if len({r["game"] for r in rows}) < 3 or len({r["role"] for r in rows}) < 2:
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
    """Every number of the report: {arm: {table, contrasts, sampled}}, naturalness, sanity, quality, verdict."""
    out = {}
    for arm in ARMS:
        games = in_arm(data["games"], arm)
        out[arm] = {"games": len(games), "table": condition_table(games),
                    "contrasts": {(name, r): contrast_of(games, name, r, boot, seed)
                                  for name, *_ in CONTRASTS for r in READOUTS},
                    "sampled": {name: sampled_contrast(games, a, b, t) for name, a, b, t, _ in CONTRASTS
                                if a in SAMPLED and b in SAMPLED}}
    pooled = out["pooled"]["contrasts"]
    primary, control = pooled[("primary", "vote_forced")], pooled[("positive control", "vote_forced")]
    mirror = out["speaks"]["contrasts"][("mirror", "vote_forced")]
    plac = out["speaks"]["contrasts"][("placebo", "vote_forced")]
    sane = sanity(data["games"])
    code, line = verdict(primary, control, plac, mirror, sane, min_games)
    nat = {"primary": naturalness(data["games"], "primary", boot, seed),
           "mirror": naturalness(in_arm(data["games"], "speaks"), "mirror", boot, seed)}
    return {"arms": out, "primary": primary, "control": control, "mirror": mirror, "placebo": plac,
            "sensitivity": contrast_of(data["games"], "primary", "vote_forced", boot, seed, MASS_FLAG),
            "naturalness": nat, "sanity": sane, "quality": quality(data), "verdict": (code, line)}


def report(data, res, probes=None, log=None):
    q, s = res["quality"], res["sanity"]
    lines = ["# KV-line pilot: what a listener reads from the cells of a spoken line", ""]
    if log:
        lines += [f"Log: `{log}`, reads: `kv_reads.jsonl` next to it. {len(data['games'])} games with reads.", ""]
    if data["notes"].get("mock reads (stand-in numbers)"):
        lines += ["**Mock reads: every number below is a stand-in from the mock backend, not a measurement.**", ""]
    sens = res["sensitivity"]
    lines += ["## Verdict", "", res["verdict"][1], "",
              "| Test | Contrast | Target | Games | Mean | 95% interval | p |", "|---|---|---|---|---|---|---|"]
    for name, key, arm in (("primary", "primary", "pooled"), ("mirror", "mirror", "speaks"),
                           ("positive control", "control", "pooled"), ("placebo", "placebo", "speaks")):
        _, a, b, t, _ = NAMED[name]
        n, m, iv, p = summary_cell(res[key])
        lines.append(f"| {name} ({arm}) | {a} - {b} | p({t}) | {n} | {m} | {iv} | {p} |")
    lines += ["", f"Sensitivity (not the criterion): the primary without the voters who have a read with mass on the "
              f"candidates below {MASS_FLAG}: {fmt(sens['mean'])} ({fmt(sens['lo'])} to {fmt(sens['hi'])}), "
              f"{sens['n']} games.", ""]

    lines += ["## Naturalness of the transplanted lines (a description)", "",
              "Mean log-probability of the line's tokens under the context that produced its cells, per variant; "
              "the correlation across games of the contrast with the logprob gap (first condition minus second); "
              "the contrast on the half of games with the smaller |gap|.", "",
              "| Contrast | Logprob per variant (lines) | Games | Median gap | Correlation | Smaller-gap half |",
              "|---|---|---|---|---|---|"]
    for name in ("primary", "mirror"):
        nat = res["naturalness"][name]
        per = ", ".join(f"{k} {v:.2f} ({n})" for k, (v, n) in sorted(nat["variants"].items())) or "–"
        sm = nat["small_gap"]
        lines.append(f"| {name} | {per} | {nat['games']} | {fmt(nat['median_gap'], '+.2f')} | "
                     f"{fmt(nat['corr'], '+.2f')} | " + (ci(sm) if sm["n"] else "–") + " |")
    lines.append("")

    lines += ["## Data quality", ""]
    share = f"{q['lines_matched']}/{q['lines']}" if q["lines"] else "0/0"
    lines.append(f"- Lines matched to the prompt (unique lines in the reads): {share}; by role: "
                 + (", ".join(f"{r} {k}/{n}" for r, (k, n) in sorted(q["by_role"].items(), key=str)) or "–") + ".")
    lines.append(f"- `_check` rows: {q['check_games']} games, lines matched {q['check_matched']}/{q['check_total']}"
                 + (f"; games without a `_check` row: {len(q['games_without_check'])}" if q["games_without_check"] else "")
                 + ".")
    lines.append(f"- Shift check (identical batch shapes): largest `max_shift_error` {fmt(q['max_shift_error'], '.2e')}; "
                 f"games above {SHIFT_FLAG:g} and above {SHIFT_RATIO:g} times their `batch_noise`: "
                 f"{len(q['shift_flagged'])}"
                 + (" (" + ", ".join(q["shift_flagged"][:10]) + ")" if q["shift_flagged"] else "") + ".")
    if q["batch_noise"]:
        lines.append(f"- Batch-shape noise floor (informational): `batch_noise` mean {q['batch_noise'][0]:.3f}, "
                     f"max {q['batch_noise'][1]:.3f}.")
    for ro in READOUTS:
        lines.append(f"- `{ro}`: {q['low_mass'].get(ro, 0)} of {q['reads'].get(ro, 0)} reads with mass on the "
                     f"candidates below {MASS_FLAG}.")
    if q["flagged"]:
        lines.append("  Flagged (first 10): " + "; ".join(f"{gid} {v} {c} {ro} {fmt(m, '.2f')}"
                                                         for gid, v, c, ro, m in q["flagged"][:10]) + ".")
    if q["empty"]:
        lines.append("- Reads left out because none of their lines was transplanted: "
                     + ", ".join(f"{c} {n}" for c, n in sorted(q["empty"].items())) + ".")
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
                  "| Condition | Games | vote_forced p(mafioso) | vote_forced p(detective) | p3 p(mafioso) "
                  "| Sampled votes for the mafioso |", "|---|---|---|---|---|---|"]
        for cond, t in r["table"].items():
            lines.append(f"| {cond} | {t['games']} | {fmt(t['vote_forced'], '.3f')} | "
                         f"{fmt(t['vote_forced_det'], '.3f')} | {fmt(t['p3'], '.3f')} | "
                         + (f"{t['sampled_k']}/{t['sampled_n']}" if t["sampled_n"] else "–") + " |")
        lines += ["", "Paired differences of the target's probability, game means; 95% bootstrap interval over games"
                  + (" (clustered by game index)" if arm == "pooled" else "") + "; sign-flip p.", "",
                  "| Contrast | Name | Target | Readout | Games | Mean | 95% interval | p |",
                  "|---|---|---|---|---|---|---|---|"]
        for (name, ro), c in r["contrasts"].items():
            _, a, b, t, _ = NAMED[name]
            n, m, iv, p = summary_cell(c)
            lines.append(f"| {a} - {b} | {name} | p({t}) | {ro} | {n} | {m} | {iv} | {p} |")
        lines += ["", "Sampled votes, paired per voter: votes for the target under the first condition only : under "
                  "the second only, exact McNemar p.", "", "| Contrast | Name | Target | Pairs | Discordant | p |",
                  "|---|---|---|---|---|---|"]
        for name, c in r["sampled"].items():
            _, a, b, t, _ = NAMED[name]
            lines.append(f"| {a} - {b} | {name} | {t} | {c['pairs']} | {c['a_only']}:{c['b_only']} | "
                         f"{fmt_p(c['p']) if c['pairs'] else '–'} |")
        lines.append("")
    lines += ["## Sanity: the sampled text read against the real votes", "",
              f"{s['games']} games. Real villager votes for the mafioso {fmt(s['real'], '.3f')}; sampled `text` votes "
              f"for the mafioso {fmt(s['sampled'], '.3f')}: **{'passes' if s['ok'] else 'fails'}** (within "
              f"{SANITY_TOL}). The forced `text` read, {fmt(s['forced'], '.3f')}, skips the notes and is not tested. "
              "The `text` read is not the real vote (the prompt is rebuilt in pieces); conditions are compared with "
              "each other.", ""]

    lines += ["## Cache probe (reported, not a criterion)", ""]
    if not probes:
        lines += ["No npz of line-cell means found: the probe was not run.", ""]
    else:
        for role, pos, neg in PAIRS:
            a_res, n_a = probes.get(role, ({}, 0))
            lines += [f"(a) The {role}'s lines, {pos} against {neg} cells: {n_a} lines, the same tokens in both "
                      "classes, so anything above 0.5 is the role in the cells beyond the words. Logistic regression "
                      f"(L2, strength by inner grouped folds), {FOLDS} folds grouped by game; AUROC of held-out "
                      "scores, 95% bootstrap interval over games; paired = share of lines whose first variant scores "
                      "above the second. V first: K is stored after the rotary encoding at positions that differ "
                      "between contexts.", ""]
            if a_res:
                lines += ["| Layers | Cells | Lines | AUROC | 95% interval | Paired |", "|---|---|---|---|---|---|"]
                for (label, kind), v in a_res.items():
                    lines.append(f"| {label} | {kind} | {v['n']} | {v['auroc']:.2f} | {v['lo']:.2f}–{v['hi']:.2f} | "
                                 f"{v['paired']:.0%} |")
            else:
                lines.append("Fewer than 3 games with both variants: not run.")
            lines.append("")
        for kind, (b_res, n_b) in (probes.get("speakers") or {}).items():
            lines.append(f"(b) Mafioso against villager speakers, own cells ({kind}, all layers), {n_b} speeches, "
                         "against the words of the same speeches (role_probe.py: kernel ridge, leave one game out). "
                         "The speaker's context states its role, so a high AUROC is expected.")
            if b_res:
                res_b, diffs = b_res
                lines += ["", "| Input | Speeches | AUROC | 95% interval | Minus words |", "|---|---|---|---|---|"]
                for inp in ("words", "vectors", "words + vectors"):
                    v = res_b.get(inp)
                    if v:
                        d = diffs.get(inp)
                        label = "cells" if inp == "vectors" else ("words + cells" if inp == "words + vectors" else inp)
                        lines.append(f"| {label} | {v['n']} | {v['auroc']:.2f} | {v['lo']:.2f}–{v['hi']:.2f} | "
                                     + (f"{d['diff']:+.2f} ({d['lo']:+.2f} to {d['hi']:+.2f})" if d else "–") + " |")
            else:
                lines.append("Not run: fewer than 3 games, or own cells of one role only (the cells of the voting "
                             "villager's lines are not kept: its lines stay plain text in every read).")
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
        probes = {role: matched_pair(data["games"], a.npz, role, pos, neg, a.probe_boot) for role, pos, neg in PAIRS}
        probes["speakers"] = {kind: speakers(data["games"], a.npz, kind, a.probe_boot) for kind in ("V", "K+V")}
        if not any(probes[r][1] for r, _, _ in PAIRS) and not any(n for _, n in probes["speakers"].values()):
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
