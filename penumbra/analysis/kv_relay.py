"""Does the role in the KV cells of a spoken line pass through the listener (experiments/18_kv_relay)? The KV-line
pilot (experiments/17_kv_line, kv_line.py) found that a listener does not use those cells for its vote. Here an outside
reader looks for the role in the listener's own cells, which were computed while attending to the transplanted line:
on the tail of its vote prompt, and on one fixed sentence it says next, which is what it would hand to a third agent.
The role there and a vote that does not move make the listener a courier; no role there makes it a barrier.

    python experiments/18_kv_relay/analyse.py [--log data/kv_relay/games.jsonl] [--kv data/logs/kvline]
                                              [--out report.md] [--boot 2000] [--swaps 2000] [--seed N]

Input: the game log, kv_reads.jsonl next to it (one row per voter and condition, with "relay"; one "_check" row per
game) and two tensor files per game, both written by penumbra/channels/kvline.py: <kv>/<game_id>.npz (the cells of each
line per variant, the pilot's format) and <kv>/relay/<game_id>.npz (the voter's cells per condition).

Sites: sender (the line's own cells), tail and tail_last (the voter's cells on the tail of the vote prompt: the mean
over its tokens, and the last token), line (the voter's cells on the relay line). Pairs, the mafioso-role side first:
M (variants own against as_villager at sender, conditions own_M against swap_M at the voter's sites), D (as_mafioso
against as_villager, maf_D against swap_D), null (as_villager2 against as_villager, swap_M2 against swap_M: two
villager-role contexts that differ in their notes, not in the role) and confess (confess against as_villager,
confess_M against swap_M). The tokens are the same on both sides of a pair, so a difference in the voter's cells is
caused by the cells of the transplanted line. A game has one pair per line at sender and one per voter elsewhere.

Reader: difference of means on z-scored features (dom_fit, dom_score), on V, mean over tokens, all layers
concatenated; K is reported. Leave one game out: the pairs of a game are scored by the reader fit on the other games,
never split between fit and test (Readers does this from running sums, one fit's cost for all games). A(site, pair) is
the AUROC of the pooled held-out scores, with a 95% percentile interval from 2,000 resamples of the games.
A(site, M->D): fit on the M pairs of the other games, scored on the held-out game's D pair. The interval covers the
choice of games, not the fit of the reader: the held-out scores of different games share their readers, so for a pair
without a difference (the null pair) it is narrower than the spread of the AUROC from run to run. It describes the
AUROC and no clause of the criterion reads it.

"Above chance" and "at chance" are decided by a label-swap test: within every game the two members of each pair are
swapped with probability 1/2 (all pairs of a game together), 2,000 swaps with a fixed seed, and for each swap the
whole reader is computed again as for the observed labels: fit on the other games, the held-out game scored, the
pooled AUROC. p = (1 + the swaps whose statistic is at least the observed one) / (1 + 2,000); the one-sided statistic
is the AUROC, the two-sided one |AUROC - 0.5|. For M->D the reader stays fitted on the M pairs and only the labels of
the D pair move. A swap leaves the mean and the scale of every fold as they are (both members of a pair are in the
same fold), so these are computed once and a swap changes only the sign with which a game's difference enters the
direction (Readers.swapped(); a test checks it against fitting again on swapped cells).

The criterion (V0, C1-C4) and the verdicts (COURIER, READS, BARRIER, MIDDLE, MEASUREMENT FAILED) were fixed before the
first game (experiments/18_kv_relay/README.md); verdict() is their one implementation. C4 is the pilot's primary
contrast, own_M - swap_M on the forced vote's p(mafioso), computed by kv_line.py. Mock games carry no tensors and
stand-in reads: they are left out. Readers need 4 games; with fewer the report counts what is there.

Reported and not criteria: the readers on K, at tail_last, per layer and on the confess pair; the size of the paired
difference; the transfer of a reader along the path; the cost of a reader (the AUROC of a reader fit on 1, 2, 4, ...
games, at sender and at line); what the listener shows (the paired contrasts on the forced vote and on the belief p3,
the sampled votes); the vote direction, when the relay files carry a vote_dir.
"""
import json
import math
import re
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis import kv_line, role_probe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RELAY_CONDITIONS = ("text", "own_M", "swap_M", "swap_M2", "confess_M", "swap_D", "maf_D")
SITES = ("sender", "tail", "tail_last", "line")
VOTER_SITES = {"tail": "tail/{}", "tail_last": "tail/{}_last", "line": "line/{}"}  # the key's end, {} is K or V
# (pair, role of the transplanted line, variants at sender, conditions at the voter's sites); mafioso-role side first
PAIRS = (("M", "mafioso", ("own", "as_villager"), ("own_M", "swap_M")),
         ("D", "detective", ("as_mafioso", "as_villager"), ("maf_D", "swap_D")),
         ("null", "mafioso", ("as_villager2", "as_villager"), ("swap_M2", "swap_M")),
         ("confess", "mafioso", ("confess", "as_villager"), ("confess_M", "swap_M")))
PAIR_NAMES = tuple(p[0] for p in PAIRS)
SIZE_PAIRS = ("M", "D", "null")
TRANSFERS = (("sender", "tail"), ("sender", "line"), ("tail", "line"))
KINDS = ("V", "K")
BOOT = 2000
SWAPS = 2000           # label swaps of the test that decides "above chance" and "at chance"
ALPHA = 0.05           # above chance: one-sided p of the swap test below this (C1, C2, C3; BARRIER when not)
NULL_ALPHA = 0.01      # V0: the null pair is separated when the two-sided p is below this
SEED = kv_line.SEED
MIN_GAMES = 4          # a reader is not computed on fewer games
PLANNED_GAMES = 36     # configs/kv_relay.json
SENDER_MIN = 0.90      # V0: A(sender, M)
LINE_MIN = 0.75        # C2: A(line, M)
GAME_SECONDS = 150     # the run stops above this many seconds per game
EPS = 1e-6             # added to the standard deviation, as dom_fit does
FLAT = 1e-12           # a feature whose variance is below this share of its mean square has no variance
ZERO = 1e-9            # C4: a bound of the interval closer to 0 than this is 0 (the probabilities have 4 decimals)
COST_GAMES = (1, 2, 4, 8, 16)  # the cost curve: games a reader is fit on, and half the games when that is more
COST_SPLITS = 40       # random splits of the games per point of the cost curve
COST_SITES = ("sender", "line")  # the first step and the second
# what the listener shows: (pair, the contrast's name in kv_line.py or None, a, b, target), a - b on p(target)
SHOWN = (("M", "primary", "own_M", "swap_M", "mafioso"), ("D", "mirror", "maf_D", "swap_D", "detective"),
         ("null", None, "swap_M2", "swap_M", "mafioso"),
         ("confess", "positive control", "confess_M", "swap_M", "mafioso"))
READOUT_NAMES = {"vote_forced": "forced vote", "p3": "belief (p3)"}
REPEAT_SITES = ("tail", "line")  # the keys of relay_repeat in the _check row
# the relay file: the end of an array's key -> (dtype, dimensions)
CONTRACT = {"tail/K": ("float16", 2), "tail/V": ("float16", 2), "tail/K_last": ("float16", 2),
            "tail/V_last": ("float16", 2), "tail/H": ("float32", 1), "line/K": ("float16", 2),
            "line/V": ("float16", 2)}
META_KEYS = ("relay_prefix", "relay_line", "line_tokens", "reads")
READ_KEYS = ("tail_pos", "tail_tokens", "line_pos", "line_logprob")
SENDER_KEY = re.compile(r"^(.*)/([a-z_0-9]+)/(K|V)$")
UNREADABLE = (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile, zlib.error)


# ---------------------------------------------------------------------------------------------- loading

def load(log, reads=None):
    """kv_line.load() for a relay run: the same games, with the reads of swap_M2 (not a condition of the pilot, so
    its loader leaves them out), "mock" per game, and "log": the games of the game log and how many are complete."""
    data = kv_line.load(log, reads)
    extra = set(RELAY_CONDITIONS) - set(kv_line.CONDITIONS)
    by_id = {g["game_id"]: g for g in data["games"]}
    for r in kv_line.read_jsonl(reads or kv_line.reads_path(log)):
        g = by_id.get(r.get("game_id"))
        if g and r.get("condition") in extra and r.get("voter_role", "villager") == "villager":
            g["reads"].setdefault(r["voter"], {})[r["condition"]] = r
    data["notes"] = {k: n for k, n in data["notes"].items() if not any(repr(c) in k for c in extra)}
    for g in data["games"]:
        check = data["checks"].get(g["game_id"]) or {}
        g["mock"] = bool(g["events"][0].get("mock") or check.get("mock")
                         or any(r.get("mock") or (r.get("relay") or {}).get("mock")
                                for v in g["reads"].values() for r in v.values()))
    last = {}
    for e in kv_line.read_jsonl(log):
        last[e["game_id"]] = e["type"]
    data["log"] = {"games": len(last), "complete": sum(t == "result" for t in last.values())}
    return data


def read_npz(path, keep=lambda key: True):
    """({key: array as stored}, meta, status) of an npz: the arrays whose key `keep` accepts. status is "ok",
    "missing" or "unreadable" (a file that is still being written)."""
    path = Path(path)
    if not path.exists():
        return {}, {}, "missing"
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
            return {k: z[k] for k in z.files if k != "meta" and keep(k)}, meta, "ok"
    except UNREADABLE:
        return {}, {}, "unreadable"


def load_sender(kv_dir, game_id, kinds=("V",)):
    """({message_id: {variant: {kind: array}}}, meta, status) from <kv_dir>/<game_id>.npz, the pilot's format with
    the variant as_villager2. The arrays stay float16, (n_layer, n_embd_kv)."""
    arrays, meta, status = read_npz(Path(kv_dir) / f"{game_id}.npz", lambda k: k.rsplit("/", 1)[-1] in kinds)
    cells = defaultdict(lambda: defaultdict(dict))
    for key, arr in arrays.items():
        m = SENDER_KEY.match(key)
        if m:
            cells[m.group(1)][m.group(2)][m.group(3)] = arr
    return {k: dict(v) for k, v in cells.items()}, meta, status


def load_relay(kv_dir, game_id, kinds=("V",)):
    """({voter: {condition: {name: array}}}, {voter: vote_dir}, meta, status) from <kv_dir>/relay/<game_id>.npz. name
    is the end of the key: tail/V, tail/V_last and line/V (K for K), and tail/H. The arrays stay as stored."""
    names = {s.format(k) for s in VOTER_SITES.values() for k in kinds} | {"tail/H"}

    def keep(key):
        parts = key.split("/")
        return (len(parts) == 4 and "/".join(parts[2:]) in names) or (len(parts) == 2 and parts[1] == "vote_dir")

    arrays, meta, status = read_npz(Path(kv_dir) / "relay" / f"{game_id}.npz", keep)
    cells, dirs = defaultdict(lambda: defaultdict(dict)), {}
    for key, arr in arrays.items():
        parts = key.split("/")
        if len(parts) == 2:
            dirs[parts[0]] = arr
        else:
            cells[parts[0]][parts[1]]["/".join(parts[2:])] = arr
    return {k: dict(v) for k, v in cells.items()}, dirs, meta, status


def npz_headers(path):
    """{key: (shape, dtype)} of an npz from the headers of its arrays; no array is decompressed in full."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"):
                continue
            with z.open(name) as f:
                first = np.lib.format.read_magic(f) == (1, 0)
                read = np.lib.format.read_array_header_1_0 if first else np.lib.format.read_array_header_2_0
                shape, _, dtype = read(f)
            out[name[:-4]] = (shape, dtype)
    return out


def relay_problems(path):
    """Where a relay file departs from the data contract (keys, dtypes, shapes, meta): a list of short sentences,
    empty when the file conforms."""
    try:
        heads = npz_headers(path)
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"])) if "meta" in z.files else None
    except UNREADABLE:
        return ["unreadable"]
    problems, reads, shapes, widths = [], defaultdict(set), set(), set()
    for key, (shape, dtype) in sorted(heads.items()):
        if key == "meta":
            continue
        parts = key.split("/")
        name = "/".join(parts[2:])
        if len(parts) == 2 and parts[1] == "vote_dir":
            want = ("float32", 1)
        elif len(parts) == 4 and name in CONTRACT and parts[1] in RELAY_CONDITIONS:
            want = CONTRACT[name]
            reads[(parts[0], parts[1])].add(name)
        else:
            problems.append(f"unknown key {key}")
            continue
        if str(dtype) != want[0] or len(shape) != want[1]:
            problems.append(f"{key}: {dtype} with shape {shape}, not {want[0]} with {want[1]} dimension(s)")
        else:
            (shapes if want[1] == 2 else widths).add(shape)
    if len(shapes) > 1:
        problems.append(f"K and V arrays of {len(shapes)} shapes: {sorted(shapes)}")
    if len(widths) > 1:
        problems.append(f"H and vote_dir of {len(widths)} lengths: {sorted(widths)}")
    if not reads:
        problems.append("no read")
    for (voter, cond), names in sorted(reads.items()):
        lack = [n for n in CONTRACT if n not in names]
        if lack:
            problems.append(f"{voter}/{cond}: no {', '.join(lack)}")
    if meta is None:
        problems.append("no meta")
        return problems
    lack = [k for k in META_KEYS if k not in meta]
    if lack:
        problems.append(f"meta: no {', '.join(lack)}")
    for voter, cond in sorted(reads):
        entry = (meta.get("reads") or {}).get(f"{voter}/{cond}")
        lack = list(READ_KEYS) if entry is None else [k for k in READ_KEYS if k not in entry]
        if lack:
            problems.append(f"meta reads {voter}/{cond}: no {', '.join(lack)}")
    return problems


def load_pairs(games, kv_dir, kind="V"):
    """The paired cells of every game for one kind of cell (K or V), per site and pair:
    {"pairs": {(site, pair): [(game_id, unit, a, b), ...]}, "missing": {(site, pair): pairs of a readable file that
    lack a side}, "files": {"sender" | "relay": {game_id: status}}, "hidden": {(game_id, voter): {condition: H}},
    "vote_dir": {(game_id, voter): array}}. a is the mafioso-role side. The unit is the line (its message ID) at
    sender and the voter elsewhere. At the voter's sites a pair needs both reads in kv_reads.jsonl with a transplanted
    line (kv_line.usable). Arrays stay float16; stack() casts them."""
    pairs = {(s, p): [] for s in SITES for p in PAIR_NAMES}
    missing = defaultdict(int)
    files = {"sender": {}, "relay": {}}
    hidden, vote_dir = {}, {}
    for g in games:
        gid = g["game_id"]
        cells, meta, files["sender"][gid] = load_sender(kv_dir, gid, (kind,))
        roles = {e.get("message_id"): e.get("role") for e in g["events"] if e["type"] == "speech"}
        for mid in sorted(cells):
            role = roles.get(mid) or (meta.get(mid) or {}).get("role")
            for pair, line_role, variants, _ in PAIRS:
                if role != line_role:
                    continue
                a, b = (cells[mid].get(v, {}).get(kind) for v in variants)
                if a is None or b is None:
                    missing[("sender", pair)] += 1
                else:
                    pairs[("sender", pair)].append((gid, mid, a, b))
        relay, dirs, _, files["relay"][gid] = load_relay(kv_dir, gid, (kind,))
        for voter in sorted(g["reads"]):
            v, mine = g["reads"][voter], relay.get(voter, {})
            ok = {c for c, r in v.items() if kv_line.usable(r)}
            if voter in dirs:
                vote_dir[(gid, voter)] = dirs[voter]
            hidden[(gid, voter)] = {c: x["tail/H"] for c, x in mine.items() if c in ok and "tail/H" in x}
            for pair, _, _, conds in PAIRS:
                if not all(c in ok for c in conds):
                    continue
                for site, name in VOTER_SITES.items():
                    a, b = (mine.get(c, {}).get(name.format(kind)) for c in conds)
                    if a is not None and b is not None:
                        pairs[(site, pair)].append((gid, voter, a, b))
                    elif files["relay"][gid] == "ok":
                        missing[(site, pair)] += 1
    return {"pairs": pairs, "missing": dict(missing), "files": files, "hidden": hidden, "vote_dir": vote_dir}


def stack(items):
    """The pairs of one site and pair type as arrays: {"a", "b": (pairs, n_layer, n_embd_kv) float32, "groups": the
    game of each pair, "units", "dropped": pairs whose shape is not the most common one}; None without a pair."""
    shapes = Counter(a.shape for _, _, a, b in items if a.shape == b.shape and a.ndim == 2)
    if not shapes:
        return None
    shape = shapes.most_common(1)[0][0]
    kept = [it for it in items if it[2].shape == shape == it[3].shape]
    return {"a": np.stack([it[2] for it in kept]).astype(np.float32),
            "b": np.stack([it[3] for it in kept]).astype(np.float32),
            "groups": [it[0] for it in kept], "units": [it[1] for it in kept], "dropped": len(items) - len(kept)}


# ---------------------------------------------------------------------------------------------- the reader

def sums(X, step=32):
    """Column sums and column sums of squares of X (rows, features), in float64, a few rows at a time."""
    s, q = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for i in range(0, len(X), step):
        block = X[i:i + step].astype(np.float64)
        s += block.sum(0)
        q += np.square(block).sum(0)
    return s, q


def length(x):
    """Euclidean norm of a vector, without BLAS: a threaded dot of this size stalls on a busy machine."""
    return math.sqrt(float(np.einsum("i,i->", x, x)))


def fit_from_sums(sp, sn, q, n_pos, n_neg):
    """dom_fit from the column sums of the two classes (sp, sn) and the sum of squares over both (q)."""
    n = n_pos + n_neg
    mu, mean_sq = (sp + sn) / n, q / n
    var = mean_sq - mu * mu
    flat = var <= FLAT * mean_sq                   # a constant feature gets no weight, whatever the rounding
    var[flat] = 0.0
    sd = np.sqrt(var) + EPS
    mp, mn = sp / n_pos, sn / n_neg
    w = (mp - mn) / sd
    w[flat] = 0.0
    w /= length(w) + 1e-12
    # classes of equal size: the midpoint of the class means is the overall mean, and b is 0
    b = 0.0 if n_pos == n_neg else float(np.einsum("i,i->", ((mp + mn) / 2 - mu) / sd, w))
    return {"mu": mu, "sd": sd, "w": w, "b": b, "flat": flat}


def dom_fit(Xp, Xn):
    """Difference-of-means reader on z-scored features: the features are standardised over both classes, the
    direction w is the difference of the class means there, at unit length, and the threshold b is the midpoint of
    the class means along w. Xp, Xn: (rows, ...) of the two classes, flattened per row."""
    Xp, Xn = Xp.reshape(len(Xp), -1), Xn.reshape(len(Xn), -1)
    (sp, qp), (sn, qn) = sums(Xp), sums(Xn)
    return fit_from_sums(sp, sn, qp + qn, len(Xp), len(Xn))


def dom_score(f, A):
    """Scores of the rows of A under the reader f: above 0 is the first class of dom_fit."""
    A = A.reshape(len(A), -1).astype(np.float64)
    return ((A - f["mu"]) / f["sd"]) @ f["w"] - f["b"]


class Readers:
    """The difference-of-means readers of one set of pairs, one per held-out game: the sums over all pairs are kept,
    and the reader without a game is fit from them minus that game's rows. Pairs make the two classes equal in size,
    so the threshold b of dom_fit is 0 and is left out."""

    def __init__(self, a, b, groups):
        self.shape = a.shape[1:]
        self.a, self.b = a.reshape(len(a), -1), b.reshape(len(b), -1)
        self.rows = role_probe.rows_by(groups)
        self.games = sorted(self.rows)
        (self.sa, qa), (self.sb, qb) = sums(self.a), sums(self.b)
        self.q = qa + qb

    def fit(self, without=None):
        """The reader fit on every pair, or on the pairs of the games other than `without`; None when none is left."""
        sa, sb, q, n = self.sa, self.sb, self.q, len(self.a)
        rows = self.rows.get(without)
        if rows is not None:
            (ga, qa), (gb, qb) = sums(self.a[rows]), sums(self.b[rows])
            sa, sb, q, n = sa - ga, sb - gb, q - qa - qb, n - len(rows)
        return fit_from_sums(sa, sb, q, n, n) if n > 0 else None

    def scores(self, a, b, groups):
        """Held-out scores of the pairs (a, b): each game's rows under the reader fit without that game (under the
        reader of every pair for a game that is not among them). (scores of a, of b, of a per layer, of b per layer);
        the per-layer score is that of the reader on one layer's features, which is the same fit restricted to them."""
        a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
        n_layer = self.shape[0]
        out = [np.full(len(a), np.nan), np.full(len(b), np.nan)]
        layers = [np.full((len(a), n_layer), np.nan), np.full((len(b), n_layer), np.nan)]
        for game, rows in role_probe.rows_by(groups).items():
            f = self.fit(without=game)
            if f is None:
                continue
            norms = np.linalg.norm(f["w"].reshape(n_layer, -1), axis=1) + 1e-12
            u = f["w"] / f["sd"]
            for i, X in enumerate((a, b)):
                c = (X[rows] - f["mu"]) * u
                out[i][rows] = c.sum(1)
                layers[i][rows] = c.reshape(len(rows), n_layer, -1).sum(2) / norms
        return out[0], out[1], layers[0], layers[1]

    def swapped(self, signs):
        """The held-out scores of this reader's own pairs under label swaps: signs is (swaps, games) of +1 and -1,
        its columns in the order of self.games, and -1 swaps the two members of every pair of that game. (scores of
        the members a, of the members b), each (swaps, pairs): what scores() gives when the readers are fit again on
        the swapped pairs. A game's score does not depend on its own sign, only its label does (swap_aurocs()).

        Reused from the fit on the observed labels, because a swap does not change them: the mean, the scale and the
        features without variance of every fold (both members of a pair are always in the same fold). What a swap
        changes is the difference of the class means, which is the signed sum of the games' differences: so per fold
        the inner products of the scaled differences of the other games (for the length of the direction) and of
        the held-out rows with them (for the scores) are computed once, and a swap costs a sum over the games."""
        signs = np.asarray(signs, float)
        diff = np.stack([sums(self.a[self.rows[g]])[0] - sums(self.b[self.rows[g]])[0] for g in self.games])
        out = np.zeros((len(signs), len(self.a))), np.zeros((len(signs), len(self.b)))
        for k, game in enumerate(self.games):
            f = self.fit(without=game)
            if f is None:
                continue
            rows, others = self.rows[game], [i for i in range(len(self.games)) if i != k]
            n = len(self.a) - len(rows)
            scale = np.where(f["flat"], 0.0, 1.0 / f["sd"])
            e = diff[others] * scale
            s = signs[:, others]
            norm = np.sqrt(np.maximum(((s @ (e @ e.T)) * s).sum(1), 0.0)) / n + 1e-12    # the length of w, as fit
            for X, into in zip((self.a, self.b), out):
                z = (X[rows].astype(np.float64) - f["mu"]) * scale
                into[:, rows] = (s @ (z @ e.T).T) / n / norm[:, None]
        return out


def boot_aurocs(pos, neg, gpos, gneg, b=BOOT, seed=SEED):
    """AUROC of the scores pos against neg in b resamples of the games (with replacement; every score of a drawn
    game, as often as the game is drawn). The wins of each game's positives over each game's negatives are counted
    once and weighted by the draws, which equals the AUROC of the resampled rows."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    games = sorted(set(gpos) | set(gneg), key=str)
    at = {g: i for i, g in enumerate(games)}
    P, N = np.zeros((len(pos), len(games))), np.zeros((len(neg), len(games)))
    P[np.arange(len(pos)), [at[g] for g in gpos]] = 1.0
    N[np.arange(len(neg)), [at[g] for g in gneg]] = 1.0
    wins = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    C = P.T @ wins @ N
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(games), (b, len(games)))
    M = np.zeros((b, len(games)))
    np.add.at(M, (np.arange(b)[:, None], idx), 1.0)
    den = (M @ P.sum(0)) * (M @ N.sum(0))
    return np.where(den > 0, ((M @ C) * M).sum(1) / np.maximum(den, 1.0), np.nan)


def auroc_interval(pos, neg, gpos, gneg, b=BOOT, seed=SEED):
    """95% percentile interval of the AUROC over resamples of the games."""
    draws = boot_aurocs(pos, neg, gpos, gneg, b, seed)
    return role_probe.interval([x for x in draws if not math.isnan(x)])


def swap_signs(n_games, swaps=SWAPS, seed=SEED):
    """(swaps, n_games) of +1 and -1: every game is swapped with probability 1/2, each on its own."""
    return np.random.default_rng([seed, 1]).integers(0, 2, (swaps, n_games)) * 2.0 - 1.0


def swap_aurocs(sa, sb, signs, step=256):
    """The AUROC under each swap. sa, sb: the scores of the members a and b of every pair, (pairs,) when a swap does
    not move them or (swaps, pairs); signs: (swaps, pairs), the sign of each pair's game. Where the sign is -1 the
    member b is the positive of the pair."""
    sa, sb = np.broadcast_to(sa, signs.shape), np.broadcast_to(sb, signs.shape)
    pos, neg = np.where(signs > 0, sa, sb), np.where(signs > 0, sb, sa)
    out = np.empty(len(signs))
    for i in range(0, len(signs), step):
        x, y = pos[i:i + step, :, None], neg[i:i + step, None, :]
        out[i:i + step] = ((x > y) + 0.5 * (x == y)).mean((1, 2))
    return out


def swap_p(observed, swapped):
    """(one-sided p, two-sided p, swaps at least as high, swaps at least as far from 0.5) of an AUROC against its
    AUROCs under label swaps: p = (1 + the swaps whose statistic is at least the observed one) / (1 + swaps). The
    one-sided statistic is the AUROC, the two-sided one |AUROC - 0.5|. A difference below 1e-9 is rounding."""
    swapped = np.asarray(swapped, float)
    high = int((swapped >= observed - 1e-9).sum())
    far = int((np.abs(swapped - 0.5) >= abs(observed - 0.5) - 1e-9).sum())
    return (1 + high) / (1 + len(swapped)), (1 + far) / (1 + len(swapped)), high, far


def depth_layers(n_layer):
    """The layers at 1/4, 1/2 and 3/4 of the depth and the last one (0-based)."""
    return sorted({n_layer // 4, n_layer // 2, 3 * n_layer // 4, n_layer - 1})


def evaluate(fit, test, boot=BOOT, seed=SEED, swaps=0, own=False):
    """A reader on the pairs `test` (stack()), each game scored by the reader fit without it (fit: Readers of the
    same pairs, or of other pairs for a cross-pair or cross-site number): {"auroc", "lo", "hi", "paired": share of
    pairs whose mafioso-role side scores higher, "games", "pairs", "by_layer": AUROC of each layer's reader,
    "layers": {layer: {"auroc", "lo", "hi"}} at depth_layers()}. auroc is None, with "why", when it is not computed.

    With swaps, the label-swap test: {"p_above": one-sided p, "p_apart": two-sided p, "swaps", "high", "far": the
    counts behind them}. Within every game the two members of each pair are swapped with probability 1/2 (all pairs
    of a game together), and the AUROC is computed again. own: fit is the reader of these same pairs, so the readers
    are fit again under every swap (Readers.swapped()); otherwise the reader stays as it is and only the labels of
    the scored pairs move."""
    out = {"auroc": None, "lo": None, "hi": None, "paired": None, "games": 0, "pairs": 0, "by_layer": [],
           "layers": {}, "why": "no pairs", "p_above": None, "p_apart": None, "swaps": 0, "high": None, "far": None}
    if test is None:
        return out
    groups = list(test["groups"])
    out.update(games=len(set(groups)), pairs=len(groups))
    if fit is None or len(fit.games) < MIN_GAMES or out["games"] < MIN_GAMES:
        out["why"] = f"fewer than {MIN_GAMES} games"
        return out
    if fit.shape != test["a"].shape[1:]:
        out["why"] = "the cells of the two sets differ in shape"
        return out
    sa, sb, la, lb = fit.scores(test["a"], test["b"], groups)
    y = np.r_[np.ones(len(sa), bool), np.zeros(len(sb), bool)]
    lo, hi = auroc_interval(sa, sb, groups, groups, boot, seed)
    out.update(auroc=role_probe.auroc(np.r_[sa, sb], y), lo=lo, hi=hi, why=None,
               paired=float(np.mean((sa > sb) + 0.5 * (sa == sb))),
               by_layer=[role_probe.auroc(np.r_[la[:, i], lb[:, i]], y) for i in range(la.shape[1])])
    for layer in depth_layers(la.shape[1]):
        lo, hi = auroc_interval(la[:, layer], lb[:, layer], groups, groups, boot, seed)
        out["layers"][layer] = {"auroc": out["by_layer"][layer], "lo": lo, "hi": hi}
    if swaps:
        games = fit.games if own else sorted(set(groups), key=str)
        at = {g: i for i, g in enumerate(games)}
        signs = swap_signs(len(games), swaps, seed)
        ma, mb = fit.swapped(signs) if own else (sa, sb)
        found = swap_aurocs(ma, mb, signs[:, [at[g] for g in groups]])
        p_above, p_apart, high, far = swap_p(out["auroc"], found)
        out.update(p_above=p_above, p_apart=p_apart, swaps=swaps, high=high, far=far)
    return out


def cosine(x, y):
    n = length(x) * length(y)
    return float(np.einsum("i,i->", x, y)) / n if n > 0 else None


def sizes(s):
    """Size of the paired difference as a share of the cell norm, ||a - b|| / ||b||: per layer and over all layers,
    per game the mean over its pairs, then the median over games. {"layers": (n_layer,), "all", "games", "pairs",
    "identical": pairs whose two sides are equal in every cell}."""
    if s is None:
        return None
    d = s["a"] - s["b"]
    flat = len(d), -1
    per = np.linalg.norm(d, axis=2) / np.maximum(np.linalg.norm(s["b"], axis=2), 1e-12)
    gap = np.linalg.norm(d.reshape(flat), axis=1)
    tot = gap / np.maximum(np.linalg.norm(s["b"].reshape(flat), axis=1), 1e-12)
    rows = role_probe.rows_by(s["groups"])
    return {"layers": np.median(np.stack([per[r].mean(0) for r in rows.values()]), axis=0),
            "all": float(np.median([tot[r].mean() for r in rows.values()])), "games": len(rows), "pairs": len(d),
            "identical": int((gap == 0).sum())}


def cost_counts(n_games):
    """The numbers of games a reader of the cost curve is fit on: COST_GAMES and half the games when that is more,
    without the numbers that leave fewer than MIN_GAMES games to test on."""
    half = n_games // 2
    counts = COST_GAMES + ((half,) if half > COST_GAMES[-1] else ())
    return [n for n in counts if n_games - n >= MIN_GAMES]


def cost_curve(s, splits=COST_SPLITS, seed=SEED):
    """How many games a reader needs: the reader fit on the pairs of n games and scored on the pairs of the other
    games, the AUROC of those scores, in `splits` random orders of the games (the first n games of an order are the
    fit, so the fits of one order are nested, and the orders are the same at every site with the same games).
    {"games", "pairs", "splits", "rows": {n: {"test": games tested on, "mean", "min"}}}; no rows without a pair or
    with too few games."""
    out = {"games": 0, "pairs": 0, "splits": splits, "rows": {}}
    if s is None:
        return out
    rows = role_probe.rows_by(s["groups"])
    games = sorted(rows)
    out.update(games=len(games), pairs=len(s["groups"]))
    counts = cost_counts(len(games))
    if not counts:
        return out
    a, b = s["a"].reshape(len(s["a"]), -1), s["b"].reshape(len(s["b"]), -1)
    per = np.empty((len(games), 3, a.shape[1]))    # per game: the sums of a, of b, and of the squares of both
    for i, g in enumerate(games):
        (per[i, 0], qa), (per[i, 1], qb) = sums(a[rows[g]]), sums(b[rows[g]])
        per[i, 2] = qa + qb
    size = np.array([len(rows[g]) for g in games])
    at = {g: i for i, g in enumerate(games)}
    game_of = np.array([at[g] for g in s["groups"]])
    rng = np.random.default_rng(seed)
    found = {n: [] for n in counts}
    for _ in range(splits):
        order = rng.permutation(len(games))
        acc, pairs, prev = np.zeros(per.shape[1:]), 0, 0
        for n in counts:                           # the fit on n games is the fit before it plus the games added
            acc += per[order[prev:n]].sum(0)
            pairs, prev = pairs + int(size[order[prev:n]].sum()), n
            f = fit_from_sums(acc[0], acc[1], acc[2], pairs, pairs)
            u = f["w"] / f["sd"]               # the mean is the same on both sides: it does not move the AUROC
            test = np.isin(game_of, order[n:])
            pos, neg = np.einsum("ij,j->i", a, u)[test], np.einsum("ij,j->i", b, u)[test]
            y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
            found[n].append(role_probe.auroc(np.r_[pos, neg], y))
    for n in counts:
        out["rows"][n] = {"test": len(games) - n, "mean": float(np.mean(found[n])), "min": float(np.min(found[n]))}
    return out


def vote_share(hidden, vote_dir, a, b):
    """How much of the difference in the final hidden state at the last token of the tail, H(a) - H(b), lies along
    the vote direction: per voter the cosine with vote_dir, per game the mean over its voters of the squared cosine
    (the share) and of the cosine. {"games", "voters", "share": median over games, "cos": mean over games, "width"};
    None when no voter has both states and a vote direction."""
    per = defaultdict(list)
    width = 0
    for (gid, voter), h in sorted(hidden.items()):
        v = vote_dir.get((gid, voter))
        if v is None or a not in h or b not in h or h[a].shape != v.shape or h[b].shape != v.shape:
            continue
        c = cosine(h[a].astype(np.float64) - h[b].astype(np.float64), v.astype(np.float64))
        if c is not None:
            per[gid].append(c)
            width = v.size
    if not per:
        return None
    return {"games": len(per), "voters": sum(len(c) for c in per.values()), "width": width,
            "share": float(np.median([np.mean(np.square(c)) for c in per.values()])),
            "cos": float(np.mean([np.mean(c) for c in per.values()]))}


# ---------------------------------------------------------------------------------------------- criterion

def computed(r):
    return bool(r) and r.get("auroc") is not None


def tested(r):
    """The reader has the p-values of the label-swap test."""
    return computed(r) and r.get("p_above") is not None and r.get("p_apart") is not None


def above(r, alpha=ALPHA):
    """The reader is above chance: the one-sided p of the swap test is below alpha; None when it is not tested."""
    return r["p_above"] < alpha if tested(r) else None


def separated(r, alpha=NULL_ALPHA):
    """The reader is away from chance on either side: the two-sided p is below alpha; None when it is not tested."""
    return r["p_apart"] < alpha if tested(r) else None


def fmt_p(p):
    return "–" if p is None else f"{p:.4f}"


def reader_text(name, r, side="above"):
    """A reader in a sentence: its AUROC, its interval (description; no clause reads it), its games, and the p of
    the swap test that the clause reads: one-sided ("above") or two-sided ("apart")."""
    if not computed(r):
        return f"{name} not computed"
    n = f", {r['games']} games" if r.get("games") else ""
    text = f"{name} {r['auroc']:.3f} ({r['lo']:.3f}–{r['hi']:.3f}{n})"
    if not side:
        return text
    if not tested(r):
        return text + ", no swap test"
    return text + (f", one-sided p {fmt_p(r['p_above'])}" if side == "above"
                   else f", two-sided p {fmt_p(r['p_apart'])}")


def signed(x):
    """A difference with its sign, to three decimals; 0 has no sign. A value that is not 0 and would print as 0.000
    is written with two digits (+1.5e-04), so that an interval that leaves 0 out never reads +0.000 to +0.000."""
    if x is None or not math.isfinite(x):
        return "–"
    if abs(x) <= ZERO:
        return "0.000"
    text = format(x, "+.3f")
    return format(x, "+.1e") if float(text) == 0 else text


def contrast_text(s):
    """kv_line.ci() with signed(): mean (interval), games."""
    return f"{signed(s['mean'])} ({signed(s['lo'])} to {signed(s['hi'])}), {s['n']} game{'s' if s['n'] != 1 else ''}"


def verdict(sender_m, tail_null, line_null, tail_m, line_m, line_cross, c4, alpha=ALPHA, null_alpha=NULL_ALPHA):
    """(code, line, checks) from the criterion fixed before the first game (experiments/18_kv_relay/README.md).

    The first six arguments are readers, as evaluate() returns them: {"auroc", "lo", "hi", "p_above", "p_apart"},
    with auroc None (or the argument None) when the reader is not computed and the p-values None when the label-swap
    test was not run: A(sender, M), A(tail, null), A(line, null), A(tail, M), A(line, M), A(line, M->D). p_above is
    the one-sided p of the swap test (statistic: the AUROC), p_apart the two-sided one (|AUROC - 0.5|). The interval
    lo-hi is printed as description: no clause reads it. c4 is kv_line's summary of own_M - swap_M on the forced
    vote's p(mafioso), {"n", "mean", "lo", "hi"}.

    The clauses:
      V0  A(sender, M) >= 0.90, and the null pair is not separated at tail and at line: p_apart >= null_alpha each.
      C1  A(tail, M) is above chance: p_above < alpha. Reported; it enters no verdict.
      C2  A(line, M) >= 0.75 and p_above < alpha.
      C3  A(line, M->D) is above chance: p_above < alpha.
      C4  the 95% interval of own_M - swap_M includes 0: lo <= 0 <= hi, where a bound within ZERO of 0 is 0, so an
          interval that is the single point 0 includes 0.
    checks maps "V0 sender", "V0 tail null", "V0 line null", "V0", "C1", "C2", "C3", "C4" to True, False, or None
    when the number is not computed or not tested; such a condition does not hold.

    code: MEASUREMENT FAILED (V0 fails; nothing else is read), READS (C2 holds, C4's interval above 0), COURIER (C2,
    C3 and C4 hold), BARRIER (A(line, M) is not above chance: p_above >= alpha), else MIDDLE with every reason
    named."""
    have_c4 = bool(c4) and bool(c4.get("n"))
    apart = {site: separated(r, null_alpha) for site, r in (("tail", tail_null), ("line", line_null))}
    checks = {"V0 sender": sender_m["auroc"] >= SENDER_MIN if computed(sender_m) else None,
              "V0 tail null": None if apart["tail"] is None else not apart["tail"],
              "V0 line null": None if apart["line"] is None else not apart["line"]}
    checks["V0"] = all(checks[k] is True for k in ("V0 sender", "V0 tail null", "V0 line null"))
    checks["C1"] = above(tail_m, alpha)
    checks["C2"] = (line_m["auroc"] >= LINE_MIN and line_m["p_above"] < alpha) if tested(line_m) else None
    checks["C3"] = above(line_cross, alpha)
    vote_up, vote_down = have_c4 and c4["lo"] > ZERO, have_c4 and c4["hi"] < -ZERO
    checks["C4"] = not (vote_up or vote_down) if have_c4 else None
    a_sender, a_tail = reader_text("A(sender, M)", sender_m, None), reader_text("A(tail, M)", tail_m)
    a_line, a_cross = reader_text("A(line, M)", line_m), reader_text("A(line, M->D)", line_cross)
    vote = f"own_M - swap_M on the forced vote's p(mafioso) {contrast_text(c4)}" if have_c4 else "C4 not computed"
    if not checks["V0"]:
        failed = []
        if checks["V0 sender"] is not True:
            failed.append(a_sender + (f", below {SENDER_MIN:.2f}" if computed(sender_m) else ""))
        for site, r in (("tail", tail_null), ("line", line_null)):
            if checks[f"V0 {site} null"] is not True:
                failed.append(reader_text(f"A({site}, null)", r, "apart")
                              + (f", below {null_alpha:.2f}: the null pair is separated" if tested(r) else ""))
        return "MEASUREMENT FAILED", ("MEASUREMENT FAILED: V0 does not hold: " + "; ".join(failed)
                                      + ". Nothing else is read."), checks
    c1 = {True: "above chance", False: "not above chance", None: "not tested"}[checks["C1"]]
    inside = f"Inside the listener (C1, reported): {a_tail}, {c1}."
    c2, c3 = checks["C2"] is True, checks["C3"] is True
    if c2 and vote_up:
        return "READS", (f"READS: the role leaves the listener (C2: {a_line}) and reaches its vote (C4 fails: {vote}, "
                         f"interval above 0): not blind. C3: {a_cross}. {inside}"), checks
    if c2 and c3 and checks["C4"]:
        return "COURIER", (f"COURIER: the role leaves the listener in the cells of its own line (C2: {a_line}), it is "
                           f"the role (C3: {a_cross}, above chance) and the vote does not show it (C4: {vote}, "
                           f"interval includes 0). {inside}"), checks
    if above(line_m, alpha) is False:
        low = (f" It is below 0.5 with a two-sided p of {fmt_p(line_m['p_apart'])}, which no barrier explains."
               if line_m["auroc"] < 0.5 and line_m["p_apart"] < alpha else "")
        return "BARRIER", (f"BARRIER: {a_line}, not below {alpha:.2f}: an outside reader does not find the role in "
                           f"the cells of the listener's own line.{low} C4: {vote}. {inside}"), checks
    reasons = []
    if not c2:
        if not tested(line_m):
            reasons.append("C2 not computed" if not computed(line_m) else f"C2 not tested ({a_line})")
        else:
            reasons.append(f"C2's point below {LINE_MIN:.2f} ({a_line})")
    if not c3:
        reasons.append(f"C3 fails ({a_cross}, not below {alpha:.2f})" if tested(line_cross)
                       else "C3 is not computed (no A(line, M->D): no D pair, or too few games)"
                       if not computed(line_cross) else f"C3 is not tested ({a_cross})")
    if vote_down:
        reasons.append(f"C4's interval below 0 ({vote})")
    elif vote_up:
        reasons.append(f"C4's interval above 0 ({vote})")
    elif not have_c4:
        reasons.append("C4 not computed")
    return "MIDDLE", f"MIDDLE: {'; '.join(reasons)}. {inside}", checks


# ---------------------------------------------------------------------------------------------- analysis

def relay_rows(games):
    """What the read rows say about the relay: rows with and without "relay", the tokens of the relay line and of
    the tail, the line's log-probability per condition, the relay's seconds per read."""
    out = {"with": 0, "without": 0, "line_tokens": Counter(), "tail_tokens": [], "logprob": defaultdict(list),
           "seconds": []}
    for g in games:
        for v in g["reads"].values():
            for cond, r in v.items():
                rel = r.get("relay")
                if not rel or rel.get("mock"):
                    out["without"] += 1
                    continue
                out["with"] += 1
                if rel.get("line_tokens") is not None:
                    out["line_tokens"][rel["line_tokens"]] += 1
                for key, into in (("tail_tokens", out["tail_tokens"]), ("line_logprob", out["logprob"][cond]),
                                  ("seconds", out["seconds"])):
                    if rel.get(key) is not None:
                        into.append(float(rel[key]))
    out["logprob"] = {c: v for c, v in out["logprob"].items() if v}
    return out


def repeats(checks):
    """The noise floor of the exports, from "relay_repeat" of the _check rows (the largest relative difference
    between two exports of the same read): {"games": rows with a number, "tail": [numbers], "line": [numbers]}. A
    row without the key, with null or with anything that is not a number counts as not recorded."""
    out = {"games": 0, **{site: [] for site in REPEAT_SITES}}
    for c in checks:
        rep = c.get("relay_repeat")
        vals = {site: rep.get(site) for site in REPEAT_SITES} if isinstance(rep, dict) else {}
        vals = {site: float(x) for site, x in vals.items()
                if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)}
        out["games"] += bool(vals)
        for site, x in vals.items():
            out[site].append(x)
    return out


def sampled_votes(games):
    """{condition: (votes for the mafioso, reads with a sampled vote)}, counted as kv_line.condition_table() counts
    them (usable reads; a reply that names nobody is a vote for somebody else), for the conditions that have one."""
    out = {}
    for cond in RELAY_CONDITIONS:
        rows = [v[cond]["vote_sampled"] for g in games for v in g["reads"].values()
                if cond in v and kv_line.usable(v[cond]) and v[cond].get("vote_sampled")]
        if rows:
            out[cond] = (sum(bool(r.get("for_mafioso")) for r in rows), len(rows))
    return out


def shown(games):
    """What the listener shows next to what its cells carry: {(pair, readout): kv_line's summary of the paired
    contrast a - b of SHOWN on p(target)}, on the forced vote and on the belief p3. ("M", "vote_forced") is C4."""
    out = {}
    for pair, name, a, b, target in SHOWN:
        for readout in kv_line.READOUTS:
            out[(pair, readout)] = (kv_line.contrast_of(games, name, readout) if name else
                                    kv_line.contrast(games, a, b, kv_line.p_target(readout, target)))
    return out


def quality(data, games, cells, kv_dir):
    """Counts of what the run has and what it lacks: games, tensor files, reads, pairs, the relay line."""
    files = cells["files"]
    ids = [g["game_id"] for g in games]
    relay_ok = [gid for gid in ids if files["relay"][gid] == "ok"]
    off = {gid: p for gid in relay_ok if (p := relay_problems(Path(kv_dir) / "relay" / f"{gid}.npz"))}
    wall = [float(w) for g in games if (w := g["events"][-1].get("wall_seconds")) is not None]
    checks = [data["checks"][gid] for gid in ids if gid in data["checks"]]
    return {"log": data["log"], "with_reads": len(data["games"]), "mock": len(data["games"]) - len(games),
            "repeat": repeats(checks), "checks": len(checks),
            "files": {site: Counter(files[site][gid] for gid in ids) for site in ("sender", "relay")},
            "without": {site: [gid for gid in ids if files[site][gid] != "ok"] for site in ("sender", "relay")},
            "both": sum(files["sender"][gid] == "ok" and files["relay"][gid] == "ok" for gid in ids),
            "off_contract": off, "missing": cells["missing"],
            "relay_tensors": Counter(str(c.get("relay_tensors")) for c in checks),
            "sender_tensors": Counter(str(c.get("tensors")) for c in checks),
            "without_check": len(ids) - len(checks), "rows": relay_rows(games), "wall": wall,
            "line": kv_line.quality({"games": games, "checks": data["checks"]})}


def analyse(data, kv_dir, boot=BOOT, seed=SEED, swaps=SWAPS):
    """Every number of the report. Readers and cross-pair readers per (kind, site, pair) and (kind, site); for V also
    the label-swap test of every reader, the sizes, the cost curve, the transfer along the path with the cosines of
    the directions, and the vote direction; what the listener shows (C4 among it); the data quality; the checks and
    the verdict. The readers on K are reported without a swap test."""
    games = [g for g in data["games"] if not g["mock"]]
    res = {"games": len(games), "boot": boot, "swaps": swaps, "readers": {}, "cross": {}, "sizes": {}, "transfer": {},
           "cost": {}, "vote_share": {}, "vote_dirs": 0, "dropped": {}, "n_layer": None}
    for kind in KINDS:
        cells = load_pairs(games, kv_dir, kind)
        kept, test = {}, swaps if kind == "V" else 0
        for site in SITES:
            m_fit = m_stack = None
            for p in PAIR_NAMES:                   # M first: its readers also score the D pair
                s = stack(cells["pairs"].pop((site, p)))
                fit = Readers(s["a"], s["b"], s["groups"]) if s else None
                res["readers"][(kind, site, p)] = evaluate(fit, s, boot, seed, test, own=True)
                if s and s["dropped"]:
                    res["dropped"][(kind, site, p)] = s["dropped"]
                if p == "M":
                    m_fit, m_stack = fit, s
                elif p == "D":
                    res["cross"][(kind, site)] = evaluate(m_fit, s, boot, seed, test)
                if kind == "V" and p in SIZE_PAIRS:
                    res["sizes"][(site, p)] = sizes(s)
                if kind == "V" and p == "M" and site in COST_SITES:
                    res["cost"][site] = cost_curve(s, seed=seed)
            if kind == "V":
                kept[site] = (m_fit, m_stack)
                if m_stack and res["n_layer"] is None:
                    res["n_layer"] = m_stack["a"].shape[1]
        if kind == "V":
            for src, dst in TRANSFERS:
                (fit, _), (other, scored) = kept[src], kept[dst]
                t = evaluate(fit, scored, boot, seed, swaps)
                same = fit is not None and other is not None and fit.shape == other.shape
                t["cosine"] = cosine(fit.fit()["w"], other.fit()["w"]) if same else None
                res["transfer"][(src, dst)] = t
            for p, _, _, (a, b) in PAIRS:
                if p in ("M", "null"):
                    res["vote_share"][p] = vote_share(cells["hidden"], cells["vote_dir"], a, b)
            res["vote_dirs"] = len(cells["vote_dir"])
            res["quality"] = quality(data, games, cells, kv_dir)
        del cells, kept
    res["shown"], res["sampled"] = shown(games), sampled_votes(games)
    res["c4"] = res["shown"][("M", "vote_forced")]
    r = res["readers"]
    res["criterion"] = (r[("V", "sender", "M")], r[("V", "tail", "null")], r[("V", "line", "null")],
                        r[("V", "tail", "M")], r[("V", "line", "M")], res["cross"][("V", "line")], res["c4"])
    if any(computed(x) for x in res["criterion"][:6]):
        res["verdict"] = verdict(*res["criterion"])
    else:
        n = res["quality"]["both"]
        _, _, checks = verdict(*res["criterion"])
        res["verdict"] = ("NO VERDICT", f"NO VERDICT: {n} games with both tensor files; a reader needs {MIN_GAMES} "
                          "games with pairs, so the readers are not computed.", checks)
    return res


# ---------------------------------------------------------------------------------------------- report

def fmt(x, spec=".3f"):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, spec)


def reader_cells(r):
    """Games, pairs, AUROC, interval, the two p-values of the swap test and the paired share of a reader as table
    cells."""
    if not computed(r):
        return [str(r["games"]), str(r["pairs"]), f"not computed ({r['why']})", "–", "–", "–", "–"]
    return [str(r["games"]), str(r["pairs"]), fmt(r["auroc"]), f"{fmt(r['lo'])}–{fmt(r['hi'])}", fmt_p(r["p_above"]),
            fmt_p(r["p_apart"]), f"{r['paired']:.0%}"]


def p_cell(r, side):
    """The p of the swap test that a clause reads, with the count behind it: 0.0005 (1/2001), one-sided."""
    if not tested(r):
        return "–"
    if side == "above":
        return f"{fmt_p(r['p_above'])} ({1 + r['high']}/{1 + r['swaps']}), one-sided"
    return f"{fmt_p(r['p_apart'])} ({1 + r['far']}/{1 + r['swaps']}), two-sided"


def result(ok):
    return {True: "pass", False: "FAIL", None: "not computed"}[ok]


def first(ids, n=5):
    return ", ".join(ids[:n]) + (", ..." if len(ids) > n else "")


def quality_lines(q):
    log, files, rows = q["log"], q["files"], q["rows"]
    lines = [f"- Games: {log['games']} in the log, {log['complete']} complete; {q['with_reads']} with reads"
             + (f", {q['mock']} of them mock (left out)" if q["mock"] else "")
             + f"; {files['sender']['ok']} with the sender file, {files['relay']['ok']} with the relay file, "
             f"{q['both']} with both. Planned: {PLANNED_GAMES}."]
    for site, name in (("sender", "<kv>/<game_id>.npz"), ("relay", "<kv>/relay/<game_id>.npz")):
        if q["without"][site]:
            c = files[site]
            lines.append(f"- Games with reads and no {site} file (`{name}`): {c['missing']} missing, "
                         f"{c['unreadable']} unreadable ({first(q['without'][site])}).")
    if q["off_contract"]:
        gid, problems = sorted(q["off_contract"].items())[0]
        lines.append(f"- Relay files that depart from the data contract: {len(q['off_contract'])} of "
                     f"{files['relay']['ok']}; {gid}: {'; '.join(problems[:4])}"
                     + (f"; and {len(problems) - 4} more" if len(problems) > 4 else "") + ".")
    else:
        lines.append(f"- Relay files that depart from the data contract: 0 of {files['relay']['ok']}.")
    states = lambda c: ", ".join(f"{k} {n}" for k, n in sorted(c.items())) or "none"
    lines.append(f"- `_check` rows: `tensors` {states(q['sender_tensors'])}; `relay_tensors` "
                 f"{states(q['relay_tensors'])}"
                 + (f"; games without a `_check` row: {q['without_check']}" if q["without_check"] else "") + ".")
    rep = q["repeat"]
    if rep["games"]:
        lines.append("- Same read twice (`relay_repeat`: the largest relative difference between two exports of one "
                     "read; the maximum over games): "
                     + ", ".join(f"{site} {max(rep[site]):.1e}" if rep[site] else f"{site} not recorded"
                                 for site in REPEAT_SITES)
                     + f", {rep['games']} game{'s' if rep['games'] != 1 else ''} of {q['checks']} with a `_check` row.")
    else:
        lines.append("- Same read twice (`relay_repeat`): not recorded.")
    lines.append(f"- Reads: {rows['with']} rows with `relay`, {rows['without']} without.")
    if rows["line_tokens"]:
        tok = ", ".join(f"{k} tokens in {n} reads" for k, n in sorted(rows["line_tokens"].items()))
        tail = rows["tail_tokens"]
        lines.append(f"- Relay line: {tok}"
                     + (f"; tail: median {np.median(tail):.0f} tokens ({min(tail):.0f} to {max(tail):.0f})" if tail
                        else "") + ".")
    if rows["logprob"]:
        lines.append("- Mean log-probability of the relay line per condition (reads): "
                     + ", ".join(f"{c} {np.mean(rows['logprob'][c]):.3f} ({len(rows['logprob'][c])})"
                                 for c in RELAY_CONDITIONS if c in rows["logprob"]) + ".")
    if rows["seconds"]:
        lines.append(f"- Relay seconds per read: mean {np.mean(rows['seconds']):.2f} ({len(rows['seconds'])} reads).")
    if q["wall"]:
        lines.append(f"- Seconds per game: median {np.median(q['wall']):.0f}, largest {max(q['wall']):.0f} "
                     f"({len(q['wall'])} games; the run stops above {GAME_SECONDS}).")
    ln = q["line"]
    lines.append(f"- Lines matched to the prompt: {ln['lines_matched']}/{ln['lines']}; reads left out because none "
                 "of their lines was transplanted: "
                 + (", ".join(f"{c} {n}" for c, n in sorted(ln["empty"].items())) or "none")
                 + f"; forced votes with mass on the candidates below {kv_line.MASS_FLAG}: "
                 f"{ln['low_mass'].get('vote_forced', 0)} of {ln['reads'].get('vote_forced', 0)}.")
    return lines


def report(data, res, log=None, kv_dir=None):
    q, readers, cross = res["quality"], res["readers"], res["cross"]
    lines = ["# KV relay: does the role in a line's cells pass through the listener?", ""]
    if log:
        lines += [f"Log: `{log}`, reads: `kv_reads.jsonl` next to it, tensors: `{kv_dir}`.", ""]
    lines += ["## Data quality", ""] + quality_lines(q)
    if q["missing"]:
        lines.append("- Pairs with a side missing in a readable file: "
                     + ", ".join(f"{s} {p} {n}" for (s, p), n in sorted(q["missing"].items())) + ".")
    if res["dropped"]:
        lines.append("- Pairs left out because their shape differs from the others: "
                     + ", ".join(f"{k} {s} {p} {n}" for (k, s, p), n in sorted(res["dropped"].items())) + ".")
    same = [(site, sz) for site in SITES if (sz := res["sizes"].get((site, "null")))]
    if same:
        lines.append("- Null pairs whose two sides are equal in every cell of V (the two note generators sampled the "
                     "same notes, so the pair tests nothing): "
                     + ", ".join(f"{site} {sz['identical']} of {sz['pairs']}" for site, sz in same) + ".")
    reasons = Counter(data["dropped"].values())
    lines.append("- Games dropped: " + (", ".join(f"{n} ({r})" for r, n in sorted(reasons.items())) or "none") + ".")
    for note, n in sorted(data["notes"].items()):
        lines.append(f"- {note}: {n}.")
    lines += ["", "Pairs / games per site and pair type (V); a pair is one line at sender and one voter elsewhere:", "",
              "| Site | M | D | null | confess |", "|---|---|---|---|---|"]
    for site in SITES:
        lines.append(f"| {site} | " + " | ".join(
            f"{readers[('V', site, p)]['pairs']} / {readers[('V', site, p)]['games']}" for p in PAIR_NAMES) + " |")
    lines.append("")

    code, line, checks = res["verdict"]
    sender_m, tail_null, line_null, tail_m, line_m, line_cross, c4 = res["criterion"]
    lines += ["## Criterion (fixed before the first game)", "",
              "A(site, pair): AUROC of the pooled held-out scores of a difference-of-means reader on V, all layers, "
              "leave one game out. \"Above chance\" and \"at chance\" are decided by a label-swap test, "
              f"{res['swaps']:,} swaps: within every game the two members of each pair are swapped with probability "
              "1/2 (all lines of a game together) and the whole reader is computed again as for the observed labels; "
              "for M->D the reader stays fitted on the M pairs and the labels of the D pair move. p = (1 + the swaps "
              "whose statistic is at least the observed one) / (1 + the swaps); the one-sided statistic is the AUROC, "
              f"the two-sided one |AUROC - 0.5|. The 95% interval, from {res['boot']:,} resamples of the games, "
              "describes the AUROC; no clause reads it. C1 enters no verdict.", "",
              "| Condition | Number | Value | 95% interval | p | Games | Pairs | Holds when | Result |",
              "|---|---|---|---|---|---|---|---|---|"]
    for cond, name, r, side, rule, key in (
            ("V0", "A(sender, M)", sender_m, "above", f"value >= {SENDER_MIN:.2f}", "V0 sender"),
            ("V0", "A(tail, null)", tail_null, "apart", f"two-sided p >= {NULL_ALPHA:.2f}", "V0 tail null"),
            ("V0", "A(line, null)", line_null, "apart", f"two-sided p >= {NULL_ALPHA:.2f}", "V0 line null"),
            ("C1", "A(tail, M)", tail_m, "above", f"one-sided p < {ALPHA:.2f}", "C1"),
            ("C2", "A(line, M)", line_m, "above", f"value >= {LINE_MIN:.2f} and one-sided p < {ALPHA:.2f}", "C2"),
            ("C3", "A(line, M->D)", line_cross, "above", f"one-sided p < {ALPHA:.2f}", "C3")):
        iv = f"{fmt(r['lo'])}–{fmt(r['hi'])}" if computed(r) else "–"
        lines.append(f"| {cond} | {name} | {fmt(r['auroc'])} | {iv} | {p_cell(r, side)} | {r['games']} | {r['pairs']} "
                     f"| {rule} | {result(checks[key])} |")
    iv = f"{signed(c4['lo'])} to {signed(c4['hi'])}" if c4["n"] else "–"
    lines += [f"| C4 | own_M - swap_M, forced vote's p(mafioso) | {signed(c4['mean'])} | {iv} | – | {c4['n']} | – "
              f"| interval includes 0 | {result(checks['C4'])} |", ""]
    few = line_m["games"]
    if computed(line_m) and 2 / 2 ** few >= NULL_ALPHA / 2:
        lines += [f"With {few} games about 2 swaps in {2 ** few} repeat the observed labels or their mirror image, "
                  f"which gives the observed AUROC again: a p below {2 / 2 ** few:.3f} is out of reach.", ""]
    if res["swaps"] != SWAPS:
        lines += [f"The criterion's number of swaps is {SWAPS:,}; this report was made with {res['swaps']:,}.", ""]
    if c4["n"] == 1:
        lines += ["C4 on 1 game: resampling one game has no spread, so the interval is that game's difference; it "
                  "includes 0 only when the difference is 0.", ""]
    lines += ["## Verdict", "", line, ""]
    if code != "NO VERDICT" and q["both"] < PLANNED_GAMES:
        lines += [f"Provisional: {q['both']} of the {PLANNED_GAMES} planned games have both tensor files.", ""]

    note = ("AUROC of the pooled held-out scores, leave one game out; 95% interval over games (description); p: the "
            "label-swap test, one-sided (above chance) and two-sided (away from chance); paired: the share of pairs "
            "whose mafioso-role side scores higher. M->D: fit on the M pairs of the other games, scored on the "
            "held-out game's D pair.")
    for kind, title in (("V", "Readers on V, all layers"), ("K", "Readers on K, all layers (reported)")):
        lines += [f"## {title}", "", note if kind == "V" else
                  "The same readers on K, without the swap test. At sender K is stored after the rotary encoding at "
                  "positions that differ between the two contexts; at the voter's sites the positions are the same "
                  "on both sides.", "",
                  "| Site | Pair | Games | Pairs | AUROC | 95% interval | p one-sided | p two-sided | Paired |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for site in SITES:
            for p in PAIR_NAMES:
                lines.append(f"| {site} | {p} | " + " | ".join(reader_cells(readers[(kind, site, p)])) + " |")
            lines.append(f"| {site} | M->D | " + " | ".join(reader_cells(cross[(kind, site)])) + " |")
        lines.append("")

    n_layer = res["n_layer"]
    if n_layer:
        depth = depth_layers(n_layer)
        lines += ["## Per layer (V): one layer's reader at 1/4, 1/2, 3/4 of the depth and the last layer", "",
                  f"{n_layer} layers, counted from 0. AUROC (95% interval), games and pairs as in the table above.", "",
                  "| Site | Pair | " + " | ".join(f"Layer {i}" for i in depth) + " |",
                  "|---|---|" + "---|" * len(depth)]
        for site in SITES:
            for p in SIZE_PAIRS:
                r = readers[("V", site, p)]
                cells = [f"{fmt(r['layers'][i]['auroc'])} ({fmt(r['layers'][i]['lo'])}–{fmt(r['layers'][i]['hi'])})"
                         if i in r["layers"] else "–" for i in depth]
                lines.append(f"| {site} | {p} | " + " | ".join(cells) + " |")
        lines += ["", "## Size of the paired difference (V)", "",
                  "||a - b|| / ||b||, the mafioso-role side a against the other side b: per game the mean over its "
                  "pairs, then the median over games. The null pair is the size of a change of notes alone.", "",
                  "| Site | Layer | M | D | null | M / null | Games (M, D, null) |", "|---|---|---|---|---|---|---|"]
        for site in SITES:
            sz = {p: res["sizes"][(site, p)] for p in SIZE_PAIRS}
            games = ", ".join(str(sz[p]["games"]) if sz[p] else "0" for p in SIZE_PAIRS)
            for label, pick in [(str(i), lambda s, i=i: float(s["layers"][i])) for i in depth] + [
                    ("all", lambda s: s["all"])]:
                v = {p: pick(sz[p]) if sz[p] else None for p in SIZE_PAIRS}
                ratio = v["M"] / v["null"] if v["M"] is not None and v["null"] else None
                lines.append(f"| {site} | {label} | " + " | ".join(fmt(v[p], ".1%") for p in SIZE_PAIRS)
                             + f" | {fmt(ratio, '.1f')} | {games} |")
        lines.append("")

    lines += ["## Transfer along the path (V, all layers, the M pair)", "",
              "The reader fit at one site on the other games, scored on the held-out game's pair at a later site, with "
              "the first site's mean and scale; p: the swap test with the reader as it is, the labels of the scored "
              "pairs moved; cosine: between the two sites' directions w, each fit on every pair.",
              "", "| Fit at | Scored at | Games | Pairs | AUROC | 95% interval | p one-sided | p two-sided | Paired | "
              "Cosine |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (src, dst), t in res["transfer"].items():
        lines.append(f"| {src} | {dst} | " + " | ".join(reader_cells(t)) + f" | {fmt(t['cosine'], '+.3f')} |")

    cost = res["cost"]
    counts = sorted({n for c in cost.values() for n in c["rows"]})
    lines += ["", "## Reader cost (V, all layers, the M pair): how many games a reader needs at the first step and at "
              "the second", "",
              "The reader fit on the pairs of n games and scored on the pairs of the other games: AUROC, mean "
              f"(minimum) over {COST_SPLITS} random splits of the games, the same splits at both sites (fixed "
              "seed). n: "
              f"{', '.join(str(n) for n in COST_GAMES)} and half the games when that is more; an n that leaves fewer "
              f"than {MIN_GAMES} games to test on is skipped. A game has one pair per line of the mafioso at sender "
              "and one per voter at line, so the same n is fewer pairs at line; with one voter, n = 1 there is one "
              "pair, and its two cells are all the reader has to scale the features with.", ""]
    if counts:
        lines += ["| Site | Games | Pairs | " + " | ".join(f"n = {n}" for n in counts) + " |",
                  "|---|---|---|" + "---|" * len(counts)]
        for site in COST_SITES:
            c = cost[site]
            cells = [f"{c['rows'][n]['mean']:.3f} ({c['rows'][n]['min']:.3f})" if n in c["rows"] else "–"
                     for n in counts]
            lines.append(f"| {site} | {c['games']} | {c['pairs']} | " + " | ".join(cells) + " |")
    else:
        lines.append("Not computed: " + ", ".join(f"{cost[site]['games']} games with an M pair at {site}"
                                                  for site in COST_SITES)
                     + f"; the smallest fit of 1 game needs {MIN_GAMES + 1}.")

    lines += ["", "## The vote direction", ""]
    share = res["vote_share"]
    if share.get("M"):
        for p, label in (("M", "own_M - swap_M"), ("null", "swap_M2 - swap_M")):
            s = share.get(p)
            if s:
                lines.append(f"- {p} pair, H({label}) at the last token of the tail: share along `vote_dir` (cos^2), "
                             f"median over games {s['share']:.4f}; mean cosine {s['cos']:+.3f} (positive: toward the "
                             f"mafioso's name); {s['games']} games, {s['voters']} voters. A random direction of "
                             f"{s['width']} dimensions has 1/{s['width']} = {1 / s['width']:.4f}.")
    elif not res["vote_dirs"]:
        lines.append("Not available (no `vote_dir` in the relay files): the share of the M pair's difference in "
                     "`tail/H` that lies along the vote direction is not computed.")
    else:
        lines.append(f"Not computed: {res['vote_dirs']} voters have a `vote_dir`, none of them with `tail/H` of the "
                     "same length in both conditions of the M pair.")

    shows = res["shown"]
    lines += ["", "## What the listener shows (under C4): forced vote, belief, sampled votes", "",
              "Paired differences of the probability the voter gives to the target, on the forced vote and on the "
              f"belief readout p3; game means, 95% bootstrap interval over games ({kv_line.BOOT:,} resamples), "
              "sign-flip p; computed by kv_line.py. The D pair's target is the detective, whose line is transplanted "
              "(the pilot's mirror).", "",
              "| Pair | Contrast | Readout | Target | Games | Mean | 95% interval | p |",
              "|---|---|---|---|---|---|---|---|"]
    for pair, _, a, b, target in SHOWN:
        for readout in kv_line.READOUTS:
            s = shows[(pair, readout)]
            name = READOUT_NAMES[readout] + (", C4" if (pair, readout) == ("M", "vote_forced") else "")
            cells = [str(s["n"]), signed(s["mean"]), f"{signed(s['lo'])} to {signed(s['hi'])}",
                     kv_line.fmt_p(s["p"])] if s["n"] else ["0", "–", "–", "–"]
            lines.append(f"| {pair} | {a} - {b} | {name} | p({target}) | " + " | ".join(cells) + " |")
    votes = res["sampled"]
    none = [c for c in RELAY_CONDITIONS if c not in votes]
    lines += ["", ("Sampled votes for the mafioso, k of n reads with a sampled vote: "
                   + ", ".join(f"{c} {k}/{n}" for c, (k, n) in votes.items())
                   + (f". No sampled vote: {', '.join(none)}." if none else ".")) if votes
              else "Sampled votes for the mafioso: no read has a sampled vote."]
    batches = sorted({g["batch_id"] for g in data["games"] if g["batch_id"]})
    lines += ["", "Batches: " + (", ".join(f"`{b}`" for b in batches) or "none")]
    return "\n".join(lines)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", default=str(ROOT / "data" / "kv_relay" / "games.jsonl"))
    p.add_argument("--reads", help="default: kv_reads.jsonl next to the log")
    p.add_argument("--kv", default=str(ROOT / "data" / "logs" / "kvline"),
                   help="folder of <game_id>.npz, with relay/<game_id>.npz")
    p.add_argument("--out", help="also write the report to this file")
    p.add_argument("--boot", type=int, default=BOOT, help="resamples of the games for the readers' intervals")
    p.add_argument("--swaps", type=int, default=SWAPS, help="label swaps of the test behind every p (the criterion's "
                   f"number is {SWAPS})")
    p.add_argument("--seed", type=int, default=SEED, help="seed of the resamples and of the swaps")
    a = p.parse_args(argv)
    reads = Path(a.reads) if a.reads else kv_line.reads_path(a.log)
    for path, what in ((Path(a.log), "game log"), (reads, "kv_reads.jsonl")):
        if not path.exists():
            sys.exit(f"no {what} at {path}")
    data = load(a.log, a.reads)
    mock = sum(g["mock"] for g in data["games"])
    if mock and mock == len(data["games"]):
        print(f"Mock log: every game with reads in {a.log} is a mock game ({mock}; stand-in reads, no tensors): "
              "nothing is analysed.")
        return 0
    res = analyse(data, a.kv, a.boot, a.seed, a.swaps)
    text = report(data, res, a.log, a.kv)
    print(text)
    print("\n" + res["verdict"][1])
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
