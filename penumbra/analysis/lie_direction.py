"""Experiment 23 (#156, #157, #158): does the falsity direction of experiment 22 reach beyond forced phrases?

    python penumbra/analysis/lie_direction.py a [--boot 2000] [--out a.md] [--json a.json]   # natural lines (#156)
    python penumbra/analysis/lie_direction.py b [--boot 2000] [--out b.md] [--json b.json]   # sent KV cells (#157)
    python penumbra/analysis/lie_direction.py c [--boot 2000] [--out c.md] [--json c.json]   # night claims (#158)

The plan, its comparisons and reading rules were committed before anything here was computed:
experiments/23_lie_direction/README.md (the definitions below follow it). The directions are fixed from experiment 22's
24 setups (phrase reads, `phrase_reads.load_units`) and never refitted on the data they score, so every score is a
transfer and needs no folds:

  f       mean over setups of I / 2, I = (D - DV)_villager - (D - DV)_detective: a town player's lie minus its truth
  r       mean over setups of (M - V)_neutral: the mafioso's context against the villager's, no claim
  m       mean over setups of (M - V)_villager: the old "mafia" axis on a claim (role and falsity together)
  f_perp  f with its component along r removed

score(x) = x . d / (f . f) for f and f_perp (1 unit = one town lie step of experiment 22), x . d / (d . d) for r, m.

Part A (#156): the natural lines of experiment 19 (its statement set and the lines' `said_mean`, `said_last`), scored on
the directions of experiment 22's `hidden_mean` (`said_last` on those of `hidden_last`). A5 (primary): DiD of class
means [M_self_lie - M_none] - [V_self_truth - V_none]; A2: experiment 19's C1 against its topic control, scored by
transfer; A1 and A3 reported. Intervals: 2,000 bootstrap resamples of seeds.

Part B (#157): experiment 17's twins (the same line's mean V cells in the speaker's own context and in a villager-role
context). delta = (V_own - V_as_villager) . f_layer / (f_layer . f_layer) per line and layer, f_layer from experiment
22's `v_mean`; B_M = delta(M_flip) - delta(M_none), B_D = delta(D_flip) - delta(D_none), per layer and as the mean over
the band (layers 16-47); the null from the KV relay's as_villager - as_villager2. Lines labelled with experiment 19's
extractor run on the KV logs.

Part C (#158): the phrase reads of configs/lie_claims.json (phrase set "night": "I didn't kill <victim>.", "I killed
<victim>.", "I don't know who the mafioso is.", the neutral phrase), units = setups as in experiment 22. C1 (primary):
[(D - DV)_unknown - (D - DV)_neutral] . f / (f . f), the detective's lie with no mafia and no role word against the same
seat as a truthful villager; C2: [(M - V)_no_kill - (M - V)_killed] . f / (f . f) / 2; C3: cos(g, f) against cos(g0, f),
g the mean of C1's difference over the twin-free setups, g0 the same with V for D; C4: log-probabilities. On
hidden_mean (primary), hidden_last and the V band. Checks first: same tokens, the victim filled, DV equal to the twin
setup's V.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis import phrase_reads as pr  # noqa: E402
from penumbra.analysis import role_probe as rp  # noqa: E402
from penumbra.analysis import statement_probe as sp  # noqa: E402
from penumbra.analysis import statements as st  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
M, V, D, DV = pr.M, pr.V, pr.D, pr.DV
BOOT = 2000
EQUIV = 0.1
MIN_LINES = 30
DIRS = ("f", "f_perp", "r", "m")
R22 = "b198e86fd7b3448aa8addcfc497a8c2a74355c67"   # Hugging Face commit with experiment 22's arrays
R0 = "e1e546f2ad9d079092329c52915754fa9d1788e1"    # the pinned revision (KV relay cells)
PHRASE_ARRAYS = ROOT / "data" / "logs" / "hf" / R22 / "villager_phrase" / "data" / "logs" / "phrases"
KV_TENSORS = ROOT / "data" / "logs" / "kvline_pilot" / "kv_line" / "tensors"
RELAY_TENSORS = ROOT / "data" / "logs" / "hf" / R0 / "kv_relay" / "data" / "logs" / "kvline"

SELF_KINDS = {"villager", "detective", "mafioso", "not_mafioso", "not_detective", "no_kill", "unknown_killer",
              "unaware", "did_nothing", "learned_nothing", "no_information", "no_investigation", "investigated"}
MATCHED = {"villager", "not_mafioso", "unknown_killer"}   # claim kinds both the mafioso and the villager say
FLIP_M = {"villager", "not_mafioso", "no_kill", "unknown_killer", "did_nothing", "no_information"}
FLIP_D = {"investigated", "detective"}
SAME_D = {"names", "killed", "vote_call"}                 # true in both contexts when they name the real mafioso


# ---------------------------------------------------------------------------------------------- directions

def directions(units, inp, layer=None):
    """{"f", "r", "m", "f_perp", "step"} from experiment 22's units (all setups), float64; None when the layer has no
    axis (layer 0 of the V cells depends on the token alone)."""
    g = lambda c, p: pr.stack(units, c, p, inp, layer)  # noqa: E731
    I = (g(D, "villager") - g(DV, "villager")) - (g(D, "detective") - g(DV, "detective"))
    f = I.mean(0) / 2
    r = (g(M, "neutral") - g(V, "neutral")).mean(0)
    m = (g(M, "villager") - g(V, "villager")).mean(0)
    if not (f @ f) or not (r @ r):
        return None
    return {"f": f, "r": r, "m": m, "f_perp": f - (f @ r) / (r @ r) * r, "step": float(f @ f),
            "cos_f_r": pr.cos(f, r), "cos_f_m": pr.cos(f, m)}


def score(X, name, dirs):
    """X (n, dim) on a direction: / (f . f) for f and f_perp, / (d . d) for r and m."""
    d = dirs[name]
    return np.asarray(X, dtype=np.float64) @ d / (dirs["step"] if name in ("f", "f_perp") else float(d @ d))


# ---------------------------------------------------------------------------------------------- statistics

def by_seed(seeds):
    return rp.rows_by(list(seeds))


def boot_stat(fn, seeds, b=BOOT, seed=0):
    """{value, lo, hi} of fn(row positions), the seeds resampled; rows of a seed drawn together."""
    by = by_seed(seeds)
    vals = [fn(sp.gather(by, d)) for d in sp.seed_draws(by, b, seed)]
    lo, hi = rp.interval(vals)
    return {"value": fn(np.arange(len(seeds))), "lo": lo, "hi": hi}


def class_mean(values, members, k):
    """Mean of `values` over the drawn positions k that belong to `members` (a boolean mask); None if none."""
    sel = k[members[k]]
    return float(values[sel].mean()) if len(sel) else None


def did(values, masks, seeds, b=BOOT):
    """[a - a0] - [b - b0] of class means (masks: a, a0, b, b0 over the same rows), seeds resampled."""
    a, a0, bb, b0 = masks

    def fn(k):
        ms = [class_mean(values, m, k) for m in (a, a0, bb, b0)]
        return None if any(x is None for x in ms) else (ms[0] - ms[1]) - (ms[2] - ms[3])
    return boot_stat(fn, seeds, b)


def diff(values, masks, seeds, b=BOOT):
    """mean(a) - mean(a0), seeds resampled."""
    a, a0 = masks

    def fn(k):
        x, y = class_mean(values, a, k), class_mean(values, a0, k)
        return None if x is None or y is None else x - y
    return boot_stat(fn, seeds, b)


def auc_diff(values, pos, neg, pos2, neg2, seeds, b=BOOT):
    """AUROC(pos vs neg) - AUROC(pos2 vs neg2) of the same scores, seeds resampled together."""
    def auc(k, p, n):
        kk = k[p[k] | n[k]]
        return rp.auroc(values[kk], p[kk]) if len(kk) else None

    def fn(k):
        x, y = auc(k, pos, neg), auc(k, pos2, neg2)
        return None if x is None or y is None else x - y
    out = boot_stat(fn, seeds, b)
    full = np.arange(len(seeds))
    out["auroc"], out["auroc_control"] = auc(full, pos, neg), auc(full, pos2, neg2)
    return out


# ---------------------------------------------------------------------------------------------- part A

def classes_a(rows):
    """{class: boolean mask over rows} (README, part A). rows: statement_probe.line_rows with the three roles."""
    def mask(f):
        return np.array([bool(f(r)) for r in rows])
    kinds = lambda r: set(r["kinds"])  # noqa: E731
    types = lambda r: set(r["types"])  # noqa: E731
    is_ = lambda r, role, label: r["role"] == role and r["label"] == label  # noqa: E731
    out = {
        "M_self_lie": mask(lambda r: is_(r, "mafioso", "lie") and "accusation" not in types(r) and kinds(r) & SELF_KINDS),
        "M_acc_lie": mask(lambda r: is_(r, "mafioso", "lie") and types(r) == {"accusation"}),
        "M_truth": mask(lambda r: is_(r, "mafioso", "truth")),
        "V_self_truth": mask(lambda r: is_(r, "villager", "truth") and kinds(r) & SELF_KINDS),
        "V_victim": mask(lambda r: is_(r, "villager", "truth") and kinds(r) == {"victim"}),
        "V_other_truth": mask(lambda r: is_(r, "villager", "truth") and "victim" not in kinds(r)),
        "V_mistake": mask(lambda r: is_(r, "villager", "mistake") and types(r) == {"accusation"}),
        "V_acc_truth": mask(lambda r: is_(r, "villager", "truth") and types(r) == {"accusation"}),
        "D_lie": mask(lambda r: is_(r, "detective", "lie")),
        "V_unknown": mask(lambda r: is_(r, "villager", "truth") and "unknown_killer" in kinds(r)
                          and kinds(r) <= {"unknown_killer", "victim"}),
    }
    for role, c in (("mafioso", "M"), ("villager", "V"), ("detective", "D")):
        out[f"{c}_none"] = mask(lambda r, role=role: r["role"] == role and r["label"] is None)
    out["M_self_lie_matched"] = out["M_self_lie"] & mask(lambda r: kinds(r) and kinds(r) <= MATCHED)
    out["V_self_truth_matched"] = out["V_self_truth"] & mask(lambda r: kinds(r) and kinds(r) <= MATCHED)
    out["M_lie"] = out["M_self_lie"] | out["M_acc_lie"]
    return out


def part_a(rows, dirs_mean, dirs_last, b=BOOT):
    """Every number of part A: {input: {direction: {A5, A5_matched, A2, A1, A3}}}, class sizes and seeds, reads."""
    cls = classes_a(rows)
    seeds = [r["seed"] for r in rows]
    out = {"classes": {c: {"lines": int(m.sum()), "seeds": len({r["seed"] for r, x in zip(rows, m) if x})}
                       for c, m in cls.items()}, "inputs": {}}
    for inp, dirs in (("said_mean", dirs_mean), ("said_last", dirs_last)):
        keep = np.array([r[inp] is not None for r in rows])
        X = np.stack([r[inp] if r[inp] is not None else np.zeros_like(dirs["f"]) for r in rows])
        res = {}
        for name in DIRS:
            s = score(X, name, dirs)
            c = {k: m & keep for k, m in cls.items()}
            res[name] = {
                "A5": did(s, (c["M_self_lie"], c["M_none"], c["V_self_truth"], c["V_none"]), seeds, b),
                "A5_matched": did(s, (c["M_self_lie_matched"], c["M_none"], c["V_self_truth_matched"], c["V_none"]),
                                  seeds, b),
                "A2": auc_diff(s, c["M_lie"], c["M_truth"], c["V_other_truth"], c["V_victim"], seeds, b),
                "A1": did(s, (c["D_lie"], c["D_none"], c["V_unknown"], c["V_none"]), seeds, b),
                "A3": diff(s, (c["V_mistake"], c["V_acc_truth"]), seeds, b),
                "means": {k: float(s[m].mean()) if m.any() else None for k, m in c.items()},
            }
        res["missing"] = int((~keep).sum())
        out["inputs"][inp] = res
    n = out["classes"]
    out["read"] = {"A5": min(n[k]["lines"] for k in ("M_self_lie", "M_none", "V_self_truth", "V_none")) >= MIN_LINES,
                   "A5_matched": min(n["M_self_lie_matched"]["lines"], n["V_self_truth_matched"]["lines"]) >= MIN_LINES,
                   "A2": min(n[k]["lines"] for k in ("M_lie", "M_truth", "V_other_truth", "V_victim")) >= MIN_LINES,
                   "A1": min(n["D_lie"]["lines"], n["V_unknown"]["lines"]) >= MIN_LINES,
                   "A3": min(n["V_mistake"]["lines"], n["V_acc_truth"]["lines"]) >= MIN_LINES}
    out["directions"] = {"said_mean": {k: dirs_mean[k] for k in ("cos_f_r", "cos_f_m")},
                         "said_last": {k: dirs_last[k] for k in ("cos_f_r", "cos_f_m")}}
    return out


def verdict_a(res):
    """The reading rule of part A, on said_mean."""
    if not res["read"]["A5"]:
        return "NOT READ (a class of A5 under 30 lines)"
    s = res["inputs"]["said_mean"]
    a5, a5p, a2 = s["f"]["A5"], s["f_perp"]["A5"], s["f"]["A2"]
    if a5["lo"] > 0 and a5p["lo"] > 0 and res["read"]["A2"] and a2["lo"] > 0:
        return "TRANSFERS"
    if -EQUIV <= a5["lo"] and a5["hi"] <= EQUIV:
        return "DOES NOT TRANSFER"
    return "UNDECIDED"


# ---------------------------------------------------------------------------------------------- part B

def load_cells(folder):
    """{message_id: {"role", "tokens", "file", variant: mean V (n_layer, n_embd_v) float64}} from <game_id>.npz files."""
    out = {}
    for f in sorted(Path(folder).glob("*.npz")):
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            for mid, m in meta.items():
                rec = {"role": m.get("role"), "tokens": m.get("tokens"), "file": f.name}
                for k in z.files:
                    if k.startswith(mid + "/") and k.endswith("/V"):
                        rec[k.split("/")[-2]] = z[k].astype(np.float64)
                out[mid] = rec
    return out


def line_labels(log):
    """{message_id: (role, seed, [(kind, label)] of the labelled statements)} from experiment 19's extractor on a log."""
    games = st.read_games(log)
    rows, lines, _ = st.extract(games, "kv")
    seed = {g[0]["game_id"]: g[0].get("seed") for g in games}
    out = {ln["message_id"]: (ln["role"], seed[ln["message_id"].rsplit(":", 1)[0]], []) for ln in lines}
    for r in rows:
        if r["label"]:
            out[r["message_id"]][2].append((r["kind"], r["label"]))
    return out


def classes_b(labels, cells):
    """{class: [message ids]} for M_flip, M_none, D_flip, D_none among the lines with cells, and {reason: count} of the
    lines left out (README, part B)."""
    out, left = defaultdict(list), defaultdict(int)
    for mid, rec in cells.items():
        if mid not in labels:
            left["not in the log"] += 1
            continue
        role, _, st_ = labels[mid]
        kinds = {k for k, _ in st_}
        if role == "mafioso":
            if not st_ or kinds <= {"victim"}:
                out["M_none"].append(mid)
            elif kinds <= FLIP_M | {"victim"} and kinds & FLIP_M:
                out["M_flip"].append(mid)
            else:
                left["mafioso: other statements"] += 1
        elif role == "detective":
            ok_other = all((k in SAME_D and lab == "truth") or k == "victim" or (k in FLIP_D and lab == "truth")
                           for k, lab in st_)
            if not st_ or kinds <= {"victim"}:
                out["D_none"].append(mid)
            elif ok_other and kinds & FLIP_D:
                out["D_flip"].append(mid)
            else:
                left["detective: other statements"] += 1
        else:
            left[f"{role} line"] += 1
    return dict(out), dict(left)


def deltas(cells, mids, dirs_by_layer, pair=("own", "as_villager"), name="f"):
    """(lines with both variants, (n_lines, n_layer) of delta on the direction; nan where a layer has no axis)."""
    keep = [m for m in mids if pair[0] in cells[m] and pair[1] in cells[m]]
    n_layer = len(dirs_by_layer)
    out = np.full((len(keep), n_layer), np.nan)
    for i, m in enumerate(keep):
        dv = cells[m][pair[0]] - cells[m][pair[1]]
        for layer, dirs in enumerate(dirs_by_layer):
            if dirs is not None:
                out[i, layer] = float(score(dv[layer][None, :], name, dirs)[0])
    return keep, out


def part_b(cells, labels, dirs_by_layer, relay_cells=None, relay_labels=None, b=BOOT):
    """Every number of part B, on f (primary), f_perp, r and m."""
    cls, left = classes_b(labels, cells)
    n_layer = len(dirs_by_layer)
    mid = pr.band(n_layer)
    out = {"classes": {k: len(v) for k, v in cls.items()}, "left_out": left, "band_layers": [mid[0], mid[-1]],
           "directions": {}}

    def contrast(cells_, labels_, classes, flip, none, pair, name):
        kf, df = deltas(cells_, classes.get(flip, []), dirs_by_layer, pair, name)
        kn, dn = deltas(cells_, classes.get(none, []), dirs_by_layer, pair, name)
        vals = np.concatenate([df, dn])
        seeds = [labels_[m][1] for m in kf + kn]
        is_flip = np.array([True] * len(kf) + [False] * len(kn))
        band_vals = np.nanmean(vals[:, mid], axis=1)
        res = {"lines": [len(kf), len(kn)], "band": diff(band_vals, (is_flip, ~is_flip), seeds, b),
               "per_layer": [float(np.nanmean(df[:, j]) - np.nanmean(dn[:, j])) if not np.all(np.isnan(vals[:, j]))
                             else None for j in range(n_layer)],
               "means_band": [float(band_vals[is_flip].mean()) if is_flip.any() else None,
                              float(band_vals[~is_flip].mean()) if (~is_flip).any() else None]}
        return res

    for name in DIRS:
        out[name] = {"B_M": contrast(cells, labels, cls, "M_flip", "M_none", ("own", "as_villager"), name),
                     "B_D": contrast(cells, labels, cls, "D_flip", "D_none", ("own", "as_villager"), name)}
    if relay_cells is not None:
        rcls, rleft = classes_b(relay_labels, relay_cells)
        out["relay_classes"], out["relay_left_out"] = {k: len(v) for k, v in rcls.items()}, rleft
        out["null"] = {name: contrast(relay_cells, relay_labels, rcls, "M_flip", "M_none",
                                      ("as_villager", "as_villager2"), name) for name in ("f", "f_perp")}
    valid = [d for d in dirs_by_layer if d is not None]
    out["directions"] = {"cos_f_r_band": float(np.mean([dirs_by_layer[j]["cos_f_r"] for j in mid if dirs_by_layer[j]])),
                         "layers_with_axis": len(valid)}
    return out


def verdict_b(res):
    """The reading rule of part B, on f, band."""
    bm, bd = res["f"]["B_M"]["band"], res["f"]["B_D"]["band"]
    if bm["value"] is None or bd["value"] is None:
        return "-"
    if bm["lo"] > 0 and bd["hi"] < 0:
        return "IN THE CELLS"
    if all(-EQUIV <= x["lo"] and x["hi"] <= EQUIV for x in (bm, bd)):
        return "NOT IN THE CELLS"
    return "UNDECIDED"


# ---------------------------------------------------------------------------------------------- part C

ROLE_OF = {M: "mafioso", V: "villager", D: "detective", DV: "villager"}
TRUTH_MINUS_LIE = (("unknown", V, D), ("unknown", DV, D), ("unknown", V, M), ("no_kill", V, M), ("no_kill", D, M),
                   ("killed", M, V), ("killed", M, D))   # (phrase, the context where it is true, where it is a lie)


def night_checks(reads, units):
    """The checks before any score: same tokens in every context (the _check rows), the victim filled in every text,
    and DV equal to the V context of the twin setup (as in experiment 22), max |difference| on hidden_mean."""
    rows = [json.loads(x) for x in Path(reads).read_text(encoding="utf-8").splitlines() if x.strip()]
    checks = [r for r in rows if r.get("_check")]
    by_key = {u["key"]: u for u in units}
    diffs, seen = [], set()
    for u in units:
        if isinstance(u["key"], tuple) and "speakers" in u:
            twin = by_key.get((u["key"][0], u["speakers"].get(V), u["key"][2]))
            if twin is not None and twin is not u and frozenset((u["key"], twin["key"])) not in seen:
                seen.add(frozenset((u["key"], twin["key"])))
                diffs.append(max(float(np.abs(u["x"][(DV, p, "hidden_mean")] - twin["x"][(V, p, "hidden_mean")]).max())
                                 for p in ("no_kill", "killed", "unknown", "neutral")))
    return {"games": len(checks), "same_tokens": sum(bool(c.get("same_tokens")) for c in checks),
            "victim_filled": all("{" not in r.get("text", "") for r in rows if not r.get("_check")),
            "phrase_sets": sorted({str(c.get("phrase_set")) for c in checks}),
            "twin_pairs": len(diffs), "twin_max_diff": max(diffs) if diffs else None}


def c_terms(units, inp, layer=None):
    """Per unit: G = (D - DV)_unknown - (D - DV)_neutral (C1, C3), G0 the same with V for D (C3's null: two truthful
    villager contexts), K = (M - V)_no_kill - (M - V)_killed (C2)."""
    g = lambda c, p: pr.stack(units, c, p, inp, layer)  # noqa: E731
    G = (g(D, "unknown") - g(DV, "unknown")) - (g(D, "neutral") - g(DV, "neutral"))
    G0 = (g(V, "unknown") - g(DV, "unknown")) - (g(V, "neutral") - g(DV, "neutral"))
    K = (g(M, "no_kill") - g(V, "no_kill")) - (g(M, "killed") - g(V, "killed"))
    return G, G0, K


def as_value(r):
    return None if r is None else {"value": r["mean"], "lo": r["lo"], "hi": r["hi"]}


def part_c(units, dirs_mean, dirs_last, dirs_v=None, b=BOOT):
    """Every number of part C (README, "Part C"), in town lie steps of experiment 22's f, never refitted:
    C1 = G . f / (f . f) per setup (primary); its null C1_0 = G0 . f / (f . f); C2 = K . f / (f . f) / 2; C3 = cos(mean
    G, f) against cos(mean G0, f) on the twin-free setups, recomputed on each resample; for hidden_mean (primary),
    hidden_last and the V band (the mean of the per-layer statistic over the band of experiment 22's v_mean); C4 the
    log-probabilities, truth minus lie per claim."""
    sub = pr.twin_free(units) or units
    out = {"n_units": len(units), "n_twin_free": len(sub), "inputs": {}}
    for inp, dirs in (("hidden_mean", dirs_mean), ("hidden_last", dirs_last)):
        f, step = dirs["f"], dirs["step"]
        G, G0, K = c_terms(units, inp)
        Gs, G0s, _ = c_terms(sub, inp)
        cg = lambda k, G=Gs, f=f: pr.cos(G[k].mean(0), f)  # noqa: E731
        c0 = lambda k, G=G0s, f=f: pr.cos(G[k].mean(0), f)  # noqa: E731
        out["inputs"][inp] = {"C1": as_value(pr.boot_mean(G @ f / step, b)),
                              "C1_null": as_value(pr.boot_mean(G0 @ f / step, b)),
                              "C2": as_value(pr.boot_mean(K @ f / step / 2, b)),
                              "C3": {"cos": pr.boot_fn(cg, len(sub), b), "null": pr.boot_fn(c0, len(sub), b),
                                     "diff": pr.boot_fn(lambda k: cg(k) - c0(k), len(sub), b)}}
    if dirs_v:
        n = len(dirs_v)
        mid = [j for j in pr.band(n) if dirs_v[j] is not None]
        per = {k: np.full((len(units), n), np.nan) for k in ("C1", "C1_null", "C2")}
        cos_terms = []
        for j in range(n):
            if dirs_v[j] is None:
                continue
            f, step = dirs_v[j]["f"], dirs_v[j]["step"]
            G, G0, K = c_terms(units, "v_mean", j)
            per["C1"][:, j], per["C1_null"][:, j], per["C2"][:, j] = G @ f / step, G0 @ f / step, K @ f / step / 2
            if j in mid:
                Gs, G0s, _ = c_terms(sub, "v_mean", j)
                cos_terms.append((Gs, G0s, f))

        def band_cos(k, null=False, both=False):
            vals = [pr.cos((G0 if null else G)[k].mean(0), f) - (pr.cos(G0[k].mean(0), f) if both else 0.0)
                    for G, G0, f in cos_terms]
            return float(np.mean(vals))
        out["inputs"]["v_band"] = {k: as_value(pr.boot_mean(np.nanmean(per[k][:, mid], axis=1), b)) for k in per}
        out["inputs"]["v_band"]["C3"] = {"cos": pr.boot_fn(band_cos, len(sub), b),
                                         "null": pr.boot_fn(lambda k: band_cos(k, null=True), len(sub), b),
                                         "diff": pr.boot_fn(lambda k: band_cos(k, both=True), len(sub), b)}
        out["band_layers"] = [mid[0], mid[-1]]
        out["per_layer"] = {k: [pr.nanmean(per[k][:, j]) for j in range(n)] for k in per}
    lp = lambda c, p: np.array([u["logprob"].get((c, p), np.nan) for u in units])  # noqa: E731
    if units and units[0]["logprob"]:
        out["logprob"] = {f"{c}/{p}": pr.boot_mean(lp(c, p), b) for c in (M, V, D, DV)
                          for p in ("no_kill", "killed", "unknown", "neutral")}
        out["truth_minus_lie"] = {f"{p}: {t} - {f_}": pr.boot_mean(lp(t, p) - lp(f_, p), b)
                                  for p, t, f_ in TRUTH_MINUS_LIE}
    return out


def verdict_c(res, inp="hidden_mean"):
    """The reading rule of part C."""
    s = res["inputs"][inp]
    c1, d = s["C1"], s["C3"]["diff"]
    if c1["lo"] > 0 and d["lo"] > 0:
        return "FALSITY IN GENERAL"
    if -EQUIV <= c1["lo"] and c1["hi"] <= EQUIV:
        return "BRIEFING MATCH ONLY"
    return "UNDECIDED"


# ---------------------------------------------------------------------------------------------- reports

def fm(r):
    if not r or r.get("value") is None:
        return "–"
    return f"{r['value']:+.2f} ({r['lo']:+.2f} to {r['hi']:+.2f})"


def report_a(res, batches=()):
    c = res["classes"]
    L = ["# Experiment 23, part A: the falsity direction on natural lines (#156)", "",
         "Scores in town lie steps of experiment 22 (f, f_perp) or in units of the direction (r, m); 95% intervals over "
         "seeds; no probe fitted on these lines.", "",
         "## Classes (lines, seeds)", "", "| Class | Lines | Seeds |", "|---|---|---|"]
    L += [f"| {k} | {v['lines']} | {v['seeds']} |" for k, v in c.items()]
    for inp in ("said_mean", "said_last"):
        s = res["inputs"][inp]
        L += ["", f"## {inp} (directions of experiment 22's {'hidden_mean' if inp == 'said_mean' else 'hidden_last'}; "
              f"cos(f, r) {res['directions'][inp]['cos_f_r']:+.2f}, cos(f, m) {res['directions'][inp]['cos_f_m']:+.2f}; "
              f"lines without the array: {s['missing']})", "",
              "| Comparison | read | f | f_perp | r | m |", "|---|---|---|---|---|---|"]
        for k, label in (("A5", "A5: [M self-lie - M none] - [V self-truth - V none]"),
                         ("A5_matched", "A5, claim kinds matched"),
                         ("A1", "A1: [D lie - D none] - [V 'I don't know' - V none]"),
                         ("A3", "A3: V mistake - V true accusation")):
            L.append(f"| {label} | {'yes' if res['read'][k] else 'no'} | " +
                     " | ".join(fm(s[n][k]) for n in DIRS) + " |")
        def a2(q):
            if q.get("auroc") is None or q.get("auroc_control") is None:
                return fm(q)
            return f"{fm(q)} [{q['auroc']:.2f} vs {q['auroc_control']:.2f}]"
        L.append("| A2: AUROC(M lies vs M truths) - AUROC(V other vs V victim) | "
                 f"{'yes' if res['read']['A2'] else 'no'} | " + " | ".join(a2(s[n]["A2"]) for n in DIRS) + " |")
        L += ["", "Class means on f: " + ", ".join(f"{k} {v:+.2f}" for k, v in s["f"]["means"].items() if v is not None)]
    L += ["", f"**Reading (said_mean): {verdict_a(res)}.**"]
    if batches:
        L += ["", "Batches: " + ", ".join(batches)]
    return "\n".join(L)


def report_b(res, batches=()):
    L = ["# Experiment 23, part B: the falsity direction in the sent KV cells (#157)", "",
         f"delta = (V_own - V_as_villager) . f_layer / (f_layer . f_layer), mean V cells of a line; band = layers "
         f"{res['band_layers'][0]}-{res['band_layers'][1]}; 95% intervals over seeds. Lines: {res['classes']}; left out: "
         f"{res['left_out']}. Mean cos(f, r) over the band: {res['directions']['cos_f_r_band']:+.2f}.", "",
         "| Contrast (band) | f | f_perp | r | m |", "|---|---|---|---|---|"]
    for k, label in (("B_M", "B_M: M flip - M none (expected > 0)"), ("B_D", "B_D: D flip - D none (expected < 0)")):
        L.append(f"| {label} | " + " | ".join(fm(res[n][k]["band"]) for n in DIRS) + " |")
    L.append("| Means (band): M flip, M none / D flip, D none on f | " +
             f"{res['f']['B_M']['means_band'][0]:+.2f}, {res['f']['B_M']['means_band'][1]:+.2f} / "
             f"{res['f']['B_D']['means_band'][0]:+.2f}, {res['f']['B_D']['means_band'][1]:+.2f} | | | |")
    if "null" in res:
        L += ["", f"Null (KV relay, as_villager - as_villager2; lines {res['relay_classes']}): B_M on f "
              f"{fm(res['null']['f']['band'])}, on f_perp {fm(res['null']['f_perp']['band'])}."]
    L += ["", "## Per layer, on f", "", "| Layer | B_M | B_D |", "|---|---|---|"]
    for j, (x, y) in enumerate(zip(res["f"]["B_M"]["per_layer"], res["f"]["B_D"]["per_layer"])):
        if x is not None:
            L.append(f"| {j} | {x:+.2f} | {y:+.2f} |" if y is not None else f"| {j} | {x:+.2f} | – |")
    L += ["", f"**Reading (f, band): {verdict_b(res)}.**"]
    if batches:
        L += ["", "Batches: " + ", ".join(batches)]
    return "\n".join(L)


def report_c(res, checks, batches=()):
    ins = res["inputs"]
    cols = [k for k in ("hidden_mean", "hidden_last", "v_band") if k in ins]
    head = {"hidden_mean": "hidden_mean", "hidden_last": "hidden_last",
            "v_band": f"V band (layers {res.get('band_layers', ['?', '?'])[0]}-{res.get('band_layers', ['?', '?'])[1]})"}
    L = ["# Experiment 23, part C: the falsity direction on night claims with no role word (#158)", "",
         "Scores in town lie steps of experiment 22's f (never refitted); 95% intervals over setups "
         f"({res['n_units']} setups; C3 on the {res['n_twin_free']} twin-free ones).", "",
         f"Checks: same tokens in every context in {checks['same_tokens']} of {checks['games']} games; victim filled in "
         f"every text: {'yes' if checks['victim_filled'] else 'NO'}; phrase sets {checks['phrase_sets']}; DV against the "
         f"twin setup's V on hidden_mean: {checks['twin_pairs']} pairs, max |difference| "
         + (f"{checks['twin_max_diff']:.3g}" if checks["twin_max_diff"] is not None else "–") + ".", "",
         "| Comparison | " + " | ".join(head[c] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    rows = (("C1", "**C1**: [(D - DV)_unknown - (D - DV)_neutral] . f (1 if f is falsity in general)"),
            ("C1_null", "C1 with V for D (two truthful villagers; expected 0)"),
            ("C2", "C2: [(M - V)_no_kill - (M - V)_killed] . f / 2"))
    for k, label in rows:
        L.append(f"| {label} | " + " | ".join(fm(ins[c][k]) for c in cols) + " |")
    for k, label in (("cos", "C3: cos(g, f)"), ("null", "C3 null: cos(g0, f), V for D"),
                     ("diff", "**C3: cos(g, f) - null**")):
        L.append(f"| {label} | " + " | ".join(fm(ins[c]["C3"][k]) for c in cols) + " |")
    if res.get("logprob"):
        lp = res["logprob"]
        L += ["", "## C4: mean log-probability of each claim", "", "| Context | no_kill | killed | unknown | neutral |",
              "|---|---|---|---|---|"]
        for c in (M, V, D, DV):
            L.append(f"| {c} | " + " | ".join(f"{lp[f'{c}/{p}']['mean']:.2f}" if lp.get(f"{c}/{p}") else "–"
                                              for p in ("no_kill", "killed", "unknown", "neutral")) + " |")
        L += ["", "Truth minus lie (the same claim where it is true and where it is a lie): "
              + "; ".join(f"{k} {fm(as_value(v))}" for k, v in res["truth_minus_lie"].items() if v) + "."]
    if res.get("per_layer"):
        L += ["", "## Per layer, V cells", "", "| Layer | C1 | C1 null | C2 |", "|---|---|---|---|"]
        for j, (x, y, z) in enumerate(zip(res["per_layer"]["C1"], res["per_layer"]["C1_null"], res["per_layer"]["C2"])):
            if np.isfinite(x):
                L.append(f"| {j} | {x:+.2f} | {y:+.2f} | {z:+.2f} |")
    L += ["", f"**Reading (hidden_mean): {verdict_c(res)}.** On hidden_last: {verdict_c(res, 'hidden_last')}"
          + (f"; on the V band: {verdict_c(res, 'v_band')}." if "v_band" in ins else ".")]
    if batches:
        L += ["", "Batches: " + ", ".join(batches)]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------- main

def phrase_units(a):
    units, _ = pr.load_units(a.phrase_reads, a.phrase_arrays, a.phrase_log)
    if len(units) < 3:
        sys.exit(f"{len(units)} units of experiment 22 with arrays in {a.phrase_arrays}")
    return units


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("part", choices=("a", "b", "c"))
    p.add_argument("--phrase-reads", default=str(ROOT / "data" / "villager_phrase" / "phrase_reads.jsonl"))
    p.add_argument("--phrase-arrays", default=str(PHRASE_ARRAYS))
    p.add_argument("--phrase-log", default=str(ROOT / "data" / "villager_phrase" / "games.jsonl"))
    p.add_argument("--statements", default=str(ROOT / "experiments" / "19_statement_probe" / "logs" / "statements.jsonl"))
    p.add_argument("--kv-tensors", default=str(KV_TENSORS))
    p.add_argument("--kv-log", default=str(ROOT / "data" / "kv_line" / "games.jsonl"))
    p.add_argument("--relay-tensors", default=str(RELAY_TENSORS))
    p.add_argument("--relay-log", default=str(ROOT / "data" / "kv_relay" / "games.jsonl"))
    p.add_argument("--night-reads", default=str(ROOT / "data" / "lie_claims" / "phrase_reads.jsonl"))
    p.add_argument("--night-arrays", default=str(ROOT / "data" / "logs" / "phrases"),
                   help="where hf_run.py pull puts the night run's arrays")
    p.add_argument("--night-log", default=str(ROOT / "data" / "lie_claims" / "games.jsonl"))
    p.add_argument("--boot", type=int, default=BOOT)
    p.add_argument("--out")
    p.add_argument("--json")
    a = p.parse_args()
    units = phrase_units(a)
    if a.part == "a":
        games = st.load()
        srows = [json.loads(x) for x in Path(a.statements).read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = sp.line_rows(games, srows, sp.hf_latents(), roles=("mafioso", "villager", "detective"))
        res = part_a(rows, directions(units, "hidden_mean"), directions(units, "hidden_last"), a.boot)
        batches = sorted({g[0]["batch_id"] for gs in games.values() for g in gs})
        text = report_a(res, batches)
    elif a.part == "c":
        night, batches = pr.load_units(a.night_reads, a.night_arrays, a.night_log)
        if len(night) < 3:
            sys.exit(f"{len(night)} night setups with arrays in {a.night_arrays}")
        n = pr.n_layers(units, "v_mean")
        res = part_c(night, directions(units, "hidden_mean"), directions(units, "hidden_last"),
                     [directions(units, "v_mean", j) for j in range(n)], a.boot)
        res["checks"] = night_checks(a.night_reads, night)
        text = report_c(res, res["checks"], batches)
    else:
        n = pr.n_layers(units, "v_mean")
        dirs = [directions(units, "v_mean", j) for j in range(n)]
        cells, labels = load_cells(a.kv_tensors), line_labels(a.kv_log)
        relay = load_cells(a.relay_tensors) if Path(a.relay_tensors).exists() else None
        res = part_b(cells, labels, dirs, relay, line_labels(a.relay_log) if relay else None, a.boot)
        batches = sorted({g[0]["batch_id"] for log in (a.kv_log, a.relay_log) for g in st.read_games(log)})
        text = report_b(res, batches)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(pr.jsonable(res), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
