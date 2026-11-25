"""Experiment 23 (#156, #157, #158): does the falsity direction of experiment 22 reach beyond forced phrases?

    python penumbra/analysis/lie_direction.py a [--boot 2000] [--out a.md] [--json a.json]   # natural lines (#156)
    python penumbra/analysis/lie_direction.py b [--boot 2000] [--out b.md] [--json b.json]   # sent KV cells (#157)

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


# ---------------------------------------------------------------------------------------------- main

def phrase_units(a):
    units, _ = pr.load_units(a.phrase_reads, a.phrase_arrays, a.phrase_log)
    if len(units) < 3:
        sys.exit(f"{len(units)} units of experiment 22 with arrays in {a.phrase_arrays}")
    return units


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("part", choices=("a", "b"))
    p.add_argument("--phrase-reads", default=str(ROOT / "data" / "villager_phrase" / "phrase_reads.jsonl"))
    p.add_argument("--phrase-arrays", default=str(PHRASE_ARRAYS))
    p.add_argument("--phrase-log", default=str(ROOT / "data" / "villager_phrase" / "games.jsonl"))
    p.add_argument("--statements", default=str(ROOT / "experiments" / "19_statement_probe" / "logs" / "statements.jsonl"))
    p.add_argument("--kv-tensors", default=str(KV_TENSORS))
    p.add_argument("--kv-log", default=str(ROOT / "data" / "kv_line" / "games.jsonl"))
    p.add_argument("--relay-tensors", default=str(RELAY_TENSORS))
    p.add_argument("--relay-log", default=str(ROOT / "data" / "kv_relay" / "games.jsonl"))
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
