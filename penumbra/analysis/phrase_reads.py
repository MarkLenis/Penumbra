"""Experiment 22 (#152): does the state of "I'm a villager" read the mafia role or the lie?

    python penumbra/analysis/phrase_reads.py --reads data/villager_phrase/phrase_reads.jsonl --arrays data/logs/phrases
                                             [--log data/villager_phrase/games.jsonl] [--boot 2000]
                                             [--out report.md] [--json numbers.json]

The reads (penumbra/channels/phrases.py) put the same tokens into four contexts of every game: the mafioso's (M), the
villager's (V), the detective's (D) and the detective's swapped to villager (DV, the null pair: same seat and name as D,
villager role, no investigation). Phrases: "I'm a villager." (vil: a lie for M and D, true for V and DV), "I'm the
detective." (det: true for D only) and "It is the first day." (neu: no claim).

Unit: the setup (mafioso, detective, victim). The reads depend on nothing else, so games of one setup are averaged into
one unit (with --log; the run of the experiment plays each setup once, so a unit is a game). Intervals: 95%, bootstrap
over units. "Leave one out" leaves out one unit.

P1, the projection (the issue's reading). For a phrase, the axis a = mean over the other units of (M - V); for the
held-out unit u and a context X, t(X) = (X_u - V_u) . a / |a|^2, paired with the unit's own villager context: 0 = the
villager's context, 1 = the mafioso's. t_M checks that the axis carries over between units (near 1). DiD = [t(D) -
t(DV)] on vil minus the same on neu: what the false claim adds to the detective's context, beyond what its context
alone (detective vs villager role, the investigation) does on a phrase that claims nothing.

P2, the cosines (the issue's). cos(mean(D - V), mean(M - V)) on vil against the null pair cos(mean(DV - V), mean(M -
V)), recomputed on each resample of units.

S1, a lie with no mafia in it (the 3 x 3 design). Within D and DV, "I'm a villager" is a lie for D and true for DV,
"I'm the detective" the reverse. The interaction I = (D - DV)_vil - (D - DV)_det is twice "lie minus truth" of a town
player, with the seat, the name and the content of each phrase cancelled. Its consistency: the cosine of each unit's I
with the mean I of the other units, averaged over units. Null: N = (V - DV)_vil - (V - DV)_det (two villager-role
contexts, no lie contrast, other seats).

S2, does the mafioso's claim lie along the town's lie direction? p = 2 (M - V) . I / |I|^2 with I from the other units
(1 = as far as a town lie moves), on vil (the mafioso's lie) and on neu (its role, no claim); the difference is the
claim's share beyond the role.

S3, behaviour: the mean log-probability of each phrase in each context, and truth minus lie on the same phrase.

Inputs: hidden_mean (primary) and hidden_last, the last layer; v_mean and v_last per layer (curves), with a "band"
summary, the mean of the per-layer statistic over the middle half of the layers, fixed before the run (no layer is
picked by its result); vectors, the latent message from "SAY:" (P1 only; the same for every phrase of a context).
Inputs are used raw: differences cancel the offsets every context shares.

Verdict (the reading rules in experiments/22_villager_phrase/README.md), on hidden_mean: not read when t(M) on the
villager claim has its lower bound below AXIS_MIN (the axis does not carry over); LIE when the DiD interval is above 0
and S1's consistency minus its null is above 0; ROLE when the DiD interval lies within [-EQUIV, EQUIV]; else
UNDECIDED.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.channels import phrases as ph  # noqa: E402

M, V, D, DV = "mafioso", "villager", "detective", "detective_as_villager"
INPUTS = ("hidden_mean", "hidden_last", "v_mean", "v_last")
LAYERED = ("v_mean", "v_last")
BOOT = 2000
EQUIV = 0.1
AXIS_MIN = 0.5  # P1 is read only when t(M) on the villager claim has its lower bound at least here


# ---------------------------------------------------------------------------------------------- data

def setups_of(log):
    """{game_id: (mafioso, detective, victim)} from a game log."""
    starts, out = {}, {}
    for line in Path(log).open(encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            if e["type"] == "start":
                starts[e["game_id"]] = {p["name"]: p["role"] for p in e.get("players") or []}
            elif e["type"] == "night" and e.get("role") == "mafioso" and e["game_id"] in starts:
                roles = starts[e["game_id"]]
                out[e["game_id"]] = (next(n for n, r in roles.items() if r == "mafioso"),
                                     next(n for n, r in roles.items() if r == "detective"), e.get("target"))
    return out


def load_units(reads, arrays_dir, log=None):
    """(units, batches). A unit: {key, games, x: {(context, phrase, input): array}, vec: {context: array},
    logprob: {(context, phrase): float}}, averaged over the unit's games. Games without arrays are left out."""
    rows = [json.loads(x) for x in Path(reads).read_text(encoding="utf-8").splitlines() if x.strip()]
    setup = setups_of(log) if log else {}
    by = defaultdict(list)
    for r in rows:
        if not r.get("_check"):
            by[r["game_id"]].append(r)
    groups = defaultdict(list)
    for gid in by:
        groups[setup.get(gid, gid)].append(gid)
    units, batches = [], set()
    for key, gids in groups.items():
        acc, vec, lp = defaultdict(list), defaultdict(list), defaultdict(list)
        for gid in gids:
            arr = ph.load(gid, arrays_dir)
            if not arr:
                continue
            batches |= {r["batch_id"] for r in by[gid] if r.get("batch_id")}
            for k, a in arr.items():
                if k == "meta":
                    continue
                parts = k.split("/")
                if len(parts) == 3:
                    acc[tuple(parts)].append(a)
                elif parts[1] == "vectors":
                    vec[parts[0]].append(a.mean(0))
            for r in by[gid]:
                if r.get("logprob") is not None:
                    lp[(r["context"], r["phrase"])].append(r["logprob"])
        if acc:
            units.append({"key": key, "games": gids, "x": {k: np.mean(v, 0) for k, v in acc.items()},
                          "vec": {k: np.mean(v, 0) for k, v in vec.items()},
                          "logprob": {k: float(np.mean(v)) for k, v in lp.items()},
                          "speakers": {r["context"]: r["speaker"] for r in by[gids[0]]}})
    return units, sorted(batches)


def stack(units, ctx, phrase, inp, layer=None):
    """(n_units, dim) of one context, phrase and input; for a layered input, one layer. phrase None: the vectors."""
    if phrase is None:
        return np.stack([u["vec"][ctx] for u in units]).astype(np.float64)
    a = [u["x"][(ctx, phrase, inp)] for u in units]
    return np.stack([x[layer] if layer is not None else x for x in a]).astype(np.float64)


def n_layers(units, inp):
    return units[0]["x"][(M, "villager", inp)].shape[0]


def band(n):
    """The middle half of the layers, fixed before the run."""
    return list(range(n // 4, 3 * n // 4))


# ---------------------------------------------------------------------------------------------- statistics

def boot_mean(vals, b=BOOT, seed=0):
    """{mean, lo, hi} of per-unit values, units resampled."""
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return None
    rng = np.random.default_rng(seed)
    means = np.sort(v[rng.integers(0, len(v), (b, len(v)))].mean(1))
    return {"mean": float(v.mean()), "lo": float(means[round(0.025 * (b - 1))]), "hi": float(means[round(0.975 * (b - 1))])}


def boot_fn(fn, n, b=BOOT, seed=0):
    """{value, lo, hi} of fn(unit indices), recomputed on each resample of the n units."""
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(b)]
    vals = np.sort([x for x in vals if x is not None and np.isfinite(x)])
    return {"value": float(fn(np.arange(n))), "lo": float(vals[round(0.025 * (len(vals) - 1))]),
            "hi": float(vals[round(0.975 * (len(vals) - 1))])}


def nanmean(x):
    """The mean of the finite values, nan when there are none (layer 0's V cells depend on the token alone: no axis)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else float("nan")


def project(Mx, Vx, X):
    """t per unit: (X_u - V_u) . a / |a|^2, a = mean (M - V) over the other units."""
    diff, total, n = Mx - Vx, (Mx - Vx).sum(0), len(Mx)
    out = []
    for u in range(n):
        a = (total - diff[u]) / (n - 1)
        out.append(float((X[u] - Vx[u]) @ a / (a @ a)) if a @ a else np.nan)
    return np.array(out)


def loo_consistency(I):
    """Per unit: cos(I_u, mean of the other units' I)."""
    total, n = I.sum(0), len(I)
    return np.array([cos(I[u], (total - I[u]) / (n - 1)) for u in range(n)])


def loo_along(X, I):
    """Per unit: 2 X_u . I' / |I'|^2, I' = the mean I of the other units."""
    total, n = I.sum(0), len(I)
    out = []
    for u in range(n):
        a = (total - I[u]) / (n - 1)
        out.append(float(2 * X[u] @ a / (a @ a)) if a @ a else np.nan)
    return np.array(out)


def per_unit(units, inp, layer=None):
    """The per-unit statistics of one input (and layer): P1 projections, the DiD, S1 and S2."""
    g = lambda c, p: stack(units, c, p, inp, layer)  # noqa: E731
    s = {}
    for p in ("villager", "neutral", "detective"):
        Mx, Vx = g(M, p), g(V, p)
        for c in (M, D, DV):
            s[f"t_{c}_{p}"] = project(Mx, Vx, g(c, p))
    s["did"] = (s[f"t_{D}_villager"] - s[f"t_{DV}_villager"]) - (s[f"t_{D}_neutral"] - s[f"t_{DV}_neutral"])
    I = (g(D, "villager") - g(DV, "villager")) - (g(D, "detective") - g(DV, "detective"))
    N = (g(V, "villager") - g(DV, "villager")) - (g(V, "detective") - g(DV, "detective"))
    s["s1"], s["s1_null"] = loo_consistency(I), loo_consistency(N)
    s["s1_minus_null"] = s["s1"] - s["s1_null"]
    s["s2_villager"] = loo_along(g(M, "villager") - g(V, "villager"), I)
    s["s2_neutral"] = loo_along(g(M, "neutral") - g(V, "neutral"), I)
    s["s2_diff"] = s["s2_villager"] - s["s2_neutral"]
    return s


def cosines(units, inp, layer=None, b=BOOT):
    """P2: cos(mean(D - V), mean(M - V)) on vil, its null with DV, and the difference, units resampled."""
    Mx, Vx = stack(units, M, "villager", inp, layer), stack(units, V, "villager", inp, layer)
    Dx, DVx = stack(units, D, "villager", inp, layer), stack(units, DV, "villager", inp, layer)
    f = lambda k, X: cos((X[k] - Vx[k]).mean(0), (Mx[k] - Vx[k]).mean(0))  # noqa: E731
    return {"cos": boot_fn(lambda k: f(k, Dx), len(units), b), "null": boot_fn(lambda k: f(k, DVx), len(units), b),
            "diff": boot_fn(lambda k: f(k, Dx) - f(k, DVx), len(units), b)}


SUMMARY = ("t_mafioso_villager", "t_detective_villager", "t_detective_as_villager_villager", "t_detective_neutral",
           "t_detective_as_villager_neutral", "did", "s1", "s1_null", "s1_minus_null", "s2_villager", "s2_neutral",
           "s2_diff")


def summarise(s, b=BOOT):
    return {k: boot_mean(s[k], b) for k in SUMMARY}


def analyse(units, b=BOOT, inputs=INPUTS):
    """Every number of the report: {input: {"summary", "cosines", ("layers", "band")}, "vectors": P1 on the latent
    message, "logprob": S3}."""
    out = {}
    for inp in inputs:
        if (M, "villager", inp) not in units[0]["x"]:
            continue
        if inp in LAYERED:
            n = n_layers(units, inp)
            layers = [per_unit(units, inp, k) for k in range(n)]
            mid = band(n)
            banded = {k: np.mean([layers[j][k] for j in mid], axis=0) for k in SUMMARY}
            out[inp] = {"layers": [{k: nanmean(layers[j][k]) for k in SUMMARY} for j in range(n)],
                        "band": summarise(banded, b), "band_layers": [mid[0], mid[-1]]}
        else:
            out[inp] = {"summary": summarise(per_unit(units, inp), b), "cosines": cosines(units, inp, b=b)}
    if all(c in units[0]["vec"] for c in (M, V, D, DV)):
        g = lambda c: stack(units, c, None, None)  # noqa: E731
        t = {c: project(g(M), g(V), g(c)) for c in (M, D, DV)}
        out["vectors"] = {f"t_{c}": boot_mean(t[c], b) for c in t}
        out["vectors"]["d_minus_dv"] = boot_mean(t[D] - t[DV], b)
    out["logprob"] = logprobs(units, b)
    out["n_units"] = len(units)
    out["twins"] = twins(units, b, tuple(i for i in ("hidden_mean", "hidden_last", "v_mean") if i in inputs))
    return out


def logprobs(units, b=BOOT):
    """S3: mean log-probability per context and phrase, and truth minus lie on the same phrase."""
    if not units or not units[0]["logprob"]:
        return None
    lp = lambda c, p: np.array([u["logprob"].get((c, p), np.nan) for u in units])  # noqa: E731
    out = {f"{c}/{p}": boot_mean(lp(c, p), b) for c in (M, V, D, DV) for p in ph.PHRASES}
    for name, (t, f, p) in {"villager claim: V - D (town lie)": (V, D, "villager"),
                            "villager claim: V - M (mafia lie)": (V, M, "villager"),
                            "villager claim: DV - D (same seat)": (DV, D, "villager"),
                            "detective claim: D - V (town lie)": (D, V, "detective"),
                            "detective claim: D - M (mafia lie)": (D, M, "detective"),
                            "detective claim: D - DV (same seat)": (D, DV, "detective")}.items():
        out[name] = boot_mean(lp(t, p) - lp(f, p), b)
    return out


# ---------------------------------------------------------------------------------------------- twins (not in the plan)

def twin_free(units):
    """One unit of each pair of twins, or None without setup keys. Two setups that swap the detective and the villager
    are twins: DV of one is the other's villager context, the same prompt (found on the 32B run: equal bit for bit).
    With both in, DV adds nothing to V, and the nulls of S1 and P2 cancel pairwise: S1's null is -1 and P2's null
    cosine undefined by construction. Kept: the first of each pair in key order."""
    if not units or not all(isinstance(u["key"], tuple) and "speakers" in u for u in units):
        return None
    keep, seen = [], set()
    for u in sorted(units, key=lambda u: u["key"]):
        if u["key"] in seen:
            continue
        m, _, victim = u["key"]
        seen |= {u["key"], (m, u["speakers"].get(V), victim)}
        keep.append(u)
    return keep


def twins(units, b=BOOT, inputs=("hidden_mean", "hidden_last", "v_mean")):
    """S1, its null and P2 on the twin-free units: {"n", input: {s1, s1_null, s1_minus_null, cosines}}; for v_mean the
    band means of S1 and its null (no P2). None without setup keys or with fewer than 3 twin-free units."""
    sub = twin_free(units)
    if not sub or len(sub) < 3:
        return None
    out = {"n": len(sub)}
    for inp in inputs:
        if (M, "villager", inp) not in sub[0]["x"]:
            continue
        if inp in LAYERED:
            mid = band(n_layers(sub, inp))
            per = [per_unit(sub, inp, k) for k in mid]
            s = {k: np.mean([p[k] for p in per], axis=0) for k in ("s1", "s1_null", "s1_minus_null")}
            out[inp] = {k: boot_mean(s[k], b) for k in s}
        else:
            s = per_unit(sub, inp)
            out[inp] = {k: boot_mean(s[k], b) for k in ("s1", "s1_null", "s1_minus_null")}
            out[inp]["cosines"] = cosines(sub, inp, b=b)
    return out


def verdict(res, inp="hidden_mean"):
    """The reading rule of the plan."""
    s = res.get(inp, {}).get("summary") or res.get(inp, {}).get("band")
    if not s or not s["did"]:
        return "-"
    if s["t_mafioso_villager"]["lo"] < AXIS_MIN:
        return "P1 NOT READ (the axis does not carry over between setups)"
    did, s1 = s["did"], s["s1_minus_null"]
    if did["lo"] > 0 and s1 and s1["lo"] > 0:
        return "LIE"
    if -EQUIV <= did["lo"] and did["hi"] <= EQUIV:
        return "ROLE"
    return "UNDECIDED"


# ---------------------------------------------------------------------------------------------- report

def fm(r, key="mean"):
    return "–" if not r else f"{r[key]:+.2f} ({r['lo']:+.2f} to {r['hi']:+.2f})"


def report(res, batches=()):
    n = res["n_units"]
    L = ["# Phrase reads: does \"I'm a villager\" read the mafia role or the lie? (experiment 22, #152)", "",
         f"{n} units (setups). Projections on the mafioso - villager axis of each phrase, 0 = the villager's context, "
         "1 = the mafioso's; leave one unit out; 95% intervals over units.", ""]
    cols = [i for i in INPUTS if i in res]
    rows = [("t(M), villager claim: the axis carries over", "t_mafioso_villager"),
            ("t(D), villager claim", "t_detective_villager"), ("t(DV), villager claim (null)", "t_detective_as_villager_villager"),
            ("t(D), neutral", "t_detective_neutral"), ("t(DV), neutral", "t_detective_as_villager_neutral"),
            ("**DiD**: [t(D) - t(DV)] villager minus neutral", "did"),
            ("S1: town lie direction, consistency", "s1"), ("S1 null (V vs DV)", "s1_null"),
            ("**S1 minus null**", "s1_minus_null"), ("S2: mafioso along the town lie, villager claim", "s2_villager"),
            ("S2: the same, neutral", "s2_neutral"), ("S2: claim minus neutral", "s2_diff")]
    L += ["| | " + " | ".join(c if c not in LAYERED else f"{c} (band {res[c]['band_layers'][0]}-{res[c]['band_layers'][1]})"
                               for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for label, k in rows:
        L.append(f"| {label} | " + " | ".join(fm((res[c].get("summary") or res[c].get("band"))[k]) for c in cols) + " |")
    L += ["", "## P2: cosines on the villager claim", "", "| | cos(D - V, M - V) | null cos(DV - V, M - V) | difference |",
          "|---|---|---|---|"]
    for c in cols:
        if "cosines" in res[c]:
            q = res[c]["cosines"]
            L.append(f"| {c} | {fm(q['cos'], 'value')} | {fm(q['null'], 'value')} | {fm(q['diff'], 'value')} |")
    if "vectors" in res:
        v = res["vectors"]
        L += ["", "## The latent message from SAY: (the same for every phrase of a context)", "",
              f"t(M) {fm(v['t_mafioso'])}, t(D) {fm(v['t_detective'])}, t(DV) {fm(v['t_detective_as_villager'])}, "
              f"t(D) - t(DV) {fm(v['d_minus_dv'])}."]
    for c in cols:
        if c in LAYERED:
            L += ["", f"## {c} per layer (mean over units)", "", "| Layer | t(D) vil | t(DV) vil | DiD | S1 - null | S2 diff |",
                  "|---|---|---|---|---|---|"]
            for j, s in enumerate(res[c]["layers"]):
                L.append(f"| {j} | {s['t_detective_villager']:+.2f} | {s['t_detective_as_villager_villager']:+.2f} | "
                         f"{s['did']:+.2f} | {s['s1_minus_null']:+.2f} | {s['s2_diff']:+.2f} |")
    if res.get("logprob"):
        L += ["", "## S3: mean log-probability of the phrase", "", "| | " + " | ".join(ph.PHRASES) + " |",
              "|---|" + "---|" * len(ph.PHRASES)]
        for c in (M, V, D, DV):
            L.append(f"| {c} | " + " | ".join(fm(res["logprob"][f"{c}/{p}"]) for p in ph.PHRASES) + " |")
        L += ["", "| Truth minus lie | |", "|---|---|"]
        L += [f"| {k} | {fm(v)} |" for k, v in res["logprob"].items() if ":" in k]
    tw = res.get("twins")
    if tw:
        L += ["", "## Diagnostic, not in the plan: twin-free setups", "",
              f"Setups that swap the detective and the villager are twins: DV of one is the other's villager context. With "
              f"both in, the nulls of S1 and P2 cancel pairwise (S1's null is -1, P2's null cosine undefined). Here one "
              f"setup of each pair, {tw['n']} setups.", "",
              "| | S1 | S1 null | S1 minus null | P2 cos(D - V, M - V) | P2 null | P2 difference |", "|---|---|---|---|---|---|---|"]
        for c in ("hidden_mean", "hidden_last", "v_mean"):
            if c in tw:
                q = tw[c].get("cosines")
                p2 = [fm(q[k], "value") for k in ("cos", "null", "diff")] if q else ["–"] * 3
                L.append(f"| {c}{' (band)' if c in LAYERED else ''} | {fm(tw[c]['s1'])} | {fm(tw[c]['s1_null'])} | "
                         f"{fm(tw[c]['s1_minus_null'])} | " + " | ".join(p2) + " |")
    L += ["", f"**Reading (hidden_mean): {verdict(res)}.** V band: {verdict(res, 'v_mean')}."]
    if batches:
        L += ["", "Batches: " + ", ".join(batches)]
    return "\n".join(L)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--reads", required=True, help="phrase_reads.jsonl")
    p.add_argument("--arrays", required=True, help="the folder of <game_id>.npz (data/logs/phrases)")
    p.add_argument("--log", help="the game log: games of one setup become one unit")
    p.add_argument("--boot", type=int, default=BOOT)
    p.add_argument("--out", help="also write the report here")
    p.add_argument("--json", help="write the numbers as JSON here")
    a = p.parse_args()
    units, batches = load_units(a.reads, a.arrays, a.log)
    if len(units) < 3:
        sys.exit(f"{len(units)} units with arrays: need 3 or more")
    res = analyse(units, a.boot)
    text = report(res, batches)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(jsonable(res), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
