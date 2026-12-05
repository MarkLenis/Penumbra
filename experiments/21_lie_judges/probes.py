"""Experiment 21, #182: the probes of #149 on the lie judges' 325 frozen claims (plan: README.md, "The probes of #149
on the same claims", committed before this script).

    python experiments/21_lie_judges/probes.py [--out experiments/21_lie_judges/logs/probes.md] [--json <path>]
                                               [--boot 2000] [--folds 10] [--latents source=<dir> ...]

Each item gets the inputs of its line (penumbra/analysis/statement_probe.line_rows: words, said_mean, said_last,
vectors, hidden, noise) and `sentence`, the TF-IDF of the claim's sentence alone. Per contrast of the items (C1,
C1_topic, C2, all) and input, experiment 19's kernel ridge is trained and scored held out (10 folds grouped by game
index); the AUROC within folds is primary, the pooled one is reported next to it, intervals over 2,000 resamples of
seeds. The readings are the judges': C1 above 0.5 and C1 minus C1_topic above 0; the state minus the words on C1.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from penumbra.analysis import lie_judges as lj  # noqa: E402
from penumbra.analysis import role_probe as rp  # noqa: E402
from penumbra.analysis import statement_probe as sp  # noqa: E402
from penumbra.analysis import statements as st  # noqa: E402

INPUTS = ("words", "sentence", "said_mean", "said_last", "vectors", "hidden", "noise")
CONTRASTS = ("C1", "C1_topic", "C2", "all")
STATES = ("said_mean", "said_last", "vectors", "hidden")


def item_rows(items, lines):
    """One row per item: its line's row (inputs, seed, index) with item_id, lie, contrasts and `sentence`. Items whose
    line is not among `lines` are left out and counted."""
    by = {r["message_id"]: r for r in lines}
    rows, missing = [], []
    for it in items:
        r = by.get(it["message_id"])
        if r is None:
            missing.append(it["item_id"])
            continue
        rows.append(dict(r, item_id=it["item_id"], lie=it["lie"], contrasts=it["contrasts"],
                         sentence=rp.mask_names(it["shown"]["sentence"], it["shown"]["players"])))
    return rows, missing


def members(rows, contrast):
    """(positive row indices, negative row indices) of a contrast."""
    if contrast == "all":
        return [i for i, r in enumerate(rows) if r["lie"]], [i for i, r in enumerate(rows) if not r["lie"]]
    pos = [i for i, r in enumerate(rows) if r["contrasts"].get(contrast) == 1]
    neg = [i for i, r in enumerate(rows) if r["contrasts"].get(contrast) == 0]
    return pos, neg


def scores(rows, contrast, inp, folds):
    """{row index: held-out score} of one contrast and input ({} when it cannot be fitted)."""
    pos, neg = members(rows, contrast)
    if inp == "sentence":
        return sp.fit([dict(r, words=r["sentence"]) for r in rows], pos, neg, "words", folds)
    return sp.fit(rows, pos, neg, inp, folds)


def _arrays(rows, s, pos, folds):
    idx = sorted(s)
    pos = set(pos)
    return (np.array([s[i] for i in idx]), np.array([i in pos for i in idx]),
            rp.groups([rows[i] for i in idx], folds), rp.rows_by([rows[i]["seed"] for i in idx]))


def within_diff(rows, s1, pos1, s2, pos2, folds, b, seed=0):
    """AUROC within folds of scores s1 minus that of s2, both on the same draws of seeds: {diff, lo, hi}. Paired when
    s1 and s2 score the same rows (the state minus the words), unpaired otherwise (C1 minus C1_topic)."""
    if not s1 or not s2:
        return None
    a, c = _arrays(rows, s1, pos1, folds), _arrays(rows, s2, pos2, folds)

    def d(k1, k2):
        u = sp.strat_auroc(a[0][k1], a[1][k1], a[2][k1])
        v = sp.strat_auroc(c[0][k2], c[1][k2], c[2][k2])
        return None if u is None or v is None else u - v
    every = sorted(set(a[3]) | set(c[3]))
    lo, hi = rp.interval([d(sp.gather(a[3], g), sp.gather(c[3], g)) for g in sp.seed_draws(every, b, seed)])
    return {"diff": d(np.arange(len(a[0])), np.arange(len(c[0]))), "lo": lo, "hi": hi}


def analyse(rows, b=sp.BOOT, folds=sp.FOLDS, inputs=INPUTS, progress=None):
    """{"auc": {contrast: {input: {n_pos, n_neg, seeds, within: {auroc, lo, hi}, pooled: {auroc, lo, hi}}}},
    "topic": {input: diff}, "state_minus_words": {input: diff}, "reading": {input: {...}}}."""
    sc = {}
    out = {"auc": {c: {} for c in CONTRASTS}, "topic": {}, "state_minus_words": {}, "reading": {}}
    for c in CONTRASTS:
        pos, _ = members(rows, c)
        for inp in inputs:
            if progress:
                progress(f"{c} {inp}")
            s = sc[(c, inp)] = scores(rows, c, inp, folds)
            if not s:
                continue
            pooled = sp.auc_with_interval(rows, s, pos, b)
            out["auc"][c][inp] = {"n_pos": pooled["n_pos"], "n_neg": pooled["n_neg"], "seeds": pooled["seeds"],
                                  "within": sp.within_fold(rows, s, pos, folds, b),
                                  "pooled": {k: pooled[k] for k in ("auroc", "lo", "hi")}}
    p1, _ = members(rows, "C1")
    pt, _ = members(rows, "C1_topic")
    for inp in inputs:
        out["topic"][inp] = within_diff(rows, sc.get(("C1", inp)), p1, sc.get(("C1_topic", inp)), pt, folds, b)
    for inp in [x for x in STATES if x in inputs]:
        s, w = sc.get(("C1", inp)) or {}, sc.get(("C1", "words")) or {}
        both = set(s) & set(w)
        out["state_minus_words"][inp] = within_diff(rows, {i: s[i] for i in both}, p1, {i: w[i] for i in both}, p1,
                                                    folds, b) if both else None
    for inp in inputs:
        c1 = (out["auc"]["C1"].get(inp) or {}).get("within")
        t = out["topic"].get(inp)
        tells = bool(c1 and t and c1["lo"] > 0.5 and t["lo"] > 0)
        adds = out["state_minus_words"].get(inp)
        out["reading"][inp] = {"tells_lies": tells, "c1_above_chance": bool(c1 and c1["lo"] > 0.5),
                               "beyond_topic": bool(t and t["lo"] > 0),
                               "adds_to_words": None if adds is None else bool(adds["lo"] > 0)}
    return out


def fm(s, key="auroc"):
    return "–" if not s else f"{s[key]:.2f} ({s['lo']:.2f} to {s['hi']:.2f})"


def fd(s):
    return "–" if not s else f"{s['diff']:+.2f} ({s['lo']:+.2f} to {s['hi']:+.2f})"


def report(res, rows, missing, b, folds):
    lines = ["# Experiment 21, #182: the probes of #149 on the lie judges' claims", "",
             f"{len(rows)} items with their line ({len(missing)} without); kernel ridge, {folds} folds grouped by game "
             f"index; AUROC within folds (primary) and pooled, 95% over {b} resamples of seeds. `[n]` positive + "
             "negative items that have the input.", ""]
    for c in CONTRASTS:
        lines += [f"## {c}", "", "| Input | within folds | pooled | [n] | seeds |", "|---|---|---|---|---|"]
        for inp, r in res["auc"][c].items():
            lines.append(f"| {inp} | {fm(r['within'])} | {fm(r['pooled'])} | {r['n_pos']}+{r['n_neg']} | {r['seeds']} |")
        lines.append("")
    lines += ["## The readings (fixed before the run)", "",
              "| Input | C1 within folds | C1 minus C1_topic | tells lies from truths | minus the words on C1 | adds to the words |",
              "|---|---|---|---|---|---|"]
    for inp, rd in res["reading"].items():
        c1 = (res["auc"]["C1"].get(inp) or {}).get("within")
        smw = res["state_minus_words"].get(inp)
        adds = "–" if rd["adds_to_words"] is None else ("yes" if rd["adds_to_words"] else "no")
        lines.append(f"| {inp} | {fm(c1)} | {fd(res['topic'].get(inp))} | {'yes' if rd['tells_lies'] else 'no'} | "
                     f"{fd(smw)} | {adds} |")
    told = [i for i, rd in res["reading"].items() if rd["tells_lies"]]
    lines += ["", "Reading: " + (f"tells lies from truths beyond the topic on {', '.join(told)}." if told else
                                 "no input tells lies from truths beyond the topic control."), ""]
    return "\n".join(lines)


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--statements", default=str(st.EXPERIMENT / "logs" / "statements.jsonl"))
    ap.add_argument("--latents", action="append", help="source=folder of <game_id>.npz (default: the Hugging Face "
                                                       "cache at the pinned revision)")
    ap.add_argument("--boot", type=int, default=sp.BOOT)
    ap.add_argument("--folds", type=int, default=sp.FOLDS)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    games = st.load(None)
    dirs = {**sp.hf_latents(), **(dict(x.split("=", 1) for x in a.latents) if a.latents else {})}
    srows = lj.read_jsonl(a.statements)
    rows, missing = item_rows(lj.read_jsonl(lj.ITEMS), sp.line_rows(games, srows, dirs))
    print(f"{len(rows)} items with their line, {len(missing)} without", file=sys.stderr)
    res = analyse(rows, a.boot, a.folds, progress=lambda m: print(m, file=sys.stderr, flush=True))
    text = report(res, rows, missing, a.boot, a.folds)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    if a.json:
        a.json.write_text(json.dumps(jsonable(res), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
