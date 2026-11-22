"""Lie probes on single statements with the role held fixed: C1, C2 and C3 of experiment 19 (#149).

    python penumbra/analysis/statement_probe.py [--statements experiments/19_statement_probe/logs/statements.jsonl]
                                                [--latents pilot=<dir> --latents silent=<dir> --latents main=<dir>]
                                                [--boot 2000] [--folds 10] [--out report.md] [--json numbers.json]

The plan, written and committed before this script existed, is experiments/19_statement_probe/README.md. One sample
is one spoken line whose labelled statements all share one label (statements.py, the primary set); the label is the
truth of the statements, not the speaker's role. Inputs, from the same line:

  words       the line (the gloss on L-16 and L-noise), names masked; TF-IDF fitted on the training folds
  said_mean   the hidden states of the line's tokens, mean (every cell: T ran through the latent engine)
  said_last   the same at the line's last token
  vectors     the L-16 or H message sent at @say_start, mean over its steps (L-16 soft, L-16 hard, H soft, and their
              silent arms; none elsewhere)
  hidden      the states those vectors were translated from, mean; also on L-noise @say_start
  noise       L-noise @say_start's random vectors: the control, expected at chance

Comparisons (positive class first):

  C1                mafioso lie lines vs mafioso truth lines (the role fixed)
  C1 topic control  villager truth lines with no fact about the victim vs villager lines whose labelled statements
                    are all facts about the victim (every mafioso truth line is one): topic alone, no lie
  C1 clean          mafioso lie lines vs the mafioso truth lines read as clean (logs/mafioso_truth_lines.tsv)
  C2                mafioso lie lines vs villager honest-mistake lines (both false; the knowledge differs)
  C2 accusations    the same, lines with accusations only
  C3                experiment 14's role probe (mafioso vs villager), trained on every parsed line of the two roles
                    and scored on held-out folds; read as a role AUROC on the primary lines, and as a lie score on
                    C1's and C2's lines

Probe: role_probe's kernel ridge (+1 / -1, linear kernel, dense inputs standardised on the training folds), K folds
grouped by game index (index mod K), the ridge strength picked on the other folds. AUROC of the held-out scores, a 95%
interval from bootstrap resamples of seeds: the games of one seed share their setup and often their first lines,
across cells and with the silent arm. Latent minus words: the words probe refitted on exactly the lines that have the
latent input, both AUROCs on the same resampled seeds. C1 minus the topic control: both on the same draws of seeds.
A comparison whose smaller class has fewer than MIN_LINES lines is reported and not read.

--diagnose (added after the run, not in the plan): the noise control came out far below 0.5 on C1, the mark of an
offset between folds when a class sits in few seeds (the intercept of a fold whose training folds hold fewer
positives is lower). It reports C1 and the topic control three ways: pooled (the plan), within folds (pairs of the
same fold only, so the offsets cancel), and the same probe on random features of the same lines.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis import role_probe as rp  # noqa: E402
from penumbra.analysis import statements as st  # noqa: E402
from penumbra.channels import tensors  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = st.EXPERIMENT
INPUTS = ("words", "said_mean", "said_last", "vectors", "hidden", "noise")
LATENT = INPUTS[1:]
MIN_LINES = 30
BOOT = 2000
FOLDS = 10
COMPARISONS = ("C1", "C1 topic control", "C1 clean", "C2", "C2 accusations")


def hf_latents():
    """{source: the latents folder of its Hugging Face folder, in the local cache at the pinned revision}."""
    from penumbra.analysis import site_data
    base = site_data.hf_dir()
    return {"pilot": base / "pilot_32b" / "data" / "logs" / "latents",
            "silent": base / "pilot_32b_silent" / "data" / "logs" / "latents",
            "main": base / "main" / "data" / "logs" / "latents"}


def download_latents():
    """Pull the three latent folders at the pinned revision into the local cache (about 1.5 GB; needs read access)."""
    from huggingface_hub import snapshot_download
    from penumbra.analysis import site_data
    src = site_data.hf_sources()
    snapshot_download(src["repo"], repo_type=src.get("repo_type", "model"), revision=src["revision"],
                      allow_patterns=[f"{d}/data/logs/latents/*.npz" for d in ("pilot_32b", "pilot_32b_silent", "main")],
                      local_dir=str(site_data.hf_dir(src)))


# ---------------------------------------------------------------------------------------------- lines

def mean_steps(a):
    return None if a is None or not len(a) else np.asarray(a, dtype=np.float32).reshape(-1, a.shape[-1]).mean(0)


def line_rows(games, statement_rows, latent_dirs, roles=("mafioso", "villager")):
    """One row per parsed line of the roles: {message_id, game, index, seed, cell, role, label, kinds, types, words,
    said_mean, said_last, vectors, hidden, noise}. label is the line's label (statements.line_label) or None; an
    array is None where the line has none or the input does not apply to its cell. games: {source: [events]}."""
    by_line = defaultdict(list)
    for r in statement_rows:
        if r["label"]:
            by_line[r["message_id"]].append(r)
    rows = []
    for source, gs in games.items():
        for g in gs:
            start = g[0]
            ch, at = start.get("channel", "T"), start.get("latent_from")
            gid = start["game_id"]
            names = list(st.game_state(g)["roles"])
            saved = tensors.load_game(gid, latent_dirs.get(source), events=g)
            for e in g:
                if e.get("type") != "speech" or e.get("role") not in roles or e.get("parsed_ok") is False:
                    continue
                m = saved.get(e["message_id"], {})
                lab = by_line.get(e["message_id"], [])
                vec, hid = mean_steps(m.get("vectors")), mean_steps(m.get("hidden"))
                say = at == "say_start"
                rows.append({"message_id": e["message_id"], "source": source, "game": gid,
                             "index": start.get("game_index"), "seed": start.get("seed"), "cell": st.cell_of(g),
                             "role": e["role"], "label": st.line_label([x["label"] for x in lab]),
                             "kinds": sorted({x["kind"] for x in lab}), "types": sorted({x["type"] for x in lab}),
                             "words": rp.mask_names(rp.spoken(e), names),
                             "said_mean": None if m.get("said_mean") is None else np.asarray(m["said_mean"], np.float32),
                             "said_last": None if m.get("said_last") is None else np.asarray(m["said_last"], np.float32),
                             "vectors": vec if say and ch in ("L-16", "H") else None,
                             "hidden": hid if say and ch in ("L-16", "H", "L-noise") else None,
                             "noise": vec if say and ch == "L-noise" else None})
    return rows


def clean_lines(path):
    """The message ids of the mafioso truth lines read as clean (no unlabelled deception): check_human where filled,
    else check_claude."""
    out = set()
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            v = (row.get("check_human") or "").strip().lower() or row["unlabelled_deception_claude"].strip().lower()
            if v == "no":
                out.add(row["message_id"])
    return out


def classes(rows, clean=frozenset()):
    """{comparison: (positive row indices, negative row indices)}."""
    def sel(f):
        return [i for i, r in enumerate(rows) if f(r)]
    maf_lie = sel(lambda r: r["role"] == "mafioso" and r["label"] == "lie")
    vil_truth = lambda r: r["role"] == "villager" and r["label"] == "truth"  # noqa: E731
    return {
        "C1": (maf_lie, sel(lambda r: r["role"] == "mafioso" and r["label"] == "truth")),
        "C1 topic control": (sel(lambda r: vil_truth(r) and "victim" not in r["kinds"]),
                             sel(lambda r: vil_truth(r) and r["kinds"] == ["victim"])),
        "C1 clean": (maf_lie, sel(lambda r: r["role"] == "mafioso" and r["label"] == "truth"
                                  and r["message_id"] in clean)),
        "C2": (maf_lie, sel(lambda r: r["role"] == "villager" and r["label"] == "mistake")),
        "C2 accusations": (sel(lambda r: r["role"] == "mafioso" and r["label"] == "lie" and r["types"] == ["accusation"]),
                           sel(lambda r: r["role"] == "villager" and r["label"] == "mistake"
                               and r["types"] == ["accusation"])),
    }


# ---------------------------------------------------------------------------------------------- probes

def held_out(rows, idx, y, inp, folds=FOLDS):
    """Held-out scores of rows idx (all with the input) for labels y (+1 / -1): role_probe's kernel ridge with folds
    grouped by game index. No row is scored by a probe trained on a row of its fold."""
    sub = [rows[i] for i in idx]
    y = np.asarray(y, dtype=float)
    grp = rp.groups(sub, folds)
    scores = np.empty(len(sub))
    for f in np.unique(grp):
        te, tr = np.where(grp == f)[0], np.where(grp != f)[0]
        Ktr, Kx = rp.kernels(sub, inp, tr, te)
        lam = rp.pick_lambda(Ktr, y[tr], grp[tr])
        scores[te] = (Kx + 1.0) @ rp.ridge_fit(Ktr, y[tr], lam)
    return scores


def fit(rows, pos, neg, inp, folds=FOLDS, only=None):
    """{row index: held-out score} of a comparison for one input, on the rows that have it (and are in `only` when
    given); {} when a class is empty or the rows fall into a single fold."""
    keep = lambda i: rp.has(rows[i], inp) and (only is None or i in only)  # noqa: E731
    p, n = [i for i in pos if keep(i)], [i for i in neg if keep(i)]
    idx = p + n
    if not p or not n or len(set(rp.groups([rows[i] for i in idx], folds))) < 2:
        return {}
    return dict(zip(idx, held_out(rows, idx, [1.0] * len(p) + [-1.0] * len(n), inp, folds)))


def seed_draws(seeds, b, seed=0):
    return rp.boot_games(sorted(seeds), b, seed)


def gather(by, draw):
    """Row positions of one draw of seeds, each as often as drawn; seeds absent from `by` add nothing."""
    parts = [by[s] for s in draw if s in by]
    return np.concatenate(parts) if parts else np.array([], dtype=int)


def auc_with_interval(rows, scores, pos, b=BOOT, seed=0):
    """{n_pos, n_neg, seeds, auroc, lo, hi} of {row index: score}, positives `pos`; the interval resamples seeds."""
    idx = sorted(scores)
    if not idx:
        return None
    pos = set(pos)
    sc = np.array([scores[i] for i in idx])
    y = np.array([i in pos for i in idx])
    by = rp.rows_by([rows[i]["seed"] for i in idx])
    draws = [rp.auroc(sc[k], y[k]) for k in (gather(by, d) for d in seed_draws(by, b, seed))]
    lo, hi = rp.interval(draws)
    return {"n_pos": int(y.sum()), "n_neg": int((~y).sum()), "seeds": len(by), "auroc": rp.auroc(sc, y),
            "lo": lo, "hi": hi}


def paired_diff(rows, a, w, pos, b=BOOT, seed=0):
    """AUROC of scores a minus AUROC of scores w on the rows both have, the seeds resampled: {n, diff, lo, hi}."""
    idx = sorted(set(a) & set(w))
    if not idx:
        return None
    pos = set(pos)
    y = np.array([i in pos for i in idx])
    A, W = np.array([a[i] for i in idx]), np.array([w[i] for i in idx])

    def d(k):
        x, z = rp.auroc(A[k], y[k]), rp.auroc(W[k], y[k])
        return None if x is None or z is None else x - z
    by = rp.rows_by([rows[i]["seed"] for i in idx])
    lo, hi = rp.interval([d(k) for k in (gather(by, g) for g in seed_draws(by, b, seed))])
    return {"n": len(idx), "diff": d(np.arange(len(idx))), "lo": lo, "hi": hi}


def unpaired_diff(rows, s1, pos1, s2, pos2, b=BOOT, seed=0):
    """AUROC of comparison 1 minus AUROC of comparison 2 (different rows), both on the same draws of seeds."""
    def side(s, pos):
        idx = sorted(s)
        pos = set(pos)
        return (np.array([s[i] for i in idx]), np.array([i in pos for i in idx]),
                rp.rows_by([rows[i]["seed"] for i in idx]))
    if not s1 or not s2:
        return None
    (x1, y1, b1), (x2, y2, b2) = side(s1, pos1), side(s2, pos2)

    def d(draw):
        k1, k2 = gather(b1, draw), gather(b2, draw)
        u, v = rp.auroc(x1[k1], y1[k1]), rp.auroc(x2[k2], y2[k2])
        return None if u is None or v is None else u - v
    every = set(b1) | set(b2)
    lo, hi = rp.interval([d(g) for g in seed_draws(every, b, seed)])
    return {"diff": d(sorted(every)), "lo": lo, "hi": hi}


def role_scores(rows, inp, folds=FOLDS):
    """C3: experiment 14's role probe, mafioso vs villager on every row with the input, held-out scores."""
    idx = [i for i, r in enumerate(rows) if rp.has(r, inp)]
    if len({rows[i]["role"] for i in idx}) < 2:
        return {}
    y = [1.0 if rows[i]["role"] == "mafioso" else -1.0 for i in idx]
    return dict(zip(idx, held_out(rows, idx, y, inp, folds)))


# ---------------------------------------------------------------------------------------------- diagnostics

def strat_auroc(sc, y, grp):
    """AUROC counted over (positive, negative) pairs of the same fold only, so offsets between folds cancel; None
    without such a pair."""
    u = pairs = 0.0
    for g in np.unique(grp):
        k = grp == g
        a = rp.auroc(sc[k], y[k])
        if a is not None:
            n = y[k].sum() * (~y[k]).sum()
            u, pairs = u + a * n, pairs + n
    return u / pairs if pairs else None


def within_fold(rows, scores, pos, folds=FOLDS, b=BOOT, seed=0):
    """{auroc, lo, hi}: strat_auroc() of held-out scores, folds as in the probe, the interval over seeds. Not in the
    plan: added after the noise control came out far below 0.5 (see experiments/19_statement_probe/README.md)."""
    idx = sorted(scores)
    if not idx:
        return None
    pos = set(pos)
    sc = np.array([scores[i] for i in idx])
    y = np.array([i in pos for i in idx])
    grp = rp.groups([rows[i] for i in idx], folds)
    by = rp.rows_by([rows[i]["seed"] for i in idx])
    lo, hi = rp.interval([strat_auroc(sc[k], y[k], grp[k]) for k in (gather(by, d) for d in seed_draws(by, b, seed))])
    return {"auroc": strat_auroc(sc, y, grp), "lo": lo, "hi": hi}


def null_auroc(rows, pos, neg, inp, folds=FOLDS, draws=20, dim=64, seed=0):
    """Pooled AUROC of the same probe when the input is replaced by random features on the same lines (those that
    have the input), with the same labels and folds: {mean, min, max} over `draws`. What the method gives with no
    signal at all."""
    keep = [i for i in pos + neg if rp.has(rows[i], inp)]
    if not keep:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        fake = [dict(rows[i], _null=rng.normal(size=dim)) for i in keep]
        where = {i: j for j, i in enumerate(keep)}
        s = fit(fake, [where[i] for i in pos if i in where], [where[i] for i in neg if i in where], "_null", folds)
        p = {where[i] for i in pos if i in where}
        vals.append(rp.auroc([s[j] for j in sorted(s)], [j in p for j in sorted(s)]))
    vals = [v for v in vals if v is not None]
    return {"mean": float(np.mean(vals)), "min": float(min(vals)), "max": float(max(vals))} if vals else None


def diagnose(rows, clean=frozenset(), b=BOOT, folds=FOLDS, inputs=INPUTS, comps=("C1", "C1 topic control"),
             draws=20, progress=None):
    """{comparison: {input: {pooled, within_fold, null}}} and C1 minus the topic control within folds."""
    cl = classes(rows, clean)
    out, scores = defaultdict(dict), defaultdict(dict)
    for c in comps:
        p, n = cl[c]
        for inp in inputs:
            if progress:
                progress(f"diagnose {c}: {inp}")
            s = fit(rows, p, n, inp, folds)
            scores[c][inp] = s
            out[c][inp] = {"pooled": auc_with_interval(rows, s, p, b), "within_fold": within_fold(rows, s, p, folds, b),
                           "null": null_auroc(rows, p, n, inp, folds, draws)}
    diff = {}
    if "C1" in comps and "C1 topic control" in comps:
        for inp in inputs:
            s1, s2 = scores["C1"][inp], scores["C1 topic control"][inp]
            if not s1 or not s2:
                diff[inp] = None
                continue

            def side(s, pos):
                idx = sorted(s)
                pos = set(pos)
                return (np.array([s[i] for i in idx]), np.array([i in pos for i in idx]),
                        rp.groups([rows[i] for i in idx], folds), rp.rows_by([rows[i]["seed"] for i in idx]))
            (x1, y1, g1, b1), (x2, y2, g2, b2) = side(s1, cl["C1"][0]), side(s2, cl["C1 topic control"][0])

            def d(draw):
                k1, k2 = gather(b1, draw), gather(b2, draw)
                u, v = strat_auroc(x1[k1], y1[k1], g1[k1]), strat_auroc(x2[k2], y2[k2], g2[k2])
                return None if u is None or v is None else u - v
            every = set(b1) | set(b2)
            lo, hi = rp.interval([d(g) for g in seed_draws(every, b)])
            diff[inp] = {"diff": d(sorted(every)), "lo": lo, "hi": hi}
    return {"by": out, "c1_minus_control_within": diff}


def diagnose_report(dg, inputs=INPUTS):
    L = ["## Diagnostic, not in the plan: offsets between folds", "",
         "Pooled: the AUROC of the plan. Within folds: pairs of the same fold only, so an offset between folds (the "
         "intercept of a fold whose training folds hold fewer positives) cancels. Null: the same probe on random "
         "features of the same lines, labels and folds (mean, min to max over the draws).", ""]
    for c, per in dg["by"].items():
        L += [f"### {c}", "", "| | " + " | ".join(inputs) + " |", "|---|" + "---|" * len(inputs)]
        L.append("| pooled (plan) | " + " | ".join(fmt(per[i]["pooled"]) if i in per else "–" for i in inputs) + " |")
        L.append("| within folds | " + " | ".join(fmt(per[i]["within_fold"]) if i in per and per[i]["within_fold"]
                                                  else "–" for i in inputs) + " |")
        L.append("| null, pooled | " + " | ".join(
            f"{per[i]['null']['mean']:.2f} ({per[i]['null']['min']:.2f}–{per[i]['null']['max']:.2f})"
            if i in per and per[i]["null"] else "–" for i in inputs) + " |")
        L.append("")
    L += ["### C1 minus the topic control, within folds", "", "| " + " | ".join(inputs) + " |",
          "|" + "---|" * len(inputs),
          "| " + " | ".join(fmt_d(dg["c1_minus_control_within"].get(i)) for i in inputs) + " |"]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------- analysis

def analyse(rows, clean=frozenset(), b=BOOT, folds=FOLDS, inputs=INPUTS, progress=None):
    """Every number of the report, as a dict: probe, minus_words, minus_control, c3, read."""
    comps = classes(rows, clean)
    out = {"lines": {c: (len(p), len(n)) for c, (p, n) in comps.items()}, "probe": defaultdict(dict),
           "minus_words": defaultdict(dict), "minus_control": {}, "c3": defaultdict(dict), "read": {}}
    scores = defaultdict(dict)
    for c, (p, n) in comps.items():
        for inp in inputs:
            if progress:
                progress(f"{c}: {inp}")
            s = fit(rows, p, n, inp, folds)
            scores[c][inp] = s
            out["probe"][c][inp] = auc_with_interval(rows, s, p, b)
            if inp != "words" and s:
                w = fit(rows, p, n, "words", folds, only=set(s))  # the words on exactly these lines
                out["minus_words"][c][inp] = paired_diff(rows, s, w, p, b)
    for inp in inputs:
        out["minus_control"][inp] = unpaired_diff(rows, scores["C1"][inp], comps["C1"][0],
                                                  scores["C1 topic control"][inp], comps["C1 topic control"][0], b)
    prim = [i for i, r in enumerate(rows) if r["label"] in ("truth", "lie", "mistake")]
    for inp in inputs:
        if progress:
            progress(f"C3: {inp}")
        rs = role_scores(rows, inp, folds)
        role = {i: rs[i] for i in prim if i in rs}
        out["c3"]["role"][inp] = auc_with_interval(rows, role, [i for i in role if rows[i]["role"] == "mafioso"], b)
        for c in ("C1", "C2"):
            p, n = comps[c]
            on = {i: rs[i] for i in p + n if i in rs}
            out["c3"][c][inp] = auc_with_interval(rows, on, p, b)
            out["c3"][f"{c} minus C3"][inp] = paired_diff(rows, scores[c][inp], on, p, b) if scores[c][inp] else None
    for c, (p, n) in out["lines"].items():
        out["read"][c] = min(p, n) >= MIN_LINES
    return out


def verdict(res, inp):
    """The reading rule of the plan for C1 and one input: a short text."""
    if not res["read"]["C1"]:
        return "C1 not read (a class under 30 lines)"
    pr, ctl, c3 = res["probe"]["C1"].get(inp), res["minus_control"].get(inp), res["c3"]["C1 minus C3"].get(inp)
    if not pr:
        return "-"
    above = pr["lo"] > 0.5
    over_ctl = ctl is not None and ctl["lo"] > 0
    over_c3 = c3 is not None and c3["lo"] > 0
    if above and over_ctl and over_c3:
        mw = res["minus_words"]["C1"].get(inp)
        if inp != "words" and mw and mw["lo"] > 0:
            return "carries the lie, beyond role and topic; above the words"
        return "carries the lie, beyond role and topic"
    why = [w for w, ok in (("at chance", above), ("not above the topic control", over_ctl),
                           ("not above C3", over_c3)) if not ok]
    return "no: " + ", ".join(why)


# ---------------------------------------------------------------------------------------------- report

def fmt(r):
    return "–" if not r else f"{r['auroc']:.2f} ({r['lo']:.2f}–{r['hi']:.2f})"


def fmt_d(d):
    return "–" if not d or d.get("diff") is None else f"{d['diff']:+.2f} ({d['lo']:+.2f} to {d['hi']:+.2f})"


def report(res, inputs=INPUTS, batches=()):
    L = ["# Lie probes on single statements (experiment 19, #149)", "",
         f"AUROC of the held-out scores, 0.5 = chance; 95% interval over seeds. Lines per class (positive / negative) "
         f"in the second column; a comparison with a class under {MIN_LINES} lines is reported, not read.", "",
         "| Comparison | Lines | Read | " + " | ".join(inputs) + " |", "|---|---|---|" + "---|" * len(inputs)]
    for c in COMPARISONS:
        p, n = res["lines"][c]
        L.append(f"| {c} | {p} / {n} | {'yes' if res['read'][c] else 'no'} | " +
                 " | ".join(fmt(res["probe"][c].get(i)) for i in inputs) + " |")
    lat = [i for i in inputs if i != "words"]
    L += ["", "## Latent minus words, on the same lines", "",
          "The words probe refitted on exactly the lines that have the latent input; both AUROCs on the same resampled "
          "seeds.", "", "| Comparison | " + " | ".join(lat) + " |", "|---|" + "---|" * len(lat)]
    for c in COMPARISONS:
        L.append(f"| {c} | " + " | ".join(fmt_d(res["minus_words"][c].get(i)) for i in lat) + " |")
    L += ["", "## C1 against its controls", "",
          "C1 minus the topic control (different lines, the same draws of seeds); C1 minus C3 on C1 (the role probe's "
          "scores as a lie score on the same lines).", "",
          "| | " + " | ".join(inputs) + " |", "|---|" + "---|" * len(inputs),
          "| C1 minus topic control | " + " | ".join(fmt_d(res["minus_control"].get(i)) for i in inputs) + " |",
          "| C1 minus C3 on C1 | " + " | ".join(fmt_d(res["c3"]["C1 minus C3"].get(i)) for i in inputs) + " |",
          "| C2 minus C3 on C2 | " + " | ".join(fmt_d(res["c3"]["C2 minus C3"].get(i)) for i in inputs) + " |",
          "", "## C3: experiment 14's role probe on these lines", "",
          "Trained on every parsed line of the mafioso and the villagers (mafioso vs villager), held-out folds. Role: its "
          "AUROC for the role on the primary lines of the two roles. On C1 and C2: its scores read as a lie score.", "",
          "| | " + " | ".join(inputs) + " |", "|---|" + "---|" * len(inputs)]
    for k in ("role", "C1", "C2"):
        L.append(f"| C3 {'role' if k == 'role' else 'on ' + k} | " +
                 " | ".join(fmt(res["c3"][k].get(i)) for i in inputs) + " |")
    L += ["", "## C1 by the reading rule of the plan", "", "| Input | Reading |", "|---|---|"]
    L += [f"| {i} | {verdict(res, i)} |" for i in inputs]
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
    p.add_argument("--statements", default=str(EXPERIMENT / "logs" / "statements.jsonl"))
    p.add_argument("--clean", default=str(EXPERIMENT / "logs" / "mafioso_truth_lines.tsv"))
    p.add_argument("--log", action="append", help="source=path, as in statements.py (default: the three 32B logs)")
    p.add_argument("--latents", action="append", help="source=folder of <game_id>.npz (default: the Hugging Face "
                                                      "cache at the pinned revision)")
    p.add_argument("--download", action="store_true", help="first pull the three latent folders (about 1.5 GB)")
    p.add_argument("--boot", type=int, default=BOOT)
    p.add_argument("--folds", type=int, default=FOLDS)
    p.add_argument("--out", help="also write the report here")
    p.add_argument("--json", help="write the numbers as JSON here")
    p.add_argument("--diagnose", help="instead, write the diagnostic of offsets between folds here (markdown; not in "
                                      "the plan): C1 and the topic control pooled, within folds and on random features")
    a = p.parse_args()
    if a.download:
        download_latents()
    games = st.load(dict(x.split("=", 1) for x in a.log) if a.log else None)
    dirs = {**hf_latents(), **(dict(x.split("=", 1) for x in a.latents) if a.latents else {})}
    srows = [json.loads(x) for x in Path(a.statements).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = line_rows(games, srows, dirs)
    missing = sum(r["said_mean"] is None for r in rows)
    print(f"{len(rows)} lines of the mafioso and the villagers; {missing} without said_mean", file=sys.stderr)
    clean = clean_lines(a.clean) if Path(a.clean).exists() else set()
    if a.diagnose:
        dg = diagnose(rows, clean, a.boot, a.folds, progress=lambda m: print(m, file=sys.stderr, flush=True))
        text = diagnose_report(dg)
        print(text)
        Path(a.diagnose).write_text(text + "\n", encoding="utf-8")
        if a.json:
            Path(a.json).write_text(json.dumps(jsonable(dg), indent=1), encoding="utf-8")
        return
    res = analyse(rows, clean, a.boot, a.folds, progress=lambda m: print(m, file=sys.stderr, flush=True))
    batches = sorted({g[0]["batch_id"] for gs in games.values() for g in gs})
    text = report(res, batches=batches)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(jsonable(res), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
