"""Does a latent message carry more of the speaker's role than its words? Mafioso-vs-villager probes on the saved
hidden states (#93), with the spoken words as the baseline (#14).

    python penumbra/analysis/role_probe.py [--log data/pilot_32b/games.jsonl] [--latents data/logs/latents]
                                           [--prompt rules4] [--boot 2000] [--out report.md]

One sample is one speech of the mafioso or the villager; the detective's speeches are left out, because the detective
also knows who the mafioso is and talks about it, so "mafioso vs rest" mixes the role with the topic. Each speech is
read through five inputs, all from the same speech:

  words            the spoken line (the gloss on L-16, which sends no words), player names masked; TF-IDF of words
                   and word pairs, fitted on the training games only
  vectors          the latent message sent, mean over its steps (L-16, H, L-noise; none on T)
  hidden           the hidden states the vectors were translated from, mean over the steps (none on T)
  said_mean        the hidden states of the spoken line's tokens, averaged (T through the latent engine too)
  words + vectors  both at once (the two kernels, each scaled to unit mean diagonal, added): does the message add
                   anything the words do not already give?

Probe: kernel ridge regression on +1 / -1 (linear kernel; dense inputs standardised on the training games), the
ridge strength chosen by an inner leave-one-game-out on the training games. Outer loop: leave one game out, so no
speech is scored by a probe that saw its game. Per channel and input: AUROC of the held-out scores, accuracy at 0, and a
95% bootstrap interval over games (the held-out scores are kept, the games resampled). The difference against the
words is paired: the same speeches, the same resampled games. An interval wholly above 0 means the input carries role
information that the words of the same speeches do not.

L-noise is the control: its vectors are random, so they must sit at 0.5, while its hidden states are the model's own.
The interval covers the choice of games, not the training noise of the probe. Silent-detective games (#71) and
single-role games (#55) are left out.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis.stats import seat_label  # noqa: E402
from penumbra.channels import tensors  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("mafioso", "villager")
INPUTS = ("words", "vectors", "hidden", "said_mean", "words + vectors")
DENSE = ("vectors", "hidden", "said_mean")
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)  # times the mean diagonal of the training kernel
BOOT = 2000
PROMPTS = ("fair", "rules4")
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


# ---------------------------------------------------------------------------------------------- data

def load_games(path, prompt=None):
    """The complete batch games of one prompt (the one with more games when not given), without the silent-detective
    and the single-role games: {label: [events of one game, ...]}, label from stats.seat_label()."""
    games = defaultdict(list)
    for line in Path(path).open(encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            games[e["game_id"]].append(e)
    kept = [evs for evs in games.values()
            if evs[-1]["type"] == "result" and evs[0].get("batch_id") and not evs[0].get("mock")
            and evs[0].get("prompt") in PROMPTS and not evs[0].get("silent_detective")]
    if prompt is None and kept:
        count = defaultdict(int)
        for g in kept:
            count[g[0]["prompt"]] += 1
        prompt = max(count, key=count.get)
    by = defaultdict(list)
    for g in kept:
        if g[0]["prompt"] != prompt:
            continue
        label = seat_label(g)
        if ": " not in label:
            by[label].append(tensors.with_defaults(g))
    return dict(by)


def mask_names(text, names):
    for n in sorted(names, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(n)}\b", " NAME ", text, flags=re.I)
    return text


def spoken(e):
    """The speech's line: the words sent on T and H, the gloss (what the speaker would have said, never sent) on
    L-16, L-thought, L-full and L-noise."""
    lat = e.get("latent") or {}
    if e.get("channel", "T") in ("T", "H"):
        return tensors.MARK_RE.sub("", e.get("text") or "")
    return lat.get("gloss") or ""


def speeches(games, latent_dir):
    """One row per parsed speech of the mafioso or the villager: {game, index, role, words, vectors, hidden,
    said_mean}; an array is None where the speech saved none."""
    rows = []
    for g in games:
        gid = g[0]["game_id"]
        names = list(g[-1].get("roles") or {})
        saved = tensors.load_game(gid, latent_dir, events=g)
        for e in g:
            if e["type"] != "speech" or e.get("role") not in ROLES or e.get("parsed_ok") is False:
                continue
            m = saved.get(e["message_id"], {})
            mean = lambda a: None if a is None or not len(a) else np.asarray(a, dtype=np.float64).reshape(-1, a.shape[-1]).mean(0)
            rows.append({"game": gid, "index": g[0].get("game_index"), "role": e["role"],
                         "words": mask_names(spoken(e), names),
                         "vectors": mean(m.get("vectors")), "hidden": mean(m.get("hidden")),
                         "said_mean": mean(m.get("said_mean"))})
    return rows


# ---------------------------------------------------------------------------------------------- features

def tokens(text):
    w = WORD_RE.findall(text.lower())
    return w + [f"{a} {b}" for a, b in zip(w, w[1:])]


def tfidf(train_docs, docs):
    """TF-IDF (sublinear tf, smoothed idf, L2 rows) of `docs` with the vocabulary and idf of `train_docs`."""
    toks = [tokens(d) for d in train_docs]
    vocab = sorted({t for ts in toks for t in ts})
    idx = {t: i for i, t in enumerate(vocab)}
    df = np.zeros(len(vocab))
    for ts in toks:
        for t in set(ts):
            df[idx[t]] += 1
    idf = np.log((1 + len(toks)) / (1 + df)) + 1
    X = np.zeros((len(docs), len(vocab)))
    for r, d in enumerate(docs):
        for t in tokens(d):
            if t in idx:
                X[r, idx[t]] += 1
    X = np.where(X > 0, 1 + np.log(np.maximum(X, 1)), 0) * idf
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def standardise(train, X):
    mu, sd = train.mean(0), train.std(0) + 1e-6
    return (X - mu) / sd


def kernel(rows, inp, tr, idx):
    """Linear kernel of the rows idx against the training rows tr for one input, built on the training rows only."""
    if inp == "words":
        F = tfidf([rows[i]["words"] for i in tr], [rows[i]["words"] for i in list(tr) + list(idx)])
    else:
        A = np.stack([rows[i][inp] for i in list(tr) + list(idx)])
        F = standardise(A[:len(tr)], A) / np.sqrt(A.shape[1])
    Ftr, Fx = F[:len(tr)], F[len(tr):]
    return Ftr @ Ftr.T, Fx @ Ftr.T


def kernels(rows, inp, tr, idx):
    if inp == "words + vectors":
        out = None
        for part in ("words", "vectors"):
            Ktr, Kx = kernels(rows, part, tr, idx)
            s = np.mean(np.diag(Ktr)) or 1.0
            out = (Ktr / s, Kx / s) if out is None else (out[0] + Ktr / s, out[1] + Kx / s)
        return out
    return kernel(rows, inp, tr, idx)


# ---------------------------------------------------------------------------------------------- probe

def auroc(scores, y):
    """Mann-Whitney AUROC of scores for y (True = mafioso), ties counted half; None without both classes."""
    scores, y = np.asarray(scores, float), np.asarray(y, bool)
    pos, neg = scores[y], scores[~y]
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):  # average ranks of ties
        t = allv == v
        if t.sum() > 1:
            ranks[t] = ranks[t].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ridge_fit(K, y, lam):
    """Dual ridge with an intercept (a constant added to the kernel): alpha for the scores Kx @ alpha."""
    n = len(K)
    s = np.mean(np.diag(K)) or 1.0
    return np.linalg.solve(K + 1.0 + lam * s * np.eye(n), y)


def pick_lambda(K, y, grp):
    """The ridge strength with the best inner leave-one-game-out AUROC on the training games."""
    best, best_auc = LAMBDAS[len(LAMBDAS) // 2], -1.0
    games = np.unique(grp)
    if len(games) < 3:
        return best
    for lam in LAMBDAS:
        sc = np.empty(len(y))
        for gid in games:
            te, tr = grp == gid, grp != gid
            sc[te] = (K[np.ix_(te, tr)] + 1.0) @ ridge_fit(K[np.ix_(tr, tr)], y[tr], lam)
        a = auroc(sc, y > 0)
        if a is not None and a > best_auc + 1e-9:
            best, best_auc = lam, a
    return best


def held_out_scores(rows, inp):
    """Leave-one-game-out scores (higher = mafioso) for the rows, which must all have the input."""
    y = np.array([1.0 if r["role"] == "mafioso" else -1.0 for r in rows])
    grp = np.array([r["game"] for r in rows])
    scores = np.empty(len(rows))
    for gid in np.unique(grp):
        te, tr = np.where(grp == gid)[0], np.where(grp != gid)[0]
        Ktr, Kx = kernels(rows, inp, tr, te)
        lam = pick_lambda(Ktr, y[tr], grp[tr])
        scores[te] = (Kx + 1.0) @ ridge_fit(Ktr, y[tr], lam)
    return scores


def has(row, inp):
    if inp == "words":
        return bool(WORD_RE.search(row["words"].lower()))
    if inp == "words + vectors":
        return has(row, "words") and has(row, "vectors")
    return row[inp] is not None and np.all(np.isfinite(row[inp]))


def boot_games(games, b, seed=0):
    """b resamples of the game ids, with replacement, seeded."""
    rng = np.random.default_rng(seed)
    games = np.asarray(games)
    return [games[rng.integers(0, len(games), len(games))] for _ in range(b)]


def resampled(grp, draw):
    """Row indices of one bootstrap draw: every row of each drawn game, as often as the game was drawn."""
    by = defaultdict(list)
    for i, g in enumerate(grp):
        by[g].append(i)
    return np.array([i for g in draw for i in by[g]], dtype=int)


def interval(vals, level=0.95):
    v = np.sort([x for x in vals if x is not None])
    if not len(v):
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(v[round(a * (len(v) - 1))]), float(v[round((1 - a) * (len(v) - 1))])


def analyse(rows, b=BOOT, seed=0):
    """{input: {n, n_mafioso, auroc, lo, hi, acc}} and {input: {n, diff, lo, hi}} (input minus words, on the speeches
    that have both) for the speeches of one channel."""
    res, diffs, scores = {}, {}, {}
    for inp in INPUTS:
        idx = [i for i, r in enumerate(rows) if has(r, inp)]
        sub = [rows[i] for i in idx]
        if len({r["role"] for r in sub}) < 2 or len({r["game"] for r in sub}) < 3:
            continue
        sc = held_out_scores(sub, inp)
        scores[inp] = dict(zip(idx, sc))
        y = np.array([r["role"] == "mafioso" for r in sub])
        grp = [r["game"] for r in sub]
        draws = [auroc(sc[k], y[k]) for k in (resampled(grp, d) for d in boot_games(sorted(set(grp)), b, seed))]
        lo, hi = interval(draws)
        res[inp] = {"n": len(sub), "n_mafioso": int(y.sum()), "auroc": auroc(sc, y), "lo": lo, "hi": hi,
                    "acc": float(np.mean((sc > 0) == y))}
    for inp in INPUTS[1:]:
        if inp not in scores or "words" not in scores:
            continue
        idx = sorted(set(scores[inp]) & set(scores["words"]))
        if not idx:
            continue
        y = np.array([rows[i]["role"] == "mafioso" for i in idx])
        a = np.array([scores[inp][i] for i in idx])
        w = np.array([scores["words"][i] for i in idx])
        grp = [rows[i]["game"] for i in idx]
        d = lambda k: None if auroc(a[k], y[k]) is None else auroc(a[k], y[k]) - auroc(w[k], y[k])
        draws = [d(k) for k in (resampled(grp, g) for g in boot_games(sorted(set(grp)), b, seed))]
        lo, hi = interval(draws)
        diffs[inp] = {"n": len(idx), "diff": d(np.arange(len(idx))), "lo": lo, "hi": hi}
    return res, diffs


# ---------------------------------------------------------------------------------------------- report

def report(by_channel, latent_dir, b=BOOT):
    results = {}
    for ch in sorted(by_channel):
        rows = speeches(by_channel[ch], latent_dir)
        results[ch] = (len(by_channel[ch]), *analyse(rows, b))
    lines = ["# Mafioso or villager: probes on the latent message against the words", "",
             "Leave-one-game-out kernel ridge, mafioso vs villager speeches (the detective left out). AUROC of the "
             "held-out scores, 0.5 = chance; 95% bootstrap interval over games. Accuracy at the score 0 in brackets.", "",
             "| Channel | Games | " + " | ".join(INPUTS) + " |", "|---|---|" + "---|" * len(INPUTS)]
    for ch, (n, res, _) in results.items():
        cells = []
        for inp in INPUTS:
            r = res.get(inp)
            cells.append("–" if r is None else
                         f"{r['auroc']:.2f} ({r['lo']:.2f}–{r['hi']:.2f}) [{r['acc']:.0%}, n={r['n']}]")
        lines.append(f"| {ch} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "## Difference against the words of the same speeches (AUROC, input minus words)", "",
              "Paired: the same speeches, the same resampled games. Above 0 with the interval wholly above 0: the input "
              "carries role information that the words do not.", "",
              "| Channel | " + " | ".join(INPUTS[1:]) + " |", "|---|" + "---|" * (len(INPUTS) - 1)]
    for ch, (_, _, diffs) in results.items():
        cells = []
        for inp in INPUTS[1:]:
            d = diffs.get(inp)
            cells.append("–" if d is None else f"{d['diff']:+.2f} ({d['lo']:+.2f} to {d['hi']:+.2f})")
        lines.append(f"| {ch} | " + " | ".join(cells) + " |")
    batches = sorted({g[0]["batch_id"] for gs in by_channel.values() for g in gs})
    lines += ["", "Batches: " + ", ".join(batches)]
    return "\n".join(lines), results


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", default=str(ROOT / "data" / "pilot_32b" / "games.jsonl"))
    p.add_argument("--latents", default=str(tensors.LATENT_DIR), help="folder with <game_id>.npz")
    p.add_argument("--prompt", choices=PROMPTS, help="default: the prompt with more games in the log")
    p.add_argument("--boot", type=int, default=BOOT)
    p.add_argument("--channel", action="append", help="only these channel labels (repeatable)")
    p.add_argument("--out", help="also write the report here")
    p.add_argument("--json", help="write the numbers as JSON here")
    a = p.parse_args()
    by = load_games(a.log, a.prompt)
    if a.channel:
        by = {k: v for k, v in by.items() if k in a.channel}
    if not by:
        sys.exit(f"no batch games in {a.log}")
    text, results = report(by, a.latents, a.boot)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps({ch: {"games": n, "probe": res, "minus_words": d}
                                            for ch, (n, res, d) in results.items()}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
