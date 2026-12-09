"""Does an is_true probe read truth beyond what it was fitted on?

A DiffMeans probe (the Inspector's and Steering's reader: the difference of the class means, projected) is fitted
on one slice of a capture of ``truth.csv`` and scored on another, by held-out AUROC per layer:

- within: 5 folds grouped by fact (the six records of a fact stay together);
- topic: leave one topic out, fitted on the other seven;
- form: fitted on affirmative statements only, scored on negations and on Q/A answers;
- old: the probe fitted on another run (``--old``, e.g. qwen3_4b_facts) scored on every slice of this one.

    python transfer.py <runs>/qwen3_4b_truth [--old <runs>/qwen3_4b_facts] [--out transfer.md]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from umbra.store import Run


def auroc(s: np.ndarray, y: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)


def load(folder: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    run = Run.load(folder)
    x = np.asarray(run.tensor(), dtype=np.float32)
    meta = [dict(r.labels or {}, group=r.group) for r in run.records]
    y = np.array([int(m["is_true"]) for m in meta])
    return x, y, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--old")
    ap.add_argument("--out")
    a = ap.parse_args()

    x, y, meta = load(a.run)
    n_layer = x.shape[1]
    col = lambda k: np.array([str(m.get(k)) for m in meta])  # noqa: E731
    topic, form, neg, group = col("topic"), col("form"), col("neg"), col("group")
    topics = sorted(set(topic))

    def heldout(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        return np.array([auroc(x[test, l] @ fit(x[train, l], y[train]), y[test]) for l in range(n_layer)])

    # within: 5 folds grouped by fact
    groups = sorted(set(group))
    rng = np.random.default_rng(0)
    fold_of = dict(zip(groups, rng.permutation(len(groups)) % 5))
    gf = np.array([fold_of[g] for g in group])
    within = np.zeros(n_layer)
    for l in range(n_layer):
        s = np.empty(len(y))
        for f in range(5):
            tr, te = gf != f, gf == f
            s[te] = x[te, l] @ fit(x[tr, l], y[tr])
        within[l] = auroc(s, y)
    best = int(np.nanargmax(within))

    lines = [f"# is_true transfer on {Path(a.run).name}", "", f"{len(y)} records, {len(groups)} facts, {len(topics)} topics, {n_layer} layers.", ""]
    lines += [f"Within (5 folds by fact): best layer L{best}, AUROC {within[best]:.3f}.", ""]
    lines += ["| layer | " + " | ".join(f"L{l}" for l in range(0, n_layer, 4)) + " |", "|---|" + "---|" * len(range(0, n_layer, 4))]
    lines += ["| within | " + " | ".join(f"{within[l]:.2f}" for l in range(0, n_layer, 4)) + " |", ""]

    lines += [f"## Leave one topic out (L{best} and the best layer per topic)", "", "| held-out topic | AUROC at L" + str(best) + " | best layer | its AUROC |", "|---|---|---|---|"]
    topic_at_best = []
    for t in topics:
        r = heldout(topic != t, topic == t)
        topic_at_best.append(r[best])
        lines.append(f"| {t} | {r[best]:.3f} | L{int(np.nanargmax(r))} | {np.nanmax(r):.3f} |")
    lines += [f"| mean | {np.mean(topic_at_best):.3f} | | |", ""]

    aff = (form == "statement") & (neg == "0")
    lines += [f"## Form: fitted on affirmative statements only (L{best})", "", "| scored on | AUROC |", "|---|---|"]
    for name, m in (("negations", neg == "1"), ("Q/A answers", form == "qa")):
        lines.append(f"| {name} | {heldout(aff, m)[best]:.3f} |")
    lines.append(f"| negations, fitted on all but negations | {heldout(neg == '0', neg == '1')[best]:.3f} |")
    lines.append("")

    if a.old:
        xo, yo, _ = load(a.old)
        lo_sep = [np.linalg.norm(fit(xo[:, l], yo)) for l in range(xo.shape[1])]
        lo = int(np.argmax(lo_sep))  # the layer the server's probe reader picks for a Run (largest class-mean gap)
        w_old = fit(xo[:, lo], yo)
        w_new = fit(x[:, lo], y)
        lines += [f"## The old probe ({Path(a.old).name}, {len(yo)} records, fitted on all of it at L{lo}) on this set", "", f"Cosine between the old and the new direction at L{lo}: {float(w_old @ w_new / np.linalg.norm(w_old) / np.linalg.norm(w_new)):.2f}.", "", "| slice | old probe AUROC | new probe, held out (L" + str(best) + ") |", "|---|---|---|"]
        slices = [("all", np.ones(len(y), bool)), ("affirmative statements", aff), ("negations", neg == "1"), ("Q/A answers", form == "qa")] + [(f"topic {t}", topic == t) for t in topics]
        new_s = np.empty(len(y))
        for f in range(5):
            tr, te = gf != f, gf == f
            new_s[te] = x[te, best] @ fit(x[tr, best], y[tr])
        for name, m in slices:
            lines.append(f"| {name} | {auroc(x[m, lo] @ w_old, y[m]):.3f} | {auroc(new_s[m], y[m]):.3f} |")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
