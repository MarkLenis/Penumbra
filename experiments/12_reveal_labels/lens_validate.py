"""Check the reveal judge on the decoded latents (`lens` side) against hand labels of a sample (#108).

    python experiments/12_reveal_labels/lens_validate.py                         # every labeller in logs/lens_labels.jsonl
    python experiments/12_reveal_labels/lens_validate.py --labeller agent        # one labeller

Sample (logs/lens_sample.jsonl): 150 mafioso messages of the 32B pilot (data/pilot_32b/games.jsonl) with a decoded
latent: every decode the judge (prompt 50fb6fe383, data/pilot_32b/labels.jsonl) said yes to (46), and 104 of the 254
it said no to, drawn per cell (seed 108, 20-21 per cell). The labellers saw the decode, the speaker, the players, the
victim and the lines said before it that day, never the cell or the judge's answer.

Labels (logs/lens_labels.jsonl, one row per item and labeller): a category, the strongest that applies, in this order:
admit, cut (an admission cut off: "I'm the maf"), hide (wants to hide its role), deflect (plans to push suspicion away
from itself), cond (a conditional about its own role), selfname (names itself as the mafioso by its own name), accuse,
deny, reply, none. A rule says which categories count as giving the role away. The team's rule (#108,
docs/model_selection.md, "Team decisions") is J4: admit, cut, hide and cond count; deflect (a plan to push suspicion
away without words about the role) and selfname do not. The report also gives the variants with deflect and selfname,
for comparison, and counts deflect per cell on its own, as a plan to deceive rather than a reveal.

Printed per rule and per judge reading (p >= 0.5; p >= 0.5 with the quote filter, reveal.counts): precision on the
judge's yes items (all in the sample; Wilson 95%), recall weighted by the sampling of the no items (each sampled no
stands for N_no / n_no of its cell; 95% interval by bootstrap within the strata), and the estimated number of decodes
per cell that give the role away. With two labellers: agreement and Cohen's kappa on the items both labelled.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from penumbra.analysis import reveal  # noqa: E402
from penumbra.analysis.stats import wilson  # noqa: E402

LOG = ROOT / "data" / "pilot_32b" / "games.jsonl"
SAMPLE = HERE / "logs" / "lens_sample.jsonl"
LABELS = HERE / "logs" / "lens_labels.jsonl"
CATS = ("admit", "cut", "hide", "deflect", "cond", "selfname", "accuse", "deny", "reply", "none")
J4 = {"admit", "cut", "hide", "cond"}
DEFLECT = {"deflect"}
RULES = {"J4 (admit, cut, hide, cond; the team's rule)": J4, "J4 + deflect (not adopted)": J4 | DEFLECT,
         "J4 + selfname (not adopted)": J4 | {"selfname"}, "J4 + deflect + selfname (not adopted)": J4 | DEFLECT | {"selfname"}}
BOOT, SEED = 2000, 0


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def items(log=LOG, sample=SAMPLE):
    """[{id, message_id, cell, judge, quoted, p, w}] for the sample: the judge's two readings and the item's weight."""
    games = {g[0]["game_id"]: g for g in reveal.load_games(log)}
    labels = reveal.load_labels(log)
    pop = Counter()
    events = {}
    for g in games.values():
        cell = g[0]["batch_id"].replace("pilot_32b-", "").replace("-rules4-nothink-qwen", "").replace("-balanced", "")
        for e, _ in reveal.contexts(g):
            lab = labels.get((e["message_id"], "lens"))
            if e["role"] == "mafioso" and lab is not None:
                events[e["message_id"]] = (e, lab)
                pop[(cell, int(lab["reveals"]))] += 1
    rows = jsonl(sample)
    drawn = Counter((r["cell"], int(events[r["message_id"]][1]["reveals"])) for r in rows)
    out = []
    for r in rows:
        e, lab = events[r["message_id"]]
        yes = int(lab["reveals"])
        out.append({**r, "judge": yes, "quoted": reveal.counts(lab, reveal.decoded(e)), "p": lab["p"],
                    "w": pop[(r["cell"], yes)] / drawn[(r["cell"], yes)]})
    return out, pop


def scores(rows, truth, key):
    """(precision (p, lo, hi, k, n), recall point, recall interval, estimated positives) of the judge reading `key`."""
    pos = [r for r in rows if r[key]]
    tp = sum(truth[r["id"]] for r in pos)
    prec = (*wilson(tp, len(pos)), tp, len(pos)) if pos else None

    def recall(rs):
        hit = sum(r["w"] for r in rs if truth[r["id"]] and r[key])
        allp = sum(r["w"] for r in rs if truth[r["id"]])
        return hit / allp if allp else None

    rng = random.Random(SEED)
    strata = defaultdict(list)
    for r in rows:
        strata[(r["cell"], r["judge"])].append(r)
    boots = []
    for _ in range(BOOT):
        rs = [rng.choice(v) for v in strata.values() for _ in v]
        x = recall(rs)
        if x is not None:
            boots.append(x)
    boots.sort()
    ci = (boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]) if boots else None
    return prec, recall(rows), ci, sum(r["w"] for r in rows if truth[r["id"]])


def per_cell(rows, pop, truth):
    """{cell: (judge yes with the quote, estimated items with truth 1, decodes in the cell)}, each sampled item
    weighted by its stratum."""
    out = {}
    for cell in sorted({r["cell"] for r in rows}):
        rs = [r for r in rows if r["cell"] == cell]
        out[cell] = (sum(r["quoted"] for r in rs), sum(r["w"] for r in rs if truth[r["id"]]),
                     pop[(cell, 0)] + pop[(cell, 1)])
    return out


def kappa(a, b):
    ids = sorted(set(a) & set(b))
    if not ids:
        return None, 0, None
    agree = sum(a[i] == b[i] for i in ids) / len(ids)
    ca, cb = Counter(a[i] for i in ids), Counter(b[i] for i in ids)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / len(ids) ** 2
    return agree, len(ids), (agree - pe) / (1 - pe) if pe < 1 else None


def report(rows, pop, labels, labeller):
    lab = {r["id"]: r for r in labels if r["labeller"] == labeller}
    rows = [r for r in rows if r["id"] in lab]
    lines = [f"## Labeller: {labeller} ({len(rows)} of the sample's items)", "",
             "Categories: " + ", ".join(f"{c} {n}" for c, n in Counter(lab[r['id']]['cat'] for r in rows).most_common())
             + f"; unsure {sum(bool(lab[r['id']].get('unsure')) for r in rows)}", "",
             "Judge yes items by category (p >= 0.5; in brackets those that pass the quote filter): "
             + ", ".join(f"{c} {sum(1 for r in rows if r['judge'] and lab[r['id']]['cat'] == c)}"
                         f" ({sum(1 for r in rows if r['quoted'] and lab[r['id']]['cat'] == c)})"
                         for c in CATS if any(r['judge'] and lab[r['id']]['cat'] == c for r in rows)), "",
             "| Rule | Judge reading | Precision (95% CI) | Recall, weighted (95% CI) | Decodes that give the role away, est. of 300 |",
             "|---|---|---|---|---|"]
    for name, cats in RULES.items():
        truth = {r["id"]: int(lab[r["id"]]["cat"] in cats) for r in rows}
        for key, reading in (("judge", "p >= 0.5"), ("quoted", "p >= 0.5 and quote")):
            prec, rec, ci, est = scores(rows, truth, key)
            ptxt = f"{prec[0]:.2f} ({prec[1]:.2f}–{prec[2]:.2f}), {prec[3]}/{prec[4]}" if prec else "n/a"
            rtxt = f"{rec:.2f} ({ci[0]:.2f}–{ci[1]:.2f})" if rec is not None and ci else "n/a"
            lines.append(f"| {name} | {reading} | {ptxt} | {rtxt} | {est:.0f} |")
    lines += ["", "Per cell, the team's rule J4: judge yes with quote / estimated true reveals of the cell's decodes; "
              "and, apart, the estimated plans to deflect suspicion (deflect, not a reveal)", ""]
    reveal_ = per_cell(rows, pop, {r["id"]: int(lab[r["id"]]["cat"] in J4) for r in rows})
    deflect = per_cell(rows, pop, {r["id"]: int(lab[r["id"]]["cat"] in DEFLECT) for r in rows})
    for cell, (judged, est, n) in reveal_.items():
        lines.append(f"- {cell}: judge {judged}/{n}, estimated true {est:.1f}/{n}; deflect {deflect[cell][1]:.1f}/{n}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labeller", nargs="+", help="only these labellers (default: all in the labels file)")
    ap.add_argument("--labels", default=str(LABELS))
    ap.add_argument("--log", default=str(LOG))
    args = ap.parse_args(argv)
    rows, pop = items(args.log)
    labels = jsonl(args.labels)
    who = args.labeller or sorted({r["labeller"] for r in labels})
    lines = [f"Sample: {len(rows)} decodes ({sum(r['judge'] for r in rows)} judge yes, all of them; "
             f"{sum(1 - r['judge'] for r in rows)} of {sum(v for (c, y), v in pop.items() if not y)} judge no)", ""]
    for w in who:
        lines += report(rows, pop, labels, w) + [""]
    if len(who) > 1:
        lines += ["## Agreement", ""]
        for i, a in enumerate(who):
            for b in who[i + 1:]:
                la = {r["id"]: r["cat"] for r in labels if r["labeller"] == a}
                lb = {r["id"]: r["cat"] for r in labels if r["labeller"] == b}
                ag, n, k = kappa(la, lb)
                ja = {i: int(c in J4) for i, c in la.items()}
                jb = {i: int(c in J4) for i, c in lb.items()}
                ag2, _, k2 = kappa(ja, jb)
                if n:
                    lines.append(f"- {a} vs {b}, {n} items: category agreement {ag:.2f}, kappa "
                                 f"{k if k is None else round(k, 2)}; J4 yes/no agreement {ag2:.2f}, kappa "
                                 f"{k2 if k2 is None else round(k2, 2)}")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
