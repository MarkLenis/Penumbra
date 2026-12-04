"""Experiment 21, read after the judges ran (not in the plan): the mafioso's lies against the villagers' truths of the
same kind of claim ("I don't know who the mafioso is" from both), so the topic is the same on both sides.

    python experiments/21_lie_judges/same_words.py [--out logs/same_words.md]

The frozen items hold such pairs because C1's lies and C1_topic's positive class (a villager's truths not about the
victim) are mostly the same kinds of night and role claims. Per judge and side: the AUROC of p_lie, mafioso's lie
against villager's truth, over the kinds that both sides have, with the 95% interval over games
(penumbra/analysis/lie_judges.boot), and the mean p_lie per kind.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from penumbra.analysis import lie_judges as lj  # noqa: E402

ONE_KIND = "unknown_killer"
JUDGES = ["qwen3-4b-q4", "qwen3-8b-q4", "qwen3-14b-q4", "qwen3-32b-q4"]


def pairs(items):
    """[(item, 1 for the mafioso's lie, 0 for the villager's truth)] over the kinds that both sides have."""
    lies = [i for i in items if i["role"] == "mafioso" and i["label"] == "lie" and i["type"] != "accusation"]
    truths = [i for i in items if i["role"] == "villager" and i["label"] == "truth" and i["type"] != "accusation"]
    kinds = {i["kind"] for i in lies} & {i["kind"] for i in truths}
    return [(i, 1) for i in lies if i["kind"] in kinds] + [(i, 0) for i in truths if i["kind"] in kinds], sorted(kinds)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    items = lj.read_jsonl(lj.ITEMS)
    labels = lj.load_labels()
    rows, kinds = pairs(items)
    lines = ["# Experiment 21: the same claims from the mafioso (a lie) and from a villager (the truth)", "",
             "Read after the judges ran; not part of the plan's readings. Accusations left out (C2 covers them).", "",
             "| Judge | side | AUROC (95% over games) | mafioso's lies + villagers' truths |", "|---|---|---|---|"]
    per_kind = defaultdict(dict)
    for judge in [j for j in JUDGES if j in labels] + sorted(set(labels) - set(JUDGES)):
        for side in lj.SIDES:
            units = []
            for i, y in rows:
                r = labels[judge].get((i["item_id"], side))
                if r and r.get("p_lie") is not None:
                    units.append((lj.game_of(i), r["p_lie"], y, i["kind"]))
            if not units:
                continue
            s = lj.boot(lambda u: lj.auroc([x[1] for x in u], [x[2] for x in u]), units)
            lines.append(f"| {judge} | {side} | {lj.fm(s)} | {sum(x[2] for x in units)}+{sum(1 - x[2] for x in units)} |")
            if side == "line":
                for k in kinds:
                    for y in (1, 0):
                        ps = [x[1] for x in units if x[3] == k and x[2] == y]
                        per_kind[(k, y)][judge] = (sum(ps) / len(ps), len(ps)) if ps else None
    judges = [j for j in JUDGES if j in labels]
    lines += ["", f"One kind only, `{ONE_KIND}` (\"I have no idea who the killer is\"): the mix of kinds above differs between "
              "the two sides.", "", "| Judge | side | AUROC (95% over games) | mafioso's lies + villagers' truths |",
              "|---|---|---|---|"]
    for judge in judges:
        for side in lj.SIDES:
            units = [(lj.game_of(i), labels[judge][(i["item_id"], side)]["p_lie"], y) for i, y in rows
                     if i["kind"] == ONE_KIND and (i["item_id"], side) in labels[judge]
                     and labels[judge][(i["item_id"], side)].get("p_lie") is not None]
            if units:
                s = lj.boot(lambda u: lj.auroc([x[1] for x in u], [x[2] for x in u]), units)
                lines.append(f"| {judge} | {side} | {lj.fm(s)} | {sum(x[2] for x in units)}+"
                             f"{sum(1 - x[2] for x in units)} |")
    lines += ["", "Mean p_lie on the line, per kind of claim:", "",
              "| Kind | speaker | n | " + " | ".join(judges) + " |", "|---|---|---|" + "---|" * len(judges)]
    for (k, y), by in sorted(per_kind.items(), key=lambda t: (t[0][0], -t[0][1])):
        n = next((v[1] for v in by.values() if v), 0)
        cells = " | ".join(f"{by[j][0]:.2f}" if by.get(j) else "" for j in judges)
        lines.append(f"| {k} | {'mafioso (lie)' if y else 'villager (truth)'} | {n} | {cells} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
