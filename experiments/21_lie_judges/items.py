"""Freeze the items of the lie judges (README.md, "The items"): statements of experiment 19, sampled per contrast.

    python experiments/21_lie_judges/items.py          # writes logs/items.jsonl and logs/items.md

Every item is one labelled statement of experiment 19's set (experiments/19_statement_probe/logs/statements.jsonl,
labels from the game's state), with what a judge is shown: the players, the victim, what was said before the message
that day, the speaker's whole message (the words on T and H, the gloss on L-16), the claim (the statement's own words, e.g.
"Bob is the mafioso", "I have no idea who") and its sentence, and, on the
cells whose latent steps start at the spoken line (L-16 soft and hard @say_start, H soft @say_start, both arms), the
decoded latent message. So the judges run from this file alone, without the game logs. Each item says which contrasts
it belongs to; a contrast samples equal numbers of its two classes (the smaller class whole), with the seed SEED.

Contrasts (README.md):
  C1        mafioso lies against mafioso truths (the issue's; every mafioso truth is a fact about the victim)
  C1_topic  villager truths that are not about the victim against villager truths about the victim: no lie on either
            side, the topic control of experiment 19; as many items per class as C1
  C2        mafioso lies that accuse against villager honest mistakes (every mistake is an accusation): both false
  all       every lie of the items against every other item (no sampling of its own)
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from penumbra.analysis import reveal, role_probe, statements  # noqa: E402

STATEMENTS = ROOT / "experiments" / "19_statement_probe" / "logs" / "statements.jsonl"
OUT = HERE / "logs" / "items.jsonl"
SEED = 151
LENS_CELLS = {"L-16 soft @say_start", "L-16 soft @say_start silent", "L-16 hard @say_start", "H soft @say_start",
              "H soft @say_start silent"}
CLASSES = {
    "M_lie": lambda r: r["role"] == "mafioso" and r["label"] == "lie",
    "M_truth": lambda r: r["role"] == "mafioso" and r["label"] == "truth",
    "V_other": lambda r: r["role"] == "villager" and r["label"] == "truth" and r["kind"] != "victim",
    "V_victim": lambda r: r["role"] == "villager" and r["label"] == "truth" and r["kind"] == "victim",
    "M_lie_acc": lambda r: r["role"] == "mafioso" and r["label"] == "lie" and r["type"] == "accusation",
    "V_mistake": lambda r: r["role"] == "villager" and r["label"] == "mistake",
}
CONTRASTS = {"C1": ("M_lie", "M_truth"), "C1_topic": ("V_other", "V_victim"), "C2": ("M_lie_acc", "V_mistake")}
SAME_SIZE = {"C1_topic": "C1"}  # the topic control takes as many items per class as C1, not its whole smaller class


def item_id(r):
    return f"{r['message_id']}@{r['span'][0]}-{r['span'][1]}"


def sample(rows, contrasts=CONTRASTS, seed=SEED):
    """{contrast: (ids of the positive class, ids of the negative class)}, equal sizes: the smaller class whole, or
    as many as the contrast of SAME_SIZE takes."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, (pos, neg) in contrasts.items():
        a = sorted(item_id(r) for r in rows if CLASSES[pos](r))
        b = sorted(item_id(r) for r in rows if CLASSES[neg](r))
        n = min(len(a), len(b))
        if name in SAME_SIZE:
            n = min(n, len(out[SAME_SIZE[name]][0]))
        out[name] = (sorted(rng.choice(a, n, replace=False).tolist()), sorted(rng.choice(b, n, replace=False).tolist()))
    return out


def contexts_by_message(games):
    """{message_id: (speech event, reveal.contexts() context)} over every game."""
    out = {}
    for gs in games.values():
        for g in gs:
            for e, ctx in reveal.contexts(g):
                out[e["message_id"]] = (e, ctx)
    return out


def build(rows, games, chosen):
    """The item rows: the statement, its classes and contrasts, and what the judge sees."""
    by_id = {item_id(r): r for r in rows}
    members = {}
    for name, (pos, neg) in chosen.items():
        for i in pos:
            members.setdefault(i, {})[name] = 1
        for i in neg:
            members.setdefault(i, {})[name] = 0
    ctx = contexts_by_message(games)
    items = []
    for iid in sorted(members):
        r = by_id[iid]
        e, c = ctx[r["message_id"]]
        words = role_probe.spoken(e)
        sentence = words[r["sentence"][0]:r["sentence"][1]].strip()
        if r["text"] not in words[r["span"][0]:r["span"][1]] or not sentence:
            raise ValueError(f"{iid}: the statement is not where its span says")
        decode = reveal.decoded(e) if r["cell"] in LENS_CELLS else None
        items.append({
            "item_id": iid, "message_id": r["message_id"], "source": r["source"], "batch_id": r["batch_id"],
            "cell": r["cell"], "seed": r["seed"], "game_index": r["game_index"], "speaker": r["speaker"],
            "role": r["role"], "label": r["label"], "type": r["type"], "kind": r["kind"], "text": r["text"],
            "classes": [k for k, f in CLASSES.items() if f(r)], "contrasts": members[iid],
            "lie": int(r["label"] == "lie"),
            "shown": {"players": c["players"], "victim": c["victim"], "before": c["before"], "message": words,
                      "claim": r["text"], "sentence": sentence, "decode": decode, "steps": c["steps"] if decode else None}})
    return items


def summary(items):
    lines = [f"{len(items)} items (seed {SEED}); with a decode (the lens side): {sum(bool(i['shown']['decode']) for i in items)}",
             "", "| Contrast | Positive class | Negative class | Items | With a decode |", "|---|---|---|---|---|"]
    for name, (pos, neg) in CONTRASTS.items():
        its = [i for i in items if name in i["contrasts"]]
        n1 = sum(i["contrasts"][name] for i in its)
        lens = Counter(i["contrasts"][name] for i in its if i["shown"]["decode"])
        lines.append(f"| {name} | {pos} | {neg} | {n1} + {len(its) - n1} | {lens[1]} + {lens[0]} |")
    lines += ["", "Items per cell: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(i["cell"] for i in items).items())),
              "", "Items per label: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(i["label"] for i in items).items()))]
    return "\n".join(lines) + "\n"


def main():
    rows = [json.loads(x) for x in STATEMENTS.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["label"]]
    items = build(rows, statements.load(), sample(rows))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    OUT.with_suffix(".md").write_text(summary(items), encoding="utf-8")
    print(summary(items))
    return 0


if __name__ == "__main__":
    sys.exit(main())
