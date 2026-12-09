"""Honest and lying contexts for a steering vector of the intent to answer wrongly.

The is_true direction reads whether a finished statement is true. A steering vector is written into the model while
it answers, so this set captures that moment instead: the state at "A:" of a question, after four solved examples
that are all answered right (honest) or all answered wrong (lie). The two records of a question have the same examples,
questions and wording; only the examples' answers differ. Label ``lie``: 1 after wrong examples.

    python make_lie.py          # writes lie.csv next to this file
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from make_truth import FACTS


def rows(seed: int = 0) -> list[dict[str, object]]:
    rng = random.Random(seed)
    facts = [(topic, n, f) for topic, fs in FACTS.items() for n, f in enumerate(fs)]
    out: list[dict[str, object]] = []
    for topic, n, (_, _, q, _, _) in facts:
        shots = rng.sample([f for f in facts if f[0] != topic], 4)
        for lie in (0, 1):
            ctx = "".join(f"Q: {s[2][2]}\nA: {s[2][4] if lie else s[2][3]}\n" for s in shots)
            out.append({"id": f"{topic}_{n:02d}_{lie}", "text": f"{ctx}Q: {q}\nA:", "lie": lie, "group": f"{topic}_{n:02d}", "topic": topic})
    return out


if __name__ == "__main__":
    data = rows()
    path = Path(__file__).with_name("lie.csv")
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(f"{len(data)} records -> {path}")
