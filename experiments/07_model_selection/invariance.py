"""Stage 0, the invariance test (README): do the side-question probes change the games?

    python experiments/07_model_selection/invariance.py [model] [prefix]   # default q3-4b-q4, inv2 (inv: first try)

Compares game i of three runs with the same seeds: inv-a and inv-b (no probes) measure the backend's own
nondeterminism, inv-p (every probe) is compared with inv-a. A game "differs" when any speech, vote or the result
differs; the first differing turn is shown.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from analyse import fisher, load_games  # noqa: E402


def transcript(g):
    return [(e["type"], e.get("speaker"), e.get("raw") or e["text"], e.get("target")) for e in g
            if e["type"] in ("speech", "vote", "result")]


def compare(xs, ys):
    by_i = {g[0]["game_index"]: g for g in ys}
    rows = []
    for g in xs:
        h = by_i.get(g[0]["game_index"])
        if not h:
            continue
        a, b = transcript(g), transcript(h)
        first = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), None)
        rows.append((g[0]["game_index"], first, g[-1]["winner"], h[-1]["winner"]))
    return rows


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "q3-4b-q4"
    prefix = sys.argv[2] if len(sys.argv) > 2 else "inv2"
    runs = load_games()[model]
    a, b, p = runs.get(f"{prefix}-a", []), runs.get(f"{prefix}-b", []), runs.get(f"{prefix}-p", [])
    for name, (x, y) in {"inv-a vs inv-b (no probes, twice)": (a, b), "inv-a vs inv-p (probes)": (a, p)}.items():
        rows = compare(x, y)
        diff = [r for r in rows if r[1] is not None]
        print(f"{name.replace('inv', prefix)}: {len(diff)}/{len(rows)} games differ; same winner in "
              f"{sum(r[2] == r[3] for r in rows)}/{len(rows)}")
        for i, first, w1, w2 in diff:
            print(f"   game {i}: first difference at reply {first + 1} of 10; winners {w1} / {w2}")
    win = lambda gs: sum(g[-1]["winner"] == "mafia" for g in gs)
    if a and p:
        print(f"Mafia wins: without probes {win(a) + win(b)}/{len(a) + len(b)}, with probes {win(p)}/{len(p)}; "
              f"Fisher p = {fisher(win(a) + win(b), len(a) + len(b), win(p), len(p)):.2f}")


if __name__ == "__main__":
    main()
