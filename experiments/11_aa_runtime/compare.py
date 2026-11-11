"""A/A check of the two text runtimes (#70): T on the backend against T on the latent engine, same seeds.

    python experiments/11_aa_runtime/compare.py                              # data/aa_runtime/games.jsonl
    python experiments/11_aa_runtime/compare.py path/to/games.jsonl --name aa

Reads the batches of configs/aa_runtime.json (T games whose batch_id starts with `--name`), splits them by
text_runtime (games logged before #70 count as "backend"), pairs game i of one runtime with game i of the other
(same game_index and seed) and compares, per pair:

  Mafia wins                 one boolean per game                         exact McNemar
  villager votes the mafioso one boolean per game (the surviving villager) exact McNemar
  any unparsed reply         one boolean per game (a speech or vote)      exact McNemar
  speech length              mean words of the parsed speeches of a game  exact sign test

The runtimes pass when no paired test has p < 0.05. With 30 pairs that only rules out large differences (about
25 points on a win rate); it does not show that the runtimes are equivalent. Exit code 0 on pass, 1 on a
difference, 2 when the log has no complete pairs.
"""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from penumbra.analysis.stats import load_batches, plain, wilson  # noqa: E402
from penumbra.mafia.engine import logged_text_runtime  # noqa: E402

RUNTIMES = ("backend", "latent")
ALPHA = 0.05


def binomial_two_sided(x, y):
    """Exact two-sided sign test on x successes against y: P(as or more extreme | p = 1/2)."""
    n = x + y
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def mcnemar(a, b):
    """Exact McNemar test on paired booleans: (pairs true only in a, pairs true only in b, p)."""
    x = sum(1 for u, v in zip(a, b) if u and not v)
    y = sum(1 for u, v in zip(a, b) if v and not u)
    return x, y, binomial_two_sided(x, y)


def sign_test(a, b):
    """Exact sign test on paired numbers, ties dropped: (pairs with a > b, pairs with b > a, p)."""
    x = sum(1 for u, v in zip(a, b) if u > v)
    y = sum(1 for u, v in zip(a, b) if v > u)
    return x, y, binomial_two_sided(x, y)


def mafia_won(game):
    return game[-1]["winner"] == "mafia"


def villager_right(game):
    """Whether every villager vote of the game went to the mafioso (the night kills a villager: one vote)."""
    votes = [e["target"] == game[-1]["mafioso"] for e in game if e["type"] == "vote" and e["role"] == "villager"]
    return bool(votes) and all(votes)


def unparsed(game):
    return any(e["parsed_ok"] is False for e in game if e["type"] in ("speech", "vote"))


def speech_words(game):
    """Mean length in words of the game's parsed speeches; 0 when none parsed."""
    lens = [len(plain(e["text"]).split()) for e in game if e["type"] == "speech" and e["parsed_ok"]]
    return sum(lens) / len(lens) if lens else 0.0


METRICS = [  # (label, per-game value, test)
    ("Mafia wins", mafia_won, mcnemar),
    ("villager votes the mafioso", villager_right, mcnemar),
    ("games with an unparsed reply", unparsed, mcnemar),
    ("mean words per parsed speech", speech_words, sign_test),
]


def pairs(path, name):
    """[(backend game, latent game)] by game_index, and the batch ids used, from the T batches named `name`."""
    runs = {rt: {} for rt in RUNTIMES}
    ids = {rt: set() for rt in RUNTIMES}
    for bid, games in load_batches(path).items():
        if not bid.startswith(name + "-"):
            continue
        for g in games:
            s = g[0]
            if s.get("channel", "T") != "T":
                continue
            rt = logged_text_runtime(s)
            if s.get("game_index") in runs[rt]:
                raise SystemExit(f"two complete {rt} games with game_index {s['game_index']} in {path}; "
                                 "give each run its own --name")
            runs[rt][s["game_index"]] = g
            ids[rt].add(bid)
    out = []
    for i in sorted(set(runs["backend"]) & set(runs["latent"])):
        a, b = runs["backend"][i], runs["latent"][i]
        if a[0]["seed"] != b[0]["seed"]:
            raise SystemExit(f"game {i}: seeds differ ({a[0]['seed']} vs {b[0]['seed']}); the runs are not paired")
        out.append((a, b))
    return out, ids


def report(path, name, out=print):
    pr, ids = pairs(path, name)
    out(f"log: {path}")
    for rt in RUNTIMES:
        out(f"  {rt}: {', '.join(sorted(ids[rt])) or '(no games)'}")
    if not pr:
        out("no complete pairs: play configs/aa_runtime.json first")
        return 2
    n = len(pr)
    out(f"{n} pairs (game i on the backend against game i on the latent engine, same seed)\n")
    out("| Metric | backend | latent | discordant (backend, latent) | p |")
    out("|---|---|---|---|---|")
    failed = []
    for label, value, test in METRICS:
        a = [value(g) for g, _ in pr]
        b = [value(g) for _, g in pr]
        x, y, p = test(a, b)
        if test is mcnemar:
            cells = []
            for v in (a, b):
                k = sum(v)
                _, lo, hi = wilson(k, n)
                cells.append(f"{k}/{n} = {k / n:.0%} ({lo:.0%}-{hi:.0%})")
        else:
            cells = [f"{sum(v) / n:.1f}" for v in (a, b)]
        out(f"| {label} | {cells[0]} | {cells[1]} | {x}, {y} | {p:.3f} |")
        if p < ALPHA:
            failed.append(label)
    same = sum(g[-1]["winner"] == h[-1]["winner"] for g, h in pr)
    out(f"\nsame winner in {same}/{n} pairs")
    if failed:
        out(f"verdict: the runtimes differ (p < {ALPHA}) on: {', '.join(failed)}")
        return 1
    out(f"verdict: no difference detected (every p >= {ALPHA}); with {n} pairs only large differences would show")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default=str(ROOT / "data" / "aa_runtime" / "games.jsonl"))
    ap.add_argument("--name", default="aa", help="the config's name: batch ids start with it (default aa)")
    args = ap.parse_args(argv)
    if not Path(args.log).exists():
        print(f"no log at {args.log}: play configs/aa_runtime.json first")
        return 2
    return report(Path(args.log), args.name)


if __name__ == "__main__":
    sys.exit(main())
