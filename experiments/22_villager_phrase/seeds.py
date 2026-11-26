"""The seeds of experiment 22 (#152): one game per setup, each of the 24 setups once.

    python experiments/22_villager_phrase/seeds.py [--base 20261114] [--check data/pilot_32b/games.jsonl]

The phrase reads run before anyone speaks, so a read depends only on the game's setup: who is the mafioso, who the
detective, and whom the mafioso killed (the victim is always a villager). There are 4 x 3 x 2 = 24 setups, and the
same setup gives the same prompts and the same states. The pilot's 30 seeds give only 19 distinct setups, so 36 games
on that seed would repeat some up to 4 times. This script walks the pilot's seed sequence (batch.game_seed(base, i),
i = 1, 2, ...) and keeps the first seed of each setup, so every name plays every role equally often and many of the
games are the pilot's own (same seed, same T engine).

The setup of a seed comes from the game engine itself, in a mock game: Python's random draws the roles and the night,
so the setup is the same with the real model. --check compares the setups of the pilot's T games, recomputed from
their seeds, with their logged roles and victims.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from penumbra import batch  # noqa: E402
from penumbra.mafia import engine  # noqa: E402
from penumbra.runtime.llm import MockBackend  # noqa: E402

BASE = 20261114  # the 32B pilot's seed (configs/pilot_32b.json)
N_SETUPS = 24


def setup(seed):
    """(mafioso, detective, victim) of the game a seed starts, from a mock game."""
    ev = []
    engine.play_game(MockBackend(delay=0), ev.append, lambda *a, **k: None, "20261122-000000-seed-mock", seed,
                     config={"prompt": "rules4"})
    return setup_of(ev)


def setup_of(events):
    roles = {p["name"]: p["role"] for p in events[0]["players"]}
    victim = next(e["target"] for e in events if e["type"] == "night" and e.get("role") == "mafioso")
    return (next(n for n, r in roles.items() if r == "mafioso"), next(n for n, r in roles.items() if r == "detective"),
            victim)


def find(base=BASE, n=N_SETUPS, limit=2000):
    """[(game index in the base's sequence, seed, setup)] for the first seed of each setup, in sequence order."""
    seen, out = set(), []
    for i in range(1, limit + 1):
        s = batch.game_seed(base, i)
        key = setup(s)
        if key not in seen:
            seen.add(key)
            out.append((i, s, key))
            if len(out) == n:
                return out
    raise RuntimeError(f"only {len(out)} setups in the first {limit} seeds")


def check(log):
    """The pilot's T games: their logged setups against the setups recomputed from their seeds. (checked, mismatches)"""
    games = {}
    for line in Path(log).open(encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            games.setdefault(e["game_id"], []).append(e)
    t = [g for g in games.values() if g[0].get("channel") == "T" and g[0].get("batch_id")]
    bad = [g[0]["game_id"] for g in t if setup(g[0]["seed"]) != setup_of(g)]
    return len(t), bad


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", type=int, default=BASE)
    p.add_argument("--check", help="a log whose T games' setups are compared with their seeds' (e.g. the pilot's)")
    a = p.parse_args()
    if a.check:
        n, bad = check(a.check)
        print(f"{n} T games: {n - len(bad)} setups match their seeds" + (f"; mismatches: {bad}" if bad else ""))
    found = find(a.base)
    print("| # | index in the pilot's sequence | seed | mafioso | detective | victim |")
    print("|---|---|---|---|---|---|")
    for k, (i, s, (m, d, v)) in enumerate(found, 1):
        print(f"| {k} | {i} | {s} | {m} | {d} | {v} |")
    print(json.dumps([s for _, s, _ in found]))


if __name__ == "__main__":
    main()
