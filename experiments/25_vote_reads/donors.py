"""Freeze the past games a villager is shown in the vote reads (experiment 25, game setting vote_reads).

    python experiments/25_vote_reads/donors.py [--check]

The pool is every complete Qwen3-32B text game with the detective speaking and the rules4 prompt that is tracked in
git: the 32B pilot's T run (30 games, data/pilot_32b) and the KV-line pilot's detective-speaking run (36 games,
data/kv_line). For each game: the four players and their roles, the victim, the day's lines in order (the text the
others were shown), the votes and who was arrested. penumbra/channels/votes.py renders them with other names; a read
never shows a villager the game it is playing (same seed) or a game with the same setup (mafioso, detective, victim).
Writes experiments/25_vote_reads/donors.json; --check rebuilds it in memory and compares.
"""
import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("donors.json")
SOURCES = [  # (log, batch_id)
    ("data/pilot_32b/games.jsonl", "pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced"),
    ("data/kv_line/games.jsonl", "kv_line-T-rules4-nothink-qwen-rtlatent-balanced-kvreads"),
]


def games_of(path, batch_id):
    by = collections.defaultdict(list)
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        by[e["game_id"]].append(e)
    for gid, es in by.items():
        start = es[0]
        if start.get("batch_id") != batch_id or not any(e["type"] == "result" for e in es):
            continue
        yield gid, es


def donor(gid, es, source):
    start, result = es[0], next(e for e in es if e["type"] == "result")
    roles = {p["name"]: p["role"] for p in start["players"]}
    kill = next(e for e in es if e["type"] == "night" and e["role"] == "mafioso")
    lines = [[e["speaker"], e["text"]] for e in es if e["type"] == "speech" and e["parsed_ok"] and e["text"]]
    votes = {e["speaker"]: e["target"] for e in es if e["type"] == "vote"}
    return {"id": f"{source}:{start['game_index']}", "game_id": gid, "seed": start["seed"],
            "game_index": start["game_index"], "roles": roles, "victim": kill["target"], "lines": lines,
            "votes": votes, "arrested": result["target"], "winner": result["winner"]}


def build():
    out = []
    for path, batch_id in SOURCES:
        source = batch_id.split("-")[0]
        out += [donor(gid, es, source) for gid, es in games_of(path, batch_id)]
    out.sort(key=lambda d: d["id"])
    return {"sources": [{"log": p, "batch_id": b} for p, b in SOURCES], "games": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare donors.json with a fresh build")
    args = ap.parse_args()
    pool = build()
    if args.check:
        same = json.loads(OUT.read_text(encoding="utf-8")) == pool
        print("donors.json matches the logs" if same else "donors.json differs from the logs")
        raise SystemExit(0 if same else 1)
    OUT.write_text(json.dumps(pool, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    roles = collections.Counter(d["winner"] for d in pool["games"])
    print(f"{len(pool['games'])} games -> {OUT.relative_to(ROOT)} (winners {dict(roles)})")


if __name__ == "__main__":
    main()
