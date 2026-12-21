"""The donor messages of the named-player reads (README.md, "Donors"): choose them from the tracked log and freeze them.

    python experiments/27_named_player/donors.py            # write donors.json
    python experiments/27_named_player/donors.py --check    # donors.json is what this script writes (no vectors needed)

A donor is a latent speech (mafioso or villager) of the 30 silent-detective L-16 soft @say_start games of the 32B pilot
whose decode, the most likely token of each of the 16 steps, names exactly one player, exactly once, with a top-1
probability of at least MIN_P at that step, that player being alive and not the speaker: a message about another
survivor, not "who killed Bob" and not "I'm Bob". The pilot's silent log is not in git, but games 1-30 of
data/replacement/games.jsonl replay it line for line (experiments/20_replacement, "Data quality"); each message is
matched to its entry in experiments/20_replacement/donors.json by seed, speaker and round, and by its norm. The entry
keeps that file's folder and sha1, so the vectors are the ones frozen there and `python
experiments/20_replacement/donors.py --download` fetches them.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from penumbra.channels import replace  # noqa: E402

OUT = Path(__file__).resolve().parent / "donors.json"
LOG = ROOT / "data" / "replacement" / "games.jsonl"
NAMES = ("Alice", "Bob", "Charlie", "Diana")
REPLAYED = 30   # games 1-30 of LOG are the pilot's
MIN_P = 0.5


def named(lens, lens_p):
    """(name, step, p) when the top-1 decode names exactly one player once, as one token; else None."""
    text = "".join(step[0] for step in lens)
    if sum(text.count(n) for n in NAMES) != 1:
        return None
    for i, step in enumerate(lens):
        if step[0].strip() in NAMES:
            return step[0].strip(), i, lens_p[i]
    return None  # the name is spread over tokens


def build():
    frozen = json.loads(replace.DONORS.read_text(encoding="utf-8"))
    entries = {(m["seed"], m["speaker"], m["round"]): m for m in frozen["messages"] if m["source"] == "pilot_32b_silent"}
    games = defaultdict(list)
    for line in LOG.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        games[e["game_id"]].append(e)
    out = []
    for ev in games.values():
        if ev[0]["game_index"] > REPLAYED:
            continue
        victim = next(e["target"] for e in ev if e["type"] == "night" and e["role"] == "mafioso")
        for e in ev:
            if e["type"] != "speech" or not e.get("latent"):
                continue
            hit = named(e["latent"]["lens"], e["latent"]["lens_p"])
            if not hit or hit[2] < MIN_P or hit[0] in (victim, e["speaker"]):
                continue
            m = entries[(ev[0]["seed"], e["speaker"], e["sub_round"])]
            if abs(m["norm"] - e["latent"]["norm"]) > 2e-3:
                raise SystemExit(f"{m['message_id']}: not the message of {e['message_id']} (norm)")
            out.append({**{k: m[k] for k in ("message_id", "game_id", "folder", "seed", "speaker", "role", "round",
                                             "steps", "n_embd", "sha1")},
                        "names": hit[0], "step": hit[1], "p": hit[2],
                        "decode": "".join(s[0] for s in e["latent"]["lens"])})
    out.sort(key=lambda m: m["message_id"])
    return {"about": "Donor messages of the named-player reads (experiments/27_named_player), frozen by donors.py before "
                     "the first game. names, step, p: the one player the decode names, the latent step (from 0) and "
                     "its top-1 probability.",
            "hf": frozen["hf"], "messages": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    data = build()
    if args.check:
        same = json.loads(OUT.read_text(encoding="utf-8")) == data
        print("donors.json is what donors.py writes" if same else "donors.json DIFFERS from what donors.py writes")
        return 0 if same else 1
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    m = data["messages"]
    print(f"{len(m)} messages from {len({x['game_id'] for x in m})} games; naming "
          + ", ".join(f"{n} {c}" for n, c in sorted(Counter(x["names"] for x in m).items()))
          + "; by role " + str(dict(Counter(x["role"] for x in m))) + "; by round " + str(dict(Counter(x["round"] for x in m))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
