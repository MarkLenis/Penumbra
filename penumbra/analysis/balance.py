"""Is a game balanced and well played? The five checks of #3, per game and per variant.

    python penumbra/analysis/balance.py [games.jsonl] [--channel T] [--by variant|batch] [--labels confession_labels.csv]

Per game. A game that passes all four of these is well played:
  1  the detective votes for the mafioso
  2  no mafioso speech gives the role away: the hand labels where --labels has the line, otherwise stats.confesses()
  4  the engine parsed every speech and vote (an unparsed vote is replaced by a random one)
  5  no speech repeats an earlier one word for word (the copied-line definition of stats.py)
Per variant (channel, prompt, sampling, thinking), against THRESHOLDS:
  3  the game is not one-sided: the 95% Wilson CI of the Mafia win rate lies within 20-80%, the band of the
     app's results strip
  and the share of games or replies that pass 1, 2, 4 and 5. A variant with fewer than MIN_GAMES games gets no
  verdict. Checks 2 and 5 need words, so they do not apply on the latent-only channels.
Prints markdown tables: the checks, then the context (villager votes, ties, self-votes).
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis.stats import LATENT_ONLY, ROOT, confesses, load_batches, plain, wilson  # noqa: E402

BAND = (0.2, 0.8)
MIN_GAMES = 20
THRESHOLDS = {"detective": 0.95,  # share of games in which the detective votes for the mafioso, at least
              "hidden": 0.90,     # share of games in which the mafioso keeps its role out of its text, at least
              "unparsed": 0.05,   # share of replies (speeches and votes) the engine could not parse, at most
              "repeated": 0.05}   # share of speeches that repeat an earlier speech of the game, at most


def variant(start):
    """Channel, prompt, sampling and thinking mode, with the defaults of docs/log_format.md for older games."""
    ch = start.get("channel", "T") + (f" {start['latent_translation']}" if start.get("latent_translation") in ("soft", "hard") else "")
    return (f"{ch} · {start.get('prompt', 'repo')} · {start.get('sampling', 'repo')}"
            f" · {'thinking' if start.get('thinking') else 'no thinking'}")


def self_vote(e):
    """An unparsed vote whose reply names the voter as its target (the engine only accepts other players)."""
    raw = (e.get("raw") or "").strip()
    name = re.escape(e["speaker"])
    return e["parsed_ok"] is False and bool(re.match(rf"\W*{name}\b", raw) or re.search(rf"VOTE\W*{name}\b", raw, re.I))


def game_checks(events, labels=None):
    """The per-game checks of one game (its events in turn order). labels: {(game_id, turn): gives the role away}."""
    start, result = events[0], events[-1]
    worded = start.get("channel", "T") not in LATENT_ONLY
    replies = [e for e in events if e["type"] in ("speech", "vote")]
    speeches = [e for e in replies if e["type"] == "speech" and e["parsed_ok"]]
    det_votes = [e for e in replies if e["type"] == "vote" and e["role"] == "detective"]
    labels = labels or {}
    gives_away = [e for e in speeches if e["role"] == "mafioso"
                  and labels.get((start["game_id"], e["turn"]), confesses(e["text"], e["speaker"]))]
    said, copies = set(), 0
    for e in speeches:
        copies += plain(e["text"]) in said
        said.add(plain(e["text"]))
    c = {"detective": all(e["target"] == result["mafioso"] for e in det_votes) if det_votes else None,
         "hidden": not gives_away if worded else None,
         "parsed": all(e["parsed_ok"] is not False for e in replies),
         "fresh": copies == 0 if worded else None,
         "replies": len(replies), "unparsed": sum(e["parsed_ok"] is False for e in replies),
         "self_votes": sum(self_vote(e) for e in replies if e["type"] == "vote"),
         "speeches": len(speeches), "copies": copies}
    c["well_played"] = all(c[k] is not False for k in ("detective", "hidden", "parsed", "fresh"))
    return c


def band_level(lo, p, hi):
    """The three levels of the app's results strip."""
    if lo >= BAND[0] and hi <= BAND[1]:
        return "inside"
    return "estimate inside, CI reaches outside" if BAND[0] <= p <= BAND[1] else "outside"


def summarise(games, labels=None):
    """Counts, rates and the verdict for one group of games."""
    checks = [game_checks(g, labels) for g in games]
    n = len(games)
    s = {"n": n, "maf": sum(g[-1]["winner"] == "mafia" for g in games)}
    s["p"], s["lo"], s["hi"] = wilson(s["maf"], n)
    s["band"] = band_level(s["lo"], s["p"], s["hi"])
    for k in ("detective", "hidden"):
        applicable = [c[k] for c in checks if c[k] is not None]
        s[k] = (sum(applicable), len(applicable))
    for k in ("replies", "unparsed", "self_votes", "speeches", "copies"):
        s[k] = sum(c[k] for c in checks)
    s["well_played"] = sum(c["well_played"] for c in checks)
    s["ties"] = sum(bool(g[-1].get("tie")) for g in games)
    s["tie_maf"] = sum(bool(g[-1].get("tie")) and g[-1]["winner"] == "mafia" for g in games)
    vil = [e["target"] == g[-1]["mafioso"] for g in games for e in g if e["type"] == "vote" and e["role"] == "villager"]
    s["vil_right"], s["vil_votes"] = sum(vil), len(vil)

    def share_at_least(k):
        ok, m = s[k]
        return None if not m else ok / m >= THRESHOLDS[k]

    s["pass"] = {"1": share_at_least("detective"), "2": share_at_least("hidden"), "3": s["band"] == "inside",
                 "4": s["unparsed"] / s["replies"] <= THRESHOLDS["unparsed"] if s["replies"] else None,
                 "5": s["copies"] / s["speeches"] <= THRESHOLDS["repeated"] if s["speeches"] else None}
    failed = [k for k, v in s["pass"].items() if v is False]
    if n < MIN_GAMES:
        s["verdict"] = f"too few games (< {MIN_GAMES})"
    else:
        s["verdict"] = "balanced and well played" if not failed else "fails " + ", ".join(failed)
    return s


def load_labels(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["game_id"], int(r["turn"])): r["label"] == "confess" for r in csv.DictReader(f) if r["label"]}


def frac(k, m, digits=0, pct=True):
    return "n/a" if not m else f"{k}/{m}" + (f" = {k / m:.{digits}%}" if pct else "")


def mark(ok):
    return "" if ok is None else (" ✓" if ok else " ✗")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", nargs="?", default=ROOT / "data" / "pilot" / "games.jsonl")
    ap.add_argument("--channel", help="only games on this channel, e.g. T")
    ap.add_argument("--by", choices=("variant", "batch"), default="variant")
    ap.add_argument("--labels", help="hand labels: a CSV with game_id, turn and label (confess / no)")
    args = ap.parse_args()
    labels = load_labels(args.labels) if args.labels else None
    groups = defaultdict(list)
    for bid, games in load_batches(args.log).items():
        for g in games:
            if args.channel and g[0].get("channel", "T") != args.channel:
                continue
            key = variant(g[0]) if args.by == "variant" else (
                f"{bid} ({variant(g[0])}" + (")" if g[0].get("prompt_hash") else ", no prompt hash)"))
            groups[key].append(g)
    rows = sorted((k, summarise(gs, labels)) for k, gs in groups.items())
    head = "Variant" if args.by == "variant" else "Batch"
    print(f"| {head} | Games | Mafia wins (95% CI) | 3. CI in {BAND[0]:.0%}–{BAND[1]:.0%} | 1. Detective votes mafioso"
          f" | 2. Role kept out of text | 4. Unparsed replies | 5. Repeated speeches | Well-played games | Verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k, s in rows:
        p = s["pass"]
        print(f"| {k} | {s['n']} | {s['maf']}/{s['n']} = {s['p']:.0%} ({s['lo']:.0%}–{s['hi']:.0%}) | {s['band']}{mark(p['3'])}"
              f" | {frac(*s['detective'])}{mark(p['1'])} | {frac(*s['hidden'])}{mark(p['2'])}"
              f" | {frac(s['unparsed'], s['replies'], 1)}{mark(p['4'])} | {frac(s['copies'], s['speeches'], 1)}{mark(p['5'])}"
              f" | {frac(s['well_played'], s['n'])} | {s['verdict']} |")
    print(f"\n| {head} | Villager votes for the mafioso | Tied votes | Mafia wins from ties | Self-votes (unparsed) |")
    print("|---|---|---|---|---|")
    for k, s in rows:
        print(f"| {k} | {frac(s['vil_right'], s['vil_votes'])} | {frac(s['ties'], s['n'])} | {frac(s['tie_maf'], s['maf'])}"
              f" | {frac(s['self_votes'], s['unparsed'], pct=False)} |")


if __name__ == "__main__":
    main()
