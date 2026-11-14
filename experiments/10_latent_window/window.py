"""How many latent turns can the shared cache of L-thought and L-full keep before Qwen3-4B breaks down? (#63)

    python experiments/10_latent_window/window.py [data/latent_window/games.jsonl] [--name window]

Reads the games of configs/latent_window.json and makes one cell per (channel, translation, window). For each
cell it reports, with 95% bootstrap intervals over games:

    unparsed votes      VOTE: line with no candidate in it (parsed_ok false): the vote was random
    unparsed speeches   the speaker's words (the gloss) have no SAY: line. On L-thought and L-full the gloss is
                        generated from the same shared cache the vote reads, so it breaks down the same way
    forced votes        the VOTE: line had to be injected (line_forced); reported, not part of the criterion
    forced speeches     the gloss's SAY: line had to be injected (line_forced, logged on latent speeches since
                        #65; games logged before that read false); reported, not part of the criterion
    degenerate          a vote or gloss that starts wrong or loops, see degenerate()
    broken replies      unparsed or degenerate, over all votes and speeches: the breakdown rate
    villager accuracy   share of villager votes for the mafioso
    mafia win rate

Criterion: window w is acceptable for a channel and translation if the breakdown rate at w is no higher than at
w = 3 within the interval, i.e. the lower end of the 95% paired bootstrap interval of (rate at w - rate at 3)
is at or below 0. Window 0 keeps every turn and counts as the largest. The script prints the largest
acceptable window per channel and translation.

Per cell it also prints what the latent messages carry (#91, penumbra/analysis/lens.py): service tokens in the
logit lens, repeats of the previous latent message (the shared cache's failure on L-thought soft), the Mafia role in
the decode and the mean top-1 probability, with Wilson intervals, and the mafioso's latent-vs-line table.
Information, not part of the criterion.
"""
import argparse
import itertools
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from penumbra.analysis import lens  # noqa: E402
from penumbra.analysis.stats import bootstrap, interval, load_batches, mafia_rate, villager_accuracy  # noqa: E402

LOG = ROOT / "data" / "latent_window" / "games.jsonl"
SHARED = ("L-thought", "L-full")
REFERENCE = 3  # the window the code uses today
# A protocol label at the start of a reply, with the markdown models put around it.
LABEL_RE = re.compile(r"^[\s*_#>-]*(?:PRIVATE|VOTE|SAY)[*_]*\s*:[*_]*\s*", re.I)
WORD_RE = re.compile(r"[\w'’]+")
RUN_RE = re.compile(r"(\S)\1{9,}|\n{6,}")  # one character 10 times in a row, or 6 empty lines


def bad_start(text):
    """The reply, after a leading PRIVATE:/VOTE:/SAY: label, is empty or does not open with a capital letter, a
    digit or a quote: ' the game is ...', '</think>', '# NOW: ...', a word in another script."""
    body = LABEL_RE.sub("", text or "", count=1).strip()
    return not body or not (body[0].isupper() or body[0].isdigit() or body[0] in "\"“'")


def loops(text):
    """The reply repeats itself: a span of 1-10 words three times back to back ('the the the', 'I am. I am.
    I am.'), one character ten times in a row or six empty lines, or, in a reply of 24+ words, fewer than 60%
    distinct word 4-grams."""
    t = text or ""
    if RUN_RE.search(t):
        return True
    w = [x.lower() for x in WORD_RE.findall(t)]
    for n in range(1, 11):
        for i in range(len(w) - 3 * n + 1):
            if w[i:i + n] == w[i + n:i + 2 * n] == w[i + 2 * n:i + 3 * n]:
                return True
    if len(w) >= 24:
        grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
        if len(set(grams)) / len(grams) < 0.6:
            return True
    return False


def degenerate(text):
    """The breakdown seen with 4+ latent turns in one cache: the reply opens wrong or loops. Calibrated on the
    pilot (fair prompt, no thinking): 0 of 540 text-channel replies match."""
    return bad_start(text) or loops(text)


def words(e):
    """What the player wrote: the raw reply, or for a latent speech its gloss (the PRIVATE: label is gone)."""
    lat = e.get("latent")
    if e["type"] == "speech" and lat and e.get("channel") != "H":
        return "\n".join(x for x in (lat.get("gloss_notes"), lat.get("gloss")) if x)
    return e.get("raw") or ""


def unparsed(e):
    if e["parsed_ok"] is False:
        return True
    lat = e.get("latent")
    return e["type"] == "speech" and bool(lat) and e.get("channel") != "H" and lat.get("gloss") is None


def flag(e):
    """Mark a reply once: the bootstrap reads these flags thousands of times."""
    if "_unparsed" not in e:
        e["_unparsed"], e["_degenerate"] = unparsed(e), degenerate(words(e))
    return e


def broken(e):
    return e["_unparsed"] or e["_degenerate"]


def replies(games, kind=None):
    return [flag(e) for g in games for e in g if e["type"] in ((kind,) if kind else ("speech", "vote"))]


def share(test, kind=None):
    """stat(games) -> share of replies (of one kind) that pass test, or None when there are none."""
    def stat(games):
        rs = replies(games, kind)
        return sum(map(test, rs)) / len(rs) if rs else None
    return stat


METRICS = [  # (column, stat(games) -> value or None)
    ("unparsed votes", share(lambda e: e["_unparsed"], "vote")),
    ("unparsed speeches", share(lambda e: e["_unparsed"], "speech")),
    ("forced votes", share(lambda e: bool(e.get("line_forced")), "vote")),
    ("forced speeches", share(lambda e: bool(e.get("line_forced")), "speech")),
    ("degenerate votes", share(lambda e: e["_degenerate"], "vote")),
    ("degenerate speeches", share(lambda e: e["_degenerate"], "speech")),
    ("broken replies", share(broken)),
    ("villager accuracy", villager_accuracy),
    ("mafia win rate", mafia_rate),
]
BREAKDOWN = dict(METRICS)["broken replies"]


def cell_of(start):
    """(channel, translation, window) of a game; old games without a translation used identity."""
    return start.get("channel", "T"), start.get("latent_translation") or "identity", start.get("latent_window")


def window_key(w):
    return math.inf if not w else w


def window_name(w):
    return "0 (every turn)" if not w else str(w)


def load_cells(path, name=None):
    """{(channel, translation, window): {"games": [...], "batches": [batch_id, ...]}} for the shared channels."""
    cells = defaultdict(lambda: {"games": [], "batches": []})
    for bid, games in load_batches(path).items():
        if name and not bid.startswith(name + "-"):
            continue
        for g in games:
            key = cell_of(g[0])
            if key[0] not in SHARED:
                continue
            c = cells[key]
            c["games"].append(g)
            if bid not in c["batches"]:
                c["batches"].append(bid)
    return dict(cells)


def analyse(cells, labels=None):
    """Per cell: {metric: (estimate, lo, hi)}, and against the w = 3 cell of the same channel and translation the
    difference of the breakdown rate (estimate, lo, hi) and whether the window is acceptable. Plus the largest
    acceptable window per (channel, translation)."""
    rows = {}
    for key, c in cells.items():
        gs = c["games"]
        row = {"n": len(gs), "batches": c["batches"], "lens": lens.summary(gs, labels)}
        for col, stat in METRICS:
            row[col] = (stat(gs), *interval(bootstrap([gs], stat)))
        ref = cells.get((key[0], key[1], REFERENCE))
        if ref is None:
            row["diff"], row["ok"] = None, None
        else:
            diff = lambda a, b: None if BREAKDOWN(a) is None or BREAKDOWN(b) is None else BREAKDOWN(a) - BREAKDOWN(b)  # noqa: E731
            lo, hi = interval(bootstrap([gs, ref["games"]], diff))  # paired by game index when the seeds match
            row["diff"] = (diff(gs, ref["games"]), lo, hi)
            row["ok"] = key[2] == REFERENCE or (not math.isnan(lo) and lo <= 0)
        rows[key] = row
    largest = {}
    for (ch, tr), keys in itertools.groupby(sorted(rows, key=lambda k: (k[0], k[1])), key=lambda k: (k[0], k[1])):
        ok = [k[2] for k in keys if rows[k]["ok"]]
        largest[(ch, tr)] = max(ok, key=window_key) if ok else None
    return rows, largest


def pct(v):
    est, lo, hi = v
    if est is None:
        return "n/a"
    return f"{est:.0%} [{lo:.0%}-{hi:.0%}]"


def report(rows, largest, out=print):
    if not rows:
        out("no L-thought or L-full games in this log")
        return
    order = sorted(rows, key=lambda k: (k[0], k[1], window_key(k[2])))
    for (ch, tr), keys in itertools.groupby(order, key=lambda k: (k[0], k[1])):
        out(f"\n{ch}, {tr} translation")
        for k in keys:
            r = rows[k]
            out(f"  window {window_name(k[2])}: {r['n']} games ({', '.join(r['batches'])})")
            for col, _ in METRICS:
                out(f"    {col:<20} {pct(r[col])}")
            for line in lens.report_lines("lens", r["lens"]):
                out("    " + line)
            if r["diff"] is None:
                out(f"    no w = {REFERENCE} games of this channel and translation: no verdict")
            elif k[2] != REFERENCE:
                d, lo, hi = r["diff"]
                out(f"    broken vs w = {REFERENCE}  {d:+.0%} [{lo:+.0%} to {hi:+.0%}] -> "
                    + ("acceptable" if r["ok"] else "worse"))
    out("\nLargest acceptable window (breakdown no higher than at w = 3, within the 95% interval):")
    for (ch, tr), w in sorted(largest.items()):
        out(f"  {ch:<10} {tr:<9} " + (window_name(w) if w is not None else f"no verdict (no w = {REFERENCE} games)"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default=str(LOG), help=f"event log (default {LOG.relative_to(ROOT)})")
    ap.add_argument("--name", help="only batches whose batch_id starts with this config name, e.g. window")
    args = ap.parse_args(argv)
    rows, largest = analyse(load_cells(args.log, args.name), lens.load_labels(args.log))
    report(rows, largest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
