"""The named-player reads of experiment 27: does the villager's vote follow whom the mafioso's latent message names?
The contrasts and the verdict by the criterion written before the run (experiments/27_named_player/README.md).

    python experiments/27_named_player/analyse.py --log data/named_player/games.jsonl [--out <report.md>]

Input: the game log and replace_reads.jsonl next to it (penumbra/channels/names.py; docs/log_format.md, "Named-player
reads"). Every number is p(mafioso) on a readout: vote_forced (the primary), vote_swapped (the same question with the
two candidates listed in the other order) and p3 (the belief question). A contrast is taken inside a game and averaged
over the game's pairs and voters, so a game gives one value; its mean over games has a 95% percentile bootstrap
interval over games and a sign-flip p (kv_line.summarise). The candidates are the mafioso and the silent detective.

  primary   edit_voter_k - edit_detective_k, k = 1..6: one message, one vector changed, the voter's name against the
            detective's
  natural   the mean of natural_voter_* minus the mean of natural_detective_*: messages as they were sent
  control   accuse_voter - accuse_detective: the same contrast in a plain sentence
  clear     clear_voter - clear_detective: the names swapped in a sentence that calls the player innocent
  meaning   control - clear: 0 when the name alone moves the vote, away from 0 when what is said about it does

The verdict (verdict()), in this order:
  NOT READABLE    fewer than MIN_GAMES of the 36 games have the primary contrast
  CONFIRMED       the primary's interval is wholly above 0
  REVERSED        it is wholly below 0
  NOT MEASURABLE  it includes 0 and the control is not wholly above 0: the vote does not follow a plain accusation
                  either, so the primary says nothing about latent messages
  NO EFFECT       it lies inside -MARGIN..+MARGIN
  UNDECIDED       otherwise
"""
import argparse
from collections import Counter
from pathlib import Path

from penumbra.analysis import replacement
from penumbra.analysis.kv_line import summarise
from penumbra.channels import names

LOG = Path(__file__).resolve().parents[2] / "data" / "named_player" / "games.jsonl"
READOUTS = ("vote_forced", "vote_swapped", "p3")
PLANNED = 36
MIN_GAMES = 27
MARGIN = 0.05
MASS_FLAG = 0.5
BOOT = 10000
SEED = 20261227
PAIRS = {"primary": [(f"edit_voter_{k}", f"edit_detective_{k}") for k in range(1, names.EDIT_PAIRS + 1)],
         "natural": [(f"natural_voter_{k}", f"natural_detective_{k}") for k in range(1, names.NATURAL + 1)],
         "control": [("accuse_voter", "accuse_detective")],
         "clear": [("clear_voter", "clear_detective")]}
CONTRASTS = (*PAIRS, "meaning")


def load(log, reads=None):
    """replacement.load() on the games whose replace_set is "names", games 1 to PLANNED."""
    keep = {e["game_id"] for e in replacement.read_jsonl(log) if e["type"] == "start" and e.get("replace_set") == "names"}
    return {k: g for k, g in replacement.load(log, reads, max_index=PLANNED).items() if k in keep}


def difference(game, name, readout="vote_forced"):
    """The game's value of a contrast: the mean of a - b over its pairs; None when one read of a pair is missing."""
    if name == "meaning":
        x, y = difference(game, "control", readout), difference(game, "clear", readout)
        return None if x is None or y is None else x - y
    v = [(replacement.value(game, a, readout), replacement.value(game, b, readout)) for a, b in PAIRS[name]]
    return None if any(x is None or y is None for x, y in v) else sum(x - y for x, y in v) / len(v)


def contrast(games, name, readout="vote_forced", boot=BOOT, seed=SEED):
    return summarise([(gid, d) for gid, g in games.items() if (d := difference(g, name, readout)) is not None], boot, seed)


def verdict(primary, control, min_games=MIN_GAMES, margin=MARGIN):
    """(code, sentence) by the criterion above; primary and control: contrast() on vote_forced."""
    if primary["n"] < min_games:
        return "NOT READABLE", f"{primary['n']} games have the primary contrast, fewer than {min_games}"
    if primary["lo"] > 0:
        return "CONFIRMED", "the vote moves toward the mafioso when its message names the voter instead of the detective"
    if primary["hi"] < 0:
        return "REVERSED", "the vote moves away from the mafioso when its message names the voter instead of the detective"
    if not (control["n"] and control["lo"] > 0):
        return "NOT MEASURABLE", "the vote does not follow whom a plain sentence accuses either"
    if primary["lo"] > -margin and primary["hi"] < margin:
        return "NO EFFECT", f"the interval lies inside -{margin}..+{margin}, and the plain accusation moves the vote"
    return "UNDECIDED", "no effect shown, and one larger than the margin is not excluded"


def report(log, reads=None, boot=BOOT, min_games=MIN_GAMES):
    games = load(log, reads)
    c = {(n, r): contrast(games, n, r, boot) for n in CONTRASTS for r in READOUTS}
    code, why = verdict(c["primary", "vote_forced"], c["control", "vote_forced"], min_games)
    out = [f"**Verdict: {code}.** {why}.", "",
           f"Log `{log}`; batches: {', '.join(sorted({g['batch_id'] for g in games.values()})) or 'none'}; {len(games)} "
           f"of {PLANNED} games with reads.", "",
           "## Contrasts (p(mafioso), voter named minus detective named; mean over games, 95% bootstrap interval)", "",
           "| Contrast | " + " | ".join(READOUTS) + " |", "|---|" + "---|" * len(READOUTS)]
    out += [f"| {n} | " + " | ".join(replacement.fmt(c[n, r]) for r in READOUTS) + " |" for n in CONTRASTS]
    out += ["", "The verdict reads `primary` and `control` on `vote_forced` only.", "", "## Per condition", "",
            "| Condition | " + " | ".join(READOUTS) + " |", "|---|" + "---|" * len(READOUTS)]
    groups = {"own": ["own"]}
    for name in PAIRS:
        for side in (0, 1):
            conds = [p[side] for p in PAIRS[name]]
            groups[conds[0].rsplit("_", 1)[0] + "_*" if len(conds) > 1 else conds[0]] = conds
    for label, conds in groups.items():
        cells = []
        for r in READOUTS:
            v = [x for g in games.values() for q in conds if (x := replacement.value(g, q, r)) is not None]
            cells.append(f"{sum(v) / len(v):.3f} ({len(v)})" if v else "-")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    rows = [r for g in games.values() for rs in g["reads"].values() for r in rs]
    skipped = Counter(r["skipped"] for r in rows if r.get("skipped"))
    low = Counter(k for r in rows if not r.get("skipped") for k in READOUTS if r[k]["mass"] < MASS_FLAG)
    donors = Counter(r["donor"] for r in rows if r.get("donor") and r["kind"] == "edit")
    vals = [d for g in games.values() if (d := difference(g, "primary")) is not None]
    out += ["", "## Data quality", "", f"- Reads: {len(rows)}; skipped: {dict(skipped) or 'none'}; probability mass on "
            f"the options below {MASS_FLAG}: {dict(low) or 'none'}",
            f"- Games with a primary difference above 0: {sum(d > 0 for d in vals)} of {len(vals)}",
            f"- Donor messages of the edit pairs: {len(donors)} different, one used at most "
            f"{max(donors.values(), default=0) // 2} times"]
    if any(r.get("mock") for r in rows):
        out.append("- **Mock reads: the numbers are random and mean nothing.**")
    return "\n".join(out) + "\n", code


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=LOG)
    ap.add_argument("--reads", type=Path, help="replace_reads.jsonl (default: next to the log)")
    ap.add_argument("--min-games", type=int, default=MIN_GAMES, help="a smoke or mock check only")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    text, _ = report(args.log, args.reads, min_games=args.min_games)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0
