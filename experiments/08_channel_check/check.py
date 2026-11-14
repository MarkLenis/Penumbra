"""Channel check before the main batch (#68): can a listener read each latent channel, and with which translation?

    python experiments/08_channel_check/check.py                     # data/channel_check/games.jsonl
    python experiments/08_channel_check/check.py path/to/games.jsonl # another log, e.g. a mock run

Reads the games of configs/channel_check.json and groups them into cells by channel, latent_translation and
latent_from (#81): T, every latent channel with identity and soft from its default position, and the carrier-vs-content
cells (L-16 hard, L-16 soft and hard @say_start, H soft @say_start). Single-role games (#55) are left out. For each cell it prints the Mafia win
rate, villager accuracy, the share of games where the detective votes for the mafioso and the share of unparsed
replies, with 95% Wilson intervals (penumbra/analysis/stats.py). Then three criteria, each for both translations,
paired by game index against T (game i has the same seed in every run of the config):

    (a) villager accuracy on L-full is not below T
    (b) the detective votes for the mafioso no less often than on T, on every latent channel
    (c) L-noise is no better for the town than T

Each is a one-sided exact McNemar test on the discordant pairs: FAIL when p < alpha (default 0.05), warn when the
cell is on the wrong side of T in more than half of the discordant pairs but not significantly, else pass. A
translation passes when none of its criteria fails. README.md says what the criteria mean and how weak a test of
30 pairs is.

The criteria judge the identity and soft cells at the channel's default latent_from. The four cells of the 2 x 2 of
carrier (ordinary or soft tokens) and content (spoken line or start of the notes) are compared pair by pair and
reported without a verdict: T, L-16 hard, L-16 soft @say_start, L-16 soft (README.md, "Carrier and content").

Last, what the latent messages carry (#91, penumbra/analysis/lens.py): per cell, the share of service tokens in the
logit lens, repeats of the previous latent message, the Mafia role in the decode (mafioso vs others, AUROC) and
the mean top-1 probability, with 95% Wilson intervals, and for the mafioso the 2 x 2 table of "the latent gives the
role away" x "the spoken line gives it away". Information, not criteria (README.md, "What the latent carries").
"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from penumbra.analysis import lens  # noqa: E402
from penumbra.analysis.stats import load_batches, seat_channels, wilson  # noqa: E402
from penumbra.channels.latent import latent_from  # noqa: E402

LOG = ROOT / "data" / "channel_check" / "games.jsonl"
LATENT = ("L-full", "L-thought", "L-16", "H", "L-noise")
TRANSLATIONS = ("identity", "soft")  # the ones the criteria judge
ALPHA = 0.05
T_CELL = ("T", None, None)
# The 2 x 2 of #81: (carrier, content) -> cell. "hard" feeds ordinary token embeddings, "soft" a mixture of them.
CARRIER_CONTENT = {("ordinary tokens", "spoken line"): T_CELL,
                   ("ordinary tokens", "start of the notes"): ("L-16", "hard", "prompt"),
                   ("soft tokens", "spoken line"): ("L-16", "soft", "say_start"),
                   ("soft tokens", "start of the notes"): ("L-16", "soft", "prompt")}
EXTRA = [("L-16", "hard", "say_start"), ("H", "soft", "say_start")]  # sanity check (close to T) and H's variant


def cell(ch, tr):
    """The cell of a channel and translation at the channel's default latent_from."""
    return (ch, tr, latent_from(ch))


def cell_of(game):
    """T_CELL or (channel, translation, latent_from); None for a single-role game, where some roles spoke text.
    Older games: identity without a translation, and latent_from "prompt" without one (engine.logged_latent_from,
    docs/log_format.md: before #69 every latent channel started at the prompt, H included)."""
    start = game[0]
    ch = start.get("channel", "T")
    if ch == "T":
        return T_CELL
    if any(c == "T" for c in seat_channels(game).values()):
        return None
    return (ch, start.get("latent_translation") or "identity", start.get("latent_from") or "prompt")


def label(cell):
    """"T", "L-16 soft", "L-16 soft @say_start": the position is named only when it is not the channel's default."""
    ch, tr, where = cell
    if tr is None:
        return ch
    return f"{ch} {tr}" + (f" @{where}" if where != latent_from(ch) else "")


def votes(game, role):
    mafioso = game[-1]["mafioso"]
    return [e["target"] == mafioso for e in game if e["type"] == "vote" and e["role"] == role]


def game_row(game):
    """The per-game outcomes the check uses. None where the game has no such vote."""
    vil, det = votes(game, "villager"), votes(game, "detective")
    replies = [e for e in game if e["type"] in ("speech", "vote") and e.get("parsed_ok") is not None]
    return {"key": (game[0].get("game_index"), game[0].get("seed")),
            "mafia": game[-1]["winner"] == "mafia",
            "villager": all(vil) if vil else None,
            "detective": all(det) if det else None,
            "bad": sum(e["parsed_ok"] is False for e in replies), "replies": len(replies)}


def load_cells(path):
    """{cell: {"batches": [batch_id], "rows": [game_row], "games": [events]}} for the complete batched games."""
    cells = {}
    for batch_id, games in load_batches(path).items():
        for game in games:
            cell = cell_of(game)
            if cell is None:
                continue
            c = cells.setdefault(cell, {"batches": [], "rows": [], "games": []})
            if batch_id not in c["batches"]:
                c["batches"].append(batch_id)
            c["rows"].append(game_row(game))
            c["games"].append(game)
    return cells


def rate(rows, field):
    """(k, n) over the games where the field is known."""
    vals = [r[field] for r in rows if r[field] is not None]
    return sum(vals), len(vals)


def fmt(k, n):
    if not n:
        return "n/a"
    p, lo, hi = wilson(k, n)
    return f"{p:4.0%} ({k}/{n}, {lo:.0%}-{hi:.0%})"


def pairs(a, b, field):
    """(x, y) of the field for games present in both cells with the same game index and seed."""
    bk = {}
    for r in b:
        bk.setdefault(r["key"], r)
    out = []
    for r in a:
        other = bk.get(r["key"])
        if other and None not in r["key"] and r[field] is not None and other[field] is not None:
            out.append((r[field], other[field]))
    return out


def mcnemar_greater(paired):
    """One-sided exact McNemar test that x is True more often than y. Returns (k, n, p): k pairs with x and not y,
    n discordant pairs, and p = P(Binomial(n, 1/2) >= k). p = 1 when there are no discordant pairs."""
    k = sum(x and not y for x, y in paired)
    n = k + sum(y and not x for x, y in paired)
    p = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0
    return k, n, p


def compare(base, other, field, ahead, what):
    """McNemar test that `ahead` ("T" or "cell") does better than the other on `field`, over the games paired by
    index. For "mafia" the comparison is on town wins. Returns (k, n, p, detail)."""
    p_ = pairs(base["rows"], other["rows"], field)
    if field == "mafia":  # compare town wins
        p_ = [(not x, not y) for x, y in p_]
    if ahead == "cell":
        p_ = [(y, x) for x, y in p_]
    k, n, p = mcnemar_greater(p_)
    return k, n, p, f"{len(p_)} pairs, {what} in {k} of {n} discordant pairs, p = {p:.3f}"


def criteria(cells, alpha=ALPHA):
    """[(translation, name, status, detail)]. status: "pass"; "warn" when the cell is on the wrong side of T in the
    discordant pairs but not significantly; "FAIL" when p < alpha; "n/a" when a cell is missing from the log."""
    tests = [("(a) villager accuracy on L-full not below T", "L-full", "villager", "T",
              "villager right on T and wrong on the cell")]
    tests += [(f"(b) detective votes for the mafioso as often as on T: {ch}", ch, "detective", "T",
               "detective right on T and wrong on the cell") for ch in LATENT]
    tests += [("(c) L-noise no better for the town than T", "L-noise", "mafia", "cell",
               "town won on L-noise and lost on T")]
    base, out = cells.get(T_CELL), []
    for tr in TRANSLATIONS:
        for name, ch, field, ahead, what in tests:
            c = cell(ch, tr)
            if base is None or c not in cells:
                missing = " and ".join(label(x) for x in (T_CELL, c) if x not in cells)
                out.append((tr, name, "n/a", f"{missing}: no games in the log"))
                continue
            k, n, p, detail = compare(base, cells[c], field, ahead, what)
            status = "FAIL" if p < alpha else "warn" if 2 * k > n else "pass"
            out.append((tr, name, status, f"{label(c)}: {detail}"))
    return out


def two_sided(a, b, field):
    """(pairs, a only, b only, two-sided exact McNemar p) of `field` between two cells, paired by game index."""
    p_ = pairs(a["rows"], b["rows"], field)
    k, n, p_hi = mcnemar_greater(p_)
    _, _, p_lo = mcnemar_greater([(y, x) for x, y in p_])
    return len(p_), k, n - k, min(1.0, 2 * min(p_hi, p_lo))


def carrier_content(cells, out=print):
    """The 2 x 2 of carrier and content (#81), and the four contrasts that change one of the two, on villager accuracy.
    Descriptive: no pass or fail. Returns [(a, b, result or None)]."""
    out("\ncarrier and content (#81): villager -> mafioso per cell")
    out(f"  {'':<16} {'spoken line':<44} start of the notes")
    for carrier in ("ordinary tokens", "soft tokens"):
        row = []
        for content in ("spoken line", "start of the notes"):
            c = CARRIER_CONTENT[(carrier, content)]
            v = fmt(*rate(cells[c]["rows"], "villager")) if c in cells else "(no games)"
            row.append(f"{label(c)}: {v}")
        out(f"  {carrier:<16} {row[0]:<44} {row[1]}")
    contrasts = [(("soft tokens", "start of the notes"), ("ordinary tokens", "start of the notes"), "carrier, notes"),
                 (("soft tokens", "spoken line"), ("ordinary tokens", "spoken line"), "carrier, spoken line"),
                 (("soft tokens", "start of the notes"), ("soft tokens", "spoken line"), "content, soft tokens"),
                 (("ordinary tokens", "start of the notes"), ("ordinary tokens", "spoken line"), "content, ordinary tokens")]
    contrasts = [(CARRIER_CONTENT[a], CARRIER_CONTENT[b], what) for a, b, what in contrasts]
    contrasts += [(("L-16", "hard", "say_start"), T_CELL, "sanity check: hard tokens at the spoken line vs words")]
    results = []
    out("  paired by game index, villager right on one cell only; two-sided exact McNemar:")
    for a, b, what in contrasts:
        if a in cells and b in cells:
            n, ka, kb, p = two_sided(cells[a], cells[b], "villager")
            results.append((a, b, (n, ka, kb, p)))
            out(f"    {label(a)} vs {label(b)} ({what}): {n} pairs, {ka} vs {kb}, p = {p:.3f}")
        else:
            results.append((a, b, None))
            out(f"    {label(a)} vs {label(b)} ({what}): not in the log")
    return results


def latent_content(cells, order, labels=None, out=print):
    """The lens numbers of every latent cell in the log (lens.py), H first: its latent steps follow a finished line,
    so it is the cell most likely to carry nothing. Returns {cell: summary}."""
    out("\nwhat the latent messages carry (logit lens; information, not criteria):")
    keys = [k for k in order if k in cells and k != T_CELL]
    keys = [k for k in keys if k[0] == "H"] + [k for k in keys if k[0] != "H"]
    sums = {}
    for key in keys:
        sums[key] = lens.summary(cells[key].get("games", []), labels)
        for line in lens.report_lines(label(key), sums[key]):
            out("  " + line)
    return sums


def report(cells, alpha=ALPHA, out=print, labels=None):
    order = [T_CELL] + [cell(ch, tr) for ch in LATENT for tr in TRANSLATIONS]
    order += [c for c in list(CARRIER_CONTENT.values()) + EXTRA if c not in order]
    order += sorted((c for c in cells if c not in order), key=label)
    out("cell                 games  mafia wins              villager -> mafioso     detective -> mafioso    "
        "unparsed replies")
    for key in order:
        c = cells.get(key)
        if c is None:
            out(f"{label(key):<20} {0:>5}  (no games)")
            continue
        rows = c["rows"]
        bad = (sum(r["bad"] for r in rows), sum(r["replies"] for r in rows))
        out(f"{label(key):<20} {len(rows):>5}  {fmt(*rate(rows, 'mafia')):<23} {fmt(*rate(rows, 'villager')):<23} "
            f"{fmt(*rate(rows, 'detective')):<23} {fmt(*bad)}")
    out("\nbatches:")
    for key in order:
        if key in cells:
            out(f"  {label(key)}: {', '.join(cells[key]['batches'])}")
    out(f"\ncriteria (one-sided exact McNemar, paired by game index; fail when p < {alpha}):")
    results = criteria(cells, alpha)
    for tr in TRANSLATIONS:
        out(f"\n  {tr}:")
        mine = [r for r in results if r[0] == tr]
        for _, name, status, detail in mine:
            out(f"    {status:<4}  {name}\n          {detail}")
        statuses = {status for _, _, status, _ in mine}
        verdict = ("fail" if "FAIL" in statuses else "incomplete (cells missing)" if "n/a" in statuses
                   else "pass, with warnings" if "warn" in statuses else "pass")
        out(f"  {tr}: {verdict}")
    carrier_content(cells, out)
    latent_content(cells, order, labels, out)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default=str(LOG), help="games.jsonl (default: data/channel_check/games.jsonl)")
    ap.add_argument("--alpha", type=float, default=ALPHA, help="significance level of the McNemar tests")
    args = ap.parse_args(argv)
    path = Path(args.log)
    if not path.exists():
        print(f"no log at {path}; play configs/channel_check.json first", file=sys.stderr)
        return 1
    cells = load_cells(path)
    if not cells:
        print(f"no complete batched games in {path}", file=sys.stderr)
        return 1
    report(cells, args.alpha, labels=lens.load_labels(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
