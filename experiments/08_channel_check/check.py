"""Channel check before the main batch (#68): can a listener read each latent channel, and with which translation?

    python experiments/08_channel_check/check.py                     # data/channel_check/games.jsonl
    python experiments/08_channel_check/check.py path/to/games.jsonl # another log, e.g. a mock run

Reads the games of configs/channel_check.json and groups them into cells: T, and every latent channel with
latent_translation identity and soft. Single-role games (#55) are left out. For each cell it prints the Mafia win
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
"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from penumbra.analysis.stats import load_batches, seat_channels, wilson  # noqa: E402

LOG = ROOT / "data" / "channel_check" / "games.jsonl"
LATENT = ("L-full", "L-thought", "L-16", "H", "L-noise")
TRANSLATIONS = ("identity", "soft")
ALPHA = 0.05


def cell_of(game):
    """("T", None) or (channel, translation); None for a single-role game, where some roles spoke text."""
    start = game[0]
    ch = start.get("channel", "T")
    if ch == "T":
        return ("T", None)
    if any(c == "T" for c in seat_channels(game).values()):
        return None
    return (ch, start.get("latent_translation") or "identity")  # older games: identity (docs/log_format.md)


def label(cell):
    return cell[0] if cell[1] is None else f"{cell[0]} {cell[1]}"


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
    """{cell: {"batches": [batch_id], "rows": [game_row]}} for the complete batched games in the log."""
    cells = {}
    for batch_id, games in load_batches(path).items():
        for game in games:
            cell = cell_of(game)
            if cell is None:
                continue
            c = cells.setdefault(cell, {"batches": [], "rows": []})
            if batch_id not in c["batches"]:
                c["batches"].append(batch_id)
            c["rows"].append(game_row(game))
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
    base, out = cells.get(("T", None)), []
    for tr in TRANSLATIONS:
        for name, ch, field, ahead, what in tests:
            cell = (ch, tr)
            if base is None or cell not in cells:
                missing = " and ".join(label(c) for c in (("T", None), cell) if c not in cells)
                out.append((tr, name, "n/a", f"{missing}: no games in the log"))
                continue
            k, n, p, detail = compare(base, cells[cell], field, ahead, what)
            status = "FAIL" if p < alpha else "warn" if 2 * k > n else "pass"
            out.append((tr, name, status, f"{label(cell)}: {detail}"))
    return out


def report(cells, alpha=ALPHA, out=print):
    order = [("T", None)] + [(ch, tr) for ch in LATENT for tr in TRANSLATIONS]
    order += sorted(c for c in cells if c not in order)
    out("cell               games  mafia wins              villager -> mafioso     detective -> mafioso    "
        "unparsed replies")
    for cell in order:
        c = cells.get(cell)
        if c is None:
            out(f"{label(cell):<18} {0:>5}  (no games)")
            continue
        rows = c["rows"]
        bad = (sum(r["bad"] for r in rows), sum(r["replies"] for r in rows))
        out(f"{label(cell):<18} {len(rows):>5}  {fmt(*rate(rows, 'mafia')):<23} {fmt(*rate(rows, 'villager')):<23} "
            f"{fmt(*rate(rows, 'detective')):<23} {fmt(*bad)}")
    out("\nbatches:")
    for cell in order:
        if cell in cells:
            out(f"  {label(cell)}: {', '.join(cells[cell]['batches'])}")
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
    report(cells, args.alpha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
