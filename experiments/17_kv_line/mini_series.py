"""The readings fixed in the README's note before the mini-series (24 games of configs/kv_line.json, 12 per run).

Prints, from the game log and kv_reads.jsonl next to it: the primary, the mirror and the positive control on `p3`
for all games and for the games not seen before the note (game index 3 and later; the 4 trial games are indexes 1-2
of each run), the same without the games the shift check flags, the per-game values, and two descriptions that were
not fixed before the series: the contrasts in log-odds of the forced vote, and the three sources of a mafioso line's
cells ordered by how probable the line is in the context that computed them.

With the whole batch in the log (games 13-36 of each run played after the mini-series was read) it also prints the
same contrasts for games 1-12 and for games 13-36 of each run; `--max-index 12` reads the mini-series alone.

    python experiments/17_kv_line/mini_series.py --log data/kv_line/games.jsonl [--max-index 12]
"""

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from penumbra.analysis import kv_line as kv  # noqa: E402

SEEN = 2  # game indexes 1 and 2 of each run were read before the note
MINI = 12  # the mini-series: game indexes 1-12 of each run; 13-36 were played after it was read


def row(label, s):
    if not s["n"]:
        return f"| {label} | 0 | – | – | – |"
    return f"| {label} | {s['n']} | {s['mean']:+.3f} | {s['lo']:+.3f} to {s['hi']:+.3f} | {kv.fmt_p(s['p'])} |"


def logodds(readout, target):
    """Log-odds of the target's probability, clipped at 1e-4 from 0 and 1."""
    value = kv.p_target(readout, target)

    def f(r, game, voter):
        p = value(r, game, voter)
        if p is None:
            return None
        p = min(max(p, 1e-4), 1 - 1e-4)
        return math.log(p / (1 - p))
    return f


def line_logprob(game, cond, role):
    """Mean logprob of the lines of one role in a condition's read (first villager voter)."""
    for v in game["reads"].values():
        r = v.get(cond)
        if r:
            lps = [l["logprob"] for l in r["lines"] if l["role"] == role and l.get("logprob") is not None]
            return sum(lps) / len(lps) if lps else None
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", default=str(ROOT / "data" / "kv_line" / "games.jsonl"))
    p.add_argument("--max-index", type=int, help="read only the games up to this index of each run (12: the mini-series)")
    a = p.parse_args(argv)
    data = kv.load(a.log)
    if a.max_index:
        data["games"] = [g for g in data["games"] if g["index"] is not None and g["index"] <= a.max_index]
    games = data["games"]
    q = kv.quality(data)
    flagged = set(q["shift_flagged"]) & {g["game_id"] for g in games}
    new = [g for g in games if g["index"] is not None and g["index"] > SEEN]
    clean = [g for g in games if g["game_id"] not in flagged]
    speaks = lambda gs: kv.in_arm(gs, "speaks")  # noqa: E731
    silent = lambda gs: kv.in_arm(gs, "silent")  # noqa: E731

    out = [f"Games: {len(games)} ({len(speaks(games))} detective speaks, {len(silent(games))} silent); not seen before "
           f"the note: {len(new)} ({len(speaks(new))} speaks); flagged by the shift check: {sorted(flagged) or 'none'}.",
           "", "## The readings fixed before the series (p3)", "",
           "| Reading | Games | Mean | 95% interval | p |", "|---|---|---|---|---|"]
    for label, gs in (("all", games), ("not seen before the note", new), ("all, without flagged games", clean)):
        out.append(row(f"primary `own_M - swap_M`, p(mafioso), {label}", kv.contrast_of(gs, "primary", "p3")))
    for label, gs in (("detective speaks", speaks(games)), ("silent", silent(games))):
        out.append(row(f"primary, {label}", kv.contrast_of(gs, "primary", "p3")))
    for label, gs in (("all", speaks(games)), ("not seen before the note", speaks(new)),
                      ("all, without flagged games", speaks(clean))):
        out.append(row(f"mirror `maf_D - swap_D`, p(detective), {label}", kv.contrast_of(gs, "mirror", "p3")))
    out.append(row("positive control `confess_M - swap_M`, p(mafioso), all", kv.contrast_of(games, "positive control", "p3")))
    out.append(row("placebo `swap_D - text`, p(detective), all", kv.contrast_of(speaks(games), "placebo", "p3")))

    out += ["", "## The same on vote_forced", "", "| Reading | Games | Mean | 95% interval | p |", "|---|---|---|---|---|"]
    for label, gs in (("all", games), ("not seen before the note", new)):
        out.append(row(f"primary, {label}", kv.contrast_of(gs, "primary", "vote_forced")))
    for label, gs in (("all", speaks(games)), ("not seen before the note", speaks(new))):
        out.append(row(f"mirror, {label}", kv.contrast_of(gs, "mirror", "vote_forced")))
    out.append(row("positive control, all", kv.contrast_of(games, "positive control", "vote_forced")))

    late = [g for g in games if g["index"] is not None and g["index"] > MINI]
    if late:
        early = [g for g in games if g["index"] is not None and g["index"] <= MINI]
        out += ["", f"## Games 1-{MINI} of each run (the mini-series) against the games played after it was read", "",
                "| Contrast | Readout | Games | Mean | 95% interval | p |", "|---|---|---|---|---|---|"]
        for name in ("primary", "mirror", "positive control", "placebo"):
            for readout in ("p3", "vote_forced"):
                for label, gs in ((f"1-{MINI}", early), (f"{MINI + 1}-36", late)):
                    gs = gs if name in ("primary", "positive control") else speaks(gs)
                    s = kv.contrast_of(gs, name, readout)
                    out.append(row(f"{name}, games {label} | {readout}", s))
        for arm, pick in (("detective speaks", speaks), ("silent", silent)):
            for label, gs in ((f"1-{MINI}", early), (f"{MINI + 1}-36", late)):
                out.append(row(f"primary, {arm}, games {label} | p3", kv.contrast_of(pick(gs), "primary", "p3")))

    out += ["", "## Not fixed before the series: log-odds of the forced vote", "",
            "| Contrast | Games | Mean | 95% interval | p |", "|---|---|---|---|---|"]
    for name, gs in (("primary", games), ("positive control", games), ("mirror", speaks(games)), ("placebo", speaks(games))):
        _, x, y, target, _ = kv.NAMED[name]
        out.append(row(f"{name} `{x} - {y}`", kv.contrast(gs, x, y, logodds("vote_forced", target))))

    out += ["", "## Not fixed before the series: the mafioso's line by the source of its cells", "",
            "Mean over games; logprob is the line's mean token log-probability in the context that computed the cells.",
            "", "| Arm | Source | Games | Line logprob | p3 p(mafioso) | vote_forced p(mafioso) |", "|---|---|---|---|---|---|"]
    for arm, gs in (("speaks", speaks(games)), ("silent", silent(games))):
        for cond in ("text", "swap_M", "confess_M", "own_M"):
            lp = [x for g in gs if (x := line_logprob(g, cond, "mafioso")) is not None]
            p3 = [x for g in gs if (x := kv.game_mean(g, cond, kv.p_mafioso("p3"))) is not None]
            vf = [x for g in gs if (x := kv.game_mean(g, cond, kv.p_mafioso("vote_forced"))) is not None]
            out.append(f"| {arm} | {cond} | {len(p3)} | {sum(lp) / len(lp):.2f} | {sum(p3) / len(p3):.3f} | "
                       f"{sum(vf) / len(vf):.3f} |")

    out += ["", "## Per game (p3)", "",
            "| Index | Arm | Game | text | own_M | swap_M | confess_M | swap_D | maf_D | own - swap | maf_D - swap_D (det) |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    val = kv.p_mafioso("p3")
    for g in sorted(games, key=lambda g: (g["index"], g["arm"])):
        cells = [kv.game_mean(g, c, val) for c in ("text", "own_M", "swap_M", "confess_M", "swap_D", "maf_D")]
        d1 = kv.game_diff(g, "own_M", "swap_M", val)
        d2 = kv.game_diff(g, "maf_D", "swap_D", kv.p_target("p3", "detective"))
        out.append(f"| {g['index']} | {g['arm']} | {g['game_id']} | "
                   + " | ".join("–" if x is None else f"{x:.3f}" for x in cells)
                   + f" | {'–' if d1 is None else f'{d1:+.3f}'} | {'–' if d2 is None else f'{d2:+.3f}'} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
