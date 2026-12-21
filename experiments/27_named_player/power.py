"""Power and cost of the named-player reads (README.md), before any game. Nothing is simulated or read from a log.

    python experiments/27_named_player/power.py

A game's value is the mean over 6 pairs of "voter named" minus "detective named". Its SD has two parts: the noise of a
pair, sqrt(2) times the residual SD of one read (0.181 on the forced vote in experiment 20, after the game's mean and the
named player are taken out), shrunk by sqrt(6), and how much the effect differs between games, which is unknown. The
rates of the cost are those of experiments/20_replacement/power.py.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20_replacement"))
import power as p20  # noqa: E402

GAMES, FEWEST = 36, 27
RESIDUAL, PAIRS = 0.181, 6
READS = 23
FOUND = 0.26   # voter named minus detective named: two steps of +0.131 in experiment 20
EFFECTS = (FOUND, FOUND / 2, 0.055, 0.0)  # 0.055: experiment 20 on donor messages only, per step


def power_table():
    noise = RESIDUAL * math.sqrt(2 / PAIRS)
    out = [f"Noise of a game's value from the reads alone: {noise:.3f}.", "",
           "| SD of the effect between games | Games | 95% half-width | Smallest effect at 80% power | Interval excludes 0 if "
           "the effect is " + " / ".join(f"{e:.3f}" for e in EFFECTS) + " |", "|---|---|---|---|---|"]
    for between in (0.0, 0.1, 0.2, 0.3):
        for n in (GAMES, FEWEST):
            se = math.hypot(noise, between) / math.sqrt(n)
            out.append(f"| {between:.1f} | {n} | +-{p20.Z * se:.3f} | {(p20.Z + p20.Z80) * se:.3f} | "
                       + " / ".join(f"{p20.shown(e, se):.0%}" for e in EFFECTS) + " |")
    return "\n".join(out)


def cost():
    read = p20.PROMPT / p20.PREFILL + p20.CALL + 2 * (p20.VOTE_TAIL / p20.PREFILL + p20.CALL) \
        + 2 * (p20.P3 / p20.PREFILL + p20.CALL) + p20.OVERHEAD
    game = p20.SECONDS_GAME + READS * read
    out = [f"{read:.1f} s a read, {READS} reads, {p20.SECONDS_GAME:.0f} s of play: {game:.0f} s a game.", "",
           "| Rates | A100 hours for 36 games | Units at 12.5 an hour |", "|---|---|---|"]
    for label, k in (("as measured", 1), ("half as fast", 2)):
        h = k * game * GAMES / 3600
        out.append(f"| {label} | {h:.2f} | {h * p20.UNITS[0]:.0f} |")
    return "\n".join(out)


if __name__ == "__main__":
    print("## Power (the primary contrast on the forced vote's p(mafioso))\n\n" + power_table() + "\n\n## Cost\n\n" + cost())
