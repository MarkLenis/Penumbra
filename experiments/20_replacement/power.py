"""Power and cost of the replacement reads (README.md), before any game: what the planned games can show, what they cost.

    python experiments/20_replacement/power.py [--config configs/replace_reads.json]

Prints:

  1. for a paired contrast of the verdict (A = own - mafioso_other, B = own - villager_other, the control confess -
     own) on vote_forced p(mafioso): the 95% half-width, the smallest effect shown with 80% power, the chance that the
     interval excludes 0 (a use shown) and that it lies inside -0.05..+0.05 (NOT USED needs both A and B inside; with
     a positive correlation through `own`, the chance of both is at least the product of the two, Sidak's
     inequality), for standard deviations of the per-game difference of 0.10 to 0.25 and several numbers of games.
     The SD is unknown before the run. The KV-line pilot measured, on the same model, prompt and arm (detective
     silent, 36 games), 0.16 to 0.18 for own_M - swap_M and confess_M - swap_M and 0.24 for own_M - text
     (data/kv_line/kv_reads.jsonl; README.md, "Power");
  2. the cost: the games (seconds per game measured on the pilot's L-16 soft @say_start silent runs) plus the reads,
     from token counts and the rates measured on the A100 with the 32B for experiment 17, in A100 hours and Colab
     units.

Normal approximations throughout (a t quantile at 71 degrees of freedom is 2% wider). Nothing is simulated or read
from a log; the same command prints the same numbers.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Z, Z80 = 1.959964, 0.841621
MARGIN = 0.05
SDS = (0.10, 0.15, 0.20, 0.25)
GAMES = (36, 54, 72, 108)
EFFECTS = (0.0, 0.05, 0.10, 0.20)

# ---- cost --------------------------------------------------------------------------------------------------------
SECONDS_GAME = 25.0   # mean wall seconds of the 54 L-16 soft @say_start silent games (pilot 25.0, checkpoint 24.6)
PREFILL = 1053.0      # tokens per second, the A100 with the 32B (experiment 17, a 1,400-token prompt)
STEP = 0.0258         # seconds per single-token decode, the same
CALL = STEP           # assumed fixed cost of one decode call of a short piece
CONDITIONS = 7        # own confess zeros none noise villager_other mafioso_other; one villager voter per game
PROMPT = 960          # tokens of the villager's vote prompt (the mean in those games), decoded once per condition
VOTE_TAIL = 45        # the voting section, the chat suffix and "VOTE:", one call (forced) and again before the reply
P3 = 150              # the belief question in place of the voting section, one call per order of the options, 2 orders
VOTE_REPLY = 120 + 12  # sampled vote reply: notes budget + vote budget (an upper bound)
OVERHEAD = 0.3        # seconds per condition: Python, the donor vectors, the forks (assumed)
UNITS = (12.5, 6.0)   # Colab units per A100 hour: both measured in this project, neither well


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def shown(effect, se):
    return phi(effect / se - Z) + phi(-effect / se - Z)


def inside(effect, se, margin=MARGIN):
    h = Z * se
    if h >= margin:
        return 0.0
    return max(0.0, phi((margin - h - effect) / se) - phi((-margin + h - effect) / se))


def power_table():
    lines = ["| SD | Games | 95% half-width | Smallest effect at 80% power | Interval excludes 0 if the effect is "
             + " / ".join(f"{e:.2f}" for e in EFFECTS) + " | Inside +-0.05 if the effect is 0 / 0.025 | Both A and B "
             "inside if both are 0 (at least) |", "|---|---|---|---|---|---|---|"]
    for sd in SDS:
        for n in GAMES:
            se = sd / math.sqrt(n)
            ins = inside(0.0, se)
            lines.append(f"| {sd:.2f} | {n} | +-{Z * se:.3f} | {(Z + Z80) * se:.3f} | "
                         + " / ".join(f"{shown(e, se):.0%}" for e in EFFECTS)
                         + f" | {ins:.0%} / {inside(0.025, se):.0%} | {ins * ins:.0%} |")
    return "\n".join(lines)


def cost(n):
    per_condition = (PROMPT / PREFILL + CALL) + 2 * (VOTE_TAIL / PREFILL + CALL) + 2 * (P3 / PREFILL + CALL) \
        + VOTE_REPLY * STEP + OVERHEAD
    reads = CONDITIONS * per_condition
    lines = [f"Per condition: the prompt {PROMPT / PREFILL + CALL:.2f} s, the forced vote and the reply's tail "
             f"{2 * (VOTE_TAIL / PREFILL + CALL):.2f} s, P3 in two orders {2 * (P3 / PREFILL + CALL):.2f} s, the sampled "
             f"vote up to {VOTE_REPLY} tokens {VOTE_REPLY * STEP:.2f} s, overhead {OVERHEAD:.2f} s: "
             f"{per_condition:.1f} s; {CONDITIONS} conditions: {reads:.1f} s a game beyond the game's {SECONDS_GAME:.0f} s.",
             "", "| Rates | Seconds per game | Games | A100 hours | Units at 12.5 / h | Units at 6 / h |",
             "|---|---|---|---|---|---|"]
    for label, k in (("as measured", 1.0), ("half as fast", 2.0)):
        s = k * (SECONDS_GAME + reads)
        for games in sorted({36, n}):
            h = games * s / 3600
            lines.append(f"| {label} | {s:.0f} | {games} | {h:.2f} | {h * UNITS[0]:.0f} | {h * UNITS[1]:.0f} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "replace_reads.json")
    args = ap.parse_args(argv)
    n = sum(r["n"] for r in json.loads(args.config.read_text(encoding="utf-8"))["runs"])
    print(f"Replacement reads: {n} games planned ({args.config.name}).\n")
    print("## Power (a paired contrast on vote_forced p(mafioso))\n")
    print(power_table())
    print("\n## Cost (estimates from measured rates; the session start and the model download are not included)\n")
    print(cost(n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
