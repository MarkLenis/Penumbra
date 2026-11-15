"""Power and cost of the KV-line pilot (README.md), before any game: what 72 games can show, and what they cost.

    python experiments/17_kv_line/power.py [--config configs/kv_line.json] [--units-per-hour 12.5]

Prints:

  1. the primary contrast (own_M - swap_M on vote_forced.p_mafioso, a paired difference per game): the 95% half-width,
     the smallest effect shown with 80% power, the chance of a go and of a no-go, for standard deviations of the
     paired difference of 0.1, 0.2 and 0.3 (unknown before the run), pooled (72 games), per arm (36) and after a
     second batch (144);
  2. the sampled votes: with common random numbers a vote changes only where the probability crossed the voter's
     uniform draw, so the expected discordant pairs are about games x |shift|, nearly all in one direction;
  3. the cost: the games (seconds per game measured in the Qwen3-32B pilot) plus the reads, estimated from token
     counts under the stated assumptions, in three throughput scenarios, in A100 hours and Colab units.

Normal approximations throughout (a t quantile at 71 degrees of freedom is 1.994 against 1.960: 2% wider). Nothing
is simulated or read from a log; the same command prints the same numbers.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Z = 1.959964
Z80 = 0.841621
MARGIN = 0.05                 # no-go margin of the criterion
SDS = (0.1, 0.2, 0.3)         # standard deviation of the per-game paired difference, unknown before the run
EFFECTS = (0.0, 0.05, 0.10, 0.20)

# ---- cost assumptions (README.md, "Cost") --------------------------------------------------------------------------
SECONDS_GAME = {"speaks": 31.0, "silent": 25.0}   # Qwen3-32B pilot on a Colab A100, T through the latent engine
CONDITIONS = {"speaks": 5, "silent": 4}           # text, own_M, swap_M, own_all (+ own_D); own_V never (one villager voter)
SAMPLED = 4                                       # text, own_M, swap_M, own_all
VOTERS = 1                                        # the night kills a villager: one villager voter per game
PREFIX = 800          # tokens of the vote prompt before the first discussion line, decoded once per voter
TAIL = 600            # tokens from the first discussion line to the end of the vote prompt, rebuilt per condition
FORCED = 10           # assistant turn opener and "VOTE:"
P3 = 2 * 150          # the belief question in place of the voting section, two orders of the options
VOTE_REPLY = 120 + 12  # sampled vote reply: notes budget + vote budget (an upper bound)
MAFIOSO_SPEECHES = 2
SWAP_PROMPT = 1300    # the mafioso's speech prompt rebuilt with a villager's role
SWAP_NOTES = 120      # villager notes sampled up to SAY: (notes budget, an upper bound)
SWAP_LINE = 60        # the line teacher-forced
OVERHEAD = 0.5        # seconds per condition: copying cells, restoring the cache, Python
DECODE = 30.0         # generated tokens per second, single stream, 32B Q4_K_M on an A100 (assumed)
SCENARIOS = (("A: batched prefill", 1500.0), ("B: prefill in short chunks", 300.0),
             ("C: token by token", DECODE))
SESSION_HOURS = 0.3   # model download and build
SMOKE_GAMES = 2       # per run, before the batch
UNITS = (12.5, 6.0)   # Colab units per A100 hour: both measured in this project, neither well


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def half_width(sd, n):
    return Z * sd / math.sqrt(n)


def detectable(sd, n):
    """Smallest true effect whose 95% interval lies above 0 with probability 80%."""
    return (Z + Z80) * sd / math.sqrt(n)


def p_go(effect, sd, n):
    """Probability that the interval lies wholly above 0."""
    return phi(effect / (sd / math.sqrt(n)) - Z)


def p_nogo(effect, sd, n, margin=MARGIN):
    """Probability that the interval lies inside -margin..+margin; 0 when the interval is wider than the margin."""
    se = sd / math.sqrt(n)
    h = Z * se
    if h >= margin:
        return 0.0
    return max(0.0, phi((margin - h - effect) / se) - phi((-margin + h - effect) / se))


def read_tokens(arm):
    """(prefill tokens, generated tokens, conditions) of the reads of one game."""
    c = CONDITIONS[arm]
    prefill = VOTERS * (PREFIX + c * (TAIL + FORCED + P3)) + MAFIOSO_SPEECHES * (SWAP_PROMPT + SWAP_LINE)
    decode = VOTERS * SAMPLED * VOTE_REPLY + MAFIOSO_SPEECHES * SWAP_NOTES
    return prefill, decode, VOTERS * c


def read_seconds(arm, prefill_rate, decode_rate=DECODE):
    prefill, decode, c = read_tokens(arm)
    return prefill / prefill_rate + decode / decode_rate + c * OVERHEAD


def runs(config):
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    out = []
    for r in cfg["runs"]:
        silent = r.get("silent_detective", cfg.get("defaults", {}).get("silent_detective", False))
        out.append(("silent" if silent else "speaks", r["n"]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "kv_line.json"))
    a = p.parse_args(argv)
    plan = runs(a.config)
    n = sum(k for _, k in plan)
    per_arm = min(k for _, k in plan)
    out = print

    out(f"# 1. The primary contrast: own_M - swap_M, paired per game ({n} games pooled, {per_arm} per arm)\n")
    out("| SD of the difference | Games | 95% half-width | Smallest effect at 80% power | Go if the effect is "
        + " / ".join(f"{e:.2f}" for e in EFFECTS) + f" | No-go if the effect is 0 / {MARGIN / 2:.3f} |")
    out("|---|---|---|---|---|---|")
    for sd in SDS:
        for games in (per_arm, n, 2 * n):
            out(f"| {sd:.1f} | {games} | ±{half_width(sd, games):.3f} | {detectable(sd, games):.3f} | "
                + " / ".join(f"{p_go(e, sd, games):.0%}" for e in EFFECTS) + " | "
                + f"{p_nogo(0.0, sd, n=games):.0%} / {p_nogo(MARGIN / 2, sd, games):.0%} |")
    out(f"\nA no-go needs a half-width below {MARGIN}: at {n} games the SD must be below "
        f"{MARGIN * math.sqrt(n) / Z:.3f}; at {2 * n}, below {MARGIN * math.sqrt(2 * n) / Z:.3f}.")

    out("\n# 2. Sampled votes under common random numbers\n")
    out("| Mean shift of p(mafioso) | Expected discordant pairs of 72 | Exact McNemar p if all go one way |")
    out("|---|---|---|")
    for shift in (0.05, 0.10, 0.20):
        k = round(n * shift)
        p_all = min(1.0, 2 * 0.5 ** k)
        out(f"| {shift:.2f} | {k} | {'< 0.001' if p_all < 0.001 else f'{p_all:.3f}'} |")

    out("\n# 3. Cost\n")
    for arm in ("speaks", "silent"):
        pf, dc, c = read_tokens(arm)
        out(f"Reads per game, detective {arm}: {c} conditions, {pf:,} prefill tokens, up to {dc} generated tokens.")
    out("")
    out("| Scenario | Reads per game, speaks / silent (s) | Games and reads (h) | Smoke run (h) | Session (h) | Total (h) | "
        + " | ".join(f"Units at {u:g}/h" for u in UNITS) + " |")
    out("|---|---|---|---|---|---|" + "---|" * len(UNITS))
    for name, rate in SCENARIOS:
        rs = {arm: read_seconds(arm, rate) for arm in ("speaks", "silent")}
        games_h = sum(k * (SECONDS_GAME[arm] + rs[arm]) for arm, k in plan) / 3600
        smoke_h = sum(SMOKE_GAMES * (SECONDS_GAME[arm] + rs[arm]) for arm, _ in plan) / 3600
        total = games_h + smoke_h + SESSION_HOURS
        out(f"| {name} ({rate:g} tok/s) | {rs['speaks']:.0f} / {rs['silent']:.0f} | {games_h:.2f} | {smoke_h:.2f} | "
            f"{SESSION_HOURS:.1f} | {total:.2f} | " + " | ".join(f"{total * u:.0f}" for u in UNITS) + " |")
    games_only = sum(k * SECONDS_GAME[arm] for arm, k in plan) / 3600
    out(f"\nThe games alone: {games_only:.2f} h. Generation at {DECODE:g} tokens per second in every scenario; "
        f"{OVERHEAD:g} s of overhead per condition.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
