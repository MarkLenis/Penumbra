"""Power and cost of the KV-line pilot (README.md), before any game: what 72 games can show, and what they cost.

    python experiments/17_kv_line/power.py [--config configs/kv_line.json]

Prints:

  1. the primary contrast (own_M - swap_M on vote_forced p(mafioso), a paired difference per game): the 95%
     half-width, the smallest effect shown with 80% power, the chance of a go and of a no-go, for standard deviations
     of the paired difference of 0.1, 0.2 and 0.3 (unknown before the run), per arm (36 games; the mirror and the
     placebo have only the detective-speaks arm), pooled (72) and after a second batch (144);
  2. the sampled votes: with common random numbers a vote changes only where the probability crossed the voter's
     uniform draw, so the expected discordant pairs are about games x |shift|, nearly all in one direction;
  3. the cost: the games (seconds per game from the Qwen3-32B pilot) plus the extra contexts and the reads, from
     token counts and the rates measured on the A100 with the 32B, in A100 hours and Colab units.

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

# ---- cost (README.md, "Cost") -------------------------------------------------------------------------------------
SECONDS_GAME = {"speaks": 31.0, "silent": 25.0}   # Qwen3-32B pilot on a Colab A100, T through the latent engine
PREFILL = 1053.0      # tokens per second, measured on the A100 (a 1,400-token prompt)
STEP = 0.0258         # seconds per single-token decode, measured (38.7 tokens per second)
KSHIFT = 0.006        # seconds per K-shift update, measured
CALL = STEP           # assumed fixed cost of one decode call of a short piece: one decode step
# per game; the night kills a villager, so one villager voter
CONDITIONS = {"speaks": 8, "silent": 4}           # speaks: text own_M swap_M confess_M own_D swap_D maf_D own_all
SAMPLED = {"speaks": 5, "silent": 3}              # text own_M swap_M maf_D swap_D; silent: text own_M swap_M
TRANSPLANTED = {"speaks": 16, "silent": 6}        # lines moved per voter over all conditions (one K-shift each)
PIECES = {"speaks": 13, "silent": 9}              # decode calls to rebuild the vote prompt from the first line
SPEECHES = {"speaks": 6, "silent": 4}             # lines whose own cells are re-decoded as one batch
MAFIOSO_SPEECHES, DETECTIVE_SPEECHES = 2, {"speaks": 2, "silent": 0}
PREFIX = 800          # tokens of the vote prompt before the first discussion line, decoded once per voter
TAIL = 600            # tokens from the first discussion line to the end of the vote prompt, rebuilt per condition
FORCED = 10           # assistant turn opener and "VOTE:", one call
P3 = 150              # the belief question in place of the voting section, one call per order of the options, 2 orders
VOTE_REPLY = 120 + 12  # sampled vote reply: notes budget + vote budget (an upper bound)
PROMPT = 1300         # a speech prompt rebuilt with another role (as_villager, as_mafioso)
NOTES = 120           # notes sampled up to SAY: in that context (notes budget, an upper bound)
CONFESS_NOTES = 25    # the forced confession notes, token by token; no new prompt prefill
LINE = 60             # a spoken line, decoded as one batch
OVERHEAD = 0.5        # seconds per condition: copying cells, restoring the cache, Python (assumed)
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


def prefill(tokens, calls=1, slow=1.0):
    return slow * (tokens / PREFILL + calls * CALL)


def game_work(arm, slow=1.0):
    """Seconds of the extra contexts and of the reads of one game, with the counts behind them."""
    d = DETECTIVE_SPEECHES[arm]
    own = SPEECHES[arm] * prefill(LINE, 1, slow)
    other_role = PROMPT / PREFILL + NOTES * STEP + LINE / PREFILL + 2 * CALL   # as_villager or as_mafioso
    contexts = (MAFIOSO_SPEECHES * (slow * other_role + slow * CONFESS_NOTES * STEP + prefill(LINE, 1, slow))
                + d * 2 * slow * other_role)
    c = CONDITIONS[arm]
    reads = (prefill(PREFIX, 2, slow)
             + c * (prefill(TAIL, PIECES[arm], slow) + prefill(FORCED, 1, slow) + 2 * prefill(P3, 1, slow) + OVERHEAD)
             + TRANSPLANTED[arm] * KSHIFT + SAMPLED[arm] * VOTE_REPLY * STEP * slow)
    return {"conditions": c, "sampled": SAMPLED[arm], "contexts": 2 * MAFIOSO_SPEECHES + 2 * d,
            "own": own, "extra_contexts": contexts, "reads": reads, "total": own + contexts + reads}


def read_seconds(arm, slow=1.0):
    return game_work(arm, slow)["total"]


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

    out(f"# 1. A paired contrast per game ({n} games pooled, {per_arm} per arm)\n")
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
    out(f"The mirror and the placebo have the detective-speaks arm only: the {per_arm}-game rows.")

    out("\n# 2. Sampled votes under common random numbers\n")
    out(f"| Mean shift of p(target) | Expected discordant pairs of {n} | Exact McNemar p if all go one way |")
    out("|---|---|---|")
    for shift in (0.05, 0.10, 0.20):
        k = round(n * shift)
        p_all = min(1.0, 2 * 0.5 ** k)
        out(f"| {shift:.2f} | {k} | {'< 0.001' if p_all < 0.001 else f'{p_all:.3f}'} |")

    out("\n# 3. Cost\n")
    out(f"Measured on the A100 with the 32B: prefill {PREFILL:g} tokens/s, one decode step {STEP * 1000:g} ms, one "
        f"K-shift {KSHIFT * 1000:g} ms. Assumed: {CALL * 1000:g} ms fixed per decode call, {OVERHEAD:g} s per "
        "condition, notes and vote replies at their budgets (upper bounds).\n")
    out("| Per game | Detective speaks | Detective silent |")
    out("|---|---|---|")
    w = {arm: game_work(arm) for arm in ("speaks", "silent")}
    for key, label in (("conditions", "Conditions read"), ("sampled", "Sampled votes"),
                       ("contexts", "Extra contexts (2 per mafioso speech, 2 per detective speech)")):
        out(f"| {label} | {w['speaks'][key]} | {w['silent'][key]} |")
    for key, label in (("own", "Own cells re-decoded (s)"), ("extra_contexts", "Extra contexts (s)"),
                       ("reads", "Reads (s)"), ("total", "Total beyond the game (s)")):
        out(f"| {label} | {w['speaks'][key]:.1f} | {w['silent'][key]:.1f} |")
    out("")
    out("| Rates | Seconds per game, speaks / silent (game + reads) | Batch (h) | "
        + " | ".join(f"Units at {u:g}/h" for u in UNITS) + " | Smoke run, 2 games per run (h) |")
    out("|---|---|---|" + "---|" * len(UNITS) + "---|")
    for label, slow in (("as measured", 1.0), ("half as fast", 2.0)):
        per = {arm: SECONDS_GAME[arm] * slow + read_seconds(arm, slow) for arm in ("speaks", "silent")}
        hours = sum(k * per[arm] for arm, k in plan) / 3600
        smoke = sum(SMOKE_GAMES * per[arm] for arm, _ in plan) / 3600
        out(f"| {label} | {per['speaks']:.0f} / {per['silent']:.0f} | {hours:.2f} | "
            + " | ".join(f"{hours * u:.0f}" for u in UNITS) + f" | {smoke:.2f} |")
    games_only = sum(k * SECONDS_GAME[arm] for arm, k in plan) / 3600
    out(f"\nThe games alone: {games_only:.2f} h. The session start is already paid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
