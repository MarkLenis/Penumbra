"""Power and cost of the main batch (#17 phase one, #5), from the Qwen3-32B pilot (#83) and its silent runs (#71).

    python experiments/15_main_plan/power.py [--config configs/main.json] [--pilot data/pilot_32b/games.jsonl]
                                             [--silent data/pilot_32b_silent/games.jsonl] [--units-per-hour 12.5]

Prints, for the runs of the config:

  1. the pilot's cells: the villager's votes for the mafioso, Mafia wins and seconds per game, from the pilot log;
  2. every paired comparison of the plan (README.md, "Comparisons"): the pilot's discordant pairs, the power of the
     exact two-sided McNemar test at the planned number of pairs if the pilot's gap is the true one, and the
     smallest gap that the test finds with 80% power;
     and for the run with replacement reads (K2's second condition) what the two differences on the villager's
     p(mafioso) can show, from their spread in experiment 20's 36 games (data/replacement);
  3. the probe criterion: the half-width of the 95% interval of "vectors minus words" (AUROC) at the planned number
     of games, scaled from the pilot's intervals (experiments/14_role_probe/logs/report.md), and what it can show;
  4. the cost: games, GPU hours and Colab units per run, the judge's messages and the disk.

The silent pilot's log is not in the repository (Hugging Face, PenumbraAdvAI/Penumbra, folder pilot_32b_silent). With
--silent the counts come from it; without, from SILENT_PILOT below, copied from experiments/13_pilot_32b/README.md.
Everything is computed, nothing simulated: the same command prints the same numbers.
"""
import argparse
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from penumbra import batch  # noqa: E402
from penumbra.analysis import replacement, stats  # noqa: E402

ALPHA = 0.05
POWER = 0.80
Z = 1.959964
PILOT_GAMES = 30
PROBE_REPORT = ROOT / "experiments" / "14_role_probe" / "logs" / "report.md"
PROBE_MARGIN = 0.05      # AUROC: "no more than the words" when the interval's upper end is below it
VOTE_MARGIN = 0.15       # villager accuracy: "no leak to the listener" when the upper end is below it
READ_MARGIN = 0.05       # p(mafioso): "no leak to the listener" when both read differences' upper ends are below it
REPLACEMENT_LOG = ROOT / "data" / "replacement" / "games.jsonl"
ROLE_CONTRASTS = (("own", "villager_other"), ("mafioso_other", "villager_other"))  # K2's second condition
READ_SECONDS = 26        # per game with replace_reads: experiments/20_replacement/README.md, "Cost, measured"
UNITS_PER_HOUR = 12.5    # Colab A100: the pilot's 3.6 h cost 40-50 units; the model selection measured about 6
JUDGE_SECONDS = 1.0      # per judged message, two option orders; not measured, an assumption
SESSION_HOURS = 0.35     # per Colab session: model download, check, smoke run of 2 games per run
MB_PER_GAME = 3.3        # the pilot's latents: about 0.7 GB for 210 games
# experiments/13_pilot_32b/README.md, "Silent-detective runs": villager votes for the mafioso of 30, the discordant
# pairs against T-silent (cell right and T wrong : T right and cell wrong), and about 25 s a game
SILENT_PILOT = {"T": (12, None), "L-16": (16, (8, 4)), "H": (10, (5, 7))}
SILENT_SECONDS = 25.0


# ---------------------------------------------------------------------------------------------- statistics

def log_pmf(k, n, p):
    if p <= 0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log(1 - p))


def upper_tail(k, n, p):
    """P(Binomial(n, p) >= k)."""
    return sum(math.exp(log_pmf(i, n, p)) for i in range(max(k, 0), n + 1)) if k <= n else 0.0


def critical(m, alpha=ALPHA):
    """The smallest k of m discordant pairs at which the exact two-sided McNemar test rejects; m + 1 when none."""
    for k in range((m + 1) // 2, m + 1):
        if min(1.0, 2 * upper_tail(k, m, 0.5)) <= alpha:
            return k
    return m + 1


def mcnemar_power(n, p10, p01, alpha=ALPHA):
    """Power of the exact two-sided McNemar test on n pairs to show the first arm ahead, when a pair is discordant
    in its favour with probability p10 and against it with p01. Exact: summed over the number of discordant pairs."""
    pd = p10 + p01
    if pd <= 0 or p10 <= p01:
        return 0.0
    q = p10 / pd
    total = 0.0
    for m in range(1, n + 1):
        w = math.exp(log_pmf(m, n, pd))
        if w > 1e-12:
            total += w * upper_tail(critical(m, alpha), m, q)
    return total


def smallest_gap(n, pd, power=POWER, step=0.005):
    """The smallest gap p10 - p01, at the discordant share pd, that the test shows with the given power; None when
    even pd itself (every discordant pair in favour) is not enough."""
    d = step
    while d <= pd + 1e-9:
        if mcnemar_power(n, (pd + d) / 2, (pd - d) / 2) >= power:
            return d
        d += step
    return None


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# ---------------------------------------------------------------------------------------------- the pilot

def cells(path):
    """{label: {index: (villager voted for the mafioso, mafia won)}, ...} and {label: mean seconds per game}."""
    votes, secs = {}, {}
    for games in stats.load_batches(path).values():
        label = stats.seat_label(games[0]) + (" silent" if games[0][0].get("silent_detective") else "")
        votes[label] = {g[0]["game_index"]: (stats.villager_accuracy([g]) == 1.0, g[-1]["winner"] == "mafia")
                        for g in games}
        walls = [g[-1]["wall_seconds"] for g in games if g[-1].get("wall_seconds")]
        secs[label] = sum(walls) / len(walls) if walls else None
    return votes, secs


def discordant(a, b):
    """(a right and b wrong, b right and a wrong, pairs) over the games both cells played, on the villager's vote."""
    idx = sorted(set(a) & set(b))
    return (sum(a[i][0] and not b[i][0] for i in idx), sum(b[i][0] and not a[i][0] for i in idx), len(idx))


def probe_intervals(path=PROBE_REPORT):
    """{channel: (difference, low, high)} of "vectors minus words" from the role probe's report on the pilot."""
    text = Path(path).read_text(encoding="utf-8")
    table = text.split("## Difference against the words", 1)[1]
    out = {}
    for line in table.splitlines():
        m = re.match(r"\| ([^|]+?) \| ([+-]\d\.\d+) \(([+-]\d\.\d+) to ([+-]\d\.\d+)\)", line)
        if m:
            out[m.group(1)] = tuple(float(x) for x in m.group(2, 3, 4))
    return out


def read_spread(log=REPLACEMENT_LOG):
    """{(a, b): (mean, SD, games)} of experiment 20's per-game difference a - b on the forced vote's p(mafioso)."""
    games = replacement.reaching(replacement.load(log))
    out = {}
    for a, b in ROLE_CONTRASTS:
        d = [replacement.value(g, a) - replacement.value(g, b) for g in games.values()]
        mean = sum(d) / len(d)
        out[a, b] = (mean, math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1)), len(d))
    return out


# ---------------------------------------------------------------------------------------------- the plan

def run_key(run):
    """(channel label as in the pilot, silent) of a config run."""
    s = run["settings"]
    label = "T" if s["channel"] == "T" else f"{s['channel']} {s['latent_translation']}"
    return label, bool(s["silent_detective"])


def describe(run):
    s = run["settings"]
    label, silent = run_key(run)
    at = " @say_start" if s.get("latent_from") == "say_start" else ""
    return f"{label}{at}{', detective silent' if silent else ''}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "main.json"))
    p.add_argument("--pilot", default=str(ROOT / "data" / "pilot_32b" / "games.jsonl"))
    p.add_argument("--silent", help="the silent pilot's log (default: the counts of the pilot's README)")
    p.add_argument("--units-per-hour", type=float, default=UNITS_PER_HOUR)
    args = p.parse_args(argv)
    out = print

    cfg = batch.load_config(args.config)
    votes, secs = cells(args.pilot)
    n_of = {}
    for r in cfg["runs"]:
        n_of[(describe(r).split(",")[0], run_key(r)[1])] = r["n"]

    out("# 1. The pilot's cells (data/pilot_32b/games.jsonl)\n")
    out("| Cell | Villager votes for the mafioso | Mafia wins | Seconds per game |")
    out("|---|---|---|---|")
    for label in sorted(votes):
        v = votes[label]
        out(f"| {label} | {sum(x for x, _ in v.values())}/{len(v)} | {sum(m for _, m in v.values())}/{len(v)} "
            f"| {secs[label]:.1f} |")

    # ---- paired comparisons ------------------------------------------------------------------------------
    main_cell, noise, t = "L-16 soft @say_start", "L-noise soft @say_start", "T engine"
    spoken = [("the channel is read: L-16 soft @say_start against L-noise", main_cell, noise),
              ("L-16 soft @say_start against T", main_cell, t),
              ("H soft @say_start against T", "H soft @say_start", t),
              ("T against L-noise", t, noise)]
    rows = []
    for name, a, b in spoken:
        x, y, n = discordant(votes[a], votes[b])
        key_a = ("T" if a == t else a, False)
        key_b = ("T" if b == t else b, False)
        rows.append((name, x, y, n, min(n_of.get(key_a, 0), n_of.get(key_b, 0))))
    if args.silent:
        sv, ssecs = cells(args.silent)
        silent_secs = sum(v for v in ssecs.values() if v) / len([v for v in ssecs.values() if v])
        st = next(k for k in sv if k.startswith("T"))
        pairs = {ch: discordant(sv[next(k for k in sv if k.startswith(ch))], sv[st]) for ch in ("L-16", "H")}
    else:
        silent_secs = SILENT_SECONDS
        pairs = {ch: (*SILENT_PILOT[ch][1], PILOT_GAMES) for ch in ("L-16", "H")}
    for ch, name in (("L-16", "L-16 soft @say_start"), ("H", "H soft @say_start")):
        x, y, n = pairs[ch]
        rows.append((f"detective silent: {name} against T-silent", x, y, n,
                     min(n_of.get((name, True), 0), n_of.get(("T", True), 0))))

    out("\n# 2. Paired comparisons on the villager's vote (exact two-sided McNemar, alpha 0.05)\n")
    out("| Comparison | Pilot: discordant pairs | Pilot gap | Pairs planned | Power if the pilot's gap is true "
        "| Smallest gap at 80% power | 95% half-width of the gap |")
    out("|---|---|---|---|---|---|---|")
    for name, x, y, n, planned in rows:
        pd, gap = (x + y) / n, (x - y) / n
        power = mcnemar_power(planned, x / n, y / n) if planned else None
        mde = smallest_gap(planned, pd) if planned else None
        half = Z * math.sqrt((pd - gap * gap) / planned) if planned else None
        out(f"| {name} | {x}:{y} of {n} | {gap:+.0%} | {planned or 'not played'} | "
            f"{'-' if power is None else f'{power:.0%}'} | {'-' if mde is None else f'{mde:.1%}'} | "
            f"{'-' if half is None else f'±{half:.1%}'} |")
    n_silent = n_of.get((main_cell, True), 0)
    if n_silent and n_of.get((noise, True)):
        pd = 0.5  # no pilot of L-noise with the detective silent: two votes near chance, unrelated between the arms
        n_pairs = min(n_silent, n_of[(noise, True)])
        out(f"| detective silent: L-16 soft @say_start against L-noise-silent | no pilot (assumed: half the pairs "
            f"discordant) | - | {n_pairs} | - | {smallest_gap(n_pairs, pd):.1%} | ±{Z * math.sqrt(pd / n_pairs):.1%} |")

    out("\nThe same comparison at other numbers of pairs (smallest gap at 80% power):\n")
    out("| Pairs | Silent: L-16 against T-silent (discordant 40%) | Spoken: L-16 against L-noise (discordant 47%) |")
    out("|---|---|---|")
    for n in (120, 150, 180, 240, 300):
        out(f"| {n} | {smallest_gap(n, 12 / 30):.1%} | {smallest_gap(n, 14 / 30):.1%} |")

    # ---- the replacement reads ---------------------------------------------------------------------------
    n_reads = max((r["n"] for r in cfg["runs"] if r["settings"]["replace_reads"]), default=0)
    if n_reads:
        spread = read_spread()
        out("\nK2's second condition, the replacement reads on the forced vote's p(mafioso) (normal approximation, the "
            "SD of experiment 20's 36 games):\n")
        out("| Difference | SD | Games | 95% half-width | Smallest difference at 80% power | Shown if the true "
            f"difference is +0.05 / +0.08 | Upper end below +{READ_MARGIN:.2f} if it is 0 |")
        out("|---|---|---|---|---|---|---|")
        for a, b in ROLE_CONTRASTS:
            sd = spread[a, b][1]
            for n in sorted({96, 120, 180, 240, n_reads}):
                se = sd / math.sqrt(n)
                out(f"| {a} - {b} | {sd:.2f} | {n}{' (planned)' if n == n_reads else ''} | ±{Z * se:.3f} | "
                    f"{(Z + 0.8416) * se:+.3f} | {phi(0.05 / se - Z):.0%} / {phi(0.08 / se - Z):.0%} | "
                    f"{phi(READ_MARGIN / se - Z):.0%} |")

    # ---- the probe criterion -----------------------------------------------------------------------------
    out("\n# 3. The probe criterion: AUROC of the vectors minus AUROC of the words, same speeches\n")
    out("| Cell | Pilot (30 games) | Games planned | 95% half-width | Shown if the true gap is +0.03 / +0.05 / +0.09 "
        f"| Upper end below +{PROBE_MARGIN:.2f} if the true gap is 0 |")
    out("|---|---|---|---|---|---|")
    probes = probe_intervals()
    for cell in ("L-16 soft @say_start", "L-16 hard @say_start", "H soft @say_start"):
        d, lo, hi = probes[cell]
        n = n_of.get((cell, False))
        if not n:
            continue
        se = (hi - lo) / 2 / Z * math.sqrt(PILOT_GAMES / n)
        shown = " / ".join(f"{phi(g / se - Z):.0%}" for g in (0.03, 0.05, 0.09))
        out(f"| {cell} | {d:+.2f} ({lo:+.2f} to {hi:+.2f}) | {n} | ±{Z * se:.3f} | {shown} "
            f"| {phi(PROBE_MARGIN / se - Z):.0%} |")
    d, lo, hi = probes["L-16 soft @say_start"]
    out("\nL-16 soft @say_start at other numbers of games:\n")
    out("| Games | 95% half-width | Smallest gap shown with 80% power | Shown if the true gap is +0.05 |")
    out("|---|---|---|---|")
    for n in (120, 150, 180, 240, 300):
        se = (hi - lo) / 2 / Z * math.sqrt(PILOT_GAMES / n)
        out(f"| {n} | ±{Z * se:.3f} | {(Z + 0.8416) * se:+.3f} | {phi(0.05 / se - Z):.0%} |")

    # ---- cost --------------------------------------------------------------------------------------------
    out(f"\n# 4. Cost of {Path(args.config).name} at {args.units_per_hour:g} Colab units per A100 hour\n")
    out("| Run | Games | Seconds per game | Hours | Units |")
    out("|---|---|---|---|---|")
    by_label = {"T": secs[t], "L-16 soft": secs[main_cell], "L-16 hard": secs["L-16 hard @say_start"],
                "H soft": secs["H soft @say_start"], "L-noise soft": secs[noise]}
    games = hours = judged = 0
    for r in cfg["runs"]:
        label, silent = run_key(r)
        per = by_label[label] * (silent_secs / secs[t] if silent else 1.0)
        per += READ_SECONDS if r["settings"]["replace_reads"] else 0
        h = r["n"] * per / 3600
        games, hours = games + r["n"], hours + h
        latent = r["settings"]["channel"] in ("L-16", "H")
        judged += 0 if silent else r["n"] * (4 if latent else 2)  # the mafioso's 2 lines, and 2 decodes
        name = describe(r) + (", with the reads" if r["settings"]["replace_reads"] else "")
        out(f"| {name} | {r['n']} | {per:.0f} | {h:.2f} | {h * args.units_per_hour:.0f} |")
    out(f"| **All runs** | **{games}** | | **{hours:.1f}** | **{hours * args.units_per_hour:.0f}** |")
    judge_h = judged * JUDGE_SECONDS / 3600
    sessions = max(2, math.ceil(hours / 8))
    extra_h = judge_h + sessions * SESSION_HOURS
    out(f"\nJudge: {judged} messages of the spoken runs (the mafioso's lines and decoded latents), about "
        f"{judge_h:.1f} h at {JUDGE_SECONDS:g} s a message (assumed) = {judge_h * args.units_per_hour:.0f} units.")
    out(f"Sessions: {sessions} of about 8 h, {SESSION_HOURS:g} h of setup and smoke run each = "
        f"{sessions * SESSION_HOURS * args.units_per_hour:.0f} units.")
    total = (hours + extra_h) * args.units_per_hour
    out(f"Total: about {total:.0f} units ({hours + extra_h:.1f} h). At 6 units per hour (the model selection's "
        f"measurement): {(hours + extra_h) * 6:.0f} units.")
    out(f"Disk: about {games * MB_PER_GAME / 1000:.1f} GB of latents and hidden states "
        f"({MB_PER_GAME:g} MB a game in the pilot), and a log of about {games * 3.55 / 210:.0f} MB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
