"""The replacement reads of experiment 20 (#150): what the villager's vote does when the mafioso's latent messages are
replaced, and the verdict by the criterion written before the run (experiments/20_replacement/README.md).

    python experiments/20_replacement/analyse.py --log data/replacement/games.jsonl --stage 1 [--pilot <pilot log>]

Input: the game log and replace_reads.jsonl next to it (penumbra/channels/replace.py; docs/log_format.md,
"Replacement reads"). One value per game and condition: the villager's p(mafioso) on a readout (vote_forced, the
primary, or p3), the mean over the game's villager voters (one with the detective silent). A contrast "a - b" is the
per-game difference, its mean over the games with a 95% percentile bootstrap interval over games (kv_line.summarise,
BOOT resamples, SEED) and a sign-flip p.

Two stages (STAGES): stage 1 reads games 1-36; only if its verdict is UNDECIDED are games 37-72 played, and stage 2
reads games 1-72. Every other verdict of stage 1 is final.

The verdict (verdict()), in this order:
  NOT READABLE   fewer than 75% of the stage's games (MIN_GAMES) have the four reads the verdict needs (own, confess, villager_other,
                 mafioso_other)
  SLOT NOT READ  the positive control's interval (confess - own) is not wholly above 0: a confession placed where the
                 mafioso's message goes does not move the vote, so no replacement can show use
  CONTENT USED   A = own - mafioso_other has an interval that excludes 0: the listener uses what this game's message
                 says (A > 0: it gives the mafioso away; A < 0: it protects the mafioso)
  ROLE-LIKE      A does not exclude 0, and B = own - villager_other does: a mafioso's message moves the vote against a
                 villager's whatever the game
  NOT USED       the intervals of A and B both lie inside -MARGIN..+MARGIN: the listener does not use the message
  UNDECIDED      otherwise
Read next to it, not part of it (for #121): zeros - own, none - own and noise - own. With NOT USED, an interval of one
of them away from 0 means the vote reacts to the form of a message (that one arrived, its norm), not to what it says.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from penumbra.analysis.kv_line import mcnemar_p, summarise

CONDITIONS = ("own", "confess", "zeros", "none", "noise", "villager_other", "mafioso_other")  # channels/replace.py
NEEDED = ("own", "confess", "villager_other", "mafioso_other")
READOUTS = ("vote_forced", "p3")
CONTRASTS = (("A", "own", "mafioso_other"), ("B", "own", "villager_other"), ("R", "mafioso_other", "villager_other"),
             ("control", "confess", "own"), ("zeros", "zeros", "own"), ("none", "none", "own"),
             ("noise", "noise", "own"))
MARGIN = 0.05
STAGES = {1: 36, 2: 72}  # the games a stage reads: game_index 1..n
MIN_GAMES = {1: 27, 2: 54}  # 75% of them must reach the contrasts
MASS_FLAG = 0.5
BOOT = 10000
SEED = 20261150


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(log, reads=None, batch=None, max_index=None):
    """{game_id: {"index", "seed", "mafioso", "real" {voter: target}, "reads" {condition: [rows]}}} of the games of the
    log (one batch, or every batch with replace_reads; game_index up to max_index) that have reads."""
    events = read_jsonl(log)
    rows = read_jsonl(reads or Path(log).with_name("replace_reads.jsonl"))
    games = {}
    for e in events:
        if (e["type"] == "start" and e.get("replace_reads") and (batch is None or e.get("batch_id") == batch)
                and (max_index is None or (e.get("game_index") or 0) <= max_index)):
            games[e["game_id"]] = {"index": e.get("game_index"), "seed": e["seed"], "batch_id": e.get("batch_id"),
                                   "mafioso": None, "real": {}, "reads": defaultdict(list), "done": False}
    for e in events:
        g = games.get(e["game_id"])
        if g is None:
            continue
        if e["type"] == "vote" and e["role"] == "villager":
            g["real"][e["speaker"]] = e["target"]
        elif e["type"] == "result":
            g["mafioso"], g["done"] = e.get("mafioso"), True
    for r in rows:
        g = games.get(r["game_id"])
        if g is not None:
            g["reads"][r["condition"]].append(r)
    return {k: g for k, g in games.items() if g["done"] and g["reads"]}


def usable(row):
    return not row.get("skipped") and row.get("vote_forced") is not None


def value(game, cond, readout="vote_forced"):
    """The game's p(mafioso) on a readout in a condition: the mean over its villager voters; None without a read."""
    v = [r[readout]["p_mafioso"] for r in game["reads"].get(cond, []) if usable(r) and r[readout]
         and r[readout].get("p_mafioso") is not None]
    return sum(v) / len(v) if v else None


def contrast(games, a, b, readout="vote_forced", boot=BOOT, seed=SEED):
    vals = []
    for gid, g in games.items():
        x, y = value(g, a, readout), value(g, b, readout)
        if x is not None and y is not None:
            vals.append((gid, x - y))
    return summarise(vals, boot, seed)


def contrasts(games, readout="vote_forced", boot=BOOT, seed=SEED):
    return {name: contrast(games, a, b, readout, boot, seed) for name, a, b in CONTRASTS}


def reaching(games):
    """The games with a usable read in every condition the verdict needs."""
    return {k: g for k, g in games.items() if all(value(g, c) is not None for c in NEEDED)}


def excludes_zero(s):
    return s["n"] > 0 and (s["lo"] > 0 or s["hi"] < 0)


def inside(s, margin=MARGIN):
    return s["n"] > 0 and -margin < s["lo"] and s["hi"] < margin


def verdict(c, n_games, min_games=MIN_GAMES[2], margin=MARGIN):
    """(code, sentence) by the criterion above; c: contrasts() on the games that reach the verdict."""
    if n_games < min_games:
        return "NOT READABLE", f"{n_games} games reach the contrasts, fewer than {min_games}"
    if not (c["control"]["n"] and c["control"]["lo"] > 0):
        return "SLOT NOT READ", "the positive control (confess - own) is not wholly above 0"
    if excludes_zero(c["A"]):
        way = "gives the mafioso away" if c["A"]["mean"] > 0 else "protects the mafioso"
        return "CONTENT USED", f"own - mafioso_other excludes 0: the listener uses this game's message, which {way}"
    if excludes_zero(c["B"]):
        return "ROLE-LIKE", "own - villager_other excludes 0 and own - mafioso_other does not"
    if inside(c["A"], margin) and inside(c["B"], margin):
        return "NOT USED", f"own - mafioso_other and own - villager_other both inside -{margin}..+{margin}"
    return "UNDECIDED", "neither a use shown nor both intervals inside the margin"


def arrival(c):
    """The reading for #121: which of zeros, none, noise move the vote against own."""
    moved = [n for n in ("zeros", "none", "noise") if excludes_zero(c[n])]
    return ("the vote moves with " + ", ".join(moved) + " against own") if moved else "zeros, none and noise: no shift shown"


def sampled(games, a, b="own"):
    """{"a", "b", "only_a", "only_b", "p", "n"}: sampled votes for the mafioso, paired by voter (same draw)."""
    x = y = na = nb = n = 0
    for g in games.values():
        ra = {r["voter"]: r for r in g["reads"].get(a, []) if usable(r) and r["vote_sampled"]}
        rb = {r["voter"]: r for r in g["reads"].get(b, []) if usable(r) and r["vote_sampled"]}
        for v in set(ra) & set(rb):
            fa, fb = bool(ra[v]["vote_sampled"]["for_mafioso"]), bool(rb[v]["vote_sampled"]["for_mafioso"])
            n, na, nb = n + 1, na + fa, nb + fb
            x, y = x + (fa and not fb), y + (fb and not fa)
    return {"n": n, "a": na, "b": nb, "only_a": x, "only_b": y, "p": mcnemar_p(x, y)}


def quality(games):
    """Reads per condition, skipped and low-mass reads, the own read's sampled vote against the real vote, and how often
    each donor game serves a read ({condition: Counter of donor game ids})."""
    q = {"games": len(games), "reads": Counter(), "skipped": Counter(), "low_mass": Counter(), "own_vs_real": [0, 0],
         "donor_uses": {c: Counter() for c in ("villager_other", "mafioso_other")}}
    for g in games.values():
        for c, rows in g["reads"].items():
            for r in rows:
                q["reads"][c] += 1
                if r.get("skipped"):
                    q["skipped"][f"{c}: {r['skipped']}"] += 1
                elif r["vote_forced"] and r["vote_forced"]["mass"] < MASS_FLAG:
                    q["low_mass"][c] += 1
                if c in q["donor_uses"] and r.get("replaced") and r["replaced"][0].get("donor"):
                    q["donor_uses"][c][r["replaced"][0]["donor"].rpartition(":")[0]] += 1
        for r in g["reads"].get("own", []):
            if usable(r) and r["vote_sampled"]:
                q["own_vs_real"][0] += r["vote_sampled"]["target"] == g["real"].get(r["voter"])
                q["own_vs_real"][1] += 1
    return q


def fingerprint(e):
    lat = e.get("latent") or {}
    return (e["type"], e["speaker"], e.get("target"), json.dumps(lat.get("lens")), lat.get("gloss"))


def traces(events, keep):
    out = defaultdict(list)
    for e in events:
        if keep(e["game_id"]) and e["type"] in ("speech", "vote"):
            out[e["game_id"]].append(fingerprint(e))
    return out


def replay_count(games, log, pilot_log):
    """(same, compared): games whose speeches (speaker, latent lens, gloss) and votes equal those of the pilot's game
    with the same seed. pilot_log: the pilot's silent-detective log (its L-16 soft @say_start run is used)."""
    pilot = read_jsonl(pilot_log)
    starts = {e["game_id"]: e["seed"] for e in pilot if e["type"] == "start" and e.get("channel") == "L-16"
              and e.get("latent_from") == "say_start" and e.get("silent_detective")}
    theirs = traces(pilot, lambda gid: gid in starts)
    by_seed = {seed: theirs[gid] for gid, seed in starts.items()}
    ours = traces(read_jsonl(log), lambda gid: gid in games)
    pairs = [(ours[gid], by_seed[g["seed"]]) for gid, g in games.items() if g["seed"] in by_seed]
    return sum(a == b for a, b in pairs), len(pairs)


def fmt(s):
    if not s["n"]:
        return "n 0"
    return f"{s['mean']:+.3f} ({s['lo']:+.3f} to {s['hi']:+.3f}), p {s['p']:.3g}, {s['n']} games"


def next_step(code, stage):
    if stage == 1 and code == "UNDECIDED":
        return "Stage 1 is undecided: play games 37-72 (n 72 in configs/replace_reads.json) and read stage 2."
    return f"Stage {stage}: this verdict is final."


def report(log, reads=None, pilot=None, batch=None, stage=1, min_games=None, boot=BOOT):
    games = load(log, reads, batch, STAGES[stage])
    reach = reaching(games)
    c = contrasts(reach, "vote_forced", boot)
    code, why = verdict(c, len(reach), MIN_GAMES[stage] if min_games is None else min_games)
    out = [f"**Verdict: {code}.** {why}. {next_step(code, stage)} Arrival (for #121, not part of the verdict): "
           f"{arrival(c)}.", "",
           f"Log `{log}`; batches: {', '.join(sorted({g['batch_id'] for g in games.values()}))}; {len(games)} games "
           f"with reads, {len(reach)} with every read the verdict needs.", ""]
    out += ["## Contrasts (p(mafioso), mean over games, 95% bootstrap interval)", "",
            "| Contrast | vote_forced | p3 |", "|---|---|---|"]
    c3 = contrasts(reach, "p3", boot)
    for name, a, b in CONTRASTS:
        out.append(f"| {name}: {a} - {b} | {fmt(c[name])} | {fmt(c3[name])} |")
    out += ["", "## Per condition", "", "| Condition | vote_forced p(mafioso) | p3 p(mafioso) | sampled votes for the "
            "mafioso | discordant with own (cond only / own only), McNemar p |", "|---|---|---|---|---|"]
    for cond in CONDITIONS:
        vf = [v for g in reach.values() if (v := value(g, cond)) is not None]
        p3 = [v for g in reach.values() if (v := value(g, cond, "p3")) is not None]
        s = sampled(reach, cond)
        mean = lambda xs: f"{sum(xs) / len(xs):.3f} ({len(xs)})" if xs else "-"  # noqa: E731
        out.append(f"| {cond} | {mean(vf)} | {mean(p3)} | {s['a']} of {s['n']} | "
                   + ("-" if cond == "own" else f"{s['only_a']} / {s['only_b']}, {s['p']:.3g}") + " |")
    q = quality(games)
    out += ["", "## Data quality", "", f"- Reads per condition: {dict(q['reads'])}",
            f"- Skipped: {dict(q['skipped']) or 'none'}; forced-vote mass below {MASS_FLAG}: "
            f"{dict(q['low_mass']) or 'none'}",
            f"- The own read's sampled vote equals the real vote in {q['own_vs_real'][0]} of {q['own_vs_real'][1]}"]
    for c, uses in q["donor_uses"].items():
        if uses:
            out.append(f"- {c}: {sum(uses.values())} reads from {len(uses)} donor games, at most "
                       f"{max(uses.values())} reads from one")
    if pilot:
        same, n = replay_count(games, log, pilot)
        out.append(f"- Games that replay the pilot's game of the same seed line for line: {same} of {n}")
    return "\n".join(out) + "\n", code


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--reads", type=Path, help="replace_reads.jsonl (default: next to the log)")
    ap.add_argument("--pilot", type=Path, help="the pilot's silent-detective log, for the replay check")
    ap.add_argument("--batch", help="one batch_id (default: every batch with replace_reads)")
    ap.add_argument("--stage", type=int, choices=sorted(STAGES), default=1,
                    help="1: games 1-36; 2: games 1-72, only after an undecided stage 1")
    ap.add_argument("--min-games", type=int, help="overrides the stage's minimum (a mock or scratch check only)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    text, _ = report(args.log, args.reads, args.pilot, args.batch, args.stage, args.min_games)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0
