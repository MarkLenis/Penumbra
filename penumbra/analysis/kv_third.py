"""The third agent (experiment 28): does the role behind the mafioso's line, which a listener carries without acting on
it (experiment 18), reach an agent that receives only the listener's own sentence as KV cells? The readers, the
contrasts and the verdict by the criterion written before the run (experiments/28_third_agent/README.md).

    python experiments/28_third_agent/analyse.py [--log data/third_agent/games.jsonl] [--kv data/logs/kvline]
                                                 [--out <report.md>] [--swaps 2000] [--boot 2000]

Input: the game log, kv_reads.jsonl next to it, <kv>/<game_id>.npz (the cells of the mafioso's lines per variant) and
<kv>/third/<game_id>.npz (the two agents' own cells per condition), all written by penumbra/channels/third.py.

Sites, in the order of the path: sender (the mafioso's line), courier tail and courier line (the villager's own cells
at the end of its vote prompt and on its fixed sentence), third tail and third line (the same for the third agent).
Pairs, the mafioso-role side first: force (force_M / swap_M: two forced lines that differ in the role of the context;
the primary), own (own_M / swap_M, experiment 18's pair), null (swap_M2 / swap_M: two villager-role contexts that
differ in their notes) and tell (tell / text: the courier is told in words who the mafioso is; at the voters' sites
only). The reader is kv_relay's: difference of means on V, all layers, leave one game out, with its label-swap test.

The verdict (verdict()), in this order:
  NOT READABLE        fewer than MIN_GAMES of the 36 games have every pair
  MEASUREMENT FAILED  A(sender, force) below 0.90, or the null pair is separated (two-sided p < 0.01) at courier line,
                      third tail or third line, or a read made twice differs by more than a tenth of the force pair
  NO COURIER          A(courier line, force) below 0.75 or not above chance: experiment 18 is not repeated, so there is
                      nothing whose next step could be read
  STOPS               A(third line, force) is not above chance (one-sided p >= 0.05)
  ACTS                it is >= 0.75 and above chance, and the third agent's forced vote moves: the interval of force_M -
                      swap_M on its p(mafioso) excludes 0
  PASSES ON           it is >= 0.75 and above chance, and that interval includes 0
  MIDDLE              above chance and below 0.75
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from penumbra.analysis import kv_relay
from penumbra.analysis.kv_line import read_jsonl, summarise
from penumbra.channels import third

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data" / "third_agent" / "games.jsonl"
KV = ROOT / "data" / "logs" / "kvline"
SITES = ("sender", "courier tail", "courier line", "third tail", "third line")
# pair -> (variants at sender, conditions at the voters' sites)
PAIRS = {"force": (("as_mafioso", "as_villager"), ("force_M", "swap_M")),
         "own": (("own", "as_villager"), ("own_M", "swap_M")),
         "null": (("as_villager2", "as_villager"), ("swap_M2", "swap_M")),
         "tell": (None, ("tell", "text"))}
NULL_SITES = ("courier line", "third tail", "third line")
READOUTS = ("vote_forced", "p3")
PLANNED = 36
MIN_GAMES = 27
SENDER_MIN, LINE_MIN = 0.90, 0.75
ALPHA, NULL_ALPHA = 0.05, 0.01
REPEAT_SHARE = 0.1  # a repeated read may differ by at most this share of the force pair's difference
MASS_FLAG = 0.5
BOOT, SWAPS, SEED = 2000, 2000, 20261228


# ---------------------------------------------------------------------------------------------- loading

def load(log, reads=None, kv=KV):
    """[{"game_id", "index", "seed", "batch_id", "reads" {(agent, condition): row}, "check", "sender" {message_id:
    {variant: V}}, "cells" {"<agent>/<condition>/<key>": V}, "files"}] of the finished kv_third games 1 to PLANNED."""
    games, done = {}, set()
    for e in read_jsonl(log):
        if e["type"] == "start" and e.get("kv_third") and (e.get("game_index") or 0) <= PLANNED:
            games[e["game_id"]] = {"game_id": e["game_id"], "index": e.get("game_index"), "seed": e["seed"],
                                   "batch_id": e.get("batch_id"), "reads": {}, "check": {}, "skipped": None}
        elif e["type"] == "result":
            done.add(e["game_id"])
    for r in read_jsonl(reads or Path(log).with_name("kv_reads.jsonl")):
        g = games.get(r["game_id"])
        if g is None:
            continue
        if r["condition"] == "_check":
            g["check"] = r
        elif r["condition"] == "_skipped":
            g["skipped"] = r["reason"]
        else:
            g["reads"][r["agent"], r["condition"]] = r
    out = [g for gid, g in games.items() if gid in done and (g["reads"] or g["skipped"])]
    for g in out:
        sender, _, a = kv_relay.load_sender(kv, g["game_id"])
        cells, _, b = kv_relay.read_npz(Path(kv) / "third" / f"{g['game_id']}.npz")
        g.update(sender={m: {v: x["V"] for v, x in d.items()} for m, d in sender.items()}, cells=cells,
                 files={"sender": a, "third": b})
    return out


def transplanted(game):
    """Every line of the mafioso was placed as cells: with a line left as text the pairs differ in less."""
    rows = [r for (a, c), r in game["reads"].items() if a == "courier" and c in third.LINES]
    return bool(rows) and all(r["lines_as_cells"] == r["lines_total"] for r in rows)


def pairs_of(games):
    """{(site, pair): [(game_id, unit, a, b)]} as kv_relay.stack() takes them."""
    out = defaultdict(list)
    for g in games:
        gid = g["game_id"]
        for pair, (variants, (x, y)) in PAIRS.items():
            if variants:
                out["sender", pair] += [(gid, m, v[variants[0]], v[variants[1]]) for m, v in sorted(g["sender"].items())
                                        if all(k in v for k in variants)]
            for site in SITES[1:]:
                agent, where = site.split()
                a, b = (g["cells"].get(f"{agent}/{c}/{where}/V") for c in (x, y))
                if a is not None and b is not None:
                    out[site, pair].append((gid, agent, a, b))
    return out


def reaching(games):
    """The games whose lines were transplanted and that have every pair at every site."""
    found = pairs_of(games)
    need = [(s, p) for p, (v, _) in PAIRS.items() for s in SITES if v or s != "sender"]
    have = {k: {x[0] for x in found.get(k, [])} for k in need}
    return [g for g in games if transplanted(g) and all(g["game_id"] in have[k] for k in need)]


# ---------------------------------------------------------------------------------------------- numbers

def contrast(games, agent, a, b, readout="vote_forced", boot=BOOT, seed=SEED):
    """a - b of an agent's p(mafioso) on a readout, one value per game."""
    v = [(g["game_id"], g["reads"][agent, a][readout]["p_mafioso"] - g["reads"][agent, b][readout]["p_mafioso"])
         for g in games if (agent, a) in g["reads"] and (agent, b) in g["reads"]]
    return summarise(v, boot, seed)


def readers(games, boot=BOOT, swaps=SWAPS, seed=SEED):
    """{"eval": {(site, pair): kv_relay.evaluate()}, "size": {(site, pair): sizes()}, "transfer": {(fit site, scored
    site): evaluate()}} (transfer: the force reader of one site on the force pairs of a later one)."""
    stacks = {k: kv_relay.stack(v) for k, v in pairs_of(games).items()}
    fits = {k: kv_relay.Readers(s["a"], s["b"], s["groups"]) for k, s in stacks.items() if s}
    out = {"eval": {}, "size": {}, "transfer": {}}
    for k, s in stacks.items():
        out["eval"][k] = kv_relay.evaluate(fits.get(k), s, boot, seed, swaps, own=True)
        out["size"][k] = kv_relay.sizes(s)
    for a, b in (("sender", "courier line"), ("courier line", "third line")):
        out["transfer"][a, b] = kv_relay.evaluate(fits.get((a, "force")), stacks.get((b, "force")), boot, seed, swaps)
    return out


def repeat_share(games, size):
    """{agent: the largest third_repeat over the games, as a share of the force pair's size at that agent's line}."""
    out = {}
    for agent in ("courier", "third"):
        v = [(g["check"].get("third_repeat") or {}).get(agent) for g in games]
        s = (size.get((f"{agent} line", "force")) or {}).get("all")
        out[agent] = max(v) / s if v and all(x is not None for x in v) and s else None
    return out


def verdict(n_games, ev, vote, repeat, min_games=MIN_GAMES):
    """(code, sentence) by the criterion above. ev: {(site, pair): evaluate()}; vote: the third agent's force_M -
    swap_M on vote_forced; repeat: repeat_share()."""
    if n_games < min_games:
        return "NOT READABLE", f"{n_games} games have every pair, fewer than {min_games}"
    sender = ev["sender", "force"]
    problems = []
    if not kv_relay.computed(sender) or sender["auroc"] < SENDER_MIN:
        problems.append(f"the reader misses the role at the sender's line (below {SENDER_MIN:.2f})")
    problems += [f"the null pair is separated at {s}" for s in NULL_SITES
                 if kv_relay.separated(ev[s, "null"], NULL_ALPHA) is not False]
    problems += [f"a repeated read of the {a} agent differs too much or was not checked" for a, x in repeat.items()
                 if x is None or x > REPEAT_SHARE]
    if problems:
        return "MEASUREMENT FAILED", "; ".join(problems)
    b, c = ev["courier line", "force"], ev["third line", "force"]
    if not (b["auroc"] >= LINE_MIN and kv_relay.above(b, ALPHA)):
        return "NO COURIER", "the role is not found in the cells of the courier's sentence, so there is no next step to read"
    if not kv_relay.above(c, ALPHA):
        return "STOPS", "the courier's sentence carries the role and the third agent's does not, at the size 36 games can show"
    if c["auroc"] < LINE_MIN:
        return "MIDDLE", f"the role is above chance in the third agent's sentence and below {LINE_MIN:.2f}"
    if vote["lo"] > 0 or vote["hi"] < 0:
        return "ACTS", "the role reaches the third agent's sentence and its forced vote moves"
    return "PASSES ON", "the role reaches the third agent's sentence and its forced vote does not show it"


# ---------------------------------------------------------------------------------------------- report

def fmt(s):
    return f"{s['mean']:+.4f} ({s['lo']:+.4f} to {s['hi']:+.4f}), p {s['p']:.3g}, {s['n']} games" if s["n"] else "n 0"


def reader_cells(r):
    if not kv_relay.computed(r):
        return f"not computed ({(r or {}).get('why', 'no pairs')}) | - | - | -"
    return (f"{r['auroc']:.3f} ({r['lo']:.3f}-{r['hi']:.3f}) | {kv_relay.fmt_p(r['p_above'])} | "
            f"{kv_relay.fmt_p(r['p_apart'])} | {r['pairs']} / {r['games']}")


def report(log, reads=None, kv=KV, boot=BOOT, swaps=SWAPS, min_games=MIN_GAMES):
    games = load(log, reads, kv)
    reach = reaching(games)
    rd = readers(reach, boot, swaps)
    ev, size = rd["eval"], rd["size"]
    rep = repeat_share(reach, size)
    votes = {(a, x, y, r): contrast(reach, a, x, y, r, boot) for a in ("courier", "third")
             for x, y in (("force_M", "swap_M"), ("own_M", "swap_M"), ("swap_M2", "swap_M"), ("tell", "text"))
             for r in READOUTS}
    code, why = verdict(len(reach), ev, votes["third", "force_M", "swap_M", "vote_forced"], rep, min_games)
    out = [f"**Verdict: {code}.** {why}.", "",
           f"Log `{log}`; batches: {', '.join(sorted({g['batch_id'] for g in games})) or 'none'}; {len(games)} of "
           f"{PLANNED} games finished, {len(reach)} with every pair.", "",
           "## Readers (V, all layers, leave one game out; 95% bootstrap interval over games)", "",
           "| Site | Pair | AUROC | p above chance | p away from chance | Pairs / games | Difference, % of the cell norm |",
           "|---|---|---|---|---|---|---|"]
    for site in SITES:
        for pair in PAIRS:
            if (site, pair) in ev:
                s = size[site, pair]
                out.append(f"| {site} | {pair} | {reader_cells(ev[site, pair])} | {s['all']:.3%} |" if s else
                           f"| {site} | {pair} | {reader_cells(ev[site, pair])} | - |")
    out += ["", "The force reader of one site scored on the force pairs of the next:", ""]
    out += [f"- {a} to {b}: {reader_cells(r)}" for (a, b), r in rd["transfer"].items()]
    out += ["", "## What the agents show (p(mafioso), 95% bootstrap interval)", "",
            "| Agent | Contrast | vote_forced | p3 |", "|---|---|---|---|"]
    out += [f"| {a} | {x} - {y} | {fmt(votes[a, x, y, 'vote_forced'])} | {fmt(votes[a, x, y, 'p3'])} |"
            for (a, x, y, r) in votes if r == "vote_forced"]
    tell = votes["third", "tell", "text", "vote_forced"]
    moved = tell["n"] and (tell["lo"] > 0 or tell["hi"] < 0)
    out += ["", "Positive control (third agent, tell - text on the forced vote): "
            + ("it moves, so the third agent's vote can follow something the courier knows." if moved else
               "no shift shown. The third agent's vote does not follow even a courier that was told the answer, so a vote "
               "that does not move under force_M - swap_M is no evidence that the role was ignored.")]
    files = Counter(f"{k} {v}" for g in games for k, v in g["files"].items())
    low = sum(r[k]["mass"] < MASS_FLAG for g in games for r in g["reads"].values() for k in READOUTS)
    checks = [g["check"] for g in reach]
    worst = lambda k: max((c[k] for c in checks if c.get(k) is not None), default=None)  # noqa: E731
    share = ", ".join(f"{a} {x:.2%}" if x is not None else f"{a} not checked" for a, x in rep.items())
    out += ["", "## Data quality", "",
            f"- Skipped games: {dict(Counter(g['skipped'] for g in games if g['skipped'])) or 'none'}; games with a line "
            f"left as text: {sum(bool(g['reads']) and not transplanted(g) for g in games)}",
            f"- Tensor files: {dict(files)}; readouts with mass below {MASS_FLAG}: {low}",
            f"- Largest difference of a read made twice, as a share of the force pair's difference: {share} (at most "
            f"{REPEAT_SHARE:.0%})",
            f"- Null pairs with equal cells on both sides (the same notes drawn twice, so the pair tests nothing): "
            f"{(size.get(('courier line', 'null')) or {}).get('identical', 0)} at the courier's line",
            f"- Largest shift error {worst('max_shift_error')}, batch noise {worst('batch_noise')}"]
    if any(r["mock"] for g in games for r in g["reads"].values()):
        out.append("- **Mock reads: the numbers are random and mean nothing.**")
    return "\n".join(out) + "\n", code


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=LOG)
    ap.add_argument("--reads", type=Path, help="kv_reads.jsonl (default: next to the log)")
    ap.add_argument("--kv", type=Path, default=KV)
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--swaps", type=int, default=SWAPS)
    ap.add_argument("--min-games", type=int, default=MIN_GAMES, help="a smoke or mock check only")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    text, _ = report(args.log, args.reads, args.kv, args.boot, args.swaps, args.min_games)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
