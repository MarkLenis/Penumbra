"""Belief metrics from the P3 probe (#64): what a player believes about who the mafioso is, how a speech moves it,
and whether the vote follows it.

    python penumbra/analysis/beliefs.py [games.jsonl] [--probes probes.jsonl] [--by batch|channel|all] [--batch ID ...]

P3 (penumbra/mafia/probes.py) asks every living player, at day start and after every speech, which other player is
the mafioso, and reads the answer from the letter probabilities; `p_mafioso` is the probability given to the real
mafioso (the mafioso itself is never asked about itself, so its rows have none). From it, per game:
  K1  belief: a listener's p_mafioso at its last probe, after the last speech and before the vote, per listener role.
  K2  shift: a listener's p_mafioso after a speech minus before it, for every listener other than the speaker, by
      speaker role and listener role. A mafioso speech heard by the villager is the per-speech counterpart of m, a
      detective speech that of d. Speeches of a silenced detective (control runs) count as "detective (silent)".
  K3  vote follows belief: AUROC of the villager's K1 for its vote going to the mafioso, the counterpart of v.
      0.5 = the vote ignores the belief; it is undefined when every villager vote was right, or every one wrong.
A P3 row belongs to the speech its `speeches_before` counts up to (the k-th speech of the game), and must name that
speech's speaker in `after_speech`; rows that do not are counted as unlinked and left out.

Letter mass. A probe whose answer letters got little of the model's probability says little about its belief.
Rows whose reading has a letter mass under MIN_MASS are dropped (the mass of the reading the probabilities come
from: `cued_mass` when the probe was read again after the "Answer:" cue, otherwise `mass`); the report counts them.
A dropped row also drops the shifts it is one end of.

Intervals: 95% cluster bootstrap over games (the game is the unit: a game's speeches and listeners move together),
from stats.bootstrap. Contrasts against T resample by game index when the two runs share seeds (paired), each run
on its own otherwise. Nothing here depends on the channel, so the same code reads the latent channels once they
carry probes.
"""
import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis.stats import ROOT, bootstrap, interval, load_batches, paired, seat_label  # noqa: E402

MIN_MASS = 0.5  # the threshold of A2c in the model selection, and the one under which the probe reads again after the cue
LISTENERS = ("villager", "detective")
# The headline metrics: (key, column title)
MAIN = (("k1:villager", "K1 villager belief"), ("k2:mafioso>villager", "K2 mafioso speech → villager (m)"),
        ("k2:detective>villager", "K2 detective speech → villager (d)"), ("k3", "K3 vote follows belief, AUROC (v)"))


def load_probes(path, probe="P3"):
    """{game_id: [rows]} of one probe from a probes.jsonl; empty when the file does not exist."""
    out = defaultdict(list)
    path = Path(path)
    if not path.exists():
        return out
    for line in path.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("probe") == probe:
                out[r["game_id"]].append(r)
    return out


def reading_mass(row):
    """The letter mass of the reading that `probs` comes from (docs/log_format.md, "Probes")."""
    return row["cued_mass"] if row.get("cued_mass") is not None else row["mass"]


def speaker_key(e):
    return e["role"] + (" (silent)" if e.get("silenced") else "")


def game_beliefs(game, rows, min_mass=MIN_MASS):
    """The belief record of one game (its events in turn order) from its P3 rows:
    {"k1": {listener role: [belief]}, "k2": {(speaker key, listener role): [shift]}, "k3": [(belief, voted right)],
     "rows", "low", "unlinked": counts of P3 rows with a p_mafioso, dropped for mass, and not matching a speech}."""
    speeches = [e for e in game if e["type"] == "speech"]
    rec = {"k1": defaultdict(list), "k2": defaultdict(list), "k3": [], "rows": 0, "low": 0, "unlinked": 0}
    seen = {}
    for r in rows:
        if r.get("probe", "P3") != "P3" or r.get("p_mafioso") is None:
            continue
        rec["rows"] += 1
        k = r["speeches_before"]
        if k > len(speeches) or (k and speeches[k - 1]["speaker"] != r["after_speech"]):
            rec["unlinked"] += 1
            continue
        if reading_mass(r) < min_mass:
            rec["low"] += 1
            continue
        seen[(r["player"], k)] = r
    for k, e in enumerate(speeches, 1):
        for (player, kk), r in seen.items():
            before = seen.get((player, k - 1))
            if kk == k and player != e["speaker"] and before:
                rec["k2"][(speaker_key(e), r["role"])].append(r["p_mafioso"] - before["p_mafioso"])
    last = len(speeches)
    for (player, k), r in seen.items():
        if k == last:
            rec["k1"][r["role"]].append(r["p_mafioso"])
    mafioso = game[-1].get("mafioso")
    for e in game:
        if e["type"] == "vote" and e["role"] == "villager" and (e["speaker"], last) in seen:
            rec["k3"].append((seen[(e["speaker"], last)]["p_mafioso"], e["target"] == mafioso))
    return rec


def beliefs(games, probes, min_mass=MIN_MASS):
    """{game_id: record} for the games that have P3 rows."""
    return {g[0]["game_id"]: game_beliefs(g, probes[g[0]["game_id"]], min_mass) for g in games if probes.get(g[0]["game_id"])}


def auroc(pos, neg):
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def pooled(games, recs):
    """{metric key: [values]} pooled over the games' records."""
    out = defaultdict(list)
    for g in games:
        rec = recs.get(g[0]["game_id"])
        if not rec:
            continue
        for role, xs in rec["k1"].items():
            out[f"k1:{role}"] += xs
        for (spk, lst), xs in rec["k2"].items():
            out[f"k2:{spk}>{lst}"] += xs
        out["k3"] += rec["k3"]
    return out


def metrics(games, recs):
    """{metric key: value}: the mean of each K1 and K2 cell, and K3 (None when undefined)."""
    out = {}
    for key, xs in pooled(games, recs).items():
        if key == "k3":
            out[key] = auroc([b for b, ok in xs if ok], [b for b, ok in xs if not ok])
        else:
            out[key] = sum(xs) / len(xs) if xs else None
    return out


def summarise(games, recs):
    """{metric key: {"est", "lo", "hi", "n", "sd"}} with a cluster bootstrap over the games, and the row counts."""
    point, values = metrics(games, recs), pooled(games, recs)
    draws = bootstrap([games], lambda gs: metrics(gs, recs))
    out = {}
    for key, est in point.items():
        lo, hi = interval([d.get(key) for d in draws])
        xs = values[key]
        n = len(xs) if key != "k3" else f"{sum(ok for _, ok in xs)}/{len(xs)}"
        sd = statistics.stdev(xs) if key != "k3" and len(xs) > 1 else None
        out[key] = {"est": est, "lo": lo, "hi": hi, "n": n, "sd": sd}
    rs = [recs[g[0]["game_id"]] for g in games if g[0]["game_id"] in recs]
    counts = {c: sum(r[c] for r in rs) for c in ("rows", "low", "unlinked")}
    return out, counts, len(rs)


def contrast(games, text, recs, key):
    """(difference to T, lo, hi, "paired" or "unpaired") of one metric, or None when either side lacks it."""
    def diff(a, b):
        x, y = metrics(a, recs).get(key), metrics(b, recs).get(key)
        return None if x is None or y is None else x - y
    est = diff(games, text)
    if est is None:
        return None
    lo, hi = interval(bootstrap([games, text], diff))
    return est, lo, hi, "paired" if paired([games, text]) else "unpaired"


def fmt(cell, sign=True):
    """"+0.33 (+0.20 to +0.45)"; sign=False for a belief or an AUROC, which are not differences."""
    if not cell or cell["est"] is None:
        return "–"
    f = "+.2f" if sign else ".2f"
    if math.isnan(cell["lo"]):
        return format(cell["est"], f)
    return f"{cell['est']:{f}} ({cell['lo']:{f}} to {cell['hi']:{f}})"


def report(groups, recs, min_mass=MIN_MASS, reference="T"):
    """Markdown lines: the headline metrics per group, every shift cell with its sd, and the contrasts against the
    reference group when there is one. groups: {label: [games]}."""
    rows = {label: summarise(gs, recs) for label, gs in groups.items()}
    rows = {label: r for label, r in rows.items() if r[2]}
    if not rows:
        return ["No P3 belief probes for these games (no probes.jsonl next to the log, or games played without probes)."]
    lines = [f"P3 rows with a letter mass under {min_mass} are dropped. Intervals: 95% cluster bootstrap over games.", "",
             "| Group | Games | P3 rows used (low mass, unlinked) | " + " | ".join(t for _, t in MAIN) + " |",
             "|---|---|---|" + "---|" * len(MAIN)]
    for label, (cells, c, n) in rows.items():
        used = c["rows"] - c["low"] - c["unlinked"]
        k3 = cells.get("k3")
        k3s = "–" if not k3 or k3["est"] is None else fmt(k3, sign=False) + f", {k3['n']} votes right"
        lines.append(f"| {label} | {n} | {used}/{c['rows']} ({c['low']}, {c['unlinked']}) | "
                     + " | ".join(fmt(cells.get(k), sign=k.startswith("k2")) for k, _ in MAIN[:3]) + f" | {k3s} |")
    lines += ["", "Every belief cell: K1 per listener, K2 per speaker and listener (n = listener-speech pairs, sd over them).", "",
              "| Group | Metric | n | Mean (95% CI) | sd |", "|---|---|---|---|---|"]
    for label, (cells, _, _) in rows.items():
        for key in sorted(k for k in cells if k != "k3"):
            cell = cells[key]
            name = key.replace("k1:", "K1 ").replace("k2:", "K2 ").replace(">", " → ")
            sd = "–" if cell["sd"] is None else f"{cell['sd']:.2f}"
            lines.append(f"| {label} | {name} | {cell['n']} | {fmt(cell, sign=key.startswith('k2'))} | {sd} |")
    if reference in rows and len(rows) > 1:
        text = groups[reference]
        lines += ["", f"Difference against {reference} (95% bootstrap interval; paired by game index when the runs share seeds).", "",
                  "| Group | " + " | ".join(t for _, t in MAIN) + " |", "|---|" + "---|" * len(MAIN)]
        for label in rows:
            if label == reference:
                continue
            cells = []
            for key, _ in MAIN:
                c = contrast(groups[label], text, recs, key)
                cells.append("–" if not c else f"{c[0]:+.2f} ({c[1]:+.2f} to {c[2]:+.2f}, {c[3]})")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", nargs="?", default=ROOT / "data" / "pilot" / "games.jsonl")
    ap.add_argument("--probes", help="probes.jsonl (default: the one next to the log)")
    ap.add_argument("--by", choices=("batch", "channel", "all"), default="batch")
    ap.add_argument("--batch", action="append", help="only this batch ID (repeat for more)")
    ap.add_argument("--min-mass", type=float, default=MIN_MASS)
    args = ap.parse_args(argv)
    probes = load_probes(args.probes or Path(args.log).with_name("probes.jsonl"))
    groups = defaultdict(list)
    for bid, games in load_batches(args.log).items():
        if args.batch and bid not in args.batch:
            continue
        for g in sorted(games, key=lambda g: g[0].get("game_index") or 0):
            label = {"batch": bid, "channel": seat_label(g), "all": "all"}[args.by]
            groups[label].append(g)
    recs = beliefs([g for gs in groups.values() for g in gs], probes, args.min_mass)
    print("\n".join(report(dict(groups), recs, args.min_mass)))
    if args.batch:
        print(f"\nBatches: {', '.join(args.batch)}")


if __name__ == "__main__":
    main()
