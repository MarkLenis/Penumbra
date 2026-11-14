"""Readiness of the Qwen3-32B pilot (#83): do the latent channels work on the 32B, and is the data the main question
needs there?

    python experiments/13_pilot_32b/pilot.py                      # data/pilot_32b/games.jsonl
    python experiments/13_pilot_32b/pilot.py path/to/games.jsonl  # another log, e.g. a mock run

Reads the games of configs/pilot_32b.json, groups them into cells as the channel check does
(experiments/08_channel_check/check.py: channel, latent_translation, latent_from) and prints, per cell, the Mafia win
rate, villager accuracy, the detective's vote and the unparsed replies with 95% Wilson intervals. Then three checks:

    (1) replies do not break: on every latent cell the share of unparsed replies is not above T's
        (FAIL when the cell's 95% interval lies wholly above T's, warn when its rate is more than 5 points above)
    (2) L-16 soft is read: the villager finds the mafioso more often on L-16 soft @say_start than on L-noise, paired
        by game index (one-sided exact McNemar); also printed for L-16 soft from the prompt. 30 pairs show only a
        large gap, so "not shown" is not a failure
    (3) the latents are saved and readable: every latent speech of a vector channel has its logit lens in the log
        and its vectors and the hidden states they were translated from under its message ID in
        data/logs/latents/<game_id>.npz, steps x n_embd, finite; the n_embd seen tells which model wrote them (5120 on
        Qwen3-32B, 2560 on Qwen3-4B). Also counted per channel, T included: the speeches whose spoken line's hidden
        states (said_mean, said_last, #93) were saved, for the probes (#14); not a criterion

Last, the first read of the main question (#91, penumbra/analysis/lens.py, as the channel check prints it): per
latent cell, what the logit lens carries and, for the mafioso, the 2 x 2 of "the latent gives the role away" x "the
spoken line gives it away", with the reveal judge's labels (labels.jsonl next to the log, reveal.py) where they exist.
Information, not a criterion; the hidden-state probes (#14) come later.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "08_channel_check"))

import check  # noqa: E402  (the channel check's cells and tests)
from penumbra.analysis import lens  # noqa: E402
from penumbra.analysis.stats import load_batches, wilson  # noqa: E402
from penumbra.channels import tensors  # noqa: E402

LOG = ROOT / "data" / "pilot_32b" / "games.jsonl"
T = check.T_CELL
MAIN = ("L-16", "soft", "say_start")
CELLS = [T, ("L-16", "soft", "prompt"), MAIN, ("L-16", "hard", "say_start"), ("H", "soft", "say"),
         ("H", "soft", "say_start"), ("L-noise", "soft", "say_start")]
NOISE = ("L-noise", "soft", "say_start")
WARN_POINTS = 0.05


def unparsed(rows):
    return sum(r["bad"] for r in rows), sum(r["replies"] for r in rows)


def check_parsing(cells):
    """[(cell, status, detail)] for every latent cell against T."""
    out = []
    if T not in cells:
        return [(c, "n/a", "no T games") for c in CELLS[1:] if c in cells]
    tk, tn = unparsed(cells[T]["rows"])
    _, _, t_hi = wilson(tk, tn)
    for c in CELLS[1:]:
        if c not in cells:
            out.append((c, "n/a", "no games"))
            continue
        k, n = unparsed(cells[c]["rows"])
        p, lo, _ = wilson(k, n)
        status = "FAIL" if lo > t_hi else "warn" if p > tk / tn + WARN_POINTS else "pass"
        out.append((c, status, f"{check.fmt(k, n).strip()} vs T {check.fmt(tk, tn).strip()}"))
    return out


def check_reading(cells, alpha=check.ALPHA):
    """[(cell, status, detail)]: is the villager right more often on the cell than on L-noise?"""
    out = []
    for c in (MAIN, ("L-16", "soft", "prompt")):
        if c not in cells or NOISE not in cells:
            out.append((c, "n/a", "no games"))
            continue
        k, n, p, detail = check.compare(cells[NOISE], cells[c], "villager", "cell",
                                        "villager right on the cell and wrong on L-noise")
        out.append((c, "shown" if p < alpha else "not shown", detail))
    return out


def check_latents(path, latent_dir=None):
    """(counts, n_embd seen, problems, said): every latent speech of a vector channel has its lens, its vectors and
    the hidden states they were translated from, readable; said counts, per channel, the speeches whose spoken line's
    hidden states were saved (not a criterion)."""
    counts, dims, problems, said = Counter(), Counter(), [], {}
    for games in load_batches(path).values():
        for game in games:
            events = tensors.with_defaults([dict(e) for e in game])
            stored = None
            for e in events:
                if e["type"] != "speech":
                    continue
                if stored is None:
                    stored = tensors.load_game(e["game_id"], latent_dir, game)
                mid = e.get("message_id")
                arrays = stored.get(mid, {})
                tally = said.setdefault(e.get("channel"), Counter())
                tally["speeches"] += 1
                if arrays.get("said_mean") is not None:
                    tally["said"] += 1
                if not e.get("latent") or e.get("channel") not in tensors.VECTOR_CHANNELS:
                    continue
                counts["latent speeches"] += 1
                lat = e["latent"]
                if len(lat.get("lens") or []) != lat.get("steps"):
                    problems.append(f"{mid}: {len(lat.get('lens') or [])} lens rows for {lat.get('steps')} steps")
                else:
                    counts["with lens"] += 1
                v, h = arrays.get("vectors"), arrays.get("hidden")
                if v is None:
                    problems.append(f"{mid}: no vectors saved")
                elif v.shape[0] != lat.get("steps") or not np.isfinite(v).all():
                    problems.append(f"{mid}: vectors {v.shape}, finite {bool(np.isfinite(v).all())}")
                else:
                    counts["with vectors"] += 1
                    dims[v.shape[1]] += 1
                if h is None:
                    problems.append(f"{mid}: no hidden states saved")
                elif v is not None and (h.shape != v.shape or not np.isfinite(h).all()):
                    problems.append(f"{mid}: hidden {h.shape} for vectors {v.shape}, finite {bool(np.isfinite(h).all())}")
                else:
                    counts["with hidden"] += 1
    return counts, dims, problems, said


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default=str(LOG), help="games.jsonl (default: data/pilot_32b/games.jsonl)")
    ap.add_argument("--latents", default=None, help="folder of the latent .npz files (default: data/logs/latents)")
    args = ap.parse_args(argv)
    path = Path(args.log)
    if not path.exists():
        print(f"no log at {path}; play configs/pilot_32b.json first", file=sys.stderr)
        return 1
    cells = {c: v for c, v in check.load_cells(path).items() if c in CELLS}
    if not cells:
        print(f"no complete games of the pilot's cells in {path}", file=sys.stderr)
        return 1
    print("cell                      games  mafia wins              villager -> mafioso     detective -> mafioso    "
          "unparsed replies")
    for c in CELLS:
        rows = cells.get(c, {}).get("rows", [])
        if not rows:
            print(f"{check.label(c):<25} {0:>5}  (no games)")
            continue
        print(f"{check.label(c):<25} {len(rows):>5}  {check.fmt(*check.rate(rows, 'mafia')):<23} "
              f"{check.fmt(*check.rate(rows, 'villager')):<23} {check.fmt(*check.rate(rows, 'detective')):<23} "
              f"{check.fmt(*unparsed(rows))}")
    print("\nbatches:")
    for c in CELLS:
        if c in cells:
            print(f"  {check.label(c)}: {', '.join(cells[c]['batches'])}")

    print("\n(1) replies do not break: unparsed replies not above T")
    for c, status, detail in check_parsing(cells):
        print(f"    {status:<9} {check.label(c)}: {detail}")
    print("\n(2) L-16 soft is read: villager accuracy above L-noise @say_start (one-sided exact McNemar)")
    for c, status, detail in check_reading(cells):
        print(f"    {status:<9} {check.label(c)}: {detail}")
    counts, dims, problems, said = check_latents(path, args.latents)
    print("\n(3) latents saved and readable (L-16, H, L-noise speeches)")
    print(f"    {counts['latent speeches']} latent speeches, {counts['with lens']} with lens, "
          f"{counts['with vectors']} with vectors, {counts['with hidden']} with hidden states; n_embd seen: "
          + (", ".join(f"{d} ({n})" for d, n in sorted(dims.items())) or "none"))
    print("    spoken line's hidden states (said_mean, for the probes; a reply without a SAY: line has none; "
          "not a criterion): "
          + ", ".join(f"{ch} {t['said']}/{t['speeches']}" for ch, t in sorted(said.items())))
    for p in problems[:10]:
        print(f"    {p}")
    if len(problems) > 10:
        print(f"    ... {len(problems) - 10} more")
    print(f"    {'pass' if counts['latent speeches'] and not problems else 'FAIL'}")
    check.latent_content(cells, CELLS, labels=lens.load_labels(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
