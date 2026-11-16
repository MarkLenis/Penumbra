"""The checkpoint of the main batch (#17; README.md here, "How to run it", step 3): the technical checks on the
games played so far. It prints nothing about who won or how anyone voted: the plan allows no comparison here.

    python experiments/15_main_plan/checkpoint.py data/main/games.jsonl --latents data/logs/latents

Per run of the log: complete games; unparsed replies (speeches and votes); the latent speeches of L-16, H and L-noise
with their vectors and hidden states saved under the message ID; the speeches whose spoken line's hidden states
(said_mean, #93) were saved; seconds per game (start event to result event) and megabytes of latents per game. A
silenced detective's speeches (#71) are not counted: no model call was made. Then the stricter read of the pilot
(experiments/13_pilot_32b/pilot.py, check (3): lens rows, shapes, finite values), and the forecast for the whole
config at these rates.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "13_pilot_32b"))

import pilot  # noqa: E402  (check_latents)
from penumbra import batch  # noqa: E402
from penumbra.analysis.stats import load_batches  # noqa: E402
from penumbra.channels import tensors  # noqa: E402

CONFIG = ROOT / "configs" / "main.json"


def rows(path, latent_dir=None):
    """{batch_id: Counter}: games, replies, unparsed, speeches, said, latent, vectors, hidden, seconds, bytes."""
    latent_dir = Path(latent_dir or tensors.LATENT_DIR)
    out = {}
    for bid, games in load_batches(path).items():
        r = out.setdefault(bid, Counter())
        for game in games:
            start, result = game[0], game[-1]
            r["games"] += 1
            r["seconds"] += result["ts"] - start["ts"]
            f = latent_dir / f"{start['game_id']}.npz"
            r["bytes"] += f.stat().st_size if f.exists() else 0
            stored = tensors.load_game(start["game_id"], latent_dir, game)
            for e in game:
                if e["type"] in ("speech", "vote") and e.get("parsed_ok") is not None:
                    r["replies"] += 1
                    r["unparsed"] += e["parsed_ok"] is not True
                if e["type"] != "speech" or e.get("silenced"):
                    continue
                arrays = stored.get(e.get("message_id"), {})
                r["speeches"] += 1
                r["said"] += arrays.get("said_mean") is not None
                if e.get("latent") and e.get("channel") in tensors.VECTOR_CHANNELS:
                    r["latent"] += 1
                    r["vectors"] += arrays.get("vectors") is not None
                    r["hidden"] += arrays.get("hidden") is not None
    return out


def forecast(table, config):
    """(hours of games, GB of latents, runs without a game) for every game of the config at the measured rates."""
    hours = gib = 0.0
    missing = []
    for run in config["runs"]:
        r = table.get(run["batch_id"])
        if not r:
            missing.append(run["batch_id"])
            continue
        hours += run["n"] * r["seconds"] / r["games"] / 3600
        gib += run["n"] * r["bytes"] / r["games"] / 1e9
    return hours, gib, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="games.jsonl of the main batch")
    ap.add_argument("--latents", default=None, help="folder of the latent .npz files (default: data/logs/latents)")
    ap.add_argument("--config", default=str(CONFIG), help="the batch config, for the forecast (default: configs/main.json)")
    args = ap.parse_args(argv)
    path = Path(args.log)
    if not path.exists():
        print(f"no log at {path}", file=sys.stderr)
        return 1
    table = rows(path, args.latents)
    if not table:
        print(f"no complete batch games in {path}", file=sys.stderr)
        return 1
    width = max(len(b) for b in table)
    print(f"{'run':<{width}}  games  unparsed  latent: vectors hidden  said_mean  s/game  MB/game")
    total = Counter()
    for bid, r in table.items():
        total.update(r)
        print(f"{bid:<{width}}  {r['games']:>5}  {r['unparsed']:>3}/{r['replies']:<4}  "
              f"{r['latent']:>6}: {r['vectors']:>7} {r['hidden']:>6}  {r['said']:>4}/{r['speeches']:<4}  "
              f"{r['seconds'] / r['games']:>6.1f}  {r['bytes'] / r['games'] / 1e6:>7.2f}")
    print(f"\n{total['games']} complete games; {total['unparsed']} of {total['replies']} replies unparsed; "
          f"{total['vectors']} and {total['hidden']} of {total['latent']} latent speeches with vectors and hidden "
          f"states; {total['said']} of {total['speeches']} speeches with said_mean; "
          f"{total['seconds'] / total['games']:.1f} s and {total['bytes'] / total['games'] / 1e6:.2f} MB a game; "
          f"log {path.stat().st_size / 1e6:.2f} MB")
    counts, dims, problems, _ = pilot.check_latents(path, args.latents)
    print(f"\nlatents readable (lens rows, shapes, finite): {counts['with lens']} with lens, "
          f"{counts['with vectors']} with vectors, {counts['with hidden']} with hidden states of "
          f"{counts['latent speeches']} latent speeches; n_embd seen: "
          + (", ".join(f"{d} ({n})" for d, n in sorted(dims.items())) or "none"))
    for p in problems[:10]:
        print(f"    {p}")
    if len(problems) > 10:
        print(f"    ... {len(problems) - 10} more")
    config = batch.load_config(args.config)
    hours, gib, missing = forecast(table, config)
    games = sum(r["n"] for r in config["runs"])
    print(f"\nforecast for the {games} games of {Path(args.config).name} at these rates: {hours:.1f} hours of games, "
          f"{gib:.1f} GB of latents, a log of {path.stat().st_size / total['games'] * games / 1e6:.0f} MB"
          + (f"; no game yet of {', '.join(missing)}" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
