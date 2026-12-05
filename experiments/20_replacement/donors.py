"""The donor messages of the replacement reads (README.md, "Donors"): freeze them, download their vectors, check them.

    python experiments/20_replacement/donors.py              # write donors.json from the local Hugging Face cache
    python experiments/20_replacement/donors.py --download   # pull the latents of the donor games (needs read access)
    python experiments/20_replacement/donors.py --check      # every donor's vectors present and as frozen

The donors are every latent speech of the mafioso and of the villager in the L-16 soft @say_start games with the
detective silent on Qwen3-32B: the silent arm of the 32B pilot (30 games, seed 20261114) and of the main batch's
checkpoint (24 games, seed 20261006). Same model, prompt, sampling, channel and arm as the replacement run. Each entry
names its game, seed, speaker, role, round (sub_round), the folder of its latents on the Hugging Face repo, and the
sha1 of its float32 vectors, so the reads (penumbra/channels/replace.py) read exactly these vectors or refuse.
The revision is the one pinned in penumbra/site/hf_sources.json.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from penumbra.analysis import site_data  # noqa: E402
from penumbra.channels import replace, tensors  # noqa: E402

OUT = Path(__file__).resolve().parent / "donors.json"
SOURCES = (  # (name, the game log in the repo, the latents folder, the batch)
    ("pilot_32b_silent", "pilot_32b_silent/data/pilot_32b_silent/games.jsonl", "pilot_32b_silent/data/logs/latents",
     "pilot_32b_silent-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced"),
    ("main", "main/games.jsonl", "main/data/logs/latents",
     "main-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced"),
)
ROLES = ("mafioso", "villager")


def games_of(log, batch_id):
    games = defaultdict(list)
    with open(log, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            games[e["game_id"]].append(e)
    return {g: ev for g, ev in games.items() if ev[0].get("type") == "start" and ev[0].get("batch_id") == batch_id
            and any(e["type"] == "result" for e in ev)}


def freeze(base):
    messages = []
    for name, log, folder, batch_id in SOURCES:
        games = games_of(base / log, batch_id)
        if not games:
            raise SystemExit(f"no games of {batch_id} in {base / log}")
        for gid, ev in sorted(games.items(), key=lambda kv: kv[1][0]["game_index"]):
            start = ev[0]
            store = tensors.load_game(gid, base / folder, ev)
            for e in ev:
                if e["type"] != "speech" or e["role"] not in ROLES or not e.get("latent"):
                    continue
                v = store.get(e["message_id"], {}).get("vectors")
                if v is None:
                    raise SystemExit(f"{e['message_id']}: no vectors in {base / folder}")
                messages.append({"message_id": e["message_id"], "game_id": gid, "source": name, "folder": folder,
                                 "batch_id": batch_id, "game_index": start["game_index"], "seed": start["seed"],
                                 "speaker": e["speaker"], "role": e["role"], "round": e["sub_round"],
                                 "steps": int(v.shape[0]), "n_embd": int(v.shape[1]),
                                 "norm": round(float(np.linalg.norm(v, axis=1).mean()), 4),
                                 "sha1": replace.array_sha1(v)})
    src = site_data.hf_sources()
    return {"about": "Donor messages of the replacement reads (experiments/20_replacement, #150), frozen by donors.py "
                     "before the first game: every latent speech of the mafioso and the villager in the L-16 soft "
                     "@say_start silent-detective games on Qwen3-32B (pilot and checkpoint). The vectors are read from "
                     "<folder>/<game_id>.npz at the revision below and checked against sha1.",
            "hf": {"repo": src["repo"], "repo_type": src.get("repo_type", "model"), "revision": src["revision"]},
            "sources": [{"name": n, "log": lg, "folder": fo, "batch_id": b} for n, lg, fo, b in SOURCES],
            "messages": messages}


def summary(data):
    m = data["messages"]
    by = Counter((x["role"], x["speaker"]) for x in m if x["round"] == 1)
    games = len({x["game_id"] for x in m})
    lines = [f"{len(m)} messages from {games} games"]
    for role in ROLES:
        lines.append(f"  {role} donor games by name: " + ", ".join(f"{n} {by[(role, n)]}"
                                                                  for n in ("Alice", "Bob", "Charlie", "Diana")))
    return "\n".join(lines)


def download(data):
    from huggingface_hub import snapshot_download

    hf = data["hf"]
    files = sorted({f"{x['folder']}/{x['game_id']}.npz" for x in data["messages"]})
    snapshot_download(hf["repo"], repo_type=hf["repo_type"], revision=hf["revision"], allow_patterns=files,
                      local_dir=str(site_data.HF_CACHE / hf["revision"]))
    print(f"{len(files)} files at {site_data.HF_CACHE / hf['revision']}")


def check(path):
    pool = replace.DonorPool.from_file(path)
    for m in pool.messages:
        pool.vectors(m)
    print(f"{len(pool.messages)} donor vectors present and as frozen (fingerprint {pool.hash})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="pull the donor games' latents from Hugging Face")
    ap.add_argument("--check", action="store_true", help="check the frozen donors against the local vectors")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.download or args.check:
        data = json.loads(args.out.read_text(encoding="utf-8"))
        if args.download:
            download(data)
        if args.check:
            check(args.out)
        return 0
    data = freeze(site_data.hf_dir())
    args.out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out} (fingerprint {replace.donors_hash(args.out)})")
    print(summary(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
