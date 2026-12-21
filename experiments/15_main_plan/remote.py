"""Play the main batch (#17) on a Colab runtime that was created through the Colab API, without the notebook and
without Google Drive. The checkpoint of 15 November was played this way (README.md here, "Checkpoint").

    HF_TOKEN=... nohup python -u experiments/15_main_plan/remote.py play smoke 2 > /content/run_main.log 2>&1 &   # scratch log
    HF_TOKEN=... nohup python -u experiments/15_main_plan/remote.py play main 24 > /content/run_main.log 2>&1 &   # the checkpoint
    HF_TOKEN=... nohup python -u experiments/15_main_plan/remote.py play main > /content/run_main.log 2>&1 &   # every game left
    HF_TOKEN=... nohup python -u experiments/15_main_plan/remote.py sync > /content/sync.log 2>&1 &   # every 3 minutes
    HF_TOKEN=... python experiments/15_main_plan/remote.py sync once

play: cloud.play (experiments/13_pilot_32b/cloud.py) on configs/main.json, the model from $PENUMBRA_MODELS_DIR
(default /content/models). "main N" is the plan's checkpoint call: the first N games of every run into the config's
log, which a later "play main" resumes. Prints RUN_EXIT <code> at the end. When a run of the config sets replace_reads
(the silent L-16 run, since 21 December 2026), the donors' latents are first downloaded and checked
(experiments/20_replacement/donors.py; this is what play needs HF_TOKEN for).

sync: the log, the side logs next to it (replace_reads.jsonl), data/logs/ (engine logs, latents) and the run's output
go to the team's Hugging Face repo under main/, then a status file (complete games per run, the tail of the run's
output, GPU memory) to main/reports/status.txt. The uploads come first: a status that fails must not keep the games on
the runtime. Stop it with an empty file /content/STOP_SYNC.

Why not the notebook: a runtime created through the API has no browser tab and no Drive, and Colab removes it about
20 minutes after the last API call; a background process or a busy kernel does not keep it. Call the API at least
every 10 minutes while the games play (8 minutes was used), and keep the sync on, so that a removed runtime loses at
most 3 minutes of games; the batch runner then resumes from the log on the next runtime (download main/games.jsonl,
main/replace_reads.jsonl and main/data/logs/ into the checkout first).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "13_pilot_32b"))

CONFIG = ROOT / "configs" / "main.json"
DONORS = ROOT / "experiments" / "20_replacement" / "donors.py"
SIDE_LOGS = ("replace_reads.jsonl",)
HF_REPO = "PenumbraAdvAI/Penumbra"
RUN_LOG = Path(os.environ.get("PENUMBRA_RUN_LOG", "/content/run_main.log"))
STOP = Path("/content/STOP_SYNC")
EVERY = 180


def stamp(line):
    print(time.strftime("%H:%M:%S"), line, flush=True)


def fetch_donors(cfg):
    """The vectors that replace_reads puts in the mafioso's place, when a run of the config sets it."""
    if any(r["settings"]["replace_reads"] for r in cfg["runs"]):
        for step in ("--download", "--check"):
            subprocess.run([sys.executable, str(DONORS), step], check=True)


def play(mode, games=None):
    import cloud
    from penumbra import batch

    os.environ.setdefault("PENUMBRA_MODELS_DIR", "/content/models")
    cfg = batch.load_config(CONFIG)
    fetch_donors(cfg)
    log = ROOT / "data" / "logs" / "smoke" / "main.jsonl" if mode == "smoke" else cfg["log"]
    code = cloud.play(CONFIG, 0.8, out=stamp, games=games, log=log if games else None)
    print("RUN_EXIT", code, flush=True)
    return code


def status(log):
    """Complete games per run, the tail of the run's output and the GPU's memory, as text."""
    from penumbra import batch

    lines = [time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())]
    if log.exists():
        done = {}
        for (bid, _), g in batch.scan_log(log).items():
            if g["complete"]:
                done[bid] = done.get(bid, 0) + 1
        lines += [f"{n:4d}  {b}" for b, n in done.items()] + [f"{sum(done.values())} complete games"]
    if RUN_LOG.exists():
        lines += ["", RUN_LOG.name] + [l for l in RUN_LOG.read_text().splitlines() if "llama_context" not in l][-15:]
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
    except OSError:
        gpu = "no nvidia-smi"
    return "\n".join(lines + ["", gpu])


def sync_once(api, log, tag):
    if log.exists():
        api.upload_file(path_or_fileobj=str(log), path_in_repo="main/games.jsonl", repo_id=HF_REPO,
                        commit_message="main: log")
    for side in (log.with_name(name) for name in SIDE_LOGS):
        if side.exists():
            api.upload_file(path_or_fileobj=str(side), path_in_repo=f"main/{side.name}", repo_id=HF_REPO,
                            commit_message=f"main: {side.name}")
    if (ROOT / "data" / "logs").exists():
        api.upload_folder(folder_path=str(ROOT / "data" / "logs"), path_in_repo="main/data/logs", repo_id=HF_REPO,
                          ignore_patterns=["hf/**"],  # what was downloaded from there, the donors included
                          commit_message="main: engine logs and latents")
    if RUN_LOG.exists():
        api.upload_file(path_or_fileobj=str(RUN_LOG), path_in_repo=f"main/reports/run_main_{tag}.log",
                        repo_id=HF_REPO, commit_message="main: run log")
    api.upload_file(path_or_fileobj=status(log).encode(), path_in_repo="main/reports/status.txt", repo_id=HF_REPO,
                    commit_message="main: status")


def sync(once=False):
    from huggingface_hub import HfApi
    from penumbra import batch

    api = HfApi(token=os.environ["HF_TOKEN"])  # from the environment: never written to a file or a log
    log, tag = batch.load_config(CONFIG)["log"], time.strftime("%m%d-%H%M", time.gmtime())
    if once:
        sync_once(api, log, tag)
        stamp("synced")
        return 0
    while not STOP.exists():
        try:
            sync_once(api, log, tag)
            stamp("synced")
        except Exception as e:  # the network or the hub: try again in 3 minutes, the games go on
            stamp(f"sync failed: {repr(e)[:300]}")
        time.sleep(EVERY)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["play"] and len(argv) in (2, 3) and argv[1] in ("smoke", "main") and (len(argv) == 3 or argv[1] == "main"):
        return play(argv[1], int(argv[2]) if len(argv) == 3 else None)
    if argv in (["sync"], ["sync", "once"]):
        return sync(once=argv == ["sync", "once"])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
