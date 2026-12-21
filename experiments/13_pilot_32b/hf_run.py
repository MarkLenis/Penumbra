"""Every file of a cloud run on the team's Hugging Face repo, and back on the laptop: no archives to copy by hand.

    python experiments/13_pilot_32b/hf_run.py list configs/replace_reads.json   # what push would send (no network)
    python experiments/13_pilot_32b/hf_run.py push configs/replace_reads.json   # what cloud.ipynb does (HF_TOKEN)
    python experiments/13_pilot_32b/hf_run.py pull configs/replace_reads.json   # the laptop: download, put in place

A run's folder on the repo (HF_REPO) is named after the config's "name":

  <name>/games.jsonl                        the config's log
  <name>/<side log>                         SIDE_LOGS written next to it (labels, probes, kv_reads, phrase_reads,
                                            replace_reads)
  <name>/data/logs/<game_id>.txt            the engine log of each game of the config's batches, and the arrays written
  <name>/data/logs/latents/<game_id>.npz    under its id (PER_GAME: latents/, phrases/, kvline/, kvline/relay/,
                                            kvline/third/)
  <name>/smoke/games.jsonl, <side logs>     the smoke run (its games' arrays go to data/logs/ as above)
  <name>/reports/<step>.txt                 what the notebook printed at each step (the play, the smoke run, the
                                            summaries), written by tee() and run_report()

Only the games of the config's batches are sent, found by batch_id in the start events of the log and of the smoke
log, whatever else data/logs/ holds: on Colab it is the Drive folder that every run shares. A file whose content is
already on the hub is skipped by the hub (create_commit drops unchanged files), so push can run after every step.

pull downloads <name>/ (the hub's latest revision, or --revision) into data/logs/hf/runs/ and copies each file to
where the batch runner and the analysis read it: the log and side logs next to the config's "log", the smoke run to
data/logs/smoke/<name>/, the arrays and engine logs under data/logs/, the reports to data/logs/reports/<name>/. A
file that exists with other content is kept and reported; --force replaces it.
"""
import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HF_REPO = "PenumbraAdvAI/Penumbra"
REPO_TYPE = "model"
LOGS = ROOT / "data" / "logs"
SIDE_LOGS = ("labels.jsonl", "probes.jsonl", "kv_reads.jsonl", "phrase_reads.jsonl", "replace_reads.jsonl")
PER_GAME = ("{gid}.txt", "latents/{gid}.npz", "phrases/{gid}.npz", "kvline/{gid}.npz", "kvline/relay/{gid}.npz",
            "kvline/third/{gid}.npz")
CHUNK = 400  # files per commit


def smoke_log(cfg, logs=None):
    """The smoke run's scratch log of a config: its own folder, so that the side logs of two configs never mix."""
    return Path(logs or LOGS) / "smoke" / cfg["name"] / "games.jsonl"


def reports_dir(cfg, logs=None):
    return Path(logs or LOGS) / "reports" / cfg["name"]


def game_ids(log, batch_ids):
    """The game ids of these batches in a log, in order (start events)."""
    ids = []
    if Path(log).exists():
        with open(log, encoding="utf-8") as f:
            for line in f:
                if '"start"' not in line:
                    continue
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a half-written last line
                if e.get("type") == "start" and e.get("batch_id") in batch_ids:
                    ids.append(e["game_id"])
    return ids


def run_files(cfg, logs=None):
    """[(local path, path in the repo)] of everything a run has written so far (see the module docstring)."""
    logs, name = Path(logs or LOGS), cfg["name"]
    batches = {r["batch_id"] for r in cfg["runs"]}
    out, games = [], []
    for log, prefix in ((Path(cfg["log"]), name), (smoke_log(cfg, logs), f"{name}/smoke")):
        if log.exists():
            out.append((log, f"{prefix}/games.jsonl"))
        for side in SIDE_LOGS:
            if log.with_name(side).exists():
                out.append((log.with_name(side), f"{prefix}/{side}"))
        games += game_ids(log, batches)
    for gid in dict.fromkeys(games):
        for pattern in PER_GAME:
            rel = pattern.format(gid=gid)
            if (logs / rel).exists():
                out.append((logs / rel, f"{name}/data/logs/{rel}"))
    reports = reports_dir(cfg, logs)
    if reports.exists():
        out += [(p, f"{name}/reports/{p.relative_to(reports).as_posix()}") for p in sorted(reports.rglob("*"))
                if p.is_file()]
    return out


def token():
    """The Hugging Face token: $HF_TOKEN, else the Colab secret HF_TOKEN, else huggingface_hub's login. Never printed."""
    t = os.environ.get("HF_TOKEN")
    if not t:
        try:
            from google.colab import userdata

            t = userdata.get("HF_TOKEN")
        except Exception:
            t = None
    if not t:
        from huggingface_hub import get_token

        t = get_token()
    return t


def push(cfg, api=None, logs=None, message=None, out=print, seen=None):
    """Send the run's files to <name>/ on HF_REPO, in commits of up to CHUNK files. Returns the number of files.
    seen: a dict that a caller pushing again and again keeps; files unchanged since the push that recorded them there
    (size and modification time) are left out."""
    from huggingface_hub import CommitOperationAdd

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token())
    files = run_files(cfg, logs)
    stamps = {dst: (p.stat().st_size, p.stat().st_mtime_ns) for p, dst in files}
    if seen is not None:
        files = [(p, dst) for p, dst in files if seen.get(dst) != stamps[dst]]
    if not files:
        out(f"{cfg['name']}: nothing to send yet" if not seen else f"{cfg['name']}: nothing new to send")
        return 0
    size = sum(p.stat().st_size for p, _ in files)
    for k in range(0, len(files), CHUNK):
        ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)) for src, dst in files[k:k + CHUNK]]
        api.create_commit(repo_id=HF_REPO, repo_type=REPO_TYPE, operations=ops,
                          commit_message=message or f"{cfg['name']}: run files")
        if seen is not None:
            seen.update({dst: stamps[dst] for _, dst in files[k:k + CHUNK]})
    out(f"{cfg['name']}: {len(files)} files ({size / 1e6:.1f} MB) on https://huggingface.co/{HF_REPO}/tree/main/"
        f"{cfg['name']} (unchanged files are skipped by the hub)")
    return len(files)


def destination(cfg, rel, logs=None):
    """Where a file of the run's folder (path relative to <name>/) goes in the checkout; None for an unknown path."""
    logs, log = Path(logs or LOGS), Path(cfg["log"])
    parts = rel.split("/")
    if rel == "games.jsonl":
        return log
    if len(parts) == 1 and rel in SIDE_LOGS:
        return log.with_name(rel)
    if parts[0] == "smoke" and len(parts) == 2 and (parts[1] == "games.jsonl" or parts[1] in SIDE_LOGS):
        return smoke_log(cfg, logs).with_name(parts[1])
    if parts[:2] == ["data", "logs"] and len(parts) > 2:
        return logs.joinpath(*parts[2:])
    if parts[0] == "reports" and len(parts) > 1:
        return reports_dir(cfg, logs).joinpath(*parts[1:])
    return None


def same(a, b):
    a, b = Path(a), Path(b)
    if a.stat().st_size != b.stat().st_size:
        return False
    with open(a, "rb") as x, open(b, "rb") as y:
        while True:
            u, v = x.read(1 << 20), y.read(1 << 20)
            if u != v:
                return False
            if not u:
                return True


def place(cfg, src, logs=None, force=False, out=print):
    """Copy a downloaded run folder `src` (<cache>/<name>) into the checkout. Returns {"placed", "same", "kept",
    "unknown"}: lists of paths relative to src."""
    src = Path(src)
    res = {"placed": [], "same": [], "kept": [], "unknown": []}
    for p in sorted(src.rglob("*")):
        if not p.is_file() or ".cache" in p.relative_to(src).parts:
            continue
        rel = p.relative_to(src).as_posix()
        dst = destination(cfg, rel, logs)
        if dst is None:
            res["unknown"].append(rel)
            continue
        if dst.exists() and same(p, dst):
            res["same"].append(rel)
            continue
        if dst.exists() and not force:
            res["kept"].append(rel)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        res["placed"].append(rel)
    out(f"{cfg['name']}: {len(res['placed'])} files placed, {len(res['same'])} already there"
        + (f", {len(res['kept'])} kept because they differ (--force replaces them): {res['kept'][:5]}"
           if res["kept"] else "")
        + (f", {len(res['unknown'])} not placed (unknown path): {res['unknown'][:5]}" if res["unknown"] else ""))
    return res


def pull(cfg, revision=None, force=False, logs=None, cache=None, out=print):
    """Download <name>/ from HF_REPO into <cache>/<name> (default data/logs/hf/runs/) and place it (place())."""
    from huggingface_hub import snapshot_download

    cache = Path(cache or Path(logs or LOGS) / "hf" / "runs")
    snapshot_download(HF_REPO, repo_type=REPO_TYPE, revision=revision, allow_patterns=[f"{cfg['name']}/*"],
                      local_dir=str(cache), token=token())
    (cache / cfg["name"]).mkdir(parents=True, exist_ok=True)  # a run that is not on the hub yet
    return place(cfg, cache / cfg["name"], logs, force, out)


# ---- reports: what the notebook prints, kept as files next to the run ---------------------------------------------
def report_path(cfg, step, logs=None):
    p = reports_dir(cfg, logs) / f"{step}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def tee(cfg, step, logs=None, show=print):
    """An `out` for cloud.play(): prints each line and appends it to <reports>/<step>.txt."""
    path = report_path(cfg, step, logs)

    def out(line):
        show(line)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return out


def run_report(cfgs, step, cmd, logs=None, show=print):
    """Run a command from the repo root, print its output line by line as it comes, and write it to <reports>/<step>.txt
    of each config (one config, or a list: the gpu tests serve every config of a model). Returns the exit code."""
    cfgs = list(cfgs) if isinstance(cfgs, (list, tuple)) else [cfgs]
    with contextlib.ExitStack() as stack:
        files = [stack.enter_context(open(report_path(c, step, logs), "w", encoding="utf-8")) for c in cfgs]
        for f in files:
            f.write(f"$ {' '.join(map(str, cmd))}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        for line in proc.stdout:
            show(line.rstrip("\n"))
            for f in files:
                f.write(line)
                f.flush()
        return proc.wait()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("list", "push", "pull"))
    ap.add_argument("config", help="the batch config of the run, e.g. configs/replace_reads.json")
    ap.add_argument("--revision", help="pull: a commit of the hub repo instead of the latest")
    ap.add_argument("--force", action="store_true", help="pull: replace local files that differ")
    args = ap.parse_args(argv)
    from penumbra import batch

    cfg = batch.load_config(args.config)
    if args.action == "list":
        files = run_files(cfg)
        for src, dst in files:
            print(f"{dst}  <-  {src}")
        print(f"{len(files)} files")
    elif args.action == "push":
        push(cfg)
    else:
        res = pull(cfg, args.revision, args.force)
        return 1 if res["kept"] else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
