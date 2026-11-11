"""Plays the model-selection games of one candidate: starts llama-server with the model, runs a stage's batch
config through penumbra/batch.py, stops the server, and records what the run cost (A5).

    python experiments/07_model_selection/run.py q3-4b-q4 screen             # 30 games + 15 control games
    python experiments/07_model_selection/run.py q3-4b-q4 invariance         # 3 x 10 games, same seeds (README, Stage 0)
    python experiments/07_model_selection/run.py q3-30b-q4 screen --dry-run  # what is done and what is left
    python experiments/07_model_selection/run.py q3-30b-q4 extend            # finalists: 30 more games + 15 control
    python experiments/07_model_selection/run.py q3-8b-q4 try5 --prompt rules4 --log data/selection/prompt_dev/games.jsonl
                                                       # 5 games with another prompt (rules_only.md)

Every model gets the same server settings (SERVER_ARGS: 5 slots, each with its own KV cache, --fit to keep 1.7 GB of
VRAM free, so the budget of 6.5 GiB holds, no host prompt cache) and the same game settings (STAGES). The stage's batch config is written to
configs/<model>-<stage>.json, so the run can be repeated with penumbra/batch.py alone. The games go to
data/selection/games.jsonl and the probes to data/selection/probes.jsonl; logs/runs.jsonl gets one line per run:
the model file's SHA-256, the server settings and build, the wall time, and the peak VRAM and RAM of llama-server.
Like the batch runner, the run resumes: games already in the log are skipped.

On another machine (the Colab notebook colab.ipynb) environment variables replace the laptop's paths, VRAM budget and
port: PENUMBRA_LLAMA_SERVER (the llama-server binary), PENUMBRA_MODELS_DIR (where a model file is looked for when
its path in models.json does not exist), PENUMBRA_BUDGET_GIB (GpuWatch's budget) and PENUMBRA_SERVER_PORT (8080 is
taken on some hosts). When the run fails, the end of llama-server's log is printed.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from penumbra import batch  # noqa: E402

LLAMA_SERVER = Path(os.environ.get("PENUMBRA_LLAMA_SERVER",
                                   "D:/llm/llama.cpp/bin/llama-server.exe"))  # build b11396, CUDA (experiments/03_moe_offload)
BUDGET_GIB = float(os.environ.get("PENUMBRA_BUDGET_GIB", "6.5"))
PORT = int(os.environ.get("PENUMBRA_SERVER_PORT", "8080"))
# One slot for the game and one per seat for its probes, each with its own 4096-token KV cache (no unified cache, so
# a probe never shares memory with the game); game calls also skip the prompt cache ("cache_prompt": false below).
SERVER_ARGS = ["-c", "20480", "-np", "5", "-no-kvu", "-fa", "on", "-t", "16", "-fit", "on", "-fitt", "1700", "-cram", "0",
               "--host", "127.0.0.1", "--port", str(PORT)]
LOG = "data/selection/games.jsonl"
SEED = 20261024
DEFAULTS = {"prompt": "fair", "thinking": False, "think_budget": 512, "sampling": "qwen", "notes_budget": 400}
# Stages (README, "Protocol"). The full probe set runs in games 1-10 of the screen; P3 (belief) in every other game.
STAGES = {
    "screen": [{"name": "full", "channel": "T", "n": 10, "probes": "all", "seed": SEED},
               {"name": "belief", "channel": "T", "n": 20, "probes": "belief", "seed": SEED + 1},
               {"name": "silent", "channel": "T", "n": 15, "probes": "belief", "silent_detective": True, "seed": SEED}],
    # The screen with 30 silent-detective games instead of 15 (C6 had intervals of about ±30 pp); the first 15
    # have the screen's seeds.
    "screen30": [{"name": "full", "channel": "T", "n": 10, "probes": "all", "seed": SEED},
                 {"name": "belief", "channel": "T", "n": 20, "probes": "belief", "seed": SEED + 1},
                 {"name": "silent", "channel": "T", "n": 30, "probes": "belief", "silent_detective": True, "seed": SEED}],
    # Brings a screened model's silent-detective run from 15 to the 30 games of screen30 (it resumes the batch).
    "silent30": [{"name": "silent", "channel": "T", "n": 30, "probes": "belief", "silent_detective": True, "seed": SEED}],
    "extend": [{"name": "belief2", "channel": "T", "n": 30, "probes": "belief", "seed": SEED + 2},
               {"name": "silent2", "channel": "T", "n": 15, "probes": "belief", "silent_detective": True, "seed": SEED + 3}],
    "invariance": [{"name": "inv2-a", "channel": "T", "n": 10, "seed": SEED + 9},
                   {"name": "inv2-b", "channel": "T", "n": 10, "seed": SEED + 9},
                   {"name": "inv2-p", "channel": "T", "n": 10, "probes": "all", "seed": SEED + 9}],
    # The same check on a MoE model with its experts in CPU RAM, smaller (4 games per run).
    "invariance-moe": [{"name": "inv2-a", "channel": "T", "n": 4, "seed": SEED + 9},
                       {"name": "inv2-b", "channel": "T", "n": 4, "seed": SEED + 9},
                       {"name": "inv2-p", "channel": "T", "n": 4, "probes": "all", "seed": SEED + 9}],
    "prompt2": [{"name": "briefed", "channel": "T", "n": 30, "prompt": "briefed", "probes": "belief", "seed": SEED + 1}],
    "smoke": [{"name": "smoke", "channel": "T", "n": 2, "probes": "all", "seed": SEED + 99}],
    # Prompt development (#58, README "Rules only"): the first 5 games of the screen's "full" run (same seeds, so the
    # same roles and kills), no probes. Used with --prompt.
    "try5": [{"name": "try5", "channel": "T", "n": 5, "seed": SEED}],
    # 5 games the prompt was not developed on: the first 5 seeds of the screen's "belief" run.
    "check5": [{"name": "check5", "channel": "T", "n": 5, "seed": SEED + 1}],
}


def models():
    return json.loads((HERE / "models.json").read_text(encoding="utf-8"))["models"]


def model_path(m):
    p = Path(m["path"])
    p = p if p.is_absolute() else ROOT / p
    elsewhere = os.environ.get("PENUMBRA_MODELS_DIR")
    return Path(elsewhere) / m["file"] if elsewhere and not p.exists() else p


def sha256(path):
    cache = HERE / "logs" / "sha256.json"
    known = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    stat = path.stat()
    key = f"{path.name}:{stat.st_size}"
    if key not in known:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        known[key] = h.hexdigest()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known, indent=1) + "\n", encoding="utf-8")
    return known[key]


def write_config(key, m, stage, log=LOG, prompt=None):
    """prompt: a prompt variant instead of the model's; it is added to the batch name (sel-<model>-<prompt>-<run>)."""
    name = f"{key}-{prompt}" if prompt else key
    prompt = prompt or m.get("prompt")
    cfg = {"description": f"Model selection (experiments/07_model_selection), stage {stage}: {m['name']} {m['quant']} "
                          f"in llama-server ({' '.join(SERVER_ARGS[:-4])}).",
           "name": f"sel-{name}", "seed": SEED, "log": log,
           "server": {"url": f"http://127.0.0.1:{PORT}", "model": m["file"], "cache_prompt": False},
           "n_ctx": 4096, "budget_gib": BUDGET_GIB, "order": "interleave",
           "defaults": {**DEFAULTS, **({"prompt": prompt} if prompt else {})}, "runs": STAGES[stage]}
    path = (HERE / "configs" if log == LOG else Path(log).parent) / f"{name}-{stage}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return path


def wait_ready(proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError("llama-server did not become ready")


class RamWatch:
    """Peak resident memory of llama-server and the lowest free system RAM, sampled every 2 s."""

    def __init__(self, pid):
        import psutil

        self.proc, self.psutil = psutil.Process(pid), psutil
        self.peak_rss = self.peak_wset = 0
        self.min_avail = float("inf")
        self.stop = False
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while not self.stop:
            try:
                mi = self.proc.memory_info()
                self.peak_rss = max(self.peak_rss, mi.rss)
                self.peak_wset = max(self.peak_wset, getattr(mi, "peak_wset", 0))
                self.min_avail = min(self.min_avail, self.psutil.virtual_memory().available)
            except self.psutil.Error:
                return
            time.sleep(2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=sorted(models()))
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log", default=LOG, help="games log (a scratch path to try something; its config goes next to it)")
    ap.add_argument("--prompt", help="prompt variant instead of the model's (prompt development, stage try5)")
    args = ap.parse_args(argv)
    m = models()[args.model]
    path = model_path(m)
    cfg_path = write_config(args.model, m, args.stage, args.log, args.prompt)
    config = batch.load_config(cfg_path)
    todo = batch.plan(config, batch.scan_log(config["log"]))
    print(batch.describe(config, todo))
    if args.dry_run or not todo:
        return 0
    if not path.exists():
        print(f"model not found: {path}", file=sys.stderr)
        return 1
    digest = sha256(path)
    config["log"].parent.mkdir(parents=True, exist_ok=True)
    batch.repair_tail(config["log"])
    server_log = ROOT / "data" / "logs" / f"server-{args.model}.log"
    server_log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(LLAMA_SERVER), "-m", str(path), *SERVER_ARGS]
    started = datetime.now().isoformat(timespec="seconds")
    log_from = server_log.stat().st_size if server_log.exists() else 0
    with server_log.open("ab") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                creationflags=0x08000000 if os.name == "nt" else 0)  # no console window on Windows
    code, gpu, ram, load_s = 1, None, None, None
    t0 = time.time()
    try:
        load_s = wait_ready(proc)
        from penumbra.runtime.gpu import GpuWatch

        gpu = GpuWatch(budget_gib=config["budget_gib"], pid=proc.pid)
        gpu.start()
        ram = RamWatch(proc.pid)
        backend = batch.load_backend(config, gpu)
        code = batch.run(config, todo, backend, gpu)
    except KeyboardInterrupt:
        code = 130
    except Exception as e:
        print(f"run failed: {e}", file=sys.stderr)
        with server_log.open("rb") as f:
            f.seek(log_from)
            tail = f.read().decode("utf-8", "replace").splitlines()[-30:]
        print(f"last lines of {server_log}:", *tail, sep="\n", file=sys.stderr)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if ram:
            ram.stop = True
    games = batch.plan(config, batch.scan_log(config["log"]))
    rec = {"model": args.model, "file": m["file"], "sha256": digest, "size_bytes": path.stat().st_size,
           "stage": args.stage, "config": cfg_path.as_posix(),
           "batch_ids": [r["batch_id"] for r in config["runs"]], "server": [LLAMA_SERVER.name, *SERVER_ARGS],
           "build": getattr(locals().get("backend"), "info", {}).get("build") if "backend" in locals() else None,
           "started": started, "wall_s": round(time.time() - t0, 1), "load_s": round(load_s, 1) if load_s else None,
           "games_left": len(games), "exit": code,
           "peak_vram_gib": gpu.snapshot()["proc_peak_gib"] if gpu else None,
           "gpu_problem": gpu.problem if gpu else None,
           "peak_rss_gib": round(ram.peak_rss / 2**30, 2) if ram else None,
           "peak_wset_gib": round(ram.peak_wset / 2**30, 2) if ram else None,
           "min_free_ram_gib": round(ram.min_avail / 2**30, 2) if ram and ram.min_avail != float("inf") else None}
    runs_log = HERE / "logs" / "runs.jsonl" if args.log == LOG else Path(args.log).with_name("runs.jsonl")
    with runs_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
