"""Play batch configs on a cloud GPU with one command, from a bare checkout to the verdict: no notebook, no Drive.

    HF_TOKEN=... python experiments/13_pilot_32b/cloud_run.py configs/named_player.json configs/third_agent.json
    nohup python -u experiments/13_pilot_32b/cloud_run.py configs/named_player.json > /content/run.log 2>&1 &

The same command starts a run and resumes one, on the same machine or on a new one. In order:

  1. the machine: a CUDA GPU; the packages; llama-cpp-python with CUDA (built once, 10-20 min; --wheels keeps it)
  2. the token: it must be able to write to the team's Hugging Face repo. It is read from $HF_TOKEN (or the Colab
     secret) and never printed or written to a file. --no-push plays without sending anything: what the machine holds is
     then lost with the machine
  3. what an earlier session sent of these runs comes back (hf_run.pull), so the batch runner plays what is left
  4. the model (--models), checked against the GPU and the RAM; the donor vectors of the replacement reads, checked
     against the frozen sha1
  5. the gpu tests of the reads that the configs use, whole games included: a failure stops here
  6. a smoke run of --smoke games of every run, into a scratch log, and the time the run will take
  7. the games. Every SYNC seconds the new files go to Hugging Face
  8. the analysis of the runs that have one (ANALYSES): <name>/reports/verdict.txt

Every step prints to stdout and to the run's reports/ folder. --hours is the limit for the whole session: past it the
batch runner is stopped as by Ctrl+C, everything is sent, and the exit code is 4. Exit 0: every game is played and read.

Where it runs. On a Colab runtime made through the Colab API or its MCP server there is no tab and no Drive, and an idle
runtime is removed (about 20 minutes after the last API call on 15 November 2026, experiments/15_main_plan/remote.py):
start it with nohup and call the API at least every 10 minutes, for example to read the end of the log. From a phone:
phone.ipynb, which runs this command in one cell. A removed runtime loses at most SYNC seconds of games.
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

LLAMA_CPP_PYTHON = "0.3.16"  # the version of every earlier run
SYNC = 180
STOP_BELOW = 0.8  # after one game of every run: stop when a run parsed fewer of its replies
PACKAGES = ("gguf", "nvidia-ml-py", "huggingface_hub", "pytest")
# the donors of a replace_set: the file that experiments/20_replacement/donors.py downloads and checks
DONORS = {"messages": "experiments/20_replacement/donors.json", "names": "experiments/27_named_player/donors.json"}
# config name -> its analysis; the smoke run adds --min-games 1
ANALYSES = {"named_player": ["experiments/27_named_player/analyse.py"],
            "third_agent": ["experiments/28_third_agent/analyse.py"],
            "replacement": ["experiments/20_replacement/analyse.py", "--stage", "1"]}
TIMED_OUT = 4


class Stop(Exception):
    """A step failed: the message says what to look at."""


def say(line):
    print(time.strftime("%H:%M:%S"), line, flush=True)


def gpu_test_names(settings):
    """The -k names of the whole-game gpu tests for the reads a run uses (tests/test_latent_engine_gpu.py)."""
    names = []
    if settings.get("replace_reads"):
        names.append("named_player" if settings.get("replace_set") == "names" else "replacement")
    if settings.get("phrase_reads"):
        names.append("phrase")
    if settings.get("kv_third"):
        names.append("third_agent")
    return names


def donor_files(cfgs):
    sets = {r["settings"].get("replace_set") or "messages" for c in cfgs for r in c["runs"]
            if r["settings"].get("replace_reads")}
    return [DONORS[s] for s in sorted(sets)]


def within(deadline, out, clock=time.monotonic):
    """An `out` for cloud.play() that stops the batch runner past the deadline: play() answers KeyboardInterrupt by
    stopping it, and the batch runner prints a line per game, so a run ends at most one game late."""
    fired = []

    def line(text):
        out(text)
        if not fired and clock() > deadline:
            fired.append(True)
            out("the session's time limit is reached: stopping; the same command resumes")
            raise KeyboardInterrupt
    return line


class Sender:
    """Sends a run's new files to Hugging Face, on demand and every SYNC seconds while the games play."""

    def __init__(self, hf_run, api, every=SYNC, out=say):
        self.hf_run, self.api, self.every, self.out = hf_run, api, every, out
        self.seen, self.lock = {}, threading.Lock()

    def send(self, cfg, message, must=False):
        """One push; a failure is printed and tried again by the next one, unless `must`."""
        if self.api is None:
            return
        try:
            with self.lock:
                self.hf_run.push(cfg, api=self.api, message=f"{cfg['name']}: {message}", out=self.out, seen=self.seen)
        except Exception as e:  # the network, the hub, or a file that grew while it was read
            if must:
                raise Stop(f"Hugging Face refused the files of {cfg['name']}: {repr(e)[:300]}") from None
            self.out(f"not sent, the next push tries again: {repr(e)[:200]}")

    def during(self, cfg, work):
        """work(), with a push every `every` seconds beside it."""
        done = threading.Event()

        def loop():
            while not done.wait(self.every):
                self.send(cfg, "games so far")
        t = threading.Thread(target=loop, daemon=True)
        t.start()
        try:
            return work()
        finally:
            done.set()
            t.join()


def setup(wheels):
    """Step 1. Returns cloud.machine()."""
    import cloud

    info = cloud.machine()
    if not info["gpu"]:
        raise Stop("no NVIDIA GPU here (Colab: Runtime > Change runtime type > A100 GPU)")
    say(f"{info['gpu']}, {info['vram_gib']} GiB, RAM {info['ram_gib']} GiB")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT), *PACKAGES], check=True)
    cloud.build_llama_cpp(LLAMA_CPP_PYTHON, info["arch"], wheels, out=say)
    return info


def hub(hf_run):
    """Step 2: an API that can write to the repo; Stop otherwise."""
    from huggingface_hub import HfApi

    token = hf_run.token()
    if not token:
        raise Stop("no HF_TOKEN: a Hugging Face token with write access (or --no-push, which keeps nothing)")
    os.environ["HF_TOKEN"] = token  # for the scripts started below
    api = HfApi(token=token)
    if ((api.whoami().get("auth") or {}).get("accessToken") or {}).get("role") == "read":
        raise Stop("HF_TOKEN can only read: it needs write access")
    return api


def step(hf_run, cfgs, name, cmd, stop=True):
    """A command whose output goes to every config's reports/<name>.txt."""
    if hf_run.run_report(cfgs, name, [sys.executable, *cmd], show=say) and stop:
        raise Stop(f"{name} failed: see above")


def smoke(cloud, hf_run, cfg, games, sender, out):
    """Step 6 for one config."""
    from penumbra.analysis.stats import load_batches

    log = hf_run.smoke_log(cfg)
    code = cloud.play(cfg["path"], STOP_BELOW, out=out, games=games, log=log)
    if code:
        sender.send(cfg, "smoke run")
        raise Stop(f"the smoke run of {cfg['name']} ended with exit {code}")
    walls = [w for b in load_batches(log).values() for g in b if (w := g[-1].get("wall_seconds"))]
    if walls:
        n = sum(r["n"] for r in cfg["runs"])
        out(f"{cfg['name']}: {sum(walls) / len(walls):.0f} s a game, so about {n * sum(walls) / len(walls) / 3600:.1f} h "
            f"for {n} games")
    if cfg["name"] in ANALYSES:
        step(hf_run, cfg, "smoke_verdict", [*ANALYSES[cfg["name"]], "--log", str(log), "--min-games", "1"])
    sender.send(cfg, "smoke run")


def run(args):
    deadline = time.monotonic() + args.hours * 3600
    info = setup(args.wheels)
    import cloud
    import hf_run
    from penumbra import batch

    cfgs = []
    for c in args.configs:
        cfg = batch.load_config(c)
        cfg["path"] = str(Path(c).resolve())
        cfgs.append(cfg)
    sender = Sender(hf_run, None if args.no_push else hub(hf_run))
    head = subprocess.run(["git", "-C", str(ROOT), "log", "--oneline", "-1"], capture_output=True, text=True).stdout.strip()
    for cfg in cfgs:
        if not args.no_push:
            hf_run.pull(cfg, out=say)
        hf_run.tee(cfg, "session", show=say)(f"{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} {cfg['path']} at "
                                             f"{head}, {info['gpu']}")
        sender.send(cfg, "session start", must=True)
        step(hf_run, cfg, "plan", ["penumbra/batch.py", cfg["path"], "--dry-run"])
    for model in dict.fromkeys(cfg["model"] for cfg in cfgs):
        users = [cfg for cfg in cfgs if cfg["model"] == model]
        path = cloud.fetch_model(model, args.models, out=say)
        step(hf_run, users, "model", ["experiments/13_pilot_32b/check_model.py", str(path), "--n-ctx",
                                      str(max(c["n_ctx"] for c in users)), "--vram-gib", str(info["vram_gib"]),
                                      "--ram-gib", str(info["ram_gib"])])
        for f in donor_files(users):
            step(hf_run, users, f"donors_{Path(f).parent.name[:2]}",
                 ["experiments/20_replacement/donors.py", "--out", f, "--download", "--check"])
        names = sorted({n for c in users for r in c["runs"] for n in gpu_test_names(r["settings"])})
        if names and not args.no_tests:
            step(hf_run, users, "gpu_tests", ["-m", "pytest", "-q", "-s", "--model", str(path), "-m", "gpu", "-k",
                                              " or ".join(names), "tests/test_latent_engine_gpu.py"])
    if args.smoke:
        for cfg in cfgs:
            smoke(cloud, hf_run, cfg, args.smoke, sender, hf_run.tee(cfg, "smoke", show=say))
    left = []
    for cfg in cfgs:
        out = hf_run.tee(cfg, "play", show=say)
        if time.monotonic() > deadline:
            out(f"{cfg['name']}: not started, the session's time limit is reached")
            left.append(cfg["name"])
            continue
        code = sender.during(cfg, lambda: cloud.play(cfg["path"], STOP_BELOW, out=within(deadline, out)))
        if code:
            left.append(cfg["name"])
        elif cfg["name"] in ANALYSES:
            step(hf_run, cfg, "verdict", [*ANALYSES[cfg["name"]], "--log", str(cfg["log"])], stop=False)
        sender.send(cfg, "end of the session")
    if left:
        say(f"not finished: {', '.join(left)}. The same command resumes.")
        return TIMED_OUT if time.monotonic() > deadline else 1
    say("every game is played")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="batch configs, played in this order")
    ap.add_argument("--smoke", type=int, default=2, help="games of every run in the smoke run (0: none)")
    ap.add_argument("--hours", type=float, default=5.0, help="the session's time limit")
    ap.add_argument("--no-tests", action="store_true", help="skip the gpu tests (a resumed session)")
    ap.add_argument("--no-push", action="store_true", help="send nothing to Hugging Face")
    ap.add_argument("--models", type=Path, default=ROOT.parent / "models", help="where the GGUF is kept")
    ap.add_argument("--wheels", type=Path, default=ROOT.parent / "wheels", help="where the built llama-cpp-python is kept")
    args = ap.parse_args(argv)
    code = 1
    try:
        code = run(args)
    except Stop as e:
        say(f"STOPPED: {e}")
    print("RUN_EXIT", code, flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
