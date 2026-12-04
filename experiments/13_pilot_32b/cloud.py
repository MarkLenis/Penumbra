"""The machinery of cloud.ipynb: play any batch config on a rented or Colab GPU without losing games.

The notebook stays a list of short steps; what can go wrong lives here, where the tests reach it (tests/test_pilot_32b.py):

- machine()          the GPU (name, VRAM, compute capability), the RAM, and whether this is Colab
- link_log()         the config's log and data/logs/ (engine logs, latent vectors) become symlinks into a persistent
                     folder (Google Drive on Colab, the volume of a rented machine), so a lost session loses no games:
                     the batch runner resumes from the log
- materialize()      before a commit, the log becomes a real file again (git does not follow symlinks); relink()
                     after it
- llama_cpp_ok() / build_llama_cpp()
                     llama-cpp-python with CUDA for this GPU only, at the laptop's version; the wheel is kept in the
                     persistent folder, so the 10-20 min build runs once per GPU type
- fetch_model()      the config's GGUF from Hugging Face (repo from experiments/07_model_selection/models.json)
- build_llama_server() / llama_server() / label()
                     the reveal judge (#59, D12: the game's own model, Qwen3-32B, in llama-server): llama-server
                     built once per GPU type, started on the config's GGUF after the games, and reveal.py run on the log
- play()             penumbra-batch on the config, streamed; after the first complete game of every run, stops (as Ctrl+C
                     does: resumable) when a run parsed fewer replies than `stop_below`. With games and log: a smoke
                     run of the first N games of every run into a scratch log (--games, --log)
"""
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from penumbra.analysis.stats import load_batches  # noqa: E402

GIB = 2**30
LLAMA_CPP_TAG = "b11396"  # llama-server of the model selection (experiments/07_model_selection/colab.ipynb)
EXIT = {0: "all games done", 1: "a game failed: run the cell again to resume",
        2: "stopped on the VRAM budget: run again to resume, or raise budget_gib under a new batch name",
        3: "bad config or log", 130: "stopped: run the cell again to resume"}


def machine():
    """{"colab", "gpu", "vram_gib", "arch", "ram_gib"}; gpu None when there is no NVIDIA GPU."""
    import importlib.util

    info = {"colab": importlib.util.find_spec("google.colab") is not None, "gpu": None, "vram_gib": 0.0, "arch": None,
            "ram_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB, 1)
            if hasattr(os, "sysconf") else None}
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
                                       "--format=csv,noheader,nounits"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return info
    name, total, cap = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    info.update(gpu=name, vram_gib=round(int(total) / 1024, 1), arch=cap.replace(".", ""))
    return info


def tracked(repo, path):
    """Whether git tracks anything at or under path."""
    out = subprocess.run(["git", "-C", str(repo), "ls-files", "--", str(Path(path).relative_to(repo))],
                         capture_output=True, text=True)
    return bool(out.stdout.strip())


def _move_into(src, dst):
    """Merge src (a file or a folder) into dst. A file that exists on both sides keeps the larger copy (a log only
    grows) and the other is kept next to it as <name>.bak."""
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for child in src.iterdir():
            _move_into(child, dst / child.name)
        src.rmdir()
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        keep, other = (src, dst) if src.stat().st_size > dst.stat().st_size else (dst, src)
        if keep is src:
            shutil.move(str(dst), str(dst.with_name(dst.name + ".bak")))
            shutil.move(str(src), str(dst))
        else:
            shutil.move(str(other), str(dst.with_name(dst.name + ".bak")))
        return
    shutil.move(str(src), str(dst))


def _link(repo_path, persist_path, is_dir):
    """repo_path becomes a symlink to persist_path; what was at repo_path is moved there first."""
    repo_path, persist_path = Path(repo_path), Path(persist_path)
    if repo_path.is_symlink():
        if repo_path.resolve() == persist_path.resolve():
            return
        repo_path.unlink()
    elif repo_path.exists():
        _move_into(repo_path, persist_path)
    if is_dir:
        persist_path.mkdir(parents=True, exist_ok=True)
    else:
        persist_path.parent.mkdir(parents=True, exist_ok=True)
        persist_path.touch()
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    repo_path.symlink_to(persist_path, target_is_directory=is_dir)


def link_log(repo, log, persist):
    """Keep the config's log, what is written next to it (probes.jsonl) and data/logs/ in `persist`, under the same
    relative paths. The log's folder is linked as a whole when git tracks nothing in it, else only the log file.
    Returns the links made, as (repo path, persistent path)."""
    repo, log, persist = Path(repo), Path(log), Path(persist)
    links = []
    folder = log.parent
    if folder.resolve().is_relative_to(repo.resolve()) or folder.is_symlink():  # a log outside the repo stays put
        whole = not tracked(repo, folder) and folder != repo / "data"
        target = folder if whole else log
        _link(target, persist / target.relative_to(repo), whole)
        links.append((target, persist / target.relative_to(repo)))
    logs = repo / "data" / "logs"
    _link(logs, persist / "data" / "logs", True)
    links.append((logs, persist / "data" / "logs"))
    return links


def materialize(repo, log, persist):
    """Turn the linked log (or its folder) back into real files in the repo, for `git add`. Returns what was turned
    (the folder or the log), None when nothing was linked; relink() undoes it."""
    repo, log, persist = Path(repo), Path(log), Path(persist)
    for target in (log.parent, log):
        if target.is_symlink():
            src = persist / target.relative_to(repo)
            target.unlink()
            if src.is_dir():
                shutil.copytree(src, target)
            else:
                shutil.copy2(src, target)
            return target
    return None


def relink(repo, log, persist, target):
    """After the commit: drop the real copy materialize() made (`target`) and link the log to the persistent folder
    again, so that the next run writes there."""
    target = Path(target)
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    return link_log(repo, log, persist)


def llama_cpp_ok(version):
    """Whether llama-cpp-python `version` with GPU offload imports in a fresh interpreter."""
    code = ("import sys, llama_cpp; sys.exit(0 if llama_cpp.__version__ == %r and "
            "llama_cpp.llama_supports_gpu_offload() else 1)" % version)
    return subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


def nvcc():
    path = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else None)
    if not path:
        raise RuntimeError("no CUDA compiler (nvcc). On a rented GPU pick an image with the CUDA toolkit (a 'devel' "
                           "image, e.g. nvidia/cuda:12.4.1-devel-ubuntu22.04 or a PyTorch devel template).")
    return path


def build_llama_cpp(version, arch, wheel_root, out=print):
    """Install llama-cpp-python `version` built with CUDA for compute capability `arch` (e.g. "80" for an A100).
    The wheel is kept under wheel_root/<version>-cu<cuda>-sm<arch>-py<python>/ and reused."""
    if llama_cpp_ok(version):
        out(f"llama-cpp-python {version} with CUDA: installed")
        return
    compiler = nvcc()
    m = re.search(r"release (\d+)\.(\d+)", subprocess.check_output([compiler, "--version"], text=True))
    tag = f"{version}-cu{m.group(1)}{m.group(2)}-sm{arch}-py{sys.version_info.major}{sys.version_info.minor}"
    wheels = Path(wheel_root) / tag
    if not list(wheels.glob("llama_cpp_python-*.whl")):
        out(f"building llama-cpp-python {version} for sm_{arch} (10-20 min, once; the wheel goes to {wheels})")
        env = {**os.environ, "CMAKE_ARGS": f"-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES={arch}", "CUDACXX": compiler,
               "FORCE_CMAKE": "1"}
        subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "--no-binary", "llama-cpp-python",
                        f"llama-cpp-python=={version}", "-w", str(wheels)], env=env, check=True)
    whl = sorted(wheels.glob("llama_cpp_python-*.whl"))[-1]
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "llama-cpp-python"], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(whl)], check=True)
    if not llama_cpp_ok(version):
        raise RuntimeError(f"llama-cpp-python from {whl} does not import with GPU offload")
    out(f"llama-cpp-python {version} with CUDA: installed from {whl.name}")


def hf_repo(model):
    """The Hugging Face repo of a GGUF file name, from experiments/07_model_selection/models.json; None if absent."""
    models = json.loads((ROOT / "experiments" / "07_model_selection" / "models.json").read_text(encoding="utf-8"))
    return next((m["repo"] for m in models["models"].values() if m["file"] == model), None)


def fetch_model(model, models_dir, out=print):
    """Path of the config's GGUF: models/ or models_dir if it is there, else downloaded into models_dir. Sets
    PENUMBRA_MODELS_DIR, where the batch runner looks for a bare file name after models/."""
    from penumbra import batch

    os.environ["PENUMBRA_MODELS_DIR"] = str(models_dir)
    path = batch.model_path(model)
    if path.exists():
        return path
    repo = hf_repo(model)
    if repo is None:
        raise RuntimeError(f"{model} is not in experiments/07_model_selection/models.json: put it in {models_dir}")
    from huggingface_hub import hf_hub_download

    out(f"downloading {model} from {repo} into {models_dir}")
    hf_hub_download(repo, model, local_dir=str(models_dir))
    return batch.model_path(model)


def parse_rates(log, batch_ids):
    """{batch_id: (parsed replies, replies)} over the complete games of these batches in the log."""
    rates = {}
    if not Path(log).exists():
        return rates
    for batch_id, games in load_batches(log).items():
        if batch_id not in batch_ids:
            continue
        replies = [e for g in games for e in g if e["type"] in ("speech", "vote") and e.get("parsed_ok") is not None]
        rates[batch_id] = (sum(e["parsed_ok"] is True for e in replies), len(replies))
    return rates


def low_runs(rates, stop_below):
    return {b: f"{ok}/{n}" for b, (ok, n) in rates.items() if n and ok / n < stop_below}


def stop(proc):
    """What Ctrl+C does: the batch runner finishes nothing more and exits 130; a cut-off game is played again."""
    proc.send_signal(signal.SIGINT if os.name == "posix" else signal.SIGTERM)


def play(config, stop_below=0.8, out=print, runner=ROOT / "penumbra" / "batch.py", games=None, log=None):
    """Run the batch runner on the config, printing its lines. Once every run has a complete game in the log, stop
    if one parsed fewer than `stop_below` of its replies (0 turns the check off). Returns the exit code.
    games, log: a smoke run, the first `games` games of every run into the scratch log `log` (--games, --log).
    runner: the script to run (the tests use one that keeps the engine logs out of data/logs/)."""
    from penumbra import batch

    cfg = batch.load_config(config)
    ids = [r["batch_id"] for r in cfg["runs"]]
    extra = []
    if games:
        if not log:
            raise ValueError("a smoke run (games) needs a scratch log")
        extra = ["--games", str(games), "--log", str(log)]
    log = Path(log) if log else cfg["log"]
    proc = subprocess.Popen([sys.executable, "-u", str(runner), str(config), *extra], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    checked = not stop_below
    try:
        for line in proc.stdout:
            out(line.rstrip("\n"))
            if checked or not (line.startswith("[") or line.startswith("log:")):
                continue
            rates = parse_rates(log, ids)
            if len(rates) < len(ids):
                continue
            checked = True
            low = low_runs(rates, stop_below)
            if low:
                out(f"stopping: replies parsed below {stop_below:.0%} in {low}; look at the games before going on")
                stop(proc)
    except KeyboardInterrupt:
        stop(proc)
    code = proc.wait()
    out(f"exit {code}: {EXIT.get(code, 'see above')}")
    return code


def build_llama_server(arch, root, tag=LLAMA_CPP_TAG, out=print):
    """A static llama-server binary built with CUDA for compute capability `arch`, kept as root/llama-server-<tag>-sm<arch>
    and reused (about 7 min the first time)."""
    binary = Path(root) / f"llama-server-{tag}-sm{arch}"
    if binary.exists():
        return binary
    out(f"building llama-server {tag} for sm_{arch} (about 7 min, once; the binary goes to {binary})")
    binary.parent.mkdir(parents=True, exist_ok=True)
    log = binary.parent / f"build-{tag}-sm{arch}.log"
    log.write_text("", encoding="utf-8")
    env = {**os.environ, "CUDACXX": nvcc()}
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "llama.cpp"
        steps = [(["git", "clone", "-q", "--depth", "1", "--branch", tag, "https://github.com/ggml-org/llama.cpp",
                   str(src)], tmp),
                 # no web UI: the judges use the API only, and a shallow clone has build number 1, so the UI's
                 # download asks for version "b1" and fails (llama.cpp scripts/ui-assets.cmake)
                 (["cmake", "-B", "build", "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}", "-DLLAMA_CURL=OFF",
                   "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DBUILD_SHARED_LIBS=OFF",
                   "-DCMAKE_BUILD_TYPE=Release"], src),
                 (["cmake", "--build", "build", "--target", "llama-server", "-j", str(os.cpu_count() or 4)], src)]
        for cmd, cwd in steps:
            _logged(cmd, cwd, env, log, out)
        shutil.copy2(src / "build" / "bin" / "llama-server", binary)
    return binary


def _logged(cmd, cwd, env, log, out=print, tail=40):
    """Run cmd with its stdout and stderr appended to `log`; when it fails, show the error lines and the end of the log
    (a notebook does not show a subprocess's stderr) and raise."""
    with open(log, "a", encoding="utf-8") as sink:
        sink.write(f"$ {' '.join(map(str, cmd))}\n")
        sink.flush()
        code = subprocess.run(cmd, cwd=cwd, env=env, stdout=sink, stderr=subprocess.STDOUT).returncode
    if code:
        lines = Path(log).read_text(encoding="utf-8", errors="replace").splitlines()
        errors = [line for line in lines if re.search(r"\berror\b|Error \d|fatal", line, re.I)]
        out(f"{cmd[0]} {cmd[1]} failed with exit {code}; full log: {log}")
        if errors:
            out("error lines:\n" + "\n".join(errors[:30]))
        out(f"last {tail} lines:\n" + "\n".join(lines[-tail:]))
        raise RuntimeError(f"{' '.join(map(str, cmd[:3]))} failed with exit {code}; see {log}")
    return code


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def llama_server(binary, model, n_ctx=8192, log=None, timeout=900, out=print):
    """llama-server on `model`, all layers on the GPU, one slot of n_ctx; yields its URL and stops it afterwards.
    Start it only when no game is running: the game's model and the judge's do not fit one GPU together."""
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    sink = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
    proc = subprocess.Popen([str(binary), "-m", str(model), "-c", str(n_ctx), "-np", "1", "-ngl", "999",
                             "--host", "127.0.0.1", "--port", str(port)], stdout=sink, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {proc.returncode}" + (f"; see {log}" if log else ""))
            try:
                with urllib.request.urlopen(url + "/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if time.time() - t0 > timeout:
                raise RuntimeError(f"llama-server not ready after {timeout} s")
            time.sleep(2)
        out(f"judge: {Path(model).name} in llama-server at {url}")
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        if log:
            sink.close()


def label(log, server=None, mock=False):
    """reveal.py on a game log: J4 labels of every mafioso line and decoded latent, into labels.jsonl next to the log.
    Resumes (labels already there for this judge and prompt are skipped). Returns the exit code."""
    judge = ["--mock"] if mock else ["--server", server]
    return subprocess.run([sys.executable, str(ROOT / "penumbra" / "analysis" / "reveal.py"), str(log), *judge],
                          cwd=ROOT).returncode
