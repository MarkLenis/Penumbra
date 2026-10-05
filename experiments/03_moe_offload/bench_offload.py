"""Smoke 2, part 3: Qwen3.6-35B-A3B on an 8 GB laptop GPU, expert weights in CPU RAM (llama.cpp).

Each llama.cpp placement is run with llama-bench (pp = prompt processing, tg = token generation) while we
sample the process's RAM (psutil), the GPU's dedicated memory (nvidia-smi) and the process's *shared*
GPU memory (Windows counters via gpu_sampler.ps1). Shared memory > 0 means the driver silently spilled
VRAM into system RAM (this laptop has CUDA sysmem fallback on; see experiments/01_latentmas_feasibility).

    python experiments\\03_moe_offload\\bench_offload.py scan       # how many expert layers fit on the GPU
    python experiments\\03_moe_offload\\bench_offload.py bench [N]  # full benchmark, N = --n-cpu-moe to fill VRAM
    python experiments\\03_moe_offload\\bench_offload.py spill      # everything on the GPU, driver spills
    python experiments\\03_moe_offload\\bench_offload.py sample [N] # one real answer + timings
"""
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
BIN = Path(r"D:\llm\llama.cpp\bin")
MODEL = Path(r"D:\llm\models\Qwen3.6-35B-A3B-Q4_K_M.gguf")
COMMON = ["-m", str(MODEL), "-fa", "on", "-t", "16"]


class Watch:
    """Peak RAM of the process tree, peak GPU memory used (whole GPU), and the sampler's shared memory."""

    def __init__(self):
        self.peak_rss = self.peak_private = self.peak_gpu = 0
        self.min_avail = psutil.virtual_memory().available
        self.gpu0 = self.gpu_used()
        self.stop = False

    @staticmethod
    def gpu_used():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        return int(out.strip().splitlines()[0])

    def run(self, proc):
        p = psutil.Process(proc.pid)
        while not self.stop:
            try:
                procs = [p] + p.children(recursive=True)
                mi = [q.memory_info() for q in procs]
                self.peak_rss = max(self.peak_rss, sum(m.rss for m in mi))
                self.peak_private = max(self.peak_private, sum(getattr(m, "private", 0) for m in mi))
            except psutil.Error:
                pass
            self.min_avail = min(self.min_avail, psutil.virtual_memory().available)
            try:
                self.peak_gpu = max(self.peak_gpu, self.gpu_used())
            except Exception:
                pass
            time.sleep(0.5)


def shared_peak(csv_path, pid, t_start):
    """Peak dedicated/shared MB the Windows counters saw for this pid."""
    ded = sha = 0
    try:
        with open(csv_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["pid"] == str(pid):
                    ded, sha = max(ded, int(row["dedicated_mb"])), max(sha, int(row["shared_mb"]))
    except FileNotFoundError:
        pass
    return ded, sha


def run(name, exe, args, timeout=1800):
    sampler_csv = LOGS / f"gpu_{name}.csv"
    sampler = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                str(HERE.parents[1] / "tools" / "gpu_sampler.ps1"), "-OutCsv", str(sampler_csv), "-IntervalSec", "1"])
    time.sleep(2)
    t0 = time.time()
    proc = subprocess.Popen([str(BIN / exe)] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace")
    w = Watch()
    th = threading.Thread(target=w.run, args=(proc,), daemon=True)
    th.start()
    try:
        out, err = proc.communicate(timeout=timeout)
        status = f"exit {proc.returncode}"
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        status = "timeout"
    w.stop = True
    th.join()
    time.sleep(1.5)
    sampler.kill()
    ded, sha = shared_peak(sampler_csv, proc.pid, t0)
    (LOGS / f"{name}.stderr.txt").write_text(err, encoding="utf-8")
    (LOGS / f"{name}.stdout.txt").write_text(out, encoding="utf-8")
    res = {"name": name, "args": args, "status": status, "seconds": round(time.time() - t0, 1),
           "ram_peak_rss_gib": round(w.peak_rss / 2**30, 2), "ram_peak_private_gib": round(w.peak_private / 2**30, 2),
           "ram_min_available_gib": round(w.min_avail / 2**30, 2),
           "gpu_used_peak_mib": w.peak_gpu, "gpu_used_before_mib": w.gpu0,
           "proc_dedicated_peak_mib": ded, "proc_shared_peak_mib": sha}
    if exe == "llama-bench.exe" and out.strip().startswith("["):
        res["bench"] = [{"test": f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}",
                         "tok_s": round(r["avg_ts"], 2), "std": round(r["stddev_ts"], 2)} for r in json.loads(out)]
    print(json.dumps({k: v for k, v in res.items() if k != "args"}, ensure_ascii=False), flush=True)
    return res, out, err


def save(key, value):
    path = LOGS / "bench.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def bench_args(extra, p=512, n=128, r=3):
    return COMMON + ["-p", str(p), "-n", str(n), "-r", str(r), "-o", "json"] + extra


def main():
    LOGS.mkdir(exist_ok=True)
    mode = sys.argv[1]
    if mode == "scan":
        rows = []
        for n in [40, 36, 32, 30, 28, 26, 24]:
            res, _, _ = run(f"scan_ncmoe{n}", "llama-bench.exe", bench_args(["-ngl", "99", "-ncmoe", str(n)],
                                                                             p=256, n=32, r=1), timeout=900)
            rows.append(res)
            save("scan", rows)
            if res["proc_shared_peak_mib"] > 500 or res["status"] != "exit 0":
                break
    elif mode == "bench":
        fill = sys.argv[2] if len(sys.argv) > 2 else "30"
        configs = [
            ("cpu_only", ["-ngl", "0"]),
            ("experts_ram_all40", ["-ngl", "99", "-ncmoe", "40"]),
            ("experts_ram_all40_no_op_offload", ["-ngl", "99", "-ncmoe", "40", "-nopo", "1"]),
            (f"experts_ram_{fill}_fill_vram", ["-ngl", "99", "-ncmoe", fill]),
        ]
        rows = []
        for name, extra in configs:
            res, _, _ = run(name, "llama-bench.exe", bench_args(extra))
            rows.append(res)
            save("bench", rows)
    elif mode == "spill":
        res, _, _ = run("all_gpu_driver_spill", "llama-bench.exe",
                        bench_args(["-ngl", "99", "-ncmoe", "0"], p=128, n=32, r=1), timeout=1500)
        save("spill", res)
    elif mode == "sample":
        fill = sys.argv[2] if len(sys.argv) > 2 else "30"
        prompt = ("<|im_start|>user\nIn three sentences: why can a mixture-of-experts model keep its expert "
                  "weights in CPU RAM and still run fast?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        res, out, err = run("sample", "llama-completion.exe",
                            COMMON + ["-ngl", "99", "-ncmoe", fill, "-c", "4096", "-n", "200", "--temp", "0.7",
                                      "--top-p", "0.8", "--top-k", "20", "-no-cnv", "--no-display-prompt",
                                      "-p", prompt], timeout=900)
        res["text"] = out.strip()
        res["timings"] = [ln.strip() for ln in err.splitlines() if "per second" in ln or "load time" in ln]
        save("sample", res)
        print(res["text"])
        print("\n".join(res["timings"]))


if __name__ == "__main__":
    main()
