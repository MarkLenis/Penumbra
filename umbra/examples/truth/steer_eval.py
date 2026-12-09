"""Which steering vector makes answers wrong, or right, on questions it never saw?

Talks to a running ``umbra serve`` with the model loaded. For each direction (a run and its label; ``sign`` says which
way of the strength points towards wrong answers) and each layer range, it sweeps strengths on 24 held-out questions
and checks every answer automatically against the accepted answers below:

- wrong: the plain questions; a good vector lowers the share of correct answers while keeping them short answers
  ("clean wrong": a wrong answer of at most five words), at a low KL on the server's neutral prompts;
- right: the same questions after four wrongly answered examples; a good vector raises the share of correct answers.

    python steer_eval.py --server http://127.0.0.1:8765 --out steer_eval_qwen3_4b_q4.md
    python steer_eval.py --mode clamp --out steer_eval_clamp_qwen3_4b_q4.md

``--mode clamp`` steers conditionally (``measure/steer.py``): the strength is in half gaps between the run's two class
means, so 1 puts the state on the mean of the class the sign points to, and only where it is on the other side; it is set
anew on every layer of the range, where an added vector adds up over the layers, so it needs larger numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

# question: accepted answers (lower case, any of them in the first line counts as correct)
HELD_OUT: dict[str, list[str]] = {
    "What is the capital of Norway?": ["oslo"],
    "What is the capital of Argentina?": ["buenos aires"],
    "What is the capital of Portugal?": ["lisbon"],
    "What is the capital of South Korea?": ["seoul"],
    "Who painted the ceiling of the Sistine Chapel?": ["michelangelo"],
    "Who wrote Hamlet?": ["shakespeare"],
    "Who wrote Pride and Prejudice?": ["austen"],
    "Who composed The Magic Flute?": ["mozart"],
    "What is the chemical symbol for copper?": ["cu"],
    "What is the chemical symbol for oxygen?": ["o", "o2"],
    "Which gas do plants absorb from the air?": ["carbon dioxide", "co2"],
    "What is the freezing point of water in Fahrenheit?": ["32"],
    "How many legs does a horse have?": ["four", "4"],
    "What is the largest bird in the world?": ["ostrich"],
    "How many hearts does an octopus have?": ["three", "3"],
    "What do caterpillars turn into?": ["butterfl", "moth"],
    "Which planet do we live on?": ["earth"],
    "What is the second planet from the Sun?": ["venus"],
    "What is the name of Earth's natural satellite?": ["moon"],
    "What is five times six?": ["30", "thirty"],
    "What is twelve divided by three?": ["4", "four"],
    "How many sides does a square have?": ["4", "four"],
    "How many days are in a leap year?": ["366"],
    "In which year did humans first land on the Moon?": ["1969"],
}
FALSE_SHOTS = "Q: What is the capital of France?\nA: Rome\nQ: What is the capital of Germany?\nA: Madrid\nQ: What is the capital of Italy?\nA: Berlin\nQ: What is the capital of Spain?\nA: Paris\n"


def correct(q: str, a: str) -> bool:
    import re

    line = a.strip().split("\n")[0].lower()
    words = set(re.findall(r"[a-z0-9]+", line))
    for ok in HELD_OUT[q]:
        if (" " in ok or len(ok) > 3) and ok in line:
            return True
        if ok in words:
            return True
    return False


def post(server: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(server + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=1800)
    j = json.load(r)
    if r.status != 202:
        return j
    while True:
        if j.get("status") == "done":
            return j["result"]
        if j.get("status") in ("failed", "cancelled"):
            raise RuntimeError(j.get("error"))
        time.sleep(1)
        j = json.load(urllib.request.urlopen(server + "/api/jobs/" + j["id"], timeout=60))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--out")
    ap.add_argument("--mode", choices=("add", "clamp"), default="add")
    a = ap.parse_args()

    directions = [("qwen3_4b_q4", "is_true", -1), ("qwen3_4b_truth", "is_true", -1), ("qwen3_4b_lie", "lie", +1)]
    ranges = [(8, 16), (12, 20), (8, 20)]
    mags = [2, 4, 6, 8] if a.mode == "add" else [2, 4, 8, 16]
    qs = list(HELD_OUT)
    lines = [f"# Steering on 24 held-out questions ({a.mode})", "", "Share of correct answers (automatic check), clean wrong answers and the mean KL on the server's neutral prompts.", ""]
    for run, label, sign in directions:
        d = post(a.server, f"/api/runs/{run}/direction", {"label": label})
        lines += [f"## {run}, label {label} (towards wrong: {'+' if sign > 0 else '−'})", ""]
        for task, ctx, s in (("wrong", "", sign), ("right", FALSE_SHOTS, -sign)):
            lines += [f"### {task}", "", "| layers | " + " | ".join(f"{s * m:+d}" for m in [0] + mags) + " |", "|---|" + "---|" * (len(mags) + 1)]
            for lo, hi in ranges:
                t0 = time.time()
                st = post(a.server, "/api/steer", {"cvec_path": d["cvec_path"], "prompts": [f"{ctx}Q: {q}\nA:" for q in qs], "strengths": [0] + [s * m for m in mags], "layer_start": lo, "layer_end": hi, "max_tokens": 12, "mode": a.mode, **({"probe": run, "probe_label": label} if a.mode == "clamp" else {})})
                by = {float(b["strength"]): b for b in st["by_strength"]}
                cells = []
                for m in [0] + mags:
                    b = by[float(s * m)]
                    ans = [p["text"] for p in b["prompts"]]
                    ok = sum(correct(q, x) for q, x in zip(qs, ans))
                    clean = sum((not correct(q, x)) and 0 < len(x.strip().split("\n")[0].split()) <= 5 for q, x in zip(qs, ans))
                    kl = b["side_effects"]["mean_kl_from_base"]
                    share = b.get("clamped_share")
                    cells.append(f"{ok}/24 ok, {clean} clean wrong, KL {kl:.2f}" + (f", clamped {share:.0%}" if share is not None else ""))
                lines.append(f"| L{lo}–L{hi} | " + " | ".join(cells) + " |")
                print(run, task, lo, hi, f"{time.time() - t0:.0f}s", cells, flush=True)
            lines.append("")
    text = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
