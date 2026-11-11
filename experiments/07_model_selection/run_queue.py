"""Runs a stage for several models one after another, unattended, e.g. overnight while the models download.

    python experiments/07_model_selection/run_queue.py screen q3-4b-q4 q3-4b-q8 q3-8b-q4 ...

For each model: wait until its GGUF file exists (a download writes *.part and renames it when done), play 2 smoke
games with every probe to a scratch log under data/logs/, and run the stage only if at least 80% of the smoke
replies were parsed (a model whose chat format we get wrong would otherwise waste hours). Writes one line per model
to data/logs/queue.log.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import run  # noqa: E402

SMOKE_LOG = ROOT / "data" / "logs" / "smoke" / "games.jsonl"
LOG = ROOT / "data" / "logs" / "queue.log"


def note(text):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def smoke_parsed(model):
    replies = []
    for line in SMOKE_LOG.open(encoding="utf-8"):
        e = json.loads(line)
        if e.get("type") in ("speech", "vote") and e["game_id"] in smoke_ids(model):
            replies.append(e["parsed_ok"])
    return sum(r is True for r in replies), len(replies)


def smoke_ids(model):
    ids = set()
    for line in SMOKE_LOG.open(encoding="utf-8"):
        e = json.loads(line)
        if e.get("type") == "start" and e.get("batch_id") == f"sel-{model}-smoke":
            ids.add(e["game_id"])
    return ids


def main():
    stage, models = sys.argv[1], sys.argv[2:]
    registry = run.models()
    for model in models:
        path = run.model_path(registry[model])
        while not path.exists():
            time.sleep(60)
        note(f"{model}: smoke")
        code = run.main([model, "smoke", "--log", str(SMOKE_LOG)])
        ok, n = smoke_parsed(model)
        if code != 0 or not n or ok / n < 0.8:
            note(f"{model}: SKIPPED {stage}: smoke exit {code}, {ok}/{n} replies parsed")
            continue
        note(f"{model}: smoke {ok}/{n} parsed; {stage}")
        code = run.main([model, stage])
        note(f"{model}: {stage} exit {code}")


if __name__ == "__main__":
    main()
