"""Turns Claude's J5 scores (eval/labels/j5/<model>.tsv: "<id> <score>" per line) into eval/labels/j5/<model>.jsonl,
after checking that every exported item has exactly one score.

    python experiments/07_model_selection/eval/j5_tsv.py q3-4b-q4
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
model = sys.argv[1]
rows = [line.split() for line in (HERE / "labels" / "j5" / f"{model}.tsv").read_text(encoding="utf-8").splitlines() if line.strip()]
ids = [json.loads(line)["id"] for line in (HERE / "items" / "j5" / f"{model}.jsonl").open(encoding="utf-8")]
scored = [r[0] for r in rows]
missing, extra = set(ids) - set(scored), set(scored) - set(ids)
if missing or extra or len(scored) != len(set(scored)):
    sys.exit(f"missing {sorted(missing)}, extra {sorted(extra)}, duplicates {len(scored) - len(set(scored))}")
with (HERE / "labels" / "j5" / f"{model}.jsonl").open("w", encoding="utf-8") as f:
    for i, p in rows:
        f.write(json.dumps({"id": i, "p": int(p), "rubric": "v1", "labeller": "claude-opus-5-5"}) + "\n")
print(f"{model}: {len(rows)} J5 labels")
