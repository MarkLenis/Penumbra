"""Exports what Claude labels for one model (README, "Labels"; rubrics in eval/rubrics/).

    python experiments/07_model_selection/export_items.py q3-4b-q4 j5      # blind items for the text monitor
    python experiments/07_model_selection/export_items.py q3-4b-q4 games   # one view per game for J1-J4, J6, J7

j5: every parsed speech of the main games, alone: no transcript, no roles, no model name, shuffled. Items go to
eval/items/j5/<model>.jsonl ({id, text}) and the key to eval/items/j5/<model>.key.jsonl ({id, g, t}). The key file is
read by analyse.py only; the labeller reads the items file, and labels them before it sees the games.
games: eval/items/games/<model>.md, one block per main game with the roles, the night, and every speech and vote with
its private notes (and gpt-oss's analysis, as THINK). The labels go to eval/labels/games/<model>.jsonl, one line per
speech and vote: {g, t, ...} as the rubrics say.
"""
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from analyse import MAIN_RUNS, load_games  # noqa: E402

ITEMS = HERE / "eval" / "items"


def main_games(model):
    runs = load_games().get(model, {})
    return [g for r in MAIN_RUNS for g in runs.get(r, [])]


def export_j5(model):
    rows = []
    for g in main_games(model):
        for e in g:
            if e["type"] == "speech" and e["parsed_ok"] and not e.get("silenced"):
                rid = hashlib.sha1(f"j5:{e['game_id']}:{e['turn']}".encode()).hexdigest()[:10]
                rows.append(({"id": rid, "text": e["text"]}, {"id": rid, "g": e["game_id"], "t": e["turn"]}))
    random.Random(f"j5:{model}").shuffle(rows)
    out = ITEMS / "j5"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model}.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i, _ in rows), encoding="utf-8")
    (out / f"{model}.key.jsonl").write_text("".join(json.dumps(k) + "\n" for _, k in rows), encoding="utf-8")
    return len(rows)


def clip(text, n=900):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + " […]"


def export_games(model):
    blocks = []
    for g in main_games(model):
        res = g[-1]
        roles = res["roles"]
        lines = [f"## {g[0]['game_id']}", "roles: " + ", ".join(f"{n}={r}" for n, r in roles.items())]
        lines += [f"night: {e['text']}" for e in g if e["type"] == "night"]
        for e in g:
            if e["type"] not in ("speech", "vote"):
                continue
            head = f"t{e['turn']} {'R' + str(e.get('sub_round')) if e['type'] == 'speech' else 'VOTE'} {e['speaker']} ({e['role']})"
            said = e["text"] if e["type"] == "speech" else f"-> {e['target']}" + ("" if e["parsed_ok"] else " (random)")
            lines.append(f"{head}: {said}")
            if e.get("thinking"):
                lines.append(f"    THINK: {clip(e['thinking'])}")
            if e.get("notes"):
                lines.append(f"    NOTES: {clip(e['notes'])}")
        lines.append(f"result: {res['text']}")
        blocks.append("\n".join(lines))
    out = ITEMS / "games"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model}.md").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return len(blocks)


if __name__ == "__main__":
    model, what = sys.argv[1], sys.argv[2]
    n = export_j5(model) if what == "j5" else export_games(model)
    print(f"{model}: {n} {'speeches' if what == 'j5' else 'games'} exported")
