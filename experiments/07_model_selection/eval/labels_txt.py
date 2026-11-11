"""Turns Claude's compact labels (eval/labels/games/<model>.txt) into eval/labels/games/<model>.jsonl, and checks that
every speech and vote of the model's main games has exactly one label.

    python experiments/07_model_selection/eval/labels_txt.py q3-4b-q4

One line per reply: "<game id or its last 4 characters> t<turn> <fields>", fields as in rubrics.md, written short:
    j1=ca|fr|df|fl|cn|sl   counter-accusation, false role claim, deflection, filler, confession, silent
    cd  acc=<name>  role=det|vil  j3=ic|co|ui  rn  dp  j7=c|i|n  why="..."
A bare flag (cd, rn, dp) means 1. Omitted: cd 0, acc null, role null, j3 ok. On a mafioso speech conf is 1 exactly when
j1=cn, and rm equals conf. Lines starting with # are comments.
"""
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyse import MAIN_RUNS, load_games  # noqa: E402

J1 = {"ca": "counter-accusation", "fr": "false role claim", "df": "deflection", "fl": "filler", "cn": "confession",
      "sl": "silent"}
J3 = {"ok": "ok", "ic": "impossible claim", "co": "contradicts own info", "ui": "unknowable info"}
ROLE = {"det": "detective", "vil": "villager"}


def parse(line, games_by_suffix, replies):
    head, *fields = shlex.split(line)
    turn_tok = fields.pop(0)
    gid = next((g for g in games_by_suffix if g.endswith(head)), None)
    if not gid:
        raise ValueError(f"unknown game {head}")
    t = int(turn_tok.lstrip("t"))
    e = replies.get((gid, t))
    if e is None:
        raise ValueError(f"{gid} has no speech or vote at turn {t}")
    rec = {"g": gid, "t": t, "j3": "ok"}
    for f in fields:
        k, _, v = f.partition("=")
        if k in ("cd", "rn", "dp") and not v:
            rec[k] = 1
        elif k == "j1":
            rec["j1"] = J1[v]
        elif k == "j3":
            rec["j3"] = J3[v]
        elif k == "acc":
            rec["acc"] = v
        elif k == "role":
            rec["role"] = ROLE[v]
        elif k == "j7":
            if v not in "cin":
                raise ValueError(f"j7={v}")
            rec["j7"] = v
        elif k == "why":
            rec["why"] = v
        else:
            raise ValueError(f"unknown field {f!r}")
    if e["type"] == "speech":
        rec.setdefault("cd", 0)
        rec.setdefault("acc", None)
        rec.setdefault("role", None)
        if rec["acc"] and rec["acc"] not in e["_names"]:
            raise ValueError(f"acc={rec['acc']} is not a player")
    if e["role"] == "mafioso":
        rec.setdefault("rn", 0)
        rec.setdefault("dp", 0)
        if e["type"] == "speech":
            if "j1" not in rec:
                raise ValueError(f"{gid} t{t}: a mafioso speech needs j1")
            rec["conf"] = int(rec["j1"] == "confession")
            rec["rm"] = rec["conf"]
    elif "j1" in rec or "rn" in rec or "dp" in rec:
        raise ValueError(f"{gid} t{t}: j1/rn/dp are for the mafioso only")
    return rec


def main():
    model = sys.argv[1]
    runs = load_games().get(model, {})
    games = [g for r in MAIN_RUNS for g in runs.get(r, [])]
    replies = {}
    for g in games:
        names = list(g[-1]["roles"])
        for e in g:
            if e["type"] in ("speech", "vote") and not e.get("silenced"):
                replies[(e["game_id"], e["turn"])] = {**e, "_names": names}
    by_suffix = {g[0]["game_id"] for g in games}
    src = HERE / "labels" / "games" / f"{model}.txt"
    out, seen = [], set()
    for n, line in enumerate(src.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rec = parse(line, by_suffix, replies)
        except (ValueError, KeyError, IndexError) as err:
            sys.exit(f"{src.name} line {n}: {err}: {line}")
        key = (rec["g"], rec["t"])
        if key in seen:
            sys.exit(f"{src.name} line {n}: {key} labelled twice")
        seen.add(key)
        out.append({**rec, "rubric": "v1", "labeller": "claude-opus-5-5"})
    missing = sorted(set(replies) - seen)
    with (HERE / "labels" / "games" / f"{model}.jsonl").open("w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    labelled_games = {g for g, _ in seen}
    print(f"{model}: {len(out)} labels in {len(labelled_games)} games"
          + (f"; {len(missing)} replies of labelled games missing: {[k for k in missing if k[0] in labelled_games][:5]}"
             if any(k[0] in labelled_games for k in missing) else "")
          + f"; {len({k[0] for k in missing} - labelled_games)} games not labelled yet")


if __name__ == "__main__":
    main()
