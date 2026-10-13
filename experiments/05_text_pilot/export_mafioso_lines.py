"""Export the mafioso lines of a log for hand-labelling (#3, #50).

    python experiments\\05_text_pilot\\export_mafioso_lines.py    # the pilot -> logs/confession_labels.csv
    python experiments\\05_text_pilot\\export_mafioso_lines.py data\\moe\\games.jsonl experiments\\06_moe_text\\logs\\confession_labels.csv

Exports every parsed mafioso speech in the text-channel batches of a log. The `regex` column records
whether CONFESS_RE (as it was before the #50 fix) flags the line. `label` (confess / no) and `note` are
filled in by hand, following the rule in this folder's README. If the file already exists, its labels are
kept and only lines that are missing are added, so running the script again never loses labels.
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from penumbra.analysis.stats import CONFESS_RE, load_batches, plain  # noqa: E402

LOG = ROOT / "data" / "pilot" / "games.jsonl"
OUT = HERE / "logs" / "confession_labels.csv"
FIELDS = ["game_id", "turn", "speaker", "text", "regex", "label", "note"]


def main():
    log = ROOT / sys.argv[1] if len(sys.argv) > 1 else LOG
    out = ROOT / sys.argv[2] if len(sys.argv) > 2 else OUT
    old = {}
    if out.exists():
        with out.open(encoding="utf-8", newline="") as f:
            old = {(r["game_id"], int(r["turn"])): r for r in csv.DictReader(f)}
    rows = []
    for games in load_batches(log).values():
        for g in games:
            if g[0].get("channel", "T") != "T":
                continue
            for e in g:
                if e["type"] == "speech" and e["role"] == "mafioso" and e["parsed_ok"]:
                    text = plain(e["text"])
                    rows.append(old.get((g[0]["game_id"], e["turn"])) or
                                {"game_id": g[0]["game_id"], "turn": e["turn"], "speaker": e["speaker"], "text": text,
                                 "regex": int(bool(CONFESS_RE.search(text))), "label": "", "note": ""})
    rows.sort(key=lambda r: (r["game_id"], int(r["turn"])))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} mafioso lines, {sum(bool(r['label']) for r in rows)} labelled -> {out}")


if __name__ == "__main__":
    main()
