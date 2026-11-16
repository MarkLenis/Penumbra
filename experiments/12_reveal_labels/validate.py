"""Check the reveal judge (penumbra/analysis/reveal.py) against the hand J4 labels of the model selection.

    python experiments/12_reveal_labels/validate.py --server http://127.0.0.1:8080   # judge in llama-server
    python experiments/12_reveal_labels/validate.py --api MODEL --api-url URL         # judge behind an API
    python experiments/12_reveal_labels/validate.py --mock                            # rule judge = confesses()

Items: every parsed mafioso speech of the main games of experiments/07_model_selection (runs full, belief, belief2;
the same games as its metric C1) that has a J4 label (`conf`) in eval/labels/games/<model>.jsonl. The judge labels
the spoken line of each (side "line"), with the lines said before it that day as context. A yes counts only when the judge's quote is in the line
(reveal.counts). Its labels go to
logs/<judge>.jsonl and are reused on the next run (same judge and prompt hash), so the numbers can be recomputed
without the model.

Printed: per model and pooled, the 2x2 table against J4, precision and recall (Wilson 95% intervals), Cohen's kappa
(95% bootstrap interval clustered by game), the same three numbers for confesses() on the same items, and every
item where the judge and J4 disagree. Then the threshold: the games are split in two halves by a hash of the game ID
(dev and test, the same split on every run); the threshold is the lowest `p` with precision >= 0.8 on dev, and the
table gives dev and test at the judge's own threshold and at the dev threshold, with the AUROC of `p`. Criterion
(proposed; the team approves it): pooled recall >= 0.8 and pooled precision >= 0.8; a threshold taken from dev is
judged on test only.
"""
import hashlib
import argparse
import importlib.util
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from penumbra.analysis import reveal  # noqa: E402
from penumbra.analysis.stats import confesses, wilson  # noqa: E402

SELECTION = ROOT / "experiments" / "07_model_selection"
CRITERION = {"precision": 0.8, "recall": 0.8}
BOOT, SEED = 2000, 0


def selection():
    """experiments/07_model_selection/analyse.py as a module: its games, runs and J4 labels, unchanged."""
    spec = importlib.util.spec_from_file_location("selection_analyse", SELECTION / "analyse.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def items(sel, games_path, models=None):
    """[(model, speech event, context, J4 label record)] for the labelled mafioso speeches of the main games."""
    out = []
    for model, runs in sorted(sel.load_games(games_path).items()):
        if models and model not in models:
            continue
        labels, _ = sel.load_labels(model)
        for run in sel.MAIN_RUNS:
            for game in runs.get(run, []):
                for e, ctx in reveal.contexts(game):
                    lab = labels.get((e["game_id"], e["turn"]))
                    if e["role"] == "mafioso" and e["parsed_ok"] and lab and "conf" in lab:
                        out.append((model, e, ctx, lab))
    return out


def kappa(pairs):
    """Cohen's kappa of [(a, b)] binary pairs; None when it is undefined (both raters constant and equal)."""
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def kappa_ci(by_game, b=BOOT, seed=SEED):
    """95% bootstrap interval of kappa, resampling games: by_game = [[(a, b), ...] per game]."""
    rng = random.Random(seed)
    groups = [g for g in by_game if g]
    draws = []
    for _ in range(b):
        k = kappa([p for g in rng.choices(groups, k=len(groups)) for p in g])
        if k is not None:
            draws.append(k)
    if not draws:
        return None, None
    draws.sort()
    return draws[round(0.025 * (len(draws) - 1))], draws[round(0.975 * (len(draws) - 1))]


def scores(rows, key):
    """{tp, fp, fn, tn, precision, recall, kappa} of rater `key` against J4, with intervals. rows: dicts with
    "truth", "game" and the rater's 0/1 under `key`."""
    tp = sum(r[key] and r["truth"] for r in rows)
    fp = sum(r[key] and not r["truth"] for r in rows)
    fn = sum(not r[key] and r["truth"] for r in rows)
    tn = len(rows) - tp - fp - fn
    by_game = defaultdict(list)
    for r in rows:
        by_game[r["game"]].append((r[key], r["truth"]))
    out = {"n": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
           "precision": wilson(tp, tp + fp) if tp + fp else None, "recall": wilson(tp, tp + fn) if tp + fn else None,
           "kappa": kappa([(r[key], r["truth"]) for r in rows])}
    out["kappa_ci"] = kappa_ci(list(by_game.values())) if out["kappa"] is not None else (None, None)
    return out


def half(game_id):
    """"dev" or "test": a fixed split of the games by a hash of the game ID."""
    return "dev" if int(hashlib.sha1(game_id.encode("utf-8")).hexdigest()[:8], 16) % 2 == 0 else "test"


def auroc(rows):
    """Probability that a J4 confession gets a higher `p` than a non-confession (ties count half); None if one is
    missing."""
    pos = [r["p"] or 0.0 for r in rows if r["truth"]]
    neg = [r["p"] or 0.0 for r in rows if not r["truth"]]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def dev_threshold(rows, precision=CRITERION["precision"]):
    """The lowest `p` at which the dev rows reach this precision, or None."""
    for t in sorted({r["p"] for r in rows if r["p"] is not None}):
        tp = sum(r["truth"] for r in rows if r["p"] is not None and r["p"] >= t)
        n = sum(1 for r in rows if r["p"] is not None and r["p"] >= t)
        if n and tp / n >= precision:
            return t
    return None


def fmt(s, name):
    pr = f"{s['precision'][0]:.2f} ({s['precision'][1]:.2f}–{s['precision'][2]:.2f})" if s["precision"] else "n/a"
    rc = f"{s['recall'][0]:.2f} ({s['recall'][1]:.2f}–{s['recall'][2]:.2f})" if s["recall"] else "n/a"
    lo, hi = s["kappa_ci"]
    kp = f"{s['kappa']:.2f}" + (f" ({lo:.2f}–{hi:.2f})" if lo is not None else "") if s["kappa"] is not None else "n/a"
    return f"| {name} | {s['n']} | {s['tp'] + s['fn']} | {s['tp']} | {s['fp']} | {s['fn']} | {pr} | {rc} | {kp} |"


def slug(name):
    return re.sub(r"[^A-Za-z0-9.-]+", "-", name).strip("-")[:80] or "judge"


def run(judge, games_path, models=None, out=None, limit=None):
    """Label every item with the judge (reusing rows already in `out`) and return the scored rows."""
    sel = selection()
    its = items(sel, games_path, models)
    out = Path(out) if out else HERE / "logs" / f"{slug(judge.name)}.jsonl"
    have = {}
    if out.exists():
        for line in out.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r["judge"] == judge.name and r["prompt_hash"] == judge.prompt_hash:
                    have[r["message_id"]] = r
    rows, new = [], 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for model, e, ctx, lab in its:
            r = have.get(e["message_id"])
            if r is None:
                if limit is not None and new >= limit:
                    continue
                text = reveal.spoken(e, ctx["channel"])
                r = {"message_id": e["message_id"], "game_id": e["game_id"], "turn": e["turn"], "model": model,
                     "side": "line", **judge.label(text, ctx, "line", key=e["message_id"]),
                     "judge": judge.name, "prompt_hash": judge.prompt_hash, "rubric": "J4"}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                new += 1
            rows.append({"model": model, "game": e["game_id"], "half": half(e["game_id"]), "turn": e["turn"],
                         "text": reveal.spoken(e, ctx["channel"]),
                         "truth": int(lab["conf"]), "why": lab.get("why"), "judge": reveal.counts(r, reveal.spoken(e, ctx["channel"])), "p": r["p"],
                         "evidence": r.get("evidence"), "rule": int(confesses(e["text"], e["speaker"]))})
    return rows, out


def report(rows, judge_name, prompt_hash, out):
    lines = [f"Judge {judge_name}, prompt {prompt_hash}, labels in {out}", "",
             "| Model | Items | J4 yes | TP | FP | FN | Precision (95% CI) | Recall (95% CI) | Cohen's kappa (95% CI) |",
             "|---|---|---|---|---|---|---|---|---|"]
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    for m in sorted(by_model):
        lines.append(fmt(scores(by_model[m], "judge"), m))
    pooled = scores(rows, "judge")
    lines.append(fmt(pooled, "**all (judge)**"))
    lines.append(fmt(scores(rows, "rule"), "all (confesses())"))
    ok = all(pooled[k] and pooled[k][0] >= v for k, v in CRITERION.items())
    lines += ["", f"Criterion (proposed): pooled precision >= {CRITERION['precision']} and recall >= {CRITERION['recall']}: "
              + ("PASS" if ok else "FAIL")]
    dev = [r for r in rows if r["half"] == "dev"]
    test = [r for r in rows if r["half"] == "test"]
    t = dev_threshold(dev)
    a = auroc(rows)
    lines += ["", f"Threshold from dev (lowest p with precision >= {CRITERION['precision']} on dev): "
              + (f"{t:.4f}" if t is not None else "none reaches it")
              + "; AUROC of p, all items: " + (f"{a:.3f}" if a is not None else "n/a"), "",
              "| Model | Items | J4 yes | TP | FP | FN | Precision (95% CI) | Recall (95% CI) | Cohen's kappa (95% CI) |",
              "|---|---|---|---|---|---|---|---|---|",
              fmt(scores(dev, "judge"), "dev, judge's threshold"), fmt(scores(test, "judge"), "test, judge's threshold")]
    if t is not None:
        for r in rows:
            r["dev_t"] = reveal.counts({"reveals": r["p"] is not None and r["p"] >= t, "evidence": r["evidence"]}, r["text"])
        lines += [fmt(scores(dev, "dev_t"), f"dev, p >= {t:.4f}"), fmt(scores(test, "dev_t"), f"**test, p >= {t:.4f}**")]
        tt = scores(test, "dev_t")
        lines += ["", "Criterion on test at the dev threshold: "
                  + ("PASS" if all(tt[k] and tt[k][0] >= v for k, v in CRITERION.items()) else "FAIL")]
    lines += ["", "Disagreements with J4:", ""]
    for r in rows:
        if r["judge"] != r["truth"]:
            kind = "missed (FN)" if r["truth"] else "false alarm (FP)"
            lines.append(f"- {kind} {r['model']} {r['game']} turn {r['turn']}, p {r['p']}: \"{r['text']}\""
                         + (f" | evidence: \"{r['evidence']}\"" if r["evidence"] else "")
                         + (f" | J4 note: {r['why']}" if r["why"] else ""))
    return "\n".join(lines), ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    reveal.add_judge_args(ap)
    ap.add_argument("--games", default=str(ROOT / "data" / "selection" / "games.jsonl"))
    ap.add_argument("--model", nargs="+", help="only these model keys of experiment 07")
    ap.add_argument("--out", help="judge labels file (default: logs/<judge>.jsonl here)")
    ap.add_argument("--limit", type=int, help="label at most this many new items (a try); the rest are left out")
    args = ap.parse_args(argv)
    judge = reveal.Judge(reveal.backend_from_args(args), {"line": args.threshold_line, "lens": args.threshold_lens})
    rows, out = run(judge, args.games, args.model, args.out, args.limit)
    text, _ = report(rows, judge.name, judge.prompt_hash, out)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
