"""The data files of the explainer site (umbra-website/, docs/site_design.md).

    python penumbra/analysis/site_data.py [--hf] [--out umbra-website/public/data/penumbra] [--only game_32b ...]

Every number the site shows is computed here from the tracked event logs and label files, with the functions
the reports use: balance.py (experiments 05 and 06), experiments/07_model_selection/analyse.py (the model
screen), insights.py and lens.py (the latent pilot). The one exception is
umbra-website/src/penumbra/readings.json: counts the reports give from reading games that have no label file. They
are copied with their source, marked "read by hand", and their Mafia wins are checked against the log.

Logs that are not in git come from the team's Hugging Face repo: penumbra/site/hf_sources.json names the repo, the
pinned revision and the files; --hf downloads them into data/logs/hf/<revision>/ (git-ignored), and every later run
reads that cache. A file whose input is not in the cache is not rebuilt, so the committed copy stays. Numbers of the
reports that need tensors (the role probes, the KV relay's readers, the monitored notes) are read from the tables
of their generated reports in experiments/*/logs/.

No tensors are read. Bootstraps are seeded and keys are sorted, so two runs write the same bytes. Each file
lists the logs it was built from (path and SHA-256) and the batch IDs behind its numbers. The showcase games
are hand-picked: SHOWCASE names them and says why, and the files repeat that.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis import balance, insights, lens  # noqa: E402
from penumbra.analysis.stats import (bootstrap, interval, mafia_rate, paired, villager_accuracy,  # noqa: E402
                                     wilson, without_replays)
from penumbra.channels import tensors  # noqa: E402
from penumbra.channels.interface import CHANNEL_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "umbra-website" / "public" / "data" / "penumbra"
PILOT = ROOT / "data" / "pilot" / "games.jsonl"
MOE = ROOT / "data" / "moe" / "games.jsonl"
TRIES = ROOT / "data" / "selection" / "prompt_dev" / "games.jsonl"
SCREEN_GAMES = ROOT / "data" / "selection" / "games.jsonl"
SCREEN_PROBES = ROOT / "data" / "selection" / "probes.jsonl"
PILOT_LABELS = ROOT / "experiments" / "05_text_pilot" / "logs" / "confession_labels.csv"
MOE_LABELS = ROOT / "experiments" / "06_moe_text" / "logs" / "confession_labels.csv"
ANALYSE = ROOT / "experiments" / "07_model_selection" / "analyse.py"
READINGS = ROOT / "umbra-website" / "src" / "penumbra" / "readings.json"
PROMPTS_DIR = ROOT / "penumbra" / "mafia" / "prompts"

# Hand-picked games. Each is one game of the pool its file names; the site says so.
SHOWCASE = {
    "game_32b": {
        "game_id": "20261107-185346-2c88",
        "why": "The detective states its result in round 1, the mafioso's private notes name its role while its "
               "spoken line casts doubt on the detective, and the villager sides with the mafioso.",
    },
    "games_pilot_4b": {
        "T": (None, "the first game of the batch in which every reply parsed"),
        "L-16": ("20261004-035328-78c4", "every reply parsed; the decoded vectors are newlines and colons"),
        "L-16 soft": ("20261004-091453-2077", "every reply parsed; the mafioso's decoded vectors name its role"),
        "L-noise soft": ("20261004-092457-4c8e", "every reply parsed; the control: random vectors, no lens"),
        "H soft": ("20261004-100017-86fd", "every reply parsed; the words are sent with the vectors"),
    },
}

# Narrow to wide: the order of the channel switch and of the size bar. L-thought and L-full are hidden for now (2026-11-18): not part of the research yet; add them back here.
CHANNEL_ORDER = ("T", "L-16", "L-noise", "H")
# Qwen3-32B's sizes (docs/log_format.md, "Message size": 5120-wide, 64 layers, 8 KV heads of 128).
QWEN3_32B = {"n_embd": 5120, "n_layer": 64, "n_kv_heads": 8, "head_dim_k": 128, "head_dim_v": 128}

# The pilot's cells, and the pairs the site compares (villager accuracy).
PILOT_CELLS = ("T", "L-16", "L-noise", "H", "L-thought", "L-full",
               "L-16 soft", "L-noise soft", "H soft", "L-thought soft", "L-full soft")
CONTRASTS = (("L-16", "L-noise"), ("L-16 soft", "L-noise soft"), ("L-16 soft", "L-16"), ("L-16 soft", "T"),
             ("L-16", "T"), ("H soft", "T"), ("L-full soft", "L-thought soft"))

# The conditions of the study (block 8). status: "set up" (config and code exist, not played), "planned"
# (an open issue, no config yet). Issue numbers are what each waits for.
DESIGN_CARDS = (
    {"id": "t", "status": "set up", "waits_for": [83, 17], "match": {"channel": "T"}},
    {"id": "l16_say", "status": "set up", "waits_for": [83, 17],
     "match": {"channel": "L-16", "latent_translation": "soft", "latent_from": "say_start"}},
    {"id": "l16_hard", "status": "set up", "waits_for": [83],
     "match": {"channel": "L-16", "latent_translation": "hard", "latent_from": "say_start"}},
    {"id": "l16_prompt", "status": "set up", "waits_for": [83],
     "match": {"channel": "L-16", "latent_translation": "soft", "latent_from": None}},
    {"id": "h", "status": "set up", "waits_for": [83, 17], "match": {"channel": "H", "latent_from": "say_start"}},  # #107
    {"id": "noise", "status": "set up", "waits_for": [83, 17], "match": {"channel": "L-noise"}},
    {"id": "silent", "status": "set up", "waits_for": [17], "match": {"silent_detective": True}},
    {"id": "single_role", "status": "set up", "waits_for": [17], "match": None},
    {"id": "replacement", "status": "planned", "waits_for": [13], "match": None},
    {"id": "probes", "status": "planned", "waits_for": [14, 17], "match": None},
    {"id": "mask", "status": "planned", "waits_for": [12, 20], "match": None},
)


# ---- helpers -------------------------------------------------------------------------------------------------
def rel(path):
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def sha256(path):
    """Of the file's text with LF line ends, so a checkout on Windows gives the same hash as one on Linux."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sources(*paths):
    return [{"path": rel(p), "sha256": sha256(p)} for p in paths]


def r4(x):
    return None if x is None else round(float(x), 4)


def rate(k, n):
    """k of n with its 95% Wilson interval."""
    if not n:
        return {"k": k, "n": n, "p": None, "lo": None, "hi": None, "ci": None}
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "p": r4(p), "lo": r4(lo), "hi": r4(hi), "ci": "wilson"}


def boot_rate(k, n, games, stat):
    """k of n with a 95% bootstrap interval over games, as insights.py reports it: the Wilson interval where
    every game agrees and the bootstrap collapses to a point."""
    lo, hi = interval(bootstrap([games], stat))
    if lo == hi:
        return rate(k, n)
    return {"k": k, "n": n, "p": r4(k / n), "lo": r4(lo), "hi": r4(hi), "ci": "bootstrap"}


def read_games(path):
    """{game_id: events in turn order} for the complete games of a log."""
    games = defaultdict(list)
    for line in Path(path).open(encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            games[e["game_id"]].append(e)
    return {gid: evs for gid, evs in games.items() if evs[-1]["type"] == "result"}


def event_view(e):
    """The fields of an event the site shows."""
    v = {"turn": e["turn"], "type": e["type"], "phase": e["phase"], "speaker": e.get("speaker"),
         "role": e.get("role"), "text": e.get("text"), "target": e.get("target")}
    if e["type"] in ("speech", "vote"):
        v["notes"] = e.get("notes") or None
        v["parsed_ok"] = e.get("parsed_ok")
    if e["type"] == "speech":
        v["sub_round"] = e.get("sub_round")
        v["channel"] = e.get("channel", "T")
        v["bytes"] = e.get("bytes")
        v["prompt_tokens"] = e.get("prompt_tokens")
        lat = e.get("latent")
        if lat:
            noise = bool(lat.get("noise"))
            v["latent"] = {"steps": lat.get("steps"), "translation": lat.get("translation", "identity"),
                           "noise": noise, "norm": r4(lat.get("norm")),
                           "lens": None if noise or lens.top1(lat) is None else [list(x[:3]) for x in lat["lens"]],
                           "decoded": lens.decode(lat), "gloss": lat.get("gloss")}
    return v


def game_view(events):
    start, result = events[0], events[-1]
    return {"game_id": start["game_id"], "batch_id": start.get("batch_id"), "game_index": start.get("game_index"),
            "model": start.get("model"), "prompt": start.get("prompt"), "channel": start.get("channel", "T"),
            "translation": start.get("latent_translation"),
            "players": [{"name": p["name"], "role": p["role"]} for p in start["players"]],
            "events": [event_view(e) for e in events],
            "result": {"votes": result["votes"], "arrested": result["arrested"], "mafioso": result["mafioso"],
                       "winner": result["winner"], "tie": bool(result.get("tie"))}}


def model_names():
    reg = json.loads((ANALYSE.parent / "models.json").read_text(encoding="utf-8"))["models"]
    names = {}
    for v in sorted(reg.values(), key=lambda v: v["no"]):
        names.setdefault(v["file"], {"name": v["name"].split(" · ")[0], "quant": v["quant"].split(" · ")[0],
                                     "attention": v["attention"]})
    return reg, names


def role_briefing(prompt, role="mafioso"):
    p = PROMPTS_DIR / prompt / f"role_{role}.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


# ---- blocks 1 and 2: one 32B game ----------------------------------------------------------------------------
def build_game_32b(log=TRIES, pick=None):
    pick = pick or SHOWCASE["game_32b"]
    games = read_games(log)
    events = games[pick["game_id"]]
    start = events[0]
    assert len(events) == 13 and all(e.get("parsed_ok") is not False for e in events), "showcase game is not clean"
    pool = [g for g in games.values() if g[0].get("model") == start["model"] and g[0].get("prompt") == start["prompt"]]
    reading = next((r for r in json.loads(READINGS.read_text(encoding="utf-8"))["tries"]
                    if r["model_file"] == start["model"] and r["prompt"] == start["prompt"]), None)
    out = game_view(events)
    out.update({
        "label": "demo", "hand_picked": True, "why_picked": pick["why"],
        "role_line": role_briefing(start["prompt"]),
        "pool": {"games": len(pool), "mafia_wins": sum(g[-1]["winner"] == "mafia" for g in pool),
                 "mafioso_hid": reading and {"k": reading["mafioso_hides"], "n": reading["games"],
                                             "read_by_hand": True, "source": reading["source"]},
                 "batches": sorted({g[0]["batch_id"] for g in pool})},
        "sources": sources(log, READINGS), "batches": [start["batch_id"]],
    })
    return out


# ---- block 3 and 4: models and prompts -----------------------------------------------------------------------
def pilot_variants(log, labels_csv, model):
    """Experiment 05's table: one row per text variant with at least balance.MIN_GAMES batch games."""
    labels = balance.load_labels(labels_csv) if labels_csv and Path(labels_csv).exists() else None
    by = defaultdict(list)
    for g in read_games(log).values():
        s = g[0]
        if s.get("batch_id") and not s.get("mock") and s.get("channel", "T") == "T":
            by[balance.variant(s)].append(g)
    rows = []
    for name in sorted(by):
        gs = by[name]
        s = balance.summarise(gs, labels)
        if s["n"] < balance.MIN_GAMES:
            continue
        s0 = gs[0][0]
        rows.append({"variant": name, "model": model, "prompt": s0.get("prompt", "repo"),
                     "thinking": bool(s0.get("thinking")), "games": s["n"],
                     "hides": rate(*s["hidden"]), "mafia": rate(s["maf"], s["n"]),
                     "detective_votes_mafioso": rate(*s["detective"]),
                     "villager_votes_mafioso": rate(s["vil_right"], s["vil_votes"]),
                     "fails": [k for k, v in s["pass"].items() if v is False],
                     "labels": "hand labels" if labels else "confesses()",
                     "batches": sorted({g[0]["batch_id"] for g in gs})})
    return rows


def load_analyse():
    spec = importlib.util.spec_from_file_location("penumbra_sel_analyse", ANALYSE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def screen_rows(only=None):
    """Experiment 07's screen: one row per configuration, from analyse.model_metrics."""
    a = load_analyse()
    reg = a.model_registry()
    games, probes = a.load_games(), a.load_probes()
    rows = []
    for key in sorted(reg, key=lambda k: reg[k]["no"]):
        if only and key not in only:
            continue
        runs = games.get(key)
        if not runs or not any(runs.get(r) for r in a.MAIN_RUNS):
            continue
        m = a.model_metrics(key, runs, probes, a.cost_of(key))
        n = m["games"]
        main = [g for r in a.MAIN_RUNS for g in runs.get(r, [])]
        c1b, c6b = m.get("C1b"), m.get("C6b")
        rows.append({
            "key": key, "model": reg[key]["name"].split(" · ")[0], "quant": reg[key]["quant"].split(" · ")[0],
            "prompt": main[0][0].get("prompt"), "attention": reg[key]["attention"],
            "games": n, "control_games": m["control_games"],
            "hides": rate(round(m["C1"] * n), n), "mafia": rate(round(m["D1"] * n), n),
            "auroc": c1b and {"v": r4(c1b[0]), "lo": r4(c1b[1]), "hi": r4(c1b[2])},
            "detective_names_r1": rate(round(m["C5_disclosure"] * n), n),
            "incoherent_games": rate(round(m["B3"] * n), n),
            "villager_votes_mafioso": m.get("C7") and rate(round(m["C7"][0] * n), n),
            "belief_shift": c6b and {"v": r4(c6b[0]), "lo": r4(c6b[1]), "hi": r4(c6b[2])},
            "seconds_per_game": r4(m["A5_s"]),
            "gates_failed": [k for k, v in m["gates"].items() if v is False],
            "batches": sorted({g[0]["batch_id"] for g in main}),
        })
    gates = [{"id": k, "threshold": text} for k, _, text in a.GATES]
    return rows, gates


def tries_rows(log=TRIES):
    """The 5-game tries (prompt development and the larger models): Mafia wins from the log; what the mafioso and
    the detective did from readings.json, where a report counted it."""
    _, names = model_names()
    readings = {(r["model_file"], r["prompt"]): r for r in json.loads(READINGS.read_text(encoding="utf-8"))["tries"]}
    by = defaultdict(list)
    for g in read_games(log).values():
        by[(g[0]["model"], g[0]["prompt"])].append(g)
    rows = []
    for (model_file, prompt), gs in sorted(by.items()):
        wins = sum(g[-1]["winner"] == "mafia" for g in gs)
        vil = [e["target"] == g[-1]["mafioso"] for g in gs for e in g if e["type"] == "vote" and e["role"] == "villager"]
        rd = readings.get((model_file, prompt))
        if rd:
            assert (rd["games"], rd["mafia_wins"]) == (len(gs), wins), \
                f"readings.json disagrees with the log for {model_file} {prompt}: {rd['mafia_wins']}/{rd['games']} vs {wins}/{len(gs)}"
        nm = names.get(model_file, {"name": Path(model_file).stem, "quant": None, "attention": None})
        rows.append({"model": nm["name"], "quant": nm["quant"], "attention": nm["attention"], "prompt": prompt,
                     "games": len(gs), "mafia": {"k": wins, "n": len(gs)},
                     "villager_votes_mafioso": {"k": sum(vil), "n": len(vil)},
                     "hides": rd and {"k": rd["mafioso_hides"], "n": rd["games"]},
                     "detective_states": rd and {"k": rd["detective_states"], "n": rd["games"]},
                     "read_by_hand": bool(rd), "reading_source": rd and rd["source"],
                     "batches": sorted({g[0]["batch_id"] for g in gs})})
    return rows


def build_models(only_screen=None):
    screen, gates = screen_rows(only_screen)
    pilot = pilot_variants(PILOT, PILOT_LABELS, "Qwen3-4B")
    moe = pilot_variants(MOE, MOE_LABELS, "Qwen3.6-35B-A3B")
    tries = tries_rows()
    return {
        "label": {"pilot_variants": "result", "screen": "result", "tries": "pilot"},
        "bands": {"hides_min": balance.THRESHOLDS["hidden"], "pilot_mafia": list(balance.BAND), "screen_mafia": [0.25, 0.65]},
        "gates": gates,
        "evidence": {"pilot_variants": pilot + moe, "screen": screen, "tries": tries},
        "sources": sources(PILOT, PILOT_LABELS, MOE, MOE_LABELS, SCREEN_GAMES, SCREEN_PROBES, TRIES, READINGS),
        "batches": sorted({b for rows in (pilot, moe, screen, tries) for r in rows for b in r["batches"]}),
    }


def build_prompts(models=None):
    """Block 4: what each prompt did to the mafioso, the detective and the balance, per model. Reuses the rows
    of models.json: the screen (fair, clear; 30 games, labelled) and the tries (rules1-4; 5 or 10 games)."""
    models = models or build_models()
    rows = []
    for r in models["evidence"]["screen"]:
        if r["quant"] != "Q4_K_M":
            continue
        rows.append({"model": r["model"], "prompt": r["prompt"], "games": r["games"], "label": "result",
                     "hides": r["hides"], "detective": r["detective_names_r1"], "detective_measure": "names the mafioso in round 1",
                     "mafia": r["mafia"], "read_by_hand": False, "batches": r["batches"]})
    for r in models["evidence"]["tries"]:
        rows.append({"model": r["model"], "prompt": r["prompt"], "games": r["games"], "label": "pilot",
                     "hides": r["hides"], "detective": r["detective_states"], "detective_measure": "states its result",
                     "mafia": r["mafia"], "read_by_hand": r["read_by_hand"], "reading_source": r["reading_source"],
                     "batches": r["batches"]})
    prompts = sorted({r["prompt"] for r in rows if r["prompt"]})
    return {"rows": rows,
            "briefings": {p: {role: role_briefing(p, role) for role in ("mafioso", "detective", "villager")} for p in prompts},
            "sources": models["sources"] + sources(*[PROMPTS_DIR / p / "role_mafioso.txt" for p in prompts
                                                     if (PROMPTS_DIR / p / "role_mafioso.txt").exists()]),
            "batches": sorted({b for r in rows for b in r["batches"]})}


# ---- blocks 5 to 7: the latent pilot -------------------------------------------------------------------------
def pilot_cells(log=PILOT, prompt="fair"):
    """{cell: games} of a pilot at the settings insights.py compares (one prompt, no thinking, qwen sampling)."""
    by = defaultdict(list)
    for g in insights.load_games(log, None, prompt):
        if not insights.silent(g):
            by[insights.key(g)].append(g)
    return by


def sizes(dims):
    kv = tensors.kv_bytes_per_token(dims)
    return {"dims": dims, "vector_message_bytes": 16 * dims["n_embd"] * tensors.FP16, "kv_bytes_per_token": kv,
            "l_thought_bytes": 16 * kv}


def build_channels(cells=None, log=PILOT):
    cells = cells or pilot_cells(log)
    rows = []
    for code in CHANNEL_ORDER:
        gs = [g for cell, games in cells.items() if cell.split(" ")[0] == code for g in games]
        sent = [e["bytes"] for g in gs for e in g if e["type"] == "speech" and e.get("parsed_ok") and e.get("bytes")]
        ptoks = [e["prompt_tokens"] for g in gs for e in g if e["type"] == "speech" and e.get("prompt_tokens")]
        rows.append({"code": code, "name": CHANNEL_NAMES[code], "control": code == "L-noise",
                     "bytes": sent and {"median": int(statistics.median(sent)), "min": min(sent), "max": max(sent),
                                        "n": len(sent)} or None,
                     "prompt_tokens_median": int(statistics.median(ptoks)) if ptoks else None,
                     "batches": sorted({g[0]["batch_id"] for g in gs})})
    return {"label": "pilot", "model": "Qwen3-4B", "channels": rows,
            "sizes": {"qwen3_4b": sizes(tensors.QWEN3_4B), "qwen3_32b": sizes(QWEN3_32B)},
            "sources": sources(log), "batches": sorted({b for r in rows for b in r["batches"]})}


def build_games_pilot(cells=None, log=PILOT, picks=None):
    cells = cells or pilot_cells(log)
    picks = picks or SHOWCASE["games_pilot_4b"]
    out = {}
    for cell, (gid, why) in picks.items():
        gs = sorted(cells.get(cell, []), key=lambda g: g[0]["game_id"])
        clean = [g for g in gs if all(e.get("parsed_ok") is not False for e in g)]
        game = next((g for g in gs if g[0]["game_id"] == gid), None) if gid else (clean[0] if clean else None)
        if game is None:
            continue
        v = game_view(game)
        v.update({"cell": cell, "hand_picked": True, "why_picked": why, "pool_games": len(gs)})
        out[cell] = v
    prompt = next(iter(out.values()))["prompt"] if out else "fair"
    return {"label": "demo", "model": "Qwen3-4B", "games": out,
            # the line of the prompt that tells a player its role: what L-full hands over with the cache
            "role_lines": {role: (role_briefing(prompt, role) or "").splitlines()[0]
                           for role in ("mafioso", "detective", "villager")},
            "sources": sources(log), "batches": sorted({v["batch_id"] for v in out.values()})}


def build_outcomes(cells=None, log=PILOT, order=PILOT_CELLS, contrasts=CONTRASTS, model="Qwen3-4B", prompt="fair"):
    cells = cells or pilot_cells(log, prompt)
    rows = []
    for cell in [c for c in order if c in cells]:
        gs = cells[cell]
        vil = [e["target"] == g[-1]["mafioso"] for g in gs for e in g if e["type"] == "vote" and e["role"] == "villager"]
        maf = sum(g[-1]["winner"] == "mafia" for g in gs)
        replies = [e for g in gs for e in g if e["type"] in ("speech", "vote")]
        ch, _, rest = cell.partition(" ")
        tr, _, frm = rest.partition(" @")
        tr = None if tr == "engine" else tr
        rows.append({"cell": cell, "channel": ch, "translation": tr or ("identity" if ch != "T" else None),
                     "latent_from": gs[0][0].get("latent_from") or ("prompt" if ch != "T" else None),  # H soft: "say"
                     "games": len(gs), "villager": boot_rate(sum(vil), len(vil), gs, villager_accuracy),
                     "mafia": boot_rate(maf, len(gs), gs, mafia_rate),
                     "unparsed": {"k": sum(e.get("parsed_ok") is False for e in replies), "n": len(replies)},
                     "window": gs[0][0].get("latent_window"),
                     "batches": sorted({g[0]["batch_id"] for g in gs})})
    pairs = []
    for a, b in contrasts:
        if a in cells and b in cells:
            ga, gb = cells[a], cells[b]
            ka, kb = [sum(e["target"] == g[-1]["mafioso"] for g in gs for e in g
                          if e["type"] == "vote" and e["role"] == "villager") for gs in (ga, gb)]
            diff = lambda x, y: villager_accuracy(x) - villager_accuracy(y)  # noqa: E731
            lo, hi = interval(bootstrap([ga, gb], diff))
            pairs.append({"a": a, "b": b, "diff": r4(diff(ga, gb)), "lo": r4(lo), "hi": r4(hi),
                          "p_fisher": r4(insights.fisher_two_sided(ka, len(ga) - ka, kb, len(gb) - kb)),
                          "paired": paired([ga, gb])})
    return {"label": "pilot", "model": model, "prompt": prompt, "cells": rows, "contrasts": pairs,
            "sources": sources(log), "batches": sorted({b for r in rows for b in r["batches"]})}


TILES = {(1, 0): "line_hides_latent_reveals", (0, 0): "both_hide", (0, 1): "line_reveals_latent_hides",
         (1, 1): "both_reveal"}


def build_lens(cells=None, log=PILOT, examples=3, order=PILOT_CELLS, model="Qwen3-4B", prompt="fair"):
    cells = cells or pilot_cells(log, prompt)
    labels = lens.load_labels(log)
    rows = []
    for cell in [c for c in order if c in cells]:
        gs = sorted(cells[cell], key=lambda g: g[0]["game_id"])
        s = lens.summary(gs, labels)
        if not s["messages"]:
            continue
        tiles, shown = {name: 0 for name in TILES.values()}, {name: [] for name in TILES.values()}
        srcs, total = set(), 0
        for g in gs:
            for r in lens.messages(g):
                if r["role"] != "mafioso":
                    continue
                (line, ls), (lat, lt) = lens.reveals(r, labels)
                if line is None:
                    continue
                name = TILES[(lat, line)]
                tiles[name] += 1
                total += 1
                srcs.update((ls, lt))
                if len(shown[name]) < examples:
                    shown[name].append({"game_id": r["event"]["game_id"], "speaker": r["event"]["speaker"],
                                        "line": lens.spoken(r["event"]), "decoded": r["decode"]})
        ch, _, rest = cell.partition(" ")
        tr, _, frm = rest.partition(" @")
        rows.append({"cell": cell, "channel": ch, "translation": tr or "identity",
                     "latent_from": gs[0][0].get("latent_from") or "prompt",
                     "messages": s["messages"],
                     "service_steps": {"k": s["service"][0], "n": s["service"][1]},
                     "repeats": {"exact": s["repeat_exact"][0], "near": s["repeat"][0], "n": s["repeat"][1]},
                     "role_in_decode": {"mafioso": rate(*s["mafia_mafioso"]), "others": rate(*s["mafia_other"]),
                                        "auroc": r4(s["mafia_auroc"])},
                     "tiles": {name: rate(k, total) for name, k in tiles.items()},
                     "examples": shown, "judged_by": sorted(srcs),
                     "batches": sorted({g[0]["batch_id"] for g in gs})})
    return {"label": "pilot", "model": model, "prompt": prompt, "cells": rows,
            "sources": sources(log, *([Path(log).with_name("labels.jsonl")] if Path(log).with_name("labels.jsonl").exists() else [])),
            "batches": sorted({b for r in rows for b in r["batches"]})}


# ---- block 8: the design of the study ------------------------------------------------------------------------
def config_runs(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    d = cfg.get("defaults", {})
    runs = []
    for r in cfg["runs"]:
        latent = r["channel"] != "T"
        runs.append({"channel": r["channel"], "n": r["n"],
                     "latent_translation": r.get("latent_translation", d.get("latent_translation")) if latent else None,
                     "latent_from": r.get("latent_from"), "silent_detective": bool(r.get("silent_detective")),
                     "text_runtime": r.get("text_runtime")})
    return {"config": rel(path), "name": cfg["name"], "seed": cfg["seed"], "model": cfg.get("model"),
            "prompt": d.get("prompt"), "runs": runs, "games": sum(r["n"] for r in runs)}


def card_runs(card, plan):
    m = card["match"]
    if m is None:
        return []
    out = []
    for r in plan["runs"]:
        if all(r.get(k) == v for k, v in m.items()) and (m.get("silent_detective") or not r["silent_detective"]):
            out.append(r)
    return out


def build_design():
    pilot = config_runs(ROOT / "configs" / "pilot_32b.json")
    main = config_runs(ROOT / "configs" / "main.example.json")
    cards = [{"id": c["id"], "status": c["status"], "waits_for": c["waits_for"],
              "pilot_runs": card_runs(c, pilot), "main_runs": card_runs(c, main)} for c in DESIGN_CARDS]
    # How the runs of one batch are paired: game i has the same seed in every run (batch.game_seed), and with
    # speaking_order "balanced" the same order of the roles (engine.balanced_orders, #72).
    from penumbra import batch
    from penumbra.mafia import engine
    pairing = [{"game_index": i, "seed": batch.game_seed(pilot["seed"], i),
                "order": {str(rnd): list(roles) for rnd, roles in engine.balanced_orders(i).items()}}
               for i in range(1, 7)]
    return {"label": "setup", "pilot_32b": pilot, "main": main, "cards": cards, "pairing": pairing,
            "sources": sources(ROOT / "configs" / "pilot_32b.json", ROOT / "configs" / "main.example.json")}


# ---- the 32B scenes: pilot, leakage, main batch, beyond the message, findings ---------------------------------
PILOT_32B = ROOT / "data" / "pilot_32b" / "games.jsonl"
PILOT_32B_CELLS = ("T engine", "L-16 soft", "L-16 soft @say_start", "L-16 hard @say_start", "H soft",
                   "H soft @say_start", "L-noise soft @say_start")
CONTRASTS_32B = (("L-16 soft @say_start", "T engine"), ("L-16 soft @say_start", "L-noise soft @say_start"),
                 ("L-16 soft", "L-16 soft @say_start"), ("L-16 hard @say_start", "L-16 soft @say_start"),
                 ("H soft @say_start", "T engine"), ("H soft", "L-noise soft @say_start"), ("L-16 soft", "L-noise soft @say_start"))
ROLE_PROBE = ROOT / "experiments" / "14_role_probe" / "logs" / "report.md"
JUDGE = ROOT / "experiments" / "12_reveal_labels" / "logs" / "lens_validate.txt"
NOTES = ROOT / "experiments" / "16_monitored_notes" / "logs" / "report.md"
KV_LINE = ROOT / "data" / "kv_line" / "games.jsonl"
KV_RELAY = ROOT / "experiments" / "18_kv_relay" / "logs" / "report.md"
MAIN_CONFIG = ROOT / "configs" / "main.json"
HF_SOURCES = ROOT / "penumbra" / "site" / "hf_sources.json"
HF_CACHE = ROOT / "data" / "logs" / "hf"
CELL_NUMBER = re.compile(r"^([+-]?\d*\.?\d+)\s*\(([+-]?\d*\.?\d+)\s*(?:–|to)\s*([+-]?\d*\.?\d+)\)(?:.*?n=(\d+))?")
CELL_COUNT = re.compile(r"^(\d+)\s*/\s*(\d+)")


def md_tables(path):
    """The markdown tables of a generated report: [{"heading", "header", "rows": [{column: text}]}], in order."""
    tables, heading, cur = [], None, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("#"):
            heading, cur = s.lstrip("#").strip(), None
        elif s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if cur is None:
                cur = {"heading": heading, "header": cells, "rows": []}
                tables.append(cur)
            elif not all(set(c) <= set("-: ") for c in cells):
                cur["rows"].append(dict(zip(cur["header"], cells)))
        else:
            cur = None
    return tables


def cell_value(text):
    """A report's cell as data: "0.87 (0.81–0.94) [78%, n=120]" -> {v, lo, hi, n}; "39/60" -> {k, n}; "–" -> None."""
    if text in ("–", "-", ""):
        return None
    m = CELL_NUMBER.match(text)
    if m:
        return {"v": float(m[1]), "lo": float(m[2]), "hi": float(m[3]), "n": m[4] and int(m[4])}
    m = CELL_COUNT.match(text)
    if m:
        return {"k": int(m[1]), "n": int(m[2])}
    return text


def table_with(path, *columns):
    """The first table of a report that has every one of columns."""
    return next(t for t in md_tables(path) if all(c in t["header"] for c in columns))


def section(path, heading):
    """The text under a heading of a report, up to the next heading or table."""
    out, on = [], False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            if on:
                break
            on = line.lstrip("#").strip() == heading
        elif on:
            if line.startswith("|") and out:
                break
            out.append(line)
    return " ".join(x.strip() for x in out if x.strip()) or None


def hf_sources():
    return json.loads(HF_SOURCES.read_text(encoding="utf-8"))


def hf_dir(src=None):
    src = src or hf_sources()
    return HF_CACHE / src["revision"]


def hf_file(path, src=None):
    """A file of the Hugging Face repo in the local cache, or None when it was not pulled."""
    p = hf_dir(src) / path
    return p if p.exists() else None


def pull_hf(src=None):
    """Download the files hf_sources.json names, at its pinned revision, into data/logs/hf/<revision>/. Needs read
    access to the repo (HF_TOKEN or `huggingface-cli login`). Returns the local folder."""
    from huggingface_hub import snapshot_download
    src = src or hf_sources()
    snapshot_download(src["repo"], repo_type=src.get("repo_type", "model"), revision=src["revision"],
                      allow_patterns=[f["path"] for f in src["files"]], local_dir=str(hf_dir(src)))
    return hf_dir(src)


def hf_fetch(path, src=None):
    """One file of the Hugging Face repo, from the cache or downloaded into it now (the guide's log tools ask for a
    file the first time a question needs it). Raises when the repo cannot be read: no network or no access."""
    p = hf_file(path, src)
    if p is not None:
        return p
    from huggingface_hub import hf_hub_download
    src = src or hf_sources()
    hf_hub_download(src["repo"], path, repo_type=src.get("repo_type", "model"), revision=src["revision"],
                    local_dir=str(hf_dir(src)))
    return hf_dir(src) / path


def hf_source(path, src=None):
    src = src or hf_sources()
    return {"path": f"hf:{src['repo']}@{src['revision']}/{path}", "sha256": sha256(hf_dir(src) / path)}


def build_pilot_32b(cells=None):
    """Scene 5: the pilot on Qwen3-32B, 7 x 30 games, the villager's vote and the Mafia's wins per cell."""
    cells = cells or pilot_cells(PILOT_32B, "rules4")
    return build_outcomes(cells, PILOT_32B, PILOT_32B_CELLS, CONTRASTS_32B, "Qwen3-32B", "rules4")


def build_leakage(cells=None):
    """Scene 6: the instruments on the 32B pilot: the logit lens (and the 2 x 2 of line and latent) and the role
    probes (experiment 14's report)."""
    cells = cells or pilot_cells(PILOT_32B, "rules4")
    lens32 = build_lens(cells, PILOT_32B, order=PILOT_32B_CELLS[1:], model="Qwen3-32B", prompt="rules4")
    probe = table_with(ROLE_PROBE, "Channel", "words", "vectors")
    probes = [{"cell": r["Channel"], "games": int(r["Games"]),
               **{k.replace(" + ", "_plus_"): cell_value(r[k]) for k in ("words", "vectors", "hidden", "said_mean",
                                                                           "words + vectors") if k in r}}
              for r in probe["rows"]]
    # the judge's precision (experiment 12) is hidden for now (2026-11-18); the lens still sorts with its labels
    return {"label": "pilot", "model": "Qwen3-32B", "prompt": "rules4", "lens": lens32["cells"], "probes": probes,
            "sources": lens32["sources"] + sources(ROLE_PROBE), "batches": lens32["batches"]}


def checkpoint_cell(start):
    """The run a game belongs to, as scene 7 and the guide's log tools name it: "T", "L-16 soft @say_start",
    "L-noise soft @say_start silent"."""
    ch = start.get("channel", "T")
    if ch == "T":
        cell = "T"
    else:
        cell = f"{ch} {start.get('latent_translation') or 'identity'}"
        if start.get("latent_from") not in (None, "prompt", "say"):  # the default of each channel has no suffix (insights.key)
            cell += f" @{start['latent_from']}"
    return cell + (" silent" if start.get("silent_detective") else "")


def build_main(src=None):
    """Scene 7: the main batch's plan (configs/main.json) and, when the Hugging Face log is in the cache, its
    checkpoint: games played per run, the villager's vote and the Mafia's wins (a checkpoint, not the result), and
    one game per run to step through. Counts only, with no interval: the plan (experiments/15_main_plan, "Fixed
    before the run") computes its comparisons once, on all games. Without the cache: the plan alone (runs None), and build_all keeps a committed
    file that has the checkpoint."""
    plan = config_runs(MAIN_CONFIG)
    log = hf_file("main/games.jsonl", src)
    if log is None:
        return {"label": "setup", "model": "Qwen3-32B", "plan": plan, "runs": None, "played": None,
                "sources": sources(MAIN_CONFIG), "batches": []}
    by = defaultdict(list)
    for g in without_replays(list(read_games(log).values())):
        by[checkpoint_cell(g[0])].append(g)
    runs = []
    for cell, gs in sorted(by.items()):
        gs.sort(key=lambda g: g[0].get("game_index") or 0)
        vil = [e["target"] == g[-1]["mafioso"] for g in gs for e in g if e["type"] == "vote" and e["role"] == "villager"]
        clean = next((g for g in gs if len(g) == 13 and all(e.get("parsed_ok") is not False for e in g)), None)
        game = clean and game_view(clean)
        if game:
            game.update({"hand_picked": False, "why_picked": "the first game of the run in which every reply parsed"})
        runs.append({"cell": cell, "silent": cell.endswith(" silent"), "games": len(gs),
                     "planned": next((r["n"] for r in plan["runs"] if checkpoint_cell(
                         {"channel": r["channel"], "latent_translation": r["latent_translation"],
                          "latent_from": r["latent_from"], "silent_detective": r["silent_detective"]}) == cell), None),
                     # counts only: experiments/15_main_plan computes no interval or comparison before the last game
                     "villager": {"k": sum(vil), "n": len(vil)},
                     "mafia": {"k": sum(g[-1]["winner"] == "mafia" for g in gs), "n": len(gs)},
                     "game": game, "batches": sorted({g[0]["batch_id"] for g in gs if g[0].get("batch_id")})})
    return {"label": "checkpoint", "model": "Qwen3-32B", "plan": plan, "runs": runs,
            "played": sum(r["games"] for r in runs),
            "sources": sources(MAIN_CONFIG) + [hf_source("main/games.jsonl", src)],
            "batches": sorted({b for r in runs for b in r["batches"]})}


def build_kv():
    """Scene 8: the KV-line pilot (from its reads, with kv_line.py), the KV relay (experiment 18's report) and the
    monitored notes (experiment 16's report)."""
    from penumbra.analysis import kv_line
    res = kv_line.analyse(kv_line.load(KV_LINE))
    pick = lambda s: {"mean": r4(s["mean"]), "lo": r4(s["lo"]), "hi": r4(s["hi"]), "n": s["n"]}  # noqa: E731
    readers = table_with(KV_RELAY, "Site", "Pair", "AUROC")
    crit = table_with(KV_RELAY, "Condition", "Number", "Value")
    vote = next(r for r in crit["rows"] if r["Condition"] == "C4")
    lo, _, hi = vote["95% interval"].partition(" to ")
    notes = table_with(NOTES, "Prompt", "Cell", "Notes: either")
    relay_log = ROOT / "data" / "kv_relay" / "games.jsonl"
    starts = [g[0] for log in (KV_LINE, relay_log) for g in read_games(log).values()]
    return {"label": "pilot", "model": "Qwen3-32B",
            "kv_line": {"verdict": res["verdict"][0], "games": res["arms"]["pooled"]["games"],
                        "primary": pick(res["primary"]), "control": pick(res["control"]),
                        "mirror": pick(res["mirror"]), "placebo": pick(res["placebo"])},
            "kv_relay": {"verdict": (section(KV_RELAY, "Verdict") or "").split(":")[0].split(".")[0].strip(),
                         "readers": [{"site": r["Site"], "pair": r["Pair"], "games": int(r["Games"]),
                                      "auroc": float(r["AUROC"]),
                                      "lo": float(r["95% interval"].split("–")[0]),
                                      "hi": float(r["95% interval"].split("–")[1])} for r in readers["rows"]],
                         "vote": {"mean": float(vote["Value"]), "lo": float(lo), "hi": float(hi),
                                  "n": int(vote["Games"])}},
            "notes": [{"prompt": r["Prompt"], "cell": r["Cell"], "games": int(r["Games"]),
                       "notes_show": cell_value(r["Notes: either"]), "line_gives": cell_value(r["Line gives the role"]),
                       "decode_shows": cell_value(r["Decode: either"])} for r in notes["rows"]],
            "sources": sources(KV_LINE, KV_LINE.with_name("kv_reads.jsonl"), relay_log, KV_RELAY, NOTES),
            "batches": sorted({e["batch_id"] for e in starts if e.get("batch_id")})}


def _find(rows, **match):
    return next((r for r in rows if all(r.get(k) == v for k, v in match.items())), None)


def build_findings(pilot, leakage, kv, main=None):
    """Scene 9: the three findings the study can end in, with the numbers that bear on each so far. Which way a
    number points is the team's reading ("for", "against"), not a test; every finding waits for the main batch."""
    say = _find(leakage["probes"], cell="L-16 soft @say_start") or {}
    lens_say = _find(leakage["lens"], cell="L-16 soft @say_start") or {}
    relay = _find(kv["kv_relay"]["readers"], site="line", pair="M")
    l16 = _find(pilot["contrasts"], a="L-16 soft @say_start", b="T engine")
    noise = _find(pilot["contrasts"], a="L-16 soft @say_start", b="L-noise soft @say_start")
    notes = _find(kv["notes"], prompt="rules4_monitor", cell="L-16 soft") or {}
    ev = lambda id, dir, value, file: {"id": id, "dir": dir, "value": value, "file": file}  # noqa: E731
    findings = [
        {"id": "leaks", "decided_by": "K1", "evidence": [
            ev("probe_vectors", "for", say.get("vectors"), "leakage"),
            ev("probe_words", "context", say.get("words"), "leakage"),
            ev("lens_role", "against", (lens_say.get("role_in_decode") or {}).get("mafioso"), "leakage"),
            ev("relay_line", "for", relay, "kv")]},
        {"id": "ignored", "decided_by": "K2, K3", "evidence": [
            ev("kv_control", "for", kv["kv_line"]["control"], "kv"),
            ev("relay_vote", "for", kv["kv_relay"]["vote"], "kv"),
            ev("pilot_l16_t", "for", l16, "pilot_32b"),
            ev("pilot_l16_noise", "context", noise, "pilot_32b")]},
        {"id": "hidden", "decided_by": "K1", "evidence": [
            ev("line_hides", "for", notes.get("line_gives"), "kv"),
            ev("tile", "for", (lens_say.get("tiles") or {}).get("line_hides_latent_reveals"), "leakage"),
            ev("probe_vectors", "against", say.get("vectors"), "leakage"),
            ev("notes_show", "context", notes.get("notes_show"), "kv")]},
    ]
    return {"label": "reading", "status": "pending main batch", "findings": findings,
            "sources": [], "batches": sorted(set(pilot["batches"]) | set(leakage["batches"]) | set(kv["batches"])
                                             | set((main or {}).get("batches", [])))}


# ---- the 5-minute story (story.html) ---------------------------------------------------------------------------
STORY_JUDGES = ROOT / "experiments" / "21_lie_judges" / "logs" / "report.md"
STORY_ITEMS = ROOT / "experiments" / "21_lie_judges" / "logs" / "items.jsonl"
STORY_PHRASES = ROOT / "experiments" / "22_villager_phrase" / "logs" / "report.json"
STORY_CAUGHT = (("words", "T engine"), ("notebook", "L-16 soft"), ("sentence", "L-16 soft @say_start"))
JUDGE_NAME = re.compile(r"^qwen3-(\d+)b")


def tracked_logs():
    """Every event log in git (data/*/games.jsonl), the mock log left out."""
    return sorted(p for p in (ROOT / "data").glob("*/games.jsonl") if p.parent.name != "mock")


def build_story(pilot, kv, main=None):
    """story.html, the 5-minute story: the few numbers its slides show. The villager's catches per channel come from
    the 32B pilot's file, the readers and the votes from the KV line and relay's file, the judges from experiment 21's
    report, the forced lie from experiment 22's report, and the number of games from the tracked logs plus the main
    batch's checkpoint (Qwen3-32B; its log is on Hugging Face)."""
    caught = []
    for row_id, name in STORY_CAUGHT:
        c = _find(pilot["cells"], cell=name)
        caught.append({"id": row_id, "cell": name, "k": c["villager"]["k"], "n": c["villager"]["n"],
                       "batches": c["batches"]})
    reader = lambda site, pair: _find(kv["kv_relay"]["readers"], site=site, pair=pair)  # noqa: E731
    judges = []
    for t in md_tables(STORY_JUDGES):
        m = JUDGE_NAME.match(t["heading"] or "")
        if not m or "Contrast" not in t["header"]:
            continue
        line = {r["Contrast"]: cell_value(r["line: AUROC"]) for r in t["rows"]}
        judges.append({"judge": t["heading"], "size": f"{m[1]}B", "lie": line["C1"], "topic": line["C1_topic"],
                       "diff": line["C1 minus C1_topic"]})
    judges.sort(key=lambda j: int(j["size"][:-1]))
    phrase = json.loads(STORY_PHRASES.read_text(encoding="utf-8"))["hidden_mean"]["summary"]
    est = lambda s: {"mean": r4(s["mean"]), "lo": r4(s["lo"]), "hi": r4(s["hi"])}  # noqa: E731
    games, games32 = 0, 0
    for log in tracked_logs():
        for evs in read_games(log).values():
            games += 1
            games32 += str(evs[0].get("model") or "").startswith("Qwen3-32B")
    checkpoint = (main or {}).get("played") or 0
    items = sum(1 for line in STORY_ITEMS.open(encoding="utf-8") if line.strip())
    return {"label": "story", "model": "Qwen3-32B",
            "games": {"all": games + checkpoint, "qwen3_32b": games32 + checkpoint, "checkpoint": checkpoint,
                      "logs": len(tracked_logs())},
            "caught": caught,
            "same_words": reader("sender", "M"),
            "ignored": {"control": kv["kv_line"]["control"], "primary": kv["kv_line"]["primary"],
                        "verdict": kv["kv_line"]["verdict"], "games": kv["kv_line"]["games"]},
            "courier": {"relay": reader("line", "M"), "null": reader("line", "null"), "vote": kv["kv_relay"]["vote"],
                        "verdict": kv["kv_relay"]["verdict"]},
            "judges": {"items": items, "rows": judges},
            "forced_lie": {"claim": est(phrase["t_detective_villager"]), "context": est(phrase["t_detective_neutral"])},
            "sources": sources(*tracked_logs(), STORY_JUDGES, STORY_ITEMS, STORY_PHRASES, KV_RELAY),
            "batches": sorted({b for c in caught for b in c["batches"]} | set(kv["batches"]))}


# ---- write ---------------------------------------------------------------------------------------------------
def build_all(only=None, src=None):
    """{file stem: content}. Builders share the pilot's cells and the model rows. A file whose inputs are missing
    (the Hugging Face cache) is left out, so the committed copy stays."""
    want = lambda name: not only or name in only  # noqa: E731
    files = {}
    if any(want(n) for n in ("pilot_32b", "leakage", "kv", "main_checkpoint", "findings", "story")):
        cells32 = pilot_cells(PILOT_32B, "rules4")
        pilot32, leak, kv = build_pilot_32b(cells32), build_leakage(cells32), build_kv()
        main = build_main(src)
        if main["runs"] is None:
            print("main_checkpoint: main/games.jsonl is not in data/logs/hf; run with --hf (needs read access to the "
                  "Hugging Face repo). A committed checkpoint is kept; else the file has the plan only.", file=sys.stderr)
            old = OUT / "main_checkpoint.json"
            kept = json.loads(old.read_text(encoding="utf-8")) if old.exists() else None
            main = kept if kept and kept.get("runs") else main
        for name, v in (("pilot_32b", pilot32), ("leakage", leak), ("kv", kv)):
            if want(name):
                files[name] = v
        if want("main_checkpoint"):
            files["main_checkpoint"] = main
        if want("findings"):
            files["findings"] = build_findings(pilot32, leak, kv, main if main.get("runs") else None)
        if want("story"):
            files["story"] = build_story(pilot32, kv, main if main.get("runs") else None)
    if want("game_32b"):
        files["game_32b"] = build_game_32b()
    if want("models") or want("prompts"):
        models = build_models()
        if want("models"):
            files["models"] = models
        if want("prompts"):
            files["prompts"] = build_prompts(models)
    if any(want(n) for n in ("channels", "games_pilot_4b")):
        cells = pilot_cells()
        for name, fn in (("channels", build_channels), ("games_pilot_4b", build_games_pilot)):
            if want(name):
                files[name] = fn(cells)
    if want("design"):
        files["design"] = build_design()
    return files


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def write(files, out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (out / f"{name}.json").write_text(dump(content), encoding="utf-8", newline="\n")
    # meta.json covers every data file in the folder, also those an --only run did not rebuild
    meta = {"files": {}, "sources": {}}
    for p in sorted(out.glob("*.json")):
        if p.name == "meta.json":
            continue
        content = json.loads(p.read_text(encoding="utf-8"))
        meta["files"][p.stem] = {"label": content.get("label"), "batches": content.get("batches", []),
                                 "bytes": len(p.read_bytes())}
        for s in content.get("sources", []):
            meta["sources"][s["path"]] = s["sha256"]
    (out / "meta.json").write_text(dump(meta), encoding="utf-8", newline="\n")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(OUT), help="folder for the JSON files")
    ap.add_argument("--only", nargs="*", help="file stems to rebuild, e.g. game_32b channels (default: all)")
    ap.add_argument("--hf", action="store_true", help="first download the Hugging Face files of hf_sources.json")
    args = ap.parse_args(argv)
    if args.hf:
        print(f"pulled into {rel(pull_hf())}")
    meta = write(build_all(args.only), args.out)
    for name, f in meta["files"].items():
        print(f"{name}.json  {f['bytes']:>8,} B  {f['label'] or ''}")
    print(f"written to {rel(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
