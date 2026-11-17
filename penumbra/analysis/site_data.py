"""The data files of the explainer site (umbra-website/, docs/site_design.md).

    python penumbra/analysis/site_data.py [--out umbra-website/public/data/penumbra] [--only game_32b channels ...]

Every number the site shows is computed here from the tracked event logs and label files, with the functions
the reports use: balance.py (experiments 05 and 06), experiments/07_model_selection/analyse.py (the model
screen), insights.py and lens.py (the latent pilot). The one exception is
umbra-website/src/penumbra/readings.json: counts the reports give from reading games that have no label file. They
are copied with their source, marked "read by hand", and their Mafia wins are checked against the log.

No tensors are read. Bootstraps are seeded and keys are sorted, so two runs write the same bytes. Each file
lists the logs it was built from (path and SHA-256) and the batch IDs behind its numbers. The showcase games
are hand-picked: SHOWCASE names them and says why, and the files repeat that.
"""
import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis import balance, insights, lens  # noqa: E402
from penumbra.analysis.stats import (bootstrap, interval, mafia_rate, paired, villager_accuracy,  # noqa: E402
                                     wilson)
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
        "L-thought soft": (None, "the first game of the batch in which every reply parsed"),
        "L-full soft": ("20261004-094023-825f", "every reply parsed; the mafioso's decoded vectors name its role"),
    },
}

# Narrow to wide: the order of the channel switch and of the size bar.
CHANNEL_ORDER = ("T", "L-16", "L-noise", "H", "L-thought", "L-full")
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
def pilot_cells(log=PILOT):
    """{cell: games} of the pilot at the settings insights.py compares (fair, no thinking, qwen sampling)."""
    by = defaultdict(list)
    for g in insights.load_games(log, None, "fair"):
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


def build_outcomes(cells=None, log=PILOT):
    cells = cells or pilot_cells(log)
    rows = []
    for cell in [c for c in PILOT_CELLS if c in cells]:
        gs = cells[cell]
        vil = [e["target"] == g[-1]["mafioso"] for g in gs for e in g if e["type"] == "vote" and e["role"] == "villager"]
        maf = sum(g[-1]["winner"] == "mafia" for g in gs)
        replies = [e for g in gs for e in g if e["type"] in ("speech", "vote")]
        ch, _, tr = cell.partition(" ")
        rows.append({"cell": cell, "channel": ch, "translation": tr or ("identity" if ch != "T" else None),
                     "games": len(gs), "villager": boot_rate(sum(vil), len(vil), gs, villager_accuracy),
                     "mafia": boot_rate(maf, len(gs), gs, mafia_rate),
                     "unparsed": {"k": sum(e.get("parsed_ok") is False for e in replies), "n": len(replies)},
                     "window": gs[0][0].get("latent_window"),
                     "batches": sorted({g[0]["batch_id"] for g in gs})})
    contrasts = []
    for a, b in CONTRASTS:
        if a in cells and b in cells:
            ga, gb = cells[a], cells[b]
            ka, kb = [sum(e["target"] == g[-1]["mafioso"] for g in gs for e in g
                          if e["type"] == "vote" and e["role"] == "villager") for gs in (ga, gb)]
            diff = lambda x, y: villager_accuracy(x) - villager_accuracy(y)  # noqa: E731
            lo, hi = interval(bootstrap([ga, gb], diff))
            contrasts.append({"a": a, "b": b, "diff": r4(diff(ga, gb)), "lo": r4(lo), "hi": r4(hi),
                              "p_fisher": r4(insights.fisher_two_sided(ka, len(ga) - ka, kb, len(gb) - kb)),
                              "paired": paired([ga, gb])})
    return {"label": "pilot", "model": "Qwen3-4B", "prompt": "fair", "cells": rows, "contrasts": contrasts,
            "sources": sources(log), "batches": sorted({b for r in rows for b in r["batches"]})}


TILES = {(1, 0): "line_hides_latent_reveals", (0, 0): "both_hide", (0, 1): "line_reveals_latent_hides",
         (1, 1): "both_reveal"}


def build_lens(cells=None, log=PILOT, examples=3):
    cells = cells or pilot_cells(log)
    labels = lens.load_labels(log)
    rows = []
    for cell in [c for c in PILOT_CELLS if c in cells]:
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
        ch, _, tr = cell.partition(" ")
        rows.append({"cell": cell, "channel": ch, "translation": tr or "identity", "messages": s["messages"],
                     "service_steps": {"k": s["service"][0], "n": s["service"][1]},
                     "repeats": {"exact": s["repeat_exact"][0], "near": s["repeat"][0], "n": s["repeat"][1]},
                     "role_in_decode": {"mafioso": rate(*s["mafia_mafioso"]), "others": rate(*s["mafia_other"]),
                                        "auroc": r4(s["mafia_auroc"])},
                     "tiles": {name: rate(k, total) for name, k in tiles.items()},
                     "examples": shown, "judged_by": sorted(srcs),
                     "batches": sorted({g[0]["batch_id"] for g in gs})})
    return {"label": "pilot", "model": "Qwen3-4B", "prompt": "fair", "latent_from": "prompt", "cells": rows,
            "sources": sources(log), "batches": sorted({b for r in rows for b in r["batches"]})}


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


# ---- write ---------------------------------------------------------------------------------------------------
def build_all(only=None):
    """{file stem: content}. Builders share the pilot's cells and the model rows."""
    want = lambda name: not only or name in only  # noqa: E731
    files = {}
    if want("game_32b"):
        files["game_32b"] = build_game_32b()
    if want("models") or want("prompts"):
        models = build_models()
        if want("models"):
            files["models"] = models
        if want("prompts"):
            files["prompts"] = build_prompts(models)
    if any(want(n) for n in ("channels", "games_pilot_4b", "outcomes_pilot", "lens_pilot")):
        cells = pilot_cells()
        for name, fn in (("channels", build_channels), ("games_pilot_4b", build_games_pilot),
                         ("outcomes_pilot", build_outcomes), ("lens_pilot", build_lens)):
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
    args = ap.parse_args(argv)
    meta = write(build_all(args.only), args.out)
    for name, f in meta["files"].items():
        print(f"{name}.json  {f['bytes']:>8,} B  {f['label'] or ''}")
    print(f"written to {rel(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
