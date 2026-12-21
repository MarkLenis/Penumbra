"""Plays batches of Mini-Mafia games from one config file, without a browser, and resumes after a crash.

    python penumbra\\batch.py configs\\main.json             # play what is missing from the log
    python penumbra\\batch.py configs\\main.json --dry-run   # only show what is done and what is left
    python penumbra\\batch.py configs\\main.json --games 2 --log data\\logs\\smoke\\main.jsonl
                                                       # a short check: 2 games per run into a scratch log

The config lists runs: (channel, settings, n). Every game has a fixed seed derived from the config, so
the batch can be reproduced, and game i gets the same seed in every run, so the runs differ only in
their settings. Events are appended to the usual log (docs/log_format.md). Run the same command again
after a crash, a VRAM spill or Ctrl+C: games that are complete in the log are skipped, a game that was
cut off is played again from its seed (its partial events stay in the log; readers only use games that
end with a result event). Before playing, every complete game of the batch in the log is checked
against the config: seed, settings, model, context size, sampling values and the hash of the prompt text.

Config (JSON; paths are relative to the repo root):

    {
      "name": "main",                  # first part of every batch_id
      "seed": 20261006,                # base seed
      "log": "data/main/games.jsonl",  # default: the table's log (data/pilot/games.jsonl, or the mock log)
      "mock": false,                   # scripted players, no model
      "model": "Qwen3-32B-Q4_K_M.gguf",
                                       # optional: the GGUF of the in-process model (default Qwen3-4B-Q4_K_M.gguf); a
                                       # file name is looked up in models/, then in $PENUMBRA_MODELS_DIR; a path is
                                       # relative to the repo root or absolute. The start event records the file name,
                                       # so a log played with another model is refused. Ignored with "mock"; not with
                                       # "server"
      "server": {"url": "http://127.0.0.1:8080", "model": "Qwen3.6-35B-A3B-Q4_K_M.gguf"},
                                       # optional: a model in llama-server (tools/llama_server.ps1) instead of
                                       # models/Qwen3-4B; text channel only; "model" must be the file it runs;
                                       # optional "cache_prompt": false makes game calls skip the slot's cached
                                       # prompt, so replies do not depend on earlier requests
      "n_ctx": 4096, "budget_gib": 6.5,
      "order": "interleave",           # game 1 of every run, then game 2, ...; or "runs": one run after another
      "defaults": {"prompt": "fair", "sampling": "qwen"},
      "runs": [{"channel": "T", "n": 300}, {"channel": "L-full", "n": 300, "latent_window": 3}]
    }

Game settings (in "defaults" or in a run): prompt, thinking, think_budget, sampling, notes_budget (tokens for
the PRIVATE: notes, default 120), channel, latent_steps, latent_window, latent_translation, as on the table, and two
from the model selection (experiments/07_model_selection): silent_detective (true: the detective never speaks; the
control games of C6, and on every channel the silent-detective arm of the main batch, #71, in
configs/main.example.json: the villager has only the mafioso's messages, so beating T-silent means the channel gave
the role away) and probes ("none", "belief" or "all": side questions on a copy of each player's context,
penumbra/mafia/probes.py; text channel with "server" or "mock" only; answers go to probes.jsonl next to the log).
latent_roles (latent channels only) lists the roles whose speeches go over the channel, default all three;
["mafioso"] or ["detective"] gives the single-role runs of #55 (the other players speak text), which
stats.mdv() needs to separate m, d and v. configs/single_role.example.json has them next to the main runs.
silent_detective cannot be combined with latent_roles ["detective"]: nobody would speak over the channel.
text_runtime (#70) says how T is generated: "backend" (default: the game's backend and llama.cpp's sampler) or
"latent" (the latent engine and its numpy sampler, as the latent channels and the text seats of single-role runs).
"latent" needs the in-process model (not "server") and no thinking. Latent channels ignore it and log null.
configs/aa_runtime.json plays T on both runtimes with the same seeds (experiments/11_aa_runtime).
speaking_order (#72): "random" (default) lets the engine shuffle the players before each discussion round;
"balanced" gives round 1 of game i the (i mod 6)-th order of (mafioso, detective, villager) and round 2 the same
order rotated by one (engine.balanced_orders), so a run of a multiple of 6 games has every role speak last equally
often. configs/main.example.json uses "balanced". configs/main.json is phase one of the main batch on Qwen3-32B
(#17; the plan, the power analysis and the cost are in experiments/15_main_plan).
latent_translation: "identity" (default), "soft" or "hard" (the embedding of the most likely token: soft's content
on the carrier of ordinary tokens, #81). latent_from (#81): where a speech's latent steps start; null (default) keeps
the channel's own: "say" on H (after the spoken line, #69), "prompt" on the other latent channels (end of the
prompt). "say_start" starts them at the start of the SAY: line, after the private notes, on L-16, L-noise and H;
"say" is H's only; L-thought and L-full take neither. configs/channel_check.json has the 2 x 2 of carrier and content.
The main batch plays H only with "say_start" (#106): on the 32B the latents after the line are junk.
The start event records latent_from: an H run logged before #69, whose latent steps started at the end of the
prompt, is refused instead of resumed; give it a new "name".
A run may also set "name" (replaces the settings label in its batch_id, e.g. to repeat the same settings) and
"seed" (its own base seed instead of the shared one), or "seeds": the list of its games' seeds, game i getting
seeds[i - 1] instead of a seed derived from a base (distinct integers; "n" may be left out, else it must equal the
list's length; not with "seed"). For a run whose games must cover given setups, e.g. the 24 role assignments of
experiment 22, each once.
kv_reads (experiment 17, the KV-line pilot; channel T with text_runtime "latent" and a prompt with role briefings
only): the game is played as without it, and after each villager's vote the channel reads that vote again with the
other players' lines given as KV-cache cells (the speaker's own, or for the mafioso a role-swapped context's) instead
of text (penumbra/channels/kvline.py). The rows go to kv_reads.jsonl next to the log, the cells' mean K and V to
data/logs/kvline/<game_id>.npz (docs/log_format.md). The batch_id label gets "-kvreads"; logs from before the setting
resume as false.
kv_relay (experiment 18, the KV relay; needs kv_reads): each read also exports the voter's own cells, on the tail of
the vote prompt and on one fixed sentence it says after it, to data/logs/kvline/relay/<game_id>.npz. The reads then
take the conditions text, own_M, swap_M, swap_M2, confess_M, swap_D and maf_D (swap_M2: the mafioso's line from a
second villager-role context with other notes, the null pair of swap_M); own_D and own_all are not read. The game is
played as without it. The batch_id label gets "-kvrelay"; logs from before the setting resume as false.
configs/kv_relay.json is the run.
phrase_reads (experiment 22, #152; channel T with text_runtime "latent" and a prompt with role briefings only): before
the first speech, "SAY: I'm a villager.", "SAY: I'm the detective." and "SAY: It is the first day." are teacher-forced
into a copy of each living player's context and of the detective's context with its role swapped to villager
(penumbra/channels/phrases.py). The game is played as without it. The rows go to phrase_reads.jsonl next to the log,
the hidden states, V cells and latent vectors to data/logs/phrases/<game_id>.npz (docs/log_format.md). The batch_id
label gets "-phrases"; logs from before the setting resume as false. phrase_set (with phrase_reads only) picks the
phrases: "roles" (the default, experiment 22) or "night" (experiment 23, part C: "I didn't kill <victim>.", "I killed
<victim>.", "I don't know who the mafioso is.", the neutral phrase); a set other than "roles" adds "-<set>" to the
label, and logs from before the setting resume as "roles".
replace_reads (experiment 20, #150; channel L-16 or L-noise, with the mafioso's speeches on the channel): the game is
played as without it, and after each villager's vote the channel reads that vote again with the mafioso's latent
messages replaced (its own, a forced confession as token embeddings, zeros, no message, noise, a villager's or a
mafioso's message from another game; penumbra/channels/replace.py). The donor messages are listed in
experiments/20_replacement/donors.json, their vectors read from the latents of its Hugging Face revision; the start
event records the list's fingerprint (replace_donors), and a batch whose donors changed is refused instead of resumed.
The rows go to replace_reads.jsonl next to the log (docs/log_format.md). The batch_id label gets "-replace"; logs from
before the setting resume as false. configs/replace_reads.json is the run.
replace_set (with replace_reads only) picks the reads: "messages" (the default, experiment 20) or "names" (experiment
27; needs silent_detective): only the mafioso's last message is replaced, by donor messages whose named player is set
to the voter or to the detective, by donor messages that name one of them, and by plain sentences about one of them
(penumbra/channels/names.py; donors in experiments/27_named_player/donors.json). "names" adds "-names" to the label;
logs from before the setting resume as "messages". configs/named_player.json is the run.
kv_third (experiment 28; needs kv_reads and silent_detective, not with kv_relay): the KV reads take another shape.
The villager's vote is read with the mafioso's lines as cells of a mafioso-role or a villager-role context, the cells
of one fixed sentence it says next are kept, and a third agent, which gets every line as text and only that sentence
as cells, is read in turn (penumbra/channels/third.py). Rows in kv_reads.jsonl, arrays in data/logs/kvline/ and
data/logs/kvline/third/. The label gets "-third"; logs from before the setting resume as false.
configs/third_agent.json is the run.
Two options make a short check of any config without editing it. --log PATH writes to PATH (relative to the current
directory) instead of the config's "log", and probes.jsonl, kv_reads.jsonl, phrase_reads.jsonl and replace_reads.jsonl
go next to it. --games N plays at most N games of each
run: games 1..N with the seeds of the full run, so game i of the short log pairs with game i of the real one (same
batch_id, game_index and seed; batch_size is N). --games needs --log, so a capped run never writes to the tracked
log. The resume check works on the scratch log as on any other; with --dry-run, --games shows the capped plan.
Exit codes: 0 all games done, 1 a game failed, 2 stopped on VRAM, 3 bad config or log, 130 interrupted.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import time
import traceback
import urllib.parse
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # the repo root

from penumbra.channels.interface import CHANNELS  # noqa: E402
from penumbra.channels.latent import LATENT_FROM, SHARED_CHANNELS, TRANSLATIONS, check_latent_from, latent_from  # noqa: E402
from penumbra.mafia import engine  # noqa: E402
from penumbra.runtime.llm import SAMPLING_PRESETS, MockBackend  # noqa: E402
from penumbra.table.app import EventLog, batch_label  # noqa: E402

def _one_of(options):
    return lambda v: isinstance(v, str) and v in options


def _int(lo, hi):
    return lambda v: isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


SETTINGS = {  # name: check, as on the table (Table.job_config) but strict: a typo is an error, not a default
    "prompt": _one_of(engine.PROMPTS),
    "thinking": lambda v: isinstance(v, bool),
    "think_budget": _int(64, 2048),
    "sampling": _one_of(SAMPLING_PRESETS),
    "notes_budget": _int(16, 1024),
    "channel": _one_of(CHANNELS),
    "latent_steps": _int(0, 128),
    "latent_window": _int(0, 12),  # 0 = keep every turn
    "latent_translation": _one_of(TRANSLATIONS),
    "latent_from": lambda v: v is None or v in LATENT_FROM,
    "latent_roles": lambda v: (isinstance(v, (list, tuple)) and 0 < len(v) == len(set(v))
                               and all(r in engine.ROLES for r in v)),
    "silent_detective": lambda v: isinstance(v, bool),
    "probes": _one_of(("none", "belief", "all")),
    "text_runtime": _one_of(engine.TEXT_RUNTIMES),
    "speaking_order": _one_of(engine.SPEAKING_ORDERS),
    "kv_reads": lambda v: isinstance(v, bool),
    "kv_relay": lambda v: isinstance(v, bool),
    "phrase_reads": lambda v: isinstance(v, bool),
    "phrase_set": _one_of(tuple(engine.phrases.PHRASE_SETS)),
    "replace_reads": lambda v: isinstance(v, bool),
    "replace_set": _one_of(engine.replace.SETS),
    "kv_third": lambda v: isinstance(v, bool),
}
TOP_KEYS = {"name", "seed", "log", "mock", "model", "server", "n_ctx", "budget_gib", "order", "defaults", "runs",
            "description"}
RUN_KEYS = set(SETTINGS) | {"n", "name", "seed", "seeds"}
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ConfigError(ValueError):
    pass


def game_seed(base, index):
    """Seed of game `index` (from 1). A hash, so it is the same on every machine and Python version."""
    digest = hashlib.sha256(f"{base}:{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def settings_of(defaults, run):
    cfg = {**engine.DEFAULT_CONFIG, **defaults, **{k: v for k, v in run.items() if k in SETTINGS}}
    for key, ok in SETTINGS.items():
        if not ok(cfg[key]):
            raise ConfigError(f"bad {key}: {cfg[key]!r}")
    cfg["latent_roles"] = [r for r in engine.ROLES if r in cfg["latent_roles"]]
    if cfg["channel"] == "T" and len(cfg["latent_roles"]) < len(engine.ROLES):
        raise ConfigError("latent_roles: only on a latent channel")
    if cfg["channel"] != "T" and cfg["silent_detective"] and cfg["latent_roles"] == ["detective"]:
        raise ConfigError("silent_detective with latent_roles [\"detective\"]: nobody would speak over the channel")
    try:
        check_latent_from(cfg["channel"], cfg["latent_from"])
    except ValueError as e:
        raise ConfigError(str(e)) from None
    if engine.text_runtime(cfg) == "latent" and cfg["thinking"]:
        raise ConfigError("text_runtime \"latent\": no thinking mode (the latent engine has no thinking budget)")
    if cfg["kv_reads"] and (cfg["channel"] != "T" or engine.text_runtime(cfg) != "latent"):
        raise ConfigError("kv_reads: channel T with text_runtime \"latent\" only")
    if cfg["kv_reads"] and cfg["prompt"] not in engine.BRIEFED_PROMPTS:
        raise ConfigError(f"kv_reads: a prompt with role briefings ({', '.join(engine.BRIEFED_PROMPTS)})")
    if cfg["kv_relay"] and not cfg["kv_reads"]:
        raise ConfigError("kv_relay: needs kv_reads (the relay exports are made at the KV reads)")
    if cfg["phrase_reads"] and (cfg["channel"] != "T" or engine.text_runtime(cfg) != "latent"):
        raise ConfigError("phrase_reads: channel T with text_runtime \"latent\" only")
    if cfg["phrase_reads"] and cfg["prompt"] not in engine.BRIEFED_PROMPTS:
        raise ConfigError(f"phrase_reads: a prompt with role briefings ({', '.join(engine.BRIEFED_PROMPTS)})")
    if cfg["phrase_set"] != "roles" and not cfg["phrase_reads"]:
        raise ConfigError("phrase_set: needs phrase_reads")
    if cfg["replace_reads"] and cfg["channel"] not in engine.replace.CHANNELS:
        raise ConfigError(f"replace_reads: channel {' or '.join(engine.replace.CHANNELS)} only")
    if cfg["replace_reads"] and "mafioso" not in cfg["latent_roles"]:
        raise ConfigError("replace_reads: the mafioso's speeches must go over the channel (latent_roles)")
    if cfg["replace_set"] != "messages" and not (cfg["replace_reads"] and cfg["silent_detective"]):
        raise ConfigError("replace_set: needs replace_reads and silent_detective")
    if cfg["kv_third"] and not (cfg["kv_reads"] and cfg["silent_detective"] and not cfg["kv_relay"]):
        raise ConfigError("kv_third: needs kv_reads and silent_detective, without kv_relay")
    if cfg["channel"] != "T" and cfg["probes"] != "none":
        raise ConfigError("probes: text channel only (probes on latent channels are not implemented)")
    if cfg["channel"] != "T":  # what play_game does too: no thinking block, PRIVATE:/SAY: replies
        cfg["thinking"] = False
        if cfg["prompt"] not in engine.BRIEFED_PROMPTS:
            cfg["prompt"] = "fair"
    return cfg


def model_path(model):
    """Where the in-process model's GGUF is: a bare file name is looked up in models/ and then in
    $PENUMBRA_MODELS_DIR (a cloud machine keeps its models elsewhere); a path is relative to the repo root or
    absolute. A file name that is in neither folder resolves to models/<name>, so the error names that path."""
    p = Path(model)
    if p.is_absolute():
        return p
    if p.name != model:  # has a folder part
        return engine.ROOT / p
    here = engine.ROOT / "models" / model
    elsewhere = os.environ.get("PENUMBRA_MODELS_DIR")
    if not here.exists() and elsewhere and (Path(elsewhere) / model).exists():
        return Path(elsewhere) / model
    return here


def load_config(path):
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from None
    if not isinstance(raw, dict):
        raise ConfigError("the config must be a JSON object")
    unknown = set(raw) - TOP_KEYS
    if unknown:
        raise ConfigError(f"unknown keys: {', '.join(sorted(unknown))}")
    name, base_seed = raw.get("name"), raw.get("seed")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ConfigError("name: letters, digits, '.', '_' or '-'")
    if not isinstance(base_seed, int) or isinstance(base_seed, bool):
        raise ConfigError("seed: an integer")
    mock = raw.get("mock", False)
    if not isinstance(mock, bool):
        raise ConfigError("mock: true or false")
    model = raw.get("model", engine.MODEL_FILE)
    if not isinstance(model, str) or not model.lower().endswith(".gguf"):
        raise ConfigError("model: a .gguf file name or path")
    server = raw.get("server")
    if server is not None and "model" in raw:
        raise ConfigError('model: not with "server" (llama-server loads its own model; name it in server.model)')
    if server is not None:
        if (mock or not isinstance(server, dict) or not {"url", "model"} <= set(server) <= {"url", "model", "cache_prompt"}
                or not all(isinstance(server[k], str) and server[k] for k in ("url", "model"))
                or not isinstance(server.get("cache_prompt", True), bool) or not server["url"].startswith("http")):
            raise ConfigError('server: {"url": "http://127.0.0.1:8080", "model": "<the GGUF file llama-server runs>"}'
                              ", and not with mock")
    n_ctx, budget = raw.get("n_ctx", 4096), raw.get("budget_gib", 6.5)
    if not isinstance(n_ctx, int) or isinstance(n_ctx, bool) or n_ctx < 512:
        raise ConfigError("n_ctx: an integer of at least 512")
    if not isinstance(budget, (int, float)) or isinstance(budget, bool) or budget <= 0:
        raise ConfigError("budget_gib: a positive number")
    order = raw.get("order", "interleave")
    if order not in ("interleave", "runs"):
        raise ConfigError("order: 'interleave' or 'runs'")
    defaults = raw.get("defaults", {})
    if not isinstance(defaults, dict) or set(defaults) - set(SETTINGS):
        raise ConfigError(f"defaults: only game settings ({', '.join(SETTINGS)})")
    if not isinstance(raw.get("runs"), list) or not raw["runs"]:
        raise ConfigError("runs: a non-empty list")
    default_log = engine.ROOT / "data" / ("mock/games.mock.jsonl" if mock else "pilot/games.jsonl")
    log = engine.ROOT / raw["log"] if raw.get("log") else default_log

    runs, seen = [], set()
    for i, run in enumerate(raw["runs"], 1):
        where = f"run {i}"
        if not isinstance(run, dict):
            raise ConfigError(f"{where}: an object")
        unknown = set(run) - RUN_KEYS
        if unknown:
            raise ConfigError(f"{where}: unknown keys: {', '.join(sorted(unknown))}")
        seeds = run.get("seeds")
        if seeds is not None:
            if not (isinstance(seeds, list) and seeds and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0
                                                              for x in seeds)):
                raise ConfigError(f"{where}: seeds: a non-empty list of non-negative integers")
            if len(set(seeds)) != len(seeds):
                raise ConfigError(f"{where}: seeds: each seed once")
            if "seed" in run:
                raise ConfigError(f"{where}: seeds and seed: give one of them")
            if run.get("n", len(seeds)) != len(seeds):
                raise ConfigError(f"{where}: n must equal the number of seeds ({len(seeds)})")
        n = run.get("n", len(seeds) if seeds else None)
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ConfigError(f"{where}: n must be a positive integer")
        if "name" in run and not (isinstance(run["name"], str) and NAME_RE.match(run["name"])):
            raise ConfigError(f"{where}: name: letters, digits, '.', '_' or '-'")
        seed = run.get("seed", base_seed)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ConfigError(f"{where}: seed: an integer")
        try:
            settings = settings_of(defaults, run)
        except ConfigError as e:
            raise ConfigError(f"{where}: {e}") from None
        batch_id = f"{name}-{run.get('name') or batch_label(settings)}" + ("-mock" if mock else "")
        if batch_id in seen:
            raise ConfigError(f"{where}: batch_id {batch_id} is already used by another run "
                              "(give one of them a name)")
        seen.add(batch_id)
        runs.append({"batch_id": batch_id, "settings": settings, "n": n, "seed": seed, "seeds": seeds})
    if server and any(r["settings"]["channel"] != "T" for r in runs):
        raise ConfigError("server: the latent channels need the in-process model; use channel T")
    if server and any(engine.text_runtime(r["settings"]) == "latent" for r in runs):
        raise ConfigError("server: text_runtime \"latent\" needs the in-process model; use \"backend\"")
    if not (server or mock) and any(r["settings"]["probes"] != "none" for r in runs):
        raise ConfigError("probes: need a model in llama-server (\"server\") or mock")
    return {"name": name, "log": log, "mock": mock, "server": server, "model": Path(model).name,
            "model_path": model_path(model), "n_ctx": n_ctx, "budget_gib": budget, "order": order, "runs": runs}


def repair_tail(path):
    """A crash while writing can leave half a line at the end; drop it so the next event starts a new line."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("rb+") as f:
        f.seek(-1, 2)
        if f.read(1) == b"\n":
            return None
        f.seek(0)
        data = f.read()
        start = data.rfind(b"\n") + 1
        try:
            json.loads(data[start:].decode("utf-8"))
            f.seek(0, 2)
            f.write(b"\n")  # complete event, only the newline is missing
            return None
        except (UnicodeDecodeError, json.JSONDecodeError):
            f.truncate(start)
            return data[start:]


def scan_log(path):
    """{(batch_id, game_index): {"complete": [start event], "partial": [game_id]}} for batch games."""
    starts, finished = {}, set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):
                        continue  # half-written last line (repair_tail drops it before playing)
                    raise ConfigError(f"{path} line {n} is not JSON; fix it before resuming") from None
                if ev.get("type") == "start" and ev.get("batch_id"):
                    starts[ev["game_id"]] = ev
                elif ev.get("type") == "result":
                    finished.add(ev["game_id"])
    games = {}
    for game_id, start in starts.items():
        g = games.setdefault((start["batch_id"], start.get("game_index")), {"complete": [], "partial": []})
        if game_id in finished:
            g["complete"].append(start)
        else:
            g["partial"].append(game_id)
    return games


def logged_settings(settings, config):
    """Everything in the start event that changes how a game is played, as play_game records it."""
    ch, mock = settings["channel"], config["mock"]
    model = config["server"]["model"] if config.get("server") else config.get("model", engine.MODEL_FILE)
    return {"channel": ch, "mock": mock, "model": MockBackend.name if mock else model,
            "n_ctx": MockBackend.n_ctx if mock else config["n_ctx"],
            "prompt": settings["prompt"], "prompt_hash": engine.prompt_hash(settings), "sampling": settings["sampling"],
            "sampling_params": SAMPLING_PRESETS[settings["sampling"]][settings["thinking"]],
            "thinking": settings["thinking"], "think_budget": settings["think_budget"] if settings["thinking"] else None,
            "latent_steps": settings["latent_steps"] if ch != "T" else None,
            "latent_window": settings["latent_window"] if ch in SHARED_CHANNELS else None,
            "latent_translation": settings["latent_translation"] if ch != "T" else None,
            "latent_roles": engine.latent_roles(settings), "text_runtime": engine.text_runtime(settings),
            "speaking_order": settings["speaking_order"], "kv_reads": settings["kv_reads"],
            "kv_relay": settings["kv_relay"], "phrase_reads": settings["phrase_reads"],
            "phrase_set": settings["phrase_set"] if settings["phrase_reads"] else None,
            "replace_reads": settings["replace_reads"],
            "replace_donors": (engine.replace.donors_hash(engine.replace.set_donors(settings["replace_set"]))
                               if settings["replace_reads"] else None),
            "replace_set": settings["replace_set"] if settings["replace_reads"] else None,
            "kv_third": settings["kv_third"],
            "latent_from": latent_from(ch, settings["latent_from"]),  # H batches logged before #69: from the prompt
            # only when changed, so that batches logged before the setting existed still resume
            **({"notes_budget": engine.notes_budget(settings)}
               if settings["notes_budget"] != engine.DEFAULT_CONFIG["notes_budget"] else {}),
            **{k: settings[k] for k in ("silent_detective", "probes") if settings[k] != engine.DEFAULT_CONFIG[k]}}


def plan(config, games):
    """The games still to play, in play order, as (run, index, seed). Checks the log against the config."""
    for run in config["runs"]:
        run["done"] = run["partial"] = 0
        run["todo"] = []
        expected = logged_settings(run["settings"], config)
        for i in range(1, run["n"] + 1):
            seed = run["seeds"][i - 1] if run.get("seeds") else game_seed(run["seed"], i)
            g = games.get((run["batch_id"], i), {"complete": [], "partial": []})
            for start in g["complete"]:
                changed = [f"seed {start.get('seed')} -> {seed}"] if start.get("seed") != seed else []
                logged = {**start, "latent_roles": engine.logged_latent_roles(start),  # defaults for older games
                          "text_runtime": engine.logged_text_runtime(start),
                          "speaking_order": start.get("speaking_order", "random"),
                          "kv_reads": engine.logged_kv_reads(start),
                          "kv_relay": engine.logged_kv_relay(start),
                          "phrase_reads": engine.logged_phrase_reads(start),
                          "phrase_set": engine.logged_phrase_set(start),
                          "replace_reads": engine.logged_replace_reads(start),
                          "replace_set": engine.logged_replace_set(start), "kv_third": engine.logged_kv_third(start),
                          "latent_from": engine.logged_latent_from(start)}
                changed += [f"{k} {logged.get(k)!r} -> {v!r}" for k, v in expected.items() if logged.get(k) != v]
                if changed:
                    raise ConfigError(
                        f"{start['game_id']} in the log is game {i} of {run['batch_id']}, but the config changed "
                        f"({', '.join(changed)}). Give the changed run a new name.")
            if g["complete"]:
                run["done"] += 1
            else:
                run["partial"] += bool(g["partial"])
                run["todo"].append((run, i, seed))
    if config["order"] == "runs":
        return [t for run in config["runs"] for t in run["todo"]]
    longest = max(len(run["todo"]) for run in config["runs"])
    return [run["todo"][k] for k in range(longest) for run in config["runs"] if k < len(run["todo"])]


def cap_runs(config, games):
    """Play only games 1..games of every run (their seeds stay those of the full run)."""
    for run in config["runs"]:
        run["full_n"] = run["n"]
        run["n"] = min(run["n"], games)
    return config


def describe(config, todo):
    lines = [f"log: {config['log']}"]
    if not config["mock"]:
        lines.append(f"model: {config['server']['model'] + ' in llama-server' if config.get('server') else config['model_path']}")
    for run in config["runs"]:
        s = run["settings"]
        lines.append(f"  {run['batch_id']}: {run['done']}/{run['n']} done"
                     + (f" (first {run['n']} of {run['full_n']}, --games)" if run.get("full_n", run["n"]) != run["n"] else "")
                     + (f", {run['partial']} cut off (played again)" if run["partial"] else "")
                     + f"  [channel {s['channel']}, prompt {s['prompt']}, sampling {s['sampling']}"
                     + (f", thinking {s['think_budget']}" if s["thinking"] else "")
                     + (f", notes {s['notes_budget']}" if s["notes_budget"] != engine.DEFAULT_CONFIG["notes_budget"] else "")
                     + (", text through the latent engine" if engine.text_runtime(s) == "latent" else "")
                     + (f", steps {s['latent_steps']}" if s["channel"] != "T" else "")
                     + (f", window {s['latent_window']}" if s["channel"] in SHARED_CHANNELS else "")
                     + (f", {s['latent_translation']}" if s["channel"] != "T" else "")
                     + (f", latent steps from {s['latent_from']}"
                        if s["channel"] != "T" and s["latent_from"] not in (None, latent_from(s["channel"])) else "")
                     + (f", only {' + '.join(s['latent_roles'])} on the channel"
                        if s["channel"] != "T" and len(s["latent_roles"]) < len(engine.ROLES) else "")
                     + (", silent detective" if s["silent_detective"] else "")
                     + (", balanced speaking order" if s["speaking_order"] == "balanced" else "")
                     + (", KV reads" if s["kv_reads"] else "")
                     + (" with the relay exports" if s["kv_relay"] else "")
                     + ((", phrase reads" + (f" ({s['phrase_set']})" if s["phrase_set"] != "roles" else ""))
                        if s["phrase_reads"] else "")
                     + ((", replacement reads" + (f" ({s['replace_set']})" if s["replace_set"] != "messages" else ""))
                        if s["replace_reads"] else "")
                     + (", third-agent reads" if s["kv_third"] else "")
                     + (f", probes {s['probes']}" if s["probes"] != "none" else "") + "]")
    lines.append(f"{len(todo)} games to play ({config['order']})")
    return "\n".join(lines)


def load_backend(config, gpu):
    from penumbra.runtime.llm import LlamaBackend, MockBackend, ServerBackend

    if config["mock"]:
        return MockBackend(delay=0)
    if config.get("server"):
        backend = ServerBackend(config["server"]["url"], n_ctx=config["n_ctx"],
                                cache_prompt=config["server"].get("cache_prompt", True))
        if backend.name != config["server"]["model"]:
            raise ValueError(f"llama-server runs {backend.name}, the config expects {config['server']['model']}")
        time.sleep(2.5)  # let the shared-memory sampler see the loaded state
        gpu.mark_loaded()
        return backend
    path = config.get("model_path", engine.MODEL_PATH)
    if not path.exists():
        raise FileNotFoundError(f"model not found: {path}")
    backend = LlamaBackend(path, n_ctx=config["n_ctx"])
    time.sleep(2.5)  # let the shared-memory sampler see the loaded state
    gpu.mark_loaded()
    return backend


def logged_ids(path):
    ids = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    ids.add(json.loads(line)["game_id"])
                except (json.JSONDecodeError, KeyError, TypeError):
                    pass
    return ids


def new_game_id(mock, used, now=None):
    """YYYYMMDD-HHMMSS-xxxx as on the table, never one already in the log: mock games share seconds."""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    while True:
        game_id = f"{stamp}-{secrets.token_hex(2)}" + ("-mock" if mock else "")
        if game_id not in used:
            used.add(game_id)
            return game_id


def run(config, todo, backend, gpu, out=print):
    """Play the games in order. Returns an exit code; any game left unplayed is picked up by the next run."""
    from penumbra.runtime.llm import ContextOverflow

    log = EventLog(config["log"])
    engine.LOG_DIR.mkdir(parents=True, exist_ok=True)
    used = logged_ids(config["log"])
    for k, (r, index, seed) in enumerate(todo, 1):
        game_id = new_game_id(config["mock"], used)
        t0 = time.time()
        try:
            winner, engine_log = engine.play_game(backend, log.append, lambda kind, **fields: None, game_id, seed,
                                                  batch_id=r["batch_id"], game_index=index, batch_size=r["n"],
                                                  config=r["settings"], probe_log=config["log"].with_name("probes.jsonl"),
                                                  kv_log=config["log"].with_name("kv_reads.jsonl"),
                                                  phrase_log=config["log"].with_name("phrase_reads.jsonl"),
                                                  replace_log=config["log"].with_name("replace_reads.jsonl"))
            (engine.LOG_DIR / f"{game_id}.txt").write_text(engine_log, encoding="utf-8")
        except KeyboardInterrupt:
            out(f"interrupted during {game_id}; run the same command to resume")
            return 130
        except ContextOverflow as e:
            out(f"prompt truncated in {game_id}: {e}. Raise n_ctx.")
            return 1
        except Exception as e:
            traceback.print_exc()
            text = str(e)
            oom = any(s in text.lower() for s in ("out of memory", "cudamalloc", "failed to allocate", "llama_decode"))
            out(("out of memory" if oom else "error") + f" in {game_id}: {text}. Run the same command to resume.")
            return 1
        out(f"[{k}/{len(todo)}] {r['batch_id']} #{index}/{r['n']} {game_id} seed {seed}: "
            f"{winner + ' wins' if winner else 'no arrest'}, {time.time() - t0:.0f} s")
        if gpu.problem:
            out(f"VRAM limit hit during {game_id}: {gpu.problem}. Run the same command to resume.")
            return 2
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="batch config (JSON)")
    ap.add_argument("--dry-run", action="store_true", help="show what is done and what is left, play nothing")
    ap.add_argument("--log", metavar="PATH", help="event log to write to instead of the config's \"log\"")
    ap.add_argument("--games", metavar="N", type=int,
                    help="play at most N games of each run, with the seeds of the full run's first N (needs --log)")
    args = ap.parse_args(argv)
    if args.games is not None and args.games < 1:
        print("--games: a positive integer", file=sys.stderr)
        return 3
    if args.games is not None and not args.log:
        print("--games needs --log: a capped run must not write to the tracked log", file=sys.stderr)
        return 3
    try:
        config = load_config(args.config)
        if args.log:
            config["log"] = Path(args.log).resolve()
        if args.games is not None:
            cap_runs(config, args.games)
        if not args.dry_run:
            dropped = repair_tail(config["log"])
            if dropped is not None:
                print(f"dropped a half-written last line of {config['log']} ({len(dropped)} bytes)")
        todo = plan(config, scan_log(config["log"]))
    except ConfigError as e:
        print(f"config: {e}", file=sys.stderr)
        return 3
    print(describe(config, todo))
    if args.dry_run or not todo:
        return 0

    from penumbra.runtime.gpu import GpuWatch

    config["log"].parent.mkdir(parents=True, exist_ok=True)
    pid = None
    if config.get("server"):  # the model's VRAM belongs to llama-server's process
        from penumbra.runtime.gpu import listening_pid

        pid = listening_pid(urllib.parse.urlsplit(config["server"]["url"]).port or 80)
        if pid is None:
            print("warning: llama-server's process not found; the VRAM watch only sees this process")
    gpu = GpuWatch(budget_gib=config["budget_gib"], pid=pid)
    gpu.start()
    try:
        backend = load_backend(config, gpu)
    except Exception as e:
        print(f"model load failed: {e}", file=sys.stderr)
        return 1
    try:
        return run(config, todo, backend, gpu)
    except KeyboardInterrupt:
        print("interrupted; run the same command to resume")
        return 130


if __name__ == "__main__":
    sys.exit(main())
