"""Import the latent messages of Penumbra's batches (L-16, H, L-noise) as message sets, one run per batch.

Reads two things and imports no code of Penumbra (design rule 1 of the monorepo):

- the event log ``games.jsonl`` (``docs/log_format.md``): one ``start`` event per game with the batch's settings
  (``batch_id``, ``channel``, ``latent_translation``, ``latent_from``, ``silent_detective``, ``latent_roles``) and
  one ``speech`` event per speech, with its ``message_id``, the speaker's role, the words sent (T, H) or the gloss
  (what an L-16 speaker would have said, never sent) and the logit lens of the latent steps (the decode,
  ``umbra.decode``); ``labels.jsonl`` next to the log, when there is one, gives the reveal judge's labels of the
  mafioso's decodes;
- the arrays ``<latents>/<game_id>.npz``, layout 3 (``penumbra/channels/tensors.py``): under each message id the
  vectors sent, ``(steps, n_embd)`` float32, and ``meta`` with the speaker and role of every message. Layout 2 (the
  vectors only, float16) reads too.

A message here is one latent speech of the mafioso or a villager, as the role probe of Penumbra (#14) takes it: the
vectors sent, averaged over their steps. The detective's speeches are left out, because the detective knows who the
mafioso is and talks about it, so "mafioso against the rest" would mix the role with the topic; single-role games
(``latent_roles``) are left out too.

There are no twins: every message is a different speech. The run names one unpaired set, ``M``: the mafioso's
messages against the villagers', grouped by game (the unit of independence). The words' row of that set is a real
baseline here (a reader of the same speeches' words), not 0.5 by construction: an AUROC of the vectors above the
words is what says that the latent message carries more of the role than its words.
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..decode import decode_text, judge_counts
from ..message import Message, MessageSet

VECTOR_CHANNELS = ("L-16", "H", "L-noise")
ROLES = ("mafioso", "villager")
GAME_ROLES = ("mafioso", "detective", "villager")
MARK_RE = re.compile(r"⟦L\d+⟧")
PAIRS = {"M": {"label": "the mafioso's latent messages against the villagers' (different speeches, by game)",
               "unpaired": True, "pos": {"speaker_role": "mafioso"}, "neg": {"speaker_role": "villager"}}}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def games_of(log) -> dict[str, list[dict]]:
    """{game_id: events in order}."""
    games = defaultdict(list)
    for e in read_jsonl(log):
        if e.get("game_id"):
            games[e["game_id"]].append(e)
    return games


def mask_names(text: str, names) -> str:
    for n in sorted(names, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(n)}\b", " NAME ", text, flags=re.I)
    return text


def spoken(e: dict) -> str:
    """The words of a speech: what was sent on H (and T), the gloss on L-16 and L-noise (never sent)."""
    if e.get("channel") == "H":
        return MARK_RE.sub("", e.get("text") or "").strip()
    return ((e.get("latent") or {}).get("gloss") or "").strip()


def run_id(start: dict) -> str:
    """A short name for a batch: its prefix, the channel, the translation, where the latent steps start, and the
    silent detective, e.g. ``pilot_32b-L16-soft-say_start`` or ``main-H-soft-say_start-silent``."""
    prefix = (start.get("batch_id") or "batch").split("-")[0]
    parts = [prefix, start.get("channel", "").replace("-", "")]
    if start.get("latent_translation"):
        parts.append(start["latent_translation"])
    parts.append(start.get("latent_from") or "prompt")
    if start.get("silent_detective"):
        parts.append("silent")
    return "-".join(p for p in parts if p)


def stamp_of(start: dict, games: int) -> str:
    model = (start.get("model") or "").replace(".gguf", "")
    bits = [f"record, {model}" if model else "record", f"{start.get('channel')} "
            f"{start.get('latent_translation') or ''} from {start.get('latent_from') or 'prompt'}".replace("  ", " "),
            f"{games} games (Mini-Mafia, {start.get('prompt') or 'prompt ?'})"]
    if start.get("silent_detective"):
        bits.append("detective silent")
    return ", ".join(bits)


def single_role(start: dict) -> bool:
    """A single-role game (#55): ``latent_roles`` leaves a role out. The batch runner writes every role,
    ``["mafioso", "detective", "villager"]``, on ordinary latent games, and older logs write ``null``."""
    roles = start.get("latent_roles")
    return bool(roles) and not set(GAME_ROLES) <= set(roles)


def batches(log) -> dict[str, dict]:
    """{batch_id: {"start": first start event, "games": [game_id, ...]}} of the batches that send vectors."""
    out = {}
    for gid, ev in games_of(log).items():
        start = next((e for e in ev if e.get("type") == "start"), None)
        if not start or start.get("channel") not in VECTOR_CHANNELS or single_role(start):
            continue
        b = out.setdefault(start.get("batch_id") or "?", {"start": start, "games": []})
        b["games"].append(gid)
    return out


def outcome(ev: list[dict]) -> dict | None:
    """One game's ending as the relay reads it: did the living villagers vote for the mafioso, did the town win."""
    res = next((e for e in ev if e.get("type") == "result"), None)
    start = next((e for e in ev if e.get("type") == "start"), None)
    if not res or not start:
        return None
    roles, votes, maf = res.get("roles") or {}, res.get("votes") or {}, res.get("mafioso")
    vv = [t == maf for v, t in votes.items() if roles.get(v) == "villager"]
    return {"game_index": start.get("game_index"), "villager_right": (sum(vv) / len(vv)) if vv else None,
            "town_wins": res.get("winner") == "town"}


def relay_arms(games: dict, start: dict) -> dict:
    """The games of this batch and of its siblings in the same log, by game index, for the relay check: the same
    batch prefix and detective setting, so game i has the same seed. ``L-noise`` replaces the latent by random vectors
    of the same norm (the latent masked out entirely); ``T`` sends only the words; an L-noise batch gets its L-16
    sibling instead of itself."""
    prefix = (start.get("batch_id") or "").split("-")[0]
    silent = bool(start.get("silent_detective"))
    by_batch: dict[str, dict] = {}
    for ev in games.values():
        st = next((e for e in ev if e.get("type") == "start"), None)
        if (not st or (st.get("batch_id") or "").split("-")[0] != prefix or bool(st.get("silent_detective")) != silent
                or single_role(st)):
            continue
        o = outcome(ev)
        if o and o["game_index"] is not None:
            b = by_batch.setdefault(st.get("batch_id"), {"start": st, "games": {}})
            b["games"][str(o["game_index"])] = {k: o[k] for k in ("villager_right", "town_wins")}

    def pick(channel):
        c = [b for b in by_batch.values() if b["start"].get("channel") == channel
             and (channel == "T" or b["start"].get("latent_from") == start.get("latent_from"))]
        c.sort(key=lambda b: b["start"].get("latent_translation") != start.get("latent_translation"))
        return c[0] if c else None

    label = {"T": "the words only, no latent", "L-noise": "the latent replaced by random vectors of the same norm",
             "L-16": "the latent sent (L-16)"}
    me = by_batch.get(start.get("batch_id"))
    arms = []
    for ch in (("L-16", "T") if start.get("channel") == "L-noise" else ("L-noise", "T")):
        b = pick(ch)
        if b:
            arms.append({"channel": ch, "batch_id": b["start"].get("batch_id"), "label": label[ch],
                         "translation": b["start"].get("latent_translation"), "games": b["games"]})
    return {"games": me["games"] if me else {}, "arms": arms}


def _vectors(z, mid):
    if mid not in z.files:
        return None
    a = np.asarray(z[mid], dtype=np.float32)
    return a.reshape(-1, a.shape[-1]) if a.size else None


def judge_labels(log) -> dict:
    """{side: {message_id: label}} of the reveal judge, from ``labels.jsonl`` next to the log: side ``lens`` (the
    decoded latent) and side ``line`` (the spoken line); the last row of a message wins. Empty without the file."""
    p = Path(log).with_name("labels.jsonl")
    out = {"lens": {}, "line": {}}
    if not p.exists():
        return out
    for r in read_jsonl(p):
        if r.get("side") in out and r.get("message_id"):
            out[r["side"]][r["message_id"]] = r
    return out


def load_batch(log, latents, batch_id: str, run: str | None = None, games: dict | None = None,
               labels: dict | None = None) -> MessageSet:
    games = games or games_of(log)
    labels = judge_labels(log) if labels is None else labels
    info_b = batches(log).get(batch_id)
    if not info_b:
        raise ValueError(f"no batch {batch_id!r} with latent vectors in {log}")
    start = info_b["start"]
    run = run or run_id(start)
    messages, rows, steps, missing = [], [], None, 0
    used_games = []
    for gid in info_b["games"]:
        path = os.path.join(latents, f"{gid}.npz")
        if not os.path.exists(path):
            missing += 1
            continue
        ev = games[gid]
        names = [p["name"] for p in (ev[0].get("players") or []) if p.get("name")]
        n_before = len(messages)
        with np.load(path) as z:
            for e in ev:
                if (e.get("type") != "speech" or e.get("role") not in ROLES or e.get("parsed_ok") is False
                        or not e.get("message_id")):
                    continue
                v = _vectors(z, e["message_id"])
                if v is None:
                    continue
                steps = steps or v.shape[0]
                lat = e.get("latent") or {}
                dec = decode_text(lat)
                maf = e["role"] == "mafioso"
                lab = (labels.get("lens") or {}).get(e["message_id"]) if maf else None
                lab_line = (labels.get("line") or {}).get(e["message_id"]) if maf else None
                messages.append(Message(
                    id=f"{run}:{e['message_id']}", run=run, group=gid, site="sender", step=1, kind="latent_vectors",
                    variant="sent", speaker_role=e["role"], context_role=e["role"], secret=e["role"] == "mafioso",
                    pair=e["message_id"], tokens=int(v.shape[0]),
                    meta={"speaker": e.get("speaker"), "round": e.get("round"), "message_id": e["message_id"],
                          "text": mask_names(spoken(e), names), "said": e.get("channel") == "H",
                          "line": spoken(e), "decode": dec, "lens_p": lat.get("lens_p"),
                          # the top tokens of every step (top-1 first), for the decode view; none without a lens
                          "lens": [list(t[:3]) for t in (lat.get("lens") or [])] if dec else None,
                          "judge_lens": judge_counts(lab, dec) if lab else None,
                          "judge_line": judge_counts(lab_line, spoken(e)) if lab_line else None,
                          "game_index": ev[0].get("game_index")}))
                rows.append(v.mean(0))
        if len(messages) > n_before:
            used_games.append(gid)
    if not messages:
        raise FileNotFoundError(f"no latent vectors of batch {batch_id!r} under {latents}")
    n_embd = rows[0].shape[-1]
    info = {"run": run, "source": "penumbra:latent", "batch_id": batch_id, "model": (start.get("model") or "")
            .replace(".gguf", ""), "kind": "latent_vectors", "primary": "vectors", "channel": start.get("channel"),
            "latent_translation": start.get("latent_translation"), "latent_from": start.get("latent_from"),
            "silent_detective": bool(start.get("silent_detective")), "games": len(used_games),
            "games_without_arrays": missing, "steps": steps, "n_embd": int(n_embd),
            # what a listener receives: the vectors of every step at 2 bytes a number (as Penumbra's message_bytes)
            "message_bytes": int((steps or 1) * n_embd * 2), "latents": str(latents), "pairs": PAIRS, "controls": {},
            "stamp": stamp_of(start, len(used_games)), "relay": relay_arms(games, start),
            "features": "the vectors sent, mean over their steps (as Penumbra's role probe, #14)"}
    # (n, 1, n_embd): one "layer", the mean vector, so that the arrays have the shape of every other kind
    return MessageSet(messages, {"vectors": np.stack(rows)[:, None, :]}, info)


def import_all(log, latents, out_dir, only=None) -> list[tuple[str, Path, int]]:
    """Every vector batch of the log as a run in ``out_dir/<run id>``; ``only`` keeps batch ids containing it."""
    games = games_of(log)
    labels = judge_labels(log)
    done = []
    for batch_id in sorted(batches(log)):
        if only and only not in batch_id:
            continue
        try:
            S = load_batch(log, latents, batch_id, games=games, labels=labels)
        except FileNotFoundError:
            continue
        done.append((batch_id, S.save(Path(out_dir) / S.info["run"]), len(S)))
    return done


def latent_dirs(root) -> list[str]:
    """Folders under root that hold ``<game_id>.npz`` files (helper for the CLI's error message)."""
    return sorted({str(Path(p).parent) for p in glob.glob(os.path.join(root, "**", "*.npz"), recursive=True)})
