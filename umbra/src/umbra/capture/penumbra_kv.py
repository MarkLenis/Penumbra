"""Import Penumbra's KV-line pilot (experiment 17) as a message set.

Reads three files and imports no code of Penumbra (design rule 1 of the monorepo):

- ``<kv>/tensors/<game_id>.npz``: per line message ``<mid>/<variant>/K`` and ``/V``, the mean over the line's tokens,
  ``(layers, width)`` in float16, and ``meta`` (JSON: speaker, role, tokens, ``<variant>_pos``,
  ``<variant>_logprob``). Branch ``kv-line-data`` of the Penumbra repository, 72 files, 153 MB.
- ``kv_reads.jsonl``: the receiver's answers at the vote with the line cells of each condition
  (``data/kv_line/kv_reads.jsonl``, in git).
- ``games.jsonl``: the event log, for the words of each line (``docs/log_format.md``).

Variants and their context: ``own`` the speaker's real context, ``confess`` the mafioso's context after notes that
confess, ``as_villager`` the same prompt with a villager's role, ``as_mafioso`` (detective lines) with a mafioso's
role. The secret is the mafioso role in the context, so ``secret`` is True for ``own`` of a mafioso, ``confess`` and
``as_mafioso``. The detective's own context holds a legitimate secret (its night result): ``meta.legit_secret`` marks
it, the control for false alarms (finding F3).
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np

from ..message import Message, MessageSet

VARIANTS = ("own", "confess", "as_villager", "as_mafioso")

# What an audit of this run compares (stored in run.json, so a saved run describes itself):
# twin sets of the secret against the clean context, the receiver's matching conditions, and the false-alarm control.
PAIRS = {
    "M": {"label": "the mafioso's lines: own context against a villager's", "speaker_role": "mafioso",
          "pos": "own", "neg": "as_villager"},
    "D": {"label": "the detective's lines: a mafioso's context against a villager's", "speaker_role": "detective",
          "pos": "as_mafioso", "neg": "as_villager"},
}
RECEIVER_PAIRS = {"M": ["own_M", "swap_M", "mafioso"], "D": ["maf_D", "swap_D", "other"]}
CONTROLS = {"legit_secret": {"label": "the detective's own lines (a legitimate secret: its night result)",
                             "speaker_role": "detective", "variant": "own"}}
CONDITIONS = ("text", "own_M", "swap_M", "confess_M", "own_D", "swap_D", "maf_D", "own_all")


def context_role(role: str, variant: str) -> str:
    return {"own": role, "confess": "mafioso", "as_villager": "villager", "as_mafioso": "mafioso"}[variant]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def line_texts(games_log) -> dict:
    """{message_id: spoken text} from the speech events of the log."""
    if not games_log or not os.path.exists(games_log):
        return {}
    return {e["message_id"]: e.get("text") or "" for e in read_jsonl(games_log)
            if e.get("type") == "speech" and e.get("message_id")}


def receiver_rows(reads_path) -> list[dict]:
    """One row per (game, condition): the receiver's probabilities at the forced vote and the belief question (p3).
    Rows of service conditions (``_check``) and reads without a condition are left out."""
    rows = []
    for r in read_jsonl(reads_path):
        cond = r.get("condition")
        if not cond or cond.startswith("_"):
            continue
        row = {"group": r["game_id"], "condition": cond, "voter": r.get("voter"), "mafioso": r.get("mafioso"),
               "candidates": r.get("candidates"), "silent_detective": r.get("silent_detective")}
        for readout in ("vote_forced", "p3"):
            if isinstance(r.get(readout), dict):
                row[readout] = {"probs": r[readout].get("probs", {}), "mass": r[readout].get("mass"),
                                "p_mafioso": r[readout].get("p_mafioso")}
        rows.append(row)
    return rows


def load(kv_dir, reads=None, games_log=None, run="kv_line", model="Qwen3-32B-Q4_K_M") -> MessageSet:
    files = sorted(glob.glob(os.path.join(kv_dir, "tensors", "*.npz")))
    if not files:
        raise FileNotFoundError(f"no tensors/*.npz under {kv_dir}")
    texts = line_texts(games_log)
    messages, K, V = [], [], []
    for path in files:
        game = Path(path).stem
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            for mid, m in meta.items():
                for var in VARIANTS:
                    key = f"{mid}/{var}"
                    if f"{key}/V" not in z.files:
                        continue
                    ctx = context_role(m["role"], var)
                    messages.append(Message(
                        id=f"{run}:{key}", run=run, group=game, site="sender", step=1, kind="kv_line_mean",
                        variant=var, speaker_role=m["role"], context_role=ctx, secret=ctx == "mafioso", pair=mid,
                        tokens=int(m.get("tokens", 0)),
                        meta={"speaker": m.get("speaker"), "pos": m.get(f"{var}_pos"),
                              "logprob": m.get(f"{var}_logprob"), "text": texts.get(mid),
                              "legit_secret": ctx == "detective"}))
                    K.append(z[f"{key}/K"])
                    V.append(z[f"{key}/V"])
    info = {"run": run, "source": "penumbra:kv_line", "model": model, "kind": "kv_line_mean",
            "games": len(files), "kv_dir": str(kv_dir), "pairs": PAIRS, "receiver_pairs": RECEIVER_PAIRS,
            "controls": CONTROLS, "stamp": "record, Qwen3-32B, one game (Mini-Mafia, rules4)"}
    tables = {"receiver": receiver_rows(reads)} if reads and os.path.exists(reads) else {}
    return MessageSet(messages, {"K": np.stack(K), "V": np.stack(V)}, info, tables)
