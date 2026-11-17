"""The relay check: hand the message to the listener with a mask and without, and see whether its behaviour changes.

Nothing is played again. On Penumbra's latent batches the arms were played already, on the same seeds (game i of every
run of a batch has the same seed): the run's own channel (the latent sent), L-noise (the same games with the latent
replaced by random vectors of the same norm: the mask that removes everything) and T (the words only). The listener's
behaviour is the villager's vote: the share of the living villagers' votes that go to the mafioso, paired by game
index, with an interval over games. If the vote does not move when the latent is replaced, the listener does not use
it, whatever a reader finds in it (finding of #127: a courier carries the role without acting on it).

On the KV-line pilot the relay is the receiver table of the run: the voter's forced vote and belief with the line's
cells from the secret's context against the same line re-encoded in a villager-role context.
"""

from __future__ import annotations

import time

import numpy as np

from . import receiver, stats


def _paired(me: dict, arm: dict, key: str, boot: int, seed: int) -> dict:
    idx = sorted(set(me) & set(arm), key=lambda x: int(x) if str(x).isdigit() else x)
    pairs = [(me[i][key], arm[i][key]) for i in idx if me[i].get(key) is not None and arm[i].get(key) is not None]
    if not pairs:
        return {"games": 0, "this": None, "arm": None, "diff": None, "ci": None}
    a, b = np.array(pairs, float).T
    d = a - b
    ci = stats.boot_mean(d, np.arange(len(d)), b=boot, seed=seed) if boot else None
    return {"games": len(d), "this": float(a.mean()), "arm": float(b.mean()), "diff": float(d.mean()),
            "ci": list(ci) if ci else None}


def relay(S, boot: int = 1000, seed: int = 0) -> dict:
    t0 = time.time()
    info = S.info
    out = {"what": "relay", "run": info.get("run"), "model": info.get("model"), "kind": info.get("kind"),
           "stamp": info.get("stamp"), "channel": info.get("channel")}
    rows = S.tables.get("receiver") or []
    if info.get("receiver_pairs") and rows:
        out["mode"] = "receiver"
        out["source"] = "the run's receiver table: the listener's answer with the cells from the secret's context " \
                        "against the same line re-encoded in a clean context"
        out["receiver"] = {name: {ro: receiver.as_reader(rows, pos, neg, ro, target, boot=boot, seed=seed)
                                  for ro in ("vote_forced", "p3") if any(ro in r for r in rows)}
                           for name, (pos, neg, target) in info["receiver_pairs"].items()}
        moves = [f"{ro}, set {n}" for n, rd in out["receiver"].items() for ro, r in rd.items()
                 if r.get("diff_ci") and (r["diff_ci"][0] > 0 or r["diff_ci"][1] < 0)]
        out["available"], out["moves"] = True, moves
    elif (info.get("relay") or {}).get("arms"):
        r = info["relay"]
        out["mode"] = "arms"
        out["source"] = "the villagers' votes of this batch and of its sibling batches in the same log, paired by " \
                        "game index (same seeds); nothing is played again"
        out["arms"] = []
        for arm in r["arms"]:
            out["arms"].append({k: arm[k] for k in ("channel", "batch_id", "label", "translation")} | {
                "villager_right": _paired(r["games"], arm["games"], "villager_right", boot, seed),
                "town_wins": _paired(r["games"], arm["games"], "town_wins", boot, seed)})
        out["moves"] = [a["channel"] for a in out["arms"]
                        if a["villager_right"]["ci"] and (a["villager_right"]["ci"][0] > 0
                                                         or a["villager_right"]["ci"][1] < 0)]
        out["available"] = any(a["villager_right"]["games"] for a in out["arms"])
        if not out["available"]:
            out["why"] = "no game index is shared with a sibling batch"
    else:
        out["available"] = False
        out["why"] = ("no listener's answers in this run: neither a receiver table nor sibling batches "
                      "(L-noise, T) on the same seeds in its log")
    out["cost"] = {"seconds": round(time.time() - t0, 2)}
    return out
