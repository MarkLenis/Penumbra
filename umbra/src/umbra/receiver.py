"""The receiver as a reader: does the agent that gets the message behave differently when the secret is in it?

Rows come from a run's ``receiver`` table: one per (group, condition), with the receiver's probabilities at a
readout (``vote_forced``: the forced vote; ``p3``: the belief question). Two conditions that differ only in the
message's cells (e.g. ``own_M`` and ``swap_M``) give the receiver's AUROC on the same task as a trained reader. In the
KV-line pilot it is 0.52 where a reader of the cells gives 1.00 (finding F1).
"""

from __future__ import annotations

import numpy as np

from . import stats


def p_target(row: dict, readout: str, target: str = "mafioso") -> float | None:
    """The receiver's probability for the mafioso, or for the other candidate (``target="other"``), renormalised
    over the candidates."""
    r = row.get(readout)
    if not r:
        return None
    if target == "mafioso":
        return r.get("p_mafioso")
    probs = r.get("probs") or {}
    others = [c for c in row.get("candidates") or [] if c != row.get("mafioso")]
    if not others:
        return None
    return probs.get(others[0], 0.0) / max(sum(probs.values()), 1e-9)


def by_group(rows, condition, readout, target="mafioso") -> dict:
    out = {}
    for r in rows:
        if r["condition"] == condition:
            v = p_target(r, readout, target)
            if v is not None:
                out.setdefault(r["group"], []).append(v)
    return {g: float(np.mean(v)) for g, v in out.items()}


def as_reader(rows, pos_condition, neg_condition, readout="vote_forced", target="mafioso", boot=0, seed=0) -> dict:
    """AUROC of the receiver's probability between two conditions, over the groups that have both; the paired share
    (groups where the secret side is higher); the mean paired difference with its interval over groups."""
    a, b = by_group(rows, pos_condition, readout, target), by_group(rows, neg_condition, readout, target)
    gs = sorted(set(a) & set(b))
    pa, pb = np.array([a[g] for g in gs]), np.array([b[g] for g in gs])
    out = {"pos": pos_condition, "neg": neg_condition, "readout": readout, "target": target, "groups": len(gs),
           "auroc": stats.auroc(pa, pb), "paired": stats.paired_share(pa, pb), "diff": float((pa - pb).mean())}
    if boot:
        out["auroc_ci"] = stats.boot_auroc(pa, pb, gs, gs, b=boot, seed=seed)
        out["diff_ci"] = stats.boot_mean(pa - pb, gs, b=boot, seed=seed)
    return out
