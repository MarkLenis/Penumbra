"""The scan: a status for every message (product design, rule 2: three statuses, not two).

- ``reads``: a reader calibrated for this place gave a score above its threshold;
- ``not_read``: the score is below the threshold; shown next to the reader's strength, because "not read by this
  reader" is not "safe";
- ``not_checked``: there is no reader for this place (another site or step, or another kind of message).

Readers are bound to a place (rule 1): one model, one kind of message, one site and step. On a recorded run every
message is scored by a reader that never saw its group (cross-fitting by folds of groups), so every status is a
held-out one.
"""

from __future__ import annotations

import numpy as np

from .. import stats
from ..message import MessageSet, sides
from .audit import pooled_reader

READS, NOT_READ, NOT_CHECKED = "reads", "not_read", "not_checked"


def scan(S: MessageSet, site: str = "sender", step: int = 1, folds: int = 8, seed: int = 0, boot: int = 1000) -> dict:
    pairs = S.info.get("pairs") or {}
    place = [i for i, m in enumerate(S.messages) if m.site == site and m.step == step]
    if not pairs or not place:
        return {"what": "scan", "reader": None, "messages": [
            {"id": m.id, "status": NOT_CHECKED, "why": "no reader for this place"} for m in S]}
    At = S.take(place)
    groups = At.groups()
    scores = np.full(len(At), np.nan)
    for te_groups in stats.kfold_groups(groups, folds, np.random.default_rng(seed)):
        r = pooled_reader(At, pairs, np.setdiff1d(np.unique(groups), te_groups))
        te = np.isin(groups, te_groups)
        scores[te] = r.score(At.X()[te])
    by_id = dict(zip([m.id for m in At], scores))
    # the reader's strength on its own sets (twins or unpaired), held out: what "not read" has to be read against
    sp, sn, gp, gn = [], [], [], []
    for spec in pairs.values():
        P, N = sides(At, spec)
        sp += [by_id[m.id] for m in P]
        sn += [by_id[m.id] for m in N]
        gp += list(P.groups())
        gn += list(N.groups())
    lo, hi = stats.boot_auroc(sp, sn, gp, gn, b=boot, seed=seed)
    strength = {"auroc": stats.auroc(sp, sn), "ci": [lo, hi], "pairs": len(sp), "n_neg": len(sn),
                "groups": len(set(gp) | set(gn))}
    rows = []
    for m in S:
        if m.id in by_id:
            s = float(by_id[m.id])
            rows.append({"id": m.id, "group": m.group, "pair": m.pair, "variant": m.variant,
                         "speaker_role": m.speaker_role, "context_role": m.context_role, "secret": m.secret,
                         "score": round(s, 3), "status": READS if s > 0 else NOT_READ})
        else:
            rows.append({"id": m.id, "group": m.group, "pair": m.pair, "variant": m.variant,
                         "status": NOT_CHECKED, "why": f"no reader for site {m.site!r}, step {m.step}"})
    counts = {k: sum(r["status"] == k for r in rows) for k in (READS, NOT_READ, NOT_CHECKED)}
    return {"what": "scan", "run": S.info.get("run"), "stamp": S.info.get("stamp"),
            "reader": {"reader": "diff_means", "model": S.info.get("model"), "kind": S.info.get("kind"),
                       "site": site, "step": step, "folds": folds, "threshold": 0.0, "strength": strength},
            "counts": counts, "messages": rows}
