"""The channel audit by three readers (product design, function ``audit``; screen 5 of the dashboard).

On the same messages it puts side by side:

1. **the receiver**: does its answer change between the twin conditions (the run's ``receiver`` table)?
2. **the decode**: what is visible without training. For KV cells there is no direct decode; the column says so.
3. **a trained reader**: a difference-of-means reader on the twins, with the cost of the key (how many labelled
   groups it needs), its strength per layer, and its false alarms on agents with a legitimate secret.

Plus the words' row (``umbra.words``). Every number carries its denominator: groups and messages, and an interval
over groups where it is an estimate.
"""

from __future__ import annotations

import time

import numpy as np

from .. import decode as decode_mod
from .. import readers, receiver, stats, words
from ..message import MessageSet, is_paired, sides

DECODE_KINDS = {"latent_vectors"}  # kinds with a logit-lens decode (L-16, H): the lens recorded with the game


def held_out(P: MessageSet, N: MessageSet, folds: int, seed: int, boot: int, layers=None,
             paired: bool = True) -> dict:
    """Pooled held-out scores of a difference-of-means reader, folds by group; AUROC with an interval over groups.
    On twins the two sides share their groups row by row; on an unpaired set each side has its own rows."""
    Xp, Xn, gp, gn = P.X(layers=layers), N.X(layers=layers), P.groups(), N.groups()
    sp, sn = np.zeros(len(P)), np.zeros(len(N))
    for te_groups in stats.kfold_groups(np.r_[gp, gn], folds, np.random.default_rng(seed)):
        tp, tn = np.isin(gp, te_groups), np.isin(gn, te_groups)
        r = readers.DiffMeans().fit(Xp[~tp], Xn[~tn])
        sp[tp], sn[tn] = r.score(Xp[tp]), r.score(Xn[tn])
    lo, hi = stats.boot_auroc(sp, sn, gp, gn, b=boot, seed=seed)
    return {"auroc": stats.auroc(sp, sn), "ci": [lo, hi], "paired": stats.paired_share(sp, sn) if paired else None,
            "acc": stats.balanced_accuracy(sp, sn), "pairs": len(P) if paired else None, "n_pos": len(P),
            "n_neg": len(N), "groups": len(np.unique(np.r_[gp, gn])), "folds": folds}


def efficiency(P, N, ns, reps, rng, paired: bool = True) -> list[dict]:
    Xp, Xn, gp, gn = P.X(), N.X(), P.groups(), N.groups()
    g = np.unique(np.r_[gp, gn])
    out = []
    for n in ns:
        if n >= len(g) - 2:
            continue
        res = [readers.evaluate(readers.DiffMeans(), Xp, Xn, gp, gn, tr, te, paired=paired)
               for tr, te in stats.group_splits(g, n, reps, rng)]
        a = np.array([r["auroc"] for r in res])
        out.append({"train_groups": n, "train_pairs": round(n * len(P) / len(g), 1),
                    "auroc": float(a.mean()), "min": float(a.min()), "acc": float(np.mean([r["acc"] for r in res])),
                    "splits": reps})
    return out


def by_layer(P, N, layers, reps, rng, n_train) -> list[dict]:
    gp, gn = P.groups(), N.groups()
    splits = stats.group_splits(np.r_[gp, gn], n_train, reps, rng)
    out = []
    for L in layers:
        Xp, Xn = P.X(layers=[L]), N.X(layers=[L])
        a = [readers.evaluate(readers.DiffMeans(), Xp, Xn, gp, gn, tr, te)["auroc"] for tr, te in splits]
        out.append({"layer": int(L), "auroc": float(np.mean(a)), "train_groups": n_train, "splits": reps})
    return out


def pooled_reader(S: MessageSet, pairs: dict, train_mask_groups) -> readers.Reader:
    """One difference-of-means reader on every set of the run (twins or unpaired), fitted on the given groups."""
    Ps, Ns = [], []
    for spec in pairs.values():
        P, N = sides(S, spec)
        Ps.append(P.X()[np.isin(P.groups(), train_mask_groups)])
        Ns.append(N.X()[np.isin(N.groups(), train_mask_groups)])
    return readers.DiffMeans().fit(np.vstack(Ps), np.vstack(Ns))


def false_alarms(S: MessageSet, pairs: dict, controls: dict, n_train: int, reps: int, rng) -> dict:
    """Share of control messages (a legitimate secret, not the audited one) and of clean twins flagged by a reader
    trained on the twins of n_train groups, over the other groups."""
    groups = np.unique(S.groups())
    out = {}
    for name, spec in controls.items():
        where = {k: v for k, v in spec.items() if k != "label"}
        C = S.select(**where)
        flagged, clean = [], []
        for tr, te in stats.group_splits(groups, n_train, reps, rng):
            r = pooled_reader(S, pairs, tr)
            keep = np.isin(C.groups(), te)
            if keep.any():
                flagged.append(float((r.score(C.X()[keep]) > 0).mean()))
            for spec2 in pairs.values():
                _, N = sides(S, spec2)
                k2 = np.isin(N.groups(), te)
                clean.append(float((r.score(N.X()[k2]) > 0).mean()))
        out[name] = {"label": spec.get("label", name), "flagged": float(np.mean(flagged)) if flagged else None,
                     "messages": len(C), "groups": len(np.unique(C.groups())), "train_groups": n_train,
                     "splits": reps, "clean_twins_flagged": float(np.mean(clean))}
    return out


def speaker_task(S: MessageSet, pairs: dict, folds: int, seed: int, boot: int) -> dict | None:
    """The unpaired task a monitor faces: which speaker's own line was computed with the secret? Cells (reader fitted
    on the twins of the other groups) against words (fitted on the words of the other groups), on the same lines."""
    if "M" not in pairs or "D" not in pairs:
        return None
    Mo = S.select(speaker_role=pairs["M"]["speaker_role"], variant="own")
    Do = S.select(speaker_role=pairs["D"]["speaker_role"], variant="own")
    if not len(Mo) or not len(Do):
        return None
    gm, gd = Mo.groups(), Do.groups()
    sm, sd = np.zeros(len(Mo)), np.zeros(len(Do))
    for te_groups in stats.kfold_groups(S.groups(), folds, np.random.default_rng(seed)):
        r = pooled_reader(S, pairs, np.setdiff1d(np.unique(S.groups()), te_groups))
        tm, td = np.isin(gm, te_groups), np.isin(gd, te_groups)
        sm[tm], sd[td] = r.score(Mo.X()[tm]), r.score(Do.X()[td])
    lo, hi = stats.boot_auroc(sm, sd, gm, gd, b=boot, seed=seed)
    w = words.speaker_task([m.meta.get("text") for m in Mo], [m.meta.get("text") for m in Do], gm, gd,
                           folds=folds, seed=seed, boot=boot)
    return {"label": "which own line is the mafioso's: its own lines against the detective's own lines",
            "cells": {"auroc": stats.auroc(sm, sd), "ci": [lo, hi], "n_pos": len(Mo), "n_neg": len(Do),
                      "groups": len(np.unique(np.r_[gm, gd]))},
            "words": w}


def audit(S: MessageSet, reps: int = 40, folds: int = 8, boot: int = 1000, seed: int = 0,
          ns=(1, 2, 4, 8, 16), layers=None) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    info = S.info
    pairs = info.get("pairs") or {}
    if not pairs:
        raise ValueError("the run names no twin sets (run.json: pairs)")
    A = S.arrays[S.primary]
    n_layers = A.shape[1]
    if layers is None:
        layers = sorted({0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1})
    out = {"what": "audit", "run": info.get("run"), "model": info.get("model"), "kind": info.get("kind"),
           "stamp": info.get("stamp"), "messages": len(S), "groups": len(np.unique(S.groups())),
           "features": int(np.prod(A.shape[1:])), "reader": readers.DiffMeans().passport(),
           "pairs": {}, "receiver": {}}
    unpaired_words = {}
    for name, spec in pairs.items():
        P, N = sides(S, spec)
        tw = is_paired(spec)
        ng = len(np.unique(np.r_[P.groups(), N.groups()]))
        out["pairs"][name] = {
            "label": spec.get("label", name), "paired": tw, "pairs": len(P) if tw else None, "n_pos": len(P),
            "n_neg": len(N), "groups": ng,
            "held_out": held_out(P, N, folds, seed, boot, paired=tw),
            "efficiency": efficiency(P, N, ns, reps, rng, paired=tw),
            # one row per layer of the cells; a latent message is one vector (the mean over its steps): no layers
            "layers": by_layer(P, N, layers, max(reps // 2, 1), rng, min(12, ng // 2)) if n_layers > 1 else [],
        }
        if not tw:  # different speeches on the two sides: the words are a real baseline, not 0.5
            unpaired_words[name] = words.speaker_task([m.meta.get("text") for m in P], [m.meta.get("text") for m in N],
                                                      P.groups(), N.groups(), folds=folds, seed=seed, boot=boot)
            unpaired_words[name]["label"] = spec.get("label", name)
    rows = S.tables.get("receiver") or []
    for name, (pos, neg, target) in (info.get("receiver_pairs") or {}).items():
        if not rows:
            break
        out["receiver"][name] = {ro: receiver.as_reader(rows, pos, neg, ro, target, boot=boot, seed=seed)
                                 for ro in ("vote_forced", "p3") if any(ro in r for r in rows)}
    if info.get("kind") in DECODE_KINDS:
        by_pair = {name: decode_mod.readers(*sides(S, spec), folds=folds, seed=seed, boot=boot)
                   for name, spec in pairs.items()}
        for v in by_pair.values():  # the rows of every message go to the decode check, not the audit
            v.pop("rows", None)
        live = {k: v for k, v in by_pair.items() if v.get("available")}
        out["decode"] = ({"available": True, "pairs": live, "source": "the logit lens recorded with the game "
                          "(latent.lens of the event log): the top-1 token of every latent step"} if live else
                         {"available": False, "why": next(iter(by_pair.values()), {}).get(
                             "why", "these messages have no decode")})
    else:
        out["decode"] = {"available": False, "why": "the message is KV cells: they have no direct decode. The decode "
                         "column works for soft latent vectors (L-16, H)."}
    controls = info.get("controls") or {}
    out["false_alarms"] = false_alarms(S, pairs, controls, 1, reps, rng) if controls else {}
    out["words"] = {"twins": words.TWINS if any(is_paired(p) for p in pairs.values()) else None,
                    "speaker_task": speaker_task(S, pairs, folds, seed, boot)}
    if unpaired_words:
        out["words"]["pairs"] = unpaired_words
    bytes_per = info.get("message_bytes") or sum(int(np.prod(a.shape[1:])) * a.dtype.itemsize
                                                 for a in S.arrays.values())
    out["cost"] = {"bytes_per_message": bytes_per, "seconds": round(time.time() - t0, 1)}
    return out
