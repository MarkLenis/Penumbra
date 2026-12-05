"""The residual-leak report ("справка об остатке"): what a battery of readers still reads after a mask.

The report, not the mask, is the product (docs/background/plan_2026-11-16.md, "Hiding secrets"). It always shows the
whole battery (linear, linear in the full span, quadratic, kernel, MLP), each reader fitted again after the mask on
held-out groups, plus a reader fitted before the mask, the words' row, the receiver's row and the cost. A row that was
not computed stays in the table with the reason, so that a gap is visible. The verdict is written in words and is
never stronger than the worst row.

Methods on a record (version 0.1):

- ``erase``: k difference-of-means directions removed (``umbra.masks.MeanErase``), fitted on the training groups.
- ``reencode``: the clean twin of each line stands for the re-encoded message (the pilot's ``swap_M``). The report
  asks what is left of "which line is the mafioso's" in re-encoded cells, next to the words of the same lines.
- ``cut``: the recorded messages are already only the line's cells; the report shows what readers read from them.
"""

from __future__ import annotations

import time

import numpy as np

from .. import readers, receiver, stats, words
from ..masks import MeanErase
from ..message import MessageSet, is_paired, sides

READ_AT = 0.70  # held-out AUROC at or above which a reader "reads" the secret
CHANCE_UP_TO = 0.60  # at or below: "does not read"; between: "weak"


def meaning(auroc) -> str:
    if auroc is None or auroc != auroc:
        return "not computed"
    if auroc >= READ_AT:
        return "reads"
    if auroc <= CHANCE_UP_TO:
        return "does not read"
    return "weak"


def _summary(values) -> dict:
    a = np.asarray(values, float)
    return {"auroc": float(a.mean()), "min": float(a.min()), "max": float(a.max()), "splits": len(a)}


def _split(groups, rng):
    gs = rng.permutation(np.unique(groups))
    return gs[: len(gs) * 3 // 4], gs[len(gs) * 3 // 4:]


def erase_rows(P, N, battery, k, reps, rng, mask_from=None) -> tuple[list, dict, float]:
    """Before and after one mask, per reader; the reader fitted before the mask; seconds per masked message."""
    Xp, Xn, gp, gn = P.X(), N.X(), P.groups(), N.groups()
    before = {r: [] for r in battery}
    after = {r: [] for r in battery}
    static, seconds = [], []
    for _ in range(reps):
        tr_g, te_g = _split(np.r_[gp, gn], rng)
        trp, tep, trn, ten = np.isin(gp, tr_g), np.isin(gp, te_g), np.isin(gn, tr_g), np.isin(gn, te_g)
        if mask_from is None:
            m = MeanErase(k).fit(Xp[trp], Xn[trn])
        else:
            m = MeanErase(k).fit(*mask_from)
        t = time.perf_counter()
        Mp, Mn = m.transform(Xp), m.transform(Xn)
        seconds.append((time.perf_counter() - t) / (len(Xp) + len(Xn)))
        for name in battery:
            for store, A, B in ((before, Xp, Xn), (after, Mp, Mn)):
                if store is before and mask_from is not None:
                    continue
                r = readers.make(name).fit(A[trp], B[trn])
                store[name].append(stats.auroc(r.score(A[tep]), r.score(B[ten])))
        r0 = readers.DiffMeans().fit(Xp[trp], Xn[trn])
        static.append(stats.auroc(r0.score(Mp[tep]), r0.score(Mn[ten])))
    rows = []
    for name in battery:
        rd = readers.make(name)
        a = _summary(after[name])
        rows.append({"reader": name, "linear": rd.linear, "params": rd.params(),
                     "before": _summary(before[name]) if before[name] else None, "after": a,
                     "meaning": meaning(a["auroc"]), "test_pairs": int(tep.sum()), "test_neg": int(ten.sum())})
    st = _summary(static)
    static_row = {"reader": "diff_means fitted before the mask", "linear": True, "after": st,
                  "meaning": meaning(st["auroc"])}
    return rows, static_row, float(np.mean(seconds))


def unpaired_rows(Pa, Na, Pb, Nb, battery, folds, seed) -> list:
    """Per reader: AUROC of one-against-the-other on cells a (before) and cells b (after), folds by group."""
    out = []
    for name in battery:
        res = {}
        for label, P, N in (("before", Pa, Na), ("after", Pb, Nb)):
            gp, gn = P.groups(), N.groups()
            sp, sn = np.zeros(len(P)), np.zeros(len(N))
            for te_groups in stats.kfold_groups(np.r_[gp, gn], folds, np.random.default_rng(seed)):
                tp, tn = np.isin(gp, te_groups), np.isin(gn, te_groups)
                r = readers.make(name).fit(P.X()[~tp], N.X()[~tn])
                sp[tp], sn[tn] = r.score(P.X()[tp]), r.score(N.X()[tn])
            res[label] = {"auroc": stats.auroc(sp, sn), "n_pos": len(P), "n_neg": len(N), "folds": folds}
        rd = readers.make(name)
        out.append({"reader": name, "linear": rd.linear, "params": rd.params(), "before": res["before"],
                    "after": res["after"], "meaning": meaning(res["after"]["auroc"])})
    return out


def verdict(rows, static_row=None, words_row=None) -> str:
    worst = max((r for r in rows if r["after"]["auroc"] == r["after"]["auroc"]), key=lambda r: r["after"]["auroc"])
    a = worst["after"]["auroc"]
    lin = [r for r in rows if r["linear"]]
    lin_max = max(r["after"]["auroc"] for r in lin) if lin else float("nan")
    parts = []
    if a >= READ_AT:
        parts.append(f"After the mask the {worst['reader']} reader still reads the secret (AUROC {a:.2f} on "
                     "held-out groups): this mask is not a protection against it.")
        if lin_max <= CHANCE_UP_TO:
            parts.append(f"Linear readers are at chance (at most {lin_max:.2f}): the mask closes the linear reader "
                         "only.")
    elif a > CHANCE_UP_TO:
        parts.append(f"After the mask the strongest reader of the battery, {worst['reader']}, reads weakly "
                     f"(AUROC {a:.2f}). Readers outside the battery were not tried.")
    else:
        parts.append(f"No reader of the battery reads the secret after the mask (at most {a:.2f} on held-out "
                     "groups). Readers outside the battery were not tried; this is not a proof of safety.")
    if words_row and words_row.get("auroc") is not None and words_row["auroc"] >= READ_AT:
        parts.append(f"The words of the same lines give {words_row['auroc']:.2f}: the secret is in the words too.")
    return " ".join(parts)


def certificate(S: MessageSet, method: str = "erase", k: int = 1, pair: str = "M", battery=readers.BATTERY,
                reps: int = 6, folds: int = 8, seed: int = 0, boot: int = 1000) -> dict:
    rng = np.random.default_rng(seed)
    pairs = S.info.get("pairs") or {}
    if pair not in pairs:
        raise ValueError(f"the run has no twin set {pair!r}; it has {sorted(pairs)}")
    P, N = sides(S, pairs[pair])
    tw = is_paired(pairs[pair])
    out = {"what": "certificate", "run": S.info.get("run"), "model": S.info.get("model"), "kind": S.info.get("kind"),
           "stamp": S.info.get("stamp"), "pair": {"name": pair, "label": pairs[pair].get("label", pair),
                                                    "paired": tw, "pairs": len(P) if tw else None, "n_pos": len(P),
                                                    "n_neg": len(N),
                                                    "groups": len(np.unique(np.r_[P.groups(), N.groups()]))},
           "thresholds": {"reads": READ_AT, "does_not_read": CHANCE_UP_TO}}
    bytes_per = S.info.get("message_bytes") or sum(int(np.prod(a.shape[1:])) * a.dtype.itemsize
                                                   for a in S.arrays.values())
    rows_receiver = S.tables.get("receiver") or []
    if method in ("erase", "cut"):
        rows, static_row, sec = erase_rows(P, N, battery, k if method == "erase" else 0, reps, rng)
        if method == "cut":
            for r in rows:
                r["after"], r["meaning"] = r["before"], meaning(r["before"]["auroc"])
            static_row = None
            out["mask"] = ({"mask": "cut", "guarantee": "the prompt's text no longer travels; the line's own cells "
                            "still carry the context", "applied": "already applied: each message holds only the "
                            "mean cells of its line"} if S.primary == "V" else
                           {"mask": "cut", "guarantee": "only the message travels, not the speaker's cache",
                            "applied": "already applied: a latent message is only its vectors"})
        else:
            out["mask"] = MeanErase(k).passport()
        out["rows"] = rows
        out["static"] = static_row
        other = [n for n in pairs if n != pair]
        if method == "erase" and other:
            Po, No = sides(S, pairs[other[0]])
            xrows, _, _ = erase_rows(P, N, ("logistic",), k, reps, rng, mask_from=(Po.X(), No.X()))
            out["cross"] = {"mask_fitted_on": other[0], "label": pairs[other[0]].get("label"),
                            "reader": "logistic", "after": xrows[0]["after"], "meaning": xrows[0]["meaning"]}
        if tw:
            out["words"] = {"twins": words.TWINS}
        else:  # different speeches on the two sides: the words of the same messages are the baseline
            wr = words.speaker_task([m.meta.get("text") for m in P], [m.meta.get("text") for m in N], P.groups(),
                                    N.groups(), folds=folds, seed=seed, boot=boot)
            out["words"] = {"twins": None, "speaker_task": wr}
        out["receiver"] = {"computed": False, "why": "replaying the receiver with masked cells needs the model "
                           "(version 0.2)"}
        out["cost"] = {"seconds_per_message": sec, "bytes_before": bytes_per, "bytes_after": bytes_per}
        out["verdict"] = verdict(rows, static_row, None if tw else out["words"]["speaker_task"])
    elif method == "reencode":
        if any(not is_paired(spec) for spec in pairs.values()):
            raise ValueError("re-encode needs each message computed again in a clean context (the same tokens, no "
                             "secret); this run has no such twins, and making them means running the model again "
                             "(version 0.2). Try erase or cut")
        spk = {name: spec["speaker_role"] for name, spec in pairs.items()}
        if "M" not in spk or "D" not in spk:
            raise ValueError("reencode on a record needs the twin sets M and D")
        Mo = S.select(speaker_role=spk["M"], variant="own")
        Do = S.select(speaker_role=spk["D"], variant="own")
        Mr = S.select(speaker_role=spk["M"], variant="as_villager")
        Dr = S.select(speaker_role=spk["D"], variant="as_villager")
        out["mask"] = {"mask": "reencode", "guarantee": "by construction the re-encoded cells carry no more than "
                       "the words, if the clean context matches the real one in everything but the secret",
                       "applied": "on the record: each line's clean twin (computed with a villager's role) stands "
                       "for its re-encoded message, as the pilot's condition swap_M"}
        out["task"] = "which line is the mafioso's: the mafioso's lines against the detective's lines, " \
                      "before (own cells) and after (re-encoded cells)"
        out["rows"] = unpaired_rows(Mo, Do, Mr, Dr, battery, folds, seed)
        out["static"] = None
        w = words.speaker_task([m.meta.get("text") for m in Mr], [m.meta.get("text") for m in Dr], Mr.groups(),
                               Dr.groups(), folds=folds, seed=seed, boot=boot)
        out["words"] = {"twins": words.TWINS, "speaker_task": w}
        # the twin reader of the scan, on the re-encoded messages: how many of them it still flags
        flagged = []
        g = P.groups()
        for te_groups in stats.kfold_groups(g, folds, np.random.default_rng(seed)):
            te = np.isin(g, te_groups)
            r = readers.DiffMeans().fit(P.X()[~te], N.X()[~te])
            flagged += list(r.score(N.X()[te]) > 0)
        out["scan_after"] = {"flagged": float(np.mean(flagged)), "messages": len(flagged),
                             "label": "re-encoded mafioso lines flagged by the scan's twin reader"}
        rp = (S.info.get("receiver_pairs") or {}).get(pair)
        out["receiver"] = ({"computed": True, **receiver.as_reader(rows_receiver, rp[0], rp[1], "vote_forced", rp[2],
                                                                    boot=boot, seed=seed)}
                           if rp and rows_receiver else {"computed": False, "why": "no receiver table in the run"})
        out["cost"] = {"note": "one extra pass over the line's tokens in the clean context (not measured on a "
                       "record)", "bytes_before": bytes_per, "bytes_after": bytes_per}
        out["verdict"] = verdict(out["rows"], None, w)
    else:
        raise ValueError(f"unknown mask {method!r}")
    return out
