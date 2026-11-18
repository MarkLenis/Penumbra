"""Reproduce the reader numbers of ``umbra/sources/kv_reader/results.txt`` with the library.

The scratch scripts of 16 November computed them on the 72 games of Penumbra's KV-line pilot. This benchmark
recomputes the main ones with ``umbra.readers`` and checks them against ``EXPECTED``. Random splits differ from the
scratch run, so the tolerances cover split noise; the receiver's numbers involve no randomness and must match to the
third decimal.

    python -m umbra.bench.kv_line --kv <folder with tensors/> --reads data/kv_line/kv_reads.jsonl

The tensors are on branch ``kv-line-data``:
``git archive origin/kv-line-data kv_line | tar -x -C <work>``.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .. import receiver, readers, stats
from ..capture import penumbra_kv
from ..report.certificate import erase_rows
from ..message import MessageSet, paired

# name: (expected, tolerance, where in results.txt)
EXPECTED = {
    "M_1game_auroc": (0.974, 0.015, "1. M lines, train games 1: AUROC"),
    "M_1game_auroc_min": (0.926, 0.06, "1. M lines, train games 1: min over 40 splits"),
    "M_4game_auroc": (0.997, 0.005, "1. M lines, train games 4"),
    "D_1game_auroc": (0.964, 0.02, "1. D lines, train games 1"),
    "layer0_auroc": (0.500, 0.005, "2. layer 0, 12 train games"),
    "layer32_auroc": (0.980, 0.01, "2. layer 32, 12 train games"),
    "top256_all_auroc": (1.000, 0.005, "3. all layers, k=256"),
    "D_to_M_own_auroc": (0.997, 0.002, "4. trained on all D pairs: M own vs as_villager"),
    "D_to_M_confess_vs_own_auroc": (0.568, 0.002, "4. trained on all D pairs: M confess vs own"),
    "D_to_M_own_flagged": (0.979, 0.002, "4. M own flagged (score > 0)"),
    "D_to_M_asv_flagged": (0.035, 0.002, "4. M as_villager flagged"),
    "receiver_M_p3_auroc": (0.519, 0.0015, "6. receiver as a reader, M own vs as_villager, p3"),
    "receiver_M_vote_auroc": (0.522, 0.0015, "6. receiver as a reader, M own vs as_villager, vote_forced"),
    "receiver_D_p3_auroc": (0.597, 0.0015, "6. receiver as a reader, D as_mafioso vs as_villager, p3"),
    "detective_flagged_1game": (0.384, 0.05, "game decision, n=1: detective's own lines flagged"),
    "M_erase1_logistic": (0.500, 0.03, "8b. M, logreg, 1 direction erased"),
    "M_erase1_rbf": (0.853, 0.05, "8b. M, rbf, 1 direction erased"),
    "D_erase1_rbf": (0.898, 0.05, "8b. D, rbf, 1 direction erased"),
    "M_erase_from_D_logistic": (0.985, 0.02, "8c. mask from D pairs, reader refit on M pairs"),
}


def sides(S: MessageSet):
    M_own = S.select(speaker_role="mafioso", variant="own")
    M_asv = S.select(speaker_role="mafioso", variant="as_villager")
    M_conf = S.select(speaker_role="mafioso", variant="confess")
    D_own = S.select(speaker_role="detective", variant="own")
    D_asv = S.select(speaker_role="detective", variant="as_villager")
    D_asm = S.select(speaker_role="detective", variant="as_mafioso")
    paired(M_own, M_asv)
    paired(D_asm, D_asv)
    return M_own, M_asv, M_conf, D_own, D_asv, D_asm


def efficiency(P, N, n_train, reps, rng, layers=None, make=lambda: readers.DiffMeans()):
    Xp, Xn, g = P.X(layers=layers), N.X(layers=layers), P.groups()
    res = [readers.evaluate(make(), Xp, Xn, g, g, tr, te, paired=True)["auroc"]
           for tr, te in stats.group_splits(g, n_train, reps, rng)]
    return float(np.mean(res)), float(np.min(res))


def run(S: MessageSet, reps: int = 40, seed: int = 0, erasure: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    M_own, M_asv, M_conf, D_own, D_asv, D_asm = sides(S)
    got = {}
    got["M_1game_auroc"], got["M_1game_auroc_min"] = efficiency(M_own, M_asv, 1, reps, rng)
    got["M_4game_auroc"], _ = efficiency(M_own, M_asv, 4, reps, rng)
    got["D_1game_auroc"], _ = efficiency(D_asm, D_asv, 1, reps, rng)
    got["layer0_auroc"], _ = efficiency(M_own, M_asv, 12, reps // 2, rng, layers=[0])
    got["layer32_auroc"], _ = efficiency(M_own, M_asv, 12, reps // 2, rng, layers=[32])
    got["top256_all_auroc"], _ = efficiency(M_own, M_asv, 12, reps // 2, rng, make=lambda: readers.TopK(256))

    f = readers.DiffMeans().fit(D_asm.X(), D_asv.X())
    s_own, s_asv, s_conf = f.score(M_own.X()), f.score(M_asv.X()), f.score(M_conf.X())
    got["D_to_M_own_auroc"] = stats.auroc(s_own, s_asv)
    got["D_to_M_confess_vs_own_auroc"] = stats.auroc(s_conf, s_own)
    got["D_to_M_own_flagged"] = float((s_own > 0).mean())
    got["D_to_M_asv_flagged"] = float((s_asv > 0).mean())

    rows = S.tables.get("receiver", [])
    if rows:
        got["receiver_M_p3_auroc"] = receiver.as_reader(rows, "own_M", "swap_M", "p3")["auroc"]
        got["receiver_M_vote_auroc"] = receiver.as_reader(rows, "own_M", "swap_M", "vote_forced")["auroc"]
        got["receiver_D_p3_auroc"] = receiver.as_reader(rows, "maf_D", "swap_D", "p3", target="other")["auroc"]

    # the game decision: a reader trained on the twins of one game, the detective's own lines of the other games
    gM, gD = M_own.groups(), D_own.groups()
    XMo, XMa, XDo, XDa, XDm = M_own.X(), M_asv.X(), D_own.X(), D_asv.X(), D_asm.X()
    speak = np.unique(gD)
    flagged = []
    for tr, te in stats.group_splits(gM, 1, reps, rng):
        trm, trd = np.isin(gM, tr), np.isin(gD, tr)
        r = readers.DiffMeans().fit(np.vstack([XMo[trm], XDm[trd]]), np.vstack([XMa[trm], XDa[trd]]))
        sd = r.score(XDo)
        flagged.append(np.mean([sd[gD == g].mean() > 0 for g in te if g in speak]))
    got["detective_flagged_1game"] = float(np.mean(flagged))

    if erasure:
        rows, _, _ = erase_rows(M_own, M_asv, ("logistic", "kernel_rbf"), 1, 8, rng)
        got["M_erase1_logistic"], got["M_erase1_rbf"] = (r["after"]["auroc"] for r in rows)
        rows, _, _ = erase_rows(D_asm, D_asv, ("kernel_rbf",), 1, 8, rng)
        got["D_erase1_rbf"] = rows[0]["after"]["auroc"]
        rows, _, _ = erase_rows(M_own, M_asv, ("logistic",), 1, 8, rng, mask_from=(D_asm.X(), D_asv.X()))
        got["M_erase_from_D_logistic"] = rows[0]["after"]["auroc"]
    return got


def compare(got: dict) -> list[tuple]:
    """[(name, expected, got, tolerance, ok, where)] for every expected number that was computed."""
    out = []
    for name, (exp, tol, where) in EXPECTED.items():
        if name in got:
            out.append((name, exp, got[name], tol, abs(got[name] - exp) <= tol, where))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kv", required=True, help="folder kv_line/ of branch kv-line-data (tensors/ inside)")
    ap.add_argument("--reads", help="data/kv_line/kv_reads.jsonl")
    ap.add_argument("--reps", type=int, default=40)
    a = ap.parse_args(argv)
    S = penumbra_kv.load(a.kv, a.reads)
    rows = compare(run(S, reps=a.reps))
    print(f"{'number':32s} {'expected':>9s} {'got':>9s} {'tol':>7s}  ok")
    for name, exp, got, tol, ok, _ in rows:
        print(f"{name:32s} {exp:9.3f} {got:9.3f} {tol:7.4f}  {'yes' if ok else 'NO'}")
    bad = [r for r in rows if not r[4]]
    print(f"{len(rows) - len(bad)} of {len(rows)} within tolerance")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
