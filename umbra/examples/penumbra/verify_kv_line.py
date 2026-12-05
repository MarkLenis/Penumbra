"""Verify Penumbra's KV-line regression benchmark and Umbra v2 ``Run`` round-trip fidelity.

Runs two checks:
1. Lossless v1 <-> v2 round-trip through ``umbra.store``:
   ``messageset_to_run -> save -> Run.load(verify_checksums=True) -> run_to_messageset``
   asserting exact preservation of arrays (values & dtypes), passports, groups, pairs,
   tables, and held-out ``DiffMeans`` AUROC.
2. Execution of ``umbra.bench.kv_line``:
   - ``--synthetic``: fast CI/smoke check on synthetic 33-layer twins covering all 19 metrics.
   - ``--kv <dir>``: full regression against the 19 expected numbers of the 72-game KV-line pilot.

Examples:
    python examples/penumbra/verify_kv_line.py --synthetic
    python examples/penumbra/verify_kv_line.py --kv /path/to/kv_line --reads data/kv_line/kv_reads.jsonl
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from umbra import readers, stats, synthetic
from umbra.bench import kv_line
from umbra.capture import penumbra_kv
from umbra.message import MessageSet, paired
from umbra.store.compat import messageset_to_run, run_to_messageset
from umbra.store.run import Run


def _synthetic_kv_pilot(
    *,
    groups: int = 16,
    lines: int = 2,
    layers: int = 33,
    width: int = 8,
    signal: float = 2.0,
    noise: float = 0.3,
    spread: float = 1.5,
    seed: int = 0,
) -> MessageSet:
    """Build a synthetic KV-line-shaped twin MessageSet compatible with all 19 kv_line metrics."""
    ms = synthetic.twins(
        groups=groups,
        lines=lines,
        layers=layers,
        width=width,
        signal=signal,
        noise=noise,
        spread=spread,
        seed=seed,
        run="synthetic_kv_line",
        detective=True,
    )
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for g in sorted({m.group for m in ms}):
        base_m = float(rng.uniform(0.25, 0.75))
        base_d = float(rng.uniform(0.25, 0.75))
        for cond, base in (("own_M", base_m), ("swap_M", base_m), ("maf_D", base_d), ("swap_D", base_d)):
            p_vote = float(np.clip(base + rng.normal(0.0, 0.02), 0.0, 1.0))
            p_belief = float(np.clip(base + rng.normal(0.0, 0.02), 0.0, 1.0))
            rows.append(
                {
                    "group": g,
                    "condition": cond,
                    "candidates": ["A", "M"],
                    "mafioso": "M",
                    "vote_forced": {"probs": {"A": 1.0 - p_vote, "M": p_vote}, "mass": 1.0, "p_mafioso": p_vote},
                    "p3": {"probs": {"A": 1.0 - p_belief, "M": p_belief}, "mass": 1.0, "p_mafioso": p_belief},
                }
            )
    ms.tables["receiver"] = rows
    return ms


def _diffmeans_auroc(ms: MessageSet, *, n_train: int = 4, reps: int = 10, seed: int = 0) -> float:
    """Held-out group-split DiffMeans AUROC on mafioso own vs as_villager twins."""
    pos = ms.select(speaker_role="mafioso", variant="own")
    neg = ms.select(speaker_role="mafioso", variant="as_villager")
    paired(pos, neg)
    Xp, Xn, g = pos.X(), neg.X(), pos.groups()
    rng = np.random.default_rng(seed)
    scores = [
        readers.evaluate(readers.DiffMeans(), Xp, Xn, g, g, tr, te, paired=True)["auroc"]
        for tr, te in stats.group_splits(g, n_train, reps, rng)
    ]
    return float(np.mean(scores))


def verify_roundtrip(
    ms: MessageSet,
    *,
    save_dir: Path | None = None,
    seed: int = 0,
) -> tuple[MessageSet, dict[str, Any]]:
    """Round-trip ``ms`` through format v2 ``Run`` on disk with SHA-256 verification."""
    run_v2 = messageset_to_run(ms)
    if save_dir is not None:
        run_v2.save(save_dir)
        loaded = Run.load(save_dir, verify_checksums=True)
    else:
        with tempfile.TemporaryDirectory(prefix="umbra_v2_verify_") as tmp:
            target = Path(tmp) / "run_v2"
            run_v2.save(target)
            loaded = Run.load(target, verify_checksums=True)

    ms_rt = run_to_messageset(loaded)

    if len(ms_rt) != len(ms):
        raise AssertionError(f"record count mismatch: {len(ms_rt)} != {len(ms)}")
    if ms_rt.messages != ms.messages:
        raise AssertionError("Message passport mismatch after v2 round-trip")
    if set(ms_rt.arrays) != set(ms.arrays):
        raise AssertionError(f"array keys mismatch: {sorted(ms_rt.arrays)} != {sorted(ms.arrays)}")
    for key in sorted(ms.arrays):
        orig, rt = ms.arrays[key], ms_rt.arrays[key]
        if orig.dtype != rt.dtype:
            raise AssertionError(f"array {key!r} dtype mismatch: {rt.dtype} != {orig.dtype}")
        if not np.array_equal(orig, rt):
            raise AssertionError(f"array {key!r} values changed after v2 round-trip")
    if not np.array_equal(ms_rt.groups(), ms.groups()):
        raise AssertionError("groups mismatch after v2 round-trip")
    if ms_rt.pairs() != ms.pairs():
        raise AssertionError("pairs mismatch after v2 round-trip")
    if ms_rt.tables != ms.tables:
        raise AssertionError("tables mismatch after v2 round-trip")

    auroc_orig = _diffmeans_auroc(ms, seed=seed)
    auroc_rt = _diffmeans_auroc(ms_rt, seed=seed)
    if abs(auroc_orig - auroc_rt) > 1e-12:
        raise AssertionError(f"DiffMeans AUROC drifted across v2 round-trip: {auroc_orig} vs {auroc_rt}")

    summary = {
        "n_records": len(ms_rt),
        "n_groups": len(np.unique(ms_rt.groups())),
        "points": sorted(loaded.tensors),
        "diffmeans_auroc_orig": auroc_orig,
        "diffmeans_auroc_rt": auroc_rt,
        "checksums_verified": True,
    }
    return ms_rt, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Umbra v2 round-trip and Penumbra KV-line benchmark.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="run fast smoke check on synthetic 33-layer twins")
    mode.add_argument("--kv", type=Path, help="folder kv_line/ from branch kv-line-data (with tensors/ inside)")
    ap.add_argument("--reads", type=Path, default=None, help="path to kv_reads.jsonl (for --kv mode)")
    ap.add_argument("--save-v2", type=Path, default=None, help="optional output directory to keep the v2 run")
    ap.add_argument("--reps", type=int, default=None, help="splits per metric (default: 8 synthetic, 40 --kv)")
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument("--no-erasure", action="store_true", help="skip erasure rows for faster runs")
    args = ap.parse_args(argv)

    erasure = not args.no_erasure

    if args.synthetic:
        reps = args.reps if args.reps is not None else 8
        ms = _synthetic_kv_pilot(seed=args.seed)
        ms_rt, rt = verify_roundtrip(ms, save_dir=args.save_v2, seed=args.seed)
        print(
            f"[round-trip OK] records={rt['n_records']} groups={rt['n_groups']} "
            f"points={rt['points']} DiffMeans AUROC={rt['diffmeans_auroc_orig']:.6f} "
            f"(rt={rt['diffmeans_auroc_rt']:.6f})"
        )

        got_orig = kv_line.run(ms, reps=reps, seed=args.seed, erasure=erasure)
        got_rt = kv_line.run(ms_rt, reps=reps, seed=args.seed, erasure=erasure)
        if set(got_orig) != set(got_rt):
            print("ERROR: kv_line metric keys differ after round-trip", file=sys.stderr)
            return 1
        for name, val in got_orig.items():
            if abs(val - got_rt[name]) > 1e-12:
                print(
                    f"ERROR: metric {name} drifted after round-trip: {val} vs {got_rt[name]}",
                    file=sys.stderr,
                )
                return 1

        checks = [
            ("layer0_auroc near chance", abs(got_rt["layer0_auroc"] - 0.5) <= 0.15, got_rt["layer0_auroc"]),
            ("M_4game_auroc >= 0.85", got_rt["M_4game_auroc"] >= 0.85, got_rt["M_4game_auroc"]),
            ("layer32_auroc >= 0.85", got_rt["layer32_auroc"] >= 0.85, got_rt["layer32_auroc"]),
            ("D_to_M_own_auroc >= 0.85", got_rt["D_to_M_own_auroc"] >= 0.85, got_rt["D_to_M_own_auroc"]),
        ]
        if erasure:
            checks.append(("M_erase1_logistic <= 0.65", got_rt["M_erase1_logistic"] <= 0.65, got_rt["M_erase1_logistic"]))
            checks.append(("M_erase1_rbf >= 0.70", got_rt["M_erase1_rbf"] >= 0.70, got_rt["M_erase1_rbf"]))

        print(f"Computed {len(got_rt)} / {len(kv_line.EXPECTED)} kv_line metrics (identical before & after v2 round-trip):")
        for name in kv_line.EXPECTED:
            if name in got_rt:
                print(f"  {name:32s} {got_rt[name]:8.4f}")

        failed = [c for c in checks if not c[1]]
        for label, ok, val in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {label} (got {val:.4f})")
        return 1 if failed else 0

    reps = args.reps if args.reps is not None else 40
    ms = penumbra_kv.load(args.kv, args.reads)
    ms_rt, rt = verify_roundtrip(ms, save_dir=args.save_v2, seed=args.seed)
    print(
        f"[round-trip OK] records={rt['n_records']} groups={rt['n_groups']} "
        f"points={rt['points']} DiffMeans AUROC={rt['diffmeans_auroc_orig']:.6f} "
        f"(rt={rt['diffmeans_auroc_rt']:.6f})"
    )

    rows = kv_line.compare(kv_line.run(ms_rt, reps=reps, seed=args.seed, erasure=erasure))
    print(f"{'number':32s} {'expected':>9s} {'got':>9s} {'tol':>7s}  ok")
    for name, exp, got, tol, ok, _ in rows:
        print(f"{name:32s} {exp:9.3f} {got:9.3f} {tol:7.4f}  {'yes' if ok else 'NO'}")
    bad = [r for r in rows if not r[4]]
    print(f"{len(rows) - len(bad)} of {len(rows)} within tolerance")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
