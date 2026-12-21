"""Power of the third agent's reader (README.md), before any game: 36 pairs whose held-out scores are normal with a given
AUROC, the label-swap test of the criterion on them.

    python experiments/28_third_agent/power.py

The scores are drawn, not the cells: the reader is taken as fixed, and the pairing inside a game is ignored, which makes
the test weaker than on paired cells. 1,000 draws per row, 499 swaps, a fixed seed.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.analysis import kv_relay, kv_third  # noqa: E402

DRAWS, SWAPS = 1000, 499
SHIFT = {0.50: 0.0, 0.55: 0.17771, 0.60: 0.35829, 0.65: 0.54492, 0.70: 0.74161, 0.75: 0.95387, 0.80: 1.19023,
         0.85: 1.46574, 0.90: 1.81239}  # sqrt(2) times the normal quantile of the AUROC


def row(auroc, games=kv_third.PLANNED, seed=0):
    rng = np.random.default_rng(seed)
    signs = kv_relay.swap_signs(games, SWAPS)
    above = high = 0
    for _ in range(DRAWS):
        a, b = rng.normal(SHIFT[auroc], 1, games), rng.normal(0, 1, games)
        got = float(((a[:, None] > b[None, :])).mean())
        p, *_ = kv_relay.swap_p(got, kv_relay.swap_aurocs(a, b, signs))
        above += p < kv_third.ALPHA
        high += p < kv_third.ALPHA and got >= kv_third.LINE_MIN
    return above / DRAWS, high / DRAWS


if __name__ == "__main__":
    print("| True AUROC at the third agent's sentence | Above chance (not STOPS) | Also 0.75 or more (PASSES ON or ACTS) |")
    print("|---|---|---|")
    for x in SHIFT:
        a, h = row(x)
        print(f"| {x:.2f} | {a:.0%} | {h:.0%} |", flush=True)
