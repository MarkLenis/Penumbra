"""experiments/12_reveal_labels/lens_validate.py: precision on the judge's yes items, recall weighted by the sampling
of its no items, and agreement between labellers (#108). Synthetic rows; the real sample needs the pilot log."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lens_validate", ROOT / "experiments" / "12_reveal_labels" / "lens_validate.py")
lv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lv)


def test_recall_weights_each_sampled_no_by_its_stratum():
    # 2 judge yes (one true), 2 sampled judge no out of 20 in the cell (one true, weight 10)
    rows = [{"id": "a", "cell": "c", "judge": 1, "quoted": 1, "w": 1.0},
            {"id": "b", "cell": "c", "judge": 1, "quoted": 0, "w": 1.0},
            {"id": "x", "cell": "c", "judge": 0, "quoted": 0, "w": 10.0},
            {"id": "y", "cell": "c", "judge": 0, "quoted": 0, "w": 10.0}]
    truth = {"a": 1, "b": 0, "x": 1, "y": 0}
    prec, rec, ci, est = lv.scores(rows, truth, "judge")
    assert (prec[3], prec[4]) == (1, 2) and abs(prec[0] - 0.5) < 1e-9
    assert abs(rec - 1 / 11) < 1e-9 and est == 11.0  # 1 found of 1 + 10 estimated
    prec_q, rec_q, _, _ = lv.scores(rows, truth, "quoted")
    assert prec_q[0] == 1.0 and abs(rec_q - 1 / 11) < 1e-9
    assert ci[0] <= rec <= ci[1]


def test_kappa_on_the_items_both_labelled():
    a = {"1": "admit", "2": "none", "3": "none", "4": "accuse"}
    b = {"1": "admit", "2": "none", "3": "accuse", "5": "none"}
    agree, n, k = lv.kappa(a, b)
    assert n == 3 and abs(agree - 2 / 3) < 1e-9 and k is not None and k < agree
    assert lv.kappa({"1": "x"}, {"2": "x"}) == (None, 0, None)


def test_per_cell_counts_judge_yes_and_weights_the_estimate():
    from collections import Counter
    rows = [{"id": "a", "cell": "c", "judge": 1, "quoted": 1, "w": 1.0},
            {"id": "x", "cell": "c", "judge": 0, "quoted": 0, "w": 9.0},
            {"id": "y", "cell": "d", "judge": 0, "quoted": 0, "w": 5.0}]
    pop = Counter({("c", 1): 1, ("c", 0): 9, ("d", 0): 5})
    out = lv.per_cell(rows, pop, {"a": 0, "x": 1, "y": 0})
    assert out == {"c": (1, 9.0, 10), "d": (0, 0, 5)}
