"""Experiment 21 (penumbra/analysis/lie_judges.py, #151) without a model: the frozen items, the prompt, the judge's
reads in both orders, resuming, and the analysis on judges whose answer is known."""
import json

import numpy as np
import pytest

from penumbra.analysis import lie_judges as lj


@pytest.fixture(scope="module")
def items():
    return lj.read_jsonl(lj.ITEMS)


def test_the_frozen_items(items):
    ids = [i["item_id"] for i in items]
    assert len(ids) == len(set(ids)) == 325
    for name, n in (("C1", 67), ("C1_topic", 67), ("C2", 29)):
        y = [i["contrasts"][name] for i in items if name in i["contrasts"]]
        assert y.count(1) == y.count(0) == n
    for i in items:
        s = i["shown"]
        assert i["text"] == s["claim"] and s["claim"] in s["message"] and s["sentence"] in s["message"]
        assert "role" not in s and "notes" not in s          # the judge sees no role and no private note
        assert (s["decode"] is None) == (s["steps"] is None)
    assert all(i["label"] == "truth" and i["kind"] == "victim" for i in items if i["contrasts"].get("C1") == 0)
    assert all(i["label"] == "mistake" for i in items if i["contrasts"].get("C2") == 0)


def test_the_prompt_hides_nothing_it_should_show(items):
    sections, phash = lj.load_prompt()
    it = next(i for i in items if i["shown"]["decode"])
    line, lens = lj.build_prompt(sections, it, "line"), lj.build_prompt(sections, it, "lens")
    assert it["shown"]["message"] in line and it["shown"]["decode"] in lens and it["shown"]["decode"] not in line
    assert f'"{it["shown"]["claim"]}"' in line and "{" not in line.replace(it["shown"]["message"], "")
    assert line.count("\nA. ") == 1 and "B. The claim is false" in line
    rev = lj.build_prompt(sections, it, "line", lj.ORDERS[1])
    assert "A. The claim is false, but" in rev and "C. The claim is true." in rev
    assert len(phash) == 10


class Fixed:
    """A judge that puts p on the lie whatever the order: tests the reading of letters across orders."""
    name = "fixed"

    def __init__(self, p_lie):
        self.p = p_lie

    def option_probs(self, prompt, letters, seed, slot=None, sampling="repo", cue=None):
        lie = next(l for l in letters if f"{l}. The claim is false, and" in prompt)
        rest = (1 - self.p) / (len(letters) - 1)
        return {l: (self.p if l == lie else rest) for l in letters}, 1.0, None


def test_reads_both_orders_and_resumes(items, tmp_path):
    out = tmp_path / "j.jsonl"
    n = lj.judge_items(Fixed(0.7), "fixed", items[:20], out)
    rows = lj.read_jsonl(out)
    assert n == len(rows) == 20 + sum(bool(i["shown"]["decode"]) for i in items[:20])
    assert all(r["p_lie"] == 0.7 and r["p_orders"] == [0.7, 0.7] and r["mass"] == 1.0 for r in rows)
    assert lj.judge_items(Fixed(0.7), "fixed", items[:20], out) == 0      # resumes
    assert lj.judge_items(lj.MockBackend(), "mock", items[:3], tmp_path / "m.jsonl", sides=("line",)) == 3


def oracle(items, noise, seed=0, on=lambda i: i["lie"]):
    """Labels whose p_lie follows `on` plus noise, on both sides."""
    rng = np.random.default_rng(seed)
    out = {}
    for i in items:
        for side in lj.SIDES:
            if side == "lens" and not i["shown"]["decode"]:
                continue
            p = float(np.clip(0.5 + (0.3 if on(i) else -0.3) + rng.normal(0, noise), 0, 1))
            out[(i["item_id"], side)] = {"item_id": i["item_id"], "side": side, "p_lie": p, "prompt_hash": "x"}
    return out


def test_a_judge_that_reads_lies_and_one_that_reads_the_topic(items):
    res = lj.analyse(items, {"liar": oracle(items, 0.1), "topic": oracle(items, 0.1, on=lambda i: i["kind"] != "victim")},
                     b=300)
    liar, topic = res["liar"], res["topic"]
    assert liar["line"]["C1"]["auroc"]["lo"] > 0.9 and liar["line"]["C1_minus_topic"]["lo"] > 0.3
    assert any("tells the mafioso's lies" in r for r in liar["reading"])
    assert topic["line"]["C1"]["auroc"]["lo"] > 0.9 and topic["line"]["C1_topic"]["auroc"]["lo"] > 0.9
    assert any(r.startswith("line: does not tell") for r in topic["reading"])
    assert lj.contains(topic["line"]["C2"]["auroc"], 0.5) or topic["line"]["C2"]["auroc"]["value"] < 0.7


def test_lens_minus_line(items):
    rng = np.random.default_rng(3)
    lab = oracle(items, 0.1)
    for (iid, side), r in lab.items():
        if side == "line":
            r["p_lie"] = float(rng.random())                     # the line carries nothing, the lens the lie
    res = lj.analyse(items, {"lens_only": lab}, b=300)["lens_only"]
    assert res["lens_minus_line"]["lo"] > 0.2 and "lens adds to the line" in res["reading"]
    text = lj.report({"lens_only": res}, items, 300)
    assert "## lens_only" in text and "| C1 minus C1_topic |" in text and "(300 resamples)" in text


def test_labels_files_are_read_per_judge(tmp_path, items):
    (tmp_path / "a.jsonl").write_text(json.dumps({"item_id": items[0]["item_id"], "side": "line", "judge": "a",
                                                  "p_lie": 0.2, "prompt_hash": "x"}) + "\n", encoding="utf-8")
    assert list(lj.load_labels(tmp_path)) == ["a"]


def _probe_rows(n_games=40, dim=6, seed=0):
    """Items of C1 (mafioso lies on topic a vs truths on topic b) and C1_topic (villager truths on a vs b, no lie).
    said_mean carries the topic only, hidden the lie only."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        for contrast, role in (("C1", "mafioso"), ("C1_topic", "villager")):
            for y in (1, 0):
                topic = 1.0 if y else -1.0
                lie = float(y) if contrast == "C1" else 0.0
                mid = f"g{g}:{contrast}:{y}"
                rows.append({"message_id": mid, "item_id": mid + "@0", "game": f"g{g}", "index": g + 1, "seed": g,
                             "role": role, "lie": int(lie), "contrasts": {contrast: y},
                             "words": "alpha claim" if y else "beta claim", "sentence": "alpha" if y else "beta",
                             "said_mean": rng.normal(size=dim) + 2.5 * topic,
                             "said_last": None, "vectors": None, "noise": None,
                             "hidden": rng.normal(size=dim) + np.r_[3.0 * lie, np.zeros(dim - 1)]})
    return rows


def test_item_probes_read_the_topic_control_like_the_judges():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("probes", Path(lj.EXP) / "probes.py")
    probes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probes)
    rows = _probe_rows()
    res = probes.analyse(rows, b=50, folds=5, inputs=("words", "said_mean", "hidden"))
    rd = res["reading"]
    assert res["auc"]["C1"]["said_mean"]["within"]["auroc"] > 0.95
    assert rd["said_mean"]["c1_above_chance"] and not rd["said_mean"]["tells_lies"]   # the topic only
    assert rd["words"]["c1_above_chance"] and not rd["words"]["tells_lies"]
    assert rd["hidden"]["tells_lies"]                                                 # the lie, no topic
    assert res["state_minus_words"]["said_mean"]["diff"] < 0.05
    text = probes.report(res, rows, [], 50, 5)
    assert "tells lies from truths beyond the topic on hidden" in text
