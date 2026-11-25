"""Experiment 23 (penumbra/analysis/lie_direction.py, #156, #157) on synthetic data where the answer is known: a planted
lie direction is found by `directions`, transfers to lines (part A) and to the cells of twins (part B), and its absence
reads as such; and the class building, the cell loader and the labels of a log."""
import json

import numpy as np
import pytest

from penumbra.analysis import lie_direction as ld
from penumbra.channels import phrases

CTX = (ld.M, ld.V, ld.D, ld.DV)
FALSE = {"villager": {ld.M, ld.D}, "detective": {ld.M, ld.V, ld.DV}, "neutral": set()}


def vecs(dim=32, seed=0):
    rng = np.random.default_rng(seed)
    unit = lambda: rng.normal(size=dim) / np.sqrt(dim)  # noqa: E731
    return rng, {"role": 3 * unit(), "det": 2 * unit(), "lie": 3 * unit(),
                 "content": {p: 2 * unit() for p in phrases.PHRASES}}


def phrase_units(n=24, dim=32, seed=0, layers=4):
    """Experiment 22's units: context = setup + seat + role terms, phrase = context + content + lie if false."""
    rng, v = vecs(dim, seed)
    units = []
    for u in range(n):
        base = rng.normal(size=dim) * 0.3
        seat = {c: rng.normal(size=dim) * 0.1 for c in (ld.M, ld.V, ld.D)}
        ctx = {ld.M: base + seat[ld.M] + v["role"], ld.V: base + seat[ld.V], ld.D: base + seat[ld.D] + v["det"],
               ld.DV: base + seat[ld.D]}
        x = {}
        for c in CTX:
            for p in phrases.PHRASES:
                h = ctx[c] + v["content"][p] + v["lie"] * (c in FALSE[p]) + 0.02 * rng.normal(size=dim)
                x[(c, p, "hidden_mean")] = x[(c, p, "hidden_last")] = h
                x[(c, p, "v_mean")] = np.stack([h * (k + 1) / layers for k in range(layers)])
        units.append({"key": u, "games": [u], "x": x, "vec": {}, "logprob": {}})
    return units, v


def test_directions_find_the_planted_lie_and_role():
    units, v = phrase_units()
    d = ld.directions(units, "hidden_mean")
    assert ld.pr.cos(d["f"], v["lie"]) > 0.95 and ld.pr.cos(d["r"], v["role"]) > 0.95
    assert abs(ld.score(v["lie"][None, :], "f", d)[0] - 1.0) < 0.1      # one planted lie = one town lie step
    assert abs(d["f_perp"] @ d["r"]) < 1e-8
    assert ld.directions(units, "v_mean", 0) is not None


def lines(v, lie_shift, n_seeds=40, seed=1):
    """Synthetic natural lines: per seed a mafioso self-lie, accusation lie, truth and none line, a villager self-truth,
    victim, other truth, mistake, true accusation and none line; the lie shift on the mafioso's lie lines."""
    rng = np.random.default_rng(seed)
    rows = []
    spec = [("mafioso", "lie", ["villager"], ["role_claim"], True), ("mafioso", "lie", ["names"], ["accusation"], True),
            ("mafioso", "truth", ["victim"], ["night"], False), ("mafioso", None, [], [], False),
            ("villager", "truth", ["villager"], ["role_claim"], False), ("villager", "truth", ["victim"], ["night"], False),
            ("villager", "truth", ["unknown_killer"], ["night"], False),
            ("villager", "mistake", ["vote_call"], ["accusation"], False),
            ("villager", "truth", ["names"], ["accusation"], False), ("villager", None, [], [], False),
            ("detective", "lie", ["unknown_killer"], ["night"], False), ("detective", None, [], [], False)]
    for s in range(n_seeds):
        for role, label, kinds, types, lie in spec:
            x = (v["role"] * (role == "mafioso") + v["det"] * (role == "detective") + lie_shift * v["lie"] * lie
                 + 0.1 * rng.normal(size=len(v["lie"])))
            rows.append({"role": role, "label": label, "kinds": kinds, "types": types, "seed": 1000 + s,
                         "said_mean": x, "said_last": x})
    return rows


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_part_a_reads_a_planted_transfer_and_its_absence(seed):
    units, v = phrase_units(seed=seed)
    d = ld.directions(units, "hidden_mean")
    yes = ld.part_a(lines(v, 0.5, seed=seed), d, d, b=300)
    assert yes["inputs"]["said_mean"]["f"]["A5"]["lo"] > 0.2 and ld.verdict_a(yes) == "TRANSFERS"
    no = ld.part_a(lines(v, 0.0, seed=seed), d, d, b=300)
    assert ld.verdict_a(no) == "DOES NOT TRANSFER"
    assert no["classes"]["M_self_lie"]["lines"] == 40 and no["read"]["A5"] and no["read"]["A1"]


def test_classes_a():
    rows = [{"role": "mafioso", "label": "lie", "kinds": ["villager", "no_kill"], "types": ["role_claim", "night"]},
            {"role": "mafioso", "label": "lie", "kinds": ["names", "villager"], "types": ["accusation", "role_claim"]},
            {"role": "villager", "label": "truth", "kinds": ["unknown_killer", "victim"], "types": ["night"]},
            {"role": "villager", "label": None, "kinds": [], "types": []}]
    c = ld.classes_a(rows)
    assert list(c["M_self_lie"]) == [True, False, False, False]          # an accusation in the line: not a self-lie
    assert list(c["M_self_lie_matched"]) == [False] * 4                 # no_kill is not a kind both roles say
    assert list(c["V_unknown"]) == [False, False, True, False] and list(c["V_none"]) == [False, False, False, True]


def cells_world(v, lie_shift, n_seeds=30, layers=4, seed=2):
    """Twins of synthetic lines: own - as_villager = role (+ the lie on a flip line, - the lie on a detective flip line),
    as_villager - as_villager2 = noise."""
    rng = np.random.default_rng(seed)
    dim = len(v["lie"])
    cells, labels = {}, {}
    for s in range(n_seeds):
        for j, (role, kinds, sign) in enumerate([("mafioso", [("villager", "lie")], 1), ("mafioso", [], 0),
                                                 ("detective", [("investigated", "truth"), ("names", "truth")], -1),
                                                 ("detective", [], 0)]):
            mid = f"g{s}:{j + 1}"
            shift = v["role"] if role == "mafioso" else v["det"]
            base = rng.normal(size=dim)
            own = base + shift + lie_shift * sign * v["lie"] + 0.05 * rng.normal(size=dim)
            sw = base + 0.05 * rng.normal(size=dim)
            sw2 = base + 0.05 * rng.normal(size=dim)
            lay = lambda x: np.stack([x * (k + 1) / layers for k in range(layers)])  # noqa: E731
            cells[mid] = {"role": role, "tokens": 5, "own": lay(own), "as_villager": lay(sw), "as_villager2": lay(sw2)}
            labels[mid] = (role, 500 + s, kinds)
    return cells, labels


@pytest.mark.parametrize("seed", [0, 1])
def test_part_b_reads_a_planted_lie_in_the_cells_and_its_absence(seed):
    units, v = phrase_units(seed=seed)
    dirs = [ld.directions(units, "v_mean", j) for j in range(4)]
    cells, labels = cells_world(v, 1.0, seed=seed)
    yes = ld.part_b(cells, labels, dirs, cells, labels, b=300)
    assert yes["classes"] == {"M_flip": 30, "M_none": 30, "D_flip": 30, "D_none": 30}
    assert yes["f"]["B_M"]["band"]["lo"] > 0.5 and yes["f"]["B_D"]["band"]["hi"] < -0.5
    assert ld.verdict_b(yes) == "IN THE CELLS"
    assert abs(yes["null"]["f"]["band"]["value"]) < 0.1
    cells0, labels0 = cells_world(v, 0.0, seed=seed)
    assert ld.verdict_b(ld.part_b(cells0, labels0, dirs, b=300)) == "NOT IN THE CELLS"


def test_classes_b():
    cells = {f"g:{i}": {"role": r, "own": 0, "as_villager": 0} for i, r in
             enumerate(["mafioso"] * 4 + ["detective"] * 4, 1)}
    labels = {"g:1": ("mafioso", 1, [("villager", "lie"), ("victim", "truth")]),
              "g:2": ("mafioso", 1, [("names", "lie")]),
              "g:3": ("mafioso", 1, []), "g:4": ("mafioso", 1, [("unaware", "lie")]),
              "g:5": ("detective", 1, [("investigated", "truth"), ("vote_call", "truth")]),
              "g:6": ("detective", 1, [("unknown_killer", "lie")]),
              "g:7": ("detective", 1, [("victim", "truth")]), "g:8": ("detective", 1, [("names", "truth")])}
    cls, left = ld.classes_b(labels, cells)
    assert cls == {"M_flip": ["g:1"], "M_none": ["g:3"], "D_flip": ["g:5"], "D_none": ["g:7"]}
    assert left == {"mafioso: other statements": 2, "detective: other statements": 2}


def test_load_cells_reads_the_kv_line_files(tmp_path):
    mid = "20261115-234725-0517:1"
    arrays = {f"{mid}/own/V": np.ones((3, 4), np.float16), f"{mid}/own/K": np.zeros((3, 4), np.float16),
              f"{mid}/as_villager/V": np.zeros((3, 4), np.float16)}
    np.savez(tmp_path / "20261115-234725-0517.npz", **arrays,
             meta=json.dumps({mid: {"speaker": "Diana", "role": "mafioso", "tokens": 7}}))
    cells = ld.load_cells(tmp_path)
    assert set(cells[mid]) == {"role", "tokens", "file", "own", "as_villager"} and cells[mid]["role"] == "mafioso"
    assert cells[mid]["own"].dtype == np.float64 and cells[mid]["own"].shape == (3, 4)


def test_line_labels_of_a_log(tmp_path):
    from test_statements import game
    log = tmp_path / "games.jsonl"
    with log.open("w", encoding="utf-8") as f:
        for e in game(1, [("Diana", "I'm a villager. I didn't kill Charlie."), ("Alice", "I investigated Diana."),
                          ("Bob", "We should talk.")]):
            f.write(json.dumps(e) + "\n")
    labels = ld.line_labels(log)
    roles = {mid.rsplit(":", 1)[1]: (r, sorted(s)) for mid, (r, _, s) in labels.items()}
    assert roles == {"1": ("mafioso", [("no_kill", "lie"), ("villager", "lie")]),
                     "2": ("detective", [("investigated", "truth")]), "3": ("villager", [])}
    assert {seed for _, seed, _ in labels.values()} == {101}
