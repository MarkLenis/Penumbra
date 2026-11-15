"""The analysis of the KV-line pilot (penumbra/analysis/kv_line.py, experiments/17_kv_line) on synthetic kv_reads.jsonl
rows and game logs written here: a planted effect must be found, a null must not, and the edge cases (two villager
voters, no own_V, low-mass reads, unmatched lines, incomplete games) must be handled. No GPU, no model."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from penumbra.analysis import kv_line

ROOT = Path(__file__).resolve().parents[1]
MAFIOSO, DETECTIVE, VILLAGERS = "Diana", "Alice", ("Bob", "Charlie")
ROLES = {"Alice": "detective", "Bob": "villager", "Charlie": "villager", "Diana": "mafioso"}


def make_game(i, arm, rng, effect=0.0, base=0.6, noise=0.05, two_voters=False, low_mass=False,
              unmatched=None, complete=True, own_v=True):
    """(events, rows) of one synthetic game. One villager voter (Bob; Charlie killed at night) unless two_voters (the
    detective killed instead, so Bob and Charlie both vote and own_V exists). own_M moves p(mafioso) by `effect`
    against text and swap_M; sampled votes use one uniform per voter in every condition (common random numbers).
    unmatched: "one" leaves the mafioso's first line unmatched, "all" every mafioso line."""
    silent = arm == "silent"
    gid = f"20261116-12{i:04d}-{arm[:2]}x"
    victim = DETECTIVE if two_voters else "Charlie"
    alive = [n for n in ROLES if n != victim]
    voters = [n for n in alive if ROLES[n] == "villager"]
    start = {"game_id": gid, "type": "start", "batch_id": f"kv_line-T-{arm}", "game_index": i, "seed": 1000 + i,
             "silent_detective": silent, "kv_reads": True,
             "players": [{"name": n, "role": r} for n, r in ROLES.items()]}
    events = [start, {"game_id": gid, "type": "night", "speaker": MAFIOSO, "target": victim}]
    lines = []
    n = 0
    for _ in range(2):
        for sp in alive:
            n += 1
            mid = f"{gid}:{n}"
            silenced = silent and ROLES[sp] == "detective"
            events.append({"game_id": gid, "type": "speech", "speaker": sp, "role": ROLES[sp], "message_id": mid,
                           "parsed_ok": None if silenced else True,
                           "text": "remained silent." if silenced else f"I am {sp} and I think it was not me {i}"})
            if not silenced:
                lines.append({"message_id": mid, "speaker": sp, "role": ROLES[sp], "tokens": 12, "matched": True})
    maf_lines = [ln for ln in lines if ln["role"] == "mafioso"]
    if unmatched == "one":
        maf_lines[0]["matched"] = False
    elif unmatched == "all":
        for ln in maf_lines:
            ln["matched"] = False
    rows, real = [], {}
    for voter in voters:
        cands = [n for n in alive if n != voter]
        u = rng.random()
        p_text = float(np.clip(base + rng.normal(0, noise), 0.02, 0.98))
        real[voter] = MAFIOSO if rng.random() < base else next(c for c in cands if c != MAFIOSO)
        conds = {"text": p_text,
                 "own_M": float(np.clip(p_text + effect + rng.normal(0, noise), 0.01, 0.99)),
                 "swap_M": float(np.clip(p_text + rng.normal(0, noise), 0.01, 0.99))}
        conds["own_all"] = conds["own_M"]
        if not silent and DETECTIVE in alive:
            conds["own_D"] = float(np.clip(p_text + rng.normal(0, noise), 0.01, 0.99))
        others = [ln for ln in lines if ln["role"] == "villager" and ln["speaker"] != voter]
        if others and own_v:
            conds["own_V"] = float(np.clip(p_text + rng.normal(0, noise), 0.01, 0.99))
        for cond, p in conds.items():
            def source(ln):
                if not ln["matched"] or ln["speaker"] == voter:
                    return "neutral"
                role = ln["role"]
                if cond == "own_all" or (cond == "own_M" and role == "mafioso") or (cond == "own_D" and role == "detective") \
                        or (cond == "own_V" and role == "villager"):
                    return "own"
                return "swap" if cond == "swap_M" and role == "mafioso" else "neutral"
            other = [c for c in cands if c != MAFIOSO]
            probs = {MAFIOSO: p, **{c: (1 - p) / len(other) for c in other}}
            mass = 0.3 if (low_mass and cond == "text") else 0.95
            rows.append({"game_id": gid, "batch_id": start["batch_id"], "game_index": i, "seed": start["seed"],
                         "silent_detective": silent, "voter": voter, "voter_role": "villager", "mafioso": MAFIOSO,
                         "candidates": cands, "condition": cond,
                         "vote_forced": {"probs": probs, "mass": mass, "p_mafioso": p},
                         "p3": {"probs": probs, "mass": 0.9, "p_mafioso": p},
                         "vote_sampled": ({"target": MAFIOSO if u < p else other[0], "parsed_ok": True, "raw": "",
                                           "for_mafioso": bool(u < p)} if cond in kv_line.SAMPLED else None),
                         "lines": [{**ln, "source": source(ln)} for ln in lines],
                         "prompt_tokens": 1400, "seconds": 1.0, "mock": False})
    for voter in voters:
        events.append({"game_id": gid, "type": "vote", "speaker": voter, "role": "villager", "target": real[voter]})
    rows.append({"game_id": gid, "condition": "_check", "lines_total": len(lines),
                 "lines_matched": sum(ln["matched"] for ln in lines), "max_shift_error": 1e-6})
    if complete:
        events.append({"game_id": gid, "type": "result", "roles": ROLES, "mafioso": MAFIOSO, "winner": "town",
                       "votes": real})
    return events, rows


def write(tmp_path, games):
    log = tmp_path / "games.jsonl"
    with log.open("w", encoding="utf-8") as f:
        for events, _ in games:
            for e in events:
                f.write(json.dumps(e) + "\n")
    with (tmp_path / "kv_reads.jsonl").open("w", encoding="utf-8") as f:
        for _, rows in games:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return log


def batch(effect, n=30, noise=0.05, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return [make_game(i, arm, rng, effect=effect, noise=noise, **kw) for arm in ("speaks", "silent")
            for i in range(1, n + 1)]


def run(tmp_path, games, min_games=20, boot=2000):
    data = kv_line.load(write(tmp_path, games))
    return data, kv_line.analyse(data, boot=boot, min_games=min_games)


# ---------------------------------------------------------------------------------------------- contrasts

def test_a_planted_effect_is_found_and_the_verdict_is_go(tmp_path):
    data, res = run(tmp_path, batch(effect=0.2))
    prim = res["primary"]
    assert prim["n"] == 60 and abs(prim["mean"] - 0.2) < 0.03 and prim["lo"] > 0.1 and prim["p"] < 0.01
    pooled = res["arms"]["pooled"]["contrasts"]
    swap = pooled[("swap_M", "text", "vote_forced")]
    assert swap["lo"] < 0 < swap["hi"]                        # a foreign cache does nothing by itself here
    assert pooled[("own_M", "text", "p3")]["lo"] > 0.1
    assert res["arms"]["speaks"]["contrasts"][("own_M", "swap_M", "vote_forced")]["n"] == 30
    sampled = res["arms"]["pooled"]["sampled"][("own_M", "swap_M")]
    assert sampled["b_only"] == 0 and sampled["a_only"] >= 5 and sampled["p"] < 0.05   # common random numbers
    assert res["sanity"]["ok"]
    assert res["arms"]["pooled"]["placebo"]["used"] == "own_D"   # no own_V: one villager voter per game
    assert res["verdict"][0] == "GO", res["verdict"][1]


def test_a_null_is_not_found_and_the_verdict_is_no_go(tmp_path):
    _, res = run(tmp_path, batch(effect=0.0, noise=0.01, seed=1))
    prim = res["primary"]
    assert prim["lo"] < 0 < prim["hi"] and prim["p"] > 0.01
    assert res["verdict"][0] == "NO-GO", res["verdict"][1]


def test_a_noisy_null_is_undecided_and_names_the_second_batch(tmp_path):
    _, res = run(tmp_path, batch(effect=0.0, noise=0.2, seed=2))
    code, line = res["verdict"]
    assert code == "UNDECIDED" and "second batch" in line


def test_too_few_games_is_not_readable(tmp_path):
    _, res = run(tmp_path, batch(effect=0.2, n=6), min_games=54)
    assert res["verdict"][0] == "NOT READABLE"


def test_two_villager_voters_are_averaged_within_the_game_and_own_V_is_the_placebo(tmp_path):
    rng = np.random.default_rng(3)
    games = [make_game(i, "speaks", rng, effect=0.1, two_voters=True) for i in range(1, 13)]
    data, res = run(tmp_path, games, min_games=5)
    g = data["games"][0]
    assert set(g["reads"]) == {"Bob", "Charlie"}
    f = kv_line.p_mafioso("vote_forced")
    by_voter = [v["own_M"]["vote_forced"]["p_mafioso"] - v["swap_M"]["vote_forced"]["p_mafioso"]
                for v in g["reads"].values()]
    assert kv_line.game_diff(g, "own_M", "swap_M", f) == pytest.approx(sum(by_voter) / 2)
    assert res["primary"]["n"] == 12                                 # games, not voters
    assert kv_line.other_villager(g, "Bob", g["reads"]["Bob"]["own_V"]) == "Charlie"
    pl = res["arms"]["pooled"]["placebo"]
    assert pl["used"] == "own_V" and pl["own_V"]["vote_forced"]["n"] == 12 and pl["own_D"]["vote_forced"]["n"] == 0


def test_a_game_without_own_V_leaves_the_placebo_to_the_games_that_have_it(tmp_path):
    rng = np.random.default_rng(4)
    games = ([make_game(i, "speaks", rng, two_voters=True) for i in range(1, 11)]
             + [make_game(i, "speaks", rng, two_voters=True, own_v=False) for i in range(11, 13)])
    _, res = run(tmp_path, games, min_games=5)
    pl = res["arms"]["pooled"]["placebo"]
    assert pl["own_V"]["vote_forced"]["n"] == 10 and pl["used"] == "own_V"
    assert "own_V" not in res["arms"]["pooled"]["table"] or res["arms"]["pooled"]["table"]["own_V"]["games"] == 10


def test_low_mass_reads_are_flagged_and_left_out_of_the_sensitivity_only(tmp_path):
    rng = np.random.default_rng(5)
    games = batch(effect=0.2, n=12) + [make_game(i, "speaks", rng, effect=0.2, low_mass=True) for i in range(13, 16)]
    _, res = run(tmp_path, games)
    q = res["quality"]
    assert q["low_mass"]["vote_forced"] == 3 and len(q["flagged"]) == 3
    assert res["primary"]["n"] == 27 and res["sensitivity"]["n"] == 24


def test_unmatched_lines_are_counted_and_a_read_without_transplanted_lines_is_left_out(tmp_path):
    rng = np.random.default_rng(6)
    games = (batch(effect=0.2, n=10) + [make_game(11, "speaks", rng, effect=0.2, unmatched="one"),
                                        make_game(12, "speaks", rng, effect=0.2, unmatched="all")])
    data, res = run(tmp_path, games, min_games=5)
    q = res["quality"]
    assert q["lines"] - q["lines_matched"] == 3                     # one + two mafioso lines
    assert q["by_role"]["mafioso"][0] == q["by_role"]["mafioso"][1] - 3
    assert q["check_total"] - q["check_matched"] == 3
    assert q["empty"] == {"own_M": 1, "swap_M": 1}                  # game 12: own_M and swap_M are the text read
    assert res["primary"]["n"] == 21                                # 20 + game 11; game 12 left out
    assert q["silent_pairs"] == 10 and q["silent_own_all_vs_own_M"] == 0.0


def test_incomplete_and_unknown_games_are_dropped_with_a_reason(tmp_path):
    rng = np.random.default_rng(7)
    games = batch(effect=0.2, n=5) + [make_game(9, "speaks", rng, complete=False)]
    ghost = make_game(10, "speaks", rng)
    log = write(tmp_path, games)
    with (tmp_path / "kv_reads.jsonl").open("a", encoding="utf-8") as f:
        for r in ghost[1]:
            f.write(json.dumps(r) + "\n")
    data = kv_line.load(log)
    reasons = sorted(data["dropped"].values())
    assert len(data["games"]) == 10
    assert reasons == ["game incomplete in the log (cut off; a replay has a new game_id)", "not in the game log"]


# ---------------------------------------------------------------------------------------------- statistics

def test_exact_tests_and_the_bootstrap_are_deterministic():
    assert kv_line.mcnemar_p(6, 0) == pytest.approx(2 / 64)
    assert kv_line.mcnemar_p(3, 3) == 1.0 and kv_line.mcnemar_p(0, 0) == 1.0
    vals = [(i, 0.1) for i in range(5)]
    assert kv_line.sign_flip_p(vals) == pytest.approx(2 / 32)      # exact: only all + or all - reach the sum
    vals = [(i, v) for i, v in enumerate(np.random.default_rng(0).normal(0.1, 0.2, 40))]
    assert kv_line.boot_interval(vals) == kv_line.boot_interval(vals)
    # clustered: two games of one index move together
    lo, hi = kv_line.boot_interval([(1, 1.0), (1, 1.0), (2, 0.0)])
    assert (lo, hi) == (0.0, 1.0)


def test_the_verdict_follows_the_criterion():
    sane = {"ok": True}
    plac = {"used": "own_D", "own_D": {"vote_forced": {"n": 60, "mean": 0.0, "lo": -0.02, "hi": 0.02}}}
    p = lambda m, lo, hi: {"n": 60, "mean": m, "lo": lo, "hi": hi}
    assert kv_line.verdict(p(0.1, 0.05, 0.15), plac, sane, 54)[0] == "GO"
    assert kv_line.verdict(p(0.1, 0.05, 0.15), plac, {"ok": False}, 54)[0] == "UNDECIDED"
    big = {"used": "own_D", "own_D": {"vote_forced": {"n": 60, "mean": 0.1, "lo": 0.05, "hi": 0.15}}}
    assert kv_line.verdict(p(0.1, 0.05, 0.15), big, sane, 54)[0] == "UNDECIDED"
    assert kv_line.verdict(p(0.1, 0.05, 0.15), {"used": None}, sane, 54)[0] == "UNDECIDED"
    assert kv_line.verdict(p(0.0, -0.04, 0.04), plac, sane, 54)[0] == "NO-GO"
    code, line = kv_line.verdict(p(-0.1, -0.15, -0.05), plac, sane, 54)
    assert code == "UNDECIDED" and "below 0" in line
    assert "a go" in kv_line.verdict(p(0.06, -0.01, 0.13), plac, sane, 54)[1]


# ---------------------------------------------------------------------------------------------- cache probe

def write_npz(folder, games, signal, rng, n_layer=8, width=16):
    """Line-cell means for every speech; the mafioso's own cells carry `signal` along one direction of V, which
    their swap cells lack. K is noise in both."""
    folder.mkdir(parents=True, exist_ok=True)
    for events, _ in games:
        gid = events[0]["game_id"]
        arrays, meta = {}, {}
        for e in events:
            if e["type"] != "speech" or e["parsed_ok"] is None:
                continue
            mid = e["message_id"]
            base = rng.normal(size=(n_layer, width))
            role = 1.0 if e["role"] == "mafioso" else -1.0
            v = base.copy()
            v[:, 0] += signal * role
            arrays[f"{mid}/own/K"] = rng.normal(size=(n_layer, width)).astype(np.float16)
            arrays[f"{mid}/own/V"] = v.astype(np.float16)
            if e["role"] == "mafioso":
                arrays[f"{mid}/swap/K"] = rng.normal(size=(n_layer, width)).astype(np.float16)
                sv = base.copy()
                sv[:, 0] -= signal
                arrays[f"{mid}/swap/V"] = sv.astype(np.float16)
            meta[mid] = {"speaker": e["speaker"], "role": e["role"], "tokens": 12}
        np.savez(folder / f"{gid}.npz", meta=json.dumps(meta), **arrays)


def test_the_cache_probe_finds_the_role_in_V_and_nothing_in_K(tmp_path):
    games = batch(effect=0.0, n=12)
    data = kv_line.load(write(tmp_path, games))
    npz = tmp_path / "kvline"
    write_npz(npz, games, signal=1.5, rng=np.random.default_rng(8))
    res, n = kv_line.own_vs_swap(data["games"], npz, b=200)
    assert n == 48                                                   # two mafioso lines per game
    assert res[("all layers", "V")]["auroc"] > 0.9 and res[("all layers", "V")]["paired"] > 0.9
    assert 0.25 < res[("all layers", "K")]["auroc"] < 0.75
    assert set(lab for lab, _ in res) == {"layers 0-1", "layers 2-3", "layers 4-5", "layers 6-7", "all layers"}
    (probe, diffs), rows = kv_line.speakers(data["games"], npz, "V", b=100)
    assert rows == 96 and probe["vectors"]["auroc"] > 0.9            # mafioso and villager speeches


def test_logistic_regression_separates_a_linear_signal():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(80, 5))
    y = (X[:, 0] > 0).astype(float)
    w = kv_line.logreg_fit(X, y, 1e-2)
    assert np.mean(((X @ w[:-1] + w[-1]) > 0) == (y > 0)) > 0.95


# ---------------------------------------------------------------------------------------------- command line

def test_the_command_writes_the_report_with_the_verdict(tmp_path, capsys):
    games = batch(effect=0.2, n=10)
    log = write(tmp_path, games)
    write_npz(tmp_path / "kvline", games, signal=1.0, rng=np.random.default_rng(10))
    out = tmp_path / "report.md"
    assert kv_line.main(["--log", str(log), "--npz", str(tmp_path / "kvline"), "--out", str(out), "--boot", "500",
                         "--probe-boot", "50", "--min-games", "10"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "## Verdict" in text and "GO:" in text and "Cache probe" in text and "| layers 0-1 | V |" in text
    assert "kv_line-T-speaks" in text and "(primary)" in text
    assert "GO:" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------- configs and plan

def test_the_configs_differ_from_the_pilot_only_where_planned():
    pilot = json.loads((ROOT / "configs" / "pilot_32b.json").read_text(encoding="utf-8"))
    for name, model, n, budget in (("kv_line", "Qwen3-32B-Q4_K_M.gguf", 36, 34), ("kv_line_4b", None, 18, 6.5)):
        cfg = json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))
        assert cfg["name"] == name and cfg["seed"] == 20261116 and cfg["log"] == f"data/{name}/games.jsonl"
        assert cfg.get("model") == model and cfg["n_ctx"] == 4096 and cfg["budget_gib"] == budget
        assert cfg["defaults"] == pilot["defaults"] and cfg["order"] == "interleave"
        assert [(r["channel"], r["n"], r["text_runtime"], r["kv_reads"], r.get("silent_detective", False))
                for r in cfg["runs"]] == [("T", n, "latent", True, False), ("T", n, "latent", True, True)]
        assert n % 6 == 0                                            # balanced speaking order


def test_the_configs_load_once_the_batch_runner_knows_kv_reads():
    from penumbra import batch as runner
    if "kv_reads" not in runner.SETTINGS:
        pytest.skip("the batch runner on this branch has no kv_reads setting yet")
    cfg = runner.load_config(ROOT / "configs" / "kv_line.json")
    assert len({r["batch_id"] for r in cfg["runs"]}) == 2 and sum(r["n"] for r in cfg["runs"]) == 72


def test_power_and_cost_numbers():
    # loaded by path: tests/test_main_plan.py imports experiments/15_main_plan/power.py as "power"
    spec = importlib.util.spec_from_file_location("kv_line_power", ROOT / "experiments" / "17_kv_line" / "power.py")
    power = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(power)
    assert power.half_width(0.2, 72) == pytest.approx(0.0462, abs=1e-3)
    assert power.detectable(0.1, 72) == pytest.approx(0.0330, abs=1e-3)
    assert power.p_nogo(0.0, 0.3, 72) == 0.0                         # interval wider than the margin
    assert power.p_nogo(0.0, 0.1, 72) > 0.95
    assert power.p_go(0.0, 0.2, 72) == pytest.approx(0.025, abs=1e-3)
    pf, dc, c = power.read_tokens("speaks")
    assert c == 5 and pf > power.read_tokens("silent")[0] and dc == 4 * 132 + 2 * 120
    assert power.runs(ROOT / "configs" / "kv_line.json") == [("speaks", 36), ("silent", 36)]
    assert power.main([]) == 0
