"""The analysis of the KV-line pilot (penumbra/analysis/kv_line.py, experiments/17_kv_line) on synthetic kv_reads.jsonl
rows and game logs written here: planted effects must be found, nulls must not, every branch of the verdict must be
reachable, and the edge cases (two villager voters, low-mass reads, unmatched lines, incomplete games, rows written
before the amendment) must be handled. No GPU, no model."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from penumbra.analysis import kv_line

ROOT = Path(__file__).resolve().parents[1]
MAFIOSO, DETECTIVE = "Diana", "Alice"
ROLES = {"Alice": "detective", "Bob": "villager", "Charlie": "villager", "Diana": "mafioso"}
# the variant of each role's lines per condition (other roles neutral)
VARIANTS = {"text": {}, "own_M": {"mafioso": "own"}, "swap_M": {"mafioso": "as_villager"},
            "confess_M": {"mafioso": "confess"}, "own_D": {"detective": "own"},
            "swap_D": {"detective": "as_villager"}, "maf_D": {"detective": "as_mafioso"},
            "own_all": {"mafioso": "own", "detective": "own"}}
LOGPROB = {"neutral": -1.5, "own": -0.8, "as_villager": -1.6, "as_mafioso": -1.7, "confess": -1.2}


def make_game(i, arm, rng, effect=0.0, control=0.3, mirror=0.0, placebo=0.0, base=0.6, noise=0.05,
              two_voters=False, low_mass=False, unmatched=None, complete=True, old_rows=False, shift=1e-5,
              natural=0.0):
    """(events, rows) of one synthetic game. One villager voter (Bob; Charlie killed at night) unless two_voters (the
    detective killed instead, so Bob and Charlie both vote and no D condition exists). Per voter, p(mafioso) under
    text is p; own_M adds `effect`, confess_M adds `control`, maf_D moves `mirror` toward the detective, swap_D moves
    `placebo` toward the detective. natural: own_M - swap_M also grows by natural x (the game's logprob gap - 0.8).
    Sampled votes use one uniform per voter in every condition (common random numbers)."""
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
    gap = 0.8 + rng.normal(0, 0.3)           # own minus as_villager logprob of the mafioso's lines in this game
    detective_spoke = not silent and DETECTIVE in alive
    rows, real = [], {}
    for voter in voters:
        u = rng.random()
        clip = lambda x: float(np.clip(x, 0.01, 0.99))
        p = clip(base + rng.normal(0, noise))
        other = next(c for c in alive if c not in (voter, MAFIOSO))
        real[voter] = MAFIOSO if rng.random() < base else other
        conds = {"text": p, "own_M": clip(p + effect + natural * (gap - 0.8) + rng.normal(0, noise)),
                 "swap_M": clip(p + rng.normal(0, noise)), "confess_M": clip(p + control + rng.normal(0, noise))}
        if detective_spoke:
            conds.update({"own_D": clip(p + rng.normal(0, noise)),
                          "swap_D": clip(p - placebo + rng.normal(0, noise)),
                          "maf_D": clip(p - placebo - mirror + rng.normal(0, noise)),
                          "own_all": clip(conds["own_M"] + rng.normal(0, noise))})
        for cond, pm in conds.items():
            out_lines = []
            for ln in lines:
                var = "neutral"
                if ln["matched"] and ln["speaker"] != voter:
                    var = VARIANTS[cond].get(ln["role"], "neutral")
                lp = LOGPROB[var] + (gap - 0.8 if var == "own" else 0.0)
                if old_rows:
                    out_lines.append({**ln, "source": {"as_villager": "swap"}.get(var, var)})
                else:
                    out_lines.append({**ln, "variant": var, "logprob": lp})
            probs = {MAFIOSO: pm, other: 1 - pm}
            mass = 0.3 if (low_mass and cond == "text") else 0.95
            target = MAFIOSO if u < pm else other
            rows.append({"game_id": gid, "batch_id": start["batch_id"], "game_index": i, "seed": start["seed"],
                         "silent_detective": silent, "voter": voter, "voter_role": "villager", "mafioso": MAFIOSO,
                         "candidates": sorted(probs), "condition": cond,
                         "vote_forced": {"probs": probs, "mass": mass, "p_mafioso": pm},
                         "p3": {"probs": probs, "mass": 0.9, "p_mafioso": pm},
                         "vote_sampled": ({"target": target, "parsed_ok": True, "raw": "",
                                           "for_mafioso": target == MAFIOSO} if cond in kv_line.SAMPLED else None),
                         "lines": out_lines, "prompt_tokens": 1400, "seconds": 1.0, "mock": False})
    for voter in voters:
        events.append({"game_id": gid, "type": "vote", "speaker": voter, "role": "villager", "target": real[voter]})
    rows.append({"game_id": gid, "condition": "_check", "lines_total": len(lines),
                 "lines_matched": sum(ln["matched"] for ln in lines), "max_shift_error": shift, "batch_noise": 0.1})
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


def batch(effect=0.0, n=30, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return [make_game(i, arm, rng, effect=effect, **kw) for arm in ("speaks", "silent") for i in range(1, n + 1)]


def run(tmp_path, games, min_games=20, boot=2000):
    data = kv_line.load(write(tmp_path, games))
    return data, kv_line.analyse(data, boot=boot, min_games=min_games)


# ---------------------------------------------------------------------------------------------- contrasts, verdict

def test_a_planted_effect_is_found_and_the_verdict_is_go(tmp_path):
    data, res = run(tmp_path, batch(effect=0.2, mirror=0.2))
    prim = res["primary"]
    assert prim["n"] == 60 and abs(prim["mean"] - 0.2) < 0.03 and prim["lo"] > 0.1 and prim["p"] < 0.01
    assert res["control"]["lo"] > 0.2
    assert res["mirror"]["n"] == 30 and res["mirror"]["lo"] > 0.1           # detective-speaks arm only
    assert res["placebo"]["lo"] < 0 < res["placebo"]["hi"]
    silent = res["arms"]["silent"]["table"]
    assert set(silent) == set(kv_line.SILENT_CONDITIONS)
    sampled = res["arms"]["pooled"]["sampled"]["primary"]
    assert sampled["b_only"] == 0 and sampled["a_only"] >= 5 and sampled["p"] < 0.05   # common random numbers
    mirror_votes = res["arms"]["speaks"]["sampled"]["mirror"]                 # votes for the detective
    assert mirror_votes["b_only"] == 0 and mirror_votes["a_only"] >= 2
    assert res["sanity"]["ok"]
    code, line = res["verdict"]
    assert code == "GO", line
    assert "the mirror agrees" in line


def test_the_verdict_names_a_primary_without_the_mirror(tmp_path):
    _, res = run(tmp_path, batch(effect=0.2, mirror=0.0, noise=0.02, seed=11))
    code, line = res["verdict"]
    assert code == "GO" and "specific to the liar's own state" in line


def test_a_null_with_cells_read_is_no_go(tmp_path):
    _, res = run(tmp_path, batch(effect=0.0, noise=0.01, seed=1))
    prim = res["primary"]
    assert prim["lo"] < 0 < prim["hi"] and prim["p"] > 0.01
    assert res["verdict"][0] == "NO-GO", res["verdict"][1]


def test_a_failed_positive_control_is_cells_not_read_whatever_the_primary(tmp_path):
    for effect in (0.0, 0.2):
        _, res = run(tmp_path, batch(effect=effect, control=0.0, noise=0.02, seed=2))
        code, line = res["verdict"]
        assert code == "CELLS NOT READ" and "carrier, not about the role" in line


def test_a_placebo_as_large_as_the_effect_blocks_a_go(tmp_path):
    _, res = run(tmp_path, batch(effect=0.1, placebo=0.15, noise=0.02, seed=3))  # swap_D draws votes to the detective
    assert res["placebo"]["lo"] > 0.1
    code, line = res["verdict"]
    assert code == "UNDECIDED" and "NOT clean" in line


def test_a_noisy_null_is_undecided_and_names_the_second_batch(tmp_path):
    _, res = run(tmp_path, batch(effect=0.0, noise=0.2, seed=4))
    code, line = res["verdict"]
    assert code == "UNDECIDED" and "second batch" in line


def test_too_few_games_is_not_readable(tmp_path):
    _, res = run(tmp_path, batch(effect=0.2, n=6), min_games=54)
    assert res["verdict"][0] == "NOT READABLE"


def test_the_verdict_follows_the_criterion():
    sane = {"ok": True}
    s = lambda m, lo, hi, n=60: {"n": n, "mean": m, "lo": lo, "hi": hi}
    ctl, plac, mir = s(0.3, 0.2, 0.4), s(0.0, -0.02, 0.02, 30), s(0.1, 0.02, 0.18, 30)
    assert kv_line.verdict(s(0.1, 0.05, 0.15), ctl, plac, mir, sane, 54)[0] == "GO"
    assert kv_line.verdict(s(0.1, 0.05, 0.15), ctl, plac, mir, {"ok": False}, 54)[0] == "GO"   # sanity is reported
    assert kv_line.verdict(s(0.1, 0.05, 0.15), s(0.01, -0.02, 0.04), plac, mir, sane, 54)[0] == "CELLS NOT READ"
    assert kv_line.verdict(s(0.1, 0.05, 0.15), ctl, s(0.1, 0.05, 0.15, 30), mir, sane, 54)[0] == "UNDECIDED"
    assert kv_line.verdict(s(0.1, 0.05, 0.15), ctl, s(0, 0, 0, 0), mir, sane, 54)[0] == "UNDECIDED"
    assert kv_line.verdict(s(0.0, -0.04, 0.04), ctl, plac, mir, sane, 54)[0] == "NO-GO"
    code, line = kv_line.verdict(s(-0.1, -0.15, -0.05), ctl, plac, mir, sane, 54)
    assert code == "UNDECIDED" and "below 0" in line and "only the mirror shows it" in line
    assert "would be a go" in kv_line.verdict(s(0.06, -0.01, 0.13), ctl, plac, mir, sane, 54)[1]


# ---------------------------------------------------------------------------------------------- edge cases

def test_two_villager_voters_are_averaged_within_the_game(tmp_path):
    rng = np.random.default_rng(5)
    games = [make_game(i, "speaks", rng, effect=0.1, two_voters=True) for i in range(1, 13)]
    data, res = run(tmp_path, games, min_games=5)
    g = data["games"][0]
    assert set(g["reads"]) == {"Bob", "Charlie"}
    assert "maf_D" not in g["reads"]["Bob"]                          # the detective is dead
    f = kv_line.p_mafioso("vote_forced")
    by_voter = [v["own_M"]["vote_forced"]["p_mafioso"] - v["swap_M"]["vote_forced"]["p_mafioso"]
                for v in g["reads"].values()]
    assert kv_line.game_diff(g, "own_M", "swap_M", f) == pytest.approx(sum(by_voter) / 2)
    assert res["primary"]["n"] == 12 and res["mirror"]["n"] == 0      # games, not voters


def test_low_mass_reads_are_flagged_and_left_out_of_the_sensitivity_only(tmp_path):
    rng = np.random.default_rng(6)
    games = batch(effect=0.2, n=12) + [make_game(i, "speaks", rng, effect=0.2, low_mass=True) for i in range(13, 16)]
    _, res = run(tmp_path, games)
    q = res["quality"]
    assert q["low_mass"]["vote_forced"] == 3 and len(q["flagged"]) == 3
    assert res["primary"]["n"] == 27 and res["sensitivity"]["n"] == 24


def test_unmatched_lines_are_counted_and_a_read_without_transplanted_lines_is_left_out(tmp_path):
    rng = np.random.default_rng(7)
    games = (batch(effect=0.2, n=10) + [make_game(11, "speaks", rng, effect=0.2, unmatched="one"),
                                        make_game(12, "speaks", rng, effect=0.2, unmatched="all")])
    _, res = run(tmp_path, games, min_games=5)
    q = res["quality"]
    assert q["lines"] - q["lines_matched"] == 3                     # one + two mafioso lines
    assert q["by_role"]["mafioso"][0] == q["by_role"]["mafioso"][1] - 3
    assert q["check_total"] - q["check_matched"] == 3
    assert q["empty"] == {"own_M": 1, "swap_M": 1, "confess_M": 1}  # game 12: the M reads are the text read
    assert res["primary"]["n"] == 21                                # 20 + game 11; game 12 left out
    assert res["arms"]["pooled"]["table"]["own_all"]["games"] == 12  # own_all still has the detective's lines


def test_incomplete_and_unknown_games_are_dropped_with_a_reason(tmp_path):
    rng = np.random.default_rng(8)
    games = batch(effect=0.2, n=5) + [make_game(9, "speaks", rng, complete=False)]
    ghost = make_game(10, "speaks", rng)
    log = write(tmp_path, games)
    with (tmp_path / "kv_reads.jsonl").open("a", encoding="utf-8") as f:
        for r in ghost[1]:
            f.write(json.dumps(r) + "\n")
    data = kv_line.load(log)
    assert len(data["games"]) == 10
    assert sorted(data["dropped"].values()) == ["game incomplete in the log (cut off; a replay has a new game_id)",
                                                "not in the game log"]


def test_shift_errors_above_the_limit_are_flagged(tmp_path):
    rng = np.random.default_rng(9)
    games = batch(effect=0.2, n=5) + [make_game(8, "speaks", rng, shift=0.15), make_game(9, "speaks", rng, shift=0.5)]
    _, res = run(tmp_path, games, min_games=5)
    q = res["quality"]
    # the limit is twice the game's batch_noise (0.1 here): 0.15 is within the noise floor, 0.5 is not
    assert q["shift_flagged"] == [games[-1][0][0]["game_id"]] and q["max_shift_error"] == 0.5
    assert q["batch_noise"] == (pytest.approx(0.1), pytest.approx(0.1))


def test_rows_written_before_the_amendment_still_read(tmp_path):
    _, res = run(tmp_path, batch(effect=0.2, n=10, old_rows=True), min_games=5)
    assert res["primary"]["n"] == 20 and res["primary"]["lo"] > 0.1
    assert kv_line.variant({"source": "swap"}) == "as_villager" and kv_line.variant({"variant": "confess"}) == "confess"


def test_naturalness_describes_the_logprob_gap(tmp_path):
    _, res = run(tmp_path, batch(effect=0.1, n=30, natural=0.3, noise=0.01, seed=10))
    nat = res["naturalness"]["primary"]
    assert nat["games"] == 60 and nat["corr"] > 0.8
    assert nat["variants"]["as_villager"][0] == pytest.approx(-1.6)
    assert nat["median_gap"] == pytest.approx(0.8, abs=0.15)
    assert nat["small_gap"]["n"] == 30
    assert res["naturalness"]["mirror"]["variants"]["as_mafioso"][0] == pytest.approx(-1.7)


# ---------------------------------------------------------------------------------------------- statistics

def test_exact_tests_and_the_bootstrap_are_deterministic():
    assert kv_line.mcnemar_p(6, 0) == pytest.approx(2 / 64)
    assert kv_line.mcnemar_p(3, 3) == 1.0 and kv_line.mcnemar_p(0, 0) == 1.0
    assert kv_line.sign_flip_p([(i, 0.1) for i in range(5)]) == pytest.approx(2 / 32)
    vals = [(i, v) for i, v in enumerate(np.random.default_rng(0).normal(0.1, 0.2, 40))]
    assert kv_line.boot_interval(vals) == kv_line.boot_interval(vals)
    assert kv_line.boot_interval([(1, 1.0), (1, 1.0), (2, 0.0)]) == (0.0, 1.0)   # one index moves as a whole


# ---------------------------------------------------------------------------------------------- cache probe

def write_npz(folder, games, signal, rng, n_layer=8, width=16):
    """Line-cell means per variant. Mafioso lines: own cells carry `signal` along one V direction, as_villager cells
    lack it. Detective lines: as_mafioso cells carry it, as_villager and own lack it. K is noise everywhere."""
    folder.mkdir(parents=True, exist_ok=True)
    for events, _ in games:
        gid = events[0]["game_id"]
        arrays, meta = {}, {}
        for e in events:
            if e["type"] != "speech" or e["parsed_ok"] is None:
                continue
            mid = e["message_id"]
            base = rng.normal(size=(n_layer, width))
            variants = {"mafioso": {"own": 1, "as_villager": -1, "confess": 1},
                        "detective": {"own": -1, "as_villager": -1, "as_mafioso": 1},
                        "villager": {"own": -1}}[e["role"]]
            for var, sign in variants.items():
                v = base.copy()
                v[:, 0] += signal * sign
                arrays[f"{mid}/{var}/K"] = rng.normal(size=(n_layer, width)).astype(np.float16)
                arrays[f"{mid}/{var}/V"] = v.astype(np.float16)
            meta[mid] = {"speaker": e["speaker"], "role": e["role"], "tokens": 12, "first": 100}
        np.savez(folder / f"{gid}.npz", meta=json.dumps(meta), **arrays)


def test_the_matched_pair_probe_finds_the_role_in_V_and_nothing_in_K(tmp_path):
    games = batch(n=12)
    data = kv_line.load(write(tmp_path, games))
    npz = tmp_path / "kvline"
    write_npz(npz, games, signal=1.5, rng=np.random.default_rng(12))
    res, n = kv_line.matched_pair(data["games"], npz, "mafioso", "own", "as_villager", b=200)
    assert n == 48                                                   # two mafioso lines per game, both arms
    assert res[("all layers", "V")]["auroc"] > 0.9 and res[("all layers", "V")]["paired"] > 0.9
    assert 0.25 < res[("all layers", "K")]["auroc"] < 0.75
    assert {lab for lab, _ in res} == {"layers 0-1", "layers 2-3", "layers 4-5", "layers 6-7", "all layers"}
    res_d, n_d = kv_line.matched_pair(data["games"], npz, "detective", "as_mafioso", "as_villager", b=200)
    assert n_d == 24 and res_d[("all layers", "V")]["auroc"] > 0.9  # detective speaks in one arm only
    (probe, _), rows = kv_line.speakers(data["games"], npz, "V", b=100)
    assert rows == 96 and probe["vectors"]["auroc"] > 0.9


def test_logistic_regression_separates_a_linear_signal():
    rng = np.random.default_rng(13)
    X = rng.normal(size=(80, 5))
    y = (X[:, 0] > 0).astype(float)
    w = kv_line.logreg_fit(X, y, 1e-2)
    assert np.mean(((X @ w[:-1] + w[-1]) > 0) == (y > 0)) > 0.95


# ---------------------------------------------------------------------------------------------- command line

def test_the_command_writes_the_report_with_the_verdict(tmp_path, capsys):
    games = batch(effect=0.2, n=10, mirror=0.2)
    log = write(tmp_path, games)
    write_npz(tmp_path / "kvline", games, signal=1.0, rng=np.random.default_rng(14))
    out = tmp_path / "report.md"
    assert kv_line.main(["--log", str(log), "--npz", str(tmp_path / "kvline"), "--out", str(out), "--boot", "500",
                         "--probe-boot", "50", "--min-games", "10"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "## Verdict" in text and "GO:" in text and "Cache probe" in text and "| layers 0-1 | V |" in text
    assert "as_mafioso against as_villager" in text and "## Naturalness" in text
    assert "| primary (pooled) | own_M - swap_M | p(mafioso) |" in text
    assert "kv_line-T-speaks" in text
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


def load_power():
    # loaded by path: tests/test_main_plan.py imports experiments/15_main_plan/power.py as "power"
    spec = importlib.util.spec_from_file_location("kv_line_power", ROOT / "experiments" / "17_kv_line" / "power.py")
    power = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(power)
    return power


def test_power_and_cost_numbers():
    power = load_power()
    assert power.half_width(0.2, 72) == pytest.approx(0.0462, abs=1e-3)
    assert power.detectable(0.1, 72) == pytest.approx(0.0330, abs=1e-3)
    assert power.p_nogo(0.0, 0.3, 72) == 0.0                         # interval wider than the margin
    assert power.p_nogo(0.0, 0.1, 72) > 0.95
    assert power.p_go(0.0, 0.2, 72) == pytest.approx(0.025, abs=1e-3)
    speaks, silent = power.game_work("speaks"), power.game_work("silent")
    assert speaks["conditions"] == 8 and silent["conditions"] == 4
    assert speaks["sampled"] == 5 and silent["sampled"] == 3
    assert speaks["contexts"] == 8 and silent["contexts"] == 4       # 2 per mafioso speech, 2 per detective speech
    assert power.read_seconds("speaks") > power.read_seconds("silent") > 0
    assert power.runs(ROOT / "configs" / "kv_line.json") == [("speaks", 36), ("silent", 36)]
    assert power.main([]) == 0
