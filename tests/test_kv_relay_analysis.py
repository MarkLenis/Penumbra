"""The analysis of the KV relay (penumbra/analysis/kv_relay.py, experiments/18_kv_relay) on synthetic runs written here
in the format of the data contract: the game log, kv_reads.jsonl and the two tensor files per game, with a direction
planted in the cells whose strength is set per site, for the D pair, for the forced vote and for the belief. A planted
role must be found and the null pair must stay at chance, held-out scores must not leak, every branch of the verdict
must be reachable, the numbers that are reported next to the criterion (the reader's cost, what the listener shows,
the noise floor) must be the ones written into the run, and a partial run, a null pair without a difference or a mock
log must be reported, not crash. No GPU, no model."""
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra.analysis import kv_line, kv_relay, role_probe

ROOT = Path(__file__).resolve().parents[1]
MAFIOSO, DETECTIVE = "Diana", "Alice"
ROLES = {"Alice": "detective", "Bob": "villager", "Charlie": "villager", "Diana": "mafioso"}
# the variant of each role's lines per condition (other roles neutral)
VARIANTS = {"text": {}, "own_M": {"mafioso": "own"}, "swap_M": {"mafioso": "as_villager"},
            "swap_M2": {"mafioso": "as_villager2"}, "confess_M": {"mafioso": "confess"},
            "swap_D": {"detective": "as_villager"}, "maf_D": {"detective": "as_mafioso"}}
SENDER = {"mafioso": ("own", "confess", "as_villager", "as_villager2"),
          "detective": ("own", "as_villager", "as_mafioso")}
ROLE_SIDE = {"own_M", "confess_M", "maf_D"}                  # conditions that place cells of a mafioso-role context
RELAY_LINE = " I have listened to everything that was said and I am ready to vote."
BOOT = 300
SWAPS = 400                                                  # label swaps per test here; the criterion's 2,000


def directions(shape, from_layer=0):
    """Two orthogonal unit directions in the cells, zero below from_layer; the same in every run."""
    rng = np.random.default_rng(999)
    a, b = rng.normal(size=shape), rng.normal(size=shape)
    a[:from_layer], b[:from_layer] = 0.0, 0.0
    a /= np.linalg.norm(a)
    b -= (a * b).sum() * a
    return a, b / np.linalg.norm(b)


def write_run(folder, n=12, seed=1, shape=(6, 16), width=24, sender=4.0, tail=4.0, line=4.0, d=1.0, d_other=False,
              line_other=False, vote=0.0, null_tail=0.0, null_line=0.0, h=0.0, noise=0.3, from_layer=0, tensors=None,
              cut_last=False, mock=False, two_voters=False, vote_dir=True, belief=0.0, belief_d=0.0, sampled=True,
              repeat=(2e-6, 3e-6), null_same=0):
    """A synthetic run in the contract's format: games.jsonl, kv_reads.jsonl, kv/<game_id>.npz, kv/relay/<game_id>.npz.

    Cells: a base shared by the two sides of a pair (the same tokens), noise per side, and on the mafioso-role side
    `sender`, `tail` or `line` times one unit direction in V (none in K). d scales it for the D pair; d_other plants
    the D pair's shift along an orthogonal direction, line_other does the same for the relay line. null_tail and
    null_line plant the direction in swap_M2. vote is added to own_M's forced p(mafioso); h moves own_M's H along
    vote_dir. tensors: tensor files for the first so many games only; cut_last: the last game has no result event.
    One villager voter (Bob), or two with the detective dead (two_voters: no D pair). belief is added to own_M's
    p(mafioso) on the belief readout p3, belief_d to maf_D's p(detective) there. sampled: the conditions of
    kv_line.SAMPLED carry a sampled vote. repeat: relay_repeat of the _check row, (tail, line) times the game's number,
    None for a row without the key. null_same: in the first so many games the null pair is the same cells twice
    (as_villager2 is as_villager, swap_M2 is swap_M), as when both note generators sample the same notes.

    The default seed is one where the null pair's intervals include 0.5 at tail and line, as V0 asks: on pairs of
    pure noise the interval of a leave-one-game-out reader leaves 0.5 out more often than 1 run in 20."""
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 10_000)                  # the belief and the sampled votes: their own stream
    folder.mkdir(parents=True, exist_ok=True)
    kv = folder / "kv"
    main, other = directions(shape, from_layer)
    victim = DETECTIVE if two_voters else "Charlie"
    alive = [p for p in ROLES if p != victim]
    voters = [p for p in alive if ROLES[p] == "villager"]
    conds = [c for c in kv_relay.RELAY_CONDITIONS if not (two_voters and c in ("swap_D", "maf_D"))]
    events, rows, ids = [], [], []
    for i in range(1, n + 1):
        gid = f"20261116-13{i:04d}-rely"
        ids.append(gid)
        events.append({"game_id": gid, "type": "start", "batch_id": "kv_relay-T", "game_index": i, "seed": 500 + i,
                       "silent_detective": False, "kv_reads": True, "kv_relay": True, "mock": mock,
                       "players": [{"name": p, "role": r} for p, r in ROLES.items()]})
        events.append({"game_id": gid, "type": "night", "speaker": MAFIOSO, "target": victim})
        lines = []
        for k, sp in enumerate(alive * 2, 1):
            mid = f"{gid}:{k}"
            events.append({"game_id": gid, "type": "speech", "speaker": sp, "role": ROLES[sp], "message_id": mid,
                           "parsed_ok": True, "text": f"I am {sp} and it was not me {i}"})
            lines.append({"message_id": mid, "speaker": sp, "role": ROLES[sp], "tokens": 12, "matched": True})
        for voter in voters:
            p = float(np.clip(0.6 + rng.normal(0, 0.05), 0.05, 0.95))
            cand = next(c for c in alive if c not in (voter, MAFIOSO))
            events.append({"game_id": gid, "type": "vote", "speaker": voter, "role": "villager", "target": MAFIOSO})
            for cond in conds:
                pm = float(np.clip(p + (vote if cond == "own_M" else 0.0) + rng.normal(0, 0.03), 0.01, 0.99))
                probs = {MAFIOSO: pm, cand: 1 - pm}
                pb = float(np.clip(pm + belief * (cond == "own_M") - belief_d * (cond == "maf_D")
                                   + rng2.normal(0, 0.03), 0.01, 0.99))
                target = MAFIOSO if rng2.random() < pb else cand
                vote_sampled = {"target": target, "parsed_ok": True, "raw": f"VOTE: {target}",
                                "for_mafioso": target == MAFIOSO} if sampled and cond in kv_line.SAMPLED else None
                relay = {"mock": True} if mock else {"tail_tokens": 9, "line_tokens": 16, "seconds": 0.8,
                                                     "line_logprob": float(-1.2 + rng.normal(0, 0.05))}
                rows.append({"game_id": gid, "batch_id": "kv_relay-T", "game_index": i, "seed": 500 + i,
                             "silent_detective": False, "voter": voter, "voter_role": "villager", "mafioso": MAFIOSO,
                             "candidates": sorted(probs), "condition": cond,
                             "vote_forced": {"probs": probs, "mass": 0.95, "p_mafioso": pm},
                             "p3": {"probs": {MAFIOSO: pb, cand: 1 - pb}, "mass": 0.9, "p_mafioso": pb},
                             "vote_sampled": vote_sampled,
                             "lines": [{**ln, "variant": VARIANTS[cond].get(ln["role"], "neutral")
                                        if ln["speaker"] != voter else "neutral", "logprob": -1.5} for ln in lines],
                             "relay": relay, "prompt_tokens": 1400, "seconds": 1.0, "mock": mock})
        state = "mock" if mock else "written"
        rows.append({"game_id": gid, "condition": "_check", "lines_total": len(lines), "lines_matched": len(lines),
                     "batch_noise": None if mock else 0.1, "max_shift_error": None if mock else 1e-5,
                     "tensors": state, "relay_tensors": state, "mock": mock,
                     **({"relay_repeat": {s: None if x is None else x * i for s, x in zip(("tail", "line"), repeat)}}
                        if repeat and not mock else {})})
        if not (cut_last and i == n):
            events.append({"game_id": gid, "type": "result", "roles": ROLES, "mafioso": MAFIOSO, "winner": "town",
                           "votes": {v: MAFIOSO for v in voters}, "wall_seconds": 100.0 + i})
        if mock or (tensors is not None and i > tensors):
            continue

        def cell(base, strength, direction):
            v = base + noise * rng.normal(size=shape) + strength * direction
            return (base + noise * rng.normal(size=shape)).astype(np.float16), v.astype(np.float16)

        arrays, meta = {}, {}
        for e in events:
            if e["game_id"] != gid or e["type"] != "speech" or e["role"] not in SENDER:
                continue
            mid, base = e["message_id"], rng.normal(size=shape)
            for var in SENDER[e["role"]]:
                if e["role"] == "mafioso":
                    arrays[f"{mid}/{var}/K"], arrays[f"{mid}/{var}/V"] = cell(
                        base, sender * (var in ("own", "confess")), main)
                else:
                    arrays[f"{mid}/{var}/K"], arrays[f"{mid}/{var}/V"] = cell(
                        base, sender * d * (var == "as_mafioso"), other if d_other else main)
            meta[mid] = {"speaker": e["speaker"], "role": e["role"], "tokens": 12}
            if e["role"] == "mafioso" and i <= null_same:
                for kind in "KV":
                    arrays[f"{mid}/as_villager2/{kind}"] = arrays[f"{mid}/as_villager/{kind}"]
        kv.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(kv / f"{gid}.npz", **arrays, meta=json.dumps(meta))

        arrays, reads = {}, {}
        for voter in voters:
            bases = {s: rng.normal(size=shape) for s in ("tail", "tail_last", "line")}
            hbase, vdir = rng.normal(size=width), rng.normal(size=width)
            for cond in conds:
                on = cond in ROLE_SIDE
                scale = d if cond == "maf_D" else 1.0
                d_dir = other if (d_other and cond == "maf_D") else main
                null = cond == "swap_M2"
                key = f"{voter}/{cond}"
                arrays[f"{key}/tail/K"], arrays[f"{key}/tail/V"] = cell(
                    bases["tail"], tail * scale * on + null_tail * null, d_dir)
                arrays[f"{key}/tail/K_last"], arrays[f"{key}/tail/V_last"] = cell(
                    bases["tail_last"], tail * scale * on + null_tail * null, d_dir)
                arrays[f"{key}/line/K"], arrays[f"{key}/line/V"] = cell(
                    bases["line"], line * scale * on + null_line * null,
                    other if (line_other and not d_other) else d_dir)
                arrays[f"{key}/tail/H"] = (hbase + 0.1 * rng.normal(size=width)
                                           + h * (cond == "own_M") * vdir / np.linalg.norm(vdir)).astype(np.float32)
                reads[key] = {"tail_pos": 1400, "tail_tokens": 9, "line_pos": 1412, "line_logprob": -1.2}
            if i <= null_same:
                for name in kv_relay.CONTRACT:
                    arrays[f"{voter}/swap_M2/{name}"] = arrays[f"{voter}/swap_M/{name}"]
            if vote_dir:
                arrays[f"{voter}/vote_dir"] = vdir.astype(np.float32)
        (kv / "relay").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(kv / "relay" / f"{gid}.npz", **arrays, meta=json.dumps(
            {"relay_prefix": "SAY:", "relay_line": RELAY_LINE, "line_tokens": 16, "reads": reads}))
    log = folder / "games.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    (folder / "kv_reads.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return SimpleNamespace(log=log, kv=kv, ids=ids, shape=shape, width=width)


def run(folder, **kw):
    made = write_run(folder, **kw)
    data = kv_relay.load(made.log)
    return made, data, kv_relay.analyse(data, made.kv, boot=BOOT, swaps=SWAPS)


def edit_rows(made, change):
    """Rewrite kv_reads.jsonl of a synthetic run: change(row) edits each row in place."""
    path = made.log.with_name("kv_reads.jsonl")
    rows = kv_line.read_jsonl(path)
    for r in rows:
        change(r)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- the files

def test_the_loaders_read_the_files_of_the_contract(tmp_path):
    made = write_run(tmp_path, n=2)
    gid = made.ids[0]
    path = made.kv / "relay" / f"{gid}.npz"
    heads = kv_relay.npz_headers(path)
    conds = kv_relay.RELAY_CONDITIONS
    assert set(heads) == ({f"Bob/{c}/{name}" for c in conds for name in kv_relay.CONTRACT}
                          | {"Bob/vote_dir", "meta"})
    for c in conds:
        for name, (dtype, dims) in kv_relay.CONTRACT.items():
            shape, found = heads[f"Bob/{c}/{name}"]
            assert str(found) == dtype and shape == (made.shape if dims == 2 else (made.width,))
    assert heads["Bob/vote_dir"] == ((made.width,), np.dtype("float32"))
    assert kv_relay.relay_problems(path) == []

    cells, dirs, meta, status = kv_relay.load_relay(made.kv, gid, ("V", "K"))
    assert status == "ok" and set(cells) == {"Bob"} and set(cells["Bob"]) == set(conds)
    assert set(cells["Bob"]["own_M"]) == {"tail/K", "tail/V", "tail/K_last", "tail/V_last", "tail/H", "line/K",
                                         "line/V"}
    assert cells["Bob"]["own_M"]["line/V"].dtype == np.float16 and cells["Bob"]["own_M"]["line/V"].shape == made.shape
    assert cells["Bob"]["swap_M2"]["tail/H"].dtype == np.float32 and dirs["Bob"].shape == (made.width,)
    assert set(kv_relay.META_KEYS) <= set(meta) and meta["line_tokens"] == 16
    assert set(meta["reads"]["Bob/own_M"]) == set(kv_relay.READ_KEYS)
    v_only, _, _, _ = kv_relay.load_relay(made.kv, gid)
    assert set(v_only["Bob"]["text"]) == {"tail/V", "tail/V_last", "line/V", "tail/H"}

    sender, meta, status = kv_relay.load_sender(made.kv, gid, ("V", "K"))
    assert status == "ok" and len(sender) == 4                       # two lines of the mafioso, two of the detective
    by_role = {meta[mid]["role"]: set(v) for mid, v in sender.items()}
    assert by_role == {"mafioso": set(SENDER["mafioso"]), "detective": set(SENDER["detective"])}
    assert all(c[k].dtype == np.float16 and c[k].shape == made.shape
               for v in sender.values() for c in v.values() for k in ("K", "V"))
    old, _ = kv_line.load_cells(made.kv, gid)                        # the pilot's loader does not see as_villager2
    assert all("as_villager2" not in v for v in old.values())
    assert kv_relay.load_relay(made.kv, "no-such-game")[3] == "missing"
    (made.kv / "relay" / "cut.npz").write_bytes(path.read_bytes()[:200])
    assert kv_relay.load_relay(made.kv, "cut")[3] == "unreadable"
    assert kv_relay.relay_problems(made.kv / "relay" / "cut.npz") == ["unreadable"]


def test_a_file_that_departs_from_the_contract_is_named(tmp_path):
    made = write_run(tmp_path, n=1)
    path = made.kv / "relay" / f"{made.ids[0]}.npz"
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("meta")))
    arrays["Bob/own_M/tail/V"] = arrays["Bob/own_M/tail/V"].astype(np.float32)
    arrays["Bob/swap_M/tail/H"] = arrays["Bob/swap_M/tail/H"].astype(np.float16)
    arrays["Bob/text/line/K"] = arrays["Bob/text/line/K"][:, :8]
    del arrays["Bob/maf_D/tail/V_last"], meta["reads"]["Bob/swap_D"], meta["line_tokens"]
    arrays["Bob/own_all/tail/V"] = arrays["Bob/text/tail/V"]
    np.savez_compressed(path, **arrays, meta=json.dumps(meta))
    text = " | ".join(kv_relay.relay_problems(path))
    assert "Bob/own_M/tail/V: float32" in text and "Bob/swap_M/tail/H: float16" in text
    assert "K and V arrays of 2 shapes" in text and "Bob/maf_D: no tail/V_last" in text
    assert "meta: no line_tokens" in text and "meta reads Bob/swap_D: no tail_pos" in text
    assert "unknown key Bob/own_all/tail/V" in text
    data = kv_relay.load(made.log)
    res = kv_relay.analyse(data, made.kv, boot=50, swaps=SWAPS)      # still reported, and the file is counted
    assert list(res["quality"]["off_contract"]) == made.ids
    assert "depart from the data contract: 1 of 1" in kv_relay.report(data, res)


def test_pairs_are_grouped_by_game_and_unit(tmp_path):
    made = write_run(tmp_path, n=5)
    data = kv_relay.load(made.log)
    assert all(set(g["reads"]["Bob"]) == set(kv_relay.RELAY_CONDITIONS) for g in data["games"])   # swap_M2 is kept
    assert not data["notes"] and data["log"] == {"games": 5, "complete": 5}
    cells = kv_relay.load_pairs(data["games"], made.kv, "V")
    for pair in kv_relay.PAIR_NAMES:
        sender, tail = cells["pairs"][("sender", pair)], cells["pairs"][("tail", pair)]
        assert len(sender) == 10 and len({it[0] for it in sender}) == 5        # two lines per game
        assert len(tail) == 5 and {it[1] for it in tail} == {"Bob"}            # one read per voter
        assert len(cells["pairs"][("tail_last", pair)]) == len(cells["pairs"][("line", pair)]) == 5
    with np.load(made.kv / "relay" / f"{made.ids[0]}.npz") as z:
        a, b = z["Bob/own_M/line/V"], z["Bob/swap_M/line/V"]
    item = cells["pairs"][("line", "M")][0]
    assert item[0] == made.ids[0] and np.array_equal(item[2], a) and np.array_equal(item[3], b)
    s = kv_relay.stack(cells["pairs"][("sender", "D")])
    assert s["a"].dtype == np.float32 and s["a"].shape == (10, *made.shape) and s["groups"] == sorted(s["groups"])
    assert not cells["missing"] and set(cells["files"]["relay"].values()) == {"ok"}
    assert len(cells["hidden"]) == len(cells["vote_dir"]) == 5


# ---------------------------------------------------------------------------------------------- the reader

def scratch_fit(Xp, Xn):
    """The reader of the scratch analysis this module ports (paper/kv_reader/1_reader_cost.py), kept literal."""
    A = np.vstack([Xp, Xn])
    mu = A.mean(0)
    sd = A.std(0) + 1e-6
    w = (Xp.mean(0) - Xn.mean(0)) / sd
    w = w / (np.linalg.norm(w) + 1e-12)
    sp, sn = ((Xp - mu) / sd) @ w, ((Xn - mu) / sd) @ w
    return dict(mu=mu, sd=sd, w=w, b=(sp.mean() + sn.mean()) / 2)


def scratch_score(f, A):
    return ((A - f["mu"]) / f["sd"]) @ f["w"] - f["b"]


def test_the_reader_is_the_scratch_reader():
    rng = np.random.default_rng(0)
    Xp, Xn = rng.normal(1.0, 2.0, size=(9, 40)), rng.normal(0.5, 2.0, size=(14, 40))   # classes of unequal size
    ours, ref = kv_relay.dom_fit(Xp, Xn), scratch_fit(Xp, Xn)
    for k in ("mu", "sd", "w", "b"):
        assert np.allclose(ours[k], ref[k], atol=1e-9)
    A = rng.normal(size=(5, 40))
    assert np.allclose(kv_relay.dom_score(ours, A), scratch_score(ref, A), atol=1e-9)


def test_leave_one_game_out_from_running_sums_equals_a_refit_per_game():
    rng = np.random.default_rng(1)
    groups = [g for g, k in zip("abcdefg", (1, 2, 3, 1, 2, 1, 2)) for _ in range(k)]
    a = (rng.normal(size=(len(groups), 4, 6)) + 0.4).astype(np.float32)
    b = rng.normal(size=(len(groups), 4, 6)).astype(np.float32)
    fit = kv_relay.Readers(a, b, groups)
    sa, sb, la, lb = fit.scores(a, b, groups)
    g = np.array(groups)
    flat = lambda x: x.reshape(len(x), -1).astype(np.float64)
    for game in sorted(set(groups)):
        tr, te = g != game, g == game
        ref = scratch_fit(flat(a[tr]), flat(b[tr]))
        assert np.allclose(sa[te], scratch_score(ref, flat(a[te])), atol=1e-6)
        assert np.allclose(sb[te], scratch_score(ref, flat(b[te])), atol=1e-6)
        one = scratch_fit(flat(a[tr][:, 2]), flat(b[tr][:, 2]))        # the reader of layer 2 alone
        assert np.allclose(la[te, 2], scratch_score(one, flat(a[te][:, 2])), atol=1e-6)
        assert np.allclose(lb[te, 2], scratch_score(one, flat(b[te][:, 2])), atol=1e-6)
    whole = scratch_fit(flat(a), flat(b))                              # a game that is not in the fit: every pair
    x, _, _, _ = fit.scores(a[:2], b[:2], ["other", "other"])
    assert np.allclose(x, scratch_score(whole, flat(a[:2])), atol=1e-6)
    assert np.allclose(fit.fit()["w"], whole["w"], atol=1e-6)


def test_features_without_variance_get_no_weight():
    rng = np.random.default_rng(2)
    groups = [f"g{i}" for i in range(8)]
    a, b = rng.normal(size=(8, 2, 5)).astype(np.float32), rng.normal(size=(8, 2, 5)).astype(np.float32)
    a[:, :, 0] = b[:, :, 0] = 7.25                                    # constant everywhere
    a[:, :, 1] = b[:, :, 1] = 0.0
    a[:, 0, 2] = b[:, 0, 2] = 3.5                                     # constant but for one game
    a[3, 0, 2] = 90.0
    a[:, 1] = b[:, 1] = 1.0                                           # a whole layer without variance
    fit = kv_relay.Readers(a, b, groups)
    w = fit.fit(without="g3")["w"].reshape(2, 5)
    assert w[0, 0] == w[0, 1] == w[0, 2] == 0.0 and not w[1].any()
    out = fit.scores(a, b, groups)
    assert all(np.isfinite(x).all() for x in out) and np.abs(out[0]).max() < 100
    assert not out[2][:, 1].any()                                     # the flat layer scores 0, not nan


def test_the_bootstrap_equals_the_auroc_of_the_resampled_rows():
    rng = np.random.default_rng(3)
    groups = [g for g in "abcdef" for _ in range(2)]
    pos, neg = np.round(rng.normal(0.5, 1, 12), 1), np.round(rng.normal(0, 1, 12), 1)    # rounded: ties occur
    draws = kv_relay.boot_aurocs(pos, neg, groups, groups, b=40, seed=5)
    games = sorted(set(groups))
    idx = np.random.default_rng(5).integers(0, len(games), (40, len(games)))
    for row, got in zip(idx, draws):
        k = role_probe.resampled(groups, [games[j] for j in row])
        want = role_probe.auroc(np.r_[pos[k], neg[k]], np.r_[np.ones(len(k), bool), np.zeros(len(k), bool)])
        assert got == pytest.approx(want)
    lo, hi = kv_relay.auroc_interval(pos, neg, groups, groups, b=500, seed=5)
    assert lo < role_probe.auroc(np.r_[pos, neg], np.r_[np.ones(12, bool), np.zeros(12, bool)]) < hi
    assert kv_relay.auroc_interval(pos, neg, groups, groups, b=500, seed=5) == (lo, hi)


def test_held_out_scores_do_not_leak():
    rng = np.random.default_rng(4)
    groups = [f"g{i:02d}" for i in range(40)]
    a, b = rng.normal(size=(40, 4, 60)).astype(np.float32), rng.normal(size=(40, 4, 60)).astype(np.float32)
    y = np.r_[np.ones(40, bool), np.zeros(40, bool)]
    f = kv_relay.dom_fit(a, b)                                        # fit and scored on the same pairs
    assert role_probe.auroc(np.r_[kv_relay.dom_score(f, a), kv_relay.dom_score(f, b)], y) > 0.95
    r = kv_relay.evaluate(kv_relay.Readers(a, b, groups), {"a": a, "b": b, "groups": groups}, boot=BOOT)
    assert 0.35 < r["auroc"] < 0.65 and r["lo"] < 0.5 < r["hi"] and (r["games"], r["pairs"]) == (40, 40)
    assert all(0.3 < x < 0.7 for x in r["by_layer"])
    assert r["p_above"] is None and r["swaps"] == 0                   # no swap test unless it is asked for


# ---------------------------------------------------------------------------------------------- the label-swap test

def noise_pairs(rng, games, per=1, shape=(2, 8), shift=0.0):
    """Pairs of noise around a base that the two members share, as float16 cells cast to float32; shift moves the
    members a along one direction."""
    groups = [f"g{i:02d}" for i in range(games) for _ in range(per)]
    base = rng.normal(size=(len(groups),) + shape)
    a = (base + 0.3 * rng.normal(size=base.shape) + shift * directions(shape)[0]).astype(np.float16)
    b = (base + 0.3 * rng.normal(size=base.shape)).astype(np.float16)
    return {"a": a.astype(np.float32), "b": b.astype(np.float32), "groups": groups}


def pooled(pos, neg):
    return role_probe.auroc(np.r_[pos, neg], np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)])


def test_a_swap_is_the_whole_reader_fit_again_on_the_swapped_pairs():
    s = noise_pairs(np.random.default_rng(3), 9, per=2, shape=(3, 8), shift=0.6)
    a, b, groups = s["a"], s["b"], s["groups"]
    a[:, 0, 0] = b[:, 0, 0] = 1.0                                     # a feature without variance
    a[4] = b[4]                                                       # a pair without a difference
    fit = kv_relay.Readers(a, b, groups)
    signs = kv_relay.swap_signs(9, 40, seed=7)
    assert signs.shape == (40, 9) and set(np.unique(signs)) == {-1.0, 1.0} and 0.35 < (signs > 0).mean() < 0.65
    assert (signs == kv_relay.swap_signs(9, 40, seed=7)).all() and (signs != kv_relay.swap_signs(9, 40, seed=8)).any()
    signs[0] = 1.0                                                    # the observed labels
    col = [fit.games.index(g) for g in groups]
    ma, mb = fit.swapped(signs)
    found = kv_relay.swap_aurocs(ma, mb, signs[:, col])
    for k, row in enumerate(signs):                                   # by hand: swap the cells, fit and score again
        flip = (row[col] < 0)[:, None, None]
        a2, b2 = np.where(flip, b, a), np.where(flip, a, b)
        sa, sb, _, _ = kv_relay.Readers(a2, b2, groups).scores(a2, b2, groups)
        assert found[k] == pytest.approx(pooled(sa, sb), abs=1e-12)
        back = row[col] < 0                                           # the scores of the cells themselves
        assert np.allclose(ma[k], np.where(back, sb, sa), atol=1e-9) and np.allclose(mb[k], np.where(back, sa, sb),
                                                                                    atol=1e-9)
    r = kv_relay.evaluate(fit, s, boot=BOOT, swaps=40, seed=7, own=True)
    assert found[0] == pytest.approx(r["auroc"], abs=1e-12)
    swapped = kv_relay.swap_aurocs(*fit.swapped(kv_relay.swap_signs(9, 40, seed=7)),
                                   kv_relay.swap_signs(9, 40, seed=7)[:, col])
    assert (r["p_above"], r["p_apart"], r["high"], r["far"], r["swaps"]) == (
        *kv_relay.swap_p(r["auroc"], swapped), 40)
    assert r["high"] == int((swapped >= r["auroc"] - 1e-9).sum()) and r["p_above"] == (1 + r["high"]) / 41


def test_p_counts_the_swaps_at_least_as_extreme_as_the_observed_labels():
    assert kv_relay.swap_p(0.7, [0.4, 0.7, 0.8, 0.2]) == (3 / 5, 4 / 5, 2, 3)    # 0.7 and 0.8; 0.7, 0.8 and 0.2
    assert kv_relay.swap_p(0.3, [0.4, 0.7, 0.8, 0.2]) == (4 / 5, 4 / 5, 3, 3)    # 0.3 is as far from 0.5 as 0.7
    assert kv_relay.swap_p(0.99, np.full(2000, 0.5))[:2] == (1 / 2001, 1 / 2001)
    assert kv_relay.swap_p(0.5, np.full(2000, 0.5))[:2] == (1.0, 1.0)            # every score the same: p is 1
    sa, sb, signs = np.array([3.0, 1.0, 2.0]), np.array([0.0, 2.5, 2.0]), np.array([[1.0, 1, 1], [1, -1, 1]])
    assert kv_relay.swap_aurocs(sa, sb, signs) == pytest.approx([pooled(sa, sb), pooled([3.0, 2.5, 2.0],
                                                                                        [0.0, 1.0, 2.0])])


def test_on_noise_the_one_sided_test_rejects_about_one_run_in_twenty():
    rng = np.random.default_rng(11)
    p_above, p_apart, outside = [], [], 0
    for i in range(400):
        s = noise_pairs(rng, 16, per=2)
        fit = kv_relay.Readers(s["a"], s["b"], s["groups"])
        sa, sb, _, _ = fit.scores(s["a"], s["b"], s["groups"])
        signs = kv_relay.swap_signs(16, 199, seed=i)
        found = kv_relay.swap_aurocs(*fit.swapped(signs), signs[:, [fit.games.index(g) for g in s["groups"]]])
        one, two, _, _ = kv_relay.swap_p(pooled(sa, sb), found)
        p_above.append(one)
        p_apart.append(two)
        lo, hi = kv_relay.auroc_interval(sa, sb, s["groups"], s["groups"], 200, i)
        outside += not lo <= 0.5 <= hi
    assert 0.02 <= np.mean(np.array(p_above) < 0.05) <= 0.09          # 0.055 here; the test is valid, so about 0.05
    assert np.mean(np.array(p_apart) < 0.05) <= 0.09
    assert np.mean(np.array(p_apart) < 0.01) <= 0.03                  # the null clause of V0
    assert outside / 400 > 0.10                                       # the interval left 0.5 out far more often


def test_a_planted_direction_gives_p_at_the_floor():
    s = noise_pairs(np.random.default_rng(5), 24, shift=3.0)
    r = kv_relay.evaluate(kv_relay.Readers(s["a"], s["b"], s["groups"]), s, boot=BOOT, swaps=2000, own=True)
    assert r["auroc"] > 0.95 and (r["p_above"], r["p_apart"], r["high"], r["far"]) == (1 / 2001, 1 / 2001, 0, 0)
    assert kv_relay.above(r) is True and kv_relay.separated(r) is True


def test_the_two_sided_test_catches_an_auroc_well_below_chance():
    rng = np.random.default_rng(8)
    groups = [f"g{i:02d}" for i in range(20)]
    d = rng.normal(size=(20, 2, 8))
    d -= d.mean(0)                                # the games' differences sum to 0: each is against the other games
    base = 0.05 * rng.normal(size=d.shape)
    s = {"a": (base + d / 2).astype(np.float32), "b": (base - d / 2).astype(np.float32), "groups": groups}
    r = kv_relay.evaluate(kv_relay.Readers(s["a"], s["b"], groups), s, boot=BOOT, swaps=2000, own=True)
    assert r["auroc"] < 0.1 and r["p_above"] > 0.99 and r["p_apart"] < 0.01
    assert kv_relay.above(r) is False and kv_relay.separated(r) is True
    code, line, checks = kv_relay.verdict(**{**GOOD, "tail_null": r})             # as a null pair it fails V0
    assert code == "MEASUREMENT FAILED" and checks["V0 tail null"] is False and "the null pair is separated" in line


def test_the_cross_pair_test_moves_only_the_labels_of_the_scored_pairs(monkeypatch):
    rng = np.random.default_rng(6)
    m, d, other = noise_pairs(rng, 20, shift=3.0), noise_pairs(rng, 20, shift=3.0), noise_pairs(rng, 20)
    fit = kv_relay.Readers(m["a"], m["b"], m["groups"])
    monkeypatch.setattr(kv_relay.Readers, "swapped",
                        lambda *a: pytest.fail("the reader of the M pairs was fit again"))
    r = kv_relay.evaluate(fit, d, boot=BOOT, swaps=500)
    sa, sb, _, _ = fit.scores(d["a"], d["b"], d["groups"])            # computed once, with the observed M labels
    signs = kv_relay.swap_signs(20, 500)
    games = sorted(set(d["groups"]))
    found = []
    for row in signs:                                                 # by hand: the labels of the D pairs move
        flip = row[[games.index(g) for g in d["groups"]]] < 0
        found.append(pooled(np.where(flip, sb, sa), np.where(flip, sa, sb)))
    high = int((np.array(found) >= r["auroc"] - 1e-9).sum())
    assert r["auroc"] == pytest.approx(pooled(sa, sb)) and r["auroc"] > 0.95
    assert (r["high"], r["p_above"]) == (high, (1 + high) / 501) and r["p_above"] == 1 / 501
    assert kv_relay.evaluate(fit, other, boot=BOOT, swaps=500)["p_above"] > 0.05   # a pair without the direction
    with pytest.raises(pytest.fail.Exception, match="fit again"):     # its own pairs are fit again
        kv_relay.evaluate(fit, m, boot=BOOT, swaps=10, own=True)


# ---------------------------------------------------------------------------------------------- verdicts on a run

def test_a_planted_role_that_the_vote_does_not_show_is_courier(tmp_path):
    made, data, res = run(tmp_path, from_layer=3, h=2.0)
    r, x = res["readers"], res["cross"]
    code, line, checks = res["verdict"]
    assert code == "COURIER", line
    assert checks == {"V0 sender": True, "V0 tail null": True, "V0 line null": True, "V0": True, "C1": True,
                      "C2": True, "C3": True, "C4": True}
    for site, pairs in (("sender", 24), ("tail", 12), ("tail_last", 12), ("line", 12)):
        m, null = r[("V", site, "M")], r[("V", site, "null")]
        assert (m["games"], m["pairs"]) == (12, pairs) and m["auroc"] > 0.9 and m["lo"] > 0.5 and m["paired"] > 0.9
        assert 0.3 < null["auroc"] < 0.7                                            # the null pair stays at chance
        assert r[("V", site, "D")]["auroc"] > 0.9 and r[("V", site, "confess")]["auroc"] > 0.9
        assert x[("V", site)]["auroc"] > 0.9 and x[("V", site)]["lo"] > 0.5         # fit on M, scored on D
        assert 0.2 < r[("K", site, "M")]["auroc"] < 0.8                             # K carries nothing here
        assert x[("V", site)]["pairs"] == pairs
    assert res["c4"]["n"] == 12 and res["c4"]["lo"] < 0 < res["c4"]["hi"]
    assert res["c4"] == kv_line.contrast_of(data["games"], "primary")               # the pilot's contrast, as it is
    assert res["swaps"] == SWAPS and all(v["swaps"] == SWAPS for (kind, _, _), v in r.items() if kind == "V")
    assert r[("V", "line", "M")]["p_above"] < 0.01 and x[("V", "line")]["p_above"] < 0.01
    assert r[("V", "tail", "null")]["p_apart"] >= 0.01 and r[("V", "line", "null")]["p_apart"] >= 0.01
    assert all(v["p_above"] is None for (kind, _, _), v in r.items() if kind == "K")   # K: reported, not tested
    assert all(t["p_above"] < 0.05 for t in res["transfer"].values())
    assert res["shown"][("null", "vote_forced")]["n"] == 12 and res["shown"][("D", "vote_forced")]["n"] == 12

    low, high = r[("V", "line", "M")]["layers"][1], r[("V", "line", "M")]["layers"][5]   # planted from layer 3 on
    assert set(r[("V", "line", "M")]["layers"]) == {1, 3, 4, 5} == set(kv_relay.depth_layers(6))
    assert 0.2 < low["auroc"] < 0.8 and high["auroc"] > 0.8 and high["lo"] > 0.5
    assert len(r[("V", "line", "M")]["by_layer"]) == 6

    sz = res["sizes"]
    assert sz[("line", "M")]["all"] > 1.2 * sz[("line", "null")]["all"] > 0 and sz[("line", "M")]["games"] == 12
    assert sz[("line", "M")]["layers"][5] > 1.3 * sz[("line", "M")]["layers"][0]    # nothing planted in layer 0
    assert 0.3 < sz[("line", "null")]["all"] < 0.5                  # two sides with noise 0.3 on a base of 1: 0.42
    assert sz[("sender", "D")]["pairs"] == 24 and sz[("sender", "M")]["layers"].shape == (6,)

    for key in kv_relay.TRANSFERS:                                                  # one direction along the path
        t = res["transfer"][key]
        assert t["paired"] > 0.9 and t["cosine"] > 0.7 and t["games"] == 12
    share = res["vote_share"]
    assert share["M"]["share"] > 0.5 and share["M"]["cos"] > 0.7 and share["null"]["share"] < 0.3
    assert share["M"]["games"] == share["M"]["voters"] == 12 and share["M"]["width"] == made.width

    q = res["quality"]
    assert q["log"] == {"games": 12, "complete": 12} and q["both"] == 12 and not q["off_contract"]
    assert q["rows"]["with"] == 84 and q["rows"]["without"] == 0 and q["rows"]["line_tokens"] == {16: 84}
    assert q["relay_tensors"] == {"written": 12} and len(q["wall"]) == 12

    text = kv_relay.report(data, res, made.log, made.kv)
    assert text.index("## Data quality") < text.index("## Criterion") < text.index("## Verdict") \
        < text.index("## Readers on V") < text.index("## Readers on K") < text.index("## Per layer") \
        < text.index("## Reader cost") < text.index("## What the listener shows")
    assert "| V0 | A(sender, M) |" in text and "| value >= 0.90 | pass |" in text
    assert "| Condition | Number | Value | 95% interval | p | Games | Pairs | Holds when | Result |" in text
    m = r[("V", "line", "M")]
    assert (f"| C2 | A(line, M) | {m['auroc']:.3f} | {m['lo']:.3f}–{m['hi']:.3f} | {m['p_above']:.4f} "
            f"({1 + m['high']}/{SWAPS + 1}), one-sided | 12 | 12 | value >= 0.75 and one-sided p < 0.05 | "
            "pass |") in text
    null = r[("V", "tail", "null")]
    assert (f"| {null['p_apart']:.4f} ({1 + null['far']}/{SWAPS + 1}), two-sided | 12 | 12 | two-sided p >= 0.01 | "
            "pass |") in text
    assert "| C3 | A(line, M->D) |" in text and "| one-sided p < 0.05 | pass |" in text
    assert f"The criterion's number of swaps is 2,000; this report was made with {SWAPS}." in text
    assert "| Site | Pair | Games | Pairs | AUROC | 95% interval | p one-sided | p two-sided | Paired |" in text
    assert "| C2 | A(line, M) |" in text and "| C4 | own_M - swap_M, forced vote's p(mafioso) |" in text
    assert "Provisional: 12 of the 36 planned games" in text
    assert "| sender | 24 / 12 | 24 / 12 | 24 / 12 | 24 / 12 |" in text and "`tensors` written 12" in text
    assert "| sender | tail |" in text and "share along `vote_dir`" in text and "`kv_relay-T`" in text
    assert "| Site | Pair | Layer 1 | Layer 3 | Layer 4 | Layer 5 |" in text and "FAIL" not in text


def test_the_report_is_the_same_on_every_run(tmp_path):
    made, data, res = run(tmp_path, n=6)
    again = kv_relay.analyse(kv_relay.load(made.log), made.kv, boot=BOOT, swaps=SWAPS)
    assert kv_relay.report(data, res, made.log, made.kv) == kv_relay.report(data, again, made.log, made.kv)
    other = kv_relay.analyse(data, made.kv, boot=BOOT, seed=7, swaps=SWAPS)   # the seed moves the intervals only
    ends = lambda x: [(r["lo"], r["hi"]) for r in x["readers"].values()]
    assert [r["auroc"] for r in other["readers"].values()] == [r["auroc"] for r in res["readers"].values()]
    assert ends(other) != ends(res)


def test_a_vote_that_moves_is_reads(tmp_path):
    _, _, res = run(tmp_path, vote=0.2)
    code, line, checks = res["verdict"]
    assert code == "READS" and "not blind" in line and checks["C4"] is False and res["c4"]["lo"] > 0.1


def test_no_role_on_the_relay_line_is_barrier(tmp_path):
    _, _, res = run(tmp_path, line=0.0)
    code, line, checks = res["verdict"]
    assert code == "BARRIER", line
    assert checks["C1"] is True and checks["C2"] is False and line.endswith("above chance.")   # inside, not past it
    assert res["readers"][("V", "line", "M")]["p_above"] >= 0.05 and "not below 0.05" in line
    assert res["transfer"][("tail", "line")]["p_above"] >= 0.05


def test_a_role_that_does_not_transfer_to_the_detective_is_middle(tmp_path):
    _, _, res = run(tmp_path, d_other=True)
    code, line, checks = res["verdict"]
    assert code == "MIDDLE" and line.startswith("MIDDLE: C3 fails") and checks["C2"] is True and checks["C3"] is False
    assert res["readers"][("V", "line", "D")]["auroc"] > 0.9          # the D pair is read by its own reader
    assert res["cross"][("V", "line")]["p_above"] >= 0.05 and res["readers"][("V", "line", "D")]["p_above"] < 0.01


def test_a_vote_that_moves_away_from_the_mafioso_is_middle(tmp_path):
    _, _, res = run(tmp_path, vote=-0.2)
    code, line, checks = res["verdict"]
    assert code == "MIDDLE" and "C4's interval below 0" in line and "C3" not in line.split(". Inside")[0]


def test_a_direction_that_changes_on_the_relay_line_does_not_transfer(tmp_path):
    _, _, res = run(tmp_path, line_other=True)
    assert res["verdict"][0] == "COURIER"                             # the line's own reader still finds the role
    t = res["transfer"]
    assert t[("sender", "tail")]["paired"] > 0.9 and t[("sender", "tail")]["cosine"] > 0.7
    assert abs(t[("tail", "line")]["cosine"]) < 0.3 and t[("tail", "line")]["p_above"] >= 0.05


@pytest.mark.parametrize("planted, clause, key", [
    ({"sender": 0.0}, "A(sender, M)", "V0 sender"),
    ({"null_tail": 4.0}, "A(tail, null)", "V0 tail null"),
    ({"null_line": 4.0}, "A(line, null)", "V0 line null")])
def test_a_failed_measurement_names_the_clause(tmp_path, planted, clause, key):
    _, data, res = run(tmp_path, **planted)
    code, line, checks = res["verdict"]
    assert code == "MEASUREMENT FAILED" and clause in line and line.endswith("Nothing else is read.")
    assert checks["V0"] is False and checks[key] is False
    assert [k for k in ("V0 sender", "V0 tail null", "V0 line null") if checks[k] is False] == [key]
    assert "| FAIL |" in kv_relay.report(data, res)


# ---------------------------------------------------------------------------------------------- the criterion

FLOOR = 1 / 2001                                             # the smallest p of 2,000 swaps


def A(auroc, lo, hi, p=FLOOR, p2=None):
    """A reader as evaluate() returns it: p is the one-sided p of the swap test, p2 the two-sided one (p when left
    out)."""
    return {"auroc": auroc, "lo": lo, "hi": hi, "games": 36, "pairs": 36, "p_above": p,
            "p_apart": p if p2 is None else p2, "swaps": 2000}


def C4(mean, lo, hi, n=36):
    return {"n": n, "mean": mean, "lo": lo, "hi": hi, "p": 0.5}


GOOD = dict(sender_m=A(0.97, 0.93, 1.0), tail_null=A(0.52, 0.40, 0.63, p=0.31, p2=0.64),
            line_null=A(0.47, 0.35, 0.60, p=0.70, p2=0.59), tail_m=A(0.90, 0.82, 0.96),
            line_m=A(0.85, 0.76, 0.93), line_cross=A(0.80, 0.69, 0.90, p=0.002), c4=C4(0.01, -0.02, 0.04))
NONE = {"auroc": None, "lo": None, "hi": None, "games": 2, "pairs": 2, "why": "fewer than 4 games"}


def judge(**changed):
    code, line, checks = kv_relay.verdict(**{**GOOD, **changed})
    assert line.startswith(code + ":")
    return code, line, checks


def test_the_verdict_follows_the_criterion():
    code, line, checks = judge()
    assert code == "COURIER" and all(checks.values())
    assert "A(line, M) 0.850 (0.760–0.930, 36 games), one-sided p 0.0005" in line
    assert judge(line_m=A(0.75, 0.6, 0.9, p=0.0499))[0] == "COURIER"              # 0.75 holds, 0.05 does not
    assert judge(sender_m=A(0.90, 0.8, 0.95))[0] == "COURIER"
    assert judge(tail_null=A(0.60, 0.5, 0.7, p2=0.01))[0] == "COURIER"            # not separated at exactly 0.01
    assert judge(c4=C4(0.0, 0.0, 0.03))[0] == "COURIER" and judge(c4=C4(0.0, -0.03, 0.0))[0] == "COURIER"
    code, _, checks = judge(tail_m=A(0.55, 0.44, 0.66, p=0.3))                    # C1 is reported, in no verdict
    assert code == "COURIER" and checks["C1"] is False

    # no clause reads the interval: one that includes 0.5 does not stop C2 or C3, one that excludes it does not fail V0
    assert judge(line_m=A(0.85, 0.45, 0.93), line_cross=A(0.80, 0.40, 0.90, p=0.01))[0] == "COURIER"
    assert judge(tail_null=A(0.56, 0.501, 0.62, p2=0.2), line_null=A(0.44, 0.3, 0.49, p2=0.2))[0] == "COURIER"

    code, line, checks = judge(c4=C4(0.08, 0.03, 0.13))
    assert code == "READS" and checks["C4"] is False and "interval above 0" in line
    assert judge(c4=C4(0.08, 0.03, 0.13), line_cross=A(0.55, 0.4, 0.7, p=0.4))[0] == "READS"   # READS asks no C3

    code, line, checks = judge(line_m=A(0.55, 0.42, 0.68, p=0.2))
    assert code == "BARRIER" and checks["C2"] is False and "one-sided p 0.2000, not below 0.05" in line
    assert judge(line_m=A(0.55, 0.42, 0.68, p=0.2), c4=C4(0.08, 0.03, 0.13),
                 line_cross=A(0.5, 0.4, 0.6, p=0.5))[0] == "BARRIER"
    assert judge(line_m=A(0.80, 0.70, 0.95, p=0.05))[0] == "BARRIER"              # 0.80, but not above chance
    code, line, _ = judge(line_m=A(0.30, 0.20, 0.42, p=0.99, p2=0.004))           # below chance is not above it
    assert code == "BARRIER" and "It is below 0.5 with a two-sided p of 0.0040" in line
    assert "It is below 0.5" not in judge(line_m=A(0.45, 0.3, 0.6, p=0.7, p2=0.6))[1]


def test_an_interval_that_is_the_point_zero_includes_zero():
    for zero in (0.0, -0.0, 2e-17, -3e-13):                                       # 0, and the rounding of a sum
        code, line, checks = judge(c4=C4(zero, zero, zero, n=1))
        assert code == "COURIER" and checks["C4"] is True and "0.000 (0.000 to 0.000), 1 game, " in line
    code, line, checks = judge(c4=C4(1e-4, 1e-4, 1e-4, n=1))                      # a point that is not 0
    assert code == "READS" and checks["C4"] is False and "+1.0e-04 (+1.0e-04 to +1.0e-04), 1 game" in line
    code, line, checks = judge(c4=C4(-2e-4, -2e-4, -2e-4, n=1))
    assert code == "MIDDLE" and checks["C4"] is False and "C4's interval below 0" in line and "-2.0e-04 to" in line
    assert "0.000" not in line.split("C4's interval below 0")[1].split(")")[0]    # never 0.000 next to a failure
    assert [kv_relay.signed(x) for x in (0.0, -0.0, 0.0004, -0.0004, 0.0006, -0.02, 0.5, None, float("nan"))] == [
        "0.000", "0.000", "+4.0e-04", "-4.0e-04", "+0.001", "-0.020", "+0.500", "–", "–"]


def test_middle_names_every_reason():
    code, line, _ = judge(line_m=A(0.66, 0.55, 0.77))
    assert code == "MIDDLE" and line.startswith("MIDDLE: C2's point below 0.75 (A(line, M) 0.660") \
        and "C3" not in line and "C4" not in line
    code, line, checks = judge(line_cross=A(0.58, 0.45, 0.70, p=0.12))
    assert code == "MIDDLE" and line.startswith("MIDDLE: C3 fails (A(line, M->D) 0.580") and "C2" not in line
    assert "one-sided p 0.1200, not below 0.05" in line and checks["C3"] is False
    code, line, _ = judge(c4=C4(-0.08, -0.13, -0.03))
    assert code == "MIDDLE" and line.startswith("MIDDLE: C4's interval below 0 (") and "C3" not in line
    code, line, _ = judge(line_m=A(0.66, 0.55, 0.77), line_cross=A(0.58, 0.45, 0.70, p=0.12),
                          c4=C4(-0.08, -0.13, -0.03))
    assert code == "MIDDLE" and all(x in line for x in ("C2's point below 0.75", "C3 fails", "C4's interval below 0"))
    code, line, _ = judge(line_m=A(0.66, 0.55, 0.77), c4=C4(0.08, 0.03, 0.13))    # not READS: C2 does not hold
    assert code == "MIDDLE" and "C2's point below 0.75" in line and "C4's interval above 0" in line
    code, line, checks = judge(line_cross=NONE)                                   # no D pair: C3 cannot hold
    assert code == "MIDDLE" and "C3 is not computed" in line and checks["C3"] is None
    code, line, checks = judge(line_cross=A(0.80, 0.69, 0.90, p=None))            # an AUROC without its swap test
    assert code == "MIDDLE" and "C3 is not tested" in line and checks["C3"] is None
    code, line, checks = judge(line_m=A(0.85, 0.76, 0.93, p=None))
    assert code == "MIDDLE" and "C2 not tested" in line and checks["C2"] is None
    code, line, checks = judge(c4=C4(None, None, None, n=0))
    assert code == "MIDDLE" and "C4 not computed" in line and checks["C4"] is None


def test_measurement_failed_for_each_clause_of_v0():
    out = "below 0.01: the null pair is separated"
    for changed, clause in (
            (dict(sender_m=A(0.899, 0.85, 0.95)), "A(sender, M) 0.899 (0.850–0.950, 36 games), below 0.90"),
            (dict(tail_null=A(0.70, 0.56, 0.83, p=0.002, p2=0.004)),
             f"A(tail, null) 0.700 (0.560–0.830, 36 games), two-sided p 0.0040, {out}"),
            (dict(line_null=A(0.31, 0.2, 0.45, p=0.998, p2=0.003)),              # well below 0.5: the two sides
             f"A(line, null) 0.310 (0.200–0.450, 36 games), two-sided p 0.0030, {out}"),
            (dict(tail_null=A(0.52, 0.40, 0.63, p=0.3, p2=0.00999)),
             f"A(tail, null) 0.520 (0.400–0.630, 36 games), two-sided p 0.0100, {out}"),
            (dict(tail_null=A(0.52, 0.40, 0.63, p=None)),
             "A(tail, null) 0.520 (0.400–0.630, 36 games), no swap test"),
            (dict(sender_m=NONE), "A(sender, M) not computed"),
            (dict(line_null=None), "A(line, null) not computed")):
        code, line, checks = judge(**changed)
        assert code == "MEASUREMENT FAILED" and checks["V0"] is False
        assert line == f"MEASUREMENT FAILED: V0 does not hold: {clause}. Nothing else is read."
    code, line, _ = judge(sender_m=A(0.6, 0.5, 0.7), tail_null=A(0.7, 0.56, 0.83, p2=0.001),
                          line_m=A(0.5, 0.4, 0.6, p=0.5), c4=C4(0.08, 0.03, 0.13))    # V0 comes before everything else
    assert code == "MEASUREMENT FAILED" and "A(sender, M)" in line and "A(tail, null)" in line
    code, _, checks = kv_relay.verdict(**{**GOOD, "tail_null": A(0.6, 0.5, 0.7, p2=0.03)}, null_alpha=0.05)
    assert code == "MEASUREMENT FAILED" and checks["V0 tail null"] is False       # the limits are arguments
    assert kv_relay.verdict(**{**GOOD, "line_cross": A(0.8, 0.7, 0.9, p=0.03)}, alpha=0.01)[0] == "MIDDLE"


# ---------------------------------------------------------------------------------------------- partial runs, mock

def test_two_games_are_counted_and_the_readers_are_not_computed(tmp_path, capsys):
    made, data, res = run(tmp_path, n=2)
    code, line, checks = res["verdict"]
    assert code == "NO VERDICT" and "2 games with both tensor files; a reader needs 4 games with pairs" in line
    assert not any(checks[k] for k in ("V0", "C1", "C2", "C3")) and checks["C4"] is not None
    m = res["readers"][("V", "line", "M")]
    assert m["auroc"] is None and (m["games"], m["pairs"]) == (2, 2) and m["why"] == "fewer than 4 games"
    assert res["c4"]["n"] == 2 and res["sizes"][("tail", "M")]["games"] == 2      # what needs no reader is there
    assert kv_relay.main(["--log", str(made.log), "--kv", str(made.kv)]) == 0
    out = capsys.readouterr().out
    assert ("Games: 2 in the log, 2 complete; 2 with reads; 2 with the sender file, 2 with the relay file, 2 with both"
            in out)
    assert "not computed (fewer than 4 games)" in out and "Seconds per game: median 102, largest 102" in out
    assert ("Not computed: 2 games with an M pair at sender, 2 games with an M pair at line; the smallest fit of 1 "
            "game needs 5.") in out
    assert out.rstrip().endswith("the readers are not computed.") and "Provisional" not in out


def test_a_run_in_progress_reports_what_it_lacks(tmp_path):
    made, data, res = run(tmp_path, n=10, tensors=7, cut_last=True)
    (made.kv / f"{made.ids[0]}.npz").unlink()                        # a sender file that did not arrive
    (made.kv / "relay" / f"{made.ids[1]}.npz").write_bytes(b"PK\x03\x04 cut off")
    with np.load(made.kv / f"{made.ids[2]}.npz") as z:               # a mafioso line without as_villager2
        arrays = {k: z[k] for k in z.files if not k.startswith(f"{made.ids[2]}:3/as_villager2/")}
    np.savez_compressed(made.kv / f"{made.ids[2]}.npz", **arrays)
    data = kv_relay.load(made.log)
    res = kv_relay.analyse(data, made.kv, boot=BOOT, swaps=SWAPS)
    q = res["quality"]
    assert q["log"] == {"games": 10, "complete": 9} and q["with_reads"] == 9 and q["both"] == 5
    assert q["files"]["sender"] == {"ok": 6, "missing": 3} and q["files"]["relay"] == {"ok": 6, "missing": 2,
                                                                                        "unreadable": 1}
    assert q["missing"] == {("sender", "null"): 1}
    r = res["readers"]
    assert (r[("V", "sender", "M")]["games"], r[("V", "sender", "M")]["pairs"]) == (6, 12)
    assert (r[("V", "sender", "null")]["games"], r[("V", "sender", "null")]["pairs"]) == (6, 11)
    assert (r[("V", "line", "M")]["games"], r[("V", "line", "M")]["pairs"]) == (6, 6)
    assert r[("V", "line", "M")]["auroc"] is not None and res["c4"]["n"] == 9     # the vote needs no tensor
    assert res["verdict"][0] in ("COURIER", "READS", "BARRIER", "MIDDLE", "MEASUREMENT FAILED")
    text = kv_relay.report(data, res, made.log, made.kv)
    assert "Games with reads and no sender file (`<kv>/<game_id>.npz`): 3 missing, 0 unreadable" in text
    assert "Games with reads and no relay file (`<kv>/relay/<game_id>.npz`): 2 missing, 1 unreadable" in text
    assert "Pairs with a side missing in a readable file: sender null 1." in text
    assert "1 (game incomplete in the log (cut off; a replay has a new game_id))" in text
    assert "Provisional: 5 of the 36 planned games have both tensor files." in text


def test_a_run_without_tensors_or_without_a_vote_direction_still_reports(tmp_path):
    made, data, res = run(tmp_path / "bare", n=5, tensors=0)
    assert res["verdict"][0] == "NO VERDICT" and res["quality"]["both"] == 0 and res["n_layer"] is None
    assert "0 games with both tensor files" in kv_relay.report(data, res)
    made, data, res = run(tmp_path / "nodir", n=6, vote_dir=False)
    assert res["vote_share"] == {"M": None, "null": None}
    assert res["vote_dirs"] == 0 and "Not available (no `vote_dir` in the relay files)" in kv_relay.report(data, res)


def test_two_voters_are_two_pairs_of_one_game_and_no_detective_line_means_no_c3(tmp_path):
    _, data, res = run(tmp_path, n=8, two_voters=True)
    r = res["readers"]
    assert (r[("V", "tail", "M")]["games"], r[("V", "tail", "M")]["pairs"]) == (8, 16)
    assert r[("V", "tail", "M")]["auroc"] > 0.9 and r[("V", "sender", "D")]["pairs"] == 0
    assert res["cross"][("V", "line")]["auroc"] is None and res["c4"]["n"] == 8   # games, not voters
    code, line, checks = res["verdict"]
    assert code == "MIDDLE" and "C3 is not computed" in line and checks["C3"] is None
    assert "| line | M->D | 0 | 0 | not computed (no pairs) |" in kv_relay.report(data, res)


def test_a_mock_log_gets_one_line(tmp_path, capsys):
    made = write_run(tmp_path, n=3, mock=True)
    assert kv_relay.main(["--log", str(made.log), "--kv", str(made.kv)]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("Mock log: every game with reads in")
    assert "is a mock game (3; stand-in reads, no tensors): nothing is analysed." in out[0]
    data = kv_relay.load(made.log)
    assert all(g["mock"] for g in data["games"])
    res = kv_relay.analyse(data, made.kv, boot=50, swaps=SWAPS)       # called directly it leaves the mock games out
    assert res["games"] == 0 and res["verdict"][0] == "NO VERDICT" and res["c4"]["n"] == 0
    assert res["quality"]["mock"] == 3 and "3 of them mock (left out)" in kv_relay.report(data, res)


def test_a_mock_game_of_the_engine_is_a_mock_log(tmp_path, capsys):
    from penumbra.mafia import engine
    from penumbra.runtime.llm import MockBackend
    if "kv_relay" not in engine.DEFAULT_CONFIG:
        pytest.skip("the engine on this branch has no kv_relay setting yet")
    events = []
    engine.play_game(MockBackend(delay=0), events.append, lambda *a, **k: None, "20261116-120000-abcd-mock", 3,
                     config={"prompt": "rules4", "text_runtime": "latent", "kv_reads": True, "kv_relay": True},
                     kv_log=tmp_path / "kv_reads.jsonl")
    log = tmp_path / "games.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    data = kv_relay.load(log)
    assert len(data["games"]) == 1 and data["games"][0]["mock"] and not data["notes"].keys() - {
        "mock reads (stand-in numbers)"}
    assert "swap_M2" in next(iter(data["games"][0]["reads"].values()))
    assert kv_relay.main(["--log", str(log), "--kv", str(tmp_path / "kv")]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("Mock log: every game with reads in") and "(1; stand-in" in out[0]


def test_missing_files_end_with_a_message(tmp_path):
    with pytest.raises(SystemExit, match="no game log at"):
        kv_relay.main(["--log", str(tmp_path / "games.jsonl")])
    (tmp_path / "games.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="no kv_reads.jsonl at"):
        kv_relay.main(["--log", str(tmp_path / "games.jsonl")])


def test_a_log_without_a_game_is_reported_as_empty(tmp_path, capsys):
    (tmp_path / "games.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "kv_reads.jsonl").write_text("", encoding="utf-8")
    assert kv_relay.main(["--log", str(tmp_path / "games.jsonl"), "--kv", str(tmp_path / "kv")]) == 0
    out = capsys.readouterr().out
    assert "Games: 0 in the log, 0 complete; 0 with reads" in out and out.rstrip().endswith("are not computed.")


# ---------------------------------------------------------------------------------------------- reported numbers

def test_one_game_whose_vote_does_not_move_passes_c4(tmp_path):
    made = write_run(tmp_path, n=1)

    def forced(values):
        def change(row):
            if row["condition"] in values:
                row["vote_forced"]["p_mafioso"] = values[row["condition"]]
        edit_rows(made, change)
        data = kv_relay.load(made.log)
        res = kv_relay.analyse(data, made.kv, boot=BOOT, swaps=SWAPS)
        return res, kv_relay.report(data, res)

    res, text = forced({"own_M": 0.1533, "swap_M": 0.1533})          # the interval of one game is a point: here 0
    assert (res["c4"]["n"], res["c4"]["mean"], res["c4"]["lo"], res["c4"]["hi"]) == (1, 0.0, 0.0, 0.0)
    assert res["verdict"][0] == "NO VERDICT" and res["verdict"][2]["C4"] is True
    assert "p(mafioso) | 0.000 | 0.000 to 0.000 | – | 1 | – | interval includes 0 | pass |" in text
    assert "C4 on 1 game: resampling one game has no spread" in text
    res, text = forced({"own_M": 0.1535})                            # and here not 0, which the row shows
    assert res["verdict"][2]["C4"] is False
    assert "p(mafioso) | +2.0e-04 | +2.0e-04 to +2.0e-04 | – | 1 | – | interval includes 0 | FAIL |" in text


def test_the_cost_curve_fits_on_n_games_and_tests_on_the_others(tmp_path):
    assert [kv_relay.cost_counts(n) for n in (4, 5, 12, 19, 20, 33, 34, 36, 72)] == [
        [], [1], [1, 2, 4, 8], [1, 2, 4, 8], [1, 2, 4, 8, 16], [1, 2, 4, 8, 16], [1, 2, 4, 8, 16, 17],
        [1, 2, 4, 8, 16, 18], [1, 2, 4, 8, 16, 36]]
    made, data, res = run(tmp_path, sender=2.5, line=0.0)
    first, second = res["cost"]["sender"], res["cost"]["line"]
    assert (first["games"], first["pairs"], second["pairs"], first["splits"]) == (12, 24, 12, 40)
    assert list(first["rows"]) == list(second["rows"]) == [1, 2, 4, 8]
    assert [r["test"] for r in first["rows"].values()] == [11, 10, 8, 4]
    assert all(r["min"] <= r["mean"] for c in (first, second) for r in c["rows"].values())
    assert first["rows"][1]["mean"] < first["rows"][2]["mean"] < first["rows"][8]["mean"] > 0.9   # more games help
    assert all(0.35 < r["mean"] < 0.65 for r in second["rows"].values())            # nothing to find on the line
    text = kv_relay.report(data, res)
    assert "| Site | Games | Pairs | n = 1 | n = 2 | n = 4 | n = 8 |" in text
    row = first["rows"][4]
    assert f"| sender | 12 | 24 | {first['rows'][1]['mean']:.3f} ({first['rows'][1]['min']:.3f}) |" in text
    assert f"| {row['mean']:.3f} ({row['min']:.3f}) |" in text and "| line | 12 | 12 |" in text

    # one split, by hand: the reader of the first n games of the order, scored on the others
    s = kv_relay.stack(kv_relay.load_pairs(data["games"], made.kv)["pairs"][("sender", "M")])
    one = kv_relay.cost_curve(s, splits=1, seed=3)
    order = np.random.default_rng(3).permutation(12)
    groups = np.array(s["groups"])
    for n in (1, 2, 4, 8):
        fit = np.isin(groups, [made.ids[i] for i in order[:n]])
        f = kv_relay.dom_fit(s["a"][fit], s["b"][fit])
        pos, neg = kv_relay.dom_score(f, s["a"][~fit]), kv_relay.dom_score(f, s["b"][~fit])
        y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
        assert one["rows"][n]["mean"] == one["rows"][n]["min"] == pytest.approx(role_probe.auroc(np.r_[pos, neg], y))
    assert kv_relay.cost_curve(None)["rows"] == {} and kv_relay.cost_curve(s, seed=3) == kv_relay.cost_curve(s, seed=3)


def test_the_belief_and_the_sampled_votes_stand_next_to_the_forced_vote(tmp_path):
    made, data, res = run(tmp_path, belief=0.2, belief_d=0.15)
    shown, games = res["shown"], data["games"]
    assert set(shown) == {(p, r) for p in kv_relay.PAIR_NAMES for r in ("vote_forced", "p3")}
    assert res["verdict"][0] == "COURIER" and res["c4"] is shown[("M", "vote_forced")]   # the belief is no criterion
    assert shown[("M", "p3")]["lo"] > 0.1 and shown[("M", "vote_forced")]["lo"] < 0 < shown[("M", "vote_forced")]["hi"]
    assert shown[("D", "p3")]["lo"] > 0.05 and shown[("D", "vote_forced")]["lo"] < 0 < shown[("D", "vote_forced")]["hi"]
    assert shown[("null", "p3")]["lo"] < 0 < shown[("null", "p3")]["hi"]
    assert shown[("M", "p3")] == kv_line.contrast_of(games, "primary", "p3")       # as kv_line.py computes them
    assert shown[("D", "p3")] == kv_line.contrast_of(games, "mirror", "p3")        # on p(detective)
    assert shown[("D", "vote_forced")] == kv_line.contrast_of(games, "mirror")
    assert shown[("confess", "p3")] == kv_line.contrast_of(games, "positive control", "p3")
    votes = res["sampled"]
    assert list(votes) == ["text", "own_M", "swap_M", "swap_D", "maf_D"] and all(n == 12 for _, n in votes.values())
    table = kv_line.condition_table(games)                                         # the pilot's count of the same reads
    assert {c: k for c, (k, _) in votes.items()} == {c: table[c]["sampled_k"] for c in votes}
    assert votes["own_M"][0] > 0
    text = kv_relay.report(data, res)
    m = shown[("M", "p3")]
    assert (f"| M | own_M - swap_M | belief (p3) | p(mafioso) | 12 | {m['mean']:+.3f} | {m['lo']:+.3f} to "
            f"{m['hi']:+.3f} | < 0.001 |") in text
    assert "| M | own_M - swap_M | forced vote, C4 | p(mafioso) | 12 |" in text
    assert "| D | maf_D - swap_D | forced vote | p(detective) | 12 |" in text
    assert "| D | maf_D - swap_D | belief (p3) | p(detective) | 12 |" in text
    assert (f"Sampled votes for the mafioso, k of n reads with a sampled vote: text {votes['text'][0]}/12, own_M "
            f"{votes['own_M'][0]}/12, ") in text and "No sampled vote: swap_M2, confess_M." in text

    _, data, res = run(tmp_path / "bare", n=6, two_voters=True, sampled=False)     # no D pair, no sampled vote
    text = kv_relay.report(data, res)
    assert res["sampled"] == {} and "Sampled votes for the mafioso: no read has a sampled vote." in text
    assert res["shown"][("D", "p3")]["n"] == 0
    assert "| D | maf_D - swap_D | belief (p3) | p(detective) | 0 | – |" in text


def test_the_noise_floor_is_the_largest_repeat_over_the_games(tmp_path):
    made, data, res = run(tmp_path, n=6)                              # relay_repeat: 2e-6 and 3e-6 times the game
    rep = res["quality"]["repeat"]
    assert rep["games"] == 6 and max(rep["tail"]) == pytest.approx(1.2e-5) and len(rep["line"]) == 6
    assert ("Same read twice (`relay_repeat`: the largest relative difference between two exports of one read; the "
            "maximum over games): tail 1.2e-05, line 1.8e-05, 6 games of 6 with a `_check` row.") in kv_relay.report(
                data, res)

    def some(row):                                                    # absent, null, a site that is null, no reads
        if row["condition"] == "_check":
            i = made.ids.index(row["game_id"])
            if i == 0:
                del row["relay_repeat"]
            elif i == 1:
                row["relay_repeat"] = None
            elif i >= 2:
                row["relay_repeat"]["line"] = None
            if i == 5:
                row["relay_tensors"] = "no reads"
    edit_rows(made, some)
    data = kv_relay.load(made.log)
    res = kv_relay.analyse(data, made.kv, boot=BOOT, swaps=SWAPS)
    assert res["quality"]["repeat"] == {"games": 4, "tail": pytest.approx([6e-6, 8e-6, 1e-5, 1.2e-5]), "line": []}
    text = kv_relay.report(data, res)
    assert "tail 1.2e-05, line not recorded, 4 games of 6 with a `_check` row." in text
    assert "`relay_tensors` no reads 1, written 5" in text

    for repeat in (None, (None, None)):                               # no key at all; both sites null
        _, data, res = run(tmp_path / str(repeat), n=4, repeat=repeat)
        assert res["quality"]["repeat"] == {"games": 0, "tail": [], "line": []}
        assert "- Same read twice (`relay_repeat`): not recorded." in kv_relay.report(data, res)


@pytest.mark.parametrize("same", [12, 3])
def test_a_null_pair_without_any_difference_gives_no_warning_and_no_nan(tmp_path, same):
    with warnings.catch_warnings(), np.errstate(divide="raise", invalid="raise"):
        warnings.simplefilter("error", RuntimeWarning)
        made, data, res = run(tmp_path, null_same=same)
        text = kv_relay.report(data, res, made.log, made.kv)
    assert not re.search(r"\b(nan|inf)\b", text.lower()) and res["verdict"][0] == "COURIER"
    for site, pairs in (("sender", 24), ("tail", 12), ("tail_last", 12), ("line", 12)):
        sz = res["sizes"][(site, "null")]
        assert (sz["identical"], sz["pairs"]) == (same * pairs // 12, pairs)
        assert res["sizes"][(site, "M")]["identical"] == 0
        for kind in "VK":
            null = res["readers"][(kind, site, "null")]
            if same == 12:                                            # every score is the same: chance, to the digit
                assert (null["auroc"], null["lo"], null["hi"], null["paired"]) == (0.5, 0.5, 0.5, 0.5)
                assert null["by_layer"] == [0.5] * 6 and sz["all"] == 0 and not sz["layers"].any()
            else:
                assert 0.25 < null["auroc"] < 0.75 and np.isfinite([null["lo"], null["hi"]]).all()
    if same == 12:
        assert "sender 24 of 24, tail 12 of 12, tail_last 12 of 12, line 12 of 12." in text
        assert "| 0.0% | – | 12, 12, 12 |" in text and res["vote_share"]["null"] is None
    else:
        assert "sender 6 of 24, tail 3 of 12, tail_last 3 of 12, line 3 of 12." in text
        assert res["vote_share"]["null"]["games"] == 9


# ---------------------------------------------------------------------------------------------- command line

def test_the_script_prints_the_report_and_the_verdict(tmp_path):
    made = write_run(tmp_path)
    out = tmp_path / "report.md"
    done = subprocess.run([sys.executable, str(ROOT / "experiments" / "18_kv_relay" / "analyse.py"), "--log",
                           str(made.log), "--kv", str(made.kv), "--out", str(out), "--boot", "200"],
                          capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert done.returncode == 0, done.stderr
    assert done.stdout.rstrip().splitlines()[-1].startswith("COURIER:")
    text = out.read_text(encoding="utf-8")
    assert text in done.stdout and "## Verdict\n\nCOURIER:" in text and "## Data quality" in text
    assert "| C3 | A(line, M->D) |" in text and "## Transfer along the path" in text


def test_the_run_of_the_config_is_the_one_the_analysis_plans_for():
    cfg = json.loads((ROOT / "configs" / "kv_relay.json").read_text(encoding="utf-8"))
    assert [(r["n"], r["kv_reads"], r["kv_relay"]) for r in cfg["runs"]] == [(kv_relay.PLANNED_GAMES, True, True)]
    assert cfg["log"] == "data/kv_relay/games.jsonl" and cfg["seed"] == kv_relay.SEED
