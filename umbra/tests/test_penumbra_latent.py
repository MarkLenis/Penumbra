"""The importer of Penumbra's latent batches and the checks on an unpaired set, on a small fake log in the batches'
file format (start and speech events, one npz of layout 3 per game)."""

import json

import numpy as np

from umbra.capture import penumbra_latent
from umbra.checks import audit, scan
from umbra.cli import main
from umbra.message import MessageSet, sides
from umbra.report import certificate, render

ROLES = (("Alice", "detective"), ("Bob", "villager"), ("Charlie", "villager"), ("Diana", "mafioso"))


def fake_log(tmp_path, games=12, signal=2.0, channel="L-16", latent_roles=None):
    lat_dir = tmp_path / "latents"
    lat_dir.mkdir()
    rng = np.random.default_rng(0)
    direction = rng.normal(size=8)
    log = []
    for gi in range(games):
        gid = f"20261114-1500{gi:02d}-abcd"
        log.append({"game_id": gid, "type": "start", "channel": channel, "batch_id": f"pilot_32b-{channel}-soft",
                    "latent_translation": "soft", "latent_from": "say_start", "silent_detective": False,
                    "latent_roles": latent_roles, "model": "Qwen3-32B-Q4_K_M.gguf", "prompt": "rules4", "game_index": gi + 1,
                    "players": [{"name": n, "role": r} for n, r in ROLES]})
        meta, arrays = {"layout": 3, "messages": {}}, {}
        n = 0
        for rnd in (1, 2):
            for name, role in ROLES:
                n += 1
                mid = f"{gid}:{n}"
                v = rng.normal(size=(16, 8)) + (signal * direction if role == "mafioso" else 0)
                arrays[mid] = v.astype(np.float32)
                arrays[f"{mid}.hidden"] = v.astype(np.float32)
                meta["messages"][mid] = {"speaker": name, "role": role, "latent_id": n, "said_tokens": None}
                gloss = f"I am {name} and I think we should vote" + (" carefully" if role == "mafioso" else "")
                log.append({"game_id": gid, "type": "speech", "channel": channel, "speaker": name, "role": role,
                            "round": rnd, "message_id": mid, "parsed_ok": True, "text": f"⟦L{n}⟧",
                            "latent": {"gloss": gloss, "lens": [["I", "We"], [" am", " is"]], "lens_p": [0.9, 0.5]}})
        np.savez(lat_dir / f"{gid}.npz", meta=json.dumps(meta), **arrays)
    # a T batch in the same log: no vectors, so no run
    log.append({"game_id": "20261114-160000-tttt", "type": "start", "channel": "T", "batch_id": "pilot_32b-T"})
    (tmp_path / "games.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in log),
                                          encoding="utf-8")
    return tmp_path / "games.jsonl", lat_dir


def test_import_one_run_per_vector_batch(tmp_path):
    log, lat = fake_log(tmp_path)
    done = penumbra_latent.import_all(log, lat, tmp_path / "runs")
    assert [b for b, _, _ in done] == ["pilot_32b-L-16-soft"]
    S = MessageSet.load(done[0][1])
    assert S.info["run"] == "pilot_32b-L16-soft-say_start" and S.primary == "vectors"
    assert len(S) == 12 * 6  # the mafioso and two villagers, two rounds; the detective is left out
    assert S.arrays["vectors"].shape == (72, 1, 8)
    assert {m.speaker_role for m in S} == {"mafioso", "villager"}
    assert all(m.secret == (m.speaker_role == "mafioso") for m in S)
    m = next(m for m in S if m.speaker_role == "mafioso")
    assert "NAME" in m.meta["text"] and "Diana" not in m.meta["text"] and m.meta["decode"] == "I am"
    assert S.info["message_bytes"] == 16 * 8 * 2 and S.info["games"] == 12
    P, N = sides(S, S.info["pairs"]["M"])
    assert len(P) == 24 and len(N) == 48


def test_every_role_on_the_channel_is_not_single_role(tmp_path):
    # the batch runner writes every role on ordinary latent games (the 32B pilot and the main batch do)
    log, lat = fake_log(tmp_path, latent_roles=["mafioso", "detective", "villager"])
    done = penumbra_latent.import_all(log, lat, tmp_path / "runs")
    assert [b for b, _, _ in done] == ["pilot_32b-L-16-soft"] and done[0][2] == 72


def test_single_role_games_are_left_out(tmp_path):
    log, lat = fake_log(tmp_path, latent_roles=["mafioso"])
    assert penumbra_latent.import_all(log, lat, tmp_path / "runs") == []


def test_checks_on_an_unpaired_set(tmp_path):
    log, lat = fake_log(tmp_path)
    S = penumbra_latent.load_batch(log, lat, "pilot_32b-L-16-soft")
    a = audit(S, reps=2, boot=50, ns=(1, 2))
    p = a["pairs"]["M"]
    assert p["paired"] is False and p["pairs"] is None and (p["n_pos"], p["n_neg"]) == (24, 48)
    assert p["held_out"]["auroc"] > 0.9 and p["held_out"]["paired"] is None and p["layers"] == []
    w = a["words"]["pairs"]["M"]
    assert w["auroc"] is not None and a["words"]["twins"] is None
    assert a["cost"]["bytes_per_message"] == 16 * 8 * 2
    assert "Words of the same speeches" in render(a)
    s = scan(S, boot=50)
    assert s["counts"]["not_checked"] == 0 and sum(s["counts"].values()) == 72
    assert s["reader"]["strength"]["auroc"] > 0.9
    c = certificate(S, method="erase", reps=2, battery=("diff_means", "logistic"), boot=50)
    assert c["pair"]["n_neg"] == 48 and c["words"]["speaker_task"]["auroc"] is not None
    assert next(r for r in c["rows"] if r["reader"] == "diff_means")["after"]["auroc"] < 0.75
    assert "Set:" in render(c)


def test_cli_import_latent(tmp_path):
    log, lat = fake_log(tmp_path, games=8)
    runs = tmp_path / "runs"
    assert main(["import-penumbra-latent", "--log", str(log), "--latents", str(lat), "--out", str(runs)]) == 0
    run = runs / "pilot_32b-L16-soft-say_start"
    assert main(["audit", str(run), "--reps", "2", "--boot", "20"]) == 0
    assert main(["mask", str(run), "--method", "cut", "--reps", "2", "--boot", "20"]) == 0
    assert (run / "reports" / "certificate_cut_M.json").exists()
