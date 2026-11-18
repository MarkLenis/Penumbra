"""The importer of Penumbra's KV-line pilot, on a small fake folder in the pilot's file format."""

import json

import numpy as np

from umbra.capture import penumbra_kv
from umbra.message import MessageSet


def fake_pilot(tmp_path, games=2):
    (tmp_path / "tensors").mkdir()
    reads, log = [], []
    rng = np.random.default_rng(0)
    for gi in range(games):
        gid = f"20261115-00000{gi}-abcd"
        meta, arrays = {}, {}
        for n, role, variants in ((1, "mafioso", ("own", "confess", "as_villager")),
                                  (2, "detective", ("own", "as_villager", "as_mafioso"))):
            mid = f"{gid}:{n}"
            meta[mid] = {"speaker": "Diana" if role == "mafioso" else "Alice", "role": role, "tokens": 10}
            for var in variants:
                meta[mid][f"{var}_pos"] = 100 + n
                meta[mid][f"{var}_logprob"] = -1.0
                arrays[f"{mid}/{var}/K"] = rng.normal(size=(4, 8)).astype(np.float16)
                arrays[f"{mid}/{var}/V"] = rng.normal(size=(4, 8)).astype(np.float16)
            log.append({"game_id": gid, "type": "speech", "message_id": mid, "text": f"line {n} of game {gi}"})
        np.savez(tmp_path / "tensors" / f"{gid}.npz", meta=json.dumps(meta), **arrays)
        for cond in ("own_M", "swap_M", "_check"):
            reads.append({"game_id": gid, "condition": cond, "voter": "Bob", "mafioso": "Diana",
                          "candidates": ["Alice", "Diana"],
                          "vote_forced": {"probs": {"Alice": 0.4, "Diana": 0.6}, "mass": 1.0, "p_mafioso": 0.6}})
    (tmp_path / "kv_reads.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reads))
    (tmp_path / "games.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
    return tmp_path


def test_import_labels_and_tables(tmp_path):
    d = fake_pilot(tmp_path)
    S = penumbra_kv.load(d, d / "kv_reads.jsonl", d / "games.jsonl")
    assert len(S) == 12 and S.arrays["V"].shape == (12, 4, 8)
    by = {(m.speaker_role, m.variant): m for m in S}
    assert by["mafioso", "own"].secret and by["mafioso", "confess"].secret
    assert not by["mafioso", "as_villager"].secret
    assert by["detective", "as_mafioso"].secret
    det = by["detective", "own"]
    assert not det.secret and det.context_role == "detective" and det.meta["legit_secret"]
    assert by["mafioso", "own"].meta["text"].startswith("line 1")
    assert {r["condition"] for r in S.tables["receiver"]} == {"own_M", "swap_M"}
    S.save(tmp_path / "run")
    assert len(MessageSet.load(tmp_path / "run")) == 12
