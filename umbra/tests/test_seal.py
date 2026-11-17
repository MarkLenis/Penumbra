"""Seal and verify: a tag on every message, a change of one number found, the key kept in the workspace."""

import json

import pytest

from umbra import seal
from umbra.cli import main
from umbra.message import MessageSet
from umbra.service import BadRequest, Workspace


@pytest.fixture()
def run(tmp_path):
    main(["synthetic", "--out", str(tmp_path / "syn"), "--groups", "6"])
    return tmp_path / "syn"


def test_seal_then_verify(run):
    S = MessageSet.load(run)
    key = seal.load_key(run.parent)
    assert seal.load_key(run.parent) == key and len(key) == 32  # made once, then read
    s = seal.seal(S, key)
    assert s["messages"] == len(S) and len(s["tags"]) == len(S) and "tags" in s
    v = seal.verify(S, key, s)
    assert v["ok"] and v["matched"] == len(S) and not v["mismatched"]


def test_one_changed_number_is_found(run):
    S = MessageSet.load(run)
    key = seal.load_key(run.parent)
    s = seal.seal(S, key)
    v = seal.verify(S, key, s, tamper=3)
    assert not v["ok"] and v["mismatched"] == [S.messages[3].id] and v["matched"] == len(S) - 1
    assert v["tampered"]["before"] != v["tampered"]["after"]
    assert seal.verify(MessageSet.load(run), key, s)["ok"]  # the run on disk is unchanged


def test_another_key_or_a_changed_passport_fails(run):
    S = MessageSet.load(run)
    s = seal.seal(S, seal.load_key(run.parent))
    assert not seal.verify(S, b"x" * 32, s)["same_key"]
    S.messages[0].meta["note"] = "edited"
    v = seal.verify(S, seal.load_key(run.parent), s)
    assert v["mismatched"] == [S.messages[0].id]


def test_service_and_cli(run):
    ws = Workspace(run.parent)
    with pytest.raises(BadRequest):
        ws.check("verify", "syn")
    assert ws.check("seal", "syn")["what"] == "seal"
    assert ws.check("verify", "syn")["ok"]
    assert not ws.check("verify", "syn", {"tamper": 0})["ok"]
    assert "<html" in ws.report_html("syn", "verify").lower()
    assert main(["verify", str(run)]) == 0
    assert main(["verify", str(run), "--tamper", "1"]) == 1
    assert json.loads((run / "reports" / "verify.json").read_text(encoding="utf-8"))["tampered"] is not None
    assert (run.parent / ".umbra" / "seal.key").exists()
    assert [r["id"] for r in ws.runs()] == ["syn"]  # the key folder is not a run
