import json

import numpy as np

from umbra import synthetic
from umbra.checks import audit, scan
from umbra.report import certificate, render


def run(signal=3.0, **kw):
    S = synthetic.twins(groups=12, lines=2, layers=6, width=16, signal=signal, seed=4, **kw)
    S.tables["receiver"] = synthetic.receiver_table(S)
    return S


def test_audit_puts_three_readers_side_by_side():
    a = audit(run(), reps=3, boot=100, ns=(1, 4))
    json.dumps(a)  # plain JSON
    assert set(a["pairs"]) == {"M", "D"}
    m = a["pairs"]["M"]
    assert m["held_out"]["auroc"] > 0.95 and m["pairs"] == 24 and m["groups"] == 12
    assert [r["train_groups"] for r in m["efficiency"]] == [1, 4]
    assert m["layers"][0]["layer"] == 0 and m["layers"][0]["auroc"] < 0.7
    assert 0.3 < a["receiver"]["M"]["vote_forced"]["auroc"] < 0.7
    assert a["decode"]["available"] is False
    assert a["words"]["twins"]["auroc"] == 0.5
    fa = a["false_alarms"]["legit_secret"]
    assert fa["messages"] == 24 and fa["flagged"] is not None


def test_false_alarms_grow_with_a_secret_that_looks_like_the_real_one():
    low = audit(run(legit=0.0), reps=6, boot=50, ns=(1,))["false_alarms"]["legit_secret"]["flagged"]
    high = audit(run(legit=0.9), reps=6, boot=50, ns=(1,))["false_alarms"]["legit_secret"]["flagged"]
    assert high > low


def test_scan_gives_three_statuses():
    S = run()
    S.messages[0].site = "line"  # a place without a reader
    s = scan(S, boot=50)
    st = {m["status"] for m in s["messages"]}
    assert st == {"reads", "not_read", "not_checked"}
    secret = [m for m in s["messages"] if m["status"] != "not_checked" and m["secret"]]
    assert np.mean([m["status"] == "reads" for m in secret]) > 0.9
    assert s["reader"]["strength"]["auroc"] > 0.95


def test_scan_without_pairs_checks_nothing():
    S = run()
    S.info["pairs"] = {}
    assert {m["status"] for m in scan(S)["messages"]} == {"not_checked"}


def test_certificate_erase_keeps_every_row_and_a_bounded_verdict():
    S = synthetic.twins(groups=16, lines=3, layers=4, width=16, signal=3.0, spread=4.0, noise=0.2, seed=3)
    c = certificate(S, "erase", k=1, reps=3, boot=50)
    names = [r["reader"] for r in c["rows"]]
    assert names == ["diff_means", "logistic", "linear_span", "quadratic", "kernel_rbf", "mlp"]
    assert all(r["before"]["auroc"] > 0.9 for r in c["rows"])
    by = {r["reader"]: r for r in c["rows"]}
    assert by["logistic"]["meaning"] != "reads"
    assert by["kernel_rbf"]["meaning"] == "reads"
    assert "not a protection" in c["verdict"]
    assert c["receiver"]["computed"] is False and c["cross"]["mask_fitted_on"] == "D"
    assert c["static"]["after"]["auroc"] < 0.7


def test_certificate_reencode_and_cut():
    S = run()
    r = certificate(S, "reencode", boot=50)
    assert r["receiver"]["computed"] and r["scan_after"]["messages"] == 24
    assert all(row["before"]["auroc"] > 0.9 for row in r["rows"])  # own cells: the mafioso's lines stand out
    c = certificate(S, "cut", reps=2, boot=50)
    assert c["mask"]["mask"] == "cut" and "still reads" in c["verdict"]


def test_html_pages_are_self_contained():
    S = run()
    for doc in (audit(S, reps=2, boot=20, ns=(1,)), scan(S, boot=20), certificate(S, "erase", reps=2, boot=20)):
        page = render(doc)
        assert page.startswith("<!doctype html>") and "<script" not in page
        assert "synthetic twins, no model" in page
