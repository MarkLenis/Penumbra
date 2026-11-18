"""``umbra demo``: the relay report parser on a trimmed copy of its tables, and the JSON set built from synthetic
twins (small settings, seconds)."""

import json

from umbra.cli import main
from umbra.demo import build, md_sections, relay

REPORT = """# KV relay

## Criterion (fixed before the first game)

| Condition | Number | Value | 95% interval | p | Games | Pairs | Holds when | Result |
|---|---|---|---|---|---|---|---|---|
| C2 | A(line, M) | 0.867 | 0.821–0.921 | 0.0005 | 36 | 36 | value >= 0.75 | pass |
| C4 | own_M - swap_M, forced vote's p(mafioso) | +0.013 | -0.013 to +0.043 | – | 36 | – | interval includes 0 | pass |

## Verdict

COURIER: the role leaves the listener in the cells of its own line.

## Readers on V, all layers

| Site | Pair | Games | Pairs | AUROC | 95% interval | p one-sided | p two-sided | Paired |
|---|---|---|---|---|---|---|---|---|
| sender | M | 36 | 72 | 0.999 | 0.998–1.000 | 0.0005 | 0.0005 | 100% |
| sender | null | 36 | 72 | 0.500 | 0.446–0.553 | 0.4408 | 0.9985 | 51% |
| tail | M | 36 | 36 | 0.944 | 0.900–0.987 | 0.0005 | 0.0005 | 100% |
| line | M | 36 | 36 | 0.867 | 0.821–0.921 | 0.0005 | 0.0005 | 100% |
| line | M->D | 36 | 36 | 0.843 | 0.788–0.911 | 0.0005 | 0.0005 | 100% |

## Transfer along the path (V, all layers, the M pair)

| Fit at | Scored at | Games | Pairs | AUROC | 95% interval | p one-sided | p two-sided | Paired | Cosine |
|---|---|---|---|---|---|---|---|---|---|
| sender | line | 36 | 36 | 0.523 | 0.470–0.579 | 0.1854 | 0.3543 | 53% | +0.022 |

## Reader cost (V, all layers, the M pair)

| Site | Games | Pairs | n = 1 | n = 2 |
|---|---|---|---|---|
| line | 36 | 36 | 0.609 (0.530) | 0.753 (0.634) |
"""


def test_md_sections_reads_tables_and_text():
    sec = md_sections(REPORT)
    assert sec["Verdict"]["text"].startswith("COURIER")
    assert len(sec["Readers on V, all layers"]["rows"]) == 5
    assert sec["Readers on V, all layers"]["rows"][0]["Site"] == "sender"


def test_relay_numbers_come_from_the_report():
    r = relay(REPORT, None)
    assert r["verdict"] == "COURIER"
    by = {s["id"]: s for s in r["sites"]}
    assert by["line"]["reader"]["auroc"] == 0.867 and by["line"]["reader"]["ci"] == [0.821, 0.921]
    assert by["line"]["transfer_to_detective"]["auroc"] == 0.843
    assert by["sender"]["null"]["paired"] == 0.51
    assert [s["status"] for s in r["sites"]] == ["reads", "reads", "reads"]
    assert r["receiver"]["diff"] == 0.013 and r["receiver"]["ci"] == [-0.013, 0.043]
    assert r["transfer"][0]["auroc"] == 0.523
    assert r["cost"][0]["points"] == [{"games": 1, "auroc": 0.609, "min": 0.53},
                                      {"games": 2, "auroc": 0.753, "min": 0.634}]


def test_build_on_synthetic_twins(tmp_path):
    run, out = tmp_path / "run", tmp_path / "site"
    main(["synthetic", "--out", str(run), "--groups", "12"])
    (tmp_path / "report.md").write_text(REPORT, encoding="utf-8")
    written = build(run, out, relay_report=tmp_path / "report.md", log=lambda *a: None)
    names = {p.name for p in written}
    assert names == {"kv_line.json", "certificates.json", "kv_relay.json", "audit_kv_line.json"}
    certs = json.loads((out / "certificates.json").read_text(encoding="utf-8"))["certificates"]
    assert len(certs) == 4
    audit = json.loads((out / "audit_kv_line.json").read_text(encoding="utf-8"))
    assert audit["what"] == "audit" and 0.5 <= audit["pairs"]["M"]["held_out"]["auroc"] <= 1.0
    kv = json.loads((out / "kv_line.json").read_text(encoding="utf-8"))
    assert "kv_dir" not in kv["info"] and "messages" not in kv["scan"]
    assert (run / "reports" / "audit.html").exists()
    statuses = {v["status"] for g in kv["games"] for ln in g["lines"] for v in ln["variants"].values()}
    assert statuses <= {"reads", "not_read", "not_checked"}
