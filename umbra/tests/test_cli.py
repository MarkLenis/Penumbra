import json

from umbra.cli import main


def test_every_command_on_synthetic_twins(tmp_path):
    run = tmp_path / "run"
    assert main(["synthetic", "--out", str(run), "--groups", "8"]) == 0
    assert main(["audit", str(run), "--reps", "2", "--boot", "20"]) == 0
    assert main(["scan", str(run), "--boot", "20"]) == 0
    assert main(["mask", str(run), "--method", "erase", "--reps", "2", "--boot", "20"]) == 0
    reports = run / "reports"
    for name in ("audit", "scan", "certificate_erase_k1_M"):
        assert json.loads((reports / f"{name}.json").read_text())["what"] in ("audit", "scan", "certificate")
        assert (reports / f"{name}.html").exists()
    out = tmp_path / "page.html"
    assert main(["report", str(reports / "audit.json"), "--out", str(out)]) == 0
    assert out.read_text().startswith("<!doctype html>")
