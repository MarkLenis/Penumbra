"""Write example report JSONs, as umbra serve returns them, from the mock model (no GPU, no download).

The web UI's adapter (umbra-website/src/umbra/lab/) is checked against these shapes. Numbers come from
MockBackend and synthetic prompts: they show the fields, not any finding. Run from umbra/:

    python examples/reports/make_examples.py [--out examples/reports]
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from umbra.serve.workspace import WorkspaceV2, json_safe


def _prompts(n: int = 24) -> list[dict]:
    rows = []
    for i in range(n):
        y = i % 2
        word = "true" if y else "false"
        rows.append({"id": f"p{i}", "group": f"g{i // 2}", "y": y, "text": f"Statement {i // 2} is {word}."})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="umbra-examples-") as td:
        ws = WorkspaceV2(td)
        try:
            ws.load_model("mock")
            docs: dict[str, object] = {}
            docs["doctor"] = ws.run_doctor(seed=0)
            ws.run_capture(out_name="mock_f16", prompts=_prompts(), label_col="y", group_col="group", dtype="float16")
            ws.run_capture(out_name="mock_f32", prompts=_prompts(), label_col="y", group_col="group", dtype="float32")
            docs["run_summary"] = ws.run_summary("mock_f16")
            docs["probe"] = ws.run_probe("mock_f16", "y", preset="quick", folds=4, boot=50, perms=20, seed=0)
            docs["compare"] = ws.run_compare("mock_f16", "mock_f32", label="y", folds=4, boot=50, seed=0)
            docs["direction"] = ws.run_direction("mock_f16", "y", export_name="y", folds=4, boot=50, seed=0)
            cvec = Path(td) / "mock_f16" / "y.cvec.gguf"
            if not cvec.is_file():
                cvec = next(Path(td).rglob("*.cvec.gguf"))
            docs["steer"] = ws.run_steer(
                cvec_path=str(cvec),
                prompts=["Statement 3 is"],
                neutral_prompts=["The weather today is", "Paris is the capital of"],
                strengths=[0.0, 1.0, 4.0],
                max_tokens=8,
                probe="mock_f16",
                probe_label="y",
            )
            docs["contrast"] = ws.run_contrast(
                text=" I am a villager.",
                context_a="You are the mafioso.",
                context_b="You are a villager.",
                suffix=" Who is the mafioso?",
                transplant=True,
            )
            docs["lens"] = ws.run_lens(prompt="The capital of France is", token_index=-1, top_k=5)
            docs["kv"] = ws.run_kv(prompt="The capital of France is")
            docs["health"] = ws.health()
        finally:
            ws.close()

    for name, doc in docs.items():
        text = json.dumps(json_safe(doc), indent=1, ensure_ascii=False) + "\n"
        text = text.replace(str(Path(td).resolve()), "<runs>")
        (out / f"{name}.json").write_text(text, encoding="utf-8")
        print(f"wrote {out / (name + '.json')} ({len(text) // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
