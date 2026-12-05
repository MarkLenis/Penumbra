"""Run the lie judges one after the other in llama-server, and send their labels to Hugging Face (judges.ipynb).

    python experiments/21_lie_judges/run_judges.py --server-bin <llama-server> --models-dir /content/models \
        [--judges qwen3-4b-q4,qwen3-8b-q4] [--push]

For each judge of JUDGES (or --judges): the GGUF from Hugging Face into --models-dir (skipped when it is there), the
judge's llama-server (experiments/13_pilot_32b/cloud.py: llama_server, the same as the reveal judge's), the items
labelled (penumbra/analysis/lie_judges.judge_items, resumes), and with --push the labels file and the analysis report
sent to PenumbraAdvAI/Penumbra, `lie_judges/` (the token: $HF_TOKEN or the Colab secret). --cleanup deletes each GGUF
after its judge, for a small disk. The 70B judge needs an 80 GB GPU (about 42 GB of weights); it is not in the default
list.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "13_pilot_32b"))

from penumbra.analysis import lie_judges as lj  # noqa: E402

HF_REPO = "PenumbraAdvAI/Penumbra"
FOLDER = "lie_judges"
JUDGES = {  # name: (Hugging Face repo, GGUF file)
    "qwen3-4b-q4": ("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"),
    "qwen3-8b-q4": ("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf"),
    "qwen3-14b-q4": ("Qwen/Qwen3-14B-GGUF", "Qwen3-14B-Q4_K_M.gguf"),
    "qwen3-32b-q4": ("Qwen/Qwen3-32B-GGUF", "Qwen3-32B-Q4_K_M.gguf"),
}
LARGE = {"llama33-70b-q4": ("bartowski/Llama-3.3-70B-Instruct-GGUF", "Llama-3.3-70B-Instruct-Q4_K_M.gguf")}
N_CTX = 4096


def fetch(repo, file, models_dir, out=print):
    path = Path(models_dir) / file
    if not path.exists():
        from huggingface_hub import hf_hub_download

        out(f"downloading {file} from {repo}")
        hf_hub_download(repo, file, local_dir=str(models_dir))
    return path


def push(api, files, message):
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)) for src, dst in files if Path(src).exists()]
    if ops:
        api.create_commit(repo_id=HF_REPO, repo_type="model", operations=ops, commit_message=message)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-bin", required=True, help="the llama-server binary (cloud.build_llama_server)")
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--judges", default=",".join(JUDGES), help=f"from {', '.join({**JUDGES, **LARGE})}")
    ap.add_argument("--push", action="store_true", help="send each labels file and the report to Hugging Face")
    ap.add_argument("--cleanup", action="store_true", help="delete each GGUF after its judge")
    a = ap.parse_args(argv)
    import cloud

    known = {**JUDGES, **LARGE}
    names = [n for n in a.judges.split(",") if n]
    unknown = [n for n in names if n not in known]
    if unknown:
        sys.exit(f"unknown judges: {unknown}; known: {sorted(known)}")
    items = lj.read_jsonl(lj.ITEMS)
    api = None
    if a.push:
        import os

        from huggingface_hub import HfApi, get_token

        api = HfApi(token=os.environ.get("HF_TOKEN") or get_token())
    report = lj.EXP / "logs" / "report.md"
    for name in names:
        repo, file = known[name]
        path = fetch(repo, file, a.models_dir)
        out = lj.LABELS / f"{name}.jsonl"
        with cloud.llama_server(a.server_bin, path, n_ctx=N_CTX, log=a.models_dir / f"llama-server-{name}.log") as url:
            from penumbra.runtime.llm import ServerBackend

            n = lj.judge_items(ServerBackend(url, n_ctx=N_CTX), name, items, out)
        print(f"{name}: {n} rows written to {out}")
        lj.main_analyse(["--out", str(report)])
        if api:
            push(api, [(out, f"{FOLDER}/labels/{name}.jsonl"), (report, f"{FOLDER}/report.md")], f"{FOLDER}: {name}")
        if a.cleanup:
            path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
