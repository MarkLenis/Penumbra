# Contributing to Umbra

Umbra's source is edited in one place: the folder `umbra/` of `MarkLenis/Penumbra`. `MarkLenis/Umbra` receives it
through a one-way sync (`SYNC.md` there) and holds only the packaging shell: `LICENSE`, `.github/`, `tools/` and the
`umbralab` lines of `pyproject.toml`. A change to the package made in `MarkLenis/Umbra` is overwritten by the next
sync. The web UI's sources are in `umbra-website/src/umbra/lab/` of Penumbra.

## Set up

```
cd umbra
pip install -e ".[test]"                    # the core and its tests; no model, no GPU
pip install -e ".[test,runtime]"            # + llama-cpp-python 0.3.37, for capture and the tiny GGUF tests
python -m pytest                            # unit tests, seconds
python -m pytest -m tiny                    # llama.cpp on tiny random-weights Qwen3 and Llama 3 GGUFs, CPU
python -m pytest -m gpu --model <gguf>      # real models on a GPU, by hand only
```

## Rules

- **No GPU in CI.** Everything is testable with the mock backend (`model="mock"`); tests that need a model are marked
  `gpu` or `data` and run by hand. Say in the PR which of them you ran.
- **One issue per branch, one stage per PR.** Fill in the PR template: `Closes #N`, "What changed" (before and after,
  one bullet per change), "How it was checked" (what ran, what it showed, and what did not run).
- **A change updates the docs that describe it, in the same PR**: `README.md` (modules, commands), `PLAN.md` (the
  state of a track), `CHANGELOG.md`, and in Penumbra `docs/project_context.md` (Layout, Commands).
- **Write the criterion before the run** whose numbers you will use (a benchmark, the demo pack, a spike).
- **Every number has its denominator** (records, groups) and, where it is an estimate, an interval. Never call a
  representation "safe": the statuses are `reads`, `not_read_by_this_reader` and `not_checked`.
- **The run format is a contract.** v1 and v2 runs must keep reading; add defaults, do not rewrite old runs.
- **No tensors, models or raw logs in git.** Small result files are fine.
- `umbra` does not import `penumbra`. Keep touched modules `pyflakes`-clean; match the surrounding style.
- Commit subjects are imperative and say what changed ("Refuse a --where key that matches no field").

## Where things go

| What | Where |
|---|---|
| Python: the package, the service, the MCP server, the CLI, the HTML report renderer | `umbra/src/umbra/` |
| Tests | `umbra/tests/` (markers `tiny`, `gpu`, `data`) |
| The web UI | `umbra-website/src/umbra/lab/`, built into `umbra/src/umbra/static/` (not committed) |
| Benchmarks and their criteria | `umbra/benchmarks/` |
| Tutorials and example outputs | `umbra/examples/` |
