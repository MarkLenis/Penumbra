# Agent context for Umbra

> Paths in this file are relative to `umbra/`.

For an agent that works on Umbra, in this folder or in `MarkLenis/Umbra`. Rewritten on 5 December 2026 for the MVP
plan v2.1 (the version of 16 November is in `docs/background/`). If Umbra's repository becomes the place where it is
edited, this file is meant to become its `CLAUDE.md`. Update it when it stops being true.

## The project in five lines

- **Umbra** is an open lab for the hidden states and KV cache of GGUF models in `llama.cpp`: capture with a
  self-check, probe and control-vector report cards with controls and intervals, and quantization drift.
- It grew out of **Penumbra** (`github.com/MarkLenis/Penumbra`), a study of deception and leakage when LLM agents play
  Mafia over latent channels. Team: Mark Lenis (owns the repositories) and Dmytro Yolkin.
- The main loop: `capture` / `import` → `probe` (with `erase`, `sensitivity`) → `compare` (Q4 against F16) →
  `direction` + `steer`, plus `contrast`, `kv` and a lazy `lens`. Served by `umbra serve` to a browser UI and over
  MCP.
- The plan is `PLAN.md` (digest) and `docs/plan_v2.1_2026-12-02.ru.md` (original). The runtime decision is
  `docs/dev/SPIKE_DECISION.md`. What to take from Penumbra is `docs/dev/PORTING.md`.
- The MVP contract: Qwen3 and Llama 3.x, `f16`/`f32`/`bf16` KV, `llama-cpp-python==0.3.37`. Everything else is
  v0.3 or later (`PLAN.md`, "What is not in the MVP").

## Read first, in this order

1. `PLAN.md`: scope, what is left out and why, tracks with their issues, the definition of done, open questions.
2. `README.md`: what the package does, the module table, the commands.
3. `docs/dev/SPIKE_DECISION.md`: why path A, the noise unit, the control-vector layer numbering, the state blob of 0.3.37.
4. `src/umbra/store/schema.py` (the run format) and `src/umbra/runtime/backend.py` (the backend protocol).
5. Before touching KV code: Penumbra's `experiments/17_kv_line/README.md` and `FEASIBILITY.md`.

## Decisions already made

| Decision | Source |
|---|---|
| Audience: engineers, ML engineers, `llama.cpp` users, interpretability researchers; not people without code | plan v2.1, section 10 |
| `comm`, the agents' room, the `Lie` tab, the chat playground and Gemma 3 are not in the MVP | plan v2.1, sections 2 and 10 |
| Runtime path A: `llama-cpp-python==0.3.37` + `ctypes`; `cb_eval` is the main capture, `layer_inp` the fast path and `doctor`'s second check | `docs/dev/SPIKE_DECISION.md` |
| The noise floor is `max|Δlogits|/std(logits)` | `docs/dev/SPIKE_DECISION.md`, `runtime/doctor.py` |
| Control vectors: `direction.N` in a `.cvec.gguf` is added to the output of block N-1 (`l_out-(N-1)`); a direction measured at `l_out-l` is written as `direction.{l+1}`, as `cvector-generator` does | `docs/dev/SPIKE_DECISION.md`, `measure/direction.py` |
| One model in memory: `serve`, `mcp` and the CLI share the model of a running `umbra serve` | plan v2.1, section 3.4; `serve/client.py` |
| `umbra demo` is the Spotlight tour; the site's recorded files in `umbra-website/public/data/umbra/` are frozen (PR #148, the command that wrote them, closed unmerged on 9 December) | team, 2 and 9 December |
| Package content is edited only in Penumbra's `umbra/`; `MarkLenis/Umbra` holds the packaging shell and receives the rest by `SYNC.md` | plan v2.1, section 3.1 |
| PyPI name `umbralab`, licence MIT, command `umbra`, `import umbra` | plan v2.1 |
| Python (package, service, MCP, CLI, the zero-JS HTML report renderer) goes in `umbra/`; the React frontend in `umbra-website/`, Umbra's in `umbra-website/src/umbra/` (the MVP UI in `umbra-website/src/umbra/lab/`, built into `src/umbra/static/`) | the project's standing instruction; plan v2.1 proposed `umbra/web/` (`PLAN.md`, "Since 2 December") |
| `umbra` does not import `penumbra` | team, 16 November |

## Rules

These are Penumbra's rules (`docs/project_context.md` there has the full set), kept for Umbra.

- **No GPU in CI or in agent runs on GitHub.** Everything is testable with `MockBackend` (`model="mock"`). Code that
  needs a model imports cleanly without it. Tests: unit (no marker), `tiny` (llama-cpp-python on tiny random-weights
  Qwen3 and Llama 3 GGUFs on CPU, run in CI), `gpu` and `data` (by hand).
- **Every number in a report comes from a run or a saved file**, with its denominator and an interval where it is an
  estimate. Say what was not run.
- **Write the criterion before the run** whose numbers are used (a spike, a benchmark, the demo pack).
- **The run format is a contract.** Old runs (v1 and v2) must keep reading: add defaults, do not rewrite.
- **Tensors, models and raw logs are not committed.** Small result files are.
- **Batch shape changes logits in llama.cpp.** Compare two passes only in the same batch shape; `doctor` measures the
  floor.
- **VRAM spills silently on the Windows laptop** (sysmem fallback): keep `GpuWatch` on for real runs.
- **Workflow:** one issue per branch, one stage per PR (about 2,000 added lines or fewer), the PR template with "What
  changed" and "How it was checked" (and what was not run), docs in the same PR. A new problem outside the task goes
  into an issue.
- **Prose:** short concrete sentences, numbers with denominators. Repository docs in English; the team talks in
  Russian.

## Hardware

- Laptop: RTX 5070 Laptop, 8 GB, Windows, CUDA 13 (`cu130` wheel). Fits Qwen3-4B and Llama-3.2-3B in Q4_K_M; F16 of
  those goes to Colab.
- Colab A100 (40 or 80 GB) for F16 and the compare benchmark: about 5-10 A100 hours for the MVP's gates (plan v2.1,
  "Human acceptance").

## What is left (5 December 2026)

- Gates that need a person: 0 (re-run `spikes/bench_capture.py` on the laptop, #165), B (#169, laptop and Colab),
  C (#170, connect `umbra mcp` to an agent), D (the tour and `umbra open`), E2 (the benchmark, #175).
- Track D (#171-#173) is being built in `umbra-website/src/umbra/lab/`.
- Track E: the compare criterion needs both teammates' thresholds (#174); packaging and publishing (#176, #177);
  the checklist before `MarkLenis/Umbra` goes public (#178).

## Open questions for the team

See `PLAN.md`, "Open questions": history or snapshot for the public repository, the compare thresholds, which
findings may be shown before the paper, the hand-in date and what is shown there, and where the UI's sources live
(`umbra-website/src/umbra/lab/` now, `umbra/web/` in the plan).
