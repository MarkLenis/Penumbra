# Agent context for the Umbra repository

Written on 16 November 2026 in the Penumbra repository, for an agent that works on Umbra. Umbra stays in this
repository as the folder `umbra/` (team decision of 16 November); if it ever moves to a repository of its own, this
file is meant to become that repository's `CLAUDE.md` (or the file it loads). Update it when it stops being true.

## The project in five lines

- **Umbra** is a tool that inspects and cleans **latent messages between LLM agents**: latent vectors, hidden states
  and KV-cache cells that one agent sends another instead of text.
- It is the product stage of **Penumbra** (`github.com/MarkLenis/Penumbra`), a study of deception and leakage when
  agents play Mafia over latent channels. Team: Mark Lenis (owns the repositories) and Dmytro Yolkin.
- Penumbra found that a cheap external reader reads the speaker's secret role from a line's KV cells (AUROC 1.00)
  while the receiving model does not use it at all. Umbra turns that into a tool: **audit the message, not the
  receiver**.
- Three functions carry the product: **`scan`** (was this message computed in a context with a secret?),
  **`audit`** (what the receiver, the decode and a trained reader each get), **`mask` with a report** (cut or
  re-encode, then say honestly what still leaks).
- Version 0.2 Track A (general-purpose offline core) is built in `src/umbra/` (`store/`, `measure/`, `view/`, `cli.py`) alongside the legacy v0.1 audit (`README.md`, "The package"). The plan is `PLAN.md`, the product design `sources/umbra_product_design_2026-11-16.ru.md`; what to take from Penumbra is `PORTING.md`.

## Read first, in this order

1. `README.md`: the goal, the eleven findings Umbra rests on (F1–F11) with numbers and sources, the vocabulary, and what
   Umbra must not promise.
2. `PLAN.md`: competitors, the three levels of "lie detection", the sanitisers by feasibility, the architecture,
   functions P0–P2, the order of work, venues for a paper.
3. `PORTING.md`: Penumbra modules, scripts, data and issues, with what to carry, adapt or leave.
4. `sources/`: the originals (the full plan and the reader-cost note in Russian, the scratch scripts with their
   output, the Umbra section of the project explanation).
5. In Penumbra, before touching KV code: `experiments/17_kv_line/README.md` and `FEASIBILITY.md`, the module docstrings
   of `penumbra/channels/kvcells.py` and `kvline.py`. Then `experiments/18_kv_relay/README.md` (the blind courier, F11).

## Decisions already made

| Decision | Source |
|---|---|
| The core of Umbra is the audit by three readers and the residual-leak report, not a lie detector. The lie-related functions are called "scan for hidden context" and "words vs latent" | `PLAN.md`, F3 |
| A `lie` mode exists only after the gate test passes (criterion written before computing) | `PLAN.md`, "Gate test" |
| The masks of P0 are `cut` and `reencode`; LEACE is a baseline, shown with its residual against a kernel reader | `PLAN.md`, F4 |
| Every mask ships with a report: residual for linear, k-direction, kernel and retrained readers with intervals, the receiver's change, and the words' row | `PLAN.md` |
| Runtime first: llama.cpp and GGUF (quantized models, an ordinary GPU). HuggingFace and the AVP format later (P2) | `PLAN.md` |
| Open-weight models with accessible states; training-free transfer needs the same model at both ends | Project explanation, section 3 |
| Three layers: core library (Python), services (runtime, API, MCP server), visual interface (React). Lower layers usable without the upper ones | Project explanation, section 3 |
| Two delivery forms from one code base: a local Docker image (the main form: tensors and secrets stay on the user's machine) and a hosted website. Weights are not in the image | Project explanation, section 3 |
| The MCP server: built-in chatbot, or a server the user connects from Claude. Still to decide with the lecturers | Project explanation, section 3 |
| Umbra must not help a model hide from probes; dual use is named in the paper | `PLAN.md` |
| Umbra lives in the Penumbra repository as the folder `umbra/` with its own package, tests and CI job; `umbra` does not import `penumbra`; Penumbra itself does not move into a subfolder | Team, 16 November 2026 (product design, decision 1) |
| The backend is one light service (`umbra serve`: API and runtime with one job queue), not Django | Team, 16 November 2026 (product design, decision 2) |
| Python (package, service, MCP server, CLI, and zero-JS self-contained HTML5 report renderer `view/html.py`) goes in `umbra/`; the React frontend goes in `umbra-website/`, Umbra's pages in `umbra-website/src/umbra/` where possible | Team, 17 November 2026 & v2.1 |

## Rules carried over from Penumbra

These worked in Penumbra (`docs/project_context.md` there has the full set); keep them unless the team changes them.

- **No GPU in CI or in agent runs on GitHub.** Everything must be testable through a mock backend. Code that needs the
  model must still import cleanly; tests that need it carry a `gpu` marker and run by hand. KV code can be tested on
  CPU against a tiny random-weights GGUF (`make_tiny_gguf.py`, see `PORTING.md`).
- **Every number in a report comes from a log or a saved file**, with its denominator and, where it is an estimate, an
  interval. State what was not run.
- **Write the criterion before the run.** Penumbra's KV-line pilot shows why: a 24-game mini-series pointed to an
  effect that the next 48 games did not confirm.
- **The log is a contract.** Old records must keep reading: add defaults, do not rewrite old logs.
- **Tensors, models and raw logs are not committed.** Small result files are.
- **Batch shape changes logits in llama.cpp.** Compare twins only when they were decoded in the same batch shape
  (`kvline.py`, "one batch per line block").
- **VRAM spills silently on the Windows laptop** (sysmem fallback). Keep a VRAM watch on for real runs.
- **Workflow:** one issue per branch, a PR with "What changed" and "How it was checked", the other teammate reviews.
  A new problem outside the current task goes into an issue, not into an unrelated PR. A change updates the docs that
  describe it, in the same PR.
- **Prose:** short concrete sentences, numbers with denominators. Repository docs in English; the team talks in
  Russian.

## Hardware and budget

- Laptop: RTX 5070, 8 GB, Windows. Fits Qwen3-4B Q4_K_M; Qwen3-32B does not fit.
- Qwen3-32B Q4_K_M runs on a Colab A100 (40 or 80 GB) through `experiments/13_pilot_32b/cloud.ipynb` in Penumbra.
  Rough cost in the project's notes: 12.5 Colab units an hour for an A100; about 105 units were left on 16 November
  (reader-cost note), shared with the Penumbra main batch.
- P0 needs no GPU units: the saved cells of the 72 KV-line games, CPU, and Qwen3-4B on the laptop for a second model.

## First steps (when the team says to start building)

1. Write the criteria of the gate test and of the three checks without a GPU (`PLAN.md`), before any computation.
2. Set up the package with a mock backend and CI that needs no model. Carry `kvcells.py` with its tiny-GGUF tests.
3. Build the reader library (difference of means, logistic, k directions, kernel, MLP) and make it reproduce
   `sources/kv_reader/results.txt` on the tensors of Penumbra's `kv-line-data` branch. Those numbers are the first
   regression test.
4. Build the twin builder from `kvline.py` without the Mafia parts: a user gives a context with a secret, Umbra makes
   the clean twin, forces the same message tokens, saves both sets of cells.
5. `scan`, `audit`, `mask` (`cut`, `reencode`, `leace`) and the JSON report. Then the HTML report page.
6. Second model and second secret: Qwen3-4B on the laptop (`configs/kv_line_4b.json` in Penumbra is the rehearsal),
   the gemstone or a fake passport number as the second secret.

## Open questions for the team

- The name of the scan in the product: "secret scan" or "role scan" depends on check 3 (is a gemstone secret readable
  from the line's cells?).
- The MCP form: built-in chatbot, server for Claude, or both.
- Which paper comes first and how much of Umbra goes into the ICLR workshop paper (due 1 February 2027) versus the
  tool paper (xAI 2027 demo track, 10 April 2027). Check the venues' dates again; they were read on 16 November.
- Licence and whether the repository is public (needed for JOSS and for a demo paper).
- What happens to issues #31–#36, #12 and #13 in Penumbra once this repository exists.
