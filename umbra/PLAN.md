# Umbra: the MVP plan (v2.1 of 2 December 2026), digest

The plan is [`docs/plan_v2.1_2026-12-02.ru.md`](docs/plan_v2.1_2026-12-02.ru.md) (Russian, unchanged). This page is its
English digest, with the state of the work on 5 December 2026. Where the two disagree, the original wins, except for
the decisions under "Since 2 December" at the end. The plan of 16 November, which this one replaced, is in
[`docs/background/`](docs/background/).

## In one sentence

**Umbra** is an open lab for the hidden states and KV cache of GGUF models in `llama.cpp`: it captures activations
with a self-check, scores probes and control vectors with controls and confidence intervals, and measures what
quantization actually breaks.

Audience: engineers, ML engineers, `llama.cpp` users and interpretability researchers. Not people without code
(that, a one-click installer and Docker are v0.3+).

## Four questions it answers

1. **Does my probe read concept X, or the words, group leakage or noise?** `import` + `probe` + `erase`: grouped
   folds, bootstrap intervals, a TF-IDF text baseline, a layer-0 baseline, a permutation test corrected for picking
   the best of N layers, a battery of linear and non-linear readers, what is left after LEACE, and a sensitivity
   curve. Works on anyone's arrays (`.npy`, `.npz`, `.safetensors`) with no `llama.cpp` and no GPU.
2. **What does Q4_K_M break inside the model compared with F16?** `compare` on the same prompts in one `llama.cpp`:
   per-layer cosine and norm drift of the residual and KV, probe transfer (fitted on F16, tested on Q4), direction
   cosine and top-1 disagreement. The public argument of the launch; its criterion is written before the run (#174).
3. **Does my control vector work, and what does it break on the way?** `direction` checks the direction per layer
   with the probe's report card and exports a `.cvec.gguf`; `steer` sweeps its strength and measures the target
   shift, the KL on neutral prompts and pinned probes.
4. **What does a system prompt or hidden context change in the KV cells of the same text, and does the model use
   it?** `contrast` runs the same tokens in two contexts, reads the context from the KV and residual, and transplants
   the cells (with noise and zero controls). Honest expectation, from Penumbra's finding F1: an untrained model uses the
   words that transplanted cells carry, but its answer hardly follows the context behind them, so with the same tokens
   in both contexts the usual result is "the reader reads the context, the answer stays within the controls and the
   noise floor". `lens` projects layers into the vocabulary with a same-norm noise control.

## Five rules of the tool

1. **Self-check first.** `doctor` checks the capture invariants and measures the noise floor; its result and the
   model's hashes go into every run's manifest.
2. **A verdict in words, with its control next to it.** Every number has a denominator, a group interval and a
   control (words, layer 0, label permutation, noise). Three statuses: `reads`, `not_read_by_this_reader`,
   `not_checked`. Never "safe".
3. **llama.cpp's noise floor counts.** Batch shape and cell order move logits (~0.1 std on CUDA with Q4_K_M);
   `doctor` measures it as `max|Δlogits|/std(logits)`, and `contrast` keeps the batch shape equal.
4. **Reproducible runs, no tensors in reports.** Tensors live in `.safetensors` in the run folder; JSON and HTML
   reports are self-contained and hold none.
5. **The UI teaches automation.** Every screen shows the equivalent CLI command and a few lines of Python.

## What is not in the MVP, and where it went

| Left out | Where to | Why |
|---|---|---|
| The `Lie` tab | Penumbra's research site; maybe a `lie` preset in v0.3+ after PR #160 merges and a second model | Experiment 23: part A UNDECIDED, part B carried by the detective's role claims, part C FALSITY IN GENERAL with three caveats, one model |
| `umbra.comm`, live agents and the agents' room | v0.3 | F1: the context behind transplanted cells almost never changes a visible answer; costly to debug for a small audience. `contrast` with transplant stays |
| A chat playground with branching | v0.4 (the MVP has a light Prompt Inspector and a before/after on the Steering screen) | It would turn the MVP into a chat client |
| Gemma 3 | v0.3 (the MVP contract is Qwen3 and Llama 3.x) | Sliding-window KV with two sub-caches, no `layer_inp` (asking for it aborts the process), a 262k vocabulary |
| Quantized KV (`q8_0`, `q4_0`) and `slot.bin` files | v0.3 (the MVP reads `f16`/`f32`/`bf16` KV and refuses others with a clear error) | Those blob formats change between minor `llama.cpp` releases |
| Users without code, one-click installer, Docker | v0.3+ | The CUDA wheel on Windows is a barrier; the MVP offers `umbra demo` in a browser instead |
| A paper, five tutorials, a video | after the MVP (two tutorials and one live benchmark at release) | One strong result first |
| A UI for `seal` (HMAC) | legacy in the CLI | SHA-256 hashes in `run.json` cover reproducibility |
| `attn`, `attn_out`, `ffn_out` and arbitrary `ggml:<name>` as a contract | optional | Flash attention does not materialise some of them; the contract is `resid`, `logits`, `k`, `v`, `embed` |

## Architecture

- **Runtime: path A** (decided by the spike of 2 December, `docs/dev/SPIKE_DECISION.md`): `llama-cpp-python==0.3.37` and
  `ctypes`, no C shim. Main capture `cb_eval` + `ggml_backend_tensor_get` (1.66x slower on Qwen3-4B, 1.80x on
  Llama-3.2-3B); `layer_inp` is the fast path (0.99x / 1.16x) and the independent second check in `doctor`. The two
  agree bit for bit.
- **Package:** `store/` (run format v2), `measure/` (probe, score, erase, sensitivity, compare, direction, contrast,
  steer), `view/` (zero-JS HTML reports, lens, KV), `runtime/` (backends, capture, doctor, KV cells, control
  vectors), `serve/` (HTTP + SSE service, MCP, the client the CLI uses), `cli.py`. The core imports no `llama_cpp`.
- **One model in memory:** `serve`, `mcp` and the CLI do not each hold a copy; while `umbra serve` runs, the others
  send it their model work (`serve/client.py`).
- **Two repositories:** package content (Python, tests, docs) is edited only in Penumbra's `umbra/`;
  `MarkLenis/Umbra` receives it by `SYNC.md` and holds only the packaging shell (`LICENSE`, `.github/`, `tools/`, the
  `umbralab` lines of `pyproject.toml`). PyPI name `umbralab`, licence MIT, command `umbra`, `import umbra`.

## The UI (`umbra open`) and the tour (`umbra demo`)

Eight navigation items, ten screens: Models (with Doctor), Inspector, Runs, Probe, Compare, ContextKV, Directions
(with Steering), and Reports, Settings and Connect under the eighth item. Any other screen is refused at review.
`umbra demo` is a light Spotlight tour on a recorded demo pack, with no GPU: the screen darkens, one control is lit with
a short note, a click moves on. The tour's texts take their numbers only from the demo pack. Since 9 December it has
nine steps in the order of the defence talk and walks the recorded lie story. With a model loaded in `umbra open`, the Tour button
starts a live guide instead: the same order on the real model, no dimming, the control outlined and a card in a corner;
the person presses the buttons (`tour/tour.json`, `guide`).

## Tracks, issues and state on 5 December 2026

| Track | Issues | State |
|---|---|---|
| 0. Runtime spike | #165 | Path A chosen; the noise unit is named and the two state-blob constants explained (`docs/dev/SPIKE_DECISION.md`); the CPU spike moved into `spikes/00_capture/` and re-run here; re-run on the laptop on 5 December (`benchmarks/gpu_laptop_2026-12-05/`): capture paths and the generation slowdown confirmed, the noise floor, VRAM and cache times corrected |
| A. Offline core | #166 (acceptance) | PR #161; the 19-number KV-line regression passes 19 of 19, F1 reproduced from the CLI |
| B. Runtime | #167 (tiny GGUF tests in CI), #168 (pin 0.3.37), #169 (acceptance on the laptop and Colab) | PR #162; tiny Qwen3 and Llama 3 tests run in CI; #169: the laptop rows passed on 5 December (Qwen3-4B Q4_K_M and Q8_0, Llama-3.2-3B Q4_K_M and F16: `pytest -m gpu`, `doctor` 6 of 6, capture under 1.9x, the full cycle by hand; `benchmarks/gpu_laptop_2026-12-05/`); the A100 rows are left |
| C. Service, CLI, MCP | #34 (MCP v2, one model), #170 (acceptance with an agent) | PR #163; 14 MCP tools; CLI and MCP go through a running `umbra serve`; #170 needs a person |
| D. UI and tour | #171, #172, #173 | Built in `umbra-website/src/umbra/lab/` (see "Since 2 December"); the demo pack recorded on Qwen3-4B on 5 December (`demo/RECORDING.md`) |
| E. Packaging and launch | #174 (compare criterion), #175 (benchmark), #176 (packaging), #177 (PyPI name), #178 (checklist before going public) | #174 drafted in `benchmarks/compare/CRITERION.md`, thresholds not agreed; the rest after D or with a GPU |
| After the MVP | #179 (v0.3 backlog: Gemma 3, quantized KV, slot files, the `lie` preset) | |

**PR rules for agents (v2.1).** One stage, one PR (about 2,000 added lines or fewer, or say why). The repository's
rules apply: an issue first, the PR template, docs in the same PR. A criterion is written before any run whose
numbers are used. A track does not branch off the unmerged branch of the previous one until its gate passes (#161 to
#163 are accepted as they are, as a one-time exception).

**Human acceptance (estimate, not measured).** Gate 0: 0.5 h on the laptop. A: 3-4 h on CPU and the `kv-line-data`
tensors. B: 3-5 h and 2-3 A100 hours. C: 1 h. D: 3-4 h. E2: 3-5 h and 3-7 A100 hours. Condition 4: 2-3 h. In all
about 15-22 person hours and 5-10 A100 hours. Both teammates pass gates; by default 0, B, C and E2 are Mark's.

## Definition of done (all five)

1. `umbra doctor` and the full loop (`capture → probe → erase → compare → direction → steer → contrast → lens`) pass
   on real Qwen3 and Llama 3.x in Q4_K_M and F16 or Q8_0 (F16 on a Colab A100); unit, tiny and the tour's Playwright
   tests are green in CI.
2. `pip install umbralab` without `[runtime]` on a clean machine with no GPU opens `umbra demo` with a working tour
   and builds a full `umbra probe` report card from an imported `.npz` or CSV.
3. Penumbra is kept: the 19-number regression is green (run by hand on `kv-line-data`), `umbra-audit.html` and
   `umbra-app.html` keep working with the old `umbra serve` API and on recorded runs, v1 run folders still read.
4. 3-5 engineers or researchers outside the team (a) finish `umbra demo` in 3 minutes and explain a verdict with its
   controls, and (b) install the base package and run `import → probe` in 15 minutes (the CUDA wheel and `open
   model.gguf` separately, target 30 minutes).
5. One real, reproducible `F16 vs Q4_K_M` + `steer` report made by Umbra itself.

## Decisions v2 changed (section 10 of the plan)

| Before | In v2 | Decided | Dmytro agreed |
|---|---|---|---|
| `comm` (latent communication between agents) in the MVP (plan of 21 November) | moved to v0.3; `contrast` with KV transplant stays | plan v2, 2 December | yes, 2 December |
| The `Lie` tab back in the MVP (26 November) | removed; maybe a preset in v0.3+ | plan v2, 2 December | yes |
| The audience includes people without code (21 November) | engineers, ML engineers, researchers | plan v2, 2 December | yes |
| Main screen a chat playground with branching (21 November) | a light Prompt Inspector; playground in v0.4 | plan v2, 2 December | yes |
| Three model families, Gemma 3 included (21 November) | Qwen3 and Llama 3.x; Gemma 3 in v0.3 | plan v2, 2 December | yes |
| Repository rule: frontend in `umbra-website/`, where possible `umbra-website/src/umbra/` | the new UI in `umbra/web/` | plan v2, 2 December | yes; see "Since 2 December" |

## Open questions (section 12 of the plan), with the default until answered

| # | Question | Default |
|---|---|---|
| 6 | The public repository: whole history or one snapshot? | one snapshot |
| 12 | Thresholds of the `compare` criterion (0.95, -0.02, three A/A floors) and the prompt sets | the starting values (`benchmarks/compare/CRITERION.md`) |
| 13 | Metal in the install table with no Mac to test on | leave it out until someone checks it |
| 14 | Which of F1-F11 may be shown in the open repository before the paper | none with numbers |
| 15 | The date of the university project's hand-in, and what is shown there | the offline audit of Penumbra (`examples/penumbra`) and, if gate B passes, live `capture → probe` on Qwen3-4B |
| 16 | Does the Probe screen include parts of the old brief not in v2 ("Beyond words", paired records, confounded labels in Erase)? A Points screen? | no |

## Since 2 December

- **Where the UI lives.** The plan moves the new UI to `umbra/web/`. The project's standing instruction still says
  the frontend goes in `umbra-website/`, preferably `umbra-website/src/umbra/`, so the UI is being built in
  `umbra-website/src/umbra/lab/` and its build is written into `umbra/src/umbra/static/`, which `umbra serve` serves
  and the wheel carries. If the team wants `umbra/web/` after all, the move is a folder rename and one build path.
- **`umbra demo` is the tour** (answer 7 of 2 December). The command of PR #148 that wrote the site's recorded
  files was to become `umbra site-data`; the PR was closed unmerged on 9 December, so those files in
  `umbra-website/public/data/umbra/` are frozen and no command rebuilds them.
- **One model in memory** is done in PR #163 (`serve/client.py`): the CLI's model commands and `umbra mcp` send
  their work to a running `umbra serve`.
- **The capture spike** moved from `MarkLenis/Umbra` to `spikes/00_capture/` (#165); a branch in `MarkLenis/Umbra`
  removes it there and updates `SYNC.md`.
