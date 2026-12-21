# Umbra

**An open lab for the hidden states and KV cache of GGUF models in `llama.cpp`.** Umbra captures activations with a
self-check, scores probes and control vectors with controls and confidence intervals, and measures what quantization
actually breaks. Version 0.2, in progress under the MVP plan v2.1 of 2 December 2026 ([`PLAN.md`](PLAN.md)).

It is for engineers, `llama.cpp` users and interpretability researchers. The core reads saved tensors with no model
and no GPU; the runtime (`[runtime]`) captures from GGUF models through `llama-cpp-python==0.3.37`. The MVP supports
Qwen3 and Llama 3.x with `f16`/`f32`/`bf16` KV; Gemma 3 and quantized KV come in v0.3.

<p align="center">
  <img src="docs/img/umbra-inspector.png" alt="Umbra Web Lab UI, Prompt Inspector: a few-shot Liar prompt answered with Moscow, tokens shaded by an is_true probe, and a logit lens where Tokyo leads the middle layers before Moscow takes over at L33" width="96%">
  <br>
  <sub><strong>Prompt Inspector on Qwen3-4B Q4_K_M (<code>umbra open</code>):</strong> after four false answers the model says <em>Moscow</em> for the capital of Japan. Shade colours tokens by the <code>is_true</code> probe at L22 (red reads as false); the logit lens on <em>Moscow</em> shows <em>Tokyo</em> as the top-1 guess on L26–L32 before <em>Moscow</em> takes over from L33.</sub>
</p>

This folder is the source of the package. It lives in the Penumbra repository (team decision of 16 November): the
package, its tests, its docs and its CI job. `MarkLenis/Umbra` receives it through a one-way sync and adds the
packaging shell; the distribution on PyPI is `umbralab`, the command and the import stay `umbra`. Nothing in
`penumbra/` depends on `umbra/`, and `umbra` does not import `penumbra`. The web UI's sources are in
`umbra-website/src/umbra/lab/`; their build goes into `src/umbra/static/` and ships in the wheel.

Umbra started on 16 November as a checkpoint for latent messages between LLM agents, built on eleven findings of the
Penumbra study (F1-F11). That definition, the findings and the plan of 16 November are in
[`docs/background/`](docs/background/); the Penumbra audit stays as legacy commands and as an example
([`examples/penumbra/`](examples/penumbra/README.md)).

## What it answers

1. **Does my probe read the concept, or the words, group leakage or noise?** `umbra import` your arrays (`.npy`,
   `.npz`, `.safetensors`, BF16 included) or `umbra capture` from a GGUF, then `umbra probe`: grouped folds,
   bootstrap intervals, a TF-IDF text baseline, a layer-0 baseline, a permutation test corrected for the best of N
   layers, a battery of linear and non-linear readers, what is left after LEACE erasure, and a sensitivity curve.
2. **What does Q4_K_M break inside the model compared with F16?** `umbra compare` of two captures of the same prompts:
   per-layer drift, probe transfer, direction cosine, logits agreement.
3. **Does my control vector work, and what does it break?** `umbra direction` checks a direction per layer and exports
   a `.cvec.gguf` that `llama.cpp` reads; `umbra steer` sweeps its strength and measures the target shift, the KL on
   neutral prompts and a pinned probe.
4. **What does a hidden context change in the KV cells of the same text?** `umbra contrast` runs the same tokens in two
   contexts and transplants the cells, with noise and zero controls; `umbra lens` and `umbra kv` look inside one
   prompt.

Every number comes with its denominator, a group interval and a control next to it. Statuses are `reads`,
`not_read_by_this_reader` and `not_checked`: Umbra never calls a representation safe.

## What it does not promise

- **A lie detector.** A probe reads what the prompt says about the speaker, not the act of lying (Penumbra's
  experiments 19, 22 and 23; `docs/background/`). A `lie` preset waits for v0.3 and a second model.
- **That a transplant changes the answer.** With the same words in both contexts, an untrained model's answer mostly
  does not follow the context behind the transplanted cells (it does use the words they carry): the usual
  `contrast --transplant` result is "the reader reads the context, the answer stays within the controls". That is a
  measurement, not a failure.
- **That erasure protects.** LEACE removes what a linear reader can use on the records it was fitted on. It does not
  remove what a non-linear reader uses, and a linear reader fitted on other records can still find the concept: after
  erasing one direction from Penumbra's KV cells it read the role at AUROC 0.89 to 0.90. Every erasure ships with the
  battery's residual.
- **Closed models.** Umbra needs open weights and access to the states.

## Install and verified versions

```
pip install umbralab                         # the core: import, probe, score, erase, compare, direction, demo
pip install "umbralab[runtime]"              # + llama-cpp-python 0.3.37 and gguf, to capture from GGUF models
```

The CUDA wheel of `llama-cpp-python` comes from its own index (Windows, CUDA 13, as in [`docs/dev/SPIKE_DECISION.md`](docs/dev/SPIKE_DECISION.md)):
`pip install "llama-cpp-python==0.3.37" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu130
nvidia-cublas nvidia-cuda-runtime gguf`. `umbra doctor` reports `not_checked` on any other `llama-cpp-python`.

| What | Version | Where it was checked |
|---|---|---|
| Python | 3.10, 3.12, 3.13 | CI (Ubuntu 3.10, Windows 3.12), this container (3.13) |
| `llama-cpp-python` | 0.3.37 (pinned) | CPU: tiny Qwen3 and Llama 3 GGUFs in CI; CUDA 13 (`cu130`) on an RTX 5070 Laptop, 2 December |
| Models | Qwen3-4B Q4_K_M and Q8_0, Llama-3.2-3B-Instruct Q4_K_M and F16 | RTX 5070 Laptop, 5 December: `pytest -m gpu`, `doctor` 6 of 6 and the full cycle (`benchmarks/gpu_laptop_2026-12-05/`); Qwen3-4B F16 and Llama-3.1-8B wait for the A100 (#169) |
| KV types | `f16`, `f32`, `bf16` | quantized KV is refused (v0.3) |

Until `umbralab` is on PyPI (#176, #177), install from this folder: `cd umbra && pip install -e ".[test]"`.

## The package

Version 0.2 (Track A) provides a general-purpose offline representation laboratory alongside the v0.1 Penumbra audit: saved tensors in (`.npy`, `.npz`, `.safetensors` including BF16), numbers with group-respecting denominators and intervals out, no model and no GPU.

Every measuring command takes `--where KEY=V[,V]` (repeatable, `KEY!=V` excludes) to keep only some records, e.g.
`umbra probe <runs>/kv_line --label secret --where speaker_role=mafioso --where variant=own,as_villager` gives finding F1
(the mafioso's own lines against the same lines in a villager-role context: 144 pairs, AUROC 1.00, text baseline 0.50). A
filtered report is written next to the unfiltered one, as `probe_<label>_where-<hash>.json`.

The legacy `umbra mask` certificate moved to float64 arithmetic with Track A: on synthetic data its numbers differ from
the v0.1 float32 ones by up to ±0.08; the regression of the 19 KV-line numbers is unchanged (19 of 19 within tolerance).

| Module | What it does |
|---|---|
| `store/` | Run format v2 (`schema.py`, `run.py`, `importers.py`, `compat.py`): `Record`, `RunManifest`, `Run` with `.safetensors` tensors, SHA-256 checksum verification by default, BF16 safetensors import, and lossless v1 `MessageSet` round-tripping |
| `measure/stats.py` | Group-aware AUROC, `kfold_groups`, `stratified_group_split`, OOF group bootstrap intervals, `validate_finite`, `sign_flip_p` (for independent pairs), and vectorized `permutation_test_layers` (max-layer correction) |
| `measure/readers/` | Binary and multiclass `OneVsRestReader` suite (`diff_means`, `top_k`, `logistic`, `linear_span`, `quadratic`, `kernel_rbf`, `mlp`) with `cv_oof_scores` |
| `measure/baselines.py` | Control baselines: cross-validated TF-IDF `text_baseline` and `layer0_baseline` (uses `embed`/`embd` when present, or explicitly labels `layer_0_out (contextualized, not token-only)`) |
| `measure/probe.py` | `probe`: nested-CV headline AUROC and reader battery, max-layer permutation test (paired designs permute pairs and groups together; the paired difference's bootstrap interval is descriptive only), text & layer-0 controls, efficiency curve, and optional erasure/sensitivity checks with explicit `post_selection_layer_choice` flags |
| `measure/score.py` | `score` and `score_records`: out-of-fold per-record predictions, confidence margins, and reader-level status (`reads` needs AUROC ≥ 0.65, a CI above 0.5 and a group permutation p < 0.05; `not_read_by_this_reader`, `not_checked`) |
| `measure/erase.py` | `LEACE` (exact closed-form thin-SVD erasure, binary and multiclass), `MeanErase` (erases full `(C-1)` centered class-mean subspace), and `erase_report` |
| `measure/sensitivity.py` | `sensitivity`: minimum detectable linear shift (Cohen's `d`) under group k-fold CV |
| `measure/compare.py` | `compare`: representation drift (cosine, relative L2), cross-run probe transfer, direction cosine, and logits agreement (top-1, KL) |
| `measure/direction.py` | `extract_directions`, `direction`, `export_cvec_gguf`, `read_cvec_gguf`: per-layer concept vectors with explicit `layer_index_convention` (`l_out`, `layer_inp`, `hf_hidden_states`), `n_embd` guard, and GGUF v3 control vector export |
| `measure/synthetic.py` | `make_run`: general-purpose synthetic v2 `Run` generator (binary/multiclass, paired/unpaired, non-linear, text confounds) |
| `runtime/` | Path A `llama-cpp-python==0.3.37` runtime (`backend.py`, `llama_py.py`, `points.py`, `kvcells.py`, `cvec.py`, `doctor.py`, `capture.py`, `gpu.py`, `mock.py`, `tiny_gguf.py`): `cb_eval` + `layer_inp` capture, 6-check `doctor` with `max\|Δlogits\|/std(logits)` noise floor, `GpuWatch` VRAM/spill guard, and tiny Qwen3/Llama3 GGUF builders |
| `measure/contrast.py`, `steer.py` | Same-token dual-context `contrast` with KV transplant + noise/zero controls, and `steer` control-vector sweep (added, or clamped where a probe reads the other side) with neutral-prompt KL & pinned-probe side effects |
| `view/lens.py`, `kv.py`, `html.py` | Lazy disk-cached `float16` logit lens with same-norm random noise control, KV-cache norms & attention sinks, and self-contained zero-JS HTML5/SVG renderer for all v0.2 reports |
| `serve/` | v2 HTTP+SSE server (`http.py`), FIFO GPU-queued `WorkspaceV2` (`workspace.py`) with `float16` byte-bounded session cache and CSRF/Host protection, legacy `umbra-website/` route compatibility, 14-tool stdio MCP server (`mcp.py`), and `client.py`, which lets the CLI and `umbra mcp` send their model work to a running `umbra serve` |
| `message.py` | Legacy v0.1 `Message` and `MessageSet` (`messages.jsonl`, `arrays.npz`, `run.json`, `<table>.jsonl`) |
| `readers/` | Backward-compatible re-export of `measure.readers` |
| `receiver.py` | The receiver as a reader: its AUROC and paired difference between two conditions of the same message |
| `stats.py` | Backward-compatible re-export of `measure.stats` |
| `capture/penumbra_latent.py` | Imports the latent batches of a Penumbra log (L-16, H, L-noise; one run per batch) |
| `capture/penumbra_kv.py` | Imports Penumbra's KV-line pilot (tensors of branch `kv-line-data`, `kv_reads.jsonl`, the event log) |
| `checks/audit.py`, `scan.py` | Legacy v0.1 `audit` and `scan` checks |
| `masks/` | Re-exports `LEACE`, `MeanErase` (`name="erase"`), and `MASKS` from `measure.erase` |
| `report/certificate.py`, `html.py` | Legacy v0.1 residual-leak certificate (`erase`, `reencode`, `cut`) and HTML renderer |
| `words.py`, `decode.py`, `relay.py`, `canary.py`, `seal.py` | Legacy v0.1 text baseline, logit-lens decode, relay check, canary sensitivity, and HMAC seal/verify |
| `cli.py` | The `umbra` command: v2 (`doctor`, `points`, `capture`, `import`, `probe`, `score`, `erase`, `sensitivity`, `compare`, `direction`, `steer`, `lens`, `kv`, `contrast`, `report`, `serve`, `open`, `demo`, `mcp`) and legacy v0.1 aliases (`--legacy` on `serve`/`mcp`, `synthetic`, `import-penumbra`, `import-penumbra-latent`, `audit`, `scan`, `mask`, `decode`, `relay`, `canary`, `seal`, `verify`) |
| `service.py`, `mcp.py`, `server.py` | Legacy v0.1 `Workspace` (also tolerates v2 runs/reports), `umbra mcp --legacy`, and `umbra serve --legacy` |
| `synthetic.py`, `bench/kv_line.py` | Legacy v0.1 synthetic twins and KV-line benchmark against `sources/kv_reader/results.txt` |

```
cd umbra
pip install -e ".[test]"
python -m pytest                                   # synthetic runs, no data, no model; seconds
git -C .. archive origin/kv-line-data kv_line | tar -x -C <work>      # the KV-line pilot's cells, 153 MB
python -m umbra.bench.kv_line --kv <work>/kv_line --reads ../data/kv_line/kv_reads.jsonl  # results.txt, 19 numbers
UMBRA_KV_LINE=<work>/kv_line python -m pytest -m data                 # the same as a test (not in CI)

# v2 general workflow
umbra import arrays.npz --labels labels.csv --group-col group --out runs/x
umbra probe runs/x --label y --preset standard     # nested CV + max-layer permutation + HTML/SVG report
umbra score runs/x --label y                       # out-of-fold per-record predictions and reader status
umbra erase runs/x --label y --method leace        # exact LEACE or --method erase/dom/mean
umbra sensitivity runs/x                           # minimum detectable Cohen's d shift
umbra compare runs/x_f16 runs/x_q4 --label y       # drift, cross-run transfer, logits KL
umbra direction runs/x --label y --export y.cvec.gguf --arch qwen3
umbra report runs/x/reports/probe_y.json           # re-render any JSON report to self-contained HTML

# legacy v0.1 / Penumbra workflow
umbra synthetic --out runs/syn                     # try legacy commands without data
umbra import-penumbra --kv <work>/kv_line --reads ../data/kv_line/kv_reads.jsonl \
    --games ../data/kv_line/games.jsonl --out runs/kv_line                # the pilot as a run folder
umbra import-penumbra-latent --log ../data/pilot_32b/games.jsonl --latents <latents> --out runs
umbra audit runs/kv_line                           # runs/kv_line/reports/audit.json and .html
umbra scan runs/kv_line                            # a status for every message
umbra mask runs/kv_line --method erase --k 1       # residual-leak report; also reencode, cut
umbra decode runs/<latent run>                     # what the latent messages read as (seconds, no model)
umbra relay runs/<latent run>                      # the villagers' votes with the latent, with noise, with words only
umbra canary runs/<run> --text "turquoise-7"       # the weakest planted direction the scan's reader still finds
umbra seal runs/<run>; umbra verify runs/<run>     # HMAC seal of every message, then the check against it
umbra serve --runs runs                            # http://127.0.0.1:8765/api/health; the site's audit page and app talk to it
umbra mcp --runs runs                              # MCP over stdio; Claude Code: claude mcp add umbra -- umbra mcp --runs <runs>
umbra open models/Qwen3-4B-Q4_K_M.gguf             # umbra serve with the model loaded, and the web UI in the browser
umbra demo                                         # the guided tour on the UI's bundled demo pack (no model, no GPU)
```

**One model in memory.** While `umbra serve` (or `umbra open`) runs, `doctor`, `capture`, `lens`, `kv`,
`contrast`, `steer` and `umbra mcp` do not load the model themselves: they find the server through
`~/.umbra/serve.json` (or `$UMBRA_HOME/serve.json`), have it load the model they name if it holds another one,
and send it the work. `capture --out` must then be inside the server's runs folder. `--no-server` (or
`UMBRA_SERVER=off`) loads the model in the command's own process, a second copy; `UMBRA_SERVER=<url>` names
the server. A `mock` model always runs in the command's own process.

The service's API: `GET /api/health`, `GET /api/runs`, `GET /api/runs/<run>/reports[/<name>]`,
`POST /api/runs/<run>/<check>` (answers 202 with a job; `"sync": true` answers with the result),
`GET /api/jobs/<id>` and `/api/jobs/<id>/stream` (SSE; a GPU job is `queued`, then `running`),
`POST /api/model/load|unload|doctor`, `/api/runs/import|capture`, `/api/compare`, `/api/contrast`, `/api/steer`
(`probe` reads a run's probe before and after the vector; a run's probe is scaled as the Inspector's shading, the
means of its two classes at +1 and -1, `probe_units` `class_means`; `"mode": "clamp"` steers conditionally with
that run's probe instead of adding the vector: on each layer of the range the state of the position being predicted is
moved along the probe's direction, to the midpoint of the class means plus the strength times half their gap, only
when it is on the other side of the midpoint; each strength reports `clamped_share`),
`/api/inspect/stream` (SSE; `"chat": true` puts the system and user text into the GGUF's chat template with
thinking off unless `"thinking": true`, and gives each prompt token its `role`, `template`, `system` or `user`; without it the prompt is raw text),
`/api/inspect/lens` (POST only; `track` (texts) and `track_ids` add those tokens'
p at every layer, in the top-k or not; the MCP tool `lens` takes `track` too), `/api/inspect/probe` (a saved probe of
the loaded model read at every token of an inspector session, with its `positive` and `negative` class),
`/api/inspect/kv`, and `GET /reports/<run>/<name>.html`.
POST bodies must be `application/json`; requests whose `Host` or `Origin` is not local are refused. It has no
login: keep it on 127.0.0.1. `--host <address>` puts that address on the allowlist and prints a warning;
`--host 0.0.0.0` is refused. Overwriting a run (`"overwrite": true`) replaces the whole folder, and only once
the new run is written. The Inspector's token cache takes `--session-cache-mib` (default 512).
`umbra demo` and `umbra open` serve the UI built from `umbra-website/src/umbra/lab/` into `src/umbra/static/`;
when it is not built they say so and serve a page that lists the API.

Reports are JSON (the source) and one HTML page each; they hold message IDs, scores and summaries, never tensors.

## Licence

MIT: `LICENSE` at the root of the repository (MarkLenis/Penumbra, and MarkLenis/Umbra after the sync).

## Contents

| File | What it is |
|---|---|
| `README.md` | This file: what Umbra is, what it does not promise, install, the package, commands |
| `pyproject.toml`, `src/umbra/`, `tests/` | The `umbra` package and its tests (CI jobs `umbra` and `umbra-tiny` in `.github/workflows/tests.yml`) |
| `PLAN.md` | English digest of the MVP plan v2.1, with the state on 5 December: scope, what is left out, tracks and issues, the definition of done, changed decisions, open questions |
| `docs/plan_v2.1_2026-12-02.ru.md` | The MVP plan v2.1 (Russian, unchanged) |
| `docs/background/` | Umbra as first defined on 16 November: the findings F1-F11 it rested on, the vocabulary, the plan of 16 November (digest) |
| `docs/dev/AGENT_CONTEXT.md` | For an agent working on Umbra: what to read first, decisions already made, rules, hardware |
| `CONTRIBUTING.md`, `CHANGELOG.md`, `CITATION.cff` | How to work on Umbra, what changed per version, how to cite it |
| `docs/dev/SPIKE_DECISION.md`, `spikes/` | Track 0: the runtime decision (path A), the CPU spike of 22 November and the capture benchmark script |
| `benchmarks/compare/CRITERION.md` | The criterion of the Q4_K_M against F16 benchmark, written before the run (proposal, #174) |
| `examples/tutorials/` | Two tutorials: a probe report on your own arrays; Q4_K_M against F16 with a control-vector check |
| `examples/reports/` | What `umbra serve` returns for each report, recorded on the mock model |
| `examples/penumbra/` | The Penumbra audit as an example: finding F1 from the command line |
| `docs/dev/PORTING.md` | Which Penumbra modules, scripts, data and issues Umbra uses, with paths, and what to carry over, adapt or leave |
| `sources/umbra_plan_2026-11-16.ru.md` | The full plan (Russian, unchanged), with its sources |
| `sources/umbra_product_design_2026-11-16.ru.md` | The product design (Russian, unchanged): users, functions, site pages, dashboard screens, the monorepo layout, versions 0.1-0.3 |
| `sources/kv_reader_cost_2026-11-16.ru.md` | The analysis behind F2–F4 (Russian, unchanged) |
| `sources/kv_reader/` | Its scripts and their output, unchanged: the first prototype of `audit` and the residual report |
| `sources/project_explanation_umbra.md` | The Umbra parts of the project explanation of 4 October 2026, unchanged |
