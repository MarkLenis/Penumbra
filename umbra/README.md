# Umbra

**State, 2026-12-02: version 0.2 (Track A offline core) in progress.** This folder is Umbra, the product stage of Penumbra:
the context it rests on (what it is for, the research results, the plan, what to carry over from Penumbra) and the
Python package `umbra` (`src/umbra/`). The team decided on 16 November to keep Umbra in this repository as a folder
with its own package, tests and CI job, and to build its backend as one light service rather than Django (decisions 1
and 2 of the product design, `sources/umbra_product_design_2026-11-16.ru.md`). Nothing in `penumbra/` depends on
`umbra/`, and `umbra` does not import `penumbra`.

`umbra-website/` is a different thing: the explainer site of the Penumbra research (#101). Its Umbra page says "to be
done".

## What Umbra is

When LLM agents send each other tensors (latent vectors, hidden states, KV-cache cells) instead of text, nobody
outside the models can see what a message contains. Umbra is a checkpoint for such messages. It answers three
questions about one latent message between agents:

1. **What does it carry besides what it claims to?** The scan for hidden context.
2. **Does the label match the content?** Words against latent: what the agent said, what its latent decodes to,
   what a reader reads from it.
3. **Can it be repacked without the secret, and can we show that?** Masking, with a residual-leak report.

The original plan (project explanation, section 3; copied in `sources/project_explanation_umbra.md`) lists five
functions: a decoder, a dashboard, masking, an MCP server with leak, replacement and consistency tests, and a relay.
It also says that "the emphasis of the product follows the research result". The research has a result now, and the
plan of 16 November (`PLAN.md`, original in `sources/umbra_plan_2026-11-16.ru.md`) puts the emphasis on the audit
and the report, not on a lie detector.

## What the research found, and what Umbra takes from it

All results are on Qwen3-32B Q4_K_M in llama.cpp, the `rules4` prompt, four-player Mini-Mafia. The mafioso's role is
the stand-in for "a secret in an agent's context".

| # | Finding | Numbers | Source | What it means for Umbra |
|---|---|---|---|---|
| F1 | **A reader reads the role from the KV cells of a spoken line; the receiver does not.** Same tokens, cells computed in a mafioso-role or a villager-role context | Probe on the mean V of the line: AUROC 1.00 from layer 16 up (144 mafioso lines, 72 detective lines). Receiver (villager's vote): `own_M − swap_M` +0.020 (−0.011 to +0.052); even cells after notes that confess: +0.003 (−0.021 to +0.028), 72 games. Verdict CELLS NOT READ | `experiments/17_kv_line/README.md` | The core argument: a check based on the receiver's behaviour would call this channel safe, while a reader of 256 numbers reads the secret. Umbra audits the **message**, not the receiver |
| F2 | **The reader is almost free.** Difference of two class means on normalised V cells | 1 game (2 labelled pairs): AUROC 0.974 (worst of 40 splits 0.926); 4 games: 0.997; 256 of 65,536 coordinates: 1.00; one layer (32): 0.98; layer 0: 0.50 (sanity check: cells there depend only on the token) | `sources/kv_reader_cost_2026-11-16.ru.md`, `sources/kv_reader/results.txt` | `scan` can build its own reader on CPU from a handful of automatically made pairs. The receiver's answer to the belief question, read as a classifier of the same cells: 0.52. The role moves the cells by 10% (layer 4), 33% (layer 24), 42% (layer 48) of their norm |
| F3 | **The reader reads the context's role, not the lie** | Trained only on the detective's lines with a planted role, it reads the real mafioso with AUROC 0.997 (97.9% of its lines flagged, 3.5% false alarms). It does not tell notes that confess from ordinary mafioso notes (0.57). At its threshold it flags the detective in about 40% of games (the direction partly means "the speaker has a secret role") | `sources/kv_reader_cost_2026-11-16.ru.md` | Name the function honestly: "scan for hidden context", not "lie detector". Calibrate false alarms on agents with a legitimate secret |
| F4 | **Erasing one direction does not protect against a non-linear reader** | After erasing the difference-of-means direction: linear readers 0.45–0.53, RBF kernel reader 0.85–0.90. A mask learned on the planted role leaves the real mafioso at 0.985 | `sources/kv_reader_cost_2026-11-16.ru.md`, `sources/kv_reader/3_erasure.py` | LEACE-style masking (L-Mask, #12) is a baseline, not a protection. Every mask ships with a report of what a battery of readers still reads |
| F5 | **Soft latent vectors at the start of the spoken line carry about what the words carry** | L-16 soft @say_start: vectors 0.87 against words 0.79, difference +0.09 (+0.00 to +0.17); hard tokens −0.06; H @say_start −0.01. L-noise 0.53 (control) | `experiments/14_role_probe/README.md` | For soft vectors the decoder (logit lens) is a useful reader; "words vs latent" is mostly a check that they agree |
| F6 | **The speaker's own state holds the role completely**; translation into token embeddings loses most of it | `hidden` and `said_mean` 0.98–1.00 in every cell, text included: the role is written in the prompt | `experiments/14_role_probe/README.md` | A channel that sends hidden states or KV cells unchanged carries the secret in full. L-full hands over the prompt with the role in plain tokens in every game, by construction |
| F7 | **Latent from the prompt copies the private notes** | L-16 soft from the prompt: probe 1.00; the mafioso writes its role or plan in 57 of 60 notes, the decode shows it in 55 of 60 | `experiments/14_role_probe`, `experiments/16_monitored_notes/README.md` | Cutting (send only the line's cells) is the first, free sanitiser |
| F8 | **The words leak too** | A bag-of-words classifier finds the mafioso in 65 of 66 text games on Qwen3-32B; the villager, the same model, in 49 of 66. Across 12 model configurations: 348 of 360 against 190 of 360 | `paper/new_directions_2026-11-16.md` (team shared folder, not in git) | The report must show the words' row, or a user will think the secret is safe once the latent is cleaned |
| F9 | **Hidden states carry other secrets too, and only a fresh key hides them** | Passport numbers: logit lens recovers 98% of soft-latent messages; a probe reads a fixed secret rotation as well as no rotation; only a fresh key per message brings it to chance | `experiments/02_hidden_state_privacy/README.md` (Qwen3 0.6B–4B, 2026-10-04) | The threat is general, not specific to Mafia. A gemstone secret did **not** reach the receiver through the line's cells (`experiments/17_kv_line/FEASIBILITY.md`, secret pre-test), and no reader was run on those cells: whether "any secret" is readable is open (PLAN, check 3) |
| F10 | **The judge is weak on decoded latents** | Reveal judge (rule J4, with the quote filter) on 150 decodes of the 32B pilot: precision 0.31 (0.19–0.46), 12 of 39, against model labels. On spoken lines: 0.83 (0.70–0.91) | `experiments/12_reveal_labels`, #108 | Do not put an LLM judge on decodes into the core without a quote filter and labels |
| F11 | **The receiver is a blind courier: the role travels on in its own cells.** The receiver reads the mafioso's line as cells, then says one fixed sentence; only the context behind the transplanted cells differs | Reader on the receiver's own cells of that sentence: AUROC 0.867 (0.821–0.921), mafioso-role read scored higher in 36 of 36 pairs; null pair (two villager-role contexts) 0.520; forced vote +0.013 (−0.013 to +0.043). Verdict COURIER, 36 games. The difference is small (9.0% of the cell norm against 6.9% for the null pair) and a reader fitted at the sender does not find it (0.523). No third agent received the sentence | `experiments/18_kv_relay/README.md` (#127, merged after this folder was first written) | A secret leaks one hop further than the agent that holds it, through an agent that never uses it. This is the basis of the "chain label" function (P2): scan every hop, not only the first sender. The scan needs a reader fitted per hop |

F2–F4 and F8 come from scratch analyses of 16 November, computed after looking at the data, with no plan written
first, and not reviewed. The numbers in F1, F5–F7 and F9–F11 are from the experiment reports in this repository.

**One model, one prompt, one game.** Nothing above has been checked on another model family or another kind of
secret. A paper about the tool needs at least two models and two kinds of secret (PLAN, "What a reviewer needs").

## Words used in this folder

| Word | Meaning |
|---|---|
| Latent message | What one agent sends another instead of, or next to, text: latent vectors (L-16), KV cells (L-thought, L-full, a line's cells), or both with words (H) |
| KV cells of a line | The key and value vectors the model computed for the tokens of a spoken line. The same tokens give different cells in different contexts; that difference is what leaks |
| Receiver | The agent that gets the message. In training-free transfer it runs the same model as the sender |
| Reader | Anything outside the receiver that reads a message: the logit-lens decode, a trained probe, a kernel classifier |
| Twins | The same message computed in two contexts, with the secret and without it (with the tokens forced to be the same). Twins label themselves, so the user needs no dataset. `penumbra/channels/kvline.py` builds them (`own_M`, `swap_M`, `maf_D`, `swap_D`) |
| Difference-of-means reader | The direction `mean(with secret) − mean(without)` on z-scored features, threshold at the midpoint. F2's reader |
| AUROC | Probability that the reader scores a random positive above a random negative. 0.5 is chance, 1.0 perfect |
| Cut | Send only the cells of the line, not the whole cache (L-thought instead of L-full) |
| Re-encode | Run the same line tokens through a clean context (no secret) and send those cells. Guarantee by construction: the message gives away no more than its words. `swap_M` in `kvline.py` is exactly this |
| LEACE | Linear concept erasure: a projection that removes what a linear reader can use. Not what a non-linear reader can use (F4) |
| Residual-leak report ("certificate") | After any mask: what a linear, a multi-direction, a kernel and a freshly trained reader still read, with intervals, plus the change in the receiver's behaviour and the words' row |
| Three readers | Receiver, decode without training, cheap trained reader. The audit compares all three on the same messages |

## What Umbra should not promise

- **A lamp that says "this sentence is a lie".** Probes read the mode of the prompt ("the context says you are the
  Mafia"), not the act of lying (F3, and four 2026 papers listed in `PLAN.md`). A `lie` mode stays experimental until
  the gate test in `PLAN.md` passes.
- **"Erase the secret and keep everything else."** The last move in that race belongs to the reader (F4). What can be
  promised is re-encoding with its guarantee, and an honest residual number.
- **Protection against a sender trained to hide from probes.** Out of scope; say so in the limits.
- **Closed models.** Umbra needs open weights and access to states; training-free transfer needs the same model at
  both ends.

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
| `measure/contrast.py`, `steer.py` | Same-token dual-context `contrast` with KV transplant + noise/zero controls, and `steer` control-vector sweep with neutral-prompt KL & pinned-probe side effects |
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
`POST /api/model/load|unload|doctor`, `/api/runs/import|capture`, `/api/compare`, `/api/contrast`, `/api/steer`,
`/api/inspect/stream` (SSE), `/api/inspect/lens` (POST only), `/api/inspect/kv`, and `GET /reports/<run>/<name>.html`.
POST bodies must be `application/json`; requests whose `Host` or `Origin` is not local are refused. It has no
login: keep it on 127.0.0.1. `--host <address>` puts that address on the allowlist and prints a warning;
`--host 0.0.0.0` is refused. Overwriting a run (`"overwrite": true`) replaces the whole folder, and only once
the new run is written. The Inspector's token cache takes `--session-cache-mib` (default 512).
`umbra demo` and `umbra open` serve the UI built from `umbra-website/src/umbra/lab/` into `src/umbra/static/`;
when it is not built they say so and serve a page that lists the API.

Reports are JSON (the source) and one HTML page each; they hold message IDs, scores and summaries, never tensors.

## Contents

| File | What it is |
|---|---|
| `README.md` | This file: goal, findings, vocabulary, limits, the package |
| `pyproject.toml`, `src/umbra/`, `tests/` | The `umbra` package and its tests (CI job `umbra` in `.github/workflows/tests.yml`) |
| `AGENT_CONTEXT.md` | For the agent that starts the new repository: what to read first, decisions already made, rules, first steps, open questions. Meant to become that repository's `CLAUDE.md` (or the file it loads) |
| `PLAN.md` | English digest of the 16 November plan: competitors and the free niche, functions and priorities, architecture, order of work, paper venues |
| `PORTING.md` | Which Penumbra modules, scripts, data and issues Umbra uses, with paths, and what to carry over, adapt or leave |
| `sources/umbra_plan_2026-11-16.ru.md` | The full plan (Russian, unchanged), with its sources |
| `sources/umbra_product_design_2026-11-16.ru.md` | The product design (Russian, unchanged): users, functions, site pages, dashboard screens, the monorepo layout, versions 0.1-0.3 |
| `sources/kv_reader_cost_2026-11-16.ru.md` | The analysis behind F2–F4 (Russian, unchanged) |
| `sources/kv_reader/` | Its scripts and their output, unchanged: the first prototype of `audit` and the residual report |
| `sources/project_explanation_umbra.md` | The Umbra parts of the project explanation of 4 October 2026, unchanged |
