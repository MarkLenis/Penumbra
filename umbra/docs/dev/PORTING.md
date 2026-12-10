# What to carry over from Penumbra

Paths are relative to the root of the Penumbra repository (`MarkLenis/Penumbra`, `main` at a2335aa, 16 November 2026).
"Carry" means copy and keep working as is; "adapt" means the idea and most of the code are useful but the module is
tied to Mafia and needs a game-free interface; "reference" means read it, do not copy it.

Penumbra itself stays where it is: the main batch (#17) and the result paper still run there. Copy, do not move.

## 1. Core: capture, twins, KV cells

| Path | What it does | Umbra component | Action |
|---|---|---|---|
| `penumbra/channels/kvcells.py` | llama.cpp KV-cache primitives: decode a token range, park cells in another sequence, shift, place, save and restore a sequence, parse the state blob into K and V per layer (`parse_state`, `export_kv`), bytes per cell. Needs a context with `kv_unified = True` | Capture, Sanitizers (`cut`, `reencode`) | **Carried** to `umbra/src/umbra/runtime/kvcells.py` (supports `0.3.16` & `0.3.37` blobs, `pack_state_with_kv`) |
| `penumbra/channels/latent.py` | `LatentEngine`: llama.cpp in process, latent steps (`latent_steps`, translation `identity`, `soft`, `hard`), logit lens (`lens_k`), `save_range` / `place_saved` for line cells, the numpy sampler (`sample`), the spoken line's hidden states (`line_states`, `said_states`). `LatentChannel`, `EngineTextChannel` are the game channels | Capture (llama.cpp), decoder (logit lens) | **Adapted** into `umbra/src/umbra/runtime/llama_py.py` (`LlamaPyBackend`, `cb_eval` & `layer_inp`) and `umbra/src/umbra/view/lens.py` (`logit_lens`, `lens`) |
| `penumbra/channels/kvline.py` | `KVReadChannel`: the twin builder of the KV-line pilot. Rebuilds a speaker's context with another role (`swap_role`, `as_villager`), forces the same tokens (`map_line`), takes the line's cells from each context (`own`, `swap`, `confess`, `as_mafioso`), places them in the listener's context and reads its answer (`voter_context`, `choice_probs`, `readout`). Writes `kv_reads.jsonl` and the mean K and V of every line to npz | TwinBuilder, `scan`, `mask` (`reencode` = the `swap_M` condition), Relay | **Adapted** into `umbra/src/umbra/measure/contrast.py` (`contrast`, `contrast_dataset`) and `LlamaPyBackend.kv_transplant` |
| `penumbra/channels/tensors.py` | Message IDs (`<game_id>:<n>`), message size in bytes per channel, saving and reading arrays by message ID (`save_game`, `load_game`, `read_tensor`; kinds: vectors, hidden, said) | `LatentMessage` | **Carry**, generalise the ID beyond games |
| `penumbra/channels/interface.py` | `Message`, `Channel.send(message, mode)`, `TextChannel`, channel codes and names | Relay, `LatentMessage` | **Adapt.** One `send()` for every channel is the pattern to keep |
| `penumbra/runtime/llm.py` | `LlamaBackend`, `ServerBackend` (llama-server), `MockBackend` (scripted, no model), sampling presets | Runtime service; mocks for CI | **Adapted** into `umbra/src/umbra/runtime/{backend,llama_py,mock}.py` (`Backend` protocol + `MockBackend` for CPU CI) |
| `penumbra/runtime/gpu.py` | `GpuWatch`: VRAM budget; on Windows also detects silent spill to system RAM | Runtime service | **Carried** to `umbra/src/umbra/runtime/gpu.py` (`GpuWatch` with `budget_gib`, Windows shared-memory spill polling, and CUDA 13 DLL discovery; wired into `capture`) |
| `experiments/17_kv_line/make_tiny_gguf.py` | Builds a random-weights Qwen3-like GGUF for CPU tests, no download | Tests | **Carried** to `umbra/src/umbra/runtime/tiny_gguf.py` (`make_tiny_qwen3`, `make_tiny_llama3`; runs in CI `umbra-tiny`) |
| `experiments/17_kv_line/feasibility.py`, `FEASIBILITY.md` | Transplant checks E1–E7 (positions, shift, batch-shape noise floor, layer-0 equality) | Tests, docs | **Carried** into `umbra/src/umbra/runtime/doctor.py` (`umbra doctor` 6 invariant checks + `noise_floor = max\|Δlogits\|/std(logits)`) and `tests/test_tiny_gguf.py` |
| `experiments/17_kv_line/secret_test.py` | The gemstone test: a secret word in the speaker's context, one line about the weather, the line's cells from four sources (`own`, `swap`, `none`, `neutral`), the listener picks one of 8 options | `scan` with a user's canary | **Adapt.** Check 3 of `docs/background/plan_2026-11-16.md` adds saving the mean K and V of the line here |

## 2. Readers and reports

| Path | What it does | Umbra component | Action |
|---|---|---|---|
| `umbra/sources/kv_reader/` (copied here from the team's shared folder) | Difference-of-means reader, sample-efficiency curve, layers and coordinates, receiver vs reader, erasure against linear, kernel and SVM readers, the game decision. Reads the tensors of branch `kv-line-data` | Reader, `audit`, Certificate | **Adapt.** Scratch code: hard-coded paths through `KV` and `READS` environment variables, not pyflakes-clean, computed after looking at the data. Rewrite as a library with tests; keep `results.txt` as the expected numbers |
| `penumbra/analysis/kv_relay.py` | The KV relay (experiment 18): a difference-of-means reader of the role at three places (sender's line, receiver's tail, receiver's next sentence), leave-one-game-out, label-swap test, null pair, cross-pair check, the verdict | Reader, `audit` per hop, chain label | **Adapt.** The cleanest reader code in the repository: written to a criterion before the run and tested (`tests/test_kv_relay_analysis.py`) |
| `penumbra/analysis/kv_line.py` | Paired contrasts per game with bootstrap intervals and sign-flip p (`contrast`, `boot_interval`, `sign_flip_p`), placebo and data-quality checks, the cache probe on mean cells (`load_cells`, `logreg_fit`), the verdict of a criterion written before the run | `audit` (receiver side), Certificate | **Adapt** the statistics; the conditions are the pilot's |
| `penumbra/analysis/role_probe.py` | Probe with the words as the baseline: TF-IDF of words against vectors, hidden states and the line's states; kernel ridge, leave-one-game-out or grouped folds, AUROC with a bootstrap over games, paired differences | Reader, `compare` | **Adapt.** "Vectors minus words on the same speeches" is the right shape for "does the latent carry more than the words" |
| `penumbra/analysis/lens.py` | What a latent message carries from its logit lens: service tokens, repeats, the role in the decode, top-1 probability; the 2 x 2 table "line gives away" x "latent gives away" | Decoder, `compare` | **Adapt** |
| `penumbra/analysis/reveal.py`, `reveal_prompt.txt` | LLM judge (llama-server or an OpenAI-style API, or a rule backend) that labels whether a line or a decoded latent gives the role away, with a quote filter | `compare` (text side) | **Reference.** Weak on decodes (precision 0.31, `experiments/12_reveal_labels`); the prompt is Mafia-specific |
| `penumbra/analysis/stats.py` | Bootstrap intervals over games, outcomes per batch | Certificate | **Carry** the bootstrap helpers |

## 3. Interfaces and services

| Path | What it does | Umbra component | Action |
|---|---|---|---|
| `penumbra/site/mcp_server.py`, `tools.py` | MCP server over stdio exposing read-only tools; every number returned with its denominator, interval and a link | MCP server (function iv) | **Adapt** the frame: tools become `scan`, `audit`, `compare`, `mask`, `verify` |
| `penumbra/site/guard.py`, `routes.py`, `meaning.py`, `chat.py` | The site guide: guardrails on a small local model (every number in an answer must come from a tool result), plain-code routes for clear requests, an embedding-based intent check | The chatbot form of the MCP server | **Reference**, carry `guard.py`'s "numbers only from tools" rule |
| `umbra-website/` | Static React + TypeScript + Vite site of the research, data from `penumbra/analysis/site_data.py`; already has an Umbra page ("to be done") | Visual interface, report page, function v of the website form | **Reference** for style and components; the research site stays in Penumbra |
| `penumbra/table/app.py`, `static/` | Flask game table with a live stream | Game replay in the interface | **Reference** |
| `docs/log_format.md` | The event-log contract | Event log | **Adapt**: keep the idea that the log is the contract and old records keep reading |
| `docs/site_design.md` | The site's design, honesty rules (every number from a data file) | Interface | **Reference** |

## 4. Data

| What | Where | Size, format | Used for |
|---|---|---|---|
| KV-line pilot log and reads, 72 games | `data/kv_line/games.jsonl`, `data/kv_line/kv_reads.jsonl` (in git) | JSONL | The receiver side of the audit (F1) |
| Mean K and V of every transplanted line, per variant | Branch `kv-line-data`, `kv_line/tensors/<game_id>.npz` (72 files; not meant to be merged). `git archive origin/kv-line-data kv_line \| tar -x` | float16, layers x width (64 x 1,024 on Qwen3-32B), means over the line's tokens | Every reader number in F2–F4. **The first test set for Umbra** |
| KV relay, 36 games: log and reads | `data/kv_relay/games.jsonl`, `data/kv_relay/kv_reads.jsonl` (in git) | JSONL | F11 |
| KV relay cells: the lines' and the receiver's own | Hugging Face `PenumbraAdvAI/Penumbra`, `kv_relay/data/logs/kvline/` (72 files, about 300 MB) | npz, as in the pilot, plus `relay/<game_id>.npz` | F11; a second test set (two hops) |
| Gemstone pre-test on Qwen3-32B | Branch `kv-line-data`, `kv_line/secret/` | JSONL and reports, no cells | The canary test (check 3 of the plan) |
| 32B pilot log and judge labels | `data/pilot_32b/games.jsonl`, `data/pilot_32b/labels.jsonl` (in git) | JSONL | `compare`, the gate test for `lie` |
| 32B pilot arrays (vectors, hidden, said) | Team Hugging Face repository `PenumbraAdvAI/Penumbra`, folder `pilot_32b` (`data/logs/latents/*.npz`, 223 files) | npz by message ID (`channels/tensors.py`) | F5, F6; the gate test (`said_mean`) |
| Main batch checkpoint, monitored notes | Same Hugging Face repository, folders `main/`, `monitored_notes/` | Logs and npz | More messages for readers |
| Hand and model labels of decodes | `experiments/12_reveal_labels/logs/` | JSONL | Judge evaluation |

Tensors, models and `data/logs/` are git-ignored in Penumbra; keep that rule in Umbra.

## 5. Issues of stage 4

Open in Penumbra on 16 November 2026. Close or move them when the new repository takes the work over.

| Issue | Title | Plan function |
|---|---|---|
| #31 | Umbra core library: channels, decoder, probes, masking, replacement tests | Core |
| #32 | Umbra decoder: turn a latent message into text a person can read | Decoder (part of `compare`) |
| #33 | Umbra masking and relay, with or without masking | `mask`, Relay |
| #34 | Umbra MCP server: leak scan, replacement test, consistency check | MCP server |
| #35 | Docker image for local use | Docker |
| #36 | Hosted website: recorded games and small live runs | Site with live runs |
| #12 | L-Mask channel: erase the role direction before sending | `leace` sanitiser (baseline) |
| #13 | Replacement controls: zeros, a villager's message, the Mafia's own message from another game | `replace` test |

## 6. What not to carry

- `third_party/llm-mafia-game` and `penumbra/mafia/`: the game. Umbra uses recorded games as demo data, not the engine.
- `third_party/LatentMAS`: `latent.py` reimplements its latent step on llama.cpp; Umbra does not need the PyTorch code.
- `configs/`, `penumbra/batch.py`: the study's batch runner. Take the habit (fixed seeds, refuse to resume a run whose
  settings changed), not the code.
- The model-selection and main-batch experiments (`experiments/05`–`16` except 14): Penumbra's research.
