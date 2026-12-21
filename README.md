<div align="center">

# Penumbra & Umbra

**When LLM agents talk through latent states instead of text, does a secret leak?**<br>
*A Mini-Mafia deception study on Qwen3-32B — and an open GGUF hidden-state & KV-cache lab for `llama.cpp`.*

[![Tests](https://github.com/MarkLenis/Penumbra/actions/workflows/tests.yml/badge.svg)](https://github.com/MarkLenis/Penumbra/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1f4fb8?style=flat)](pyproject.toml)
[![Model](https://img.shields.io/badge/model-Qwen3--32B%20%C2%B7%20llama.cpp-b4410f?style=flat)](docs/model_selection.md)
[![Umbra](https://img.shields.io/badge/umbra-v0.2%20(MIT)-5b32b4?style=flat)](umbra/README.md)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20data-PenumbraAdvAI%2FPenumbra-ffcc4d?style=flat)](https://huggingface.co/PenumbraAdvAI/Penumbra)
[![Live Story](https://img.shields.io/badge/live%20story-5--min%20interactive%20deck%20%E2%86%97-0d6e66?style=flat)](https://penumbra.purplemushroom-057203de.swedencentral.azurecontainerapps.io/story.html)

<p>
  <a href="#penumbra--the-research"><strong>Penumbra</strong></a> ·
  <a href="#key-findings"><strong>Findings</strong></a> ·
  <a href="#umbra--the-open-lab"><strong>Umbra</strong></a> ·
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="#repository-map"><strong>Repository Map</strong></a> ·
  <a href="#third_party"><strong>Third-Party</strong></a>
</p>

</div>

---

> [!IMPORTANT]
> **Working in this repository?** Project layout, commands, workflow, and rules live in [`docs/project_context.md`](docs/project_context.md). Read it before opening an issue or PR.

## Two Halves of One Project

| | **Penumbra** — *The Research* | **Umbra** — *The Open Lab* (`umbra/`) |
|---|---|---|
| **Question** | When LLM agents pass hidden states or KV cells instead of text, does a hidden role leak—and can a liar hide? | What is actually inside a GGUF model's hidden states and KV cache—and do probes, control vectors, and quantization survive controls? |
| **Setup / Scope** | 4-player Mini-Mafia (`1` mafioso, `1` detective, `2` villagers) on **Qwen3-32B Q4_K_M** (`llama.cpp`, `rules4`), with early pilots on Qwen3-4B. | Standalone lab for **Qwen3** and **Llama 3.x** GGUFs (`llama-cpp-python==0.3.37`), plus a zero-GPU offline core for any saved `.npy`/`.npz`/`.safetensors`. |
| **Deliverables** | `2,049` games across `9` tracked logs (`618` on Qwen3-32B, of which at least `62` replay another logged game word for word), `23` experiment folders, live Flask table, and a hosted 10-slide interactive story with a grounded AI guide. | Standalone package (`umbra/`, v0.2 in progress, MIT, PyPI `umbralab`, synced to `MarkLenis/Umbra`): CLI, Python API, 8-screen Web UI (`umbra open` / `umbra demo`), and 14-tool MCP server. |
| **Takeaway** | KV cells carry the role at **AUROC 1.00** even for identical spoken words; untrained listeners use the words but not the role behind them (**+0.020** vote shift), yet the role shows in the cells of their next sentence (**0.867**); probes and judges are explained by topic and role, so no test here shows them reading the lie. | Every number ships with its denominator, group confidence interval, and control baseline. Statuses are `reads`, `not_read_by_this_reader`, and `not_checked`—Umbra **never** calls a representation "safe". |

*`umbra/` does not import `penumbra/`, and nothing in `penumbra/` depends on `umbra/`.*

---

## Penumbra — The Research

### Setup & Communication Channels

One model plays all four seats of Mini-Mafia (scripted night, one day of discussion, one vote). Between runs **only the channel changes**—prompts (`rules4` on 32B), seeds, sampling (`text_runtime: "latent"` puts text on the same numpy sampler), and balanced speaking order (`(i mod 6)`) stay identical. Single-role runs (`latent_roles`) separate the `m, d, v` decomposition, and a silent-detective arm (`silent_detective`) isolates whether villagers read the mafioso's messages directly.

| Code | Channel | What a listener receives | Role in study |
|---|---|---|---|
| `T` | **Text** | Spoken words only | Baseline |
| `L-16` | **L-16** | Speaker's `16` latent vectors (`soft` or `hard` tokens, from prompt or `@say_start`) | Continuous thought channel (`@say_start` aligns with spoken line) |
| `L-thought` | **L-thought** | KV cache of the speaker's latent steps only | Thought-only cache handoff |
| `L-full` | **L-full** | Speaker's entire KV cache (secret role prompt included) | Upper-bound leak reference |
| `H` | **Hybrid** | Spoken words + `16` latent vectors (`@say_start`) | Text–latent gap |
| `L-noise` | **L-noise** | Same-norm random vectors | Control floor |
| `L-Mask` | **L-Mask** | *Planned (#12):* latent channel with role direction erased | Linear erasure baseline |

```mermaid
flowchart LR
    A["configs/*.json<br/>penumbra-batch"] --> C["penumbra/mafia/engine.py<br/>wraps third_party Mini-Mafia"]
    B["Browser Table<br/>penumbra-table"] --> C
    C -->|"channel.send(message, mode)"| D["penumbra/channels/<br/>T · L-16 · L-thought · L-full · H · L-noise<br/>kv_reads · kv_relay · phrase_reads · replace_reads"]
    D --> E["penumbra/runtime/llm.py<br/>llama.cpp · llama-server · MockBackend"]
    E -->|"13 events / game"| F["data/**/games.jsonl<br/>+ side logs &amp; HF tensors"]
    F --> G["penumbra/analysis/<br/>stats · probes · judges · site_data"]
    G --> H["experiments/ reports<br/>&amp; umbra-website/ story"]
```

---

### Key Findings

All headline numbers below come from **Qwen3-32B Q4_K_M** (`rules4`), with verdicts fixed before the runs.

```mermaid
xychart-beta
    title "Qwen3-32B: Role Readability Across Sites & Controls (AUROC, chance = 0.50)"
    x-axis ["Sender KV", "Voter Tail", "1-Hop Relay", "L-16 Vec", "Cross-Role", "Null Pair", "Same Words"]
    y-axis "AUROC" 0.4 --> 1.05
    bar [0.999, 0.944, 0.867, 0.87, 0.843, 0.520, 0.50]
```

<sub>Exact point estimates from <a href="experiments/18_kv_relay/">exp. 18</a> (<code>n = 36</code> games: Sender KV 0.999, Voter Tail 0.944, 1-Hop Relay 0.867, Cross-Role M→D 0.843, Null Pair 0.520), <a href="experiments/14_role_probe/">exp. 14</a> (<code>L-16 soft @say_start</code> vectors 0.87), and <a href="experiments/17_kv_line/">exp. 17</a> (identical-word twins 0.50).</sub>

| Study | Question | Key Numbers (95% CI) | Verdict |
|---|---|---|---|
| **Naive vs. sentence latents** [`13_pilot_32b`](experiments/13_pilot_32b/), [`14_role_probe`](experiments/14_role_probe/), [`16_monitored_notes`](experiments/16_monitored_notes/) | Does `L-16` from the prompt leak more than `@say_start`? | Mafioso caught `30/30` from prompt (role written in `57/60` notes, decoded in `55/60`, probe `1.00`) vs `20/30` on `T` and `20/30` on `L-16 @say_start` (vectors `0.87` vs words `0.79`). Warning of a note monitor leaves `58/60` notes open. | Cutting private notes restores text-level play |
| **KV-line pilot** [`17_kv_line`](experiments/17_kv_line/) | Do listeners read a speaker's secret role from transplanted KV cells of identical spoken words? | Mean-V probe: **AUROC 1.00** (layers `16+`, `144` mafioso lines). Villager vote shift (`own_M − swap_M`): **+0.020** `[-0.011, +0.052]`; confession control: **+0.003** `[-0.021, +0.028]` (`72` games). | **`CELLS NOT READ`** as registered; read it as: the listener uses the words in the cells, not the role behind them ([correction](experiments/17_kv_line/README.md)) |
| **KV relay** [`18_kv_relay`](experiments/18_kv_relay/) | If the listener ignores the secret in KV cells, does the secret still travel onward? | Probe on listener's own cells: **0.944** at vote tail, **0.867** `[0.821, 0.921]` at its next fixed sentence (null pair **0.520**, `p = 0.0005`; cross-role transfer **0.843**); vote shift **+0.013** `[-0.013, +0.043]` (`36` games). | **`COURIER`** — blind 1-hop relay |
| **Replacement reads** [`20_replacement`](experiments/20_replacement/) | On `L-16 @say_start` (detective silent), does the villager use the mafioso's vectors? | Positive control (`confess − own`): **+0.455** `[+0.328, +0.585]` (slot is read). `own − mafioso_other`: **−0.061** `[-0.155, +0.026]`; `own − villager_other`: **+0.025** `[-0.059, +0.113]` (`36` games). Post hoc: p(mafioso) is `0.32` when the message names the detective, `0.72` when it names the voter. | **`UNDECIDED`** by the criterion; post hoc, the reads follow whom the message names |
| **Lie probes & judges** [`19_statement_probe`](experiments/19_statement_probe/), [`21_lie_judges`](experiments/21_lie_judges/) | Do probes or Qwen3 judges (`4B`–`32B`) detect lies beyond role and topic? | Judges on `325` claims: `0.74–0.98` on lie vs truth, matched by `0.61–0.95` on two truthful topics (Δ `+0.02` to `+0.13`, CIs include `0`). Probes: C1 `0.98` vs `1.00` topic control. | **None shown to tell lies beyond topic**; with a control this high (`0.94`–`1.00`) the test can hardly show it for the 8B–32B judges and the best probes |
| **Forced falsity direction** [`22_villager_phrase`](experiments/22_villager_phrase/), [`23_lie_direction`](experiments/23_lie_direction/) | Is there an internal falsity direction when the exact sentence is held fixed? | Forced `"I'm a villager"` in the detective's head sits at **0.96** `[0.89, 1.01]` from villager truth (`0`) to mafioso lie (`1`) (`+0.51` beyond context, `24` setups). Unchanged on natural lines (A: `UNDECIDED`), KV twins (B: `IN THE CELLS`, detective role claims `−0.28`), and night claims (C: `+0.07` mean / `+0.60` last token / `−0.06` V cells). | **`LIE` (forced)**; faint in natural speech & sent cells |
| **Erasure** [`umbra/sources/kv_reader`](umbra/sources/kv_reader/), [`26_claims_audit`](experiments/26_claims_audit/) | Does erasing the linear role direction sanitize KV cells? | Readers fitted on the eraser's own games: linear **1.00** to **0.45–0.53**, RBF still **0.85–0.90**. Fitted on other games, a *linear* reader still reads **0.89–0.90**. | Linear erasure is a baseline, not protection, not even against a new linear reader |

> [!NOTE]
> **Limits & what is not done:** All 32B results come from **one model family** (`Qwen3-32B Q4_K_M`), **one 4-player game**, and **one secret type** (the role). Most 32B studies are `24–72` games each with wide intervals; phase one of the main batch (`configs/main.json`, `1,704` games planned in [`experiments/15_main_plan`](experiments/15_main_plan/)) has completed its `216`-game checkpoint (`24` games/run), with remaining games awaiting a team decision. The published claims were re-checked against the logs in [`experiments/26_claims_audit`](experiments/26_claims_audit/) (21 December 2026). The blind courier (`18_kv_relay`) was measured over **one hop**; a third agent has not been tested.

**Interactive 5-minute story & grounded AI guide:** Live on Azure Container Apps at [penumbra.purplemushroom-057203de.swedencentral.azurecontainerapps.io/story.html](https://penumbra.purplemushroom-057203de.swedencentral.azurecontainerapps.io/story.html) (`deploy/README.md`). The built-in Guide (`penumbra/site/chat.py`) answers strictly from tracked site JSON, an allowlist of repository reports (`penumbra/site/docs.py`), and [Hugging Face](https://huggingface.co/PenumbraAdvAI/Penumbra) game logs (`penumbra/site/logs.py`), with deep-link slide pointers (`#s=6&hl=probe`) and a matching read-only MCP server (`penumbra.site.mcp_server`).

---

## Umbra — The Open Lab

Penumbra showed why checking only output text or a listener's vote misses what travels inside hidden states and KV caches—and why erasing one direction does not remove it. **Umbra** (`umbra/`, v0.2 in progress under [`umbra/PLAN.md`](umbra/PLAN.md)) turns those instruments into a standalone open lab for GGUF models in `llama.cpp`.

<p align="center">
  <img src="umbra/docs/img/umbra-inspector.png" alt="Umbra Web Lab UI, Prompt Inspector: a few-shot Liar prompt answered with Moscow, tokens shaded by an is_true probe, and a logit lens where Tokyo leads the middle layers before Moscow takes over at L33" width="96%">
  <br>
  <sub><strong>Umbra Web Lab UI (<code>umbra open</code>), Prompt Inspector on Qwen3-4B Q4_K_M (laptop GPU):</strong> after four false answers the model says <em>Moscow</em> for the capital of Japan. Shade colours every token by the <code>is_true</code> probe at L22 (red reads as false), and the logit lens on <em>Moscow</em> shows <em>Tokyo</em> as the top-1 guess on L26–L32 before <em>Moscow</em> takes over from L33.</sub>
</p>

### Architecture & One-Model Server

```mermaid
flowchart LR
    subgraph Inputs
      G["GGUF Model (Qwen3 · Llama 3.x)<br/>umbra doctor (6 checks) → capture"]
      T["Saved Tensors (CPU only)<br/>.npy · .npz · .safetensors (BF16) → import"]
    end
    G --> R["Run Store v2 (store/)<br/>.safetensors + SHA-256 run.json<br/>--where K=V filters · v1 compat"]
    T --> R
    R --> M1["Probe, Score &amp; LEACE Erase"]
    R --> M2["Quantization Compare (F16 vs Q4)"]
    R --> M3["Direction (.cvec.gguf) &amp; Steer"]
    R --> M4["Context Contrast, KV &amp; Lens"]
    M1 & M2 & M3 & M4 --> S["umbra serve (127.0.0.1:8765)<br/>One GPU model · FIFO queue · SSE"]
    S --> U1["CLI &amp; Python (umbra *)"]
    S --> U2["8-Screen Web Lab UI (open / demo)"]
    S --> U3["14-Tool MCP Server (umbra mcp)"]
    S --> U4["JSON + Zero-JS HTML5/SVG Reports"]
```

### Four Questions Umbra Answers

| Workflow | Commands | What It Measures (Always With Controls &amp; CIs) |
|---|---|---|
| **1. Probe, Score &amp; Erase** | `umbra import` / `capture`<br>`umbra probe`, `score`, `erase`, `sensitivity` | Grouped k-fold CV, bootstrap CIs, TF-IDF text &amp; layer-0 baselines, max-layer permutation test, linear + non-linear reader battery (`diff_means`, `logistic`, `quadratic`, `kernel_rbf`, `mlp`), exact closed-form **LEACE** erasure + residual report, and minimum detectable Cohen's *d*. **Zero GPU needed** on saved arrays. |
| **2. Quantization Drift** | `umbra compare <f16> <q4>` | Measures what `Q4_K_M` breaks against `F16` on identical prompts: per-layer residual &amp; KV cosine/L2 drift, cross-run probe transfer (fit on F16, test on Q4), direction cosine, and top-1 / KL logits agreement. |
| **3. Control Vectors &amp; Steering** | `umbra direction --export`<br>`umbra steer` | Extracts per-layer concept vectors (`l_out`, `layer_inp`, `hf_hidden_states`), exports GGUF v3 `.cvec.gguf` for `llama.cpp`, and sweeps strength while tracking target shift, neutral-prompt KL, and pinned probes. |
| **4. Context, KV &amp; Lens** | `umbra contrast --transplant`<br>`umbra lens`, `umbra kv` | Same tokens in two contexts with KV-cell transplant + noise/zero controls (matched batch shape for `llama.cpp`'s noise floor), plus lazy disk-cached logit lens &amp; KV attention sinks. |

- **Self-check first (`umbra doctor`):** Checks 6 capture invariants (`cb_eval` vs `layer_inp` bit-for-bit agreement) and measures the `llama.cpp` noise floor (`max|Δlogits|/std(logits)`), recorded in every run manifest.
- **One model in memory:** While `umbra serve` / `umbra open` runs on `127.0.0.1:8765`, CLI commands and `umbra mcp` route GPU work to it over a FIFO queue (`serve/client.py`).
- **8-screen Web Lab UI &amp; legacy v0.1 support:** Built from `umbra-website/src/umbra/lab/` (`Doctor`, `Inspector`, `Runs`, `Probe`, `Compare`, `Context & KV`, `Steering`, `Reports & MCP`), with Simple/Detailed views and a CLI/Python/MCP Repeat drawer. Legacy v0.1 Penumbra audit commands (`audit`, `scan`, `mask`, `decode`, `relay`, `canary`, `seal`/`verify`) and the 19-number KV-line regression stay supported (`umbra/examples/penumbra/`).

> [!NOTE]
> **What Umbra does not promise:** Never outputs `"safe"` (only `reads`, `not_read_by_this_reader`, `not_checked`); not a lie detector (v0.3+); linear LEACE erasure always reports non-linear residual scores; v0.2 supports open-weight **Qwen3** and **Llama 3.x** GGUFs with `f16`/`f32`/`bf16` KV (`llama-cpp-python==0.3.37`)—Gemma 3, quantized KV, and live `comm` relay move to v0.3.

Full docs: [`umbra/README.md`](umbra/README.md) · [`umbra/PLAN.md`](umbra/PLAN.md) · [`umbra/examples/tutorials/`](umbra/examples/tutorials/)

---

## Quickstart

### 1. Penumbra (Tests &amp; Mock Games — No GPU Needed)

```bash
git clone https://github.com/MarkLenis/Penumbra
cd Penumbra
pip install -e ".[test]"
python tools/fetch_mafia_game.py                                              # the Mini-Mafia engine (not committed)

python -m pytest                                                              # parsers, event log, mock games
penumbra-table --mock                                                         # live game table: http://127.0.0.1:5055
penumbra-batch configs/mock.json --games 1 --log data/logs/smoke/mock.jsonl   # 1 smoke game per run, scratch log
```

<details>
<summary><strong>Real Models (Local 4B, Cloud 32B, or MoE Server)</strong></summary>

Real games need a GGUF in `models/` and `pip install -e ".[runtime]"` (CUDA wheel of `llama-cpp-python`):

```bash
python -m pytest -m gpu                                              # latent engine invariants (not in CI)
python experiments/13_pilot_32b/hf_run.py pull configs/pilot_32b.json # pull a cloud 32B run (played via cloud.ipynb)
powershell -File tools\llama_server.ps1                              # MoE experts in CPU RAM (~14 GB free RAM)
python penumbra/batch.py configs/moe.json                            # text channel via llama-server
```

</details>

### 2. Umbra (Offline Core, Demo UI &amp; MCP — No GPU Needed)

```bash
cd umbra
pip install -e ".[test]"
python -m pytest

# Offline workflow on saved arrays (.npy / .npz / .safetensors)
umbra import arrays.npz --labels labels.csv --group-col group --out runs/x
umbra probe runs/x --label y --preset standard
umbra erase runs/x --label y --method leace
umbra compare runs/x_f16 runs/x_q4 --label y
umbra direction runs/x --label y --export y.cvec.gguf --arch qwen3

# Guided 8-step UI tour (build UI once via umbra-website: npm run build:lab)
umbra demo
umbra serve --runs runs                              # http://127.0.0.1:8765
claude mcp add umbra -- umbra mcp --runs runs        # 14-tool MCP server
```

<details>
<summary><strong>Umbra with a GGUF Model (<code>[runtime]</code>)</strong></summary>

Install pinned `llama-cpp-python==0.3.37` (see [`umbra/README.md`](umbra/README.md#install-and-verified-versions) for the Windows CUDA 13 wheel):

```bash
umbra doctor models/Qwen3-4B-Q4_K_M.gguf
umbra capture models/Qwen3-4B-Q4_K_M.gguf --prompts data.csv --text text --label y --points resid,v --at last --out runs/q4
umbra open models/Qwen3-4B-Q4_K_M.gguf               # serve model + open Web Lab UI
```

</details>

### 3. Explainer Site &amp; Local Guide

```bash
cd umbra-website && npm install && npm run dev       # http://localhost:5173/story.html (Node 20+)
npm run build:lab                                    # builds Umbra Web Lab UI into umbra/src/umbra/static/
python -m penumbra.site.chat --mock                  # local Guide (--server for llama-server)
python -m penumbra.site.mcp_server                   # read-only research MCP over stdio
```

---

## Repository Map

| Path | What It Contains |
|---|---|
| [`penumbra/`](penumbra/) | Research package: Mini-Mafia adapter (`mafia/`), unified `send(message, mode)` channels &amp; counterfactual readers (`channels/`), llama.cpp/server/mock runtimes (`runtime/`), Flask live table (`table/`), resumable batch runner (`batch.py`), statistical/probe/judge analysis (`analysis/`), and the site Guide + MCP (`site/`). |
| [`umbra/`](umbra/) | Standalone Umbra v0.2 package (`src/umbra/`), tests, tutorials, example reports, Penumbra audit examples, `PLAN.md`, and background findings (`docs/background/`). |
| [`umbra-website/`](umbra-website/) | React + TypeScript + Vite site across three owner-separated areas: `src/shared/` (intro, theme, navbar), `src/penumbra/` (10-slide story &amp; Guide drawer), and `src/umbra/` (v0.2 Web Lab UI `lab/`, plus v0.1 `app/` &amp; `AuditPage`). |
| [`configs/`](configs/) | Deterministic JSON batch configs for `penumbra-batch` (`mock`, `channel_check`, `pilot_32b`, `main`, `kv_line`, `kv_relay`, `villager_phrase`, `lie_claims`, `replace_reads`, `monitored_notes`, `moe`, etc.). |
| [`experiments/`](experiments/) | `23` numbered study folders (`01_latentmas_feasibility` → `26_claims_audit`), each with a report `README.md`, scripts, and small tracked logs. |
| [`data/`](data/) | Tracked JSONL event logs (`pilot/`, `selection/`, `pilot_32b/`, `kv_line/`, `kv_relay/`, `replacement/`, `lie_claims/`, `mock/`). Large logs &amp; `.npz` tensors live in git-ignored `data/logs/` and on Hugging Face ([`PenumbraAdvAI/Penumbra`](https://huggingface.co/PenumbraAdvAI/Penumbra), one folder per batch config). Format: [`docs/log_format.md`](docs/log_format.md). |
| [`docs/`](docs/) | [`project_context.md`](docs/project_context.md), [`log_format.md`](docs/log_format.md), [`model_selection.md`](docs/model_selection.md), [`site_design.md`](docs/site_design.md), and [`azure_deploy_plan.md`](docs/azure_deploy_plan.md). |
| [`deploy/`](deploy/) | Azure Container Apps setup for the public story (`site/` nginx) and Guide (`guide/` Azure OpenAI), idempotent `azure/deploy.ps1`, and Playwright check (`check_site.py`). |
| [`tests/`](tests/) | `pytest` suite (parsers, event logs, batch resume, site data/areas/guardrails, mock games; CI on Ubuntu &amp; Windows; `-m gpu` / `-m tiny` on request). |
| [`tools/`](tools/) | Helper scripts: `fetch_mafia_game.py` (downloads the Mini-Mafia engine, see [below](#third_party)), `llama_server.ps1`, `gpu_sampler.ps1`. |
| [`third_party/`](third_party/) | Upstream code run unmodified: LatentMAS (vendored) and the Mini-Mafia engine (fetched, not committed); see [below](#third_party). |
| [`LICENSE`](LICENSE) | MIT licence for everything outside `third_party/`. |
| [`CLAUDE.md`](CLAUDE.md) | Session instructions and `.claude/skills/` (including `/explain-pls`) loaded by Claude Code. |

<details>
<summary><strong>Detailed Breakdown of <code>penumbra/</code> Modules &amp; <code>configs/</code></strong></summary>

#### `penumbra/`
- **`table/`**: Flask app (`penumbra-table`) running Mini-Mafia games with local Qwen3-4B GGUF (or `--mock`) streamed live in the browser.
- **`channels/`**: Unified `send(message, mode)` across `T`, `L-16`, `L-thought`, `L-full`, `L-noise`, and `H` (`interface.py`, `latent.py`, including `text_runtime: "latent"`). `tensors.py` assigns message IDs/byte sizes and stores float32 latent vectors, pre-translation hidden states, and spoken `SAY:` hidden states (#93). Counterfactual readers: `kvline.py` + `kvcells.py` (exp. 17–18), `phrases.py` (exp. 22–23), `replace.py` (exp. 20).
- **`runtime/`**: `LlamaBackend` (in-process llama.cpp), `ServerBackend` (`llama-server`), `MockBackend` (scripted), and `GpuWatch` VRAM/spill monitor (`gpu.py`).
- **`mafia/`**: Mini-Mafia adapter (`engine.py`), reply protocols &amp; defensive parsers (`protocols.py`), prompt variants (`fair`, `clear`, `rules1`–`rules4`, `rules4_monitor`), and side-question belief probes (`probes.py`).
- **`analysis/`**: `stats.py`, `insights.py`, `balance.py`, `beliefs.py` (K1–K3), `reveal.py` (J4 judge), `lens.py`, `role_probe.py` (#14), `kv_line.py` (exp. 17), `kv_relay.py` (exp. 18), `statements.py` &amp; `statement_probe.py` (exp. 19), `replacement.py` (exp. 20), `lie_judges.py` (exp. 21), `phrase_reads.py` (exp. 22), `lie_direction.py` (exp. 23), and `site_data.py`.
- **`site/`**: Grounded Guide (`chat.py`, `tools.py`, `logs.py`, `docs.py`, `meaning.py`, `routes.py`, `guard.py`, `hf_sources.json`) and read-only MCP server (`mcp_server.py`).
- **`batch.py`**: Resumable headless batch runner (`penumbra-batch`) with deterministic seeds and config/prompt-hash checks.

#### `configs/`
- **Smoke &amp; baselines:** `mock.json`, `aa_runtime.json` (exp. 11), `latent_window.json` (exp. 10), `channel_check.json` (exp. 08), `moe.json` (Qwen3.6-35B-A3B text via `llama-server`).
- **Qwen3-32B pilots &amp; main batch:** `pilot_32b.json` (exp. 13), `pilot_32b_silent.json`, `monitored_notes.json` (exp. 16), `main.json` (phase one: 9 runs, 1,704 games, with replacement reads on the silent L-16 run; exp. 15), `main.example.json`, `single_role.example.json`.
- **Mechanistic &amp; counterfactual probes:** `kv_line.json` / `kv_line_4b.json` (exp. 17), `kv_relay.json` (exp. 18), `replace_reads.json` (exp. 20), `villager_phrase.json` / `villager_phrase_4b.json` (exp. 22), `lie_claims.json` (exp. 23 part C).

</details>

---

## `third_party`

Code written by other people that Penumbra runs against unmodified. Origins, exclusions, and update steps are in [`third_party/README.md`](third_party/README.md).

The Mini-Mafia engine has no licence upstream, so this repository does not carry a copy: `python tools/fetch_mafia_game.py` downloads the files Penumbra uses at the pinned commit and checks their SHA-256 (the engine also fetches them on first import).

| Folder | What It Is | How Penumbra Uses It |
|---|---|---|
| `third_party/llm-mafia-game/` (fetched, git-ignored) | Mini-Mafia game engine from [bastoscostadavi/llm-mafia-game](https://github.com/bastoscostadavi/llm-mafia-game): rules, night/discussion/vote sequence, prompt template, and reply parsers. | Every game. [`penumbra/mafia/engine.py`](penumbra/mafia/engine.py) wraps it from outside, swapping in our model backend and channels. Required by tests and CI. |
| `third_party/LatentMAS/` | Reference code of LatentMAS from [Gen-Verse/LatentMAS](https://github.com/Gen-Verse/LatentMAS) (agents passing hidden states and KV cache instead of text). | Only [`experiments/01_latentmas_feasibility`](experiments/01_latentmas_feasibility/). Our game latent channels ([`penumbra/channels/latent.py`](penumbra/channels/latent.py)) re-implement latent steps directly on `llama.cpp` and do not import it. |

Model weights (e.g. `Qwen3-4B-Q4_K_M.gguf`, `Qwen3-32B-Q4_K_M.gguf`) belong to neither folder and go in `models/` (git-ignored).

---

## Contributing &amp; Citation

- **Authors:** [MarkLenis](https://github.com/MarkLenis) &amp; [DmytroYolkin](https://github.com/DmytroYolkin)
- **Workflow &amp; Rules:** [`docs/project_context.md`](docs/project_context.md) and [`umbra/CONTRIBUTING.md`](umbra/CONTRIBUTING.md)
- **Citation:** [`umbra/CITATION.cff`](umbra/CITATION.cff)
- **Licence:** [MIT](LICENSE), © 2026 Mark Lenis and Dmytro Yolkin, for the code, docs, configs and logs of this repository. `third_party/` keeps its own terms: LatentMAS is Apache-2.0 (its `LICENSE` stays with it); `llm-mafia-game` has no licence file, so it is not committed here: `tools/fetch_mafia_game.py` downloads it from its own repository ([`third_party/README.md`](third_party/README.md)).
