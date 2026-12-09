# Changelog

Versions of the `umbra` package (PyPI: `umbralab`). Dates are when a version was merged into Penumbra's `main`;
nothing is released on PyPI yet.

## 0.2.0 (in progress, MVP plan v2.1)

Umbra becomes an open lab for the hidden states and KV cache of GGUF models in `llama.cpp` (`PLAN.md`).

- **Offline core** (PR #161): run format v2 (`.safetensors`, SHA-256 checks, BF16 import, v1 runs still read);
  `probe` report card (grouped nested CV, max-over-layers permutation test, text and layer-0 baselines, reader
  battery, erasure and sensitivity), `score` (status `reads` needs a group permutation test too), `erase` (exact
  LEACE, mean erasure), `sensitivity`, `compare`, `direction` with `.cvec.gguf` export in `llama.cpp`'s layer
  numbering; `--where` filters on every measuring command; zero-JS HTML reports.
- **Runtime** (PR #162): `llama-cpp-python==0.3.37` with `cb_eval` and `layer_inp` capture, `doctor` (six checks, noise
  floor in `max|Δlogits|/std(logits)`), `capture`, `lens`, `kv`, `contrast` with KV transplant and controls, `steer`
  with neutral-prompt side effects and a pinned probe; the mock backend applies control vectors where `llama.cpp`
  does; tiny Qwen3 and Llama 3 GGUF tests in CI; the capture spikes in `spikes/`.
- **Service** (PR #163): `umbra serve` (HTTP + SSE, Host/Origin/Content-Type checks, FIFO GPU queue, jobs with
  `queued`/`running`), `umbra mcp` (14 tools), `umbra open`, `umbra demo`; the CLI and MCP send their model work to a
  running `umbra serve`, so the model is loaded once.
- **Laptop acceptance** (#169, #165, 5 December): `pytest -m gpu`, `doctor` and the full cycle pass on Qwen3-4B Q4_K_M
  and Q8_0 and Llama-3.2-3B Q4_K_M and F16 (`benchmarks/gpu_laptop_2026-12-05/`); the spike's numbers re-run
  (`SPIKE_DECISION.md`). The interface's demo pack is recorded from `umbra serve` on Qwen3-4B
  (`umbra-website/src/umbra/lab/demo/record.mjs`, #173).
- **The defence demo** (6 December): the lens follows chosen tokens through the layers (`track` on
  `/api/inspect/lens` and the MCP tool `lens`); `/api/steer` reads a run's probe before and after the vector in the
  Inspector's units; the interface's demo presets, the probe's large readout and the recorded lie story
  (`examples/demo/`, `benchmarks/demo_check_2026-12-06/`).
- **Lab UI, 9 December**: a quieter look (white canvas, neutral greys, no Simple/Detailed switch, hover explanations
  of terms); saved prompts in the Inspector (kept in the browser, the examples among them); a `thinking` switch in the
  Inspector (`/api/inspect/stream` takes `"thinking": true`; the thinking and the answer are shown apart, and the
  probe reads the answer); Steering as a tool: any questions, a context, layers and strengths by hand, and two
  presets that push the `is_true` direction to make answers wrong or right.
- **A broader is_true set** (9 December, `examples/truth/`): 960 statements in 8 topics with negations and the Q/A
  form; its probe reads a topic it never saw at 0.89 to 0.98 and negations at 0.91, where the probe of 202 simple facts
  read negations at 0.63.
- **Inspector chat template** (6 December): the Inspector puts a free prompt into the model's chat template, thinking
  off (`runtime/chat.py`, `chat` on `/api/inspect/stream`); sent as raw text, Qwen3 continued "hi" with "hi, i'm a
  user..." and its own thinking. The few-shot examples (Honest, Liar) stay raw text.
- Legacy v0.1 commands (`audit`, `scan`, `mask`, `decode`, `relay`, `canary`, `seal`, `verify`, `serve --legacy`,
  `mcp --legacy`) keep working.

## 0.1.0 (November 2026)

The offline audit of latent messages between agents, on Penumbra's saved tensors: `audit`, `scan`, `mask` with the
residual-leak report, `decode`, `relay`, `canary`, `seal`, the first `umbra serve` and `umbra mcp`
(`docs/background/`).
