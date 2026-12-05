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
- Legacy v0.1 commands (`audit`, `scan`, `mask`, `decode`, `relay`, `canary`, `seal`, `verify`, `serve --legacy`,
  `mcp --legacy`) keep working.

## 0.1.0 (November 2026)

The offline audit of latent messages between agents, on Penumbra's saved tensors: `audit`, `scan`, `mask` with the
residual-leak report, `decode`, `relay`, `canary`, `seal`, the first `umbra serve` and `umbra mcp`
(`docs/background/`).
