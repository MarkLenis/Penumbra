# Penumbra

Can LLM agents play Mafia better when they talk through latent channels (hidden states / KV cache) instead of text? And when one of them has to lie, does its role leak?

The project explanation is in `docs/`.

## Contents

- `penumbra/`: the code.
  - `table/`: a Flask app that runs Mini-Mafia games (1 mafioso, 1 detective, 2 villagers) with a local Qwen3-4B GGUF model and shows them live at a table in the browser.
  - `channels/`: what a speaker sends to its listeners, all behind one `send(message, mode)` interface: Text (T), the latent channels (L-16, L-thought, L-full, L-noise) and Hybrid (H).
  - `runtime/`: the model backends (llama.cpp, and a scripted mock) and the VRAM watch.
  - `mafia/`: the adapter around the Mini-Mafia engine, the reply protocols, and the prompts.
  - `analysis/`: `stats.py` and `insights.py` summarise the results.
- `data/`: the event logs. Every game event is appended to one JSONL file; `pilot/games.jsonl` holds the pilot games. The format is in `docs/log_format.md`.
- `experiments/`: one folder per study, with its report, scripts and logs.
- `tools/`: helper scripts.
- `third_party/`: where clones of other repositories go (not included).
