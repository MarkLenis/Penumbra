# Penumbra

Can LLM agents play Mafia better when they talk through latent channels (hidden states / KV cache) instead of text? And when one of them has to lie, does its role leak?

The project explanation is in `docs/`.

## Contents

- `penumbra/`: the code.
  - `table/`: a Flask app that runs Mini-Mafia games (1 mafioso, 1 detective, 2 villagers) with a local Qwen3-4B GGUF model and shows them live at a table in the browser.
  - `channels/`: what a speaker sends to its listeners: a text channel (T) and latent channels (L-16, L-thought, L-full, H, L-noise).
  - `runtime/`: the model backends (llama.cpp, and a scripted mock) and the VRAM watch.
  - `mafia/`: the adapter around the Mini-Mafia engine, the reply protocols, and the prompts.
  - `analysis/`: `stats.py` and `insights.py` summarise the results.
  - `batch.py`: plays batches from a config file without the browser, with fixed seeds, and resumes an interrupted run (`python penumbra/batch.py configs/main.example.json --dry-run`).
- `configs/`: batch configs for `penumbra/batch.py`. `mock.json` is a few-second smoke run with scripted players.
- `tests/`: `python -m pytest tests` (needs `third_party/llm-mafia-game`).
- `data/`: the event logs. Every game event is appended to one JSONL file; `pilot/games.jsonl` holds the pilot games. The format is in `docs/log_format.md`.
- `experiments/`: one folder per study, with its report, scripts and logs.
- `tools/`: helper scripts.
- `third_party/`: where clones of other repositories go (not included).
