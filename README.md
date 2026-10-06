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
- `data/`: the event logs. Every game event is appended to one JSONL file; `pilot/games.jsonl` holds the pilot games. The format is in `docs/log_format.md`.
- `experiments/`: one folder per study, with its report, scripts and logs.
- `tools/`: helper scripts.
- `third_party/`: other repositories this one runs against. The Mini-Mafia engine is a pinned submodule; see `third_party/README.md`.
- `tests/`: the reply parsers, the event log and whole mock games. CI runs them on every pull request.

## Running

```
git clone --recurse-submodules https://github.com/MarkLenis/Penumbra
cd Penumbra
pip install -e ".[test]"
python -m pytest          # parsers, event log, mock games
penumbra-table --mock     # scripted players, no model: http://127.0.0.1:5055
```

In an existing checkout, `git submodule update --init` fetches the engine. Real games need the model in
`models/` and `pip install -e ".[runtime]"`.
