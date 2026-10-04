# latent-mafia

Can LLM agents play Mafia better when they talk through latent channels (hidden states / KV cache) instead of text?

## Contents

- `mafia_table/`: a Flask app that runs Mini-Mafia games (1 mafioso, 1 detective, 2 villagers) with a local Qwen3-4B GGUF model and shows them live at a table in the browser. It supports a text channel (T) and latent channels (L-16, L-thought, L-full, H, L-noise). Every game event is appended to `games.jsonl`; `stats.py` and `latent_insights.py` summarise the results.
