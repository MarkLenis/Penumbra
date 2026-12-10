# third_party

Where the copies in this folder come from. What each one is for is in the main `README.md`.

Only the parts we use, and venvs, models and caches stay out (`.gitignore`). LatentMAS is committed; to update it, copy
the new version over it, apply our patch and update this table. `llm-mafia-game` is not committed (no licence, below):
`python tools/fetch_mafia_game.py` downloads its files from GitHub at the pinned commit and checks each SHA-256, and
`penumbra/mafia/engine.py` runs it on first import when the folder is missing. To update it, change `COMMIT` and the
hashes in that script and this table.

| Folder | Copied from | Left out |
|---|---|---|
| `llm-mafia-game/` (fetched, git-ignored) | [bastoscostadavi/llm-mafia-game](https://github.com/bastoscostadavi/llm-mafia-game) @ `5a1be43`, not modified | Everything but `src/`, `mini-mafia-benchmark/mini_mafia.py` and the two READMEs: `tools/fetch_mafia_game.py` lists the files |
| `LatentMAS/` | [Gen-Verse/LatentMAS](https://github.com/Gen-Verse/LatentMAS) @ `9a9e4d3`, with `patches/latentmas_logging.diff` applied | `assets/` (README images, slides), `example_logs/` |

`llm-mafia-game` has no license file (checked 10 December 2026), so this repository does not redistribute it; it was
committed here until then, so older commits still hold a copy. The game is described in *Deceive, Detect, and Disclose:
Large Language Models Play Mini-Mafia* (arXiv:2509.23023).
LatentMAS is Apache-2.0; keep its `LICENSE` with it. The MIT licence at the root (`LICENSE`) does not cover this folder.

The venvs are not committed. Experiment 01 used a uv venv at `LatentMAS/.venv` (Python 3.10, CUDA torch,
transformers 4.57); the exact versions are in its README. A venv only works at the path it was created
at, so make a new one rather than copying one in.
