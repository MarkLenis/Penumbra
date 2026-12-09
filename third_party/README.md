# third_party

Where the copies in this folder come from. What each one is for is in the main `README.md`.

The code is committed so a plain clone works, trimmed to the parts we use: `.gitignore` leaves out the
rest, along with venvs, models and caches. To update a folder, copy the new version over it, apply our
patch if it has one, and update this table.

| Folder | Copied from | Left out |
|---|---|---|
| `llm-mafia-game/` | [bastoscostadavi/llm-mafia-game](https://github.com/bastoscostadavi/llm-mafia-game) @ `5a1be43`, not modified | The benchmark's `analysis/`, `database/`, `experiments/`, `figures/`, `results/` and `web/`; `.claude/`; `models/` |
| `LatentMAS/` | [Gen-Verse/LatentMAS](https://github.com/Gen-Verse/LatentMAS) @ `9a9e4d3`, with `patches/latentmas_logging.diff` applied | `assets/` (README images, slides), `example_logs/` |

`llm-mafia-game` has no license file, so ask its author before this repository is made public.
LatentMAS is Apache-2.0; keep its `LICENSE` with it. The MIT licence at the root (`LICENSE`) does not cover this folder.

The venvs are not committed. Experiment 01 used a uv venv at `LatentMAS/.venv` (Python 3.10, CUDA torch,
transformers 4.57); the exact versions are in its README. A venv only works at the path it was created
at, so make a new one rather than copying one in.
