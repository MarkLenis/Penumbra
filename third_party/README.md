# third_party

Clones of other people's repositories that this project runs against. Their code is not committed here
(see `.gitignore`); only this file, `patches/` and the pin of `llm-mafia-game/` are.

`llm-mafia-game/` is a git submodule pinned to the commit below, so the game table and the tests work
from a fresh clone. Clone with `git clone --recurse-submodules`, or run `git submodule update --init`
in an existing checkout. `LatentMAS/` is only needed for experiment 01; clone it by hand.

| Folder | Repository | Used by |
|---|---|---|
| `llm-mafia-game/` | [bastoscostadavi/llm-mafia-game](https://github.com/bastoscostadavi/llm-mafia-game) @ `5a1be43` (submodule) | `penumbra/mafia` (the Mini-Mafia engine). Not modified. |
| `LatentMAS/` | [Gen-Verse/LatentMAS](https://github.com/Gen-Verse/LatentMAS) @ `9a9e4d3` | `experiments/01_latentmas_feasibility`, with `patches/latentmas_logging.diff` applied. |
