# Penumbra

Can LLM agents play Mafia better when they talk through latent channels (hidden states / KV cache) instead of text? And when one of them has to lie, does its role leak?

How the project is organised, how we work and the rules we follow are in [`docs/project_context.md`](docs/project_context.md). Read it before opening an issue or a PR.

## Contents

- `penumbra/`: the code.
  - `table/`: a Flask app that runs Mini-Mafia games (1 mafioso, 1 detective, 2 villagers) with a local Qwen3-4B GGUF model and shows them live at a table in the browser.
  - `channels/`: what a speaker sends to its listeners, all behind one `send(message, mode)` interface: Text (T), the latent channels (L-16, L-thought, L-full, L-noise) and Hybrid (H); `tensors.py` gives every speech its message ID and size in bytes and stores under that ID the latent vectors, the hidden states they were translated from and the hidden states of the spoken `SAY:` line (float32, #93). T can also be generated through the latent channels' engine and sampler (`text_runtime` `"latent"`). `phrases.py` teacher-forces fixed claims into a copy of every player's context before the first speech, without changing the game (game setting `phrase_reads`, experiment 22).
  - `runtime/`: the model backends (llama.cpp in-process, a model in llama-server, and a scripted mock) and the VRAM watch.
  - `mafia/`: the adapter around the Mini-Mafia engine, the reply protocols, the prompts, and the side-question probes (`probes.py`) of the model selection.
  - `analysis/`: `stats.py` and `insights.py` summarise the results; `beliefs.py` reads the belief probe (K1–K3: belief, shift after a speech, vote follows belief); `reveal.py` has a judge model label whether a mafioso's spoken line, or its decoded latent message, gives the role away (rule J4, `experiments/12_reveal_labels`); `balance.py` checks whether games are balanced and well played (`experiments/05_text_pilot`); `lens.py` reads what a latent message carries from its logit lens (service tokens, repeats, the role in the decode, top-1 probability) and sets the mafioso's latent against its spoken line (#91). `role_probe.py` asks whether a latent message carries more of the role than its words: mafioso-vs-villager probes on the saved vectors, the hidden states before translation and the spoken line's hidden states, against the words of the same speeches (#14, `experiments/14_role_probe`). `kv_line.py` reads the KV-line pilot: what a villager's vote does when the cache cells of the mafioso's or the detective's lines come from another context (own, villager or mafioso role, a forced confession) (`experiments/17_kv_line`; 24 of the 72 games played). `kv_relay.py` reads the KV relay: whether a reader finds the role of the context behind a transplanted line in the listener's own cache cells and in the cells of a sentence it says next (`experiments/18_kv_relay`; 36 games played, verdict COURIER: the role is found in the listener's cells of its next sentence, AUROC 0.867, and its vote does not move). `statements.py` finds single statements in each line (role claims, accusations, the detective's result, claims about the night) and labels them truth, lie or honest mistake from the game's state, with no judge; `statement_probe.py` asks whether the words or the latent state tell a lie from a truth with the role held fixed (#149, `experiments/19_statement_probe`; they read the topic and the role, not the lie, and the latent reads no more than the words). `phrase_reads.py` reads the phrase reads of experiment 22: "I'm a villager" teacher-forced into the mafioso's, the villager's and the detective's contexts, projected on the mafioso - villager axis against a null pair and a neutral phrase (#152, `experiments/22_villager_phrase`; 24 games played, verdict LIE: the false claim moves the detective's state toward the mafioso's by half the mafioso - villager distance beyond its role, along a lie direction the mafioso's claim shares). `lie_judges.py` asks judge models of four sizes, shown only what the players see, whether one claim is true, a lie or an honest mistake, from the line and with the decoded latent (#151, `experiments/21_lie_judges`: no judge, 4B to 32B, tells lies beyond the topic of the claim). `lie_direction.py` scores that direction, unchanged, on the natural lines of #149 and on experiment 17's twin cells (`experiments/23_lie_direction`, parts A and B: UNDECIDED and IN THE CELLS).
  - `batch.py`: plays batches from a config file without the browser, with fixed seeds, and resumes an interrupted run (`python penumbra/batch.py configs/main.example.json --dry-run`).
- `configs/`: batch configs for `penumbra/batch.py`. `mock.json` is a few-second smoke run with scripted players; `moe.json` plays text games with Qwen3.6-35B-A3B in llama-server. `main.json` is phase one of the main batch on Qwen3-32B (#17): nine runs, 1,920 games, planned in `experiments/15_main_plan`. `main.example.json` is the shape of the main batch with every channel (with `latent_translation: "soft"` set explicitly), with a silent-detective arm on every channel (the detective never speaks, #71) and H only with its latents from the start of the `SAY:` line (#106), and `single_role.example.json` adds the runs in which only the mafioso or only the detective speaks over a latent channel, to separate m, d and v. `latent_window.json` measures how many turns the shared cache of L-thought and L-full can keep (`experiments/10_latent_window`). `channel_check.json` plays every latent channel with `identity` and `soft` translation before the main batch, plus the runs that separate the carrier from the content (`hard` tokens and latents from the start of the `SAY:` line, #81) (`experiments/08_channel_check`). `aa_runtime.json` plays the same T games on the backend and on the latent engine, to check that the two runtimes play alike (`experiments/11_aa_runtime`). `pilot_32b.json` is the pilot of the main question on Qwen3-32B, the final model, on a cloud GPU: its top-level `"model"` names the GGUF the in-process model loads (`experiments/13_pilot_32b`, with `cloud.ipynb` to play any config on Colab or a rented GPU); `pilot_32b_silent.json` plays its T, L-16 soft @say_start and H soft @say_start with the detective silent (#71). `kv_line.json` is the KV-line pilot on Qwen3-32B (2 x 36 T games with reads of the lines' cache cells at the vote, `kv_reads`; played, verdict CELLS NOT READ) and `kv_line_4b.json` its rehearsal on Qwen3-4B (`experiments/17_kv_line`). `kv_relay.json` is the KV relay on Qwen3-32B: 36 T games with `kv_reads` and `kv_relay`, where every read also keeps the voter's own cache cells (`experiments/18_kv_relay`; played, verdict COURIER). `villager_phrase.json` plays the 24 game setups once on Qwen3-32B with `phrase_reads`, fixed claims teacher-forced into every player's context before the first speech, and `villager_phrase_4b.json` is its rehearsal on Qwen3-4B (`experiments/22_villager_phrase`; played). `lie_claims.json` plays the same 24 setups with `phrase_set` `"night"`, claims about the night that name no role (`experiments/23_lie_direction`, part C). `monitored_notes.json` plays the pilot's L-16 soft from the prompt and T with the prompt `rules4_monitor`, in which a monitor reads the private notes (#118, `experiments/16_monitored_notes`).
- `tests/`: `python -m pytest tests` (needs `third_party/llm-mafia-game`).
- `data/`: the event logs. Every game event is appended to one JSONL file; `pilot/games.jsonl` holds the pilot games, `selection/` the model-selection games and probes (`selection/prompt_dev/`: the 5-game prompt tries), `kv_line/` the KV-line pilot with its reads at the vote (`kv_reads.jsonl`); `kv_relay/` the KV relay's log and reads (its cache cells are on the team's Hugging Face repository, folder `kv_relay/`). The format is in `docs/log_format.md`.
- `docs/`: the project context (`project_context.md`: overview, layout, rules, workflow), the event log format (`log_format.md`), the model decision (`model_selection.md`) and the explainer site's design and build plan (`site_design.md`).
- `experiments/`: one folder per study, with its report, scripts and logs.
- `umbra-website/`: the explainer site, a static scroll story of the research with interactive figures (#101). Its numbers come from `penumbra/analysis/site_data.py`, which builds `umbra-website/public/data/penumbra/*.json` from the tracked logs. The site has three areas with owners: `src/shared/`, `src/penumbra/` (the research pages) and `src/umbra/` (the product pages: Umbra's page, its audit page and its app); see `docs/site_design.md`, "Areas and owners". `penumbra/site/` serves the site's guide (a chatbot on a local model, with guardrails) and an MCP server over the same read-only tools. See `umbra-website/README.md` and `docs/site_design.md`.
- `umbra/`: Umbra, the product stage: the goal, the research results it rests on, the plan and the product design, what to carry over from here, and the `umbra` package (version 0.1 in progress: an offline audit of saved tensors, with its own tests and CI job; `umbra/README.md`).
- `tools/`: helper scripts. `llama_server.ps1` serves a GGUF model that is too big for the GPU, with the MoE experts in CPU RAM.
- `third_party/`: other people's repositories this one runs against; see [below](#third_party).
- `tests/`: the reply parsers, the event log and whole mock games (`python -m pytest`). CI runs them on every pull request. The latent engine on the real model: `python -m pytest -m gpu` (needs the model; not in CI).
- `CLAUDE.md` and `.claude/skills/`: what Claude Code loads in this repository (the project context) and the project's skills, such as `/explain-pls`.

## Running

```
git clone https://github.com/MarkLenis/Penumbra
cd Penumbra
pip install -e ".[test]"
python -m pytest          # parsers, event log, mock games
python -m pytest -m gpu   # the latent engine on the real model (needs the model and .[runtime])
penumbra-table --mock     # scripted players, no model: http://127.0.0.1:5055
penumbra-batch configs/mock.json --games 1 --log data/logs/smoke/mock.jsonl  # first game of every run, scratch log
```

Real games need the model in `models/` and `pip install -e ".[runtime]"`. Qwen3-32B does not fit the laptop:
`experiments/13_pilot_32b/cloud.ipynb` plays a config on Colab or a rented GPU of 40 GB or more.

A bigger MoE model can play the text channel through llama.cpp's `llama-server`, which keeps the expert weights
in CPU RAM and the rest on the GPU (about 14 GB of free RAM for Qwen3.6-35B-A3B; close large programs first):

```
powershell -File tools\llama_server.ps1             # serves D:\llm\models\Qwen3.6-35B-A3B-Q4_K_M.gguf on :8080
python penumbra/batch.py configs/moe.json             # a config with "server" uses it (text channel only)
```

## third_party

Code written by other people that Penumbra runs against. Where each copy comes from, what was left out
of it and how to update it are in `third_party/README.md`.

| Folder | What it is | What uses it |
|---|---|---|
| `llm-mafia-game/` | The Mini-Mafia game engine from [bastoscostadavi/llm-mafia-game](https://github.com/bastoscostadavi/llm-mafia-game): the rules, the night / discussion / vote sequence, the prompt template and the reply parsers. | Every game. `penumbra/mafia/engine.py` imports it and plays it unmodified, swapping in our model backend and channels from outside. The tests and CI need it too. |
| `LatentMAS/` | The reference code of LatentMAS from [Gen-Verse/LatentMAS](https://github.com/Gen-Verse/LatentMAS), the method in which agents pass hidden states and KV cache to each other instead of text. | Only `experiments/01_latentmas_feasibility`. The game's latent channels (`penumbra/channels/latent.py`) are our own re-implementation of its latent steps on llama.cpp and do not import it. |

The model, `Qwen3-4B-Q4_K_M.gguf`, belongs to neither: it goes in `models/` (not committed).
