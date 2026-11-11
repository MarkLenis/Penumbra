# Project context

What Penumbra is, how the repository is laid out, and the rules everyone working on it follows: both of
us, and the agents (Claude, Codex) that open issues and PRs. `CLAUDE.md` loads this file into every
Claude Code session. When it says something that is no longer true, fix it (rule 3).

## Overview

**The question.** Can LLM agents play Mafia better when they talk through latent channels (hidden states,
KV cache) instead of text? And when the Mafia player has to lie, does its role leak into what it sends?

**The setup.** Mini-Mafia: four players (one mafioso, one detective, two villagers), a scripted night,
one day of discussion, one vote. One model, Qwen3-4B (Q4 GGUF on llama.cpp), plays every seat. Between
batches only the channel changes:

| Code | Name | What a listener receives |
|---|---|---|
| `T` | Text | the spoken words |
| `L-16` | L-16 | the speaker's 16 latent vectors |
| `L-thought` | L-thought | the KV cache of the speaker's latent steps only |
| `L-full` | L-full | the speaker's whole KV cache, its secret role included |
| `H` | Hybrid | the words plus the 16 vectors, computed after the spoken line (#69) |
| `L-noise` | L-noise | control: random vectors of the same norm |
| `L-Mask` | L-Mask | planned (#12): L-thought with the role direction erased |

Every role speaks over the channel, except in the single-role runs (#55, setting `latent_roles`): only the
mafioso, or only the detective, uses the latent channel and the others speak text. These runs separate
m, d and v, which one channel for every seat cannot.

Next to the main runs, a silent-detective arm plays every channel again with the detective silent (#71,
setting `silent_detective`): the villager then has only the mafioso's messages, so a villager who finds the
mafioso more often on a latent channel than on T-silent read the role from the channel.

The engine shuffles the speaking order before each discussion round. The main batch sets it instead
(#72, setting `speaking_order: "balanced"`): game i opens with the (i mod 6)-th order of the three living
roles, so every role speaks last equally often, because who speaks last moves the Mafia's win rate.

**What is measured.** Outcomes (Mafia win rate, villager vote accuracy, the m, d, v decomposition),
leakage (probes that read "the sender is the Mafia" from a message), and controls that replace a message
to see whether receivers use it. The study ends in one of three findings: the role leaks, receivers
ignore latent messages, or the Mafia keeps its role hidden.

**Stages.** Issues cite "Project explanation: section X". That document is not in the repository yet;
ask for it when an issue depends on its exact wording.

| Stage | Issues | Project explanation |
|---|---|---|
| 1. Four-agent study | #3–#22 | section 2.1, steps 1 and 3; 2.2; 2.3 |
| 2. Six-agent study | #23–#25, extra #26 | section 2.1, step 2 |
| 3. Platform (Django, React, game MCP) | #27–#30 | section 2.1, step 4 |
| 4. Umbra, the tool built from the research components | #31–#36 | section 3 |

**People and hardware.** Two people: MarkLenis, who owns the repository, and DmytroYolkin. Development
runs on an 8 GB laptop GPU (RTX 4070) under Windows.

### Order of work

Arrows mean "needed before". Update this map when issues close or their dependencies change.

```
STAGE 1  four-agent study
  analysis (no GPU)                         logging and channels (code + GPU)
                                            #7 tensors per message + bytes ─┬─▶ #6 activations
  #3 pilot ───┬─▶ #4 model ─▶ #5 power      #14 probes ─▶ #15 is_leakage   └─▶ #13 replacement controls
  #10 reports │   decision    analysis      #12 L-Mask   #63 latent window limit (soft vs identity)  ·  #69 H latents after the spoken line
              └──────────────────┴──────────────┴──────────────┐
                                                   #68 channel check (identity vs soft)
                                                               ▼
                               #17 main batch (~300 games per channel)  ·  with it: the single-role runs of #55 (m, d, v), the silent arm #71
                                                               ▼
                 #18 leakage vs bytes · #19 Hybrid text–latent gap · #20 L-Mask evaluation
                                                               ▼
                               #22 results report ─▶ #21 scale check, #26 fine-tune (go / no-go)
STAGE 2  #23 six-agent game ─▶ #24 six-agent channels ─▶ #25 six-agent study
STAGE 3  #27 Django ─▶ #28 game pages, #29 dashboard;  #30 game MCP
STAGE 4  #19 ─▶ #32 decoder;  #12 ─▶ #33 masking ─▶ #31 core library ─▶ #34 Umbra MCP ─▶ #35 Docker ─▶ #36 website
```

Model decision (#4): the laptop screen #57 found no model that passes every gate; the provisional choice and the
open team decisions are in `docs/model_selection.md`. Two issues came out of it and are needed before #17: #58 (game
design: detectives hide their result, villagers do not follow it) and #59 (the confession detector misses most
confessions of other models). #72 (balanced speaking order) is needed before #17 too.

Channel check (#68): before #17, `configs/channel_check.json` plays every latent channel with `identity` and with
`soft` translation, and `experiments/08_channel_check/check.py` checks that a listener can read each channel.
`configs/main.example.json` sets `latent_translation: "soft"` explicitly; `engine.DEFAULT_CONFIG` stays `identity`
for the table and the old logs.

Belief metrics (#64): K1–K3 from the P3 belief probe (`penumbra/analysis/beliefs.py`) give the per-speech
counterparts of m, d and v and their spread, which the power analysis (#5) uses.

## Layout

```
penumbra/                  the package (namespace packages, no __init__.py)
  mafia/engine.py          plays one game: wraps the third-party engine from outside and emits events
  mafia/protocols.py       reply protocols per prompt variant, and the defensive reply parsers
  mafia/probes.py          side-question probes on a copy of a player's context (model selection); never touch the game
  mafia/prompts/           prompt variants; "fair" is the default (engine.DEFAULT_CONFIG), "clear" adds the facts
                           the models got wrong in the model selection (#58), "rules1"-"rules4" state the rules
                           and give no advice (experiments/07_model_selection/rules_only.md)
  channels/interface.py    Channel, Message, TextChannel, CHANNELS, CHANNEL_NAMES
  channels/latent.py       LatentEngine (latent steps on llama.cpp) and LatentChannel (every L-* and H)
  channels/tensors.py      message IDs, message size in bytes per channel, latent vectors saved and read by message ID
  runtime/llm.py           LlamaBackend (Qwen3-4B GGUF), ServerBackend (any GGUF in llama-server: Qwen, GLM, Gemma,
                           gpt-oss), MockBackend (scripted), sampling presets
  runtime/gpu.py           GpuWatch: VRAM budget and spill detection
  table/app.py             Flask game table, live stream, EventLog  (penumbra-table)
  batch.py                 resumable batch runner driven by a JSON config  (penumbra-batch)
  analysis/                stats.py (outcomes, bootstrap, m, d, v), beliefs.py (K1-K3 from the P3 belief probe),
                           insights.py (per channel: outcomes, contrasts, m, d, v, probe, logit lens, beliefs, last
                           speaker, silent arm)
configs/                   batch configs: mock.json (smoke), main.example.json (shape of the main run, #17, with
                           the silent-detective arm, #71), single_role.example.json (the single-role runs that pair
                           with it, #55), latent_window.json (window limit of the shared cache, #63),
                           channel_check.json (every latent channel with identity and soft translation, #68)
data/pilot/games.jsonl     pilot event log; data/mock/ the mock log; data/logs/ (raw logs, latents by message ID) not
                           in git; data/channel_check/ the channel check (#68)
data/selection/            model-selection games and probes (experiments/07_model_selection); prompt_dev/ the
                           5-game prompt tries
docs/log_format.md         the event-log contract
docs/project_context.md    this file
docs/model_selection.md    the model decision: which model plays, and why
experiments/NN_name/       one study per folder: README report, scripts, small logs
tests/                     pytest; conftest sends engine logs to tmp_path, `mock_game` plays one scripted game
third_party/               vendored upstream code, run unmodified (see third_party/README.md)
tools/                     helper scripts
.github/                   issue forms, PR template, CI (tests.yml), @claude and @codex workflows
.claude/skills/            project skills for Claude Code, e.g. /explain-pls
CLAUDE.md                  what Claude Code loads at the start of a session; points here
```

### How a game runs

```
configs/*.json ─▶ batch.py ───┐
browser ───────▶ table/app.py ┴─▶ mafia/engine.py ─▶ third_party Mini-Mafia (unmodified)
                                        │ every model call: channel.send(message, mode)
                                        ▼
                         channels/ (T, L-16, L-thought, L-full, H, L-noise)
                                        ▼
                         runtime/llm.py (llama.cpp, or MockBackend)
                                        │ one event per action, 13 per game
                                        ▼
                         data/**/games.jsonl   (format: docs/log_format.md)
                                        ▼
                         analysis/ and experiments/ ─▶ reports
```

`engine.play_game(backend, emit, live, game_id, seed, config=...)` calls the upstream
`create_mini_mafia_game()` and `game.play()` unchanged. Each agent's `.llm` is swapped for `PlayerLLM`,
which builds a `Message` and calls `channel.send(message, mode)`, the same call on every channel.
`engine.open_channel()` picks the channel once per game. Each agent's `message()` / `vote()` is wrapped to
emit one event after the upstream parser has run.

### Commands

```
pip install -e ".[test]"                          # editable install required: paths are resolved from the checkout
python -m pytest                                  # parsers, event log, batch runner, mock games; seconds, no GPU
python -m pytest tests/test_batch.py -k resume    # one file / matching tests
penumbra-table --mock                             # scripted players, http://127.0.0.1:5055
penumbra-batch configs/mock.json --dry-run        # what a batch would play, plays nothing
python penumbra/analysis/stats.py [games.jsonl]   # outcomes per batch
python penumbra/analysis/insights.py                      # per channel: bootstrap intervals, contrasts, m, d, v, probe, lens, beliefs, last speaker, silent arm
python penumbra/analysis/beliefs.py data/selection/games.jsonl [--by channel]  # K1-K3 per batch from probes.jsonl next to the log
penumbra-batch configs/channel_check.json                 # 11 runs x 30 games: every latent channel, identity and soft (#68)
python experiments/08_channel_check/check.py              # per cell rates and the pass/fail criteria of the channel check
python experiments/07_model_selection/run.py q3-4b-q4 screen  # one candidate in llama-server: 30 + 15 control games
python experiments/07_model_selection/run.py q3-4b-q4-clear screen30  # the same with the clear prompt, 30 controls
# experiments/07_model_selection/colab.ipynb: the 5-game tries on a Colab GPU (Qwen3-32B, Llama-3.3-70B)
python experiments/07_model_selection/run.py q3-4b-q4 try5 --prompt rules4 --log data/selection/prompt_dev/games.jsonl  # 5 games to try a prompt
python experiments/07_model_selection/analyse.py              # model-selection metrics, gates and ranking
```

Real games need `pip install -e ".[runtime]"` (the CUDA wheel of llama-cpp-python) and
`models/Qwen3-4B-Q4_K_M.gguf`. The scripts in `experiments/` need `.[experiments]`.

Without `--log`, the table and the batch runner append to **tracked** files: `data/pilot/games.jsonl`, or
`data/mock/games.mock.jsonl` with `--mock`. When only trying something out, pass `--log` to a scratch path,
or revert the file before committing.

## Rules

### 1. New problems go into issues

A problem outside the current task (a bug, a failing test or CI run on `main`, docs that disagree with
the code, a missing file) goes into a GitHub issue, not into an unrelated PR or only into a chat reply.

- Search first (`gh issue list --search "<words>" --state all`) and comment on an existing issue instead
  of opening a duplicate.
- Use the headings of the matching form in `.github/ISSUE_TEMPLATE/`. For a bug: What happens, How to
  reproduce (command, game settings, seed, game ID), Log or traceback, Environment (model, GPU, mock or
  real). For anything else, use the Task form: Why, and a Done when checklist.
- Add the label (`bug`, `experiment`, ...) and put it on the project board.
- If the issue cannot start until another one is done, write `Blocked by #N` in it, so rule 2 can be
  checked.
- Name the new issue in the reply or the PR that found it.

### 2. Ready issues get the Ready status

An issue is ready when someone could start it today:

- every issue it is blocked by is closed;
- what it needs exists: the data, the model, the hardware (if only part of it can start, say which part
  in a comment);
- its Done when checklist is concrete enough for a reviewer to tick off.

Whenever a PR that closes an issue is merged, look at the issues that were waiting on it (the map in
[Order of work](#order-of-work)) and set the ones that are now ready to **Ready** in the Status field of
the project board, github.com/users/MarkLenis/projects/1. Do the same when an issue's blocker goes away
for another reason, and move an issue back if it turns out to be blocked. Changing the board from the
command line needs `gh auth refresh -s project`.

### 3. A change updates the docs that describe it

A PR that changes how something works also updates every markdown file that describes it, in the same
PR. Before opening it, ask: does any `.md` file now say something false?

| When this changes | Update |
|---|---|
| Event log fields or their meaning | `docs/log_format.md`; a default under "Older events" for old games |
| Folders, modules, entry points or commands | [Layout](#layout) and [Commands](#commands) here; "Contents" in `README.md` |
| A channel (added, renamed, removed) | the channel table here, `penumbra/channels/interface.py`, `docs/log_format.md`, `README.md` |
| Batch config keys | the docstring of `penumbra/batch.py`, `configs/*.json` |
| Vendored code | `third_party/README.md`, the table in `README.md` |
| An experiment's runs or results | `experiments/NN_name/README.md` |
| Issues closed or dependencies changed | [Order of work](#order-of-work) |
| A rule or the workflow | [Rules](#rules) and [Workflow](#workflow) here |
| How Claude loads or uses this file | `CLAUDE.md` |

### 4. Explain new concepts and changes with /explain-pls

When a new concept comes up (LEACE, AUROC, the m, d, v decomposition, a KV cache handoff) or a change is
not obvious to the teammate who did not make it, explain it the way `.claude/skills/explain-pls/SKILL.md`
describes: the core idea first, a mental model before details, a concrete example, the important
contrast, and a few questions to check understanding. In Claude Code, run `/explain-pls [what to
explain]`; with no input it explains the changes just made, or else the last message.

Reference material stays in reference mode: PR descriptions, issue bodies, `docs/log_format.md` and
command lists are concise and factual, not lessons.

### Engineering rules that are easy to break

- **Do not edit `third_party/`.** Change behaviour from `penumbra/` (wrapping, swapping hooks, swapping
  the prompt template at runtime). LatentMAS carries one patch in `third_party/patches/`. To update a
  vendored copy, follow `third_party/README.md`.
- **The event log is the contract** between the game, the analysis, the experiments and the planned web
  platform. Old games must still read: add a default instead of rewriting the pilot log. Logged channel
  codes stay `T`, `L-16`, `L-thought`, `L-full`, `H`, `L-noise`; display names come from `CHANNEL_NAMES`.
- **Only the channel varies between runs.** Prompts and sampling are identical across channels, and game
  *i* of every run in a batch has the same seed. Any edit to prompt text changes `prompt_hash`, so a
  batch started before the edit can no longer be resumed.
- **Reproducibility.** Every number in a report must come from the event log, with its batch IDs listed.
  The batch runner refuses to resume a log whose settings, model, `n_ctx`, sampling or prompt hash differ;
  give the batch a new name instead of working around the check.
- **No GPU in CI or in the Claude / Codex GitHub runs.** Everything must be testable through
  `MockBackend` / `--mock`. Code that needs the model should still import cleanly.
- **VRAM spills silently.** The laptop GPU runs with sysmem fallback, so running out of VRAM moves memory
  to system RAM instead of raising. Keep `GpuWatch` (`budget_gib`, default 6.5) on for real runs.
- **Moving a name between modules:** grep `penumbra/` and `tests/` for every import of it. Open PRs that
  still use the old path break `main` once both are merged (this happened with `CHANNELS`, #44).
- Tensors (`*.npz`, `*.npy`, `*.pt`), models and `data/logs/` are git-ignored. Small result files under
  `experiments/*/logs/` are tracked.

### Style

- Python 3.10+, no formatter config: match the surrounding code. Module docstrings say what the piece
  is for and how it fits; comments are sparse and factual. Keep touched modules `pyflakes`-clean.
- Prose (README, reports, docs, PR bodies): short, concrete sentences; numbers with their denominators;
  state what was not done.
- Commit subjects are imperative and sentence case and say what changed, with no `feat:` prefixes, e.g.
  "Put every channel behind one send(message, mode) interface".

## Workflow

1. Work starts from an issue (forms in `.github/ISSUE_TEMPLATE/`: Task, Experiment, Bug). Its **Done when**
   checklist is the acceptance test.
2. One issue per branch, branched from an up-to-date `main`.
3. Open a PR with `.github/pull_request_template.md` filled in:
   - `Closes #N`.
   - **What changed**: before and after, then one bullet per change naming the files and functions. Say
     which parts of the issue are not covered.
   - **How it was checked**: what was run and what it showed (test counts, mock games, comparisons with
     `main`), and what was **not** run, e.g. "not run on the real model: no GPU here".
4. CI (`.github/workflows/tests.yml`) runs pytest on Ubuntu (3.10, 3.13) and Windows (3.12), and plays one
   mock game through the server, expecting 13 events.
5. The other teammate reviews and approves. `@codex review` in a PR comment asks for an automated review;
   `@claude` or `@codex` in an issue or comment runs those agents (only the two teammates can trigger them).
6. Before merging, bring the branch up to date with `main` and let CI rerun if anything merged since.
7. After merging: rule 2 (what is ready now) and rule 3 (the docs, if not already in the PR).

### Reviewing a PR

- [ ] Each "Done when" item of the linked issue is met, or the PR says why not.
- [ ] All three template sections are filled in, and "How it was checked" says what was not run.
- [ ] CI is green on a branch that is up to date with `main`.
- [ ] Every markdown file that describes the change is updated (rule 3).
- [ ] `third_party/` is untouched, unless the PR is a documented update of a vendored copy.
- [ ] Log changes: `stats.py` and `insights.py` still run on `data/pilot/games.jsonl`.
- [ ] Settings stay identical across channels, seeds stay deterministic, and prompt text changed only
      on purpose.
- [ ] New behaviour has a test that runs in mock mode.
- [ ] No models, tensors, `data/logs/` or large files committed, and no tracked log grown by a local test run.
- [ ] Problems found during the review that are outside the PR go into issues (rule 1).

## Experiments

One folder per study, `experiments/NN_short_name/`: a `README.md` (date, question, scope, TL;DR with the
numbers, method, verdict), the scripts, and small logs in `logs/`. An experiment issue is done when its
runs are in the event log, the report lists their batch IDs, and every number in it can be reproduced
from the logs.
