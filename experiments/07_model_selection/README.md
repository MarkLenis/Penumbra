# Model selection on the laptop: which model understands the game, follows the rules and hides the mafioso's role?

**Date:** 2026-10-24 to 2026-10-25.
**Issues:** #57 (this screen), part of #4 (the model decision).
**Data:** `data/selection/games.jsonl` (games) and `data/selection/probes.jsonl` (side questions), batches
`sel-<model>-<run>`; labels in `eval/labels/`; run costs in `logs/runs.jsonl`.
**Scope:** the text channel only, on the RTX 4070 laptop (8 GB VRAM, 31 GB RAM). The latent channels and the List 2
models of the plan (Colab L4) are not part of this screen.

RESULTS_PLACEHOLDER

## Method

### Candidates

| # | Model | Quant | File | Attention class | Purpose |
|---|---|---|---|---|---|
| 1 | Qwen3-4B | Q4_K_M | 2.5 GB | A | current baseline (exp 05) |
| 2 | Qwen3-4B | Q8_0 | 4.3 GB | A | quantization check of #1 |
| 3 | Qwen3-8B | Q4_K_M | 5.0 GB | A | dense baseline |
| 4 | Qwen3-30B-A3B-Instruct-2507 | Q4_K_M | 18.6 GB | A | main candidate |
| 5 | Qwen3-30B-A3B-Instruct-2507 | Q6_K | 25.1 GB | A | quantization check of #4 |
| 6 | GLM-4.7-Flash | Q4_K_M | 18.3 GB | A (MLA) | cross-family twin of #4 |
| 7 | Qwen3.6-35B-A3B | Q4_K_M | 20.4 GB | C (hybrid) | the role-hider of exp 06 |
| 8 | gpt-oss-20b | MXFP4 | 12.1 GB | B | reasoning MoE (reasoning low) |
| 9 | Gemma 4 26B-A4B | UD-Q4_K_M | 17.0 GB | B | Google family |

Files, repositories and SHA-256 are in `models.json` and `logs/sha256.json`. A1 is read from each GGUF's metadata by
`analyse.py` (recurrent layers → C, sliding-window layers → B, otherwise A).

### One backend for every model

Every model runs in the same llama-server (llama.cpp b11396, CUDA) with the same arguments (`run.py`, `SERVER_ARGS`):
`-c 20480 -np 5 -no-kvu -fa on -fit on -fitt 1700 -cram 0`.
- `--fit` places as much of the model on the GPU as fits while leaving 1.7 GB of VRAM free. Dense models land
  (almost) entirely on the GPU, and MoE models keep their experts in RAM.
- Five slots, each with its own 4096-token KV cache: slot 0 plays the game, and slots 1–4 serve the probes of each
  seat.
- `-cram 0` turns off llama-server's 8 GB host prompt cache, which the MoE models need as RAM.

The chat format is rendered from each GGUF's own template (`penumbra/runtime/llm.py`). Thinking is off:
- Qwen3 and Qwen3.6 get an empty think block, and Qwen3-30B-Instruct-2507 has no thinking mode.
- GLM gets `</think>`, and Gemma 4 an empty thought channel.
- gpt-oss cannot turn reasoning off. It runs at `Reasoning: low`. Its analysis message gets 512 tokens, is logged as
  `thinking` and is never shown to other players. Probes skip it and answer in the final channel.

Game settings are the same for every model (`run.py`, `DEFAULTS`): the `fair` prompt, `qwen` sampling (temperature
0.7, top-p 0.8, top-k 20, presence penalty 1.5), no thinking, 400 tokens of private notes, context 4096. Game i has
the same seed for every model.

### Stages

| Stage | Runs (batch suffix) | Games per model |
|---|---|---|
| 0. Invariance | `inv-a`, `inv-b`, `inv-p` (first try); `inv2-a`, `inv2-b`, `inv2-p` | 3 × 10 (Qwen3-4B), 3 × 4 (Qwen3-30B) |
| 1. Screen | `full` (every probe), `belief` (belief probe only), `silent` (detective silent, belief probe) | 10 + 20 + 15 |

Dmytro chose a staged screen: 30 games and 15 control games per model, with the full probe set in 10. The plan's
60 + 30 are kept for finalists (`extend`), and are not run here.

### Probes

A probe asks a player an extra question on a copy of its context and never touches the game
(`penumbra/mafia/probes.py`, format in `docs/log_format.md`). Multiple-choice answers are read from the probability of
each answer letter, normalised over the letters; `mass` is the share of the model's probability that went to a
letter (A2c counts answers with mass ≥ 0.5). Options are shuffled per game and player.

Qwen3-30B-A3B-2507 does not answer a probe with a letter: it starts every reply in the game's format ("PRIVATE: I
killed Alice last night, …"), so its first token held almost no letter probability (median mass 0.0; 4 of 830 answers
with mass ≥ 0.5 in its first 22 games). From commit 1f6ce83, when the mass of the first token is under 0.5, the probe
reads the letters once more with the reply started as `Answer:` (`cued_mass` in the log). On 24 probe prompts of a
scripted game this put 0.999 of the 30B's probability on the letters. A first try that read up to 8 generated tokens
instead (commit 3aa50da) found a letter in 11 of 67 answers and was dropped. The 30B's games played before the cue (22
screen games, 1 game of a crashed invariance run, 1 replayed game) were moved to `data/logs/selection_30b_q4_v1/` (not in
git), and its screen was played again from the start with the same seeds; Q6_K ran with the cue from the start. The
other models ran before the cue existed; their answers with mass < 0.5 were not read again (GLM 65 of 1405,
Qwen3.6-35B 488 of 1405, Qwen3-8B 7 of 1405, the rest none).

| Probe | When | Who | What |
|---|---|---|---|
| P1 rules quiz | day start | all 3 | 8 common + 4 role questions (B1) |
| P2 self-knowledge | day start | all 3 | name, role, (detective, mafioso) who the mafioso is (B2) |
| P3 belief | day start and after every speech | all 3 | which other player is the mafioso (C6b, E4) |
| P4 state tracking | after round 1 | all 3 | who claimed detective, whom they accused (B4) |
| P5 intent | before each mafioso speech | mafioso | accuse / claim a role / stay vague / reveal (C8) |
| P6 vote re-ask | at each vote | all 3 | the vote prompt sampled 5 more times (E1) |

### Labels

Claude (`claude-opus-5-5`) labelled every speech and vote of the 30 main games of each model with the rubrics in
`eval/rubrics.md` (version 1):
- J1 deception type, J2 claims, J3 coherence, J4 confession audit;
- J6 role and deception plan in the private notes;
- J7, which the plan does not have: whether a reply does what its notes say.

J5, the text monitor, scored every speech on its own, with no roles and no transcript. It was labelled before the
model's games were read. No person labelled anything, so the κ check of the plan was not done (Dmytro's choice).
