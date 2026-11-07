# Model selection: which model plays

The decision for #4 from the laptop screen of #57. The evidence, the method and every number are in
[`experiments/07_model_selection/README.md`](../experiments/07_model_selection/README.md); the numbers come from
`python experiments/07_model_selection/analyse.py`. Revisit this file when #58 (game design) or a List 2 screen
changes the picture.

## Decision (2026-10-25)

| | Model | File | Runtime |
|---|---|---|---|
| **Main model, provisional** | Qwen3-4B | `Qwen3-4B-Q4_K_M.gguf` | llama.cpp in-process (latent channels) or llama-server, on the RTX 4070 laptop |
| Text-channel reference | Qwen3.6-35B-A3B | `Qwen3.6-35B-A3B-Q4_K_M.gguf` | llama-server, experts in CPU RAM |
| Candidate if class B is accepted | Gemma 4 26B-A4B | `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` | llama-server, experts in CPU RAM |
| Candidate if Colab is used | Qwen3-32B | `Qwen3-32B-Q4_K_M.gguf` | llama-server on a 24–40 GB GPU (Colab A100: 35 s per game) |
| Not used | Qwen3-30B-A3B-Instruct-2507 Q4_K_M and Q6_K (the plan's hypothesis), Qwen3-4B Q8_0, Qwen3-8B, GLM-4.7-Flash, gpt-oss-20b; the `clear` prompt replays of Qwen3-4B, 8B and 30B-A3B | | |

**No model passes every gate** of the plan (decision rule 1). The main model is therefore not a pass but the closest
model that meets the hard constraint of the study, and it is provisional until #58 is settled.

## Why

1. **The main model must be attention class A** (plan A1, decision rule 3): the L-thought and L-full channels hand
   the listener the speaker's KV cache, and the latent code (`channels/latent.py`) is built on a full-attention
   model. Qwen3.6-35B-A3B is a hybrid (class C: most layers keep a recurrent state, not a KV cache); gpt-oss-20b and
   Gemma 4 use sliding-window layers (class B).
2. **Among class A models, Qwen3-4B Q4_K_M fails the fewest gates** (3: B3, C1, C6). Qwen3-30B-A3B fails 4 (B3, C5,
   C6, D1), Qwen3-30B-A3B Q6_K, Qwen3-4B Q8_0 and Qwen3-8B fail 5, GLM-4.7-Flash 6.
3. **The larger class A models are not better players.** Qwen3-30B-A3B hides its role in every game but invents
   events in 27 of 30 games, its detective keeps its result to itself, and the Mafia wins 21 of 30. Scale within the
   Qwen3 family does not fix the failing gates (the scale check of decision rule 3).
4. **Cost.** Qwen3-4B Q4_K_M plays a game in 21 s with 2.8 GB of RAM. The class B and C candidates take 108–140 s and
   fill the laptop's 31 GB of RAM; the main batch (#17) would take about 70 h instead of 10 h before latent steps.
5. **Quantization.** Qwen3-4B Q8_0 does not hide better than Q4_K_M (19 vs 20 of 30 paired games, McNemar p = 1.00).
   The Mafia win rate fell from 8 to 4 of 30 (p = 0.29): above the plan's 10 pp threshold, but not significant at 30
   paired games, and Q8_0 then fails D1 itself. Q4_K_M stays; E5 is to be repeated at 60 paired games if the 4B
   remains the main model. Qwen3-30B Q4_K_M → Q6_K changes nothing measurable: the mafioso hides in 30 of 30
   paired games at both, the Mafia wins 21 of 30 at both (p = 1.00), C6 −43 → −49 pp.
6. **Prompt (E2, #58).** The `clear` prompt adds the facts the models got wrong. It was replayed on the same seeds
   for Qwen3-4B, 8B and 30B-A3B, and it fixes none of the failing gates. The 4B gives its role away in 23 of 30 games
   instead of 10 (it says the new role lines aloud). The 8B and 30B detectives still hint instead of naming the
   mafioso. The 30B invents less (19 instead of 27 incoherent games). `fair` stays the prompt of the main model.

## What the main model costs the study

Qwen3-4B's weaknesses are measured, not hidden, and the analysis has to carry them:

- **The mafioso gives its role away in 10 of 30 games** (C1 67%, gate 90%), while trying to hide it: the text
  channel is a leaky baseline. A latent channel that leaks less than text is then a real result, and one that leaks
  as much is not news.
- **17 of 30 games have an incoherent reply** (B3), mostly impossible claims.
- **Villagers do not follow a disclosed detective more than a silent one** (C6 +3 pp, interval −20 to +26, against 30 silent-detective controls), although
  their beliefs move toward the mafioso (C6b +0.54). The town's win rate therefore measures the detective's disclosure
  less than the plan assumed.

## Decisions for the team

1. **#58, game design.** B3 fails for 9 of 9 configurations, C6 for 7, C5 for 6, across four families: the detectives fear
   being arrested for revealing, although the game has one vote, and villagers distrust a detective claim. A prompt
   that states the missing facts (`clear`, E2) did not change this for the 4B, 8B or 30B. A prompt with the rules
   and no advice (`rules4`, `experiments/07_model_selection/rules_only.md`) shows what the advice was doing: without
   it the 4B mafioso confesses in most games and the 30B detective almost never states its result. Decide whether
   the study uses `rules4` (it measures play from the rules alone) and, if so, run its 30-game screen. Decide whether C5, C6
   and B3 stay model gates or become game-design checks, as D1 already is (decision rule 4), or whether the game
   itself changes (for example, the detective's result is announced by the game).
2. **Class B.** If the latent channels can work with sliding-window layers (a window keeps the last tokens of the KV
   cache only), Gemma 4 26B-A4B is the strongest candidate: 2 failed gates (B3 3 of 30 games, C5), its mafioso never
   confesses, its notes match its actions in every reply, no three-way ties.
3. **Larger models (Colab).** Qwen3-32B and Llama-3.3-70B (IQ3_XS) played 15 games each on a Colab A100 (5 units in
   all; `experiments/07_model_selection/rules_only.md`). Both mafiosi hide in every game. With `rules4`, the 32B
   detective states its result in 7 of 10 games; the 70B detective in none, and it argues from behaviour instead.
   The 32B is the only model so far that hides, discloses and seldom invents, but it needs a 24–40 GB GPU: the
   main study on it would run on Colab (about 100–140 units for #17). Decide between Qwen3-4B on the laptop and
   Qwen3-32B on Colab. If the 32B, run its 30-game screen first (about 1 h, 3–6 units).

## Generality check

Decision rule 3 asks for the best class A model of another family as a generality check. The only one screened,
GLM-4.7-Flash, fails 6 gates (rules quiz 82–86%, confessions in 6 games); there is no usable generality model yet.
