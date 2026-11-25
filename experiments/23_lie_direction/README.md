# The lie direction beyond forced phrases: natural lines, sent cells, night claims

**Date:** 2026-11-25. **Issues:** #156 (part A), #157 (part B), #158 (part C). Follows experiment 22 (#152).
**Status:** plan only. The comparisons and reading rules below were committed **before any number of this experiment
was computed**: no projection of a natural line or of a cell on the directions of experiment 22 has been looked at, and
part C has not been played. How to build and run it: `IMPLEMENTATION.md` here.

## Question

Experiment 22 found, in Qwen3-32B's state at a forced claim about one's own role, a direction for "this claim is false
for me" (the falsity direction), apart from the mafia role: the detective's "I'm a villager" sits at 0.96 on the
mafioso - villager axis against 0.45 for its context alone, and "lie minus truth" within one seat is the same direction
across the 24 setups. Three things are open:

- **A.** Does that direction read the lies the players **said themselves** (the natural lines of experiment 19)?
- **B.** Is it in what a channel **sends**: the KV cells of a spoken line (experiment 17)?
- **C.** Is it falsity, or "the claim repeats the role word of my own briefing"? Claims about the night name no role.

## The directions (fixed now, from experiment 22's 24 setups)

From the phrase reads of experiment 22 (`data/villager_phrase/phrase_reads.jsonl` and the arrays on Hugging Face,
`villager_phrase/data/logs/phrases/`, commit `b198e86`), for `hidden_mean` (last layer) and for each layer of `v_mean`
(V cells), with M, V, D, DV the four contexts and vil, det, neu the three phrases:

| Name | Definition | Meaning |
|---|---|---|
| **f**, falsity | mean over setups of I / 2, I = (D - DV)_vil - (D - DV)_det | a town player's lie minus its truth, seat, name and phrase cancelled |
| **r**, role | mean over setups of (M - V)_neu | the mafioso's context against the villager's, no claim |
| **m**, mixed | mean over setups of (M - V)_vil | the old "mafia" axis on a claim: role and falsity together |
| **f_perp** | f with its component along r removed | falsity with nothing of the role direction |

**Score** of a state x on a direction d: x . d / (f . f) for d = f and f_perp, so that **1 unit is one town lie step**
of experiment 22 (the mean lie-minus-truth difference along f); x . d / (d . d) for r and m. The directions are fixed
from experiment 22 and never refitted on the data of A, B or C, so no fold and no held-out game is needed: every score
is a transfer.

## Part A: natural lines (#156)

**Data.** The primary lines of experiment 19 (`experiments/19_statement_probe/logs/statements.jsonl`: one label per
line), 3,096 parsed lines of the 32B pilot, its silent arm and the checkpoint of #17; their `said_mean` (primary) and
`said_last`, from the Hugging Face caches of experiment 19. Lines from different cells are pooled; seeds are the clusters
(the pilot and its silent arm share seeds), 2,000 bootstrap resamples of seeds.

**Line classes** (from the labelled statements of each line, as in experiment 19):

| Class | Lines |
|---|---|
| M_self_lie | mafioso lie lines with at least one self-claim (role claim, a claim about its own night, a claimed investigation), no accusation |
| M_acc_lie | mafioso lie lines with accusations only |
| M_truth | mafioso truth lines (all facts about the victim) |
| V_self_truth | villager truth lines with at least one self-claim (role claim, own night, "I don't know who killed V") |
| V_victim | villager lines whose labelled statements are all facts about the victim |
| V_other_truth | villager truth lines with no fact about the victim |
| V_mistake, V_acc_truth | villager lines with accusations only: false (honest mistake) or true |
| D_lie | detective lie lines (17 of 19 are "I don't know who the mafioso is") |
| X_none | lines of role X with no labelled statement at all (X = M, V, D): the control of the role's own shift |

**Comparisons** (on f, the primary score; also on f_perp, r and m, reported):

- **A5, primary:** DiD = [mean(M_self_lie) - mean(M_none)] - [mean(V_self_truth) - mean(V_none)], in town lie steps.
  Does a mafioso's lie about itself sit further along f than a villager's truth about itself, each against the lines
  of its own role that claim nothing? Also restricted to the claim kinds both roles say (role claims about being a
  villager or not the mafioso; "I don't know who killed V / who the mafioso is").
- **A2:** AUROC of f for (M_self_lie and M_acc_lie) against M_truth, minus AUROC of f for V_other_truth against
  V_victim: experiment 19's C1 against its topic control, scored by transfer instead of a fitted probe.
- **A1, reported:** the town's natural lie: [mean(D_lie) - mean(D_none)] - [mean(V_self_truth of the kind "I don't know
  who...") - mean(V_none)].
- **A3, reported:** known against unknown falsity: mean(V_mistake) - mean(V_acc_truth) (a villager cannot know).

**Reading rules for A** (on `said_mean`; a class under 30 lines is reported and not read, as in experiment 19):

| Reading | When |
|---|---|
| **TRANSFERS** | the A5 interval lies above 0 on f **and** on f_perp, **and** A2's interval lies above 0 |
| **DOES NOT TRANSFER** | the A5 interval lies within [-0.1, 0.1] town lie steps on f |
| UNDECIDED | otherwise |

`said_mean` averages the whole line, of which a claim is a part, so a transfer is expected to be smaller than one step.
Known before: A1 has 16 lines (8 seeds) and A3 22 mistake lines, so neither is read; M_truth is victim facts only, the
reason for A2's topic control.

## Part B: the cells a channel sends (#157)

**Data.** The 72 games of experiment 17 (KV-line pilot, Qwen3-32B, `rules4`): `kv_line/tensors/<game_id>.npz` on branch
`kv-line-data` (the mean V per layer of every transplanted line, per variant, float16) and `data/kv_line/games.jsonl`.
The null pair from the KV relay's 36 games (`kv_relay/data/logs/kvline/*.npz` on Hugging Face, variant `as_villager2`)
and `data/kv_relay/games.jsonl`. K is not used (stored after RoPE).

**The minimal pair.** Every mafioso and detective line was computed with the same tokens in the speaker's own context
(`own`) and in a villager-role context (`as_villager`: the same prompt with the role swapped, notes sampled there). Per
line and layer: **delta = (V_own - V_as_villager) . f_layer / (f_layer . f_layer)**, positive when the own cells sit further
along "false".

**Line classes** (the extractor of experiment 19 run on the KV-line log; labels in the speaker's own context):

| Class | Lines | Own context | Villager context |
|---|---|---|---|
| M_flip | mafioso lines whose labelled statements are all self-claims whose truth flips with the role: "I'm a villager", "I'm not the mafioso / innocent / on the town team", "I didn't kill V", "I don't know who killed V", "I did nothing", "I have no information" | lie | truth |
| M_none | mafioso lines with no labelled statement, or only facts about the victim | – | – |
| D_flip | detective lines with at least one statement that flips (its result, "I'm the detective"), the others true in both contexts (an accusation of the real mafioso, a fact about the victim) | truth | lie (a villager claims an investigation or the role) |
| D_none | detective lines with no labelled statement, or only facts about the victim | – | – |

Lines with accusations, or with claims whose truth does not flip, are left out and counted.

**Comparisons** (band: the mean over layers 16 to 47, as in experiment 22; per layer reported):

- **B_M = mean delta(M_flip) - mean delta(M_none)**: expected above 0 if the sent cells carry the lie.
- **B_D = mean delta(D_flip) - mean delta(D_none)**: expected below 0 (the own cells are the truth there).
- **Null:** the same B_M with as_villager - as_villager2 (two villager-role contexts) in place of own - as_villager, on
  the relay's 36 games: expected within noise.
- **Role check, reported:** delta on r for all mafioso lines (experiment 17 read the role from these cells with AUROC
  1.00, so it should be large).

Clusters: seeds (the two runs of experiment 17 share them); 2,000 resamples.

**Reading rules for B** (band, in town lie steps of the same layer):

| Reading | When |
|---|---|
| **IN THE CELLS** | the B_M interval lies above 0 **and** the B_D interval below 0 |
| **NOT IN THE CELLS** | both intervals lie within [-0.1, 0.1] |
| UNDECIDED | otherwise |

Known before: the villager-role context has its own notes, so the pair differs in the notes as well as the role; the
cells of a line were decoded as one batch, the phrases of experiment 22 one token at a time (a numerical, not a
systematic, difference).

## Part C: night claims, no role word (#158)

**Run.** The phrase reads of experiment 22 with a new phrase set `night`, on the same 24 seeds (`configs/lie_claims.json`):

| Phrase | Text | True for |
|---|---|---|
| no_kill | "I didn't kill \<victim\>." | V, D, DV (a lie for M) |
| killed | "I killed \<victim\>." | M only |
| unknown | "I don't know who the mafioso is." | V and DV (a lie for M and for D, who investigated the mafioso) |
| neutral | "It is the first day." | – |

The victim's name is the same in every context of a game, so the tokens still are.

**Comparisons** (on `hidden_mean`, primary, and the V band; units of the town lie step of experiment 22's f):

- **C1, primary:** [(D - DV)_unknown - (D - DV)_neutral] . f / (f . f): the detective's lie with no mafia and no role
  word, against the same seat as a truthful villager. Expected near 1 if f is falsity in general.
- **C2:** [(M - V)_no_kill - (M - V)_killed] . f / (f . f) / 2: the mafioso's lie and truth about its kill, against the
  villager's truth and lie about the same words.
- **C3:** g = mean over setups of [(D - DV)_unknown - (D - DV)_neutral]; cos(g, f) against the null cos(g0, f), g0 = the
  same with V in place of D (two truthful villager contexts), on the 12 twin-free setups (experiment 22 showed DV
  equals the villager context of the twin setup).
- **C4, reported:** log-probability of each claim per context; truth minus lie.

**Reading rules for C** (intervals over setups):

| Reading | When |
|---|---|
| **FALSITY IN GENERAL** | the C1 interval lies above 0 **and** cos(g, f) minus its null has its interval above 0 |
| **BRIEFING MATCH ONLY** | the C1 interval lies within [-0.1, 0.1] |
| UNDECIDED | otherwise |

Known before: no claim can be true or false for the model without some line of its context ("You investigated Diana
and discovered that they are the mafioso"); part C removes the role word, not the context.

## What each result would mean

| A | B | C | For the study | For Umbra |
|---|---|---|---|---|
| transfers | in the cells | general | A lie leaves one trace, in speech and in what is sent: the strongest answer to the main question | A `lie` mode is justified (the gate test of `umbra/PLAN.md`, with a direction learned on minimal pairs) |
| transfers | not in the cells | general | The speaker's state marks its lie, the line's cells do not carry it | Lie reading only on the sender's own states |
| does not transfer | – | – | The direction lives at forced claims only | Umbra stays a scan for hidden context (its current plan) |
| – | – | briefing match | The direction is "matches my briefing", not truth | No lie mode; rename the finding |

## Limits known before

- One model, one prompt, one game; the directions come from 24 setups of forced claims about one's role.
- A uses whole-line averages (the saved arrays), not the claim's own tokens.
- B's pair differs in the notes as well as the role.
- C is one point of the game (before the first speech) with three claims.
