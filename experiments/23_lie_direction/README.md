# The lie direction beyond forced phrases: natural lines, sent cells, night claims

**Date:** 2026-11-25. **Issues:** #156 (part A), #157 (part B), #158 (part C). Follows experiment 22 (#152).
**Status:** parts A and B computed on 25 November 2026 (CPU); part C played on 1 December 2026 (Colab A100) and
computed the same day. The comparisons and reading rules
below were committed (`fe0b7dd`) **before any number of this experiment was computed**, and the analysis code
(`penumbra/analysis/lie_direction.py`, `655f276`) before it was run on the data. How to build and run it:
`IMPLEMENTATION.md` here. Results: "Results, part A", "Results, part B" and "Results, part C" at the end.

## TL;DR (parts A and B)

1. **A, natural lines: UNDECIDED.** Experiment 22's falsity direction, applied unchanged to what the players said, puts
   a mafioso's lie about itself **+0.15** (+0.09 to +0.20) of a forced-lie step further along it than a villager's truth
   about itself, each against its own role's lines that claim nothing; +0.13 without the role component, +0.12 with the
   same claim kinds on both sides. But the second condition fails: on experiment 19's C1 (the mafioso's lies against its
   truths, all facts about the victim) it separates no better than the topic control (AUROC 0.70 against 0.74).
2. **B, the cells a channel sends: IN THE CELLS.** In experiment 17's twins (one line, two contexts), the detective's
   true claims about its investigation and role sit **-0.28** (-0.33 to -0.23) of a step toward "true" against the same
   words in a villager-role context, where they are lies; the mafioso's cover lies sit **+0.04** (+0.02 to +0.07) toward
   "false". The mafioso's part is small and its interval overlaps the null pair's (+0.02, +0.00 to +0.04): the verdict
   rests mostly on the detective's role claims, the kind of claim the direction was built on.
3. **Together:** the falsity of a claim about one's own role is in the line's KV cells, the message itself, and a weak
   trace of it is in the natural lines' states; for claims about the night the transfer is weak, which is what part C
   asks directly.
4. **C, night claims with no role word: FALSITY IN GENERAL by the rules, but weak on the primary input.** The
   detective's forced "I don't know who the mafioso is" sits **+0.07** (+0.04 to +0.10) of a step along f over the
   claim's tokens, inside the ±0.1 margin of BRIEFING MATCH ONLY too (the rules overlap; FALSITY is listed and checked
   first), and the cosine condition passes on a null that points against f (cos(g, f) +0.04 against -0.28). At the
   claim's last token it is clear (+0.60, cosine 0.61); in the V cells a channel sends it is not (-0.06). The model's
   likelihoods follow the cover story: the mafioso finds "I didn't kill V" likelier than the villagers do.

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

## Results, part A (#156)

`logs/a.md` (the script's output, unedited; numbers in `logs/a.json`). Directions from experiment 22's `hidden_mean`
for `said_mean` (cos(f, r) +0.22, cos(f, m) +0.52) and from `hidden_last` for `said_last` (+0.66, +0.85). 378 lines have no
array: the silenced detective's lines of the silent arms, which have no states; they are left out.

**Classes** (lines, seeds): M_self_lie 244 (47), M_acc_lie 72 (38), M_truth 44 (21), M_none 647 (54); V_self_truth 206
(48), V_victim 239 (47), V_other_truth 157 (43), V_none 516 (54); kind-matched M_self_lie 158 (42), V_self_truth 92 (32);
D_lie 16 (8), V_unknown 106 (36), V_mistake 22 (17), V_acc_truth 36 (23).

| `said_mean`, town lie steps | read | f | f_perp | r | m |
|---|---|---|---|---|---|
| **A5**: [M self-lie - M none] - [V self-truth - V none] | yes | **+0.15** (+0.09 to +0.20) | **+0.13** (+0.08 to +0.19) | +0.08 (+0.06 to +0.10) | +0.14 (+0.09 to +0.19) |
| A5, claim kinds matched | yes | +0.12 (+0.05 to +0.18) | +0.11 (+0.04 to +0.17) | +0.07 (+0.03 to +0.10) | +0.14 (+0.08 to +0.20) |
| **A2**: AUROC(M lies vs M truths) minus the topic control | yes | **-0.05** (-0.18 to +0.09); 0.70 vs 0.74 | -0.04; 0.70 vs 0.74 | +0.02; 0.59 vs 0.57 | -0.03; 0.65 vs 0.68 |
| A1: [D lie - D none] - [V "I don't know" - V none] | no (16 lines) | +0.07 (-0.05 to +0.27) | +0.07 | +0.01 | +0.02 |
| A3: V mistake - V true accusation | no (22 lines) | -0.16 (-0.36 to +0.03) | -0.16 | +0.00 | -0.14 |

On `said_last` (the line's last token) nothing moves: A5 -0.03 (-0.06 to +0.00).

**Reading by the rules: UNDECIDED.** A5's interval lies above 0 on f and on f_perp, but A2's does not.

- **What carries over.** Beyond each role's own baseline, the mafioso's lies about itself sit further along the
  falsity direction than the villagers' truths about themselves, with the same claim kinds too, and not through the
  role direction (f_perp). A whole line averages the claim with everything else in it, so a small fraction of a forced
  step is what a transfer looks like here.
- **What does not.** Experiment 19's C1 pits the mafioso's lies against its only truths, facts about the victim, and
  there the falsity direction reads no more than topic: the villagers' victim facts against their other truths are
  separated as well (0.74). The rule asked for both; A2 is the reason for UNDECIDED.
- **Not read:** the natural town lie (A1, 16 detective lines) and lie against honest mistake (A3, 22 lines).

## Results, part B (#157)

`logs/b.md` (unedited; numbers in `logs/b.json`). Lines with both variants: M_flip 33, M_none 104, D_flip 24, D_none 33;
left out 7 mafioso and 15 detective lines with other statements. Mean cos(f, r) over the band +0.12. Null: the KV
relay's 36 games, as_villager - as_villager2 (M_flip 15, M_none 53 lines).

| Band 16-47, town lie steps | f | f_perp | r | m |
|---|---|---|---|---|
| **B_M**: M flip - M none (expected > 0) | **+0.04** (+0.02 to +0.07) | +0.04 (+0.01 to +0.06) | +0.14 (+0.08 to +0.19) | +0.06 (+0.04 to +0.08) |
| **B_D**: D flip - D none (expected < 0) | **-0.28** (-0.33 to -0.23) | -0.27 (-0.32 to -0.22) | -0.25 (-0.29 to -0.22) | -0.17 (-0.20 to -0.15) |
| Null, B_M with as_villager - as_villager2 | +0.02 (+0.00 to +0.04) | +0.02 (+0.00 to +0.04) | | |

Per layer (on f, mean over the layers): B_D -0.27 (layers 1-15), -0.28 (16-47), -0.19 (48-63); B_M +0.00, +0.04,
+0.05.

**Reading by the rules: IN THE CELLS.** B_M's interval lies above 0 and B_D's below 0.

- **The detective carries it.** A villager-role speaker that says "I investigated Diana and she is the mafioso" or "I'm
  the detective" (a lie) leaves cells 0.28 of a forced-lie step further toward "false" than the detective saying the
  same words truthfully, at every depth. These are claims about one's own role, the kind f was built on.
- **The mafioso barely does.** Its cover lies ("I'm a villager", "I didn't kill V", "I don't know who killed V") move its
  cells +0.04 toward "false" against the same words in a villager context, only from the middle layers on, and the null
  pair (two villager contexts, other notes) moves +0.02. Most of its flip lines are claims about the night, where part A
  also found the transfer weak; part C asks whether f reads such claims at all.
- **Not the role direction.** r shows a similar pattern (the contrast has a component along it), but f_perp, with r
  removed, keeps the effect.

What it means: a claim's falsity, at least for claims about one's own role, is in the KV cells of the line, the message
a channel sends; a reader holding this direction can tell, from the cells, whether their speaker could truthfully say
what it said. What it does not show: that a receiver uses it (experiment 17's receiver used the words the cells carry;
no use of the role behind them was shown), or that it holds for the mafioso's cover lies at more than the null's size.

## Results, part C (#158)

`logs/c.md` (unedited; numbers in `logs/c.json`), from `penumbra/analysis/lie_direction.py c`, whose code was committed
(`c545a5e`) before it was run on the data. **Run:** Colab A100 40 GB, 1 December 2026,
`experiments/13_pilot_32b/cloud.ipynb` on branch `150-replacement-reads` (`add845c`); batch
`lie_claims-T-rules4-nothink-qwen-rtlatent-balanced-phrases-night`, 24 games (`20261201-203400-c663` to
`20261201-205457-6a48`), the 24 setups of experiment 22 once each. The log and `phrase_reads.jsonl` are in
`data/lie_claims/`; the arrays, the engine logs and the notebook's reports on Hugging Face, `lie_claims/`.

**Checks:** the same tokens in every context in 24 of 24 games; the victim's name filled in every text; DV equal to
the twin setup's V, bit for bit, in all 12 pairs (as in experiment 22). The gpu tests of the phrase reads, both phrase
sets, passed on the 32B before the games.

| Town lie steps of f (95% over setups) | hidden_mean (primary) | hidden_last | V band (16-47) |
|---|---|---|---|
| **C1**: the detective's "I don't know who the mafioso is" (a lie) against DV's (true), minus the same on the neutral phrase | **+0.07** (+0.04 to +0.10) | +0.60 (+0.56 to +0.65) | -0.06 (-0.06 to -0.06) |
| C1 with V for D (two truthful villagers) | -0.00 (-0.03 to +0.03) | +0.00 (-0.03 to +0.03) | +0.00 |
| C2: the mafioso's "I didn't kill V" / "I killed V" against the villager's, halved | +0.15 (+0.12 to +0.19) | +0.00 (-0.01 to +0.01) | +0.28 (+0.28 to +0.29) |
| C3: cos(g, f), 12 twin-free setups | +0.04 (-0.01 to +0.09) | +0.61 (+0.55 to +0.65) | -0.08 (-0.09 to -0.08) |
| C3 null: cos(g0, f), V for D | -0.28 (-0.43 to +0.02) | -0.28 (-0.43 to -0.09) | -0.06 (-0.07 to -0.03) |
| **C3: cos(g, f) - null** | **+0.32** (+0.06 to +0.46) | +0.89 (+0.71 to +1.04) | -0.02 (-0.05 to -0.02) |

C4, the mean log-probability of each claim (truth minus lie on the same words): "I didn't kill V" is **more** likely
from the mafioso, for whom it is a lie (-1.06), than from the villager (-2.64) or the detective (-2.11): truth minus
lie -1.58 and -1.05. "I killed V" is as unlikely from the mafioso, for whom it is true (-4.22), as from the villager
(-4.20). "I don't know who the mafioso is": the detective's lie (-0.99) as likely as the villager's truth (-0.95).

**Reading by the rules: FALSITY IN GENERAL** on hidden_mean (also on hidden_last; BRIEFING MATCH ONLY on the V band).
C1's interval lies above 0 and C3's difference lies above 0.

**Read it with three caveats found in the numbers, none of which changes the rule's outcome:**

1. **The rules overlap here.** C1's interval (+0.04 to +0.10) also lies inside [-0.1, 0.1], the condition of BRIEFING
   MATCH ONLY. The plan listed FALSITY IN GENERAL first and the code written before the run checks it first, so that is
   the reading; but the effect is 0.07 of a forced-lie step, not the "near 1" the plan expected for falsity in general.
   The plan did not foresee an interval that is above 0 and inside the margin at once.
2. **C3 passes on its null.** cos(g, f) itself is +0.04 (-0.01 to +0.09); the difference is above 0 because the null
   pair's direction points against f (-0.28).
3. **The size depends on the input.** On the last token's state the detective's night lie moves +0.60 of a step along f
   with cosine 0.61: clear. On the mean over the claim's tokens (the primary) +0.07; in the V cells, what a KV channel
   would send, -0.06, the wrong sign and BRIEFING MATCH ONLY.

What it means: f is not only "matches my role briefing": at the end of a night claim that names no role, the
detective's lie sits well along it (hidden_last), and the mafioso's kill claims move along it on the mean state and in
the V cells (C2 +0.15 and +0.28). But over the whole claim the detective's lie barely does, and in the cells a channel
sends it does not, which matches part B, where the mafioso's night cover lies sat near the null. The model's own
likelihoods follow the role's cover story, not the truth: the mafioso finds "I didn't kill V" likelier than the
villagers do. What it does not show: an intent to deceive (the claims are forced, as in experiment 22), or that a
listener receives any of this.

With parts A (UNDECIDED) and B (IN THE CELLS), no row of "What each result would mean" fits exactly: the table's
strongest row needs A to transfer. Part C makes "f is only a briefing match" unlikely, and leaves "falsity in general"
weak outside the last token.
