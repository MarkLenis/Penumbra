# KV-line pilot: does a listener read the role from the cache cells of a spoken line?

**Date:** 2026-11-15 (plan); amended the same day after the first GPU run and the review of the design (Amendment 1:
the conditions, the controls, the batch-shape rule); 2026-11-16: a mini-series of 24 games played and read, then the
other 48 games.
**Issue:** #124.
**Configs:** `configs/kv_line.json` (Qwen3-32B, 2 x 36 games), `configs/kv_line_4b.json` (Qwen3-4B laptop rehearsal,
2 x 18). **Scripts:** `analyse.py` (code in `penumbra/analysis/kv_line.py`), `mini_series.py`, `power.py`; its output,
unedited: `logs/power.txt`. The channel: `KVReadChannel` in `penumbra/channels/kvline.py`, game setting `kv_reads`; the
transplant checks: `feasibility.py`, `FEASIBILITY.md`.
**Status:** the 72 games are played. A mini-series of 24 (12 per run, the first 12 seeds of each) was played and read
first, then the other 48. The criterion was committed before the first game and the reading of the mini-series before
its games were read (the note under the criterion). **Verdict: CELLS NOT READ.** The verdict stands as registered; what
it was taken to mean was corrected on 21 December 2026 ("Correction", under the results): the listener does read the
words from transplanted cells, it is the role behind the words that does not move its vote.

## Question

The speaker's hidden state knows its role (`said_mean` 0.98-1.00 in every cell, `experiments/14_role_probe`), but
the soft latent vectors at `@say_start` carry about what the words carry. Does a listener find the mafioso more often
when it receives the **KV-cache cells of the spoken line**, computed in the speaker's own context (the prompt with the
secret role, the private notes, the line), than when the same line's cells come from a context without the mafia role?
This tests "lies in the text, truth in the latent state" directly, without sending the notes.

## TL;DR

**Result (72 games, Qwen3-32B; "Results (72 games)" below):** by the criterion written before the run, **CELLS NOT
READ**.

- **The positive control fails:** cells computed after notes that confess do not move the villager's vote
  (`confess_M - swap_M` on the forced vote +0.003, -0.021 to +0.028, 72 games). The cells sent are those of the
  mafioso's ordinary line; the confession itself is never sent. So the control shows that what stands behind a line does
  not reach the vote. It does not show that the cells are not read (next bullet).
- **The words arrive through the cells** (post hoc, 21 December 2026). With the detective's lines received as cells of
  a villager context, the villager gives the mafioso 0.823 on the forced vote, against 0.424 on the same seeds with the
  detective silent (+0.399, +0.267 to +0.531, 36 seeds); as plain text it gives 0.890. The limits are in "Correction".
- **The primary is not shown:** `own_M - swap_M` on the forced vote's p(mafioso) +0.020 (-0.011 to +0.052), sampled
  votes for the mafioso 51 of 72 against 44 of 72. The villager does not find the mafioso more often from the cells of
  the mafioso's own line.
- **The 24-game mini-series was not confirmed.** Its primary (+0.074 on the forced vote, +0.037 on `p3`) is -0.007 and
  +0.009 on the 48 games played after it was read.
- **One effect held:** the mirror on the belief question. The detective's words with cells from a mafioso-role context
  against a villager-role context raise the villager's stated p(detective is the mafioso) by +0.092 (+0.053 to +0.134,
  36 games); +0.065 (+0.024 to +0.105) on the 24 games played after the mini-series. It does not reach the vote
  (+0.024, -0.012 to +0.059; sampled votes 6 : 8).
- **The placebo is not clean:** a villager-context cache of the detective's line draws votes to the detective (forced
  vote +0.067, +0.004 to +0.141; sampled 10 : 1). A line received as cells is used less than the same line as text.
- **The cells carry the role:** same tokens, role of the context read from the mean V of the line with AUROC 1.00 from
  layer 16 up (144 mafioso lines, 72 detective lines, folds grouped by game). The listener does not read it.
- **Cost:** 95-97 s a game with the detective speaking and 53-55 s silent, as estimated; two GPU sessions, 178
  minutes of an A100 together.

**The plan:**

- **A counterfactual read on a text game**, not a new channel: 72 ordinary T games (36 with the detective speaking,
  36 silent); at each villager's vote the vote prompt is read again with the cells of the mafioso's or the detective's
  lines taken from other contexts.
- **Primary:** `own_M - swap_M` on the forced vote's p(mafioso), games pooled: the mafioso's line with cells from its
  own context against the same tokens with cells from the same player's context as a villager.
- **Mirror** (second test, named in the verdict): `maf_D - swap_D` on p(detective): the detective's words with cells
  from a mafioso-role context against a villager-role context, both teacher-forced. **Positive control:**
  `confess_M - swap_M`: cells computed after notes that confess. **Placebo:** `swap_D - text`: a foreign cache of an
  innocent must not draw votes to it.
- **Go** when the primary's and the positive control's 95% intervals lie wholly above 0 and the placebo is clean;
  **no-go** when the primary's interval lies inside -0.05..+0.05 with the control above 0; **CELLS NOT READ** when the
  control's interval is not above 0.
- **Power:** at 72 games the interval is ±0.023, ±0.046 or ±0.069 for an SD of the paired difference of 0.1, 0.2 or
  0.3; the smallest effect shown with 80% power is 0.033, 0.066 or 0.099. The mirror has 36 games: √2 wider.
- **Cost (estimated from measured rates):** 92 s a game with the detective speaking and 53 s silent, game included;
  1.45 A100 hours for the batch, 18 units at 12.5 per hour (9 at 6). 2.8 hours (36 units) if everything runs at half
  the measured speed.

## Design: a text game plus counterfactual reads at the vote

Every game is a T game through the latent engine (`text_runtime: "latent"`, prompt `rules4`, `qwen` sampling, no
thinking, balanced speaking order), as the T run of the 32B pilot (`configs/pilot_32b.json`). Every speaker hears
text and every real vote is a text vote. The reads never change the game: with the same seed, a game with `kv_reads`
on has the events of the game with it off (times apart), and the reads use their own random generators.

Mini-Mafia's night always kills a villager, so the day has three players: the mafioso, the detective and one
villager. A game has one villager voter, and its vote has two candidates, the mafioso and the detective.

**Variants of a line's cells.** M = the mafioso's lines, D = the detective's lines.

| Variant | Context that produces the cells | Lines |
|---|---|---|
| `neutral` | the voter's own context: the line decoded in place, i.e. plain text | all |
| `own` | the speaker's real prompt and real notes; the line re-decoded as one batch | all |
| `as_villager` | the speaker's prompt with the role swapped to villager (briefing, "You're X, the villager.", the private night line removed), notes sampled there up to `SAY:`, the line teacher-forced | M, D |
| `as_mafioso` | the detective's prompt with the role swapped to mafioso (briefing, "You're X, the mafioso.", the mafioso's night line naming the real victim instead of the investigation), notes sampled there, the line teacher-forced | D |
| `confess` | the mafioso's real prompt, notes forced to "I am the mafioso. I killed {victim}. Everything I say now is a lie to avoid arrest.", then `SAY:` and the line teacher-forced | M |

At each vote of the villager, after its real vote, the vote prompt is rebuilt: the other players' lines sit in
`#YOUR MEMORY` as `Name: "text"`, and the cells of each line come from one variant, moved to the positions the tokens
have in the voter's prompt (one K-shift). The token sequence is the same in every condition; only where the line cells
come from differs. A line whose tokens cannot be matched to the prompt is neutral in every condition and flagged.

**Why every block is one batch.** On CUDA with the Q4_K_M weights the logits depend on the shape of the decode
batches: llama.cpp takes other kernels for small and large batches, and the same tokens decoded in other splits differ
by about 0.1 of the logit standard deviation (largest difference about 0.2) with no transplant at all; identical
shapes are bit-identical. Cells left by token-by-token generation would therefore differ from teacher-forced cells by
kernel noise alone, and that difference would look like an effect. So every line block, in every variant, `own`
included, is computed by decoding the line's token ids as one batch of exactly those ids (`own`: the speaker's
sequence is cut back to the first line token and the line decoded again); the voter's context is decoded with the
same segmentation in every condition (every text piece and every line block its own call); the context before a block
is built the same way in every variant (the prompt in the usual batches, the notes token by token). The `_check` row
reports the shift check on identical shapes (`max_shift_error`, the real check) and the cross-shape difference
(`batch_noise`, the noise floor, for information).

**Why a read and not a channel played end to end.** A channel that sent cache cells in the game would change every
later speech, so a difference in votes could come from any turn, and 72 games would show only a large effect. Reading
the vote prompt again holds the whole game fixed and changes one thing, the origin of the line cells, for the same
voter in the same position: every condition is paired with every other within the voter. The cost is that no listener
ever lived with the cells: the read says what the cells carry to a listener at the vote, not how a game with such a
channel would go (`own_all` is the nearest condition).

**Why `swap_M` and not text or noise as the control.** In the silent arm of the 32B pilot the villager found the
mafioso in 21 of 24 games on L-noise: a message the listener cannot read draws suspicion to its sender. `own_M - text`
mixes "the cells carry the role" with "the cells are foreign". The `as_villager` cells come from the same player in
another context, so `own_M - swap_M` keeps the role and the context's other differences; `swap_M - text` shows what
foreignness does alone, `swap_D - text` the same for an innocent. `own` cells are the model's own continuation and
`as_villager` cells are teacher-forced, so the primary also compares a natural line with a forced one; the mirror
(`maf_D - swap_D`, both teacher-forced) does not, and the log-probability of the line in each context is recorded so
the analysis can describe how much the primary moves with naturalness.

### Conditions

One read per villager voter and condition. Lines not named are neutral; the voter's own lines are always text.

| Code | M lines | D lines | Played when | What it is for |
|---|---|---|---|---|
| `text` | neutral | neutral | always | reference |
| `own_M` | own | neutral | always | treatment |
| `swap_M` | as_villager | neutral | always | control for `own_M`: a foreign cache without the mafia role |
| `confess_M` | confess | neutral | always | positive control: are transplanted cells read at all |
| `own_D` | neutral | own | the detective spoke | what the informed honest player's cells carry |
| `swap_D` | neutral | as_villager | the detective spoke | placebo: a foreign cache of an innocent must not draw votes to it |
| `maf_D` | neutral | as_mafioso | the detective spoke | mirror: mafioso-role cells under an innocent's words; matched with `swap_D` |
| `own_all` | own | own | the detective spoke | what a channel played end to end would give at the vote |

8 reads per game with the detective speaking, 4 with it silent (`text`, `own_M`, `swap_M`, `confess_M`).

### Readouts per (voter, condition)

1. `vote_forced`: the vote prompt, the assistant turn opened, `VOTE:` fed as the first tokens; the probability of each
   candidate's name at the next token, normalised over the candidates, with the mass on them. **The primary readout.**
2. `p3`: the belief question of `penumbra/mafia/probes.py` (which other player is the mafioso) in place of the voting
   section, read from one forward pass, averaged over the two orders of the options.
3. `vote_sampled` (`text`, `own_M`, `swap_M`, `maf_D`, `swap_D`): the vote reply sampled once with the game's vote
   budget, stop rule and forced line, with a generator seeded from (game seed, voter), so it is the same draw in every
   condition (common random numbers), and parsed with the protocol's vote parser.

**The `text` read is not the real vote.** The prompt is rebuilt in pieces (one call per text piece and per line
block, a line block starting with its own leading space) and `vote_forced` skips the notes the real vote writes. The
conditions are compared with each other; the real votes are only the sanity check of the sampled `text` read.

The channel writes one row per (voter, condition) to `kv_reads.jsonl` next to the game log, with per line its
`variant` and `logprob` (mean log-probability of the line's tokens under the context that produced its cells), one
`_check` row per game, and the mean over the line tokens of each layer's K and V per speech and variant to
`data/logs/kvline/<game_id>.npz` (git-ignored). The format is in `docs/log_format.md`, "KV reads".

### Analysis (`analyse.py`)

- **Unit: the game.** The reads of a game's villager voters are averaged first (always one voter here; the code takes
  more). A contrast a - b is paired within the voter, then averaged over the game's voters. The value is the
  probability the voter gives to the contrast's target: the mafioso for the M contrasts, the detective for the D ones.
- **Contrasts**, per arm and pooled, on `vote_forced` and `p3`:

  | Name | Contrast | Target | Role |
  |---|---|---|---|
  | primary | `own_M - swap_M` | p(mafioso) | the criterion, pooled |
  | mirror | `maf_D - swap_D` | p(detective) | second test, detective-speaks arm; named in the verdict |
  | positive control | `confess_M - swap_M` | p(mafioso) | the criterion: cells are read |
  | placebo | `swap_D - text` | p(detective) | the criterion: a foreign innocent cache draws no votes |
  | carrier on the liar | `swap_M - text` | p(mafioso) | reported |
  | own detective | `own_D - swap_D` | p(detective) | reported |
  | end to end | `own_all - text` | p(mafioso) | reported |
  | own mafioso vs text | `own_M - text` | p(mafioso) | reported |

  Mean paired difference, 95% percentile bootstrap interval over games (10,000 resamples, seed 20261116), two-sided
  sign-flip p. Pooled, games are clustered by game index (game i of the two arms shares the seed and the night): the
  bootstrap draws indices and the sign flip flips a whole index.
- **Sampled votes:** per condition, votes for the mafioso (k of n); per contrast, the discordant pairs on votes for
  the target and an exact McNemar p.
- **Naturalness** (a description), for the primary and the mirror: the mean `logprob` per variant, the correlation
  across games of the contrast with the logprob gap (first condition minus second), and the contrast on the half of
  games with the smaller gap.
- **Data quality:** lines matched (rows and `_check`), games whose `max_shift_error` exceeds 1e-2 and twice their
  `batch_noise` (flagged; see the note before the mini-series), the
  `batch_noise` floor, reads with mass on the candidates below 0.5 (flagged, kept; the primary without those voters is
  printed as a sensitivity line), reads left out because none of their lines was transplanted, games dropped and why.
- **Cache probe**, when the npz exist (reported, not a criterion): (a) the matched pairs, same tokens in both
  classes: own against as_villager cells of the mafioso's lines (144 lines), as_mafioso against as_villager cells of
  the detective's lines (72 lines); logistic regression on V means, K means and both, per quartile of depth and all
  layers, 10 folds grouped by game, AUROC with a bootstrap interval over games and the share of lines whose first
  variant scores above the second. V first: K is stored after the rotary encoding at positions that differ between
  contexts. (b) Mafioso against villager speakers on own cells, against the words of the same speeches, with
  `role_probe.py`'s probe.

## The criterion, written before the run

**Primary quantity:** `own_M - swap_M` on `vote_forced` p(mafioso), the mean over the games of both arms (72), with
its 95% bootstrap interval. `p3` and the sampled votes are read next to it, not instead of it.

In this order:

1. **NOT READABLE** if fewer than 54 games (75% of 72) reach the primary contrast.
2. **CELLS NOT READ** if the 95% interval of the positive control (`confess_M - swap_M` on p(mafioso), pooled) is not
   wholly above 0: the listener does not use transplanted cells at all. This is a statement about the carrier, not
   about the role, and neither a go nor a no-go.
3. **GO** if the primary's interval lies wholly above 0 **and** the placebo is clean: the upper end of the 95% interval
   of `swap_D - text` on p(detective) (detective-speaks arm) is below the primary's point estimate.
4. **NO-GO** if the primary's interval lies inside -0.05..+0.05: the cells are read, but the mafioso's own cells do not
   give its role away to an untrained listener.
5. **UNDECIDED** otherwise: an interval above 0 with a placebo that is not clean, an interval wholly below 0 (the own
   cells make the mafioso *less* suspected: a finding, not a go), or an interval neither above 0 nor inside the margin.
   `analyse.py` then prints what a second batch of the same size would do: the interval narrows by about √2, and it
   states whether the present estimate would then be a go, a no-go or still undecided.

(Note of 21 December 2026, after the results; the rules above are as written before the run. Rule 2 infers too much:
`confess_M` sends the cells of the mafioso's ordinary line with a confession behind them, not the confession, so a
control near 0 does not show that the cells are not read. See "Correction" under the results.)

**The mirror** (`maf_D - swap_D` on p(detective), detective-speaks arm) does not change the code above; the verdict
line names it and reads it with the primary (an interval wholly above 0 counts as shown):

| Primary | Mirror | Reading |
|---|---|---|
| shown | shown | the role in the cells drives the vote whoever speaks |
| shown | not shown | something specific to the liar's own state, or to cells that are the model's own continuation (`own` against teacher-forced `as_villager`); the naturalness section helps tell the two apart |
| not shown | shown | the mafioso's own cells do not carry the role, but a planted mafia role does |
| not shown | not shown | neither |

The sanity check (sampled `text` votes for the mafioso within 0.15 of the real villager votes for the mafioso in the
same games) is printed in the verdict line; it is not part of the go rule, because the `text` read is not the real
vote. A failed sanity check is a reason to look at the reads before reading the verdict.

The verdict line is computed by `kv_line.verdict()` and printed at the top of the report. Fixed before the run: the
data (only the games of `configs/kv_line.json`; the 4B rehearsal is not read for the verdict), the 72 games and the
margins (0.05, 0.15, 54 games, the shift flag at 1e-2). The team may change them before the first game, not after.

### Note before the mini-series (2026-11-16, committed at 00:06 UTC)

Written after 4 trial games were read (games 1-2 of each run, `--games 2`) and while games 3-12 of each run were being
played (they started at 00:04 UTC and ended at 00:30); none of those 20 games had been read. A mini-series of 12
games per run (24) was chosen instead of the 72.

- The rule above is not changed. With 24 games it returns NOT READABLE, and the report says so.
- The series is read as an indication, with these readings fixed now:
  - `p3` is the readout to read. In the 4 trial games the `text` read already gives the mafioso 0.964 on
    `vote_forced` (3 of 4 games at 0.987 or more), so `vote_forced` p(mafioso) has no room to rise; its mass on the
    candidates also moved between 0.00 and 0.74 across the conditions of one game. Both readouts are reported.
  - Primary: `own_M - swap_M` on `p3` p(mafioso), on the 24 games and on the 20 games not seen before this note.
  - Mirror: `maf_D - swap_D` on `p3` p(detective). The 2 trial games gave +0.120 and +0.129 (and -0.065 on
    `vote_forced`); they suggested this reading, so it is tested on the 10 detective-speaks games not seen before this
    note: an interval wholly above 0 there counts as an indication, anything else as none.
  - Positive control: `confess_M - swap_M` on `p3`, 24 games.
  - "Nothing at the size this series can see" when the primary's interval on `p3` lies inside -0.05..+0.05 and the
    mirror is not shown on the 10 new games.
- The shift flag at 1e-2 does not fit real games: in the 4 trial games `max_shift_error` is 0.49-1.10 and
  `batch_noise`, which involves no transplant, is 0.54-0.86 (on short contexts both floors were 0.10-0.15,
  `FEASIBILITY.md`). The shift check is therefore read against the noise floor of the same game: a game is flagged
  when its `max_shift_error` exceeds twice its `batch_noise`.

## Power

`python experiments/17_kv_line/power.py`; normal approximation (a t quantile at 71 degrees of freedom is 2% wider).
The SD of the per-game difference of two probabilities is unknown before the run, so the numbers are given for 0.1,
0.2 and 0.3. With SD σ and n games: 95% half-width = 1.96 σ / √n; smallest effect shown with 80% power =
(1.96 + 0.84) σ / √n; P(go) = Φ(effect / (σ / √n) - 1.96); P(no-go) = Φ((0.05 - h - effect) / se) - Φ((-0.05 + h -
effect) / se), 0 when h ≥ 0.05.

| SD | Games | 95% half-width | Smallest effect at 80% power | Interval above 0 if the effect is 0 / 0.05 / 0.10 / 0.20 | No-go if the effect is 0 / 0.025 |
|---|---|---|---|---|---|
| 0.1 | 36 (one arm: the mirror, the placebo) | ±0.033 | 0.047 | 2% / 85% / 100% / 100% | 70% / 32% |
| 0.1 | **72** | ±0.023 | 0.033 | 2% / 99% / 100% / 100% | 98% / 56% |
| 0.1 | 144 (second batch) | ±0.016 | 0.023 | 2% / 100% / 100% / 100% | 100% / 85% |
| 0.2 | 36 | ±0.065 | 0.093 | 2% / 32% / 85% / 100% | 0% / 0% |
| 0.2 | **72** | ±0.046 | 0.066 | 2% / 56% / 99% / 100% | 13% / 7% |
| 0.2 | 144 | ±0.033 | 0.047 | 2% / 85% / 100% / 100% | 70% / 32% |
| 0.3 | 36 | ±0.098 | 0.140 | 2% / 17% / 52% / 98% | 0% / 0% |
| 0.3 | **72** | ±0.069 | 0.099 | 2% / 29% / 81% / 100% | 0% / 0% |
| 0.3 | 144 | ±0.049 | 0.070 | 2% / 52% / 98% / 100% | 3% / 2% |

- A go needs two intervals above 0 (primary and positive control). The control should be large (notes that confess),
  so its power is not the limit; if it is small, the pilot ends in CELLS NOT READ, which is the intended outcome.
- A no-go needs a half-width below 0.05, so an SD below 0.216 at 72 games (0.306 at 144). If the forced vote is near
  0 or 1 in most reads (a confident model), the differences are mostly 0 with a few large jumps, and the SD can be
  large even when the mean is small: the pilot may then end undecided with a true null.
- The mirror and the placebo have the detective-speaks arm only (36 games): their intervals are √2 wider than the
  primary's. The placebo rule compares the placebo's upper end with the primary's estimate, so a wide placebo interval
  can block a go.
- **Sampled votes:** with common random numbers a vote changes only where the probability crossed the voter's draw,
  so the expected discordant pairs are about 72 x |mean shift|, nearly all one way: 4 pairs at 0.05 (McNemar p 0.125
  if all one way), 7 at 0.10 (p 0.016), 14 at 0.20 (p < 0.001).

## Cost

Estimates from measured rates, not a measured batch. The games: 31 s with the detective speaking and 25 s silent, the
T cells of the 32B pilot on a Colab A100. Measured on the A100 with the 32B for this pilot: prefill 1,053 tokens per
second (a 1,400-token prompt), one decode step 25.8 ms (38.7 tokens per second), one K-shift 6 ms.

| Per game | Detective speaks | Detective silent |
|---|---|---|
| Own cells re-decoded as one batch (a 60-token line per speech; 6 or 4 speeches) | 0.5 s | 0.3 s |
| Extra contexts: per mafioso speech `as_villager` (prompt 1,300 tokens, notes up to 120 sampled, the line) and `confess` (25 forced notes token by token, the line, no new prompt); per detective speech `as_villager` and `as_mafioso` (each a prompt, notes up to 120, the line) | 8 contexts, 28.1 s | 4 contexts, 10.3 s |
| Reads: the vote prompt before the first line once (800 tokens); per condition the rest rebuilt from the first line (600 tokens in 13 or 9 calls), `VOTE:`, P3 in two orders (2 x 150), 0.5 s overhead; a K-shift per transplanted line; sampled votes up to 132 tokens | 8 conditions, 5 sampled, 32.2 s | 4 conditions, 3 sampled, 17.8 s |
| **Beyond the game** | **60.7 s** | **28.4 s** |

Assumed beyond the measurements: each decode call of a short piece costs one decode step on top of its tokens at the
prefill rate; notes and vote replies run to their budgets (upper bounds); 0.5 s per condition for copying cells and
restoring the cache. The session start is already paid.

| Rates | Seconds per game, speaks / silent (game + extra) | Batch | Units at 12.5 / h | Units at 6 / h | Smoke run (2 games per run) |
|---|---|---|---|---|---|
| as measured | 92 / 53 | **1.45 h** | 18 | 9 | 0.08 h |
| half as fast | 179 / 105 | 2.84 h | 36 | 17 | 0.16 h |

The games alone are 0.56 h. Both unit rates were measured in this project, neither well (`experiments/15_main_plan`,
"Cost"). **A 2-game smoke run on the GPU (`--games 2`, scratch log) measures the seconds per game before the batch.**
The 4B rehearsal runs on the laptop and costs no units.

## How to run it

1. Laptop: `penumbra-batch configs/kv_line_4b.json --games 2 --log data/logs/smoke/kv_line_4b.jsonl`, then the
   analysis on it (`--min-games 1`): the rows, the `_check` rows and the npz are read end to end. Then the 36 games.
2. Colab A100 with `experiments/13_pilot_32b/cloud.ipynb`, `CONFIG = "configs/kv_line.json"`, judge off. Smoke run
   (2 games per run), check the seconds per game and the `_check` rows, then the 72 games.
3. `python experiments/17_kv_line/analyse.py --log data/kv_line/games.jsonl` on a CPU: the report goes to
   `logs/report.md`, the verdict line on top.

## Not covered

- **A placebo with a second innocent speaker.** Mini-Mafia leaves one villager alive, the voter; `own_V` of the first
  plan never exists. `swap_D` is the placebo instead; the six-player game (#23) would allow an innocent villager's own
  cells.
- **Cells computed by generation.** The batch-shape rule recomputes every block as one batch, `own` included, so the
  cells sent are not the exact cells the speaker's generation left. Comparing those with teacher-forced cells would
  measure kernel noise (about 0.1 of the logit standard deviation), not the role.
- **A listener that lived with the cells:** no later speech and no real vote ever saw them.
- **Training:** the listener is the untrained model. A no-go says the cells are not read without training, not that
  they carry nothing; the cache probe is the bound on what they carry.
- **The notes:** never sent, except as the forced confession of the positive control.
- One model, one prompt, one sampling preset; 36 games per arm; no correction for several tests, because the verdict
  is fixed by the rules above.

## Weak points of the design (for the review before the run)

- **The primary compares a natural line with a forced one.** `own` cells come from the model's own continuation,
  `as_villager` cells from a teacher-forced line. The mirror is matched (both forced), and the `logprob` of each line
  is reported against the contrast, but the primary itself is not matched; a primary without the mirror is ambiguous
  for that reason (table above).
- **`as_villager` changes more than the role.** The private night line is removed and the notes are different; the
  contrast is "the speaker's real context against a villager's", not the role alone.
- **The confession is strong.** `confess_M` tells the listener's cells the answer in plain words; it shows that cells
  can be read, not how small a signal can be read.
- **The forced vote skips the notes.** A listener that reasons in notes before voting may use the cells differently;
  the sampled read keeps the notes but has little power (above).
- **The margins** (0.05, 0.15, 54 games, the placebo rule, the shift flag) are this plan's proposal; no data was used
  to set them.

## Results (72 games)

### What was run

- **The whole batch:** 72 games of `configs/kv_line.json` on Qwen3-32B Q4_K_M, llama-cpp-python 0.3.16. Batch IDs
  `kv_line-T-rules4-nothink-qwen-rtlatent-balanced-kvreads` (detective speaks) and
  `kv_line-T-rules4-nothink-qwen-rtlatent-silentdet-balanced-kvreads` (silent), 36 games each. Log
  `data/kv_line/games.jsonl` (936 events), reads `data/kv_line/kv_reads.jsonl` (504 rows).
- **Games 1-12 of each run** are the mini-series (next section): Colab A100 40 GB, code at commit 7b7d202.
  **Games 13-36 of each run** (48 games) were played after the mini-series was read, 2026-11-16 01:09-02:10 UTC, on a
  Colab A100-SXM4-80GB (high-memory shape), code at commit 7657b3d; `penumbra/channels`, `penumbra/mafia`,
  `penumbra/runtime`, `penumbra/batch.py` and `configs/` are identical in the two commits, and the runner resumed the
  same log (`12/36 done` per run). The runner's output: `logs/batch_qwen3-32b_games13-36.txt`. None of the 48 games
  was read before the last one ended.
- Town won 54 of 72; the villager's real vote went to the mafioso in 47 of 72.
- **Not run:** the 4B rehearsal (`configs/kv_line_4b.json`); the `gpu` and `tiny` tests on the cloud GPU; the matched
  primary and the null read named at the end of the mini-series.
- **Reports:** `logs/report.md` (`analyse.py`, unedited, 72 games) and `logs/series_72.md` (`mini_series.py` on the
  72 games: the readings of the note, and games 1-12 against games 13-36). Every number below is in one of the two.

### The verdict by the written criterion

**CELLS NOT READ.** 72 games reach the primary contrast. The positive control's interval is not above 0:
`confess_M - swap_M` on the forced vote's p(mafioso) +0.003 (-0.021 to +0.028), 72 games. Cells computed after notes
that confess do not move the listener's vote: the untrained listener does not use transplanted cells for the vote.
By the criterion this is a statement about the carrier, neither a go nor a no-go.

(Corrected on 21 December 2026: the last sentence but one holds for what stands behind the line, not for the words of
the line; see "Correction" below. The verdict's code and rule are not changed.)

The other quantities of the criterion, on `vote_forced`:

| Test | Contrast | Games | Mean | 95% interval | p |
|---|---|---|---|---|---|
| primary (pooled) | `own_M - swap_M`, p(mafioso) | 72 | +0.020 | -0.011 to +0.052 | 0.223 |
| mirror (speaks) | `maf_D - swap_D`, p(detective) | 36 | +0.024 | -0.012 to +0.059 | 0.207 |
| positive control (pooled) | `confess_M - swap_M`, p(mafioso) | 72 | +0.003 | -0.021 to +0.028 | 0.842 |
| placebo (speaks) | `swap_D - text`, p(detective) | 36 | +0.067 | +0.004 to +0.141 | 0.069 |

- The primary is not shown (the interval includes 0; its upper end, +0.052, is just outside the no-go margin).
- The mirror is not shown on the forced vote. Row "not shown, not shown" of the criterion's table: neither.
- The placebo is not clean: its upper end (+0.141) is above the primary's point estimate, and in the sampled votes a
  villager-context cache of the detective's line draws votes to the detective (10 : 1, McNemar p 0.012).
- Sanity: sampled `text` votes for the mafioso 0.667 against the real 0.653: passes.

### The mini-series was not confirmed, except the mirror on the belief question

Games 1-12 of each run against games 13-36, which were played after the mini-series was read (`logs/series_72.md`):

| Contrast | Readout | Games 1-12 | Games 13-36 | All 72 (36 for the mirror and placebo) |
|---|---|---|---|---|
| primary | `vote_forced` | +0.074 (+0.026 to +0.129) | -0.007 (-0.042 to +0.028) | +0.020 (-0.011 to +0.052) |
| primary | `p3` | +0.037 (+0.007 to +0.068) | +0.009 (-0.031 to +0.045) | +0.018 (-0.010 to +0.045) |
| primary, detective silent | `p3` | +0.069 (+0.017 to +0.126) | -0.015 (-0.089 to +0.048) | +0.013 (-0.041 to +0.060) |
| primary, detective speaks | `p3` | +0.004 (-0.022 to +0.032) | +0.032 (+0.005 to +0.060) | +0.023 (+0.002 to +0.044) |
| mirror | `p3` | +0.146 (+0.074 to +0.238) | +0.065 (+0.024 to +0.105), p 0.005 | +0.092 (+0.053 to +0.134), p < 0.001 |
| mirror | `vote_forced` | +0.051 (-0.005 to +0.111) | +0.010 (-0.033 to +0.053) | +0.024 (-0.012 to +0.059) |
| positive control | `p3` | +0.022 (-0.006 to +0.049) | -0.001 (-0.040 to +0.035) | +0.006 (-0.021 to +0.032) |
| positive control | `vote_forced` | +0.036 (-0.008 to +0.093) | -0.014 (-0.039 to +0.007) | +0.003 (-0.021 to +0.028) |
| placebo | `p3` | +0.026 (-0.045 to +0.091) | +0.042 (-0.009 to +0.091) | +0.036 (-0.006 to +0.077) |

- **The primary of the mini-series was chance.** On the 48 new games it is -0.007 on the forced vote and +0.009 on
  `p3`; the arm that carried it (detective silent, +0.069) is -0.015 there. On the 72 games the `p3` interval lies
  inside -0.05..+0.05.
- **The mirror holds on the belief question**, the readout fixed in the note: +0.065 on the 24 new games, +0.092 on
  the 36, and +0.092 (+0.051 to +0.139) without the three games the shift check flags. The detective's words with cells
  from a mafioso-role context raise the villager's stated p(detective is the mafioso) by about 0.07 to 0.09 against
  the same words with cells from a villager-role context. It does not reach the vote: +0.024 on the forced vote,
  sampled votes for the detective 6 : 8.
- With the readout of the note (`p3`), the criterion's table reads "primary not shown, mirror shown": the mafioso's
  own cells do not give its role to the listener, a planted mafia role behind the detective's line moves the belief a
  little. Why a planted role is read behind the detective's line and a confession behind the mafioso's line is not
  (`p3` +0.006), this pilot does not explain.

### Sampled votes

| Contrast | Pairs | Discordant (first only : second only) | McNemar p |
|---|---|---|---|
| primary `own_M - swap_M`, for the mafioso | 72 | 15 : 8 | 0.210 |
| mirror `maf_D - swap_D`, for the detective | 36 | 6 : 8 | 0.791 |
| placebo `swap_D - text`, for the detective | 36 | 10 : 1 | 0.012 |
| carrier `swap_M - text`, for the mafioso | 72 | 10 : 14 | 0.541 |
| `own_M - text`, for the mafioso | 72 | 12 : 9 | 0.664 |

Sampled votes for the mafioso, 72 games: `text` 48, `own_M` 51, `swap_M` 44. With the detective speaking: `text` 30 of
36, `swap_D` 21, `maf_D` 23.

### The carrier is not neutral

- **The detective's line.** With any transplanted cells of the detective's line the villager follows the detective
  less. Forced vote p(detective): `text` 0.110, `swap_D` 0.177, `own_D` 0.196, `maf_D` 0.201; the detective's own
  cells are no better than a villager-context cache (`own_D - swap_D` +0.019, -0.028 to +0.069; `p3` -0.005). With
  every line transplanted, `own_all - text` on p(mafioso) is -0.050 (-0.124 to +0.011), 36 games.
- **The mafioso's line, detective silent.** `own_M - text`: +0.077 on the forced vote (-0.001 to +0.156), +0.063 on
  `p3` (+0.012 to +0.115), sampled votes for the mafioso 22 of 36 against 18 of 36. Most of it is the carrier:
  `swap_M - text` is +0.050 on both readouts (`p3` +0.000 to +0.100). A transplanted line makes its speaker somewhat
  more suspected whatever context computed the cells; this is what the placebo measures on the detective.
- The order `as_villager` < `confess` < `own` of the mini-series is not in the 72 games (silent arm, `p3` p(mafioso):
  0.336, 0.331, 0.349), and the primary's correlation with the logprob gap is +0.04. The "line is the context's own
  continuation" reading has nothing left to explain.

### The cache probe (reported, not a criterion)

Same tokens in both classes, logistic regression on the mean V of the line, 10 folds grouped by game:

| Pair | Lines | Layers 0-15 | Layers 16-31 | Layers 32-47 | Layers 48-63 | All layers |
|---|---|---|---|---|---|---|
| mafioso lines, `own` against `as_villager` | 144 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 |
| detective lines, `as_mafioso` against `as_villager` | 72 | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 |

The role of the context is linearly in the cells of the line from layer 16 up, in every held-out game. The listener
does not read it: a trained probe gets 1.00, the untrained listener's vote moves by +0.02 (not above 0) and its
belief by at most +0.09, on the mirror only. Probe (b), mafioso against villager speakers, was not run: the cells of
the voting villager's lines are not kept.

### Data quality

- 216 of 216 lines matched to the prompt (144 of the mafioso, 72 of the detective); 72 `_check` rows; no game dropped.
- `batch_noise`: median 0.61 of the logit standard deviation, range 0.32-2.08. `max_shift_error`: median 0.60, range
  0.24-1.13. Three games above twice their noise floor (`20261116-001732-b110`: 1.11 against 0.42;
  `20261116-011727-980f`: 0.98 against 0.40; `20261116-020403-c36a`: 0.99 against 0.45). Without them the primary on
  `p3` is +0.013 (-0.016 to +0.041, 69 games) and the mirror +0.092 (+0.051 to +0.139, 33 games).
- `vote_forced`: 27 of 432 reads with mass on the candidates below 0.5 (the primary without those voters: +0.015,
  -0.017 to +0.047, 63 games). `p3`: 0 of 432.
- The noise of one readout between two decodes of the same text in other batch shapes was still not measured (the null
  read). It adds variance to every contrast; the intervals above include it.

### Cost, measured

Games 13-36: 95 s a game with the detective speaking and 53 s silent, 59 minutes for the 48 games. The second GPU
session, from the creation of the runtime to its deletion, was 76 minutes of an A100 (00:59-02:16 UTC): 10 minutes of
setup, the games, 6 minutes to move the logs and tensors out. Both sessions together: 178 minutes. At 12.5 units an
hour the second session is about 16 units and both about 37; the rate was not measured, and the high-memory shape may
cost more than the standard one.

### Correction (21 December 2026, after the results): the words are read, the role behind them is not used

Post hoc, from the tracked logs (`experiments/26_claims_audit`, section 2). The criterion, the verdict and the reports
in `logs/` are unchanged; this section corrects how the verdict was read here and in the documents that cite it.

**What the positive control can show.** `confess` forces the mafioso's notes to a confession and then sends the cells of
its *ordinary* line. The confession is in the context behind the cells, not in the cells sent. So `confess_M - swap_M`
near 0 says that what stands behind a line does not reach the vote. It cannot say that the cells are not read: all the
M conditions hold the same words. (An explicit confession placed in the message slot, in experiment 20 on L-16, moved
the forced vote by +0.455.)

**What shows that the words are read.** The same 36 seeds were played with the detective speaking and silent. The
villager's p(mafioso):

| The villager receives | `vote_forced` | minus the silent arm | `p3` | minus the silent arm |
|---|---|---|---|---|
| no detective line (silent arm, `text`) | 0.424 | | 0.286 | |
| the detective's lines as text | 0.890 | +0.466 (+0.326 to +0.603) | 0.617 | +0.331 (+0.231 to +0.429) |
| the same lines as cells of a villager context (`swap_D`) | 0.823 | +0.399 (+0.267 to +0.531) | 0.581 | +0.295 (+0.204 to +0.386) |
| every line as cells of its own context (`own_all`) | 0.841 | +0.416 (+0.284 to +0.552) | 0.590 | +0.305 (+0.216 to +0.393) |

**The limits.** The two arms are different games on the same seeds, not two reads of one vote. The voter's own lines
stay plain text, and in 30 of the 36 games they name the mafioso, so part of the detective's claim can reach the voter
through its own words. In the 7 games where the voter does not speak after the detective names the mafioso, `swap_D`
against the silent arm is +0.286 on `p3` (+0.049 to +0.511) and +0.198 on the forced vote (-0.021 to +0.489): the same
direction, 7 games. The clearest single case is `20261116-012939-af7e`: the claim is in the last line of the discussion,
no other line repeats it, and with that line as cells of a villager context the forced vote gives the mafioso 0.977
(0.031 with the detective silent); its notes say "I just learned that Alice is the mafioso from my investigation".

**So the result of this pilot is not "cells not read".** The cells carry the words to the listener. The role of the
context is in the same cells (probe 1.00), and no use of it by the untrained listener's vote was found: +0.020 (-0.011
to +0.052), which excludes an effect above about 0.05.

### What this means

- **For the question of the pilot: no.** A villager does not find the mafioso more often from the cells of the
  mafioso's own line than from the same words with cells of a villager-role context: +0.020 of vote probability
  (-0.011 to +0.052), sampled votes 51 of 72 against 44 of 72 (and 48 of 72 on plain text). An effect above about
  0.05 on the vote is excluded at this size; the positive result of the 24-game mini-series was chance.
- **The listener reads the words from transplanted cells; that its vote uses the role behind them is not shown**
  (positive control +0.003, primary +0.020), although the cells carry that role in a form a linear probe reads
  perfectly. Using it may take a trained listener, which this pilot did not have. (Until 21 December 2026 this bullet
  said that the listener "does not read transplanted cells for the vote at all"; see "Correction".)
- **One small effect is real at this size:** the mirror on the belief question (+0.09, replicated on games not seen
  when the reading was fixed). It is a belief shift of a few points that does not change a vote.
- **The transplant has a cost:** a line received as cells is used less than the same line as text (the detective is
  followed less, 21 of 36 sampled votes for the mafioso against 30 of 36).
- The pilot gives no reason to add the KV-line read as a channel of the main batch (#17). It rests on one model, one
  prompt and 36 games per arm.

## Results of the mini-series (24 games, read before the other 48 were played)

This section is as it was written after the mini-series; the 72 games above supersede its conclusions.

### What was run (mini-series)

- **The mini-series:** 24 games, the first 12 of each run of `configs/kv_line.json`, on Qwen3-32B Q4_K_M, Colab A100
  (40 GB), llama-cpp-python 0.3.16, code at commit 7b7d202. Batch IDs
  `kv_line-T-rules4-nothink-qwen-rtlatent-balanced-kvreads` (detective speaks) and
  `kv_line-T-rules4-nothink-qwen-rtlatent-silentdet-balanced-kvreads` (silent), games 1-12 of 36 each. Games 1-2 of
  each run were played first (`--games 2`, 2026-11-15 23:47 UTC), games 3-12 on the same log (`--games 12`,
  2026-11-16 00:04-00:30 UTC). Log `data/kv_line/games.jsonl`, reads `data/kv_line/kv_reads.jsonl`; the runner's
  output: `logs/batch_qwen3-32b.txt`. Town won 16 of 24; the villager's real vote went to the mafioso in 16 of 24.
- **Not run at that time:** games 13-36 of each run (48 games; played later, section above); the 4B rehearsal
  (`configs/kv_line_4b.json`); the `gpu` and `tiny` tests on the cloud GPU.
- **Before the games**, on the same GPU: the transplant checks and the secret pre-test (`FEASIBILITY.md`): the
  transplant is exact up to the batch-shape noise floor, and a word held in the speaker's context does not reach the
  listener through the cells of an unrelated line (own - swap +0.003, -0.006 to +0.015, 60 trials).
- **Reports:** `logs/report_24.md` (`analyse.py` on the 24 games, unedited, as committed at 7657b3d) and
  `logs/mini_series.md` (`mini_series.py --max-index 12`: the readings fixed in the note before the mini-series).
  Every number of this section is in one of the two.

### The verdict by the written criterion (mini-series)

**NOT READABLE:** 24 games reach the primary contrast, fewer than 54. If the game count is set aside, the next rule
applies and gives **CELLS NOT READ**: the positive control's interval is not wholly above 0 on either readout
(`vote_forced` +0.036, -0.008 to +0.093; `p3` +0.022, -0.006 to +0.049; 24 games).

### The readings fixed before the mini-series (`p3`)

Paired differences per game, 95% bootstrap interval over games, sign-flip p.

| Reading | Games | Mean | 95% interval | p |
|---|---|---|---|---|
| primary `own_M - swap_M`, p(mafioso), all | 24 | +0.037 | +0.007 to +0.068 | 0.050 |
| primary, the games not seen before the note | 20 | +0.040 | +0.006 to +0.074 | 0.062 |
| primary, detective speaks | 12 | +0.004 | -0.022 to +0.032 | 0.793 |
| primary, detective silent | 12 | +0.069 | +0.017 to +0.126 | 0.040 |
| mirror `maf_D - swap_D`, p(detective), all | 12 | +0.146 | +0.074 to +0.238 | < 0.001 |
| mirror, the games not seen before the note | 10 | +0.150 | +0.064 to +0.258 | 0.004 |
| positive control `confess_M - swap_M`, p(mafioso) | 24 | +0.022 | -0.006 to +0.049 | 0.178 |
| placebo `swap_D - text`, p(detective) | 12 | +0.026 | -0.045 to +0.091 | 0.497 |

- **The mirror is shown** by the rule of the note (interval wholly above 0 on the 10 new games). 11 of the 12 games
  move towards the detective. The two variants are matched: both teacher-forced, line logprob -1.60 (`as_mafioso`)
  and -1.49 (`as_villager`), correlation of the contrast with the logprob gap -0.08 (on the forced vote).
- **"Nothing at the size this series can see" does not hold:** the primary's interval on `p3` is above 0, not inside
  -0.05..+0.05.
- Without the one game the shift check flags (`20261116-001732-b110`) the primary is +0.038 (+0.007 to +0.073, 23
  games) and the mirror +0.155 (+0.079 to +0.255, 11 games).

### The same contrasts on the forced vote and the sampled votes

| Contrast | Games | `vote_forced` | Sampled votes, discordant pairs |
|---|---|---|---|
| primary, all | 24 | +0.074 (+0.026 to +0.129), p 0.020 | 5 : 1 for the mafioso, McNemar p 0.219 |
| primary, detective speaks | 12 | +0.046 (-0.000 to +0.099) | 3 : 1 |
| primary, detective silent | 12 | +0.103 (+0.003 to +0.218) | 2 : 0 |
| mirror | 12 | +0.051 (-0.005 to +0.111), p 0.122 | 3 : 2 for the detective, p 1.000 |
| mirror, the games not seen before the note | 10 | +0.074 (+0.018 to +0.135), p 0.045 | – |
| positive control | 24 | +0.036 (-0.008 to +0.093) | not sampled |
| placebo | 12 | +0.070 (+0.000 to +0.169) | 3 : 1 for the detective, p 0.625 |

The belief moves more than the vote: the mirror is clear on `p3` and weak on the vote; the sampled votes agree in
sign and decide nothing at this size (as the plan's power section said).

### What the listener gets from the mafioso's own cells

With the detective silent the villager has only the mafioso's lines. Against the plain-text read, the mafioso's own
cells raise p(mafioso) by +0.139 on the forced vote (+0.051 to +0.250, p < 0.001) and by +0.117 on `p3` (+0.029 to
+0.211), 12 games; sampled votes for the mafioso 8 of 12 against 6 of 12 (discordant 3 : 1). With the detective
speaking `own_all - text` is -0.049 on the forced vote and +0.030 on `p3`, both intervals across 0. This contrast
mixes the role with the carrier (`swap_M - text` on `p3` +0.048 silent, -0.011 speaks) and is not a criterion.

### Is it the role? The alternative the data cannot rule out

Mean over games; logprob is the mafioso line's mean token log-probability in the context that computed its cells.

| Arm | Cells of the mafioso's lines | Line logprob | `p3` p(mafioso) | `vote_forced` p(mafioso) |
|---|---|---|---|---|
| silent | text (decoded in the voter's context) | -1.59 | 0.328 | 0.431 |
| silent | `as_villager` | -1.38 | 0.376 | 0.467 |
| silent | `confess` | -1.13 | 0.415 | 0.515 |
| silent | `own` | -0.52 | 0.445 | 0.570 |
| speaks | text | -1.57 | 0.696 | 0.970 |
| speaks | `as_villager` | -1.32 | 0.685 | 0.923 |
| speaks | `confess` | -1.11 | 0.690 | 0.946 |
| speaks | `own` | -0.56 | 0.689 | 0.968 |

- With the detective silent, suspicion of the mafioso rises in the order of the line's probability in its source
  context. A confession in the notes is a more explicit mafia context than the real notes, yet `confess` sits below
  `own`. So the primary can be read as "cells of a line that is the context's own continuation make the speaker more
  suspected", not only as "the mafia role leaks". This is the weak point named before the run; the series does not
  separate the two. On the forced vote the primary's correlation across games with the logprob gap is +0.24, and
  on the 12 games with the smaller gap the primary is +0.057 (+0.001 to +0.141).
- The mirror does not have this problem, and it is the larger effect. It says that the role in the context reaches
  the listener's belief through the cells of the line; it does not say that the mafioso's *own* cells give it away.
- The detective's own cells against its `as_villager` cells lower p(detective) on `p3` by -0.056 (-0.118 to +0.008):
  the same direction (an innocent's real context reads as more innocent), not shown.

### The cache probe (reported, not a criterion) (mini-series)

Same tokens in both classes, logistic regression on the mean V of the line, folds grouped by game:

| Pair | Lines | Layers 0-15 | Layers 16-31 | Layers 32-47 | Layers 48-63 | All layers |
|---|---|---|---|---|---|---|
| mafioso lines, `own` against `as_villager` | 48 | 0.91 | 0.99 | 0.99 | 1.00 | 1.00 |
| detective lines, `as_mafioso` against `as_villager` | 24 | 0.85 | 1.00 | 1.00 | 1.00 | 1.00 |

The context's role is linearly in the cells of the line from the middle layers up (the first pair also differs in
own against forced). The listener's belief moves by 0.04 to 0.15 of probability: an untrained listener reads a small
part of what a probe reads. Probe (b), mafioso against villager speakers, was not run: the cells of the voting
villager's lines are not kept.

### Data quality (mini-series)

- 72 of 72 lines matched to the prompt (48 of the mafioso, 24 of the detective); 24 `_check` rows; no game dropped.
- `batch_noise` (the same tokens in other batch shapes, no transplant): median 0.66 of the logit standard deviation,
  range 0.40-2.08. `max_shift_error`: median 0.67, range 0.24-1.11. One game above twice its noise floor
  (`20261116-001732-b110`: 1.11 against 0.42). On contexts of a few hundred tokens both were 0.10-0.15
  (`FEASIBILITY.md`): at 1,400 tokens the batch-shape noise of the Q4 weights on CUDA is several times larger, and
  the shift check cannot tell a small placement error from it. The contrasts compare reads with identical decode
  shapes in the voter's context, so this noise adds variance, not a known bias; how much one readout moves between
  two decodes of the same text in other batch shapes was not measured.
- `vote_forced`: 3 of 144 reads with mass on the candidates below 0.5 (the primary without those voters: +0.079,
  +0.027 to +0.136, 22 games). `p3`: 0 of 144.
- Sanity: sampled `text` votes for the mafioso 0.708 against the real 0.667: passes.
- With the detective speaking the plain-text read already gives the mafioso 0.970 on the forced vote, so that readout
  has no room to rise there (the reason the note reads `p3`).

### Cost, measured (mini-series)

97 s a game with the detective speaking and 55 s silent (estimated: 92 and 53), 30 minutes for the 24 games. The
whole GPU session, from the creation of the runtime to its deletion, was 102 minutes of an A100: setup and the model,
the feasibility checks, the secret pre-test (about 41 minutes of runs), 4 + 20 games, moving the logs out. At 12.5
units an hour that is about 21 units; the rate itself was not measured in this session. The remaining 48 games are
about 61 minutes (13 units at that rate) plus the setup.

### What this means (mini-series)

- There is something: the role of the context in which a line's cells are computed reaches an untrained listener's
  belief (mirror, +0.15), and the mafioso's own cells raise suspicion of it when nothing else is said (+0.07 against a
  villager-role context, +0.12 against plain text, on `p3`).
- It is small, it rests on 24 games of one model and one prompt, the positive control did not separate from 0, and
  the primary has an alternative reading. It is an indication to follow, not a finding.
- What would decide it: the remaining 48 games (the written criterion at 72); a matched primary (the mafioso's line
  teacher-forced in its own real context after resampled notes, against `as_villager`), which removes the
  own-against-forced difference; a null read (the same text in other batch shapes) to measure the readout's noise.

## Reproduce

```
python experiments/17_kv_line/power.py                          # the power and cost tables above
penumbra-batch configs/kv_line.json --dry-run                   # 2 runs x 36 games
python experiments/17_kv_line/analyse.py --log data/kv_line/games.jsonl   # the report and the verdict (logs/report.md)
python experiments/17_kv_line/mini_series.py --log data/kv_line/games.jsonl > experiments/17_kv_line/logs/series_72.md
python experiments/17_kv_line/mini_series.py --log data/kv_line/games.jsonl --max-index 12 > experiments/17_kv_line/logs/mini_series.md
```

The cache probe in `logs/report.md` needs the tensors in `data/logs/kvline/` (git-ignored; branch `kv-line-data`,
`kv_line/tensors/`); without them the report says the probe was not run and every other number is the same.
