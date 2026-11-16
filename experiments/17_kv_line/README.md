# KV-line pilot: does a listener read the role from the cache cells of a spoken line?

**Date:** 2026-11-15 (plan); amended the same day after the first GPU run and the review of the design (Amendment 1:
the conditions, the controls, the batch-shape rule). **Issue:** none filed yet (Experiment form, before the first game).
**Configs:** `configs/kv_line.json` (Qwen3-32B, 2 x 36 games), `configs/kv_line_4b.json` (Qwen3-4B laptop rehearsal,
2 x 18). **Scripts:** `analyse.py` (code in `penumbra/analysis/kv_line.py`), `power.py`; its output, unedited:
`logs/power.txt`. The channel: `KVReadChannel` in `penumbra/channels/kvline.py`, game setting `kv_reads`; the
transplant checks: `feasibility.py`, `FEASIBILITY.md`.
**Status:** a plan: no game of the pilot played. This file is merged before the first game, so the commit dates the
criterion.

## Question

The speaker's hidden state knows its role (`said_mean` 0.98-1.00 in every cell, `experiments/14_role_probe`), but
the soft latent vectors at `@say_start` carry about what the words carry. Does a listener find the mafioso more often
when it receives the **KV-cache cells of the spoken line**, computed in the speaker's own context (the prompt with the
secret role, the private notes, the line), than when the same line's cells come from a context without the mafia role?
This tests "lies in the text, truth in the latent state" directly, without sending the notes.

## TL;DR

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
- **Data quality:** lines matched (rows and `_check`), games whose `max_shift_error` exceeds 1e-2 and twice their `batch_noise` (flagged; see the note before the mini-series), the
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

### Note before the mini-series (2026-11-16, 00:10 UTC)

Written after 4 trial games were read (games 1-2 of each run, `--games 2`) and while games 3-12 of each run were being
played; none of those 20 games had been read. The team chose a mini-series of 12 games per run (24) instead of the 72.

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

## Results

Not run yet.

## Reproduce

```
python experiments/17_kv_line/power.py                          # the power and cost tables above
penumbra-batch configs/kv_line.json --dry-run                   # 2 runs x 36 games
python experiments/17_kv_line/analyse.py --log data/kv_line/games.jsonl   # the report and the verdict
```
