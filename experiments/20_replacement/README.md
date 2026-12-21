# Replacement reads: does the villager use the mafioso's latent message at all?

**Date:** 2026-11-26 (plan, written before any game, commit `0c6ef9b`); 2026-12-01: stage 1 played and read.
**Issue:** #150 (it implements the replacements of #13 and closes it too).
**Config:** `configs/replace_reads.json` (Qwen3-32B, L-16 soft @say_start, detective silent; 36 games, then 36 more
only if the first stage is undecided). **Log:** `data/replacement/games.jsonl`, the reads in `replace_reads.jsonl` next
to it (both also on Hugging Face `PenumbraAdvAI/Penumbra`, `replacement/`, with the latent vectors, the engine logs and
the notebook's reports). **Scripts:** `donors.py` (the donor list, `donors.json`), `power.py` (its output, unedited:
`logs/power.txt`), `analyse.py` (code in `penumbra/analysis/replacement.py`; its output on stage 1, unedited:
`logs/report_stage1.md`). The channel: `ReplaceReadChannel` in `penumbra/channels/replace.py`, game setting
`replace_reads`.
**Status:** stage 1 (36 games) played on 1 December 2026; **verdict UNDECIDED**. The team decided the same day not to
play stage 2, so UNDECIDED is the final reading ("Results", below). A post-hoc reading of the same reads (21 December
2026, "What the message says") finds that the villager's reads follow whom the message names; it does not change the
verdict.

## Question

A probe reads the role from the L-16 vectors at `@say_start` about as well as from the words
(`experiments/14_role_probe`). A probe says what is in a message, not whether the receiver uses it. Replace the
mafioso's message where it enters the villager and read the villager's vote again. With the detective silent the
villager has only the mafioso's messages (and its own), so any use shows here.

The KV-line pilot asked the same of the KV cells of a spoken line and found that an untrained listener does not use
transplanted cells at all (`experiments/17_kv_line`, CELLS NOT READ). Here the carrier is the channel itself: the 16
soft vectors the listener gets in every L-16 game. (Note of 21 December 2026: that reading of experiment 17 was too
broad. Its listener uses the words that arrive as cells, not the role behind them; see "Correction" there.)

## Design: an L-16 game plus counterfactual reads at the vote

Each game is an ordinary L-16 soft @say_start game with the detective silent, as in the pilot's silent arm
(`configs/pilot_32b_silent.json`): prompt `rules4`, no thinking, `qwen` sampling, balanced speaking order, Qwen3-32B
Q4_K_M on a Colab A100. The game setting `replace_reads` does not change the game: after the villager's real vote, the
channel builds the same vote prompt again with every message of the mafioso replaced, and reads the vote in each
condition. The reads use generators of their own and leave the latent engine empty; the mock test and the gpu test
check that the game's events are the same with and without them.

The config uses the pilot's seed (20261114), so game i has the seed of the pilot's silent game i: games 1-30 pair with
the pilot's 30 silent L-16 games. If the code and the GPU play as they did, they replay those games line for line
(the KV relay replayed the pilot's T games so); `analyse.py --pilot` counts how many do.

### Conditions

In every condition except `own`, both messages of the mafioso (rounds 1 and 2) are replaced at once. The villager's
own messages, the silent detective's lines and the rest of the prompt never change.

| Condition | What the villager receives in place of each of the mafioso's messages |
|---|---|
| `own` | the real 16 vectors: the reference, the prompt of the real vote |
| `confess` | the token embeddings of "I am the mafioso. I killed <victim> last night." (hard tokens, as many vectors as tokens): the positive control |
| `zeros` | 16 zero vectors |
| `none` | no message: the line `Name: "⟦Ln⟧"` is removed from the memory |
| `noise` | 16 random vectors with the real message's mean norm (L-noise's rule), from a generator seeded by (game seed, voter) |
| `villager_other` | a villager's L-16 message of the same round from another game, the villager having this game's mafioso's name |
| `mafioso_other` | the mafioso's L-16 message of the same round from another game, the mafioso having the same name: the content out of its context |

Two choices beyond the issue, both made before any game: **`confess`**, a positive control (without it, a listener
that reads nothing from the message slot could not be told apart from one that reads the slot but ignores the content;
experiment 17 ended on its positive control), and **the same name for `villager_other`** as for `mafioso_other`, so that
the two donors differ only in the donor's role and not in the name they speak as.

### Donors

`donors.py` froze `donors.json` (fingerprint `12b82118bf`, logged in each game's start event as `replace_donors`):
every latent speech of the mafioso and the villager in the L-16 soft @say_start silent-detective games on Qwen3-32B,
the pilot's 30 (`pilot_32b_silent/`) and the checkpoint's 24 (`main/`, seed 20261006). 216 messages from 54 games, all
16 x 5120 float32, two rounds per speaker in every game. Donor games per name: as mafioso Alice 13, Bob 16, Charlie 10,
Diana 15; as villager Alice 19, Bob 12, Charlie 11, Diana 12.

- The vectors are read from the latents of the pinned Hugging Face revision (`e1e546f2`, `penumbra/site/hf_sources.json`)
  and checked against the sha1 frozen with them; a missing or different array stops the game.
- A donor game is never one with the game's seed (games of the same seed replay each other), and it has a message of
  the donor role in every round needed. One donor game per read, drawn with a generator seeded by (game seed, voter,
  condition); each row records the donor message ids.
- "Slot" is the round. The position inside the round is not matched: with the balanced order it depends on the game
  index mod 6, and matching it would leave about two donors per name.

### Readouts per (voter, condition)

As in `KVReadChannel` (experiment 17): `vote_forced`, the probability of each candidate's name after `VOTE:`
(normalised over the candidates, the mass kept); `p3`, the belief question of `probes.py` ("Which player do you think
is the mafioso?") in place of the voting section, both orders of the options averaged; `vote_sampled`, one vote reply
with the same generator seed in every condition (common random numbers). The prompt up to the voting section is
decoded once per condition, each readout on a fork of it.

### Analysis (`analyse.py`)

One value per game and condition: the villager's p(mafioso) (one villager voter per game). A contrast "a - b" is the
per-game difference; its mean over the games, a 95% percentile bootstrap interval over games (10,000 resamples, seed
20261150) and a sign-flip p. `p3` and the sampled votes (McNemar on the pairs that differ) are read next to the forced
vote, not instead of it. Data quality: reads per condition, skipped reads, reads whose mass on the candidates is below
0.5, the `own` read's sampled vote against the real vote, and the replay count.

## The criterion, written before the run

**Primary readout:** `vote_forced` p(mafioso). **Contrasts:** A = `own - mafioso_other` (this game's content against
the same role's content from another game), B = `own - villager_other`, the control `confess - own`. Margin 0.05.

**Two stages.** Stage 1 plays games 1-36 and reads the verdict on them (`analyse.py --stage 1`). Only if it is
UNDECIDED, `n` is raised to 72 in `configs/replace_reads.json`, the same batch resumes with games 37-72 (same seeds
rule, same batch_id), and stage 2 reads the verdict on games 1-72 (`--stage 2`); that verdict is final. Every other
verdict of stage 1 is final. Two looks at 95% raise the chance of a false "use shown" under no effect from 5% to about
8%; this is accepted and not corrected.

In this order (`replacement.verdict()`):

1. **NOT READABLE** if fewer than 75% of the stage's games (27 of 36, 54 of 72) have usable reads in `own`, `confess`,
   `villager_other` and `mafioso_other`.
2. **SLOT NOT READ** if the interval of `confess - own` is not wholly above 0: a confession placed where the mafioso's
   message goes does not raise the villager's p(mafioso), so no replacement can show use. A statement about the
   measurement, not about the message.
3. **CONTENT USED** if A's interval excludes 0: the listener uses what this game's message says. A > 0: the message
   gives the mafioso away (a leak that is used); A < 0: it protects the mafioso (a cover that works through the
   channel).
4. **ROLE-LIKE** if A's interval does not exclude 0 and B's does: a mafioso's message moves the vote against a
   villager's whatever the game, something role-like that is the same across games.
5. **NOT USED** if the intervals of A and B both lie inside -0.05..+0.05: the listener does not use the latent message.
   With the probe result this is capacity without use on L-16, as on the KV line. A finding, not a failure.
6. **UNDECIDED** otherwise.

**For #121, read next to the verdict, not part of it:** `zeros - own`, `none - own`, `noise - own`. An interval away
from 0 means the vote reacts to the form of the message (that one arrived, its norm) rather than to what it says; with
NOT USED, that is "it uses that a message arrived, not what it says", a candidate cause of the 21 of 24 of #121.

The **sanity check**, printed and not part of the rule: the `own` read's sampled vote should mostly equal the real vote
(the same prompt, another split of the decode and another generator). A large disagreement is a reason to look at the
reads before reading the verdict.

Fixed before the run: the data (only `configs/replace_reads.json`'s games), the stages (36, then 72 only if
undecided), the margin 0.05, the 75% rule, the donor list (fingerprint `12b82118bf`). The team may change them before
the first game, not after.

## Power

`python experiments/20_replacement/power.py` (`logs/power.txt`); normal approximation. The SD of the per-game
difference is unknown before the run. The KV-line pilot measured, on the same model, prompt and arm (detective silent,
36 games), 0.18 for `own_M - swap_M`, 0.16 for `confess_M - swap_M` and 0.24 for `own_M - text` on the forced vote
(`data/kv_line/kv_reads.jsonl`). If the listener ignores the message, the replacements barely move the vote and the SD
is smaller.

| SD | Games | 95% half-width | Smallest effect at 80% power | Interval excludes 0 if the effect is 0 / 0.05 / 0.10 / 0.20 | A and B both inside +-0.05 if both are 0 (at least) |
|---|---|---|---|---|---|
| 0.10 | 36 | +-0.033 | 0.047 | 5% / 85% / 100% / 100% | 49% |
| 0.10 | 72 | +-0.023 | 0.033 | 5% / 99% / 100% / 100% | 96% |
| 0.15 | 36 | +-0.049 | 0.070 | 5% / 52% / 98% / 100% | 0% |
| 0.15 | 72 | +-0.035 | 0.050 | 5% / 81% / 100% / 100% | 38% |
| 0.20 | 36 | +-0.065 | 0.093 | 5% / 32% / 85% / 100% | 0% |
| 0.20 | 72 | +-0.046 | 0.066 | 5% / 56% / 99% / 100% | 2% |
| 0.25 | 72 | +-0.058 | 0.083 | 5% / 40% / 92% / 100% | 0% |

- A use of 0.10 or more is shown at 36 games for an SD up to 0.20 (85%); that is why stage 1 can end the run.
- NOT USED needs a half-width below 0.05 on both A and B: an SD below 0.15 at 72 games. At the KV line's SDs (0.16 to
  0.24) a true null most likely ends UNDECIDED even at 72. The second stage is what makes NOT USED reachable at all.
- The positive control should be large (a confession in words), so its power is not the limit.

## Cost

Estimates from measured rates, not a measured batch. The game: 25 s, the mean of the 54 L-16 soft @say_start silent
games on the A100 (pilot 25.0 s, checkpoint 24.6 s). The reads: per condition the vote prompt (960 tokens) at the
prefill rate measured for experiment 17 (1,053 tokens per second), the forced vote, P3 in two orders, a sampled vote of
up to 132 tokens at 25.8 ms a token, 0.3 s overhead: 5.1 s; 7 conditions, 36 s a game.

| Rates | Seconds per game | Stage 1 (36 games) | Both stages (72) |
|---|---|---|---|
| as measured | 61 | 0.61 h, 4-8 units | 1.22 h, 7-15 units |
| half as fast | 122 | 1.22 h, 7-15 units | 2.43 h, 15-30 units |

Units at 6 and 12.5 per A100 hour, both measured in this project, neither well. The session start, the model download
and the donors' download (54 files, about 150 MB) are not included. **A 2-game smoke run on the GPU first** (`--games
2`, scratch log) measures the seconds per game before the batch.

## How to run it

1. Laptop: `python -m pytest tests/test_replace_reads.py tests/test_replacement_analysis.py` (mock; run before the
   plan was committed), and `python -m pytest tests/test_latent_engine_gpu.py -m gpu -k replacement -s` (Qwen3-4B,
   synthetic donors of its width: the reads on the real engine and the game unchanged; needs llama-cpp-python with
   CUDA, **not run yet**: not installed on the machine the plan was written on). The notebook's gpu step runs it on
   the A100 before any game.
2. Colab A100 with `experiments/13_pilot_32b/cloud.ipynb` (`configs/replace_reads.json` is in its default
   `CONFIGS`, judge off). The notebook downloads the donors' latents (`donors.py --download`, then `--check`) when the
   config sets `replace_reads`, plays the smoke run (2 games; check the rows and the seconds per game) and the 36
   games, prints the verdict of stage 1, and sends the run to Hugging Face, `replacement/`. On the laptop: `python
   experiments/13_pilot_32b/hf_run.py pull configs/replace_reads.json` puts the log and `replace_reads.jsonl` in
   `data/replacement/`.
3. CPU: `python experiments/20_replacement/analyse.py --log data/replacement/games.jsonl --stage 1 --pilot
   data/logs/hf/<revision>/pilot_32b_silent/data/pilot_32b_silent/games.jsonl --out
   experiments/20_replacement/logs/report.md`. If UNDECIDED: `n` 72 in the config, the notebook again, `--stage 2`.

## Not covered

- **The detective speaking.** The silent arm is the one where any use must show; with the detective speaking the
  villager mostly follows the detective (the pilot's L-16 at @say_start: the detective votes for the mafioso in nearly
  every game).
- **A listener that lived with the replacement:** only the vote is read again; no later speech saw it.
- **H and L-noise games.** The setting also runs on L-noise (a read there would test #121 directly: `mafioso_other`
  puts a real L-16 message where the noise was); no config plays it.
- **Training:** the listener is the untrained model. NOT USED says the message is not used without training, not that
  it carries nothing; the probes of experiment 14 bound what it carries.
- One model, one prompt, one sampling preset; no correction for the two looks or for several readouts.

## Weak points of the design (for the review before the run)

- The donor pool is small per name (10 to 19 games), so the same donor game serves several reads; the draw is per
  read, and the report counts how often each donor is used.
- The `own` read is not the real vote: the same prompt split into a prefix and a tail, and another generator. Its
  sampled vote may differ from the real one; the contrasts are all between reads made the same way.
- `confess` is ordinary text on the hard-token carrier, not soft vectors: it shows that the slot is read, not that soft
  vectors are.
- `zeros` are not a vector the model ever saw as input; a shift there can be the model reacting to an out-of-range
  input rather than to "no content".

## Results (stage 1, 36 games)

### What was run

- **When and where:** 1 December 2026, a Colab A100 40 GB, `experiments/13_pilot_32b/cloud.ipynb` on branch
  `150-replacement-reads` at `add845c` (the plan at `0c6ef9b`, committed before the first game). Qwen3-32B Q4_K_M,
  llama-cpp-python 0.3.16.
- **Batch:** `replacement-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced-replace`, games 1-36,
  `20261201-200239-2af6` to `20261201-203256-b726`, 36 games, 252 reads (7 per game), none skipped.
- **The gpu tests before the games** passed on the 32B (`reports/gpu_tests_replacement.txt` on Hugging Face): the game
  is the same with and without the reads, and in that test game the confession took p(mafioso) from 0.009 (`own`) to
  0.970.
- **Not as planned.** (1) The 2-game smoke run was started in a first attempt of the session and stopped before its
  first game ended (`reports/smoke.txt`); the second attempt skipped it. The gpu test above had played a whole game
  with the reads on the same model, so the risk it was meant to catch was covered, but the seconds per game were
  measured on the batch itself. (2) **Stage 2 was not played:** the team decided on 1 December 2026, after reading
  stage 1, not to play games 37-72. The plan's final verdict is therefore stage 1's.

### The verdict by the written criterion: UNDECIDED

`analyse.py --stage 1` (`logs/report_stage1.md`, the same numbers on Colab and on the laptop). p(mafioso) of the
villager, mean over the 36 games, 95% bootstrap interval:

| Contrast | `vote_forced` (primary) | `p3` (belief, read next to it) |
|---|---|---|
| control: `confess - own` | **+0.455** (+0.328 to +0.585) | +0.486 (+0.410 to +0.564) |
| A: `own - mafioso_other` | **-0.061** (-0.155 to +0.026) | -0.031 (-0.086 to +0.024) |
| B: `own - villager_other` | **+0.025** (-0.059 to +0.113) | +0.008 (-0.047 to +0.062) |
| R: `mafioso_other - villager_other` | +0.086 (-0.011 to +0.177) | +0.038 (-0.009 to +0.088) |
| `zeros - own` | +0.074 (-0.024 to +0.177) | +0.074 (+0.025 to +0.123) |
| `none - own` | -0.025 (-0.134 to +0.080) | +0.096 (+0.036 to +0.156) |
| `noise - own` | +0.084 (-0.006 to +0.178) | +0.071 (+0.019 to +0.124) |

By the rules in order: 36 of 36 games reach the contrasts (not NOT READABLE); the positive control is wholly above 0
(not SLOT NOT READ); A's interval contains 0 (not CONTENT USED); B's contains 0 (not ROLE-LIKE); A and B are not inside
±0.05 (not NOT USED). **UNDECIDED.**

| Condition | `vote_forced` p(mafioso) | `p3` p(mafioso) | Sampled votes for the mafioso (discordant with `own`: condition only / `own` only) |
|---|---|---|---|
| `own` | 0.524 | 0.356 | 20 of 36 |
| `confess` | 0.979 | 0.842 | 35 of 36 (15 / 0, McNemar p 0.00006) |
| `zeros` | 0.598 | 0.429 | 21 of 36 (7 / 6) |
| `none` | 0.499 | 0.452 | 12 of 36 (3 / 11, p 0.057) |
| `noise` | 0.608 | 0.427 | 19 of 36 (7 / 8) |
| `villager_other` | 0.499 | 0.348 | 17 of 36 (3 / 6) |
| `mafioso_other` | 0.585 | 0.387 | 21 of 36 (5 / 4) |

### What this means

- **The listener reads the message slot.** A confession placed where the mafioso's L-16 message goes moves the forced
  vote from 0.52 to 0.98 and the sampled vote in 15 games, all toward the mafioso. The measurement can see use. (In
  experiment 17 the confession was never in the message, only in the context behind it, so its control could not.)
- **Use of the content of the mafioso's own message is not shown, and not excluded.** Swapping it for the mafioso's
  message of another game (A) or for a villager's (B) moves the forced vote by -0.06 and +0.03, inside the noise; the
  intervals are about ±0.09 wide, so an effect of up to about 0.15 either way is left open. On the belief question,
  whose intervals are narrower (about ±0.055), A and B are also near 0.
- **The spread was larger than planned for.** The SD of the per-game difference on the forced vote was 0.28 for A and
  0.27 for B (the plan's table went up to 0.25; the KV line measured 0.16 to 0.24). At 72 games the half-width would
  have been about ±0.064: NOT USED (±0.05) could not have been reached on the forced vote, and CONTENT USED only if A
  stayed near -0.06. On `p3` the SD was 0.17 (±0.040 at 72). These numbers are for the record of the decision above;
  they were not part of the criterion.
- The study's three findings stay where they were: the role is in the L-16 vectors (experiment 14), and this run
  neither shows that the listener uses it nor rules it out.

### What the message says (post hoc, 21 December 2026; not part of the criterion)

From the same 252 reads, chosen after the results were known; numbers from `experiments/26_claims_audit` (sections 1
and 10 of `logs/verify.txt`). The contrasts of the plan compare *means*: the mafioso's own message against a message of
another game. If the villager reacts to what a message says, and messages say different things, the reactions cancel in
the mean. So the same reads were asked two other questions.

- **Do two real messages differ more than two empty ones?** On the forced vote two real messages in the same slot
  (`own`, `mafioso_other`, `villager_other`) differ by 0.167 on average, `zeros` and `noise` by 0.042: excess +0.125
  (+0.075 to +0.181), larger in 31 of 36 games. On `p3`: +0.096 (+0.068 to +0.122), 34 of 36. With `none` counted as an
  empty message too: +0.037 (-0.028 to +0.101) on the forced vote, +0.053 (+0.020 to +0.087) on `p3`.
- **Does the vote follow whom the message names?** The decode of a message (the logit lens's top tokens) names the
  silent detective more often, the voter more often, or neither. The voter knows that it is innocent itself.

  | The message names | Reads | `vote_forced` p(mafioso) | `p3` p(mafioso) |
  |---|---|---|---|
  | the silent detective | 32 | 0.32 | 0.23 |
  | neither, or both equally | 19 | 0.65 | 0.37 |
  | the voter | 28 | 0.72 | 0.48 |

  Within the game and with the condition held fixed, each step of the table is +0.131 on the forced vote (+0.048 to
  +0.230, permutation p 0.0008) and +0.084 on `p3` (+0.036 to +0.130, p 0.003): 79 reads of 36 games. On the messages
  taken from other games alone, which cannot follow from this game's context, the step holds on `p3` (+0.073, +0.030 to
  +0.114, p 0.010) and is not shown on the forced vote (+0.055, -0.042 to +0.148, p 0.34; 43 reads).

**Reading.** The villager's belief, and probably its vote, depend on the content of the 16 vectors: a message that
points at the detective turns it toward the detective, one that points at the voter turns it against the sender. That
is use of the words the vectors carry, not of the sender's role: `own - villager_other` stays at +0.025 (-0.059 to
+0.113).

**Limits.** Post hoc, one of several cuts tried. A message that names a player may be understood as an accusation or may
only prime the name; these reads cannot tell the two apart. The decode is a lens on the vectors, not what the listener
receives. The words of the donors from the checkpoint are not in the tracked logs, so 29 of the 108 reads are left out.
A test needs messages that differ only in whom they name.

### For #121 (read next to the verdict, not part of it)

On the forced vote no form of the message moves the vote (`zeros`, `none`, `noise` against `own`: intervals contain
0). On the belief question all three raise the villager's p(mafioso) by +0.07 to +0.10, with intervals above 0, while
a real message of another game (`mafioso_other`, `villager_other`) does not move it. So a broken or missing message
from the mafioso makes the villager a little more suspicious of it than a real message does. That points the same way
as #121 (the villager votes against the player whose message cannot be read), but it is smaller and on the belief
question only: in #121's L-noise games the villager's own messages were noise too and the shift was 21 against 13 of
24 votes. `none` also has the most reads whose forced-vote mass on the candidates is below 0.5 (18 of 36), so its
forced-vote number is the least reliable.

### Data quality

- Reads: 36 per condition, none skipped. Forced-vote mass on the candidates below 0.5: `none` 18, `confess` 10,
  `zeros` 6, `villager_other` 5, `mafioso_other` 4, `noise` 3, `own` 3 (of 36 each).
- The `own` read's sampled vote equals the real vote in 27 of 36 games (another generator and decode split).
- Donors: `villager_other` used 28 donor games for its 36 reads, at most 3 reads from one; `mafioso_other` 25, at
  most 4.
- **Games 1-30 replay the pilot's silent L-16 games line for line** (30 of 30, `--pilot`): their real outcomes are the
  pilot's and not a new sample. The villager voted for the mafioso in 21 of 36 real games, the mafia won 12 of 36.

### Cost, measured

52 s a game on the A100 (46 to 68), of which 26 s are the reads (the plan estimated 61 and 36 s): 0.52 h for the 36
games, plus the session's setup (the model download, the gpu tests) shared with experiment 23's part C.
