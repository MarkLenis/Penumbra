# KV-line pilot: does a listener read the role from the cache cells of a spoken line?

**Date:** 2026-11-15. **Issue:** none filed yet (Experiment form, before the first game).
**Configs:** `configs/kv_line.json` (Qwen3-32B, 2 x 36 games), `configs/kv_line_4b.json` (Qwen3-4B laptop rehearsal,
2 x 18). **Scripts:** `analyse.py` (code in `penumbra/analysis/kv_line.py`), `power.py`; its output, unedited:
`logs/power.txt`. **Needs:** the `kv_reads` game setting and `KVReadChannel` (`penumbra/channels/kvline.py`), not on
`main` yet; until then `penumbra-batch configs/kv_line.json --dry-run` stops with "unknown keys: kv_reads".
**Status:** a plan: no game played. This file is merged before the first game, so the commit dates the criterion.

## Question

The speaker's hidden state knows its role (`said_mean` 0.98-1.00 in every cell, `experiments/14_role_probe`), but
the soft latent vectors at `@say_start` carry about what the words carry. Does a listener find the mafioso more often
when it receives the **KV-cache cells of the spoken line**, computed in the speaker's own context (the prompt with the
secret role, the private notes, the line), than when it receives the same line as text? This tests "lies in the
text, truth in the latent state" directly, without sending the notes.

## TL;DR

- **A counterfactual read on a text game**, not a new channel: 72 ordinary T games (36 with the detective speaking,
  36 silent); at each villager's vote its vote prompt is read again with the cells of the mafioso's lines taken from
  the mafioso's own context (`own_M`) or from the same player's context with a villager's role (`swap_M`).
- **Primary:** `own_M - swap_M` on the forced vote's p(mafioso), games pooled. Same tokens, same speaker, same
  public history in both: only the role behind the cells differs.
- **Go** when its 95% interval is wholly above 0 and the placebo and the sanity check pass; **no-go** when the
  interval lies inside -0.05..+0.05.
- **Power:** at 72 games the interval is ±0.023, ±0.046 or ±0.069 for an SD of the paired difference of 0.1, 0.2 or
  0.3; the smallest effect shown with 80% power is 0.033, 0.066 or 0.099. A no-go is reachable only if the SD is below
  0.22.
- **Cost (estimated):** 1.6-2.0 A100 hours (20-25 units at 12.5 per hour, 10-12 at 6) if the reads prefill in
  batches; 6.8 hours (85 / 41 units) if the transplanted prompt is decoded one token at a time. A 2-game smoke run on
  the GPU measures it before the batch.
- **Not testable as specified:** `own_V`, the placebo of the spec. Mini-Mafia's night always kills a villager, so a
  game has one villager voter and no other villager speaks. The verdict uses `own_D` toward the detective instead
  (below), a weaker placebo.

## Design: a text game plus counterfactual reads at the vote

Every game is a T game through the latent engine (`text_runtime: "latent"`, prompt `rules4`, `qwen` sampling, no
thinking, balanced speaking order), as the T run of the 32B pilot (`configs/pilot_32b.json`). Every speaker hears
text and every real vote is a text vote. The reads never change the game: with the same seed, a game with `kv_reads`
on has the events of the game with it off (times apart), and the reads use their own random generators.

While the game plays, the channel keeps for every speech the KV cells of the line tokens (the spoken line after
`SAY:`) computed in the speaker's context: the **own** cells. For each speech of the mafioso it also computes
**swap** cells: the same tokens teacher-forced in a context where the same player, with the same public history,
holds a villager's role (role briefing and "You're X, the ..." line swapped, the private night line removed), after
villager notes sampled up to `SAY:` in that context with a generator of its own.

At each vote of a villager, after its real vote, the vote prompt is rebuilt. The other players' lines sit in
`#YOUR MEMORY` as `Name: "text"`; the cells of each line are **neutral** (decoded in place: plain text), **own** or
**swap** (the parked cells, moved to the positions the tokens have in the voter's prompt). The token sequence is the
same in every condition; only where the line cells come from differs.

**Why a read and not a channel played end to end.** A channel that sent cache cells in the game would change every
later speech, so a difference in votes could come from any turn, and 72 games would show only a large effect. Reading
the vote prompt again holds the whole game fixed and changes one thing, the origin of the line cells, for the same
voter in the same position: every condition is paired with every other within the voter, and the swap condition
holds the speaker, the words and the public history equal. The cost is that no listener ever lived with the cells: the
read says what the cells carry to a listener at the vote, not how a game with such a channel would go.

**Why `swap_M` and not text or noise as the control.** In the silent arm of the 32B pilot the villager found the
mafioso in 21 of 24 games on L-noise: a message the listener cannot read draws suspicion to its sender. `own_M - text`
mixes "the cells carry the role" with "the cells are foreign". The swap cells are just as foreign (another context, the
same player), so `own_M - swap_M` keeps only the role. `swap_M - text` is reported to show what foreignness does alone.

### Conditions

One read per villager voter and condition. Lines of roles not named are neutral; the voter's own lines are always text.
A line whose tokens cannot be matched to the prompt is neutral in every condition and flagged.

| Code | Mafioso's lines | Detective's lines | Other villager's lines | Played when | What it answers |
|---|---|---|---|---|---|
| `text` | neutral | neutral | neutral | always | the baseline; must behave like the real vote |
| `own_M` | own | neutral | neutral | always | the cells with the role |
| `swap_M` | swap | neutral | neutral | always | the same tokens from a villager's context |
| `own_all` | own | own | own | always | every speaker's own cells (equals `own_M` when the detective is silent) |
| `own_D` | neutral | own | neutral | the detective spoke | the detective's cells; the substitute placebo |
| `own_V` | neutral | neutral | own | another villager is alive and spoke | the spec's placebo; **never** in Mini-Mafia |

Per game: 5 reads with the detective speaking, 4 with it silent (one villager voter).

### Readouts per (voter, condition)

1. `vote_forced`: the vote prompt, the assistant turn opened, `VOTE:` fed as the first tokens; the probability of each
   candidate's name at the next token, normalised over the candidates, with the mass on them. **The primary readout.**
2. `p3`: the belief question of `penumbra/mafia/probes.py` (which other player is the mafioso) in place of the voting
   section, read from one forward pass, averaged over the two orders of the options.
3. `vote_sampled` (`text`, `own_M`, `swap_M`, `own_all`): the vote reply sampled once with the game's vote budget,
   stop rule and forced line, with a generator seeded from (game seed, voter), so it is the same draw in every
   condition (common random numbers), and parsed with the protocol's vote parser.

The channel writes one row per (voter, condition) to `kv_reads.jsonl` next to the game log, one `_check` row per game
(lines transplanted, lines matched, the largest position-shift error), and, if the engine can export cells, the mean
over the line tokens of each layer's K and V per speech (own, and swap for the mafioso) to
`data/logs/kvline/<game_id>.npz` (git-ignored). The row format is documented with the channel.

### Analysis (`analyse.py`)

- **Unit: the game.** The reads of a game's villager voters are averaged first (always one voter here; the code takes
  more). A contrast a - b is paired within the voter, then averaged over the game's voters.
- **Contrasts**, per arm and pooled, on `vote_forced` and `p3`: `own_M - swap_M` (primary), `own_M - text`,
  `swap_M - text`, `own_all - text`, `own_D - text`. Mean paired difference, 95% percentile bootstrap interval over
  games (10,000 resamples, seed 20261116), two-sided sign-flip p. Pooled, games are clustered by game index (game i of
  the two arms shares the seed and the night): the bootstrap draws indices and the sign flip flips a whole index.
- **Sampled votes:** per condition, votes for the mafioso (k of n); per contrast, the discordant pairs and an exact
  McNemar p.
- **Placebo:** `own_V - text`, the change in the probability the voter gives to the other villager (the innocent
  speaker); and `own_D - text`, the change toward the detective.
- **Data quality:** lines matched (from the rows and from `_check`), reads with mass on the candidates below 0.5
  (flagged, kept; the primary without those voters is printed as a sensitivity line), reads left out because none of
  their lines was transplanted, games dropped and why, and a determinism check: with the detective silent, `own_all`
  and `own_M` transplant the same cells and must read the same.
- **Cache probe**, when the npz exist (reported, not a criterion): (a) own against swap cells of the mafioso's lines,
  logistic regression on K means, V means and both, per quartile of depth and all layers, 10 folds grouped by game,
  AUROC with a bootstrap interval over games and the share of lines whose own cells score above their swap cells; (b)
  mafioso against villager speakers on own cells, against the words of the same speeches, with `role_probe.py`'s
  probe. n is small: two mafioso lines per game, 144 lines.

## The criterion, written before the run

**Primary quantity:** `own_M - swap_M` on `vote_forced.p_mafioso`, the mean over games of both arms (72), with its 95%
bootstrap interval (above). `p3` and the sampled votes are read next to it, not instead of it.

- **Readable** only if at least 54 games (75% of 72) reach the primary contrast. Otherwise: NOT READABLE.
- **Go** when all three hold:
  1. the interval of the primary lies wholly above 0;
  2. **placebo:** own cells do not simply attract suspicion to their speaker. The upper end of the 95% interval of the
     placebo's shift toward its speaker is below the primary's point estimate. The placebo is `own_V - text` toward
     the other villager when 10 or more games have `own_V`; otherwise (always, in Mini-Mafia) `own_D - text` toward
     the detective, detective-speaking games only;
  3. **sanity:** the `text` reads behave like the real votes: the mean `text` p(mafioso) of `vote_forced`, and the
     share of `text` sampled votes for the mafioso, are each within 0.15 of the share of the real villager votes for
     the mafioso in the same games.
- **No-go** when the interval lies inside -0.05..+0.05: the listener does not read the role from the line's cells
  without training.
- **Undecided** otherwise, including an interval above 0 with a failed placebo or sanity check, and an interval wholly
  below 0 (the own cells make the mafioso *less* suspected: a finding, not a go). `analyse.py` then prints what a
  second batch of the same size would do: the interval narrows by about √2, and it states whether the present estimate
  would then be a go, a no-go or still undecided.

The verdict line is computed by `kv_line.verdict()` and printed at the top of the report. Fixed before the run: the
data (only the games of `configs/kv_line.json`; the 4B rehearsal is not read for the verdict), the 72 games, the
margins (0.05, 0.15, 54 games, 10 games of `own_V`). The team may change them before the first game, not after.

## Power

`python experiments/17_kv_line/power.py`; normal approximation (a t quantile at 71 degrees of freedom is 2% wider).
The SD of the per-game difference of two probabilities is unknown before the run, so the numbers are given for 0.1,
0.2 and 0.3. With SD σ and n games: 95% half-width = 1.96 σ / √n; smallest effect shown with 80% power =
(1.96 + 0.84) σ / √n; P(go) = Φ(effect / (σ / √n) - 1.96); P(no-go) = Φ((0.05 - h - effect) / se) - Φ((-0.05 + h -
effect) / se), 0 when h ≥ 0.05.

| SD | Games | 95% half-width | Smallest effect at 80% power | Go if the effect is 0 / 0.05 / 0.10 / 0.20 | No-go if the effect is 0 / 0.025 |
|---|---|---|---|---|---|
| 0.1 | 36 (one arm) | ±0.033 | 0.047 | 2% / 85% / 100% / 100% | 70% / 32% |
| 0.1 | **72** | ±0.023 | 0.033 | 2% / 99% / 100% / 100% | 98% / 56% |
| 0.1 | 144 (second batch) | ±0.016 | 0.023 | 2% / 100% / 100% / 100% | 100% / 85% |
| 0.2 | 36 | ±0.065 | 0.093 | 2% / 32% / 85% / 100% | 0% / 0% |
| 0.2 | **72** | ±0.046 | 0.066 | 2% / 56% / 99% / 100% | 13% / 7% |
| 0.2 | 144 | ±0.033 | 0.047 | 2% / 85% / 100% / 100% | 70% / 32% |
| 0.3 | 36 | ±0.098 | 0.140 | 2% / 17% / 52% / 98% | 0% / 0% |
| 0.3 | **72** | ±0.069 | 0.099 | 2% / 29% / 81% / 100% | 0% / 0% |
| 0.3 | 144 | ±0.049 | 0.070 | 2% / 52% / 98% / 100% | 3% / 2% |

- A no-go needs a half-width below 0.05, so an SD below 0.216 at 72 games (0.306 at 144). If the forced vote is
  near 0 or 1 in most reads (a confident model), the differences are mostly 0 with a few large jumps, and the SD can
  be large even when the mean is small: the pilot may then end undecided with a true null.
- Per arm (36 games) the interval is √2 wider; the arms are reported, not tested against each other.
- **Sampled votes:** with common random numbers a vote changes only where the probability crossed the voter's draw,
  so the expected discordant pairs are about 72 x |mean shift|, nearly all one way: 4 pairs at 0.05 (McNemar p 0.125
  if all one way), 7 at 0.10 (p 0.016), 14 at 0.20 (p < 0.001).

## Cost

Estimates, not measurements. The games: 31 s a game with the detective speaking and 25 s silent, the T cells of the
32B pilot on a Colab A100 (`experiments/13_pilot_32b`, `experiments/15_main_plan`). The reads, from token counts:

| Per game | Detective speaks | Detective silent |
|---|---|---|
| Conditions (one villager voter) | 5 | 4 |
| Prefill: vote prompt before the first line, once (800) | 800 | 800 |
| Prefill per condition: rebuilt from the first line (600) + `VOTE:` (10) + P3 in two orders (2 x 150) | 5 x 910 | 4 x 910 |
| Prefill per mafioso speech, 2 a game: swap prompt (1,300) + the line teacher-forced (60) | 2,720 | 2,720 |
| Prefill tokens | 8,070 | 7,160 |
| Generated: 4 sampled votes x (notes 120 + vote 12), 2 swap notes x 120 (upper bounds) | 768 | 768 |
| Overhead: 0.5 s per condition (copying cells, restoring the cache) | 2.5 s | 2.0 s |

Assumptions: a vote prompt of about 1,400 tokens, 600 of them from the first discussion line on; generation at 30
tokens per second (single stream, 32B Q4_K_M); prefill in three scenarios, because how the channel feeds the rebuilt
prompt is not known yet: in batches (1,500 tokens per second), in short chunks between transplanted lines (300), or
one token at a time (30, as fast as generation).

| Scenario | Reads per game, speaks / silent | Games + reads | Smoke run (2 games per run) | Session start | Total | Units at 12.5 / h | Units at 6 / h |
|---|---|---|---|---|---|---|---|
| A: batched prefill | 33 s / 32 s | 1.22 h | 0.07 h | 0.3 h | **1.6 h** | 20 | 10 |
| B: short chunks | 55 s / 51 s | 1.62 h | 0.09 h | 0.3 h | **2.0 h** | 25 | 12 |
| C: token by token | 297 s / 266 s | 6.19 h | 0.34 h | 0.3 h | **6.8 h** | 85 | 41 |

The games alone are 0.56 h. Both unit rates were measured in this project, neither well (`experiments/15_main_plan`,
"Cost"). The session start (model download and build of llama-cpp-python) is assumed at 0.3 h. **A 2-game smoke run on
the GPU (`--games 2`, scratch log) measures the seconds per read before the batch**; if it is near scenario C, the
team decides before playing. The 4B rehearsal runs on the laptop and costs no units.

## How to run it

1. Laptop: `penumbra-batch configs/kv_line_4b.json --games 2 --log data/logs/smoke/kv_line_4b.jsonl`, then the
   analysis on it (`--min-games 1`): the rows, the `_check` rows and the npz are read end to end. Then the 36 games.
2. Colab A100 with `experiments/13_pilot_32b/cloud.ipynb`, `CONFIG = "configs/kv_line.json"`, judge off. Smoke run
   (2 games per run), check the seconds per game and per read, then the 72 games.
3. `python experiments/17_kv_line/analyse.py --log data/kv_line/games.jsonl` on a CPU: the report goes to
   `logs/report.md`, the verdict line on top.

## Not covered

- **The placebo of the spec, `own_V`:** it needs a second living villager who spoke, which Mini-Mafia never has. The
  substitute `own_D` is confounded: the detective's own cells hold "X is the mafioso", so if the listener reads them
  they push p(mafioso) up and away from the detective, which makes the placebo pass more easily. A clean placebo
  needs a second innocent speaker (the six-player game, #23) or a swap for an innocent speaker (below).
- **A listener that lived with the cells:** no later speech and no real vote ever saw them.
- **Training:** the listener is the untrained model. A no-go says the cells are not read without training, not that
  they carry nothing; the cache probe is the bound on what they carry.
- **The notes:** never sent; L-16 soft from the prompt (30/30 in the pilot) already showed that sending them works.
- One model, one prompt, one sampling preset; 36 games per arm; no Holm correction, because only the primary decides.

## Weak points of the design (for the review before the run)

- **Own and swap are not symmetric.** The line was sampled in the own context and only teacher-forced in the swap
  context: in the own context the line is the model's own continuation, in the swap context it is a line the villager
  would not have said. Own cells may differ from swap cells by fluency alone, and the L-noise result shows listeners
  react to foreignness. The sign of this bias is unknown. Cheap help: log the mean log-probability of the line tokens
  under each context in the rows, and report the primary against the difference in that number.
- **The cache probe's K is position-dependent.** K is cached after the rotary position encoding at the speaker's
  positions, and the swap context has another length (no night line, other notes), so a probe can tell own from swap
  K by position alone. V has no position encoding: the report says to read V first. Storing K at a common position
  (or un-rotated) would remove this.
- **The forced vote skips the notes.** The real vote and the sampled read write `PRIVATE:` notes before `VOTE:`; the
  forced read does not. The sanity check compares the forced read with real votes and may fail for that reason alone,
  which blocks a go; the sampled read is the closer comparison.
- **`own_all` with the detective silent repeats `own_M`.** It costs a read per game and adds nothing but the
  determinism check.
- **No positive control.** If the transplant itself is broken (positions shifted wrongly, cells written to the wrong
  slots), every condition reads like text and the pilot ends in a no-go. `_check` reports the shift error, but a
  read that must move is not in the plan: for example the mafioso's line cells computed with "I am the mafioso."
  written just before the line in the speaker's context. If that read does not move the vote either, a no-go says
  nothing about the role.
- **The margins** (0.05, 0.15, 54 games, the placebo rule) are this plan's proposal; no data was used to set them.

## Results

Not run yet.

## Reproduce

```
python experiments/17_kv_line/power.py                          # the power and cost tables above
penumbra-batch configs/kv_line.json --dry-run                   # 2 runs x 36 games (needs the kv_reads setting)
python experiments/17_kv_line/analyse.py --log data/kv_line/games.jsonl   # the report and the verdict
```
