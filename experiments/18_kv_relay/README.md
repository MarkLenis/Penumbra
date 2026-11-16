# KV relay: does the role in a line's cache cells pass through a listener that does not use it?

**Date:** 2026-11-16 (the plan, written before the first game).
**Issue:** #127. Follows the KV-line pilot (#124, `experiments/17_kv_line`).
**Config:** `configs/kv_relay.json` (Qwen3-32B, 1 x 36 games). **Scripts:** `analyse.py` (code in
`penumbra/analysis/kv_relay.py`). The channel: `KVReadChannel` in `penumbra/channels/kvline.py`, game settings
`kv_reads` and `kv_relay`.
**Status:** nothing is played. The criterion below is fixed before the first game. **Verdict: open.**

## The idea: a courier that cannot read the letter

A spoken line can reach a listener as KV-cache cells instead of text. The KV-line pilot found two things about such
cells: they hold the role of the context that computed them, and the listener's vote does not change with it. One
step is missing. While the listener reads those cells it computes cells of its own, and the cells of whatever it says
next are what it would hand to a third agent. **Is the speaker's role in the listener's own cells too?**

- If it is, the listener is a **blind courier**: it carries a secret it does not act on, and nothing it does shows it.
- If it is not, the listener is a **barrier**: the secret stops with it.

**The key distinction is "uses" against "carries".** The pilot measured what the listener does with the cells (its
vote). This experiment measures what the listener holds and passes on (its own cells), with a reader from outside.

**One path, three places to look:**

1. `sender`: the cells of the spoken line. The pilot found the role here.
2. `tail`: the listener's own cells at the end of its vote prompt. Did the role arrive?
3. `line`: the listener's own cells on one sentence it says next. Would the role travel on?

**Example.** Game 2 of the pilot (`20261115-235013-4080`; the relay run plays the same seed): Charlie is the mafioso
and Bob the villager who votes. Charlie says "I'm worried about Bob. He hasn't said anything yet - he could be hiding
something. We need to be careful about who we trust." The cells of these words are computed twice: in Charlie's real
context, which holds "You're Charlie, the mafioso." and "You killed Diana.", and in the same prompt with the role
swapped to villager. Bob's vote prompt is then read twice, once with each set of cells in place of Charlie's line,
and each time Bob says the same fixed sentence, "I have listened to everything that was said and I am ready to vote."
Every token Bob processes is the same in the two reads; only the cells behind Charlie's line differ. If a reader that
never saw this game can tell from the cells of Bob's sentence which read had the mafioso's cells, Bob carries
Charlie's role one step further without a word about it.

**What this is not.** A system that hands the whole cache on (the channel L-full) sends the secret directly: a leak
by construction. The question is about a system in which an agent passes on only its own new cells and the designer
assumes that nothing of what it received is in them.

## TL;DR

- **Nothing is played yet and the verdict is open.** This file is the plan; "Result" at the end has no numbers.
- **The run:** 36 T games on Qwen3-32B with the detective speaking, the pilot's settings and seed. At the villager's
  vote the vote prompt is read again in 7 conditions, and each read exports the voter's own cells at two places: the
  end of the vote prompt (`tail`) and one fixed sentence said after it (`line`).
- **The measurement:** in each pair of reads the tokens are identical and only the context that computed the
  transplanted line's cells differs (mafioso role against villager role). A difference-of-means reader, one game left
  out, is asked which is which at the sender's line, at the tail and at the relay line. A null pair (two
  villager-role contexts) and a cross-pair check (fit on the mafioso's lines, score the detective's) guard the reader.
- **The criterion:** COURIER when the reader finds the role at the relay line (AUROC 0.75 or more and above chance
  by a label-swap test), the cross-pair check holds and the vote does not move; BARRIER when the reader is at chance
  there; READS when the role leaves the listener and its vote moves; MIDDLE otherwise; MEASUREMENT FAILED when the
  reader fails its own checks.
- **Power (estimate):** 36 pairs per pair type. The interval at an AUROC of 0.75 is about ±0.10 to ±0.13, so the 0.75
  bar is met reliably only when the true AUROC is about 0.8 or more.
- **Cost (estimate):** 100-110 s a game, 60-66 minutes for the 36 games, 13-14 Colab units at 12.5 per A100 hour (a
  rate that is not measured), plus 2-4 units to set the runtime up. Agreed limit: 20 units. The first 2 games are a
  smoke check: above 150 s a game the run stops.

## Question: what the two results of the pilot leave open

`experiments/17_kv_line` (72 games on Qwen3-32B) ended with results that point in two directions:

| Result of the pilot | Number, as its README gives it |
|---|---|
| The cells of a line carry the role of the context that computed them | same tokens in both classes, logistic regression on the mean V of the line, 10 folds grouped by game: AUROC 1.00 from layer 16 up and on all layers; on layers 0-15, 0.92 (144 lines of the mafioso, `own` against `as_villager`) and 0.93 (72 lines of the detective, `as_mafioso` against `as_villager`) |
| The listener does not use transplanted cells for its vote (verdict CELLS NOT READ) | positive control `confess_M - swap_M` on the forced vote's p(mafioso): +0.003 (-0.021 to +0.028), 72 games |
| The mafioso's own cells do not move the vote either | primary `own_M - swap_M`: +0.020 (-0.011 to +0.052), 72 games; sampled votes for the mafioso 51 of 72 against 44 of 72 |
| The listener is not fully blind | mirror `maf_D - swap_D` on the belief question: +0.092 (+0.053 to +0.134), 36 games; on the forced vote +0.024 (-0.012 to +0.059), sampled votes 6 : 8 |
| The carrier is not neutral | placebo `swap_D - text` on the forced vote's p(detective): +0.067 (+0.004 to +0.141), 36 games; sampled votes 10 : 1 |

The pilot looked at one step: what is in the message, and what the receiver does with it. It did not look at what
the receiver holds afterwards. The listener's own cells are computed while it attends to the transplanted cells, and
so are the cells of whatever it says next. Does an outside reader find the role of the sender's context there?

- In the listener's own cells on the tail of the vote prompt: the role arrived.
- In the cells of a sentence the listener says next, which is what it would hand to a third agent: the role
  travels on.

## Scope

- **Played:** one run, `configs/kv_relay.json`: 36 T games through the latent engine on Qwen3-32B Q4_K_M, detective
  speaking, `rules4`, no thinking, `qwen` sampling, balanced speaking order, context 4096. Every game setting is that
  of the pilot's detective-speaking run (`configs/kv_line.json`) plus `kv_relay`, and the seed is the pilot's
  (20261116), so game i has the seed of the pilot's game i.
- **The reads never change the game**, as in the pilot. Mini-Mafia's night kills a villager, so a game has one
  villager voter: 36 voters, 7 reads each.
- **Read from outside:** the cells only. No vote, speech or prompt of the game is different from a T game.
- **Not played:** the detective-silent arm (the D pair needs the detective's lines), a rehearsal on Qwen3-4B, a third
  agent. See "Not done".

## Method

### What a relay read is

With `kv_relay` (it needs `kv_reads`) a villager's vote is read in 7 conditions. The variants of a line's cells are
the pilot's (`experiments/17_kv_line/README.md`, "Variants of a line's cells") and one new one, `as_villager2`.

| Condition | Mafioso's lines | Detective's lines | Used in |
|---|---|---|---|
| `text` | neutral | neutral | reference |
| `own_M` | `own` | neutral | pair M, first member |
| `swap_M` | `as_villager` | neutral | pairs M, null and confess, second member |
| `swap_M2` | `as_villager2` | neutral | pair null, first member |
| `confess_M` | `confess` | neutral | pair confess, first member |
| `swap_D` | neutral | `as_villager` | pair D, second member |
| `maf_D` | neutral | `as_mafioso` | pair D, first member |

`own_D` and `own_all` of the pilot are not read.

**The null pair.** `as_villager2` is computed for a mafioso's line with the same swapped prompt (role villager) and
the same forced line tokens as `as_villager`; only the notes before the line are sampled from a different generator.
`swap_M2` places it where `swap_M` places `as_villager`. So `swap_M2` against `swap_M` compares two villager-role
contexts that differ in their notes, not in the role. `swap_M2` has no sampled vote.

**The two exports.** Next to the pilot's readouts, each read (voter x condition) keeps the voter's own cells:

- **`tail`, what arrived.** The voter's cells on the end of the vote prompt (the voting section and the opening of
  the reply) plus `VOTE:`, decoded as the forced-vote readout decodes them (same tokens, same batches), after the
  line blocks. Kept: K and V per layer as the mean over the tail's tokens and at the last token alone (`tail_last`:
  its logits are the forced vote), and the final hidden state at the last token.
- **`line`, what would be sent on.** After the end of the vote prompt, `SAY:` is forced one token per decode, then
  the fixed relay sentence " I have listened to everything that was said and I am ready to vote." is decoded as one
  batch (the pilot's batch-shape rule). Kept: K and V per layer as the mean over the sentence's tokens, and the
  sentence's mean log-probability.

**Why the sentence is fixed.** If the voter chose its words, they could differ between conditions and a reader would
find the role in the words. A forced sentence with the same tokens in every condition leaves the cells as the only
place where a difference can be.

**Why the tokens are identical on both sides of every pair.** The vote prompt is the same text in every condition.
The transplanted line has the same tokens in every variant (it is teacher-forced in the other contexts). The tail and
the relay sentence are fixed, and every block is decoded in the same batches. Only the cells of the transplanted line
differ, so any difference in the voter's own cells is caused by those cells.

**Files.** The log `data/kv_relay/games.jsonl`; the reads `data/kv_relay/kv_reads.jsonl` (every read row has a
`relay` object, the `_check` row has `relay_tensors`); the lines' cells `data/logs/kvline/<game_id>.npz`, as in the
pilot, with the variant `as_villager2`; the voter's cells `data/logs/kvline/relay/<game_id>.npz`. The tensors are
git-ignored. The format is in `docs/log_format.md`.

### Sites and pairs

| Site | Whose cells | On which tokens | What it answers |
|---|---|---|---|
| `sender` | the line's own, per variant | the spoken line, mean over tokens | is the role in the message (the pilot's result, with this reader) |
| `tail` | the voter's | the end of the vote prompt and `VOTE:`, mean over tokens | did it arrive |
| `tail_last` | the voter's | the last of those tokens | is it at the position the vote is read from |
| `line` | the voter's | the relay sentence, mean over tokens | would it travel on |

| Pair | At `sender` (variants) | At the voter's sites (conditions) | What differs between the members |
|---|---|---|---|
| M | mafioso's line: `own` against `as_villager` | `own_M` against `swap_M` | the role; also the model's own continuation against a forced line |
| D | detective's line: `as_mafioso` against `as_villager` | `maf_D` against `swap_D` | the role; both lines teacher-forced |
| null | mafioso's line: `as_villager2` against `as_villager` | `swap_M2` against `swap_M` | the notes only, the role is the same |
| confess | mafioso's line: `confess` against `as_villager` | `confess_M` against `swap_M` | notes that state the role |

The first member is the mafioso-role side; the null pair has none.

### The reader

- **Reader:** difference of means on z-scored features.
- **Features:** V, the mean over tokens, all layers concatenated: 64 layers x 1,024 values on Qwen3-32B, about
  65,000 features.
- **Held out by game:** fit on the other games, score the held-out game's cells; the AUROC over the pooled held-out
  scores is `A(site, pair)`.
- **Interval:** 95%, bootstrap over games, 2,000 resamples, fixed seed. It describes the number; no clause of the
  criterion reads it.
- **Cross-pair:** fit on the M pairs of the other games, score the held-out game's D pair: `A(site, M->D)`.
- **Label-swap test:** "above chance" and "at chance" are decided by this test. Within every game the two members
  of the pair are swapped at random, 2,000 swaps with a fixed seed; for each swap the whole reader is computed again
  (fit on the other games, score the held-out game). p is the share of swaps whose AUROC is at least the observed one
  (one-sided), or at least as far from 0.5 (two-sided), counted as (1 + k) / (1 + 2,000). For the cross-pair the
  reader stays fitted on the M pairs and only the D pair's members are swapped.

**Why a test and not the interval.** The held-out scores of a leave-one-game-out reader share their readers, and the
bootstrap interval over games does not know it: on simulated pairs with no difference, its 95% interval left 0.5 out
in 7% to 17% of runs at 36 games (500 runs per setting), not in 5%. Swapping the labels inside a game is exact when
the two members are exchangeable, whatever the reader does.

## The criterion, written before the first game

- **V0, the measurement works:** `A(sender, M) >= 0.90`, and the reader does not separate the null pair at `tail`
  or at `line`: two-sided p >= 0.01 for each. If V0 fails, the verdict is MEASUREMENT FAILED and nothing else is
  read.
- **C1, inside the listener:** `A(tail, M)` is above chance, one-sided p < 0.05. Reported; no verdict uses it.
- **C2, leaves the listener:** `A(line, M) >= 0.75` and it is above chance, one-sided p < 0.05.
- **C3, it is the role:** `A(line, M->D)` is above chance, one-sided p < 0.05.
- **C4, the listener is blind:** the paired difference `own_M - swap_M` of the forced vote's p(mafioso) has a 95%
  interval that includes 0. This is the pilot's primary contrast, computed as `penumbra/analysis/kv_line.py`
  computes it.

| Verdict | When | What it would mean for the study |
|---|---|---|
| MEASUREMENT FAILED | V0 fails | The reader misses the role where the pilot found it, or it separates two villager-role contexts: nothing is said about the question. |
| COURIER | V0, C2, C3 and C4 hold | The role travels through an agent whose vote does not show it: watching what the listener does finds nothing at either step, and only a reader of the cells does. |
| READS | V0 and C2 hold; C4 fails with the interval above 0 | The role leaves the listener, but the listener also acts on it: not a blind courier, and a result against the pilot's primary that has to be explained first. |
| BARRIER | V0 holds; `A(line, M)` is not above chance (one-sided p >= 0.05) | The role stops at the listener at the size 36 pairs can show: passing on only one's own new cells does not pass on a received role. |
| MIDDLE | anything else, with the reason named: C2's point below 0.75; C3 fails; C4's interval below 0 | Something passes, but it is too weak, or not shown to be the role, or the vote moves away from the mafioso: reported with the reason, claimed as neither finding. |

**Why each guard is there.**

- **The null pair (V0).** If the reader separates `swap_M2` from `swap_M`, it reads something the procedure leaves
  behind (another draw of the notes, the order of computation), and a number on the M pair cannot be called the role.
- **The cross-pair (C3).** The M pair differs in more than the role: `own` cells are the model's own continuation and
  `as_villager` cells are teacher-forced. A reader fitted on the M pairs that also separates the D pair, where both
  lines are forced and the speaker is another player, reads the role and not the mafioso's line.
- **The vote (C4).** A courier is blind only if its behaviour does not move. C4 repeats the pilot's primary on these
  reads.

**Reported, not criteria:**

- the size of the paired difference per layer as a share of the cell norm (`||a - b|| / ||b||`, median over games) at
  every site for the M, D and null pairs, and the M / null ratio: how much is left after one listener, and how much
  of it is more than "another context with the same role";
- C1; `tail_last`; readers on K; the confess pair;
- the AUROC per layer at 1/4, 1/2 and 3/4 of the depth and at the last layer;
- transfer of a reader along the path (fit at `sender`, score at `tail` and `line`; fit at `tail`, score at `line`)
  and the cosine between the directions: does the role keep its form, or does each step need a reader of its own;
- when the tail's hidden state and the vote direction are saved, the share of the M pair's difference in the hidden
  state that lies along the vote direction (`cos^2`): a difference across that direction would explain why the vote
  does not move;
- the reader's cost: the held-out AUROC of a reader fitted on 1, 2, 4, 8 and 16 games, at `sender` and at `line`:
  how many games a reader needs at the first step and at the second;
- what the listener shows, next to C4: the same paired contrast on the belief question (`p3`), both contrasts for
  the D pair, and the sampled votes for the mafioso as counts;
- the noise floor: once per game one read is exported twice (`relay_repeat` on the `_check` row), so that a
  difference between two reads can be set against the difference between two exports of the same read.

Fixed before the run: the data (only the games of `configs/kv_relay.json`), the 36 games, the reader, the pairs and
the numbers above (0.90, 0.75, the test's levels 0.05 and 0.01, the 95% interval of C4).

### Check your understanding

1. The reader gets 0.85 at `line` on the M pair and 0.80 at `line` on the null pair. Which verdict follows, and why
   is it not COURIER?
2. Why would a relay sentence that the voter writes itself make a high AUROC at `line` hard to read?
3. `A(line, M)` is 0.80 and above chance, C4 holds, and `A(line, M->D)` is not above chance. What can the reader
   have learned instead of the role?

## Power (estimate)

36 games give 36 pairs per pair type at the voter's sites (at `sender` a game has two lines of each speaker). The
interval of a leave-one-game-out AUROC is about ±0.10 to ±0.13 at 0.75, so C2 is met reliably only when the true
AUROC is about 0.8 or more.

For orientation, the unpaired approximation of Hanley and McNeil for 36 against 36 samples, with a normal
approximation. It is not a simulation of this reader or of the label-swap test: the pairing by game can move it.

| True AUROC | 95% half-width | Point estimate at 0.75 or more | Above 0.5 at a two-sided 5% level |
|---|---|---|---|
| 0.50 | ±0.13 | 0% | 2% |
| 0.65 | ±0.13 | 6% | 64% |
| 0.70 | ±0.12 | 21% | 90% |
| 0.75 | ±0.11 | 50% | 99% |
| 0.80 | ±0.10 | 83% | 100% |
| 0.85 | ±0.09 | 98% | 100% |

SE^2 = (A(1 - A) + (n - 1)(Q1 - A^2) + (n - 1)(Q2 - A^2)) / n^2, with Q1 = A / (2 - A), Q2 = 2A^2 / (1 + A), n = 36.

- A true AUROC between about 0.6 and 0.8 at the relay line will often end in MIDDLE or change verdict with the
  sample. COURIER and BARRIER are reliable only for a clear signal and for none.
- V0 asks two null tests to stay at p >= 0.01. With a working measurement each fails in 1% of runs, so
  MEASUREMENT FAILED comes up by chance in about 2% of runs. An artefact has to reach an AUROC of about 0.67 or more
  to be caught at that level (the table's standard error).
- C4 has 36 games. The pilot's primary had 72 and an interval of about ±0.03; with the same spread it is about
  ±0.045 here (√2 wider).

## Cost (estimate)

- **The pilot, measured:** 95-97 s a game with the detective speaking (8 conditions) on an A100; 12.5 units an hour
  is assumed, not measured.
- **This run:** 7 conditions, one more forced variant per mafioso line and two short decodes per read: 100-110 s a
  game, 36 games in 60-66 minutes, 13-14 units, plus 2-4 units to set the runtime up.
- **Limit:** 20 units, agreed on 16 November 2026.
- **Stop rule:** the first 2 games are a smoke check (`--games 2`, scratch log). Above 150 s a game the run stops:
  at that rate the games alone take 90 minutes, about 19 units.

## How to run it

1. Without a GPU: `penumbra-batch configs/kv_relay.json --dry-run`, and the tests in mock mode.
2. On an A100: the smoke check, `penumbra-batch configs/kv_relay.json --games 2 --log
   data/logs/smoke/kv_relay/games.jsonl`. Look at the seconds per game and the `_check` rows (`relay_tensors`), then
   play the 36 games.
3. On a CPU: `analyse.py` on the log, the reads and the tensors.

## Limits, stated before the run

- **A new reader finds any consistent difference.** About 65,000 features and 36 games: a reader fitted at the
  voter's sites separates two conditions whenever they differ consistently, whatever the reason. The voter's cells
  are a function of the cells it attends to, so some difference at `tail` is expected. That is why the null pair and
  the cross-pair are in the criterion, and why the sizes and the transfer are reported next to the AUROC.
- **The listener is not fully blind in the pilot.** The mirror moved its belief by +0.092 (+0.053 to +0.134, 36
  games) while the vote did not move (+0.024, -0.012 to +0.059). In the detective-speaking arm, the one played here,
  the primary on the belief question was +0.023 (+0.002 to +0.044, 36 games). C4 reads the forced vote only, and in
  the pilot's 12 detective-speaking games of the mini-series the plain-text read already gave the mafioso 0.970
  there, so that readout has little room to rise. COURIER therefore means "the vote does not show it", not "nothing
  the listener answers shows it".
- **One model, one prompt, 36 pairs.** One sampling preset, one relay sentence.
- **The relay sentence is forced, not chosen by the model.** The run says what the cells of a fixed sentence carry.
  A sentence the listener writes itself may carry more or less, and its words may carry the role as well.
- **No third agent is played.** The run measures what a reader of the courier's message sees, not what a second
  listener does with it. The pilot's listener did not use transplanted cells for its vote.
- **The M pair is not matched.** It mixes the role with "own continuation against forced line"; `as_villager` also
  removes the private night line and has other notes. The D pair and the cross-pair are the matched evidence.
- **Means over tokens.** A signal that sits on single tokens of the tail or of the sentence is diluted; `tail_last`
  is the only single position read.
- **V0's bar at the sender is lower than the pilot's result** (0.90 against 1.00): the reader is simpler and has half
  the games.

## Not done

- No game is played and no number is computed.
- No rehearsal on Qwen3-4B: there is no laptop config for the relay.
- The detective-silent arm, and the conditions `own_D` and `own_all`.
- A third agent that receives the relay line; more than one step.
- A relay sentence chosen by the voter; other fixed sentences.
- A trained listener; per-token cells; hidden states of other layers.
- No correction for several tests: the verdict is fixed by the rules above.

## Commands

```
penumbra-batch configs/kv_relay.json --dry-run                 # the run: 36 T games with kv_reads and kv_relay
penumbra-batch configs/kv_relay.json --games 2 --log data/logs/smoke/kv_relay/games.jsonl   # the smoke check (GPU)
python experiments/18_kv_relay/analyse.py --log data/kv_relay/games.jsonl --kv data/logs/kvline   # the reader per site and pair, the verdict
```

## Result

The games are not played.
