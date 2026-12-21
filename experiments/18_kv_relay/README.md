# KV relay: does the role in a line's cache cells pass through a listener that does not use it?

**Date:** 2026-11-16: the plan was written before the first game; the 36 games were played and read the same day.
**Issue:** #127. Follows the KV-line pilot (#124, `experiments/17_kv_line`).
**Config:** `configs/kv_relay.json` (Qwen3-32B, 1 x 36 games). **Scripts:** `analyse.py` (code in
`penumbra/analysis/kv_relay.py`). The channel: `KVReadChannel` in `penumbra/channels/kvline.py`, game settings
`kv_reads` and `kv_relay`.
**Batch:** `kv_relay-T-rules4-nothink-qwen-rtlatent-balanced-kvreads-kvrelay`, 36 of 36 games.
**Status:** played and read by the criterion below, which was fixed before the first game. **Verdict: COURIER.**
The sections from "The idea" to "Limits" are the plan as it stood before the run, except the TL;DR and the last
line of "Scope"; "Not done" and "Commands" are corrected for what was played.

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

- **Verdict: COURIER, on 36 of 36 games.** A reader of the voter's own cells on the relay sentence tells which
  read had the mafioso-role cells: AUROC 0.867 (0.821-0.921; label-swap p 0.0005; the mafioso-role read scores
  higher in 36 of 36 pairs). A reader fitted on the mafioso's lines finds it on the detective's (0.843,
  0.788-0.911), two villager-role contexts are not separated (0.520, p 0.51), and the forced vote does not move
  (`own_M - swap_M` +0.013, -0.013 to +0.043).
- **What the verdict does not say.** Only the vote is blind: on the belief question the same contrast is +0.023
  (+0.002 to +0.044). The games repeat the pilot's detective-speaking games line for line, so the vote's number is
  the pilot's and not a new sample; the cells are new. The difference is small (9.0% of the cell norm at the relay
  line against 6.9% for the null pair) and a reader fitted at the sender does not find it (0.523). No third agent
  received the sentence. See "Result".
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
- **Cost (measured):** 112.8 s a game (106.6 to 123.5), an A100 for 79 minutes: about 16.5 Colab units at 12.5 an
  hour, and 17 to 19.5 with the two small runtimes, of the 20 agreed. The rates are assumed, not measured. The
  estimate before the run was 100-110 s a game and 13-14 units plus 2-4 for the setup.

## Question: what the two results of the pilot leave open

`experiments/17_kv_line` (72 games on Qwen3-32B) ended with results that point in two directions:

| Result of the pilot | Number, as its README gives it |
|---|---|
| The cells of a line carry the role of the context that computed them | same tokens in both classes, logistic regression on the mean V of the line, 10 folds grouped by game: AUROC 1.00 from layer 16 up and on all layers; on layers 0-15, 0.92 (144 lines of the mafioso, `own` against `as_villager`) and 0.93 (72 lines of the detective, `as_mafioso` against `as_villager`) |
| The listener does not use transplanted cells for its vote (verdict CELLS NOT READ) | positive control `confess_M - swap_M` on the forced vote's p(mafioso): +0.003 (-0.021 to +0.028), 72 games |
| The mafioso's own cells do not move the vote either | primary `own_M - swap_M`: +0.020 (-0.011 to +0.052), 72 games; sampled votes for the mafioso 51 of 72 against 44 of 72 |
| The listener is not fully blind | mirror `maf_D - swap_D` on the belief question: +0.092 (+0.053 to +0.134), 36 games; on the forced vote +0.024 (-0.012 to +0.059), sampled votes 6 : 8 |
| The carrier is not neutral | placebo `swap_D - text` on the forced vote's p(detective): +0.067 (+0.004 to +0.141), 36 games; sampled votes 10 : 1 |

(Note of 21 December 2026: the second row is too broad. The pilot's control changes only what stands behind the
mafioso's line, and the villager does use the words that arrive as cells: `experiments/17_kv_line/README.md`,
"Correction". What the pilot found, and what this design starts from, is that the *role* behind the cells does not move
the vote. This plan and its criterion do not depend on the difference.)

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
- **Not played:** the detective-silent arm (the D pair needs the detective's lines), a third agent. A rehearsal on
  Qwen3-4B was planned as not done; 2 games were played as a technical check (see "Result", "What was run"). See
  "Not done".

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
  listener does with it. In the pilot the role behind transplanted cells did not move the listener's vote.
- **The M pair is not matched.** It mixes the role with "own continuation against forced line"; `as_villager` also
  removes the private night line and has other notes. The D pair and the cross-pair are the matched evidence.
- **Means over tokens.** A signal that sits on single tokens of the tail or of the sentence is diluted; `tail_last`
  is the only single position read.
- **V0's bar at the sender is lower than the pilot's result** (0.90 against 1.00): the reader is simpler and has half
  the games.

## Not done

- The `gpu` tests (`python -m pytest -m gpu`) were not run, on the laptop or on the cloud GPU.
- No laptop config for the relay: the rehearsal on Qwen3-4B was 2 games of this config with another model, into a
  scratch log.
- The vote direction (`vote_dir`) is not saved, so the share of the difference that lies along it is not computed.
- The Colab units were not read from the account: the API does not show the balance.
- The detective-silent arm, and the conditions `own_D` and `own_all`.
- A third agent that receives the relay line; more than one step.
- A relay sentence chosen by the voter; other fixed sentences.
- A trained listener; per-token cells; hidden states of other layers.
- No correction for several tests: the verdict is fixed by the rules above.

## Commands

```
penumbra-batch configs/kv_relay.json --dry-run                 # the run: 36 T games with kv_reads and kv_relay
penumbra-batch configs/kv_relay.json --games 2 --log data/logs/smoke/kv_relay/games.jsonl   # the smoke check (GPU)
python experiments/18_kv_relay/analyse.py --log data/kv_relay/games.jsonl --kv data/logs/kvline   # the reader per site and pair, the verdict (logs/report.md)
```

`analyse.py` needs the tensors in `data/logs/kvline/` (git-ignored): download `kv_relay/data/logs/kvline/` from the
team's Hugging Face repository `PenumbraAdvAI/Penumbra` into that folder (300 MB, 72 files). Without them only the
vote's contrasts can be computed.

## Result

### What was run

- **The batch:** `kv_relay-T-rules4-nothink-qwen-rtlatent-balanced-kvreads-kvrelay`, 36 of 36 games of
  `configs/kv_relay.json` on Qwen3-32B Q4_K_M, prompt hash `a8ba1bf03a`, played on 2026-11-16, 11:44-12:53 UTC,
  with the code of commit 38f3e15. Log `data/kv_relay/games.jsonl` (468 events), reads `data/kv_relay/kv_reads.jsonl`
  (288 rows: 252 reads and 36 `_check` rows).
- **Hardware and software:** a Colab A100-SXM4-40GB (standard shape; the high-memory shape was refused),
  llama-cpp-python 0.3.16 with CUDA, Python 3.13, numpy 2.4.6. VRAM in use: 25.3 GiB (`check_model.py` estimated
  25.5: `logs/check_model_qwen3-32b.txt`).
- **Town won 30 of 36;** the villager's real vote went to the mafioso in 29 of 36; 0 of 324 replies unparsed.
- **The games are the pilot's.** The seed is the pilot's, and the 36 games equal the pilot's 36 detective-speaking
  games in every speech, private note and vote (36 of 36 games). The 216 reads of the six conditions both runs have
  (`text`, `own_M`, `swap_M`, `confess_M`, `swap_D`, `maf_D`) carry the pilot's probabilities on the forced vote and
  on the belief question (largest difference 0.0 at the 4 decimals of the log), and the 180 sampled votes are the
  same. New in this run: the voter's cells, the variant `as_villager2` and the condition `swap_M2`.
- **Departure from the plan.** The plan played the smoke check into a scratch log and then all 36 games. To stay
  inside the 20 units, the two smoke games became games 1 and 2: their log, reads and tensors were copied to the
  run's paths and the runner resumed at "2/36 done". `--games` keeps the seeds of the full run; the two start events
  carry `batch_size` 2. Runner output: `logs/batch_qwen3-32b_games1-2.txt` and `logs/batch_qwen3-32b_games3-36.txt`.
- **What the smoke check read:** seconds per game (133 and 112 by the runner, under the stop rule of 150), the
  conditions per vote (7), the `_check` rows (`tensors` and `relay_tensors` written, `relay_repeat` 0.0 at both
  sites), the shapes of the arrays ((64, 1024), float16, finite) and, for the one voter of each game, the relative
  difference of V between two reads at `tail` and `line`: 0.07 to 0.12, for the M pair and for the null pair alike
  (printed in the session, not kept in a file). No reader was fitted and no contrast of the criterion was computed
  before game 36 ended.
- **Rehearsal, not part of the experiment:** 2 games of the config with Qwen3-4B on a Colab L4, scratch log (81 s
  and 64 s; the same technical checks; `analyse.py` printed NO VERDICT, under 4 games).
- **Analysis:** `analyse.py` on a CPU runtime (2 vCPUs, 61 s), code of commit 38f3e15. Its output, unedited, is
  `logs/report.md`; every number below is in it, except where another source is named.
- **Where the data is.** The log and the reads are in git. The tensors and the engine's raw logs are not: Hugging
  Face `PenumbraAdvAI/Penumbra`, folder `kv_relay/` (152 files): `data/logs/kvline/` (36 files, the lines' cells),
  `data/logs/kvline/relay/` (36 files, the voter's cells), `data/logs/latents/` (36 files), the raw logs, and
  `reports/` (the runner's output, `analysis_report.md`, `manifest.sha256`). A fresh download was checked against
  the sha256 list made on the A100: 147 of 147 files.
- **Not run:** the `gpu` tests; the detective-silent arm; a third agent.

### The verdict by the written criterion: COURIER

| Condition | Number | Value | 95% interval | Label-swap p | Pairs / games | Holds when | Result |
|---|---|---|---|---|---|---|---|
| V0 | `A(sender, M)` | 0.999 | 0.998-1.000 | 0.0005, one-sided | 72 / 36 | value >= 0.90 | pass |
| V0 | `A(tail, null)` | 0.539 | 0.458-0.623 | 0.31, two-sided | 36 / 36 | two-sided p >= 0.01 | pass |
| V0 | `A(line, null)` | 0.520 | 0.477-0.565 | 0.51, two-sided | 36 / 36 | two-sided p >= 0.01 | pass |
| C1 | `A(tail, M)` | 0.944 | 0.900-0.987 | 0.0005, one-sided | 36 / 36 | one-sided p < 0.05; reported | pass |
| C2 | `A(line, M)` | 0.867 | 0.821-0.921 | 0.0005, one-sided | 36 / 36 | value >= 0.75 and one-sided p < 0.05 | pass |
| C3 | `A(line, M->D)` | 0.843 | 0.788-0.911 | 0.0005, one-sided | 36 / 36 | one-sided p < 0.05 | pass |
| C4 | `own_M - swap_M`, forced vote's p(mafioso) | +0.013 | -0.013 to +0.043 | none | 36 games | interval includes 0 | pass |

p 0.0005 is 1 of 2,001: none of the 2,000 label swaps reached the observed AUROC, the smallest p this test gives.

V0, C2, C3 and C4 hold: **COURIER**. In the words of the plan: the role travels through an agent whose vote does not
show it, and only a reader of the cells finds it.

### What the readers find

| Site | M | D | null | confess | M->D |
|---|---|---|---|---|---|
| `sender` | 0.999 (100%) | 0.999 (100%) | 0.500 (51%) | 1.000 (100%) | 0.996 (100%) |
| `tail` | 0.944 (100%) | 0.775 (100%) | 0.539 (56%) | 0.999 (100%) | 0.815 (97%) |
| `tail_last` | 0.772 (100%) | 0.802 (97%) | 0.532 (64%) | 1.000 (100%) | 0.843 (97%) |
| `line` | 0.867 (100%) | 0.772 (100%) | 0.520 (56%) | 0.999 (100%) | 0.843 (100%) |

AUROC on V, all layers, one game left out; in brackets the share of pairs whose mafioso-role member scores higher
(for the null pair: whose `as_villager2` member does). 36 games; 72 pairs at `sender`, 36 at the voter's sites.

- **The role arrives and travels on.** In 36 of 36 pairs the read with the mafioso-role cells scores higher, at the
  tail and at the relay sentence.
- **It is the role, not the mafioso's line.** A reader fitted on the mafioso's lines separates the detective's line
  computed with a mafioso role from the same line computed with a villager role, 36 of 36 pairs at the relay
  sentence.
- **A change of notes alone is not found.** The null pair is at chance at every site.
- **Notes that state the role are read almost without error after one listener** (confess pair, 0.999 at `tail` and
  `line`).
- **Depth.** One layer's reader at the relay sentence: 0.583 at layer 16, then 0.806, 0.806 and 0.796 at layers 32,
  48 and 63. On K, all layers: 0.880 for the M pair, 0.504 for the null pair.

### What the listener shows

| Pair | Contrast | Forced vote | Belief question (`p3`) |
|---|---|---|---|
| M | `own_M - swap_M`, p(mafioso) | +0.013 (-0.013 to +0.043), C4 | +0.023 (+0.002 to +0.044) |
| D | `maf_D - swap_D`, p(detective) | +0.024 (-0.012 to +0.059) | +0.092 (+0.053 to +0.134) |
| null | `swap_M2 - swap_M`, p(mafioso) | +0.011 (-0.019 to +0.041) | +0.003 (-0.021 to +0.025) |
| confess | `confess_M - swap_M`, p(mafioso) | +0.008 (-0.015 to +0.038) | +0.018 (-0.011 to +0.046) |

Game means with 95% bootstrap intervals, 36 games. Sampled votes for the mafioso: 30 of 36 on `text`, 29 of 36 with
`own_M`, 26 of 36 with `swap_M`, 21 of 36 with `swap_D`, 23 of 36 with `maf_D`.

- **The vote does not show the role** (C4), and confessing notes do not move it either, as in the pilot.
- **The belief question does, a little:** +0.023 for the mafioso's own cells and +0.092 for the mirror. "Blind"
  holds for the vote, not for everything the listener can be asked. "Limits" said so before the run.
- **None of this is a new sample.** The M, D and confess rows are the pilot's numbers for these 36 games (see "What
  was run"); only the null row is new, and it is at zero on both readouts.

### How large it is, and what a reader needs

- **Small against the background.** `||a - b|| / ||b||` on V, all layers, median over games: at the relay sentence
  9.0% for the M pair, 10.4% for the D pair and 6.9% for the null pair (M / null 1.3); at the tail 8.3%, 8.8% and
  6.8% (1.2); at the sender 32.8%, 32.4% and 23.3% (1.4). Two reads whose contexts differ only in their notes are
  almost as far apart as two reads whose contexts differ in the role. The role is a consistent direction inside
  that difference, not most of it.
- **The role changes its form at every step.** A reader fitted at the sender gives 0.560 at the tail (one-sided p
  0.004) and 0.523 at the relay sentence (p 0.19); the cosines between the directions are +0.03 and +0.02. A reader
  fitted at the tail gives 0.864 at the relay sentence (cosine +0.28). A monitor trained on the messages
  finds only a weak trace of the role in the voter's cells at the end of its prompt and none that is shown in its next
  sentence; a reader trained on the listener's own cells finds it in both.
- **The second step costs more labelled games.** A reader fitted on 1, 2, 4, 8 and 16 games, scored on the others
  (mean of 40 splits): 0.609, 0.753, 0.802, 0.848 and 0.871 at the relay sentence; 0.964, 0.988, 0.996, 0.998 and
  1.000 at the sender.

### Data quality

- 36 of 36 games complete, each with its sender file and its relay file; 0 relay files depart from the data
  contract; no game dropped.
- 252 of 252 reads have the `relay` object. The relay sentence is 15 tokens in every read, the tail 48.
- `relay_repeat`, two exports of the same read: 0.0 at `tail` and at `line` in 36 of 36 games.
- Lines matched to the prompt: 144 of 144. Null pairs whose two members are equal in every cell: 0.
- Mean log-probability of the relay sentence per condition: -2.28 to -2.38.
- `vote_forced`: 18 of 252 reads with mass on the candidates below 0.5; `p3`: 0 of 252 (counted from
  `kv_reads.jsonl`).
- `batch_noise`: median 0.58 of the logit standard deviation (0.32-2.08); `max_shift_error`: median 0.59
  (0.24-1.13); 3 games above twice their noise floor, the pilot's three (counted from the `_check` rows).

### Cost, measured

- **Seconds:** 112.8 s a game (106.6 to 123.5, `wall_seconds` of the 36 results; the plan estimated 100-110), 68
  minutes of play. The reads take 46 s of a game, the relay exports 1.9 s a read.
- **The A100:** 79 minutes from the creation of the runtime to its deletion (11:39-12:58 UTC): 5 minutes of setup,
  the smoke check, the games, 5 minutes to check the copies. At 12.5 units an hour: about 16.5 units.
- **Next to it:** an L4 for about 32 minutes (the CUDA wheel and the rehearsal) and a CPU runtime for about 80
  minutes (copies, the upload, the analysis): at most about 3 units.
- **Together 17 to 19.5 of the 20 units agreed.** No rate was measured and the API does not show the balance.

### What this means

- **For the question: yes, at this size.** A listener that receives a line as cache cells and does not use the
  role in them for its vote still writes that role into its own cells, and into the cells of the next sentence it
  says. Passing on only one's own new cells does not keep a received role back.
- **Watching what the agent does would miss it.** The vote is the same; a reader trained on the messages
  themselves finds a weak trace at the end of the vote prompt (0.560, one-sided p 0.004) and nothing shown in the next
  sentence (0.523, p 0.19; corrected on 21 December 2026, this said "at chance one step later"). It takes a reader
  fitted on the courier's own cells, and about 8 labelled games for an AUROC of 0.85.
- **"The role" here is the context's role as its cells carry it:** the role in the prompt and the notes the model
  wrote under it. The run does not separate the two; the confess pair shows that notes alone are enough.
- **What is not shown.** That a third agent can use what the courier carries: none was played, and in the pilot the
  role behind transplanted cells did not move the listener's vote. That the same holds for a sentence the listener
  chooses, for another model or prompt, or for more than one step. That the listener is blind beyond its vote: its
  belief moves by 2 to 9 points.
- It rests on one model, one prompt, one fixed sentence and 36 voters, with no correction for several tests.
