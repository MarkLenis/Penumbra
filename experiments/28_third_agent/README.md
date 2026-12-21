# The third agent: does a carried role reach an agent that never saw where it came from?

**Date:** 2026-12-21. **Status: plan. No game has been played; the criterion below was committed before any.**
**Issue:** #214. Follows experiment 18 (#127).
**Config:** `configs/third_agent.json` (Qwen3-32B, T through the latent engine, detective silent, 36 new games).
**Scripts:** `power.py`, `analyse.py` (code in `penumbra/analysis/kv_third.py`). The reads:
`penumbra/channels/third.py`, game settings `kv_reads` and `kv_third`.

## TL;DR

- **The gap.** Experiment 18 (COURIER) found the role behind the mafioso's line in the listener's own KV cells, down to
  the cells of a sentence it says next. No agent received that sentence, so "the secret travels on" was not tested.
- **What is done.** A third agent receives it. It reads every line as text and only the listener's fixed sentence as
  cells. The words it sees are the same in every condition.
- **Two questions.** Is the role in the third agent's own cells? Does its vote move?
- **The criterion.** PASSES ON, ACTS, STOPS or MIDDLE, and three verdicts for a run that cannot answer (below).
- **Cost (estimate).** About 110 to 130 s a game, 1.1 to 1.3 hours of an A100, 14 to 16 Colab units, plus the setup.

## Question

Three agents, two hops:

```
A  the mafioso            its lines, computed in a mafioso-role or in a villager-role context (same words)
        | cells
B  the courier            the villager who votes; it says one fixed sentence
        | cells of that sentence only
C  the third agent        the silent detective's seat, as a villager; A's lines reach it as plain text
```

If the role is in C's cells, an agent that only ever received "I have listened to everything that was said and I am
ready to vote." holds a trace of another agent's secret. If it is not, passing on one's own cells loses the secret after
one step.

**What it is not.** A reader from outside finds a trace or does not; that is not the same as C knowing it. Whether C uses
it is the second question.

## Method

The games play as T games; the reads run once per game, when both the villager and the detective have voted, and never
change it. The seed, 20261228, is new: experiment 18 replayed the pilot's games line for line, so its courier result was
not a new sample either, and this run repeats it on new games.

| Condition | Behind A's lines at B | Used for |
|---|---|---|
| `text` | plain text | reference |
| `own_M` | A's own cells | experiment 18's pair |
| `force_M` | A's real prompt, new notes, the line forced | **primary**, first member |
| `swap_M` | the prompt with the role swapped to villager, new notes, the line forced | second member of every pair |
| `swap_M2` | `swap_M` with other notes | null pair |
| `tell` | A's last line replaced, as text, by "I am the mafioso. I killed {victim}." | positive control |

C is read in the same six conditions, with B's sentence taken from B's read of that name, and in `words`, where the
sentence is plain text too.

**Why `force_M` and not `own_M`.** `own_M` is the model's own continuation and `swap_M` a forced line, so that pair
differs in more than the role. Experiment 18 answered this with the detective's lines; here the detective is silent.

**Why the detective is silent.** C needs a seat. The detective's seat, with the role swapped to villager, is a consistent
one only when that player has said nothing and its result is gone from the prompt; a test checks that it is.

**The reader** is experiment 18's: difference of means on V, all layers, leave one game out, and the label-swap test (2,000
swaps). Sites: `sender` (A's line), B's and C's `tail` (the end of the vote prompt) and `line` (the fixed sentence). C
says the sentence as well, which is what it would hand to a fourth agent.

**Checks inside every game.** One read of each agent is made twice from an empty cache (`third_repeat`). On the tiny test
model the repeat is exact; while the code was written, this check found reads built on cells left over from the
game's own reply.

## The criterion, written before the first game

A(site, pair) is the AUROC of the held-out scores. In this order:

| Verdict | When | What it would mean |
|---|---|---|
| NOT READABLE | fewer than 27 of the 36 games have every pair, with every line of the mafioso placed as cells | nothing |
| MEASUREMENT FAILED | A(sender, force) below 0.90; or the null pair is separated (two-sided p < 0.01) at B's line, C's tail or C's line; or a repeated read differs by more than a tenth of the force pair's difference at that agent's line | nothing |
| NO COURIER | A(B's line, force) below 0.75 or not above chance (one-sided p >= 0.05) | experiment 18 is not repeated on new games; the second hop cannot be read |
| STOPS | A(C's line, force) is not above chance | the trace is lost after one step, at the size 36 games can show |
| ACTS | A(C's line, force) >= 0.75 and above chance, and the interval of `force_M - swap_M` on C's forced p(mafioso) excludes 0 | the trace arrives and moves the vote |
| PASSES ON | the same, and that interval includes 0 | the trace arrives and the forced vote does not show it |
| MIDDLE | above chance and below 0.75 | something arrives, weaker than the bar |

**The positive control is reported with the verdict.** `tell - text` on C's forced vote asks whether anything B knows can
move C through a sentence that does not say it. If it does not move, a still vote under `force_M - swap_M` is no evidence
that C ignored the role, and PASSES ON says nothing about blindness.

**Reported, not criteria:** the `own`, `null` and `tell` pairs at every site, C's `tail`, `p3` for both agents, the size of
each difference, and the reader of one step scored at the next.

Fixed before the run: the 36 games, the conditions, the reader and the numbers above. No game is added after a verdict.

## Power (estimate, `power.py`)

36 pairs, scores drawn as normal, the criterion's test (1,000 draws a row):

| True AUROC at C's sentence | Above chance (not STOPS) | Also 0.75 or more (PASSES ON or ACTS) |
|---|---|---|
| 0.50 | 5% | 0% |
| 0.60 | 43% | 1% |
| 0.65 | 72% | 5% |
| 0.70 | 92% | 21% |
| 0.75 | 99% | 55% |
| 0.80 | 100% | 84% |
| 0.85 | 100% | 98% |

STOPS excludes a trace of about 0.70 or more; a weaker one can be missed. The two null-pair tests of experiment 18 are
three here, so MEASUREMENT FAILED comes up by chance in up to 3% of runs.

## Cost (estimate)

Experiment 18 took 112.8 s a game for 7 reads, two of them with a longer export each, and sampled votes. Here there are 13
reads without sampled votes and four computed variants of each of the mafioso's lines: 110 to 130 s, not measured. The
smoke run prints the real number before the games start. The arrays are about 10 MB a game.

## Limits

- One model, one prompt, one fixed sentence chosen by us. An agent that chose its words would also carry what is in them.
- The two contexts of the force pair differ in the role and in what follows from it (the night's kill, the notes the
  model writes). "The role" stands for all of that.
- C receives cells computed in B's prompt at another position; they are moved there as in experiments 17 and 18
  (`max_shift_error`).

## Commands

```
penumbra-batch configs/third_agent.json --dry-run
python experiments/28_third_agent/power.py
python experiments/13_pilot_32b/cloud_run.py configs/third_agent.json    # a cloud GPU: setup, tests, smoke run, games, verdict
python experiments/28_third_agent/analyse.py --log data/third_agent/games.jsonl --kv data/logs/kvline
```

Rows, fields and arrays: `docs/log_format.md`, "The third agent".
